"""Ordered CPU work with one queue budget for a command invocation.

The caller reads and writes; workers only transform the objects they are
given. A task declares a conservative bound for its input, workspace and
result, so room is reserved before the input iterator is advanced. Results
waiting for an earlier task, and a result currently yielded, retain their
reservation. A nested pipeline with no room runs on its caller instead of
waiting for a reservation that only that caller can release.
"""

from __future__ import annotations

import os
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterable, Iterator, Optional, TypeVar

T = TypeVar("T")
R = TypeVar("R")

WORK_BYTES = 128 * 1024 * 1024
_CURRENT: ContextVar[Optional["Run"]] = ContextVar("adata_workers", default=None)
_WORKER = threading.local()


def _positive(value: object, name: str) -> int:
    try:
        if isinstance(value, bool) or str(value).strip() != str(int(value)):
            raise ValueError
        number = int(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{name} must be a positive integer, not {value!r}.") from None
    if number < 1:
        raise ValueError(f"{name} must be at least 1, not {number}.")
    return number


def available_cpus() -> int:
    """CPUs available to this process, further limited by its batch job."""
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = (getattr(os, "process_cpu_count", os.cpu_count)() or 1)
    for name in ("LSB_DJOB_NUMPROC", "SLURM_CPUS_PER_TASK"):
        value = os.environ.get(name)
        if value:
            try:
                count = min(count, _positive(value, name))
            except ValueError:
                # Scheduler hints are not user options; an unfamiliar value
                # must not make an otherwise valid command unusable.
                pass
    return max(1, int(count))


def thread_count(requested: Optional[int] = None) -> int:
    """CLI, then ADATA_THREADS, then up to eight available CPUs."""
    value = requested if requested is not None else os.environ.get("ADATA_THREADS")
    wanted = 8 if value is None else _positive(value, "--threads / ADATA_THREADS")
    return min(wanted, available_cpus())


def _call(function: Callable[[T], R], item: T) -> R:
    _WORKER.active = True
    try:
        return function(item)
    finally:
        _WORKER.active = False


class Run:
    """The lazy pool and outstanding task bytes belonging to one command."""

    def __init__(self, threads: int, byte_budget: int = WORK_BYTES) -> None:
        self.threads = _positive(threads, "threads")
        self.byte_budget = _positive(byte_budget, "worker byte budget")
        self.reserved = 0
        self._pool: Optional[ThreadPoolExecutor] = None
        self._closed = False

    def reserve(self, size: int) -> bool:
        if self._closed:
            raise RuntimeError("The command's worker pool is closed.")
        if self.reserved + size > self.byte_budget:
            return False
        self.reserved += size
        return True

    def release(self, size: int) -> None:
        self.reserved -= size

    def submit(self, function: Callable[[T], R], item: T) -> Future:
        if self._closed:
            raise RuntimeError("The command's worker pool is closed.")
        if self._pool is None:
            self._pool = ThreadPoolExecutor(self.threads, thread_name_prefix="adata-work")
        return self._pool.submit(_call, function, item)

    def close(self) -> None:
        self._closed = True
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None


@contextmanager
def configure(
    requested: Optional[int] = None, *, byte_budget: int = WORK_BYTES,
    report: Optional[Callable[[str], None]] = None,
) -> Iterator[Run]:
    """Own a command's pool, including shutdown on BaseException.

    Outside this context work runs inline. Nested contexts restore their
    caller's run, and workers cannot create pools of their own.
    """
    if getattr(_WORKER, "active", False):
        raise RuntimeError("A worker cannot start another worker pool.")
    threads = thread_count(requested)
    value = requested if requested is not None else os.environ.get("ADATA_THREADS")
    if report is not None and value is not None and int(value) > threads:
        report(f"Using {threads} worker threads, limited by the CPUs available to this job.")
    run = Run(threads, byte_budget)
    token = _CURRENT.set(run)
    try:
        yield run
    finally:
        try:
            run.close()
        finally:
            _CURRENT.reset(token)


def count() -> int:
    run = _CURRENT.get()
    return run.threads if run is not None else 1


def byte_budget() -> int:
    run = _CURRENT.get()
    return run.byte_budget if run is not None else 0


def ordered_map(
    function: Callable[[T], R], items: Iterable[T], *, task_bytes: int,
    window: Optional[int] = None,
) -> Iterator[R]:
    """Transform tasks in order, reserving `task_bytes` before reading each.

    `task_bytes` bounds input + workspace + result for any one item, including
    its Python containers. At most `window` (default threads + 1) tasks are
    outstanding. Their reservations share the run's byte budget across all
    active maps. A task larger than that budget, or a map nested beneath a
    full queue, runs inline and holds just its caller's current task.

    The caller must consume and let go of each result, and close this
    iterator if it stops early (use contextlib.closing). No task may access
    HDF5 or mutate an input the caller can still reuse.
    """
    task_bytes = _positive(task_bytes, "task_bytes")
    run = _CURRENT.get()
    limit = _positive(window, "window") if window is not None else count() + 1
    if run is None or run.threads == 1 or getattr(_WORKER, "active", False):
        for item in items:
            yield function(item)
        return
    source = iter(items)
    pending = deque()
    exhausted = False
    try:
        while pending or not exhausted:
            while not exhausted and len(pending) < limit and run.reserve(task_bytes):
                try:
                    item = next(source)
                except StopIteration:
                    run.release(task_bytes)
                    exhausted = True
                    break
                except BaseException:
                    run.release(task_bytes)
                    raise
                try:
                    future = run.submit(function, item)
                except BaseException:
                    run.release(task_bytes)
                    raise
                pending.append(future)
                del item, future
            if pending:
                # Keep the reservation while the caller consumes the result.
                yield pending[0].result()
                pending.popleft()
                run.release(task_bytes)
            elif not exhausted:
                # Never wait for another map whose progress needs this caller.
                try:
                    item = next(source)
                except StopIteration:
                    exhausted = True
                    continue
                yield function(item)
                del item
    finally:
        for future in pending:
            future.cancel()
        wait(pending)
        run.release(len(pending) * task_bytes)
        pending.clear()
