"""A direct-I/O reader for uncompressed HDF5 datasets, opt-in.

On Lustre every library measured -- h5py, zarr over HDF5 chunks, DuckDB,
obstore -- reads an uncompressed h5ad at 260-500 MB/s, because each fetches
one chunk of a few hundred kilobytes at a time through the page cache.
Plain byte ranges of the same file, read past the page cache (O_DIRECT) in
16 MiB requests with 16 to 32 in flight from Python threads, reached 4-5
GB/s on every node, at a third of the CPU (`docs/reference/cluster-storage.md`).
This module reads that way.

What it reads, and what it leaves to h5py
-----------------------------------------
A dataset qualifies when its bytes on disk are its values as numpy holds
them: a dtype of kind `b`, `i`, `u` or `f` whose file type is the one numpy
would write (big-endian included), no filters, contiguous or chunked, one or
two dimensions, in a file opened `"r"` with HDF5's default driver and no
userblock. The file positions of its chunks are mapped once per dataset
(`ChunkMap`, from `chunk_iter` or `get_offset`), as runs of chunks that lie
one after another in the file, within `MAP_BYTES` for every open file
together; a chunk never written reads as the dataset's fill value.
Anything else raises `Unsupported`, and h5py reads it as before.

How it reads
------------
`DirectDataset.__getitem__` sends a step-1 slice along the first axis, taking
the remaining axes whole, to `read_rows`, the one entry point. The chunks the
rows lie in are coalesced into runs of adjacent file bytes, the runs cut into
`request_bytes` requests, and the requests read by a module-level pool of
`in_flight` threads with `os.preadv`, into buffers aligned to 4 KiB at file
offsets and lengths aligned to 4 KiB, as O_DIRECT needs. Where the rows are
one run in order (a contiguous dataset, a 1-D chunked one written in order,
a 2-D one chunked across its full width), the buffer is the result and
nothing is copied; otherwise the rows of each chunk the block holds are
read in segments of at most a request, and copied into place as they
arrive. Without O_DIRECT (macOS, or a filesystem that refuses it) the same
requests go through the page cache.

Memory
------
The reader's own memory is one fixed budget for the process,
`buffer_bytes` (256 MiB on Lustre, `ADATA_IO_BUFFER` to change it): reads in
flight, chunks waiting to be copied into place, and read-ahead waiting to be
used, together, whatever the size of the input; no buffer of its own is
larger than a request. The chunk maps are apart, within `MAP_BYTES`. The
block a command asked for is on top of both, as it is with h5py.

Read-ahead
----------
A dataset read in consecutive slices, `[a, b)` then `[b, c)`, has
`[c, c + (c - b))` read in the background, within half the budget, and the
next call served from it when it asks for those rows.

When it is used
---------------
Off by default (`--io h5py`). `--io auto` (or `ADATA_IO=auto`) uses it on
the filesystems `fsinfo.io_profile` names, Lustre and NFS; `--io direct`
uses it with Lustre's settings wherever the input is.
"""

from __future__ import annotations

import errno
import os
import re
import threading
import weakref
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

from adata.storage.fsinfo import LUSTRE, IOProfile, MiB, filesystem, io_profile

#: The alignment O_DIRECT needs of a read's buffer, file offset and length:
#: a page, and a 4K sector, on every system we run on.
ALIGN = 4096

#: The `--io` choices.
MODES = ("auto", "direct", "h5py")

#: The least `ADATA_IO_BUFFER` may be: two of the smallest requests.
MIN_BUFFER_BYTES = 1 * MiB

#: The most bytes between two chunks that a read goes through rather than
#: asking for each apart. HDF5 puts a node of its chunk index (2.6 KB for a
#: 2-D dataset) after every few dozen chunks; on Lustre another request
#: costs far more than reading past one.
GAP_BYTES = 256 * 1024

#: The most bytes the chunk maps of every open file hold together. A map
#: keeps one run (`RUN_BYTES`) for each stretch of chunks that lie one
#: after another in the file, so what it holds follows how the file was
#: written, not how large the dataset is: a dataset written in order is a
#: few runs, one of chunks never written none. A dataset whose map would
#: not fit is left to h5py.
MAP_BYTES = 64 * 1024 * 1024
RUN_BYTES = 24
_MAPS = {"bytes": 0}
_MAP_LOCK = threading.Lock()

#: Threads that run read-ahead. Each waits on the I/O pool, so they are
#: kept apart from it: an I/O thread never waits on another.
AHEAD_THREADS = 4


class Unsupported(Exception):
    """A dataset or file the reader does not handle: h5py reads it."""


# ---------------------------------------------------------------------------
# Settings


_SETTINGS: Dict[str, Any] = {"mode": None, "report": None}
_ANNOUNCED: set = set()


def set_mode(mode: Optional[str]) -> None:
    """Choose the reader for stores opened from now on: one of `MODES`, or
    None to follow `ADATA_IO` (h5py when it is unset)."""
    _SETTINGS["mode"] = None if mode is None else _checked_mode(mode, "--io")


def set_reporter(report: Optional[Callable[[str], None]]) -> None:
    """Where to say, once a run, that the reader is in use (the CLI's
    stderr); None to say nothing."""
    _SETTINGS["report"] = report
    _ANNOUNCED.clear()


def _checked_mode(mode: str, where: str) -> str:
    value = str(mode).strip().lower()
    if value not in MODES:
        raise ValueError(f"{where} must be one of auto, direct or h5py, not '{mode}'.")
    return value


def io_mode() -> str:
    """The reader chosen: `set_mode`'s, else `ADATA_IO`'s, else h5py."""
    if _SETTINGS["mode"] is not None:
        return _SETTINGS["mode"]
    value = os.environ.get("ADATA_IO", "").strip()
    return _checked_mode(value, "ADATA_IO") if value else "h5py"


_SIZE = re.compile(r"^\s*(\d+)\s*([kmgt]?)(i?b)?\s*$", re.IGNORECASE)
_UNITS = {"": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}


def parse_size(text: str) -> int:
    """Bytes in a size such as `256M`, `1G`, `512KiB` or `1048576`; a unit
    is a power of 1024."""
    match = _SIZE.match(str(text))
    if not match:
        raise ValueError(f"not a size: '{text}'")
    return int(match.group(1)) * _UNITS[match.group(2).lower()]


def buffer_override() -> Optional[int]:
    """`ADATA_IO_BUFFER` in bytes, or None when it is unset."""
    text = os.environ.get("ADATA_IO_BUFFER", "").strip()
    if not text:
        return None
    try:
        size = parse_size(text)
    except ValueError:
        raise ValueError(
            f"ADATA_IO_BUFFER must be a size such as 256M or 1G, not '{text}'."
        ) from None
    if size < MIN_BUFFER_BYTES:
        raise ValueError(f"ADATA_IO_BUFFER must be at least 1M, not '{text}'.")
    return size


def fit(profile: IOProfile) -> IOProfile:
    """`profile` with its request cut to half its buffer, in whole pages,
    so that a request always fits beside the read-ahead (`_Budget`)."""
    half = max(ALIGN, profile.buffer_bytes // 2 // ALIGN * ALIGN)
    request = max(ALIGN, min(profile.request_bytes, half) // ALIGN * ALIGN)
    return replace(profile, request_bytes=request, in_flight=max(1, int(profile.in_flight)))


def profile_for(path: os.PathLike) -> Tuple[Optional[IOProfile], str]:
    """How to read the file at `path`: `(profile, fstype)`, the profile None
    for h5py."""
    mode = io_mode()
    if mode == "h5py":
        return None, ""
    fstype = filesystem(path)
    profile = LUSTRE if mode == "direct" else io_profile(fstype)
    if profile is None:
        return None, fstype
    buffer = buffer_override()
    if buffer is not None:
        profile = replace(profile, buffer_bytes=buffer)
    return fit(profile), fstype


def size_text(nbytes: int) -> str:
    for unit, scale in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if nbytes >= scale and nbytes % scale == 0:
            return f"{nbytes // scale} {unit}"
    return f"{nbytes} B"


def describe(engine: "Engine") -> str:
    """The status line: the reader and its settings."""
    p = engine.profile
    how = "O_DIRECT" if engine.source.direct else "buffered"
    return (
        f"Reading HDF5 with adata's direct reader: {how}, "
        f"{size_text(p.request_bytes)} requests, {p.in_flight} in flight, "
        f"{size_text(p.buffer_bytes)} buffer (filesystem: {engine.fstype or 'unknown'})"
    )


def _announce(message: str) -> None:
    report = _SETTINGS["report"]
    if report is not None and message not in _ANNOUNCED:
        _ANNOUNCED.add(message)
        report(message)


# ---------------------------------------------------------------------------
# The budget and the threads, one of each for the process


class _Budget:
    """The bytes the reader holds of its own, against `limit`.

    Reads in flight and chunks awaiting their copy take what they need
    (`acquire`, waiting for room) and give it back when done; read-ahead
    takes room only if there is some, within half the limit (`try_ahead`),
    until its rows are used or dropped. A taker never waits while holding
    anything that only it can give back, and none takes more than half the
    limit, so the reads always make room for each other.
    """

    def __init__(self) -> None:
        self.limit = LUSTRE.buffer_bytes
        self.used = 0
        self.ahead = 0
        self._cond = threading.Condition()

    def set_limit(self, limit: int) -> None:
        with self._cond:
            self.limit = int(limit)
            self._cond.notify_all()

    def acquire(self, nbytes: int) -> int:
        """Wait for room for `nbytes` (at most half the limit); the bytes
        held, to give back to `release`."""
        with self._cond:
            held = max(1, min(int(nbytes), self.limit // 2))
            while self.used and self.used + held > self.limit:
                self._cond.wait()
            self.used += held
            return held

    def try_ahead(self, nbytes: int) -> bool:
        """Take room for `nbytes` of read-ahead, if there is some now."""
        with self._cond:
            if self.ahead + nbytes > self.limit // 2 or self.used + nbytes > self.limit:
                return False
            self.used += nbytes
            self.ahead += nbytes
            return True

    def release(self, nbytes: int, *, ahead: bool = False) -> None:
        with self._cond:
            self.used -= nbytes
            if ahead:
                self.ahead -= nbytes
            self._cond.notify_all()


_BUDGET = _Budget()
_POOLS: Dict[str, Any] = {"io": None, "io_size": 0, "ahead": None}
_POOL_LOCK = threading.Lock()


def _io_pool(threads: int) -> ThreadPoolExecutor:
    """The pool reads run on: at least `threads` threads, kept for the
    process."""
    with _POOL_LOCK:
        if _POOLS["io"] is None or _POOLS["io_size"] < threads:
            old = _POOLS["io"]
            _POOLS["io"] = ThreadPoolExecutor(threads, thread_name_prefix="adata-io")
            _POOLS["io_size"] = threads
            if old is not None:
                old.shutdown(wait=False)
        return _POOLS["io"]


def _ahead_pool() -> ThreadPoolExecutor:
    with _POOL_LOCK:
        if _POOLS["ahead"] is None:
            _POOLS["ahead"] = ThreadPoolExecutor(
                AHEAD_THREADS, thread_name_prefix="adata-readahead"
            )
        return _POOLS["ahead"]


# ---------------------------------------------------------------------------
# Byte ranges


def _open_direct(path: str) -> Optional[int]:
    """A descriptor of `path` opened with O_DIRECT, or None where there is no
    O_DIRECT (macOS) or the filesystem refuses it (EINVAL on tmpfs)."""
    flag = getattr(os, "O_DIRECT", None)
    if flag is None:
        return None
    try:
        return os.open(path, os.O_RDONLY | flag | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        return None


def _close_all(fds: List[int]) -> None:
    for fd in fds:
        try:
            os.close(fd)
        except OSError:  # pragma: no cover - already closed
            pass


class _Source:
    """The descriptors one file is read through: HDF5's own, through the page
    cache, and one past it when the profile asks and the system allows.

    `os.preadv` leaves a descriptor's offset alone, so reads share HDF5's
    with HDF5: a run holding many inputs open (`concat` holds up to 64)
    spends no more descriptors on the reader than O_DIRECT takes.
    """

    def __init__(self, path: str, profile: IOProfile, buffered: int) -> None:
        self.path = path
        self.profile = profile
        self.buffered = buffered
        owned: List[int] = []
        self._finalizer = weakref.finalize(self, _close_all, owned)
        self.direct_fd = _open_direct(path) if profile.direct else None
        if self.direct_fd is not None:
            owned.append(self.direct_fd)
            mine, theirs = os.fstat(self.direct_fd), os.fstat(buffered)
            if (mine.st_dev, mine.st_ino) != (theirs.st_dev, theirs.st_ino):
                self.close()
                raise Unsupported(f"'{path}' is no longer the file HDF5 opened")
        self.use_direct = self.direct_fd is not None

    @property
    def direct(self) -> bool:
        return self.use_direct

    def fd_for(self, offset: int, view: np.ndarray) -> int:
        """The descriptor to read `view` at `offset` with: O_DIRECT while the
        offset, the address and the length are all aligned."""
        if (
            self.use_direct
            and offset % ALIGN == 0
            and view.nbytes % ALIGN == 0
            and view.ctypes.data % ALIGN == 0
        ):
            return self.direct_fd
        return self.buffered

    def refuse_direct(self) -> None:
        """Read through the page cache from now on: the filesystem took
        O_DIRECT at open but refuses it on read."""
        self.use_direct = False

    def close(self) -> None:
        """Close what the reader opened; HDF5 closes its own."""
        self._finalizer()


def _aligned(nbytes: int) -> np.ndarray:
    """`nbytes` of uninitialised memory starting on a 4 KiB boundary."""
    raw = np.empty(int(nbytes) + ALIGN, dtype=np.uint8)
    shift = (-raw.ctypes.data) % ALIGN
    return raw[shift : shift + int(nbytes)]


def _read_request(source: _Source, view: np.ndarray, offset: int, need: int) -> int:
    """Fill `view` from the file at `offset`; the bytes read.

    A short read is retried for the rest. The file may end before the view
    does -- its length is rounded up to a page -- but not before `need`
    bytes. An O_DIRECT read past the end returns what there was, unaligned,
    and the rest is asked of the page cache, which says the file has ended.
    """
    total = int(view.nbytes)
    got = 0
    while got < total:
        part = view[got:]
        at = offset + got
        fd = source.fd_for(at, part)
        try:
            n = os.preadv(fd, [part], at)
        except OSError as error:
            if fd == source.direct_fd and error.errno == errno.EINVAL:
                source.refuse_direct()
                continue
            raise OSError(
                error.errno, f"Could not read '{source.path}' at byte {at}: {error.strerror}"
            ) from error
        if n <= 0:
            break
        got += n
    if got < need:
        raise OSError(
            errno.EIO,
            f"Could not read '{source.path}': it ends at byte {offset + got}, "
            f"before byte {offset + need}",
        )
    return got


def _request(source: _Source, view: np.ndarray, offset: int, need: int, held: int) -> None:
    try:
        _read_request(source, view, offset, need)
    finally:
        if held:
            _BUDGET.release(held)


class _Latch:
    """Runs `done` once every request of a run has arrived, then gives the
    run's bytes back to the budget."""

    def __init__(self, count: int, done: Callable[[], None], held: int) -> None:
        self.count = count
        self.done = done
        self.held = held
        self.failed = False
        self._lock = threading.Lock()

    def arrive(self, ok: bool) -> None:
        with self._lock:
            self.count -= 1
            self.failed = self.failed or not ok
            last = self.count == 0
        if not last:
            return
        try:
            if not self.failed:
                self.done()
        finally:
            self.done = None
            _BUDGET.release(self.held)


def _latched(source: _Source, view: np.ndarray, offset: int, need: int, latch: _Latch) -> None:
    ok = False
    try:
        _read_request(source, view, offset, need)
        ok = True
    finally:
        latch.arrive(ok)


def read_runs(
    source: _Source,
    runs: Sequence[Tuple[int, int]],
    *,
    on_run: Optional[Callable[[int, np.ndarray], None]] = None,
    reserved: bool = False,
) -> Optional[List[np.ndarray]]:
    """Read byte ranges `[start, end)` of a file, `request_bytes` at a time
    on the I/O pool.

    Without `on_run`, the bytes of each run, one buffer each: the caller's,
    each request holding room in the budget while it is in flight (none
    when `reserved`, for read-ahead, which holds room for all of it).
    With `on_run`, `on_run(i, bytes)` is called on an I/O thread once run
    `i` has arrived, and its buffer is dropped: the run holds room until
    then. An error in any request is raised here, once every request
    started has finished.
    """
    profile = source.profile
    step = profile.request_bytes
    pool = _io_pool(profile.in_flight)
    results: Optional[List[np.ndarray]] = [] if on_run is None else None
    futures: List[Future] = []
    try:
        for index, (start, end) in enumerate(runs):
            start, end = int(start), int(end)
            first = start - start % ALIGN
            last = -(-end // ALIGN) * ALIGN
            buffer = _aligned(last - first)
            wanted = buffer[start - first : end - first]
            pieces = [(at, min(at + step, last)) for at in range(first, last, step)]
            if on_run is None:
                results.append(wanted)
                for at, stop in pieces:
                    held = 0 if reserved else _BUDGET.acquire(stop - at)
                    futures.append(pool.submit(
                        _request, source, buffer[at - first : stop - first], at,
                        min(stop, end) - at, held,
                    ))
                continue
            held = _BUDGET.acquire(last - first)
            latch = _Latch(
                len(pieces),
                (lambda i=index, w=wanted: on_run(i, w)),
                held,
            )
            for at, stop in pieces:
                futures.append(pool.submit(
                    _latched, source, buffer[at - first : stop - first], at,
                    min(stop, end) - at, latch,
                ))
    finally:
        wait(futures)
    for future in futures:
        error = future.exception()
        if error is not None:
            raise error
    return results


# ---------------------------------------------------------------------------
# Datasets


def _prod(values: Sequence[int]) -> int:
    total = 1
    for value in values:
        total *= int(value)
    return total


class ChunkMap:
    """Where a dataset's rows lie in its file, built once per dataset.

    Raises `Unsupported` for a dataset the reader leaves to h5py.
    """

    def __init__(self, ds: h5py.Dataset, engine: "Engine") -> None:
        self.engine = engine
        self.name = ds.name
        shape = ds.shape
        if shape is None or len(shape) not in (1, 2):
            raise Unsupported("not one or two dimensions")
        dtype = ds.dtype
        if dtype.names is not None or dtype.subdtype is not None or dtype.kind not in "biuf":
            raise Unsupported(f"dtype {dtype}")
        if h5py.check_vlen_dtype(dtype) is not None:
            raise Unsupported("variable length")  # pragma: no cover - kind O
        ftype = ds.id.get_type()
        if ftype.get_size() != dtype.itemsize or ftype != h5py.h5t.py_create(dtype):
            # HDF5 converts on read: an int24, a custom float, an enum
            # other than bool. The bytes are not numpy's.
            raise Unsupported("file type is not numpy's")
        plist = ds.id.get_create_plist()
        if plist.get_nfilters():
            raise Unsupported("filtered")
        if plist.get_external_count():
            raise Unsupported("external storage")
        self.shape = tuple(int(n) for n in shape)
        # As h5py's arrays spell it: a native byte order is `=`, where
        # h5py's own dtype says `<`.
        self.dtype = np.dtype(dtype.str)
        self.itemsize = int(dtype.itemsize)
        self.rows = self.shape[0]
        self.row_bytes = _prod(self.shape[1:]) * self.itemsize
        layout = plist.get_layout()
        if layout == h5py.h5d.CONTIGUOUS:
            offset = ds.id.get_offset()
            if offset is None:
                raise Unsupported("never written")
            if ds.id.get_storage_size() < self.rows * self.row_bytes:
                raise Unsupported("storage smaller than the data")  # pragma: no cover
            self.contiguous = True
            self.offset = int(offset)
        elif layout == h5py.h5d.CHUNKED:
            self.contiguous = False
            self._map_chunks(ds)
        else:
            raise Unsupported("compact or virtual layout")

    def _map_chunks(self, ds: h5py.Dataset) -> None:
        """Runs of chunks adjacent in the file: `(first, address, count)`,
        `first` a chunk's index in the grid read row by row."""
        chunks = tuple(int(c) for c in ds.chunks)
        grid = tuple(-(-n // c) for n, c in zip(self.shape, chunks))
        chunk_bytes = _prod(chunks) * self.itemsize
        across = grid[1] if len(grid) > 1 else 1
        with _MAP_LOCK:
            room = (MAP_BYTES - _MAPS["bytes"]) // RUN_BYTES
        runs = np.empty((min(max(room, 1), 1024), 3), dtype=np.int64)
        state = {"n": 0, "first": -1, "at": -1, "count": 0, "refused": None}

        def flush() -> bool:
            n = state["n"]
            if state["count"] == 0:
                return True
            if n >= room:
                state["refused"] = "its chunk map would not fit in MAP_BYTES"
                return False
            nonlocal runs
            if n == runs.shape[0]:
                runs = np.concatenate([runs, np.empty_like(runs)])[: min(2 * n, room)]
            runs[n] = (state["first"], state["at"], state["count"])
            state["n"] = n + 1
            return True

        def visit(info: Any) -> Optional[bool]:
            if info.size != chunk_bytes or info.filter_mask:
                state["refused"] = "a chunk of an unexpected size"
                return True
            index = tuple(o // c for o, c in zip(info.chunk_offset, chunks))
            if not all(i < g for i, g in zip(index, grid)):
                return None  # beyond the dataset's extent
            linear = index[0] * across + (index[1] if len(index) > 1 else 0)
            count = state["count"]
            if (
                count
                and linear == state["first"] + count
                and info.byte_offset == state["at"] + count * chunk_bytes
            ):
                state["count"] = count + 1
                return None
            if not flush():
                return True
            state.update(first=linear, at=info.byte_offset, count=1)
            return None

        if all(grid):
            ds.id.chunk_iter(visit)
        if state["refused"] is None:
            flush()
        if state["refused"] is not None:
            raise Unsupported(state["refused"])
        runs = runs[: state["n"]]
        runs = runs[np.argsort(runs[:, 0], kind="stable")].copy()
        with _MAP_LOCK:
            if _MAPS["bytes"] + runs.nbytes > MAP_BYTES:
                raise Unsupported("its chunk map would not fit in MAP_BYTES")
            _MAPS["bytes"] += runs.nbytes
        self.map_bytes = runs.nbytes
        self.runs = runs
        self.chunks = chunks
        self.grid = grid
        self.across = across
        self.chunk_bytes = chunk_bytes
        self.fill = ds.fillvalue
        # Rows run on from one chunk into the next only where a chunk is
        # the full width of the array.
        self.full_width = len(chunks) == 1 or chunks[1] == self.shape[1]

    def addresses(self, first: int, last: int) -> np.ndarray:
        """The file address of each chunk `first` to `last - 1`, in the
        grid read row by row; -1 for one never written."""
        out = np.full(max(0, last - first), -1, dtype=np.int64)
        if not self.runs.size or last <= first:
            return out
        starts = self.runs[:, 0]
        i0 = max(0, int(np.searchsorted(starts, first, side="right")) - 1)
        i1 = int(np.searchsorted(starts, last, side="left"))
        for begin, at, count in self.runs[i0:i1].tolist():
            lo, hi = max(begin, first), min(begin + count, last)
            if hi > lo:
                out[lo - first : hi - first] = at + (np.arange(lo, hi) - begin) * self.chunk_bytes
        return out

    def release(self) -> None:
        """Give the map's bytes back to `MAP_BYTES`."""
        with _MAP_LOCK:
            _MAPS["bytes"] -= getattr(self, "map_bytes", 0)
        self.map_bytes = 0

    def result_bytes(self, start: int, stop: int) -> int:
        return max(0, stop - start) * self.row_bytes

    def fetch(self, start: int, stop: int, *, ahead: bool = False) -> np.ndarray:
        """Rows `[start, stop)`, as h5py would return them."""
        n = max(0, stop - start)
        shape = (n,) + self.shape[1:]
        if n == 0 or self.row_bytes == 0:
            return np.empty(shape, dtype=self.dtype)
        if self.contiguous:
            begin = self.offset + start * self.row_bytes
            return self._one_run(begin, begin + n * self.row_bytes, shape, ahead)
        height = self.chunks[0]
        k0, k1 = start // height, (stop - 1) // height
        if self.full_width:
            run = self.addresses(k0, k1 + 1)
            if (run >= 0).all() and (run.size == 1 or (np.diff(run) == self.chunk_bytes).all()):
                row_bytes = self.chunks[1] * self.itemsize if len(self.chunks) > 1 else self.itemsize
                begin = int(run[0]) + (start - k0 * height) * row_bytes
                return self._one_run(begin, begin + n * row_bytes, shape, ahead)
        return self._assemble(start, stop, shape, k0, k1)

    def _one_run(self, begin: int, end: int, shape: tuple, ahead: bool) -> np.ndarray:
        """Rows that are one run of the file, in order: read into the result."""
        buffer = read_runs(self.engine.source, [(begin, end)], reserved=ahead)[0]
        values = buffer.view(self.dtype).reshape(shape)
        # HDF5 does not align a dataset's bytes in its file; numpy, and
        # what it hands them to, expects them aligned in memory.
        return values if values.flags.aligned else values.copy()

    def _assemble(self, start: int, stop: int, shape: tuple, k0: int, k1: int) -> np.ndarray:
        """Rows from chunks out of order, or tiles: each chunk's part copied
        into place as its bytes arrive.

        Only the rows of each chunk that the block holds are read, a
        contiguous stretch of it, in segments of at most a request, and
        segments near each other in the file are read together. No buffer
        is larger than a request, whatever the size of a chunk, so what
        the budget counts is what is held.
        """
        out = np.empty(shape, dtype=self.dtype)
        height = self.chunks[0]
        width = self.chunks[1] if len(self.chunks) > 1 else 1
        span = self.engine.profile.request_bytes - 2 * ALIGN
        most = max(1, span // self.itemsize)  # elements a segment
        block = self.addresses(k0 * self.across, (k1 + 1) * self.across).reshape(-1, self.across)
        segments = []
        for (i, kc), where in np.ndenumerate(block):
            kr = k0 + i
            lo, hi = max(start, kr * height), min(stop, (kr + 1) * height)
            if where < 0:
                rows = slice(lo - start, hi - start)
                if len(self.chunks) == 1:
                    out[rows] = self.fill
                else:
                    out[rows, kc * width : min(self.shape[1], (kc + 1) * width)] = self.fill
                continue
            first, last = (lo - kr * height) * width, (hi - kr * height) * width
            for a in range(first, last, most):
                b = min(a + most, last)
                where = int(where)
                segments.append((where + a * self.itemsize, where + b * self.itemsize, kr, kc, a))
        segments.sort()
        # Pieces of segments in file order, spanning at most a request,
        # reading through any gap of up to `GAP_BYTES` between them.
        pieces: List[List[tuple]] = []
        for segment in segments:
            piece = pieces[-1] if pieces else None
            if (
                piece is not None
                and segment[0] - piece[-1][1] <= GAP_BYTES
                and segment[1] - piece[0][0] <= span
            ):
                piece.append(segment)
            else:
                pieces.append([segment])

        def place(index: int, data: np.ndarray) -> None:
            piece = pieces[index]
            origin = piece[0][0]
            for begin, end, kr, kc, element in piece:
                values = data[begin - origin : end - origin].view(self.dtype)
                self._put(out, values, kr, kc, element, start)

        if pieces:
            read_runs(
                self.engine.source, [(p[0][0], p[-1][1]) for p in pieces], on_run=place
            )
        return out

    def _put(
        self, out: np.ndarray, values: np.ndarray, kr: int, kc: int, element: int, start: int
    ) -> None:
        """Put `values`, a chunk's elements from `element` on in the order
        they are stored, where they belong in `out`, whose first row is
        `start`."""
        height = self.chunks[0]
        base = kr * height - start
        if len(self.chunks) == 1:
            out[base + element : base + element + values.size] = values
            return
        width = self.chunks[1]
        left = kc * width
        valid = min(self.shape[1], left + width) - left
        row, column = divmod(element, width)
        at = 0
        if column:
            # The rest of a row a segment before began.
            part = values[: width - column]
            hi = min(column + part.size, valid)
            if hi > column:
                out[base + row, left + column : left + hi] = part[: hi - column]
            at, row = part.size, row + 1
        whole = (values.size - at) // width
        if whole:
            tile = values[at : at + whole * width].reshape(whole, width)
            out[base + row : base + row + whole, left : left + valid] = tile[:, :valid]
            at, row = at + whole * width, row + whole
        if at < values.size:
            part = values[at:]
            hi = min(part.size, valid)
            out[base + row, left : left + hi] = part[:hi]


class _Stream:
    """A dataset's read-ahead: where the last read ended, and the rows read
    ahead of the next."""

    def __init__(self) -> None:
        self.end: Optional[int] = None
        self.pending: Optional[Tuple[int, int, Future, int]] = None

    def take(self, start: int, stop: int, stats: dict) -> Optional[np.ndarray]:
        """The rows `[start, stop)` from the read-ahead, or None."""
        pending, self.pending = self.pending, None
        if pending is None:
            return None
        first, last, future, held = pending
        if first <= start and stop <= last:
            try:
                rows = future.result()
            finally:
                _BUDGET.release(held, ahead=True)
            stats["hits"] += 1
            if (first, last) == (start, stop):
                return rows
            return rows[start - first : stop - first].copy()
        stats["misses"] += 1
        future.add_done_callback(lambda _: _BUDGET.release(held, ahead=True))
        return None

    def read_ahead(self, cmap: ChunkMap, start: int, stop: int) -> Optional[Future]:
        """Start reading rows `[start, stop)`, if the budget has room."""
        held = cmap.result_bytes(start, stop)
        if held <= 0 or not _BUDGET.try_ahead(held):
            return None
        try:
            future = _ahead_pool().submit(cmap.fetch, start, stop, ahead=True)
        except BaseException:  # pragma: no cover - a pool shut down at exit
            _BUDGET.release(held, ahead=True)
            raise
        self.pending = (start, stop, future, held)
        return future

    def drop(self) -> None:
        pending, self.pending = self.pending, None
        if pending is not None:
            wait([pending[2]])
            _BUDGET.release(pending[3], ahead=True)


class Engine:
    """The reader for one open file: its descriptors, its datasets' chunk
    maps, and their read-ahead."""

    def __init__(self, handle: h5py.File, path: str, profile: IOProfile, fstype: str) -> None:
        if not hasattr(os, "preadv"):  # pragma: no cover - Windows
            raise Unsupported("no os.preadv")
        if handle.mode != "r":
            raise Unsupported("not opened read-only")
        if handle.driver != "sec2":
            raise Unsupported(f"HDF5 driver {handle.driver}")
        if handle.userblock_size:
            raise Unsupported("a userblock")
        try:
            fd = int(handle.id.get_vfd_handle())
        except Exception as error:  # pragma: no cover - a driver without one
            raise Unsupported("no file descriptor") from error
        self.path = path
        self.profile = profile
        self.fstype = fstype
        self.source = _Source(path, profile, fd)
        self.maps: Dict[Any, Optional[ChunkMap]] = {}
        self.streams: Dict[ChunkMap, _Stream] = {}
        self.stats = {"hits": 0, "misses": 0}
        #: Read-ahead still running, used or not: waited for on close, so
        #: none reads a descriptor that has been closed.
        self.outstanding: set = set()
        self._lock = threading.Lock()
        _BUDGET.set_limit(profile.buffer_bytes)

    def chunk_map(self, ds: h5py.Dataset) -> Optional[ChunkMap]:
        """`ds`'s chunk map, built the first time it is read; None for a
        dataset the reader leaves to h5py (`Unsupported`), which is not
        asked again."""
        key = ds.id
        if key not in self.maps:
            try:
                self.maps[key] = ChunkMap(ds, self)
            except Unsupported:
                self.maps[key] = None
        return self.maps[key]

    def read(self, cmap: ChunkMap, start: int, stop: int) -> np.ndarray:
        with self._lock:
            stream = self.streams.setdefault(cmap, _Stream())
            rows = stream.take(start, stop, self.stats)
            if rows is None:
                rows = cmap.fetch(start, stop)
            if start == stream.end and start < stop < cmap.rows:
                future = stream.read_ahead(cmap, stop, min(cmap.rows, stop + (stop - start)))
                if future is not None:
                    self.outstanding.add(future)
                    future.add_done_callback(self.outstanding.discard)
            stream.end = stop
            return rows

    def close(self) -> None:
        with self._lock:
            for stream in self.streams.values():
                stream.drop()
            wait(list(self.outstanding))
            self.outstanding.clear()
            self.streams.clear()
            for cmap in self.maps.values():
                if cmap is not None:
                    cmap.release()
            self.maps.clear()
        self.source.close()


def read_rows(cmap: ChunkMap, start: int, stop: int) -> np.ndarray:
    """Rows `[start, stop)` of a dataset, exactly as `ds[start:stop]`
    returns them: the one entry point of every read the engine makes for a
    caller (`tests/perf_counters.py` counts it)."""
    return cmap.engine.read(cmap, int(start), int(stop))


def _row_range(args: Any, shape: Optional[tuple]) -> Optional[Tuple[int, int]]:
    """`(start, stop)` if `args` selects rows `[start, stop)` along the first
    axis, step 1, and every other axis whole; otherwise None."""
    if not shape:
        return None
    keys = args if isinstance(args, tuple) else (args,)
    if not keys:
        return 0, int(shape[0])
    first, rest = keys[0], keys[1:]
    if first is Ellipsis:
        return (0, int(shape[0])) if not rest else None
    if not isinstance(first, slice) or first.step not in (None, 1):
        return None
    named = [k for k in rest if k is not Ellipsis]
    if len(named) > len(shape) - 1 or sum(k is Ellipsis for k in rest) > 1:
        return None
    for key, extent in zip(named, shape[1:]):
        if not isinstance(key, slice) or key.indices(int(extent)) != (0, int(extent), 1):
            return None
    try:
        start, stop, _ = first.indices(int(shape[0]))
    except TypeError:
        return None
    return start, max(start, stop)


# ---------------------------------------------------------------------------
# h5py objects that read through the engine


def _wrap(obj: Any, engine: Engine) -> Any:
    if type(obj) is h5py.Dataset:
        wrapped = DirectDataset(obj.id)
    elif type(obj) is h5py.Group:
        wrapped = DirectGroup(obj.id)
    else:
        return obj
    wrapped._adata_engine = engine
    return wrapped


class _Wrapping:
    """Hands out members as the classes below, bound to the same engine:
    by `group[name]` and `group.get(name)` alike, and so by `values()`,
    `items()` and `visititems()`, which h5py builds on them."""

    _adata_engine: Engine

    def _get(self, name: Any, lapl: Any = None) -> Any:
        return _wrap(super()._get(name, lapl), self._adata_engine)

    def __getitem__(self, name: Any) -> Any:
        return _wrap(super().__getitem__(name), self._adata_engine)


class DirectGroup(_Wrapping, h5py.Group):
    """An h5py group whose datasets read through the engine."""


class DirectDataset(h5py.Dataset):
    """An h5py dataset whose row slices read through the engine.

    `ds[a:b]`, `ds[a:b, :]`, `ds[a:b, ...]`, `ds[:]`, `ds[...]` and `ds[()]`
    go to `read_rows`; anything else -- fancy indexing, a step, a column
    slice, a field, `astype` -- and every dataset the engine refuses goes to
    h5py.
    """

    _adata_engine: Engine

    def __getitem__(self, args: Any, new_dtype: Any = None) -> Any:
        if new_dtype is None:
            rows = _row_range(args, self.shape)
            if rows is not None:
                cmap = self._adata_engine.chunk_map(self)
                if cmap is not None:
                    return read_rows(cmap, *rows)
            return super().__getitem__(args)
        return super().__getitem__(args, new_dtype)


class DirectFile(_Wrapping, h5py.File):
    """An HDF5 file opened `"r"`, its datasets read through the engine."""

    def close(self) -> None:
        engine = self.__dict__.get("_adata_engine")
        try:
            if engine is not None:
                engine.close()
        finally:
            super().close()


def engine_of(obj: Any) -> Optional[Engine]:
    """The engine `obj` reads through, or None for h5py."""
    return getattr(obj, "_adata_engine", None)


def block_bytes(obj: Any, default: int) -> int:
    """The least a streamed block of `obj` should read: `default`, raised to
    half the engine's buffer when the engine reads it, so that each block
    keeps its requests in flight."""
    engine = engine_of(obj)
    if engine is None:
        return default
    return max(default, engine.profile.buffer_bytes // 2)


def open_file(path: os.PathLike, **kwargs: Any) -> h5py.File:
    """`h5py.File(path, "r", **kwargs)`, read through the engine when the
    chosen reader (`io_mode`) applies to the file: a `DirectFile` then,
    else a plain `h5py.File`."""
    profile, fstype = profile_for(path)
    handle = h5py.File(path, "r", **kwargs)
    if profile is None:
        return handle
    try:
        engine = Engine(handle, str(Path(path)), profile, fstype)
    except (Unsupported, OSError):
        # Whatever stops the reader leaves h5py, which opened the file.
        return handle
    except BaseException:
        handle.close()
        raise
    direct = DirectFile(handle.id)
    direct._adata_engine = engine
    _announce(describe(engine))
    return direct
