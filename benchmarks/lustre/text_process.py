"""Job T prototype: CSV and sparse MTX formatting in spawned processes.

Benchmark-only, HDF5-only. No live store is passed to a child; each opens
the same checked file read-only. The parent owns the staged output. Use
the same --chunk for the reference CLI when comparing MTX text: its float
format is chosen per source block. Startup, reads and transport are part
of the measured command, not precomputed inputs to a formatting kernel.
"""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import closing, contextmanager
import csv
import io
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from adata.core.recast import describe
from adata.elements import spec
from adata.elements.read import (
    _format_values, categories_dataset, chunk_bytes, dataframe_columns,
    element_len, resolve_index,
)
from adata.formats import mtx, textio
from adata.storage import is_dataset, is_group, open_store
from adata.util import workers
from adata.util.path import check_output
from adata.util.staging import check_free_space, disk_size, staged_outputs

ENVIRONMENT = {
    "ADATA_THREADS": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "NUMPY_MADVISE_HUGEPAGE": "0",
}


def stamp(path):
    info = Path(path).stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def unchanged(path, expected):
    if stamp(path) != expected:
        raise ValueError("The input changed during the process-formatting probe.")


@contextmanager
def serial_children():
    previous = {name: os.environ.get(name) for name in ENVIRONMENT}
    os.environ.update(ENVIRONMENT)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def checked_array(array, selection, rows, budget):
    if not is_dataset(array) or len(array.shape) != 1:
        raise ValueError("The process probe needs one-dimensional arrays.")
    if max(chunk_bytes(array), rows * array.dtype.itemsize) > budget // 8:
        raise ValueError("A source array exceeds the probe task allowance; reduce --chunk or increase --budget-mib.")
    return np.asarray(array[selection])


def column_text(frame, name, lo, hi, budget):
    obj = frame[name]
    categorical = (is_group(obj) and "codes" in obj) or (is_dataset(obj) and "categories" in obj.attrs)
    if categorical:
        codes = checked_array(obj["codes"] if is_group(obj) else obj, slice(lo, hi), hi - lo, budget)
        labels = categories_dataset(obj, frame)
        valid = np.unique(codes[(codes >= 0) & (codes < labels.shape[0])])
        raw = checked_array(labels, valid, len(valid), budget) if valid.size else np.array([], dtype=str)
        decoded = _format_values(raw)
        # Cache only labels used by this row block, never the whole dictionary.
        found = dict(zip(valid.tolist(), decoded))
        values = [found.get(int(code), "") for code in codes]
    elif is_group(obj):
        raw = checked_array(obj["values"], slice(lo, hi), hi - lo, budget)
        mask = checked_array(obj["mask"], slice(lo, hi), hi - lo, budget)
        values = ["" if absent else value for absent, value in zip(mask, _format_values(raw))]
    else:
        values = _format_values(checked_array(obj, slice(lo, hi), hi - lo, budget))
    held = sum(128 + 4 * len(value) for value in values)
    if held > budget // 8:
        raise ValueError("Decoded column text exceeds the probe allowance; reduce --chunk.")
    return values, held


def csv_block(root, task, budget):
    path, names, lo, hi = task
    columns, held = [], 0
    for name in names:
        values, cost = column_text(root[path], name, lo, hi, budget)
        held += cost
        if held > budget // 4:
            raise ValueError("The CSV row block exceeds the probe allowance; reduce --chunk.")
        columns.append(values)
    text = io.StringIO(newline="")
    csv.writer(text, lineterminator="\n").writerows(zip(*columns))
    payload = text.getvalue().encode("utf-8")
    if len(payload) > budget // 8:
        raise ValueError("The formatted CSV block exceeds the probe allowance; reduce --chunk.")
    return payload


def mtx_tasks(group, path, chunk, budget):
    pointer = group["indptr"]
    lo, majors = 0, pointer.shape[0] - 1
    while lo < majors:
        stop = min(lo + chunk, majors)
        pointers = checked_array(pointer, slice(lo, stop + 1), stop + 1 - lo, budget)
        if np.any(np.diff(pointers) < 0):
            raise ValueError("The sparse pointer is not monotonic.")
        hi = int(np.searchsorted(pointers, pointers[0] + mtx.EXPORT_BLOCK_ENTRIES, side="right")) - 1
        hi = min(max(hi, 1), stop - lo)
        start, end = int(pointers[0]), int(pointers[hi])
        if end > start:
            if (end - start) * mtx.FORMAT_ENTRY_BYTES > budget // 2:
                raise ValueError("A matrix block exceeds the probe allowance; reduce --chunk or increase --budget-mib.")
            yield path, lo, lo + hi, start, end
        lo += hi


def mtx_block(root, task, budget):
    path, lo, hi, start, end = task
    group = root[path]
    pointer = checked_array(group["indptr"], slice(lo, hi + 1), hi + 1 - lo, budget)
    minor = checked_array(group["indices"], slice(start, end), end - start, budget).astype(np.int64)
    values = checked_array(group["data"], slice(start, end), end - start, budget)
    if int(pointer[0]) != start or int(pointer[-1]) != end or np.any(np.diff(pointer) < 0):
        raise ValueError("The sparse pointer changed while reading a block.")
    major = np.repeat(np.arange(lo, hi, dtype=np.int64), np.diff(pointer))
    rows, cols = (major, minor) if spec.encoding_type(group) == spec.CSR_MATRIX else (minor, major)
    return textio.format_rows([rows + 1, cols + 1], values)


def child(connection, source, expected, mode, budget, gzipped):
    """Top-level spawn target. All HDF5 handles belong to this process."""
    try:
        unchanged(source, expected)
        with workers.configure(1), open_store(source, "r", require_anndata=False) as store:
            unchanged(source, expected)
            while True:
                task = connection.recv()
                if task is None:
                    break
                unchanged(source, expected)
                payload = (csv_block if mode == "csv" else mtx_block)(store.root, task, budget)
                if len(payload) > budget // 8:
                    raise ValueError("A result exceeds the process probe allowance.")
                if gzipped:
                    payload = textio.gzip_member(payload)
                unchanged(source, expected)
                connection.send((True, payload))
                del payload
    except BaseException as error:
        try:
            connection.send((False, f"{type(error).__name__}: {error}"[:4096]))
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        connection.close()


def process_blocks(tasks, *, source, expected, mode, processes, budget, gzipped):
    """One live task/result per child; consume results in submission order."""
    context, active, pending = mp.get_context("spawn"), [], deque()
    iterator = iter(tasks)
    finished = False
    try:
        with serial_children():
            for _ in range(processes):
                task = next(iterator, None)
                if task is None:
                    break
                parent, worker = context.Pipe()
                process = context.Process(target=child, args=(worker, source, expected, mode, budget, gzipped))
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    worker.close()
                    raise
                worker.close()
                active.append((parent, process))
                parent.send(task)
                pending.append(parent)
        while pending:
            connection = pending.popleft()
            try:
                ok, result = connection.recv()
            except (EOFError, OSError) as error:
                raise RuntimeError("A formatting process exited without returning its block.") from error
            if not ok:
                raise RuntimeError(f"Formatting process failed: {result}")
            yield result
            del result
            task = next(iterator, None)
            connection.send(task)
            if task is not None:
                pending.append(connection)
        finished = True
    finally:
        for connection, process in active:
            connection.close()
            if not finished and process.is_alive():
                process.terminate()
        for _, process in active:
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join(5)
            process.close()


def run(source, path, target, *, mode="csv", processes=4, chunk=128, budget=128 << 20, space_check=True):
    source, target = Path(source), Path(target)
    check_output(target, [source], store=False)
    if not source.is_file():
        raise ValueError("The process prototype currently accepts HDF5 files only.")
    if chunk < 1 or budget < 1 << 20 or mode not in ("csv", "mtx"):
        raise ValueError("Use a positive chunk, at least 1 MiB, and csv or mtx mode.")
    processes = workers.thread_count(processes)
    per_task = budget // processes
    expected = stamp(source)
    gzipped = mode == "mtx" and target.suffix == ".gz"
    with staged_outputs([target]) as (temp,):
        check_free_space(target, lambda: 4 * disk_size(source), check=space_check)
        with open_store(source, "r", require_anndata=False) as store:
            unchanged(source, expected)
            group = store.root[path]
            header = io.BytesIO()
            if mode == "csv":
                index, name = resolve_index(group)
                names = [name, *dataframe_columns(group, name)]
                if sum(128 + 4 * len(n) for n in names) > per_task // 8:
                    raise ValueError("The CSV header exceeds the process probe allowance.")
                text = io.StringIO(newline="")
                csv.writer(text, lineterminator="\n").writerow(names)
                header.write(text.getvalue().encode("utf-8"))
                rows = element_len(index)
                tasks = ((path, names, lo, min(lo + chunk, rows)) for lo in range(0, rows, chunk))
            else:
                matrix = describe(group)
                if not matrix.sparse:
                    raise ValueError("The MTX process prototype needs a CSR or CSC matrix.")
                mtx.check_sparse(matrix)
                mtx.write_header(header, field=mtx.mtx_field(matrix.dtype), n_rows=matrix.shape[0],
                                 n_cols=matrix.shape[1], nnz=matrix.nnz, comments=["% generated by adata-cli"])
                tasks = mtx_tasks(group, path, chunk, per_task)
            with open(temp, "wb") as output:
                output.write(textio.gzip_member(header.getvalue()) if gzipped else header.getvalue())
                blocks = process_blocks(tasks, source=source, expected=expected, mode=mode,
                                        processes=processes, budget=per_task, gzipped=gzipped)
                with closing(blocks):
                    for payload in blocks:
                        output.write(payload)
            unchanged(source, expected)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["csv", "mtx"])
    parser.add_argument("source", type=Path)
    parser.add_argument("path")
    parser.add_argument("--output", "-o", type=Path, required=True)
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--budget-mib", type=int, default=128)
    parser.add_argument("--no-space-check", action="store_true")
    args = parser.parse_args()
    run(args.source, args.path, args.output, mode=args.mode, processes=args.processes,
        chunk=args.chunk, budget=args.budget_mib << 20, space_check=not args.no_space_check)


if __name__ == "__main__":
    main()
