"""Job D: adata against DuckDB on the text formats.

    python text_engines.py --file F --matrix layers/counts --dir D --tier T --out R.jsonl

Four comparisons on one store, each output written into D and deleted
after it is measured:

- MTX export: `adata export sparse` against DuckDB `COPY ... TO` a gzipped
  CSV, fed with Arrow batches of (row, col, value) read from the CSR arrays
  with h5py (the header goes in its own gzip member, which a reader joins).
- MTX import: `adata import sparse` against DuckDB `read_csv` + `ORDER BY`,
  streamed into a CSR X of a copy of the store with h5py.
- obs to CSV: `adata export dataframe obs` against DuckDB's anndata
  extension, `COPY (SELECT * FROM anndata_scan_obs(...))`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import resource
import shutil
import socket
import subprocess
import time
from pathlib import Path

import h5py
import numpy as np


def timed_child(cmd: list) -> dict:
    started = time.perf_counter()
    child = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    _, status, usage = os.wait4(child.pid, 0)
    err = child.stderr.read().decode(errors="replace")[-400:]
    return {"exit": os.waitstatus_to_exitcode(status),
            "wall_s": round(time.perf_counter() - started, 2),
            "cpu_s": round(usage.ru_utime + usage.ru_stime, 2),
            "max_rss_mb": round(usage.ru_maxrss / 1024), "stderr": err}


class Timer:
    def __enter__(self):
        self.before = resource.getrusage(resource.RUSAGE_SELF)
        self.started = time.perf_counter()
        return self

    def __exit__(self, *exc):
        after = resource.getrusage(resource.RUSAGE_SELF)
        self.wall = time.perf_counter() - self.started
        self.cpu = (after.ru_utime - self.before.ru_utime) + (after.ru_stime - self.before.ru_stime)

    def row(self) -> dict:
        return {"wall_s": round(self.wall, 2), "cpu_s": round(self.cpu, 2)}


def connect(threads: int, ext_dir: str, temp: Path):
    import duckdb

    return duckdb.connect(config={
        "threads": threads, "memory_limit": "32GB", "temp_directory": str(temp),
        "extension_directory": ext_dir, "autoinstall_known_extensions": False,
        "preserve_insertion_order": True,
    })


def coo_batches(path: str, matrix: str, entries: int = 1 << 23):
    """Arrow batches of 1-based (r, c, v) from a CSR group, in row order."""
    import pyarrow as pa

    with h5py.File(path, "r") as f:
        g = f[matrix]
        indptr = g["indptr"][...].astype(np.int64)
        data, indices = g["data"], g["indices"]
        n_rows = indptr.shape[0] - 1
        lo = 0
        nnz = int(indptr[-1])
        while lo < nnz:
            hi = min(nnz, lo + entries)
            first = int(np.searchsorted(indptr, lo, side="right")) - 1
            last = int(np.searchsorted(indptr, hi - 1, side="right")) - 1
            rows = np.repeat(np.arange(first, last + 1, dtype=np.int64),
                             np.diff(np.clip(indptr[first:last + 2], lo, hi)))
            yield pa.record_batch([
                pa.array(rows + 1),
                pa.array(indices[lo:hi].astype(np.int64) + 1),
                pa.array(data[lo:hi].astype(np.float64)),
            ], names=["r", "c", "v"])
            lo = hi
        return n_rows


def shape_of(path: str, matrix: str) -> tuple:
    with h5py.File(path, "r") as f:
        g = f[matrix]
        shape = g.attrs["shape"]
        return int(shape[0]), int(shape[1]), int(g["indptr"][-1])


def duckdb_export(path, matrix, target: Path, threads, ext_dir, temp) -> dict:
    import pyarrow as pa

    n_rows, n_cols, nnz = shape_of(path, matrix)
    schema = pa.schema([("r", pa.int64()), ("c", pa.int64()), ("v", pa.float64())])
    body = target.with_suffix(".body.gz")
    with Timer() as t:
        con = connect(threads, ext_dir, temp)
        reader = pa.RecordBatchReader.from_batches(schema, coo_batches(path, matrix))
        con.register("entries", reader)
        con.execute(f"COPY (SELECT r, c, v FROM entries) TO '{body}' "
                    "(FORMAT csv, DELIMITER ' ', HEADER false, COMPRESSION gzip)")
        with open(target, "wb") as out:
            out.write(gzip.compress(
                f"%%MatrixMarket matrix coordinate real general\n{n_rows} {n_cols} {nnz}\n".encode()))
            with open(body, "rb") as fh:
                shutil.copyfileobj(fh, out, 16 << 20)
        body.unlink()
    return {**t.row(), "bytes": target.stat().st_size}


def mtx_header_lines(path: Path) -> tuple:
    with gzip.open(path, "rt") as fh:
        count = 0
        for line in fh:
            count += 1
            if not line.startswith("%"):
                n_rows, n_cols, nnz = (int(x) for x in line.split())
                return count, n_rows, n_cols, nnz
    raise ValueError("no size line")


def duckdb_import(source, mtx: Path, target: Path, threads, ext_dir, temp) -> dict:
    """Parse and sort with DuckDB, stream the sorted entries into the CSR X
    of a copy of the store, as `adata import sparse` would leave it."""
    skip, n_rows, n_cols, nnz = mtx_header_lines(mtx)
    out = {}
    with Timer() as total:
        with Timer() as t:
            shutil.copyfile(source, target)
        out["copy_s"] = round(t.wall, 2)
        con = connect(threads, ext_dir, temp)
        query = (f"SELECT r - 1 AS r, c - 1 AS c, v FROM read_csv('{mtx}', delim=' ', "
                 f"header=false, skip={skip}, auto_detect=false, "
                 "columns={'r': 'BIGINT', 'c': 'BIGINT', 'v': 'DOUBLE'}) ORDER BY r, c")
        with Timer() as sort_t:
            stream = con.execute(query).to_arrow_reader(1 << 22)
        out["query_s"] = round(sort_t.wall, 2)
        with Timer() as write_t, h5py.File(target, "a") as f:
            dtype = f["X"]["data"].dtype if "X" in f and isinstance(f["X"], h5py.Group) else np.float32
            del f["X"]
            g = f.create_group("X")
            g.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0",
                            "shape": np.array([n_rows, n_cols])})
            kw = {"chunks": (51915,), "maxshape": (None,)}
            d = g.create_dataset("data", shape=(nnz,), dtype=dtype, **kw)
            ix = g.create_dataset("indices", shape=(nnz,), dtype=np.int64, **kw)
            counts = np.zeros(n_rows, dtype=np.int64)
            at = 0
            for batch in stream:
                r = batch.column("r").to_numpy()
                n = r.shape[0]
                d[at:at + n] = batch.column("v").to_numpy().astype(dtype)
                ix[at:at + n] = batch.column("c").to_numpy()
                counts += np.bincount(r, minlength=n_rows)
                at += n
            g.create_dataset("indptr", data=np.concatenate([[0], np.cumsum(counts)]))
        # The reader is lazy: what the query left undone shows up here.
        out["fetch_write_s"] = round(write_t.wall, 2)
    return {**total.row(), **out, "bytes": target.stat().st_size}


def duckdb_obs(source, target: Path, threads, ext_dir, python) -> dict:
    """In a child process: the anndata extension is published for DuckDB
    1.5.x only, so `python` is an interpreter with that DuckDB."""
    code = (
        "import duckdb;"
        f"c=duckdb.connect(config={{'threads':{threads},'extension_directory':{ext_dir!r},"
        "'autoinstall_known_extensions':False});c.execute('LOAD anndata');"
        f"c.execute(\"COPY (SELECT * FROM anndata_scan_obs('{source}')) TO '{target}' (HEADER)\")"
    )
    row = timed_child([python, "-c", code])
    return {**row, "bytes": target.stat().st_size if target.exists() else 0}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--file", required=True)
    p.add_argument("--matrix", default="X")
    p.add_argument("--dir", required=True)
    p.add_argument("--tier", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--adata", default="adata")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--duckdb-ext", default=os.environ.get("DUCKDB_EXT", ""))
    p.add_argument("--anndata-python", default=os.environ.get("DUCK15", "python"))
    args = p.parse_args()
    work = Path(args.dir)
    work.mkdir(parents=True, exist_ok=True)
    temp = work / "duckdb-temp"
    temp.mkdir(exist_ok=True)
    base = {"host": socket.gethostname(), "tier": args.tier, "file": args.file,
            "matrix": args.matrix, "threads": args.threads}

    def emit(row):
        with open(args.out, "a") as fh:
            fh.write(json.dumps({**base, **row}) + "\n")
        print(json.dumps(row), flush=True)

    def attempt(name, fn):
        try:
            emit({"trial": name, **fn()})
        except Exception as error:
            emit({"trial": name, "error": f"{type(error).__name__}: {error}"[:500]})

    adata_mtx = work / "adata.mtx.gz"
    duck_mtx = work / "duckdb.mtx.gz"
    attempt("export-mtx-adata", lambda: {
        **timed_child([args.adata, "export", "sparse", args.file, args.matrix, "-o", str(adata_mtx)]),
        "bytes": adata_mtx.stat().st_size if adata_mtx.exists() else 0})
    attempt("export-mtx-duckdb", lambda: duckdb_export(
        args.file, args.matrix, duck_mtx, args.threads, args.duckdb_ext, temp))
    duck_mtx.unlink(missing_ok=True)
    if adata_mtx.exists():
        imported = work / "imported.h5ad"
        attempt("import-mtx-adata", lambda: timed_child(
            [args.adata, "import", "sparse", args.file, "X", str(adata_mtx), "-o", str(imported),
             "--no-space-check"]))
        imported.unlink(missing_ok=True)
        attempt("import-mtx-duckdb", lambda: duckdb_import(
            args.file, adata_mtx, imported, args.threads, args.duckdb_ext, temp))
        imported.unlink(missing_ok=True)
        adata_mtx.unlink(missing_ok=True)
    obs_csv = work / "obs.csv"
    attempt("export-obs-adata", lambda: {
        **timed_child([args.adata, "export", "dataframe", args.file, "obs", "-o", str(obs_csv)]),
        "bytes": obs_csv.stat().st_size if obs_csv.exists() else 0})
    obs_csv.unlink(missing_ok=True)
    attempt("export-obs-duckdb", lambda: duckdb_obs(args.file, obs_csv, args.threads,
                                                     args.duckdb_ext, args.anndata_python))
    obs_csv.unlink(missing_ok=True)
    shutil.rmtree(temp, ignore_errors=True)


if __name__ == "__main__":
    main()
