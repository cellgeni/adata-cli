"""Job B: read engines on one h5ad's X/data and X/indices.

    python io_read.py --file F --tier T --out R.jsonl [--anndata-slice S]
        [--duckdb-ext DIR] [--trials NAME,NAME,...]

Each trial reads its own region of the two arrays, so no trial reads bytes
an earlier one brought into the page or Lustre client cache; the whole file
is dropped from the cache before each trial as well. One JSON line per
trial: engine, settings, bytes, wall, CPU (all threads), MB/s.

Engines:
- `h5py`: today's path, `ds[lo:hi]` blocks.
- `zarr-pread`, `zarr-obstore`: the HDF5-chunk zarr view (`h5chunks.py`)
  at a given `async.concurrency` and block size.
- `duckdb-h5db`: DuckDB's h5db extension, `sum()` over an index range, at a
  given DuckDB thread count.
- `duckdb-anndata`: DuckDB's anndata extension scanning X of a small slice
  (it exposes X one column per gene, so only a slice is practical).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import socket
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5chunks  # noqa: E402

MiB = 1 << 20
GiB = 1 << 30

#: name -> (engine, settings). Order is the order they run.
TRIALS = {
    "h5py-32M": ("h5py", {"block": 32 * MiB}),
    "h5py-256M": ("h5py", {"block": 256 * MiB}),
    "zarr-pread-c1-32M": ("zarr-pread", {"concurrency": 1, "block": 32 * MiB}),
    "zarr-pread-c8-32M": ("zarr-pread", {"concurrency": 8, "block": 32 * MiB}),
    "zarr-pread-c32-32M": ("zarr-pread", {"concurrency": 32, "block": 32 * MiB}),
    "zarr-pread-c8-256M": ("zarr-pread", {"concurrency": 8, "block": 256 * MiB}),
    "zarr-pread-c32-256M": ("zarr-pread", {"concurrency": 32, "block": 256 * MiB}),
    "zarr-pread-c64-256M": ("zarr-pread", {"concurrency": 64, "block": 256 * MiB}),
    "zarr-pread-c64-1G": ("zarr-pread", {"concurrency": 64, "block": 1024 * MiB}),
    "zarr-obstore-c32-256M": ("zarr-obstore", {"concurrency": 32, "block": 256 * MiB}),
    "zarr-obstore-c64-1G": ("zarr-obstore", {"concurrency": 64, "block": 1024 * MiB}),
    "duckdb-h5db-t1": ("duckdb-h5db", {"threads": 1}),
    "duckdb-h5db-t8": ("duckdb-h5db", {"threads": 8}),
    "duckdb-h5db-t32": ("duckdb-h5db", {"threads": 32}),
}


def drop_cache(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except (OSError, AttributeError):
        pass
    if path.startswith("/lustre"):
        subprocess.run(["lfs", "ladvise", "-a", "dontneed", path],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def regions(path: str, n: int, cap: int) -> list:
    """`n` disjoint `(dataset, lo, hi)` element ranges across X/data and
    X/indices, each at most `cap` bytes."""
    with h5py.File(path, "r") as f:
        arrays = [(name, f[name].shape[0], f[name].dtype.itemsize)
                  for name in ("X/data", "X/indices")]
    per = -(-n // len(arrays))
    out = []
    for name, length, itemsize in arrays:
        step = min(cap // itemsize, length // per)
        for i in range(per):
            out.append((name, i * step, (i + 1) * step))
    return out[:n]


def read_h5py(path, name, lo, hi, block) -> int:
    with h5py.File(path, "r", rdcc_nbytes=1 << 20) as f:
        ds = f[name]
        step = max(1, block // ds.dtype.itemsize)
        total = 0
        for a in range(lo, hi, step):
            total += ds[a:min(hi, a + step)].nbytes
    return total


def read_zarr(path, name, lo, hi, block, concurrency, fetch) -> int:
    import zarr

    with zarr.config.set({"async.concurrency": concurrency}):
        z = h5chunks.open_array(path, name, fetch=fetch)
        step = max(1, block // z.dtype.itemsize)
        total = 0
        for a in range(lo, hi, step):
            total += z[a:min(hi, a + step)].nbytes
        z.store.close()
    return total


def _duckdb(ext_dir, threads):
    import duckdb

    con = duckdb.connect(config={"threads": threads, "extension_directory": ext_dir,
                                 "autoinstall_known_extensions": False})
    return con


def read_h5db(path, name, lo, hi, threads, ext_dir) -> int:
    con = _duckdb(ext_dir, threads)
    con.execute("LOAD h5db")
    col = name.rsplit("/", 1)[1]
    con.execute(
        f"SELECT sum({col}::DOUBLE) FROM h5_read(?, h5_index(), ?) "
        f"WHERE index >= {int(lo)} AND index < {int(hi)}",
        [path, "/" + name],
    ).fetchall()
    with h5py.File(path, "r") as f:
        return (hi - lo) * f[name].dtype.itemsize


def check(path) -> dict:
    """The zarr view reads what h5py reads, at the edges that matter."""
    out = {}
    with h5py.File(path, "r") as f:
        for name in ("X/data", "X/indices"):
            ds = f[name]
            z = h5chunks.open_array(path, name)
            n = ds.shape[0]
            c = ds.chunks[0] if ds.chunks else 1000
            spans = [(0, 10), (c - 5, c + 5), (n // 2, n // 2 + 3 * c + 7), (max(0, n - 10), n)]
            out[name] = all(np.array_equal(z[a:b], ds[a:b]) for a, b in spans)
            z.store.close()
    return out


def run_trial(path, engine, settings, region, ext_dir) -> dict:
    name, lo, hi = region
    drop_cache(path)
    before = resource.getrusage(resource.RUSAGE_SELF)
    started = time.perf_counter()
    if engine == "h5py":
        nbytes = read_h5py(path, name, lo, hi, settings["block"])
    elif engine in ("zarr-pread", "zarr-obstore"):
        nbytes = read_zarr(path, name, lo, hi, settings["block"], settings["concurrency"],
                           engine.split("-")[1])
    elif engine == "duckdb-h5db":
        nbytes = read_h5db(path, name, lo, hi, settings["threads"], ext_dir)
    else:
        raise ValueError(engine)
    wall = time.perf_counter() - started
    after = resource.getrusage(resource.RUSAGE_SELF)
    cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    return {"dataset": name, "lo": lo, "hi": hi, "bytes": nbytes, "wall_s": round(wall, 3),
            "cpu_s": round(cpu, 3), "mb_s": round(nbytes / wall / 1e6, 1)}


def anndata_scan(path, ext_dir, threads, timeout, python) -> dict:
    """DuckDB's anndata extension over X of `path`, in a child process so a
    scan that runs away can be cut off. The extension is published for
    DuckDB 1.5.x only, so `python` is an interpreter with that DuckDB."""
    code = (
        "import duckdb,sys,time;"
        f"c=duckdb.connect(config={{'threads':{threads},'extension_directory':{ext_dir!r},"
        "'autoinstall_known_extensions':False});c.execute('LOAD anndata');"
        "t=time.perf_counter();"
        f"n=c.execute('SELECT count(*) FROM anndata_scan_x(?)',[{path!r}]).fetchone()[0];"
        "print(n, time.perf_counter()-t)"
    )
    started = time.perf_counter()
    try:
        done = subprocess.run([python, "-c", code], capture_output=True, text=True,
                              timeout=timeout)
        return {"exit": done.returncode, "wall_s": round(time.perf_counter() - started, 2),
                "stdout": done.stdout.strip()[-500:], "stderr": done.stderr.strip()[-500:]}
    except subprocess.TimeoutExpired:
        return {"exit": "timeout", "wall_s": timeout}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--file", required=True)
    p.add_argument("--tier", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--trials", default=",".join(TRIALS))
    p.add_argument("--region-cap", type=int, default=3 * GiB)
    p.add_argument("--duckdb-ext", default=os.environ.get("DUCKDB_EXT", ""))
    p.add_argument("--anndata-slice")
    p.add_argument("--anndata-timeout", type=int, default=3600)
    p.add_argument("--anndata-python", default=os.environ.get("DUCK15", sys.executable))
    args = p.parse_args()

    names = [t for t in args.trials.split(",") if t]
    base = {"host": socket.gethostname(), "tier": args.tier, "file": args.file,
            "nproc": os.environ.get("LSB_DJOB_NUMPROC", str(os.cpu_count()))}

    def emit(row):
        with open(args.out, "a") as fh:
            fh.write(json.dumps({**base, **row}) + "\n")
        print(json.dumps(row), flush=True)

    emit({"trial": "check", "matches_h5py": check(args.file)})
    spans = regions(args.file, len(names), args.region_cap)
    for name, region in zip(names, spans):
        engine, settings = TRIALS[name]
        try:
            row = run_trial(args.file, engine, settings, region, args.duckdb_ext)
        except Exception as error:  # keep going: one engine failing is a result too
            row = {"error": f"{type(error).__name__}: {error}"[:500]}
        emit({"trial": name, "engine": engine, **settings, **row})
    if args.anndata_slice:
        for threads in (1, 32):
            emit({"trial": f"duckdb-anndata-t{threads}", "engine": "duckdb-anndata",
                  "threads": threads, "file_bytes": os.path.getsize(args.anndata_slice),
                  **anndata_scan(args.anndata_slice, args.duckdb_ext, threads,
                                 args.anndata_timeout, args.anndata_python)})


if __name__ == "__main__":
    main()
