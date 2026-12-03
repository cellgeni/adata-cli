"""Job C: write engines into one directory of a storage tier.

    python io_write.py --dir D --tier T --out R.jsonl [--gb 8] [--trials ...] [--rounds N]

Each trial writes the same synthetic CSR-like pair -- float64 counts and
sorted int64 column indices, as the 55 GB store holds -- in blocks of 256
MiB, the way a streaming command fills an output. Two times are kept:
`write_s` to the end of the write and close, and `sync_s` for an fsync of
everything written after it, since a write that only reached the page
cache is not finished. The output is deleted after each trial.

The `-direct` trials set zarrs' `codec_pipeline.direct_io`, which writes
with O_DIRECT, past the page cache: on Lustre one node writes about four
times as fast that way, with a fraction of the CPU (Job F). `--rounds N`
runs the trials N times, each round in its own shuffled order.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import shutil
import socket
import time
from pathlib import Path

import h5py
import numpy as np

MiB = 1 << 20
BLOCK = 256 * MiB
#: anndata's h5py-guessed chunk for the 55 GB store's data and indices.
ANNDATA_CHUNK = 51915

TRIALS = {
    "h5py-anndata-chunks": ("h5py", {"chunks": ANNDATA_CHUNK, "compression": None}),
    "h5py-16M-chunks": ("h5py", {"chunks": 2 * MiB, "compression": None}),
    "h5py-gzip": ("h5py", {"chunks": ANNDATA_CHUNK, "compression": "gzip"}),
    "zarr2-512K-none": ("zarr", {"format": 2, "codec": "none", "pipeline": "default", "threads": 32}),
    "zarr3-shard-none-default": ("zarr", {"format": 3, "codec": "none", "pipeline": "default", "threads": 32}),
    "zarr3-shard-zstd-default": ("zarr", {"format": 3, "codec": "zstd", "pipeline": "default", "threads": 32}),
    "zarr3-shard-none-zarrs-t32": ("zarr", {"format": 3, "codec": "none", "pipeline": "zarrs", "threads": 32}),
    "zarr3-shard-zstd-zarrs-t1": ("zarr", {"format": 3, "codec": "zstd", "pipeline": "zarrs", "threads": 1}),
    "zarr3-shard-zstd-zarrs-t8": ("zarr", {"format": 3, "codec": "zstd", "pipeline": "zarrs", "threads": 8}),
    "zarr3-shard-zstd-zarrs-t32": ("zarr", {"format": 3, "codec": "zstd", "pipeline": "zarrs", "threads": 32}),
    "zarr3-shard-none-zarrs-t32-direct": ("zarr", {"format": 3, "codec": "none", "pipeline": "zarrs", "threads": 32, "direct": True}),
    "zarr3-shard-zstd-zarrs-t8-direct": ("zarr", {"format": 3, "codec": "zstd", "pipeline": "zarrs", "threads": 8, "direct": True}),
    "zarr3-shard-zstd-zarrs-t32-direct": ("zarr", {"format": 3, "codec": "zstd", "pipeline": "zarrs", "threads": 32, "direct": True}),
}


def blocks(total_bytes: int):
    """(data, indices) blocks of BLOCK bytes each, generated once and reused:
    what the engines see per block is realistic, and generating 8 GB of
    random numbers would cost more than writing it."""
    n = BLOCK // 8
    rng = np.random.default_rng(0)
    data = rng.geometric(0.4, n).astype(np.float64)
    indices = np.sort(rng.integers(0, 12288, (n // 2048, 2048)), axis=1).astype(np.int64).ravel()
    for _ in range(max(1, total_bytes // 2 // BLOCK)):
        yield data, indices


def fsync_tree(path: Path) -> None:
    files = [path] if path.is_file() else [Path(r) / f for r, _, fs in os.walk(path) for f in fs]
    for f in files:
        fd = os.open(f, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def write_h5py(target: Path, total: int, chunks: int, compression) -> int:
    kw = {"chunks": (chunks,), "maxshape": (None,)}
    if compression:
        kw.update(compression=compression, compression_opts=4)
    written = 0
    with h5py.File(target, "w", rdcc_nbytes=1 << 20) as f:
        d = f.create_dataset("data", shape=(0,), dtype="f8", **kw)
        i = f.create_dataset("indices", shape=(0,), dtype="i8", **kw)
        at = 0
        for data, indices in blocks(total):
            end = at + data.shape[0]
            d.resize((end,))
            i.resize((end,))
            d[at:end] = data
            i[at:end] = indices
            at = end
            written += data.nbytes + indices.nbytes
    return written


def write_zarr(target: Path, total: int, fmt: int, codec: str, pipeline: str, threads: int,
               direct: bool = False) -> int:
    import zarr

    n_total = (max(1, total // 2 // BLOCK) * BLOCK) // 8
    config = {"threading.max_workers": threads}
    if pipeline == "zarrs":
        config["codec_pipeline.path"] = "zarrs.ZarrsCodecPipeline"
        config["codec_pipeline.direct_io"] = direct
    written = 0
    with zarr.config.set(config):
        root = zarr.open_group(str(target), mode="w", zarr_format=fmt)
        kw: dict = {"shape": (n_total,), "chunks": (65536,)}
        if fmt == 3:
            kw["shards"] = (BLOCK // 8 // 8,)  # 32 MiB shards of 512 KiB chunks
            kw["compressors"] = None if codec == "none" else zarr.codecs.ZstdCodec(level=3)
        else:
            import numcodecs

            kw["compressors"] = None if codec == "none" else numcodecs.Zstd(level=3)
        d = root.create_array("data", dtype="f8", **kw)
        i = root.create_array("indices", dtype="i8", **kw)
        at = 0
        for data, indices in blocks(total):
            end = at + data.shape[0]
            d[at:end] = data
            i[at:end] = indices
            at = end
            written += data.nbytes + indices.nbytes
    return written


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--tier", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gb", type=float, default=8)
    p.add_argument("--trials", default=",".join(TRIALS))
    p.add_argument("--rounds", type=int, default=1)
    args = p.parse_args()
    root = Path(args.dir)
    root.mkdir(parents=True, exist_ok=True)
    total = int(args.gb * (1 << 30))
    # numpy asks for transparent huge pages on arrays of 4 MiB and more; on
    # a node whose memory is fragmented, each page fault then stalls in
    # compaction, and a write runs a hundred times slower, all of it in the
    # kernel. NUMPY_MADVISE_HUGEPAGE=0 turns that off; the row says which.
    base = {"host": socket.gethostname(), "tier": args.tier, "dir": str(root),
            "nproc": os.environ.get("LSB_DJOB_NUMPROC", str(os.cpu_count())),
            "numpy_hugepage": os.environ.get("NUMPY_MADVISE_HUGEPAGE", "default")}
    names = [t for t in args.trials.split(",") if t]
    runs = []
    for number in range(1, args.rounds + 1):
        order = list(names)
        if args.rounds > 1:
            random.Random(number).shuffle(order)
        runs += [(number, name) for name in order]
    for number, name in runs:
        engine, settings = TRIALS[name]
        target = root / (name + (".h5" if engine == "h5py" else ".zarr"))
        shutil.rmtree(target, ignore_errors=True) if target.is_dir() else target.unlink(missing_ok=True)
        row = {"trial": name, "engine": engine, **settings}
        if args.rounds > 1:
            row["round"] = number
        try:
            before = resource.getrusage(resource.RUSAGE_SELF)
            started = time.perf_counter()
            if engine == "h5py":
                nbytes = write_h5py(target, total, settings["chunks"], settings["compression"])
            else:
                nbytes = write_zarr(target, total, settings["format"], settings["codec"],
                                    settings["pipeline"], settings["threads"],
                                    settings.get("direct", False))
            wrote = time.perf_counter()
            fsync_tree(target)
            synced = time.perf_counter()
            after = resource.getrusage(resource.RUSAGE_SELF)
            files = 1 if target.is_file() else sum(len(fs) for _, _, fs in os.walk(target))
            disk = target.stat().st_size if target.is_file() else sum(
                (Path(r) / f).stat().st_size for r, _, fs in os.walk(target) for f in fs)
            row.update({
                "bytes": nbytes, "disk_bytes": disk, "files": files,
                "write_s": round(wrote - started, 2), "sync_s": round(synced - wrote, 2),
                "cpu_s": round((after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime), 2),
                "mb_s": round(nbytes / (synced - started) / 1e6, 1),
            })
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"[:500]
        finally:
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            else:
                target.unlink(missing_ok=True)
        with open(args.out, "a") as fh:
            fh.write(json.dumps({**base, **row}) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
