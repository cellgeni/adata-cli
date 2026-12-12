"""Job S's runner: one timed command, its JSONL row, and its output's equivalence.

    python run_s.py run --results RUNS.jsonl --log RUN.log --workdir DIR --output OUT \
        --input IN [--input IN2] [--field ...] -- adata ...
    python run_s.py facts --store STORE --matrix X

`run`, in order:
1. makes the run's folder (fresh: the driver names it after the run) and
   removes any earlier output;
2. flushes dirty pages (`sync`), so the previous run's writes are not
   charged to this one, and drops each input from the page cache with
   `measure.drop_cache` (best effort; the row records what worked);
3. times the command with `measure_tree.measure`: wall, user and system
   CPU, the sampled peak RSS of its whole process tree, the exact peak of
   its largest process, and the peak disk allocated in the run's folder,
   which holds the output, its staging copy and any scratch (TMPDIR points
   there too);
4. measures the output, then describes it with `equivalence.manifest` and
   compares it with the job's reference for the workload: the first
   baseline run's output. That run writes the reference. A difference is
   saved, with both manifests' lines, beside the rows;
5. deletes the run's folder (unless --keep) and appends the row.

ADATA_IO, ADATA_IO_BUFFER and ADATA_THREADS are removed from the command's
environment: h5py is the reader for both builds, and the candidate's
worker count is the `--threads` the driver passes, nothing inherited.

`facts` prints, as shell assignments, what the driver needs to know about
an input store to build its commands: X's encoding and dtypes, the dtype a
recast moves X to, the other sparse layout, and the matrix the MTX
workloads export.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

import equivalence
import measure
import measure_tree

#: How the candidate reports a --threads request capped by the CPUs a job has.
REPORTED = re.compile(r"Using (\d+) worker threads")
#: Variables that would change which reader runs or how many workers start.
CLEARED = ("ADATA_IO", "ADATA_IO_BUFFER", "ADATA_THREADS")


def identity(path: Path) -> dict:
    """An input's path, bytes and modification time, to tie a row to its input."""
    info = path.stat()
    size, files = measure.size_of([path])
    return {"path": str(path), "bytes": size, "files": files, "mtime_ns": info.st_mtime_ns,
            "inode": info.st_ino}


def allocated(path: Path) -> int:
    if path.is_dir():
        return measure_tree.allocated_bytes(path)
    try:
        return path.lstat().st_blocks * 512
    except FileNotFoundError:
        return 0


def sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args) -> int:
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise SystemExit("run_s.py run: no command given after --")
    workdir, output, log = Path(args.workdir), Path(args.output), Path(args.log)
    workdir.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    measure.remove(output)
    inputs = [Path(p) for p in args.input]

    if args.no_drop:
        dropped = "skipped"
    else:
        os.sync()
        dropped = ",".join(measure.drop_cache(p) for p in inputs) or "none"

    for name in CLEARED:
        os.environ.pop(name, None)
    os.environ["TMPDIR"] = str(workdir)
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    timed = list(command)
    if args.profile:
        # The build's own interpreter, so the profile sees that build. 10 ms
        # samples of wall time: waiting on storage shows in the frame that
        # waits. The .pyisession extension picks pyinstrument's session format.
        timed = [args.python, "-m", "pyinstrument", "--outfile", args.profile,
                 "--interval", "0.01", *command]
    result = measure_tree.measure(timed, log=log, scratch=workdir, interval=args.interval)
    if args.profile and Path(args.profile).exists():
        # --show-all: adata is installed in site-packages, which pyinstrument hides.
        subprocess.run([args.python, "-m", "pyinstrument", "--load", args.profile,
                        "--renderer", "text", "--show-all", "--no-color", "--no-unicode",
                        "--outfile", str(Path(args.profile).with_suffix(".txt"))],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    out_bytes, out_files = measure.size_of([output])
    fields = {key: value for key, value in (f.split("=", 1) for f in args.field)}
    fields.update(workload=args.workload, variant=args.variant)
    row = {
        "time": started_at, "run_id": args.run_id, "purpose": args.purpose,
        "host": socket.gethostname(), "lsf_job": os.environ.get("LSB_JOBID"),
        "slots": os.environ.get("LSB_DJOB_NUMPROC"),
        "cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        **fields,
        "threads_reported": None,
        "inputs": [identity(p) for p in inputs],
        "sources": [identity(Path(p)) for p in args.source],
        "cache_drop": dropped,
        "deps_sha256": sha256(Path(args.freeze)) if args.freeze else None,
        "exit": result["exit"],
        "wall_s": round(result["wall_s"], 3),
        "user_s": round(result["user_s"], 3),
        "sys_s": round(result["sys_s"], 3),
        "cpu_s": round(result["cpu_s"], 3),
        "peak_tree_rss_bytes": result["sampled_peak_tree_rss_bytes"],
        "peak_processes": result["sampled_peak_processes"],
        "max_rss_bytes": result["max_rss_bytes"],
        "rss_samples": result["rss_samples"],
        "rss_interval_s": result["rss_interval_s"],
        "rss_complete": result["rss_complete"],
        "rss_errors": result["rss_errors"],
        "peak_scratch_bytes": result["sampled_peak_disk_bytes"],
        "peak_added_scratch_bytes": result["sampled_peak_added_disk_bytes"],
        "output": output.name,
        "output_bytes": out_bytes,
        "output_files": out_files,
        "output_allocated_bytes": allocated(output),
        "digest": None, "equivalent": None, "reference": None, "differences": [],
        "log": str(log),
        "command": command,
    }
    try:
        found = REPORTED.findall(log.read_text(errors="replace"))
        row["threads_reported"] = int(found[-1]) if found else None
    except OSError:
        pass

    if not args.no_digest and result["exit"] == 0 and (output.exists() or output.is_symlink()):
        check_started = time.perf_counter()
        m = equivalence.manifest(output)
        row["digest"] = equivalence.digest(m)
        if m.get("kind") == "text" and "integer_text" in m:
            row["integer_text"] = m["integer_text"]
        refdir = Path(args.reference_dir)
        refdir.mkdir(parents=True, exist_ok=True)
        ref_path = refdir / f"{args.workload}.json.gz"
        here = {"run_id": args.run_id, **fields}
        if ref_path.exists():
            ref = equivalence.load(ref_path)
            lines = equivalence.diff(ref["manifest"], m)
            row["equivalent"] = not lines
            row["reference"] = ref["run"]["run_id"]
            row["reference_digest"] = ref["digest"]
            row["differences"] = lines[:20]
            if lines:
                Path(args.digest_dir).mkdir(parents=True, exist_ok=True)
                equivalence.save(m, Path(args.digest_dir) / f"{args.run_id}.json.gz",
                                 digest=row["digest"], run=here, reference=ref["run"],
                                 differences=lines)
        elif args.variant == args.baseline_variant:
            # The first baseline output of the workload in this job is the
            # reference every later run, the baseline's own included, is held to.
            equivalence.save(m, ref_path, digest=row["digest"], run=here)
            row["equivalent"] = True
            row["reference"] = args.run_id
            row["reference_digest"] = row["digest"]
        row["check_s"] = round(time.perf_counter() - check_started, 3)

    if not args.keep:
        measure.remove(workdir)
    results = Path(args.results)
    results.parent.mkdir(parents=True, exist_ok=True)
    with open(results, "a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
    print(" ".join(f"{k}={row.get(k)}" for k in
                   ("run_id", "workload", "tier", "variant", "exit", "wall_s", "equivalent")))
    return result["exit"]


def facts(args) -> int:
    import h5py
    import numpy as np

    def attr(obj, name):
        value = obj.attrs.get(name)
        return value.decode() if isinstance(value, bytes) else (None if value is None else str(value))

    def describe(f, path, prefix):
        out = {}
        obj = f.get(path)
        if obj is None:
            out[f"{prefix}_ENCODING"] = "missing"
            return out
        encoding = attr(obj, "encoding-type") or ("array" if isinstance(obj, h5py.Dataset) else "")
        out[f"{prefix}_ENCODING"] = encoding
        data = obj["data"] if isinstance(obj, h5py.Group) and "data" in obj else obj
        if isinstance(data, h5py.Dataset):
            out[f"{prefix}_DTYPE"] = str(data.dtype)
            out[f"{prefix}_NNZ"] = str(data.shape[0]) if isinstance(obj, h5py.Group) else ""
        if isinstance(obj, h5py.Group) and "indices" in obj:
            out[f"{prefix}_INDICES_DTYPE"] = str(obj["indices"].dtype)
        return out

    with h5py.File(args.store, "r") as f:
        values = {**describe(f, "X", "X"), **describe(f, args.matrix, "M")}
    dtype = np.dtype(values.get("X_DTYPE", "float32"))
    # A recast always changes something: float64 narrows to float32, float32
    # widens to float64, and integers go to float32.
    values["CAST_DTYPE"] = "float64" if (dtype.kind == "f" and dtype.itemsize == 4) else "float32"
    values["OTHER_LAYOUT"] = {"csr_matrix": "csc", "csc_matrix": "csr"}.get(values["X_ENCODING"], "")
    for key, value in values.items():
        print(f"{key}={shlex.quote(value)}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    one = sub.add_parser("run", help="time one command and append its row")
    one.add_argument("--results", required=True, help="the JSONL file rows are appended to")
    one.add_argument("--log", required=True, help="the command's own stdout and stderr")
    one.add_argument("--workdir", required=True, help="the run's folder: output, staging and scratch")
    one.add_argument("--output", required=True)
    one.add_argument("--input", action="append", default=[], help="read by the command: cache dropped")
    one.add_argument("--source", action="append", default=[],
                     help="what a staged input was copied from, recorded beside it")
    one.add_argument("--field", action="append", default=[], metavar="KEY=VALUE",
                     help="recorded in the row as given (round, tier, variant, commit, ...)")
    one.add_argument("--run-id", required=True)
    one.add_argument("--purpose", default="timed", help="timed, prep, stage or profile")
    one.add_argument("--workload", default="")
    one.add_argument("--variant", default="")
    one.add_argument("--baseline-variant", default="base")
    one.add_argument("--freeze", help="the build's `uv pip freeze`, hashed into the row")
    one.add_argument("--reference-dir", default=".")
    one.add_argument("--digest-dir", default=".")
    one.add_argument("--keep", action="store_true", help="keep the output (prep and staging)")
    one.add_argument("--no-digest", action="store_true")
    one.add_argument("--no-drop", action="store_true")
    one.add_argument("--profile", help="run under pyinstrument, saving the session here")
    one.add_argument("--python", default=sys.executable, help="the build's interpreter, for --profile")
    one.add_argument("--interval", type=float, default=0.1, help="RSS sampling interval, seconds")
    one.add_argument("command", nargs=argparse.REMAINDER)
    two = sub.add_parser("facts", help="shell assignments describing an input store")
    two.add_argument("--store", required=True)
    two.add_argument("--matrix", default="X")
    args = parser.parse_args(argv)
    if args.action == "run":
        for f in args.field:
            if "=" not in f:
                parser.error(f"--field takes KEY=VALUE, not {f!r}")
        return run(args)
    return facts(args)


if __name__ == "__main__":
    sys.exit(main())
