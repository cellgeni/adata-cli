"""Run one command and append its costs to a TSV.

    python measure.py --results R.tsv --tier T --label L --step S \
        --input IN [--output OUT ...] [--keep] [--profile FILE] -- command ...

Before the run the input is dropped from the page cache: `posix_fadvise`
DONTNEED on every file under it, and on Lustre `lfs ladvise -a dontneed`
too, so a rerun on the same node is not flattered by the client cache.
The row records whether either call worked.

Costs come from `os.wait4` on the child: wall time, user and system CPU,
and peak RSS. Outputs are measured, then deleted unless `--keep`, so a
long series of runs never accumulates outputs.

`--profile FILE` runs the command, which must be a Python script (adata's
console script is), under pyinstrument, and saves the session to FILE with
a text rendering beside it. pyinstrument samples from inside the process.
py-spy, which reads it from outside, needs ptrace, and LSF nodes refuse it.
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

COLUMNS = (
    "time", "host", "tier", "label", "step", "exit", "wall_s", "user_s", "sys_s",
    "max_rss_mb", "input_bytes", "output_bytes", "output_files", "cache_drop",
    "nproc", "command",
)


def files_under(path: Path) -> list:
    if path.is_file():
        return [path]
    if path.is_dir():
        return [Path(root) / name for root, _, names in os.walk(path) for name in names]
    return []


def size_of(paths: list) -> tuple:
    total = count = 0
    for path in paths:
        for f in files_under(Path(path)):
            try:
                total += f.stat().st_size
                count += 1
            except OSError:
                pass
    return total, count


def drop_cache(path: Path) -> str:
    """'fadvise', 'fadvise+ladvise', or 'none' for what worked."""
    worked = []
    ok = bool(files_under(path))
    for f in files_under(path):
        try:
            fd = os.open(f, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except (OSError, AttributeError):
            ok = False
    if ok:
        worked.append("fadvise")
    if str(path.resolve()).startswith("/lustre") and shutil.which("lfs"):
        targets = [str(f) for f in files_under(path)][:4096]
        if targets:
            done = subprocess.run(
                ["lfs", "ladvise", "-a", "dontneed", *targets],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            if done.returncode == 0:
                worked.append("ladvise")
    return "+".join(worked) or "none"


def remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists() or path.is_symlink():
        path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--tier", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--step", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", action="append", default=[])
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--no-drop", action="store_true")
    parser.add_argument("--profile")
    parser.add_argument("--log")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("no command given after --")

    source = Path(args.input)
    outputs = [Path(p) for p in args.output]
    for out in outputs:
        remove(out)
    dropped = "skipped" if args.no_drop else drop_cache(source)
    in_bytes, _ = size_of([source])

    step = args.step
    run = list(command)
    if args.profile:
        # A sample every 10 ms keeps an hour's run to a few hundred
        # thousand samples. Wall time, so waiting on storage shows up in
        # the frame that waits.
        run = [sys.executable, "-m", "pyinstrument", "--renderer", "pyisession",
               "--outfile", args.profile, "--interval", "0.01"] + run
        step += "+profile"

    log = open(args.log, "ab") if args.log else subprocess.DEVNULL
    started = time.perf_counter()
    child = subprocess.Popen(run, stdout=log, stderr=log)
    _, status, usage = os.wait4(child.pid, 0)
    wall = time.perf_counter() - started
    child.returncode = os.waitstatus_to_exitcode(status)
    if args.log:
        log.close()
    if args.profile and Path(args.profile).exists():
        # --show-all: adata is installed in site-packages, which
        # pyinstrument hides by default.
        subprocess.run([sys.executable, "-m", "pyinstrument", "--load", args.profile,
                        "--renderer", "text", "--show-all", "--no-color", "--no-unicode",
                        "--outfile", str(Path(args.profile).with_suffix(".txt"))],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    out_bytes, out_files = size_of(outputs)
    if not args.keep:
        for out in outputs:
            remove(out)

    rss_mb = usage.ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024)
    row = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": socket.gethostname(),
        "tier": args.tier,
        "label": args.label,
        "step": step,
        "exit": child.returncode,
        "wall_s": f"{wall:.2f}",
        "user_s": f"{usage.ru_utime:.2f}",
        "sys_s": f"{usage.ru_stime:.2f}",
        "max_rss_mb": f"{rss_mb:.0f}",
        "input_bytes": in_bytes,
        "output_bytes": out_bytes,
        "output_files": out_files,
        "cache_drop": dropped,
        "nproc": os.environ.get("LSB_DJOB_NUMPROC", str(os.cpu_count())),
        "command": " ".join(command),
    }
    results = Path(args.results)
    new = not results.exists()
    with open(results, "a") as fh:
        if new:
            fh.write("\t".join(COLUMNS) + "\n")
        fh.write("\t".join(str(row[c]) for c in COLUMNS) + "\n")
    print("\t".join(f"{c}={row[c]}" for c in ("label", "step", "exit", "wall_s", "max_rss_mb")))
    return child.returncode


if __name__ == "__main__":
    sys.exit(main())
