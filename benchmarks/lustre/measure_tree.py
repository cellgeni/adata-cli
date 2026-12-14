"""Measure a whole command and its concurrent process tree for Jobs S/T.

Sampled simultaneous RSS is summed at each observation, not the sum of
each process's unrelated high-water marks. Interpreter startup, reads,
IPC, spills and output writes are inside the timed interval. Log output
goes straight to a file, so a full stderr pipe cannot deadlock the run.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


def process_tree(rows, root):
    """Return simultaneous resident bytes and process count from one ps sample."""
    children, sizes = {}, {}
    for pid, parent, rss in rows:
        sizes[pid] = rss * 1024
        children.setdefault(parent, []).append(pid)
    pending, seen = [root], set()
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        pending.extend(children.get(pid, ()))
    return sum(sizes.get(pid, 0) for pid in seen), len(seen & sizes.keys())


def resident_tree(root):
    result = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True,
                            text=True, check=True, timeout=10)
    rows = [tuple(map(int, line.split())) for line in result.stdout.splitlines() if line.strip()]
    return process_tree(rows, root)


def allocated_bytes(directory):
    """Allocated disk bytes in a dedicated run directory, including staging."""
    total = 0
    for parent, _, names in os.walk(directory, followlinks=False):
        for name in names:
            try:
                info = (Path(parent) / name).lstat()
                total += info.st_blocks * 512
            except FileNotFoundError:
                pass  # staging can rename between listing and stat
    return total


def terminate_group(child):
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    # The parent may exit before a descendant that ignores SIGTERM.
    # Kill the entire owned group even when wait() already reaped it.
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait(timeout=5)


def measure(command, *, log, scratch=None, interval=0.1, disk_interval=1.0):
    if not command or interval <= 0 or disk_interval <= 0:
        raise ValueError("A command and positive sampling intervals are required.")
    initial_disk = allocated_bytes(scratch) if scratch is not None else 0
    peak_disk = initial_disk
    peak_rss = peak_processes = samples = 0
    errors = []
    with Path(log).open("ab") as stream:
        started = time.perf_counter()
        child = subprocess.Popen(command, stdout=stream, stderr=stream, start_new_session=True)
        next_disk = started
        try:
            while True:
                pid, status, usage = os.wait4(child.pid, os.WNOHANG)
                if pid:
                    child.returncode = os.waitstatus_to_exitcode(status)
                    break
                try:
                    rss, count = resident_tree(child.pid)
                    if count:
                        samples += 1
                        peak_rss = max(peak_rss, rss)
                        peak_processes = max(peak_processes, count)
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    if len(errors) < 3:
                        errors.append(f"{type(error).__name__}: {error}")
                now = time.perf_counter()
                if scratch is not None and now >= next_disk:
                    peak_disk = max(peak_disk, allocated_bytes(scratch))
                    next_disk = now + disk_interval
                time.sleep(interval)
        except BaseException:
            terminate_group(child)
            raise
        elapsed = time.perf_counter() - started
    if scratch is not None:
        peak_disk = max(peak_disk, allocated_bytes(scratch))
    return {
        "exit": child.returncode, "wall_s": elapsed,
        "cpu_s": usage.ru_utime + usage.ru_stime,
        # Job S reports user and system time apart: worker threads add user
        # time, waiting on storage adds neither. ru_maxrss is the largest
        # single process's exact peak (kB on Linux, bytes on macOS), a check
        # on the sampled tree peak, which can miss a short spike.
        "user_s": usage.ru_utime, "sys_s": usage.ru_stime,
        "max_rss_bytes": usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        "sampled_peak_tree_rss_bytes": peak_rss,
        "sampled_peak_processes": peak_processes,
        "rss_samples": samples, "rss_interval_s": interval,
        "rss_complete": bool(samples) and not errors, "rss_errors": errors,
        "sampled_peak_disk_bytes": peak_disk,
        "sampled_peak_added_disk_bytes": max(0, peak_disk - initial_disk),
        "disk_interval_s": disk_interval,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--tier", choices=["local", "lustre"], required=True)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--interval", type=float, default=0.1)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    row = measure(command, log=args.log, scratch=args.scratch, interval=args.interval)
    row.update(label=args.label, tier=args.tier, host=socket.gethostname(), command=command)
    with args.out.open("a") as output:
        output.write(json.dumps(row) + "\n")
    print(json.dumps(row))
    raise SystemExit(row["exit"])


if __name__ == "__main__":
    main()
