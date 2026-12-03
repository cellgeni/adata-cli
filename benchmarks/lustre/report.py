"""Summarise a probe run as Markdown.

    python report.py RESULTS_DIR [> report.md]

- Job A: per input and step, the wall time, MB/s of input, CPU share and
  peak RSS on each tier. CPU share is (user + sys) / wall: near 1 the step
  is computing, well under 1 it is waiting on storage.
- Slopes: log(wall) against log(input bytes) across an input and its 1/4
  and 1/16 slices, per step and tier. 1 is linear.
- Jobs B, C and D: the engines, per tier.
- Job E: a command at each --chunk size, every run.
- Job F: what one node reads and writes, by I/O style.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

TIERS = ("lustre", "tmp", "nfs")


def rows_a(root: Path, pattern: str = "*.tsv") -> list:
    rows = []
    for path in sorted(root.glob(pattern)):
        if pattern == "*.tsv" and path.name.startswith("chunks_"):
            continue
        with open(path) as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                rows.append(row)
    return rows


def jsonl(root: Path, pattern: str) -> list:
    out = []
    for path in sorted(root.glob(pattern)):
        out += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return out


def fmt_s(s: float) -> str:
    if s >= 3600:
        return f"{s / 3600:.1f} h"
    if s >= 60:
        return f"{s / 60:.1f} min"
    return f"{s:.1f} s"


def cell(row) -> str:
    if row is None:
        return ""
    if row["exit"] != "0":
        return f"exit {row['exit']}"
    wall = float(row["wall_s"])
    cpu = (float(row["user_s"]) + float(row["sys_s"])) / max(wall, 1e-9)
    mbs = int(row["input_bytes"]) / max(wall, 1e-9) / 1e6
    return f"{fmt_s(wall)} · {mbs:.0f} MB/s · cpu {cpu:.2f} · {int(float(row['max_rss_mb']))} MB"


def family(label: str) -> tuple:
    for axis in ("obs", "var"):
        for k in ("16", "4"):
            if label.endswith(f"_{axis}{k}"):
                return label[: -len(f"_{axis}{k}")], axis
    return label, None


def slope(points: list) -> str:
    pts = [(math.log(b), math.log(w)) for b, w in points if b > 0 and w > 0]
    if len(pts) < 2:
        return ""
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    den = sum((x - mx) ** 2 for x, _ in pts)
    return f"{sum((x - mx) * (y - my) for x, y in pts) / den:.2f}" if den else ""


def report(root: Path) -> str:
    out = ["# adata engine probe", ""]
    rows = [r for r in rows_a(root) if not r["step"].endswith(("+profile", "+pyspy"))]
    latest = {}
    for r in rows:
        latest[(r["label"], r["step"], r["tier"])] = r
    labels = sorted({k[0] for k in latest})
    steps = list(dict.fromkeys(k[1] for k in latest))

    out += ["## Job A: today's adata", "",
            "Each cell: wall · MB/s of input · CPU share · peak RSS.", ""]
    for label in labels:
        out += [f"### {label}", "", "| step | " + " | ".join(TIERS) + " |",
                "|---|" + "---|" * len(TIERS)]
        for step in steps:
            cells = [cell(latest.get((label, step, t))) for t in TIERS]
            if any(cells):
                out.append(f"| {step} | " + " | ".join(cells) + " |")
        out.append("")

    out += ["## Slopes", "",
            "log(wall) / log(input bytes) across an input and its 1/4 and 1/16 slices.", ""]
    fams = defaultdict(list)
    for (label, step, tier), r in latest.items():
        base, axis = family(label)
        if r["exit"] == "0" and step not in ("stage_in", "stage_nfs") and not step.startswith("slice"):
            fams[(base, step, tier)].append((label, axis, r))
    out += ["| input | step | " + " | ".join(TIERS) + " |", "|---|---|" + "---|" * len(TIERS)]
    for base, step in sorted({(b, s) for b, s, _ in fams}):
        vals = []
        for tier in TIERS:
            members = fams.get((base, step, tier), [])
            axes = {a for _, a, _ in members if a}
            pts = [(int(r["input_bytes"]), float(r["wall_s"])) for _, a, r in members]
            vals.append(f"{slope(pts)} ({'/'.join(sorted(axes)) or '-'}, n={len(pts)})"
                        if len(pts) > 1 else "")
        if any(vals):
            out.append(f"| {base} | {step} | " + " | ".join(vals) + " |")
    out.append("")

    sweep = defaultdict(list)
    for r in rows_a(root, "chunks_*.tsv"):
        what, chunk = r["step"].rsplit("_chunk", 1)
        sweep[(r["label"], what, int(chunk))].append(r)
    if sweep:
        out += ["## Job E: by --chunk", "",
                "One cell per run: wall · CPU share · peak RSS.", "",
                "| input | step | --chunk | runs |", "|---|---|---|---|"]
        for (label, what, chunk), runs in sorted(sweep.items()):
            cells = []
            for r in runs:
                if r["exit"] != "0":
                    cells.append(f"exit {r['exit']}")
                    continue
                wall = float(r["wall_s"])
                cpu = (float(r["user_s"]) + float(r["sys_s"])) / max(wall, 1e-9)
                cells.append(f"{fmt_s(wall)} · cpu {cpu:.2f} · {int(float(r['max_rss_mb']))} MB")
            out.append(f"| {label} | {what} | {chunk:,} | " + "<br>".join(cells) + " |")
        out.append("")

    reads = jsonl(root, "read_*.jsonl")
    if reads:
        out += ["## Job B: read engines", "", "| tier | trial | MB/s | wall | CPU s | note |",
                "|---|---|---|---|---|---|"]
        for r in reads:
            if r.get("trial") == "check":
                out.append(f"| {r['tier']} | zarr view matches h5py | | | | {r.get('matches_h5py')} |")
                continue
            note = r.get("error") or r.get("stderr") or r.get("stdout") or ""
            out.append(f"| {r['tier']} | {r['trial']} | {r.get('mb_s', '')} | "
                       f"{fmt_s(float(r['wall_s'])) if 'wall_s' in r else ''} | {r.get('cpu_s', '')} | "
                       f"{str(note).replace(chr(10), ' ')[:120]} |")
        out.append("")

    writes = jsonl(root, "write_*.jsonl")
    if writes:
        out += ["## Job C: write engines", "",
                "| tier | host | trial | MB/s (incl. fsync) | write | fsync | CPU s | files | on disk |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in writes:
            name = r["trial"] + (f" (round {r['round']})" if "round" in r else "")
            if r.get("numpy_hugepage") == "0":
                name += ", numpy THP off"
            if "error" in r:
                out.append(f"| {r['tier']} | {r['host']} | {name} | {r['error'][:120]} | | | | | |")
                continue
            out.append(f"| {r['tier']} | {r['host']} | {name} | {r['mb_s']} | {fmt_s(r['write_s'])} | "
                       f"{fmt_s(r['sync_s'])} | {r['cpu_s']} | {r['files']} | "
                       f"{r['disk_bytes'] / 1e9:.1f} GB |")
        out.append("")

    ceiling = jsonl(root, "ceiling_*.jsonl")
    if ceiling:
        out += ["## Job F: one node's ceiling", "",
                "Plain byte ranges, no format library. MB/s is the total across processes:",
                "the median of the runs, then the lowest and highest.", "",
                "| tier | trial | runs | MB/s | range | CPU s (median) | errors |",
                "|---|---|---|---|---|---|---|"]
        groups = defaultdict(list)
        for r in ceiling:
            groups[(r["tier"], r["trial"])].append(r)
        for (tier, name), rs in groups.items():
            ok = [r for r in rs if "error" not in r]
            speeds = sorted(r["mb_s"] for r in ok)
            cpus = sorted(r["cpu_s"] for r in ok)
            errors = "; ".join(sorted({r["error"][:60] for r in rs if "error" in r}))
            median = speeds[len(speeds) // 2] if speeds else ""
            spread = f"{speeds[0]:.0f}–{speeds[-1]:.0f}" if len(speeds) > 1 else ""
            cpu = cpus[len(cpus) // 2] if cpus else ""
            out.append(f"| {tier} | {name} | {len(rs)} | {median} | {spread} | {cpu} | {errors} |")
        out.append("")

    texts = jsonl(root, "text_*.jsonl")
    if texts:
        out += ["## Job D: text engines", "", "| tier | trial | wall | CPU s | detail |",
                "|---|---|---|---|---|"]
        for r in texts:
            detail = {k: v for k, v in r.items() if k not in (
                "host", "tier", "file", "matrix", "threads", "trial", "wall_s", "cpu_s", "stderr")}
            wall = fmt_s(float(r["wall_s"])) if "wall_s" in r else ""
            out.append(f"| {r['tier']} | {r['trial']} | {wall} | {r.get('cpu_s', '')} | "
                       f"{json.dumps(detail)[:160]} |")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    print(report(Path(sys.argv[1])))
