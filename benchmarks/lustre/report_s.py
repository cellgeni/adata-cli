"""Summarise Job S: each variant against the 0.17 baseline, by input, workload and tier.

    python report_s.py RESULTS_DIR [--tsv medians.tsv]

RESULTS_DIR is results/<RUN_NAME>/ (every runs.jsonl under it is read).
Only timed rows that exited 0 with an equivalent output count; the others
are tallied, never averaged in. For each input, workload, tier and
variant it prints the medians of wall time, CPU (user + system), peak
process-tree RSS and peak disk in the run's folder, then:

- speed: the baseline's median wall over the variant's (above 1 is faster);
- memory: the variant's median peak RSS over the baseline's;
- vs c1: the same speed ratio against the candidate at one worker, which
  separates what workers add from what the rest of the candidate changes.

The bar a change must clear is at least 1.5x the baseline's speed, or at
most half its peak memory, on every tier, with every run equivalent and
at least three counted runs a tier. The last table says which variants
clear it. A run whose RSS sampling failed (`rss_complete` false) counts
for time but not for memory.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SPEED_BAR, MEMORY_BAR, MIN_RUNS = 1.5, 0.5, 3


def rows(results: Path):
    for path in sorted(results.rglob("runs.jsonl")):
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def variant_key(name: str):
    return (0, 0) if name == "base" else (1, int(name[1:]) if name[1:].isdigit() else 0)


def fmt(value, unit=""):
    if value is None:
        return "-"
    if unit == "GB":
        return f"{value / 1e9:.2f}"
    return f"{value:.2f}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--tsv", type=Path, help="also write the medians as TSV")
    args = parser.parse_args(argv)

    cells = defaultdict(list)
    tallies = defaultdict(lambda: defaultdict(int))
    digests = defaultdict(set)
    hosts = defaultdict(set)
    drops = defaultdict(int)
    for row in rows(args.results):
        if row.get("purpose", "timed") != "timed":
            continue
        key = (row["label"], row["workload"], row["tier"], row["variant"])
        tally = tallies[key]
        tally["runs"] += 1
        hosts[row.get("job_tag")].add(row.get("host"))
        drops[row.get("cache_drop")] += 1
        if row["variant"] == "base" and row.get("digest"):
            digests[(row["label"], row["workload"])].add(row["digest"])
        if row["exit"] != 0:
            tally["failed"] += 1
        elif row.get("equivalent") is not True:
            tally["not_equivalent" if row.get("equivalent") is False else "unchecked"] += 1
        else:
            cells[key].append(row)

    medians = {}
    for key, kept in cells.items():
        medians[key] = {
            "n": len(kept),
            "wall": median(r["wall_s"] for r in kept),
            "cpu": median(r["user_s"] + r["sys_s"] for r in kept),
            "rss": median(r["peak_tree_rss_bytes"] for r in kept if r.get("rss_complete")),
            "disk": median(r["peak_scratch_bytes"] for r in kept),
            "out": median(r["output_bytes"] for r in kept),
            "threads": sorted({str(r.get("threads_effective")) for r in kept}),
        }

    def ratio(a, b):
        return a / b if a is not None and b else None

    out = [f"# Job S: {args.results}", ""]
    out.append("Rows counted: timed, exit 0, output equivalent to the job's first baseline output. "
               f"Cache drops: {dict(drops)}. Hosts per job: "
               + ", ".join(f"{k}={sorted(v)}" for k, v in sorted(hosts.items(), key=str)))
    unstable = {k: len(v) for k, v in digests.items() if len(v) > 1}
    if unstable:
        out.append(f"\n**Baseline outputs differ between runs:** {unstable}")
    out += ["", "| input | workload | tier | variant | workers | n | wall s | speed | vs c1 | CPU s "
            "| RSS GB | memory | disk GB | excluded |", "|" + "---|" * 14]
    keys = sorted(set(tallies), key=lambda k: (k[0], k[1], k[2], variant_key(k[3])))
    verdict = defaultdict(dict)
    tsv = ["\t".join(("label", "workload", "tier", "variant", "workers", "n", "wall_s", "speed",
                      "speed_vs_c1", "cpu_s", "rss_bytes", "memory", "disk_bytes", "excluded"))]
    for key in keys:
        label, workload, tier, variant = key
        m = medians.get(key, {"n": 0, "wall": None, "cpu": None, "rss": None, "disk": None,
                              "threads": ["-"]})
        base = medians.get((label, workload, tier, "base"), {})
        c1 = medians.get((label, workload, tier, "c1"), {})
        speed = ratio(base.get("wall"), m["wall"])
        vs_c1 = ratio(c1.get("wall"), m["wall"]) if variant != "base" else None
        memory = ratio(m["rss"], base.get("rss"))
        excluded = {k: v for k, v in tallies[key].items() if k != "runs" and v}
        out.append(f"| {label} | {workload} | {tier} | {variant} | {','.join(m['threads'])} | {m['n']} "
                   f"| {fmt(m['wall'])} | {fmt(speed)} | {fmt(vs_c1)} | {fmt(m['cpu'])} "
                   f"| {fmt(m['rss'], 'GB')} | {fmt(memory)} | {fmt(m['disk'], 'GB')} "
                   f"| {', '.join(f'{k} {v}' for k, v in excluded.items()) or '-'} |")
        tsv.append("\t".join(str(x) for x in (label, workload, tier, variant, ",".join(m["threads"]),
                                              m["n"], m["wall"], speed, vs_c1, m["cpu"], m["rss"],
                                              memory, m["disk"], json.dumps(excluded))))
        if variant != "base":
            clean = not excluded and m["n"] >= MIN_RUNS and base.get("n", 0) >= MIN_RUNS
            met = clean and ((speed or 0) >= SPEED_BAR or (memory is not None and memory <= MEMORY_BAR))
            verdict[(label, workload, variant)][tier] = (met, speed, memory, clean)

    out += ["", f"## The bar: {SPEED_BAR}x speed or at most {MEMORY_BAR}x memory, every tier, "
            "every run equivalent", "",
            "| input | workload | variant | tiers | clears the bar |", "|---|---|---|---|---|"]
    for (label, workload, variant), tiers in sorted(verdict.items(), key=lambda kv: (kv[0][0], kv[0][1], variant_key(kv[0][2]))):
        detail = "; ".join(
            f"{tier} {fmt(speed)}x, mem {fmt(memory)}" + ("" if clean else " (incomplete)")
            for tier, (met, speed, memory, clean) in sorted(tiers.items()))
        ok = all(met for met, *_ in tiers.values()) and len(tiers) >= 2
        out.append(f"| {label} | {workload} | {variant} | {detail} | {'yes' if ok else 'no'} |")
    print("\n".join(out))
    if args.tsv:
        args.tsv.write_text("\n".join(tsv) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
