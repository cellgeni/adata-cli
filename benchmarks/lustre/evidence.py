"""The evidence behind docs/reference/cluster-storage.md: a cleaned summary of
a probe run, and the page's charts drawn from it.

    python evidence.py summarise RESULTS_DIR PROFILES_DIR -o SUMMARY.json
    python evidence.py charts SUMMARY.json -o docs/_includes/charts

`summarise` keeps the numbers the page uses and nothing that names a path:
the raw results carry the inputs' locations and the probe's folders, which
stay on the cluster. Inputs are named by their label in `INPUTS`. Each
pyinstrument profile is reduced to the share of its samples spent reading,
writing, compressing, parsing or formatting text, and computing.

`charts` writes one SVG per chart, sized by its viewBox, with a tooltip on
every mark. The page includes them inline, so the tooltips work; the page's
tables carry the same numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from html import escape
from pathlib import Path

#: The probe's inputs, by label, as the page describes them.
INPUTS = {
    "cells": "55 GB, 4.68M cells × 12,288 genes, CSR, float64 values, int64 indices",
    "spatial": "6.7 GB, 4.27M bins × 480 genes, CSR X and a counts layer, float32/int32",
    "peaks": "21.7 GB ATAC, 115,503 cells × 2,337,084 peaks, CSR, int32/int32",
}

#: The job that measured numpy's huge pages on node-13-21 with them on was
#: killed after 55 minutes, so it wrote no row. What it had done was read
#: from /proc and the job's work folder at that point.
HUGE_PAGES_ON = {
    "host": "node-13-21", "trial": "zarr3-shard-none-default", "gb": 2,
    "after_s": 3300, "written_bytes": 0, "user_s": 5.1, "sys_s": 3327.3,
}


def _jsonl(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _tsv(path: Path) -> list:
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _median(values):
    return statistics.median(values) if values else None


# ---------------------------------------------------------------------------
# profiles

def _frame(ident: str) -> tuple:
    func, _, rest = ident.partition("\x00")
    path, _, _ = rest.partition("\x00")
    return func, path


TEXT_MODULES = ("adata/formats/mtx.py", "adata/formats/textio.py", "adata/formats/table.py",
                "adata/formats/csv", "/csv.py")
ZLIB = ("compress", "decompress", "crc32", "flush", "_ZlibDecompressor.decompress",
        "Compress.compress", "Compress.flush")


def category(stack: list) -> str:
    """What a sample was doing: read, write, compress, text or compute.

    By the leaf first (zlib's calls; a file's own reads and writes), then by
    the store call on the stack (an h5py or zarr read or write: HDF5's own
    filters run inside it, so a gzip output's compression counts as its
    write), then by the adata module (Matrix Market and CSV text).
    """
    frames = [_frame(s) for s in stack]
    leaf, leaf_path = frames[-1]
    if leaf in ZLIB and "<built-in>" in leaf_path or leaf_path.endswith(("gzip.py", "zlib")):
        return "compress"
    if leaf in ("BufferedReader.read", "readinto", "FileIO.readinto", "BufferedReader.readinto"):
        return "read"
    if leaf in ("sendfile", "BufferedWriter.write", "FileIO.write", "copyfileobj"):
        return "write"
    for func, path in reversed(frames):
        store = "/h5py/" in path or "/zarr/" in path
        if store and func in ("__getitem__", "read_direct", "get_basic_selection",
                              "get_orthogonal_selection", "_get_selection", "getitem"):
            return "read"
        if store and func in ("__setitem__", "write_direct", "set_basic_selection",
                              "set_orthogonal_selection", "_set_selection", "setitem"):
            return "write"
    if leaf in ("fromstring", "writerows", "writer.writerows") or leaf.startswith("bytes."):
        return "text"
    for func, path in reversed(frames):
        if "/adata/" in path:
            return "text" if path.endswith(TEXT_MODULES) else "compute"
    return "compute"


def profile_shares(path: Path) -> dict:
    data = json.loads(path.read_text())
    shares, total = defaultdict(float), 0.0
    for stack, seconds in data["frame_records"]:
        shares[category(stack)] += seconds
        total += seconds
    return {
        "wall_s": round(data["duration"], 1), "cpu_s": round(data["cpu_time"], 1),
        "shares": {k: round(shares[k] / total, 3) for k in CATEGORIES},
    }


CATEGORIES = ("read", "write", "compress", "text", "compute")


# ---------------------------------------------------------------------------
# summarise

def summarise(results: Path, profiles: Path) -> dict:
    out: dict = {"inputs": INPUTS}

    latest = {}
    for path in sorted(results.glob("a_*.tsv")):
        for r in _tsv(path):
            if r["step"].endswith(("+profile", "+pyspy")):
                continue
            latest[(r["label"], r["step"], r["tier"])] = r
    out["commands"] = [
        {"label": label, "step": step, "tier": tier, "host": r["host"], "exit": int(r["exit"]),
         "wall_s": round(float(r["wall_s"]), 1),
         "cpu_share": round((float(r["user_s"]) + float(r["sys_s"])) / max(float(r["wall_s"]), 1e-9), 2),
         "user_s": round(float(r["user_s"]), 1), "sys_s": round(float(r["sys_s"]), 1),
         "rss_mb": int(float(r["max_rss_mb"])), "input_bytes": int(r["input_bytes"])}
        for (label, step, tier), r in sorted(latest.items())
    ]

    out["reads"] = [
        {k: r.get(k) for k in ("tier", "host", "trial", "engine", "concurrency", "threads",
                               "block", "mb_s", "wall_s", "cpu_s")}
        for r in (_jsonl(results / "read_lustre.jsonl") + _jsonl(results / "read_tmp.jsonl")
                  + _jsonl(results / "read_nfs.jsonl"))
        if r.get("trial") != "check" and "mb_s" in r
    ]

    groups = defaultdict(list)
    for name in ("write_lustre.jsonl", "write_lustre_thp_off.jsonl", "write_tmp.jsonl",
                 "write_nfs.jsonl"):
        for r in _jsonl(results / name):
            if "error" not in r:
                groups[(r["tier"], r["host"], r["trial"], r.get("numpy_hugepage", "default"))].append(r)
    out["writes"] = [
        {"tier": tier, "host": host, "trial": trial, "numpy_hugepage": thp, "runs": len(rs),
         "mb_s": [r["mb_s"] for r in rs], "median_mb_s": _median([r["mb_s"] for r in rs]),
         "median_cpu_s": _median([r["cpu_s"] for r in rs]),
         "gb": round(rs[0]["bytes"] / 2**30, 1), "disk_gb": round(rs[0]["disk_bytes"] / 2**30, 2)}
        for (tier, host, trial, thp), rs in sorted(groups.items())
    ]
    out["huge_pages_on"] = HUGE_PAGES_ON

    groups = defaultdict(list)
    for r in _jsonl(results / "ceiling_lustre.jsonl"):
        if "error" not in r:
            groups[(r["host"], r["trial"])].append(r)
    out["ceiling"] = [
        {"host": host, "trial": trial, "runs": len(rs),
         "median_mb_s": round(_median([r["mb_s"] for r in rs])),
         "min_mb_s": round(min(r["mb_s"] for r in rs)), "max_mb_s": round(max(r["mb_s"] for r in rs)),
         "median_cpu_s": _median([r["cpu_s"] for r in rs])}
        for (host, trial), rs in sorted(groups.items())
    ]

    out["text"] = [
        {k: r.get(k) for k in ("tier", "host", "trial", "threads", "wall_s", "cpu_s", "max_rss_mb")}
        for r in _jsonl(results / "text_lustre.jsonl") + _jsonl(results / "text_tmp.jsonl")
    ]

    # A run that failed is counted, never timed: a refusal or a failed write
    # ends early, and averaged in it would read as a faster block size.
    sweep, failed = defaultdict(list), defaultdict(int)
    for path in sorted(results.glob("chunks_*.tsv")):
        for r in _tsv(path):
            what, chunk = r["step"].rsplit("_chunk", 1)
            build = "main"
            for tag in ("blocks", "main"):
                if what.endswith("_" + tag):
                    what, build = what[: -len(tag) - 1], ("floor" if tag == "blocks" else "main")
            key = (r["label"], what, build, int(chunk), r["host"])
            if r["exit"] != "0":
                failed[key] += 1
                continue
            sweep[key].append(r)
    out["chunks"] = [
        {"label": label, "what": what, "build": build, "chunk": chunk, "host": host,
         "wall_s": [round(float(r["wall_s"]), 1) for r in rs],
         "cpu_share": [round((float(r["user_s"]) + float(r["sys_s"])) / float(r["wall_s"]), 2) for r in rs],
         "rss_mb": max(int(float(r["max_rss_mb"])) for r in rs),
         "failed": failed[(label, what, build, chunk, host)]}
        for (label, what, build, chunk, host), rs in sorted(sweep.items())
    ]
    out["chunks_failed"] = [
        {"label": label, "what": what, "build": build, "chunk": chunk, "host": host, "runs": n}
        for (label, what, build, chunk, host), n in sorted(failed.items()) if (label, what, build, chunk, host) not in sweep
    ]

    out["profiles"] = []
    for path in sorted(profiles.glob("*.pyisession")):
        _, label, step = path.stem.split("_", 2)
        if step.startswith(("obs4_", "var4_", "obs16_", "var16_")):
            part, step = step.split("_", 1)
            label = f"{label}_{part}"
        out["profiles"].append({"label": label, "step": step, **profile_shares(path)})
    return out


# ---------------------------------------------------------------------------
# charts

INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781",
       "grid": "#e1e0d9", "axis": "#c3c2b7", "surface": "#ffffff"}
#: The reference palette's first five categorical slots, in its fixed order.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif"'


def _svg(width: int, height: int, title: str, body: list) -> str:
    """One chart: no blank line and no indented line, so kramdown passes it
    through whole when the page includes it."""
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="100%" role="img" aria-label="{escape(title)}" {FONT} '
            f'style="max-width:{width}px;height:auto">')
    return "\n".join([head, f"<title>{escape(title)}</title>", *body, "</svg>"]) + "\n"


def _text(x, y, s, *, size=12, ink="secondary", anchor="start", weight=None, halo=False) -> str:
    w = f' font-weight="{weight}"' if weight else ""
    h = (f' stroke="{INK["surface"]}" stroke-width="4" stroke-linejoin="round" paint-order="stroke"'
         if halo else "")
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{INK[ink]}" '
            f'text-anchor="{anchor}"{w}{h}>{escape(s)}</text>')


def _bar(x, y, w, h, color, tip) -> str:
    """A horizontal bar from the baseline at x: square there, 4px round at its end."""
    w = max(w, 1.0)
    r = min(4.0, w / 2, h / 2)
    d = (f"M{x:.1f},{y:.1f} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r:.1f} "
         f"a{r},{r} 0 0 1 {-r},{r} h{-(w - r):.1f} z")
    return f'<path d="{d}" fill="{color}"><title>{escape(tip)}</title></path>'


def _legend(x, y, items) -> list:
    out, at = [], x
    for color, label in items:
        out.append(f'<rect x="{at:.1f}" y="{y - 9:.1f}" width="10" height="10" rx="2" fill="{color}"/>')
        out.append(_text(at + 15, y, label, size=12, ink="secondary"))
        at += 15 + 6.6 * len(label) + 18
    return out


def _ticks(top: float) -> list:
    """About five clean ticks from 0 to `top`: 1, 2, 2.5 or 5 times a power of ten."""
    import math

    raw = top / 5
    power = 10 ** math.floor(math.log10(raw))
    step = next(n * power for n in (1, 2, 2.5, 5, 10) if n * power >= raw)
    return [i * step for i in range(int(top // step) + 1)]


def hbar_chart(rows, *, title, unit, legend, label_w=250, width=760, fmt=None) -> str:
    """Horizontal bars, one row each: (group or None, label, value, color, tip).
    A row whose label is None is a group heading."""
    fmt = fmt or (lambda v: f"{v:,.0f}")
    top = max(v for g, lab, v, c, t in rows if lab is not None) * 1.12
    plot_x, plot_w = label_w, width - label_w - 70
    row_h, bar_h, y0 = 26, 16, 52
    body = _legend(0, 18, legend)
    y = y0
    heights = []
    for group, label, value, color, tip in rows:
        if label is None:
            body.append(_text(0, y + 16, group, size=12, ink="primary", weight="600", halo=True))
            y += row_h
            continue
        body.append(_text(label_w - 10, y + bar_h - 3, label, anchor="end"))
        w = value / top * plot_w
        body.append(_bar(plot_x, y, w, bar_h, color, tip))
        body.append(_text(plot_x + w + 6, y + bar_h - 3, fmt(value), ink="primary"))
        heights.append(y)
        y += row_h
    axis_y = y + 4
    grid = []
    for t in _ticks(top):
        gx = plot_x + t / top * plot_w
        grid.append(f'<line x1="{gx:.1f}" y1="{y0 - 6}" x2="{gx:.1f}" y2="{axis_y}" '
                    f'stroke="{INK["grid"] if t else INK["axis"]}" stroke-width="1"/>')
        grid.append(_text(gx, axis_y + 16, f"{t:,.0f}", size=11, ink="muted", anchor="middle"))
    grid.append(_text(plot_x + plot_w / 2, axis_y + 34, unit, size=12, ink="muted", anchor="middle"))
    return _svg(width, int(axis_y + 44), title, grid + body)


def stacked_chart(rows, *, title, width=760, label_w=230) -> str:
    """100% stacked bars: (label, wall label, shares by category, tip prefix)."""
    names = {"read": "reading the store", "write": "writing (HDF5's gzip included)",
             "compress": "gzip in Python", "text": "parsing or formatting text",
             "compute": "other computing"}
    plot_x, plot_w = label_w, width - label_w - 62
    row_h, bar_h, y0 = 28, 18, 64
    body = _legend(0, 18, [(SERIES[i], names[c]) for i, c in enumerate(CATEGORIES[:3])])
    body += _legend(0, 38, [(SERIES[i + 3], names[c]) for i, c in enumerate(CATEGORIES[3:])])
    y = y0
    for label, wall, shares, tip in rows:
        if shares is None:
            body.append(_text(0, y + 16, label, size=12, ink="primary", weight="600"))
            y += row_h - 4
            continue
        body.append(_text(label_w - 10, y + bar_h - 4, label, anchor="end"))
        x = plot_x
        parts = [(c, shares[c]) for c in CATEGORIES if shares[c] > 0.004]
        for i, (c, share) in enumerate(parts):
            w = share * plot_w
            gap = 2 if i < len(parts) - 1 else 0
            body.append(f'<rect x="{x:.1f}" y="{y}" width="{max(w - gap, 0.5):.1f}" height="{bar_h}" '
                        f'fill="{SERIES[CATEGORIES.index(c)]}"><title>{escape(tip)}: '
                        f'{escape(names[c])}, {share:.0%}</title></rect>')
            x += w
        body.append(_text(plot_x + plot_w + 8, y + bar_h - 4, wall, ink="primary"))
        y += row_h
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        gx = plot_x + t * plot_w
        body.append(_text(gx, y + 14, f"{t:.0%}", size=11, ink="muted", anchor="middle"))
    body.append(_text(plot_x + plot_w / 2, y + 32, "share of wall time (pyinstrument samples)",
                      size=12, ink="muted", anchor="middle"))
    body.append(_text(plot_x + plot_w + 8, y0 + 12, "wall", size=11, ink="muted"))
    return _svg(width, y + 42, title, body)


def line_chart(series, *, title, width=760, height=330) -> str:
    """Lines on a log x axis: (name, color, [(x, y, tip)])."""
    import math

    left, right, top, bottom = 56, 150, 44, 50
    xs = [p[0] for _, _, pts in series for p in pts]
    ys = [p[1] for _, _, pts in series for p in pts]
    lo, hi = math.log10(min(xs)) - 0.05, math.log10(max(xs)) + 0.05
    ytop = max(ys) * 1.1
    pw, ph = width - left - right, height - top - bottom

    def px(x):
        return left + (math.log10(x) - lo) / (hi - lo) * pw

    def py(v):
        return top + ph - v / ytop * ph

    body = _legend(0, 18, [(c, n) for n, c, _ in series])
    for t in _ticks(ytop):
        body.append(f'<line x1="{left}" y1="{py(t):.1f}" x2="{left + pw}" y2="{py(t):.1f}" '
                    f'stroke="{INK["grid"] if t else INK["axis"]}" stroke-width="1"/>')
        body.append(_text(left - 8, py(t) + 4, f"{t:g}", size=11, ink="muted", anchor="end"))
    for e in range(math.ceil(lo), math.floor(hi) + 1):
        x = 10 ** e
        body.append(f'<line x1="{px(x):.1f}" y1="{top}" x2="{px(x):.1f}" y2="{top + ph}" '
                    f'stroke="{INK["grid"]}" stroke-width="1"/>')
        body.append(_text(px(x), top + ph + 16, f"{x:,}", size=11, ink="muted", anchor="middle"))
    body.append(_text(left + pw / 2, height - 8, "--chunk (rows, log scale)", size=12, ink="muted",
                      anchor="middle"))
    body.append(_text(left - 8, top - 10, "minutes", size=11, ink="muted", anchor="end"))
    for name, color, pts in series:
        pts = sorted(pts)
        d = " ".join(f"{'M' if i == 0 else 'L'}{px(x):.1f},{py(v):.1f}" for i, (x, v, _) in enumerate(pts))
        body.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" '
                    'stroke-linejoin="round" stroke-linecap="round"/>')
        for x, v, tip in pts:
            body.append(f'<circle cx="{px(x):.1f}" cy="{py(v):.1f}" r="5" fill="{color}" '
                        f'stroke="{INK["surface"]}" stroke-width="2"><title>{escape(tip)}</title></circle>')
        x, v, _ = pts[-1]
        body.append(_text(px(x) + 10, py(v) + 4, name, size=12, ink="secondary"))
    return _svg(width, height, title, body)


def dot_chart(rows, *, title, legend, ticks, unit, width=760, label_w=230) -> str:
    """One row per item, a dot per series on a log x axis: (label, [(value, color,
    hollow, tip)]). A hollow dot is a run the page sets apart."""
    import math

    values = [v for _, pts in rows for v, *_ in pts]
    lo, hi = math.log10(min(min(values), ticks[0])), math.log10(max(max(values), ticks[-1]))
    plot_x, plot_w = label_w, width - label_w - 24
    row_h, y0 = 26, 44

    def px(v):
        return plot_x + (math.log10(v) - lo) / (hi - lo) * plot_w

    body = _legend(0, 18, legend)
    y_end = y0 + row_h * len(rows)
    for t in ticks:
        body.append(f'<line x1="{px(t):.1f}" y1="{y0 - 4}" x2="{px(t):.1f}" y2="{y_end}" '
                    f'stroke="{INK["grid"]}" stroke-width="1"/>')
        body.append(_text(px(t), y_end + 16, f"{t:g}", size=11, ink="muted", anchor="middle"))
    body.append(_text(plot_x + plot_w / 2, y_end + 34, unit, size=12, ink="muted", anchor="middle"))
    y = y0
    for label, pts in rows:
        cy = y + row_h / 2
        body.append(_text(label_w - 10, cy + 4, label, anchor="end"))
        body.append(f'<line x1="{plot_x}" y1="{cy:.1f}" x2="{plot_x + plot_w}" y2="{cy:.1f}" '
                    f'stroke="{INK["grid"]}" stroke-width="1" stroke-dasharray="0"/>')
        for v, color, hollow, tip in pts:
            fill, stroke = (INK["surface"], color) if hollow else (color, INK["surface"])
            body.append(f'<circle cx="{px(v):.1f}" cy="{cy:.1f}" r="5.5" fill="{fill}" stroke="{stroke}" '
                        f'stroke-width="2"><title>{escape(tip)}</title></circle>')
        y += row_h
    return _svg(width, int(y_end + 44), title, body)


TIERS = (("lustre", "Lustre"), ("tmp", "node-local /tmp"), ("nfs", "NFS"))


def stalled(run: dict, others: list) -> bool:
    """A run its node held up rather than its filesystem: most of its time
    in the kernel, and five times the system time of the same work elsewhere."""
    least = min((o["sys_s"] for o in others), default=None)
    return (run["sys_s"] > 0.5 * run["wall_s"] and least is not None
            and run["sys_s"] > 5 * max(least, 1.0))


STEP_NAMES = {
    "subset_obs_h5ad": "subset --obs to h5ad", "subset_obs_zarr": "subset --obs to Zarr",
    "subset_var": "subset --var", "split": "split --by",
    "convert_zarr": "convert to Zarr", "convert_gzip": "convert to gzip h5ad",
    "tenx_h5": "convert to 10x .h5", "tenx_h5_back": "convert 10x .h5 to h5ad",
    "tenx_mtx": "convert to 10x MTX folder", "export_mtx": "export sparse to .mtx.gz",
    "import_mtx": "import sparse from .mtx.gz", "export_obs": "export dataframe obs",
    "loom": "convert to loom",
}


def _minutes(s: float) -> str:
    return f"{s / 60:.1f} min" if s >= 60 else f"{s:.0f} s"


def charts(summary: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ceiling = {(c["host"], c["trial"]): c for c in summary["ceiling"]}

    # Reads: the h5ad engines on Lustre, then the raw filesystem.
    reads = {r["trial"]: r for r in summary["reads"] if r["tier"] == "lustre"}
    picks = [("h5py-32M", "h5py, 32 MiB reads (adata today)", 0),
             ("h5py-256M", "h5py, 256 MiB reads", 0),
             ("zarr-pread-c64-256M", "zarr over HDF5 chunks, 64 in flight", 1),
             ("zarr-pread-c32-32M", "zarr over HDF5 chunks, 32 in flight", 1),
             ("duckdb-h5db-t8", "DuckDB h5db, 8 threads", 1),
             ("duckdb-h5db-t32", "DuckDB h5db, 32 threads", 1),
             ("zarr-obstore-c64-1G", "obstore ranged reads, 64 in flight", 1)]
    rows = [("Reading X of the 55 GB store (4 GB regions)", None, 0, None, None)]
    for trial, label, slot in picks:
        r = reads[trial]
        rows.append((None, label, r["mb_s"], SERIES[slot],
                     f"{label}: {r['mb_s']:.0f} MB/s, {r['cpu_s']:.0f} CPU s, on {r['host']}"))
    rows.append(("Raw bytes, no format (median of 3 rounds)", None, 0, None, None))
    for trial, label in [("read-buffered-t1", "one stream"),
                         ("read-buffered-t4", "4 threads"),
                         ("read-direct-t16", "direct I/O, 16 in flight"),
                         ("read-direct-t32", "direct I/O, 32 in flight")]:
        c = ceiling[("node-13-16", trial)]
        rows.append((None, label, c["median_mb_s"], SERIES[2],
                     f"{label}: {c['median_mb_s']:,} MB/s ({c['min_mb_s']:,}–{c['max_mb_s']:,}), "
                     f"on {c['host']}"))
    (out / "lustre-reads.svg").write_text(hbar_chart(
        rows, title="Reading on Lustre: h5ad engines against the raw filesystem",
        unit="MB/s", legend=[(SERIES[0], "adata's reader (h5py)"), (SERIES[1], "other engines"),
                             (SERIES[2], "raw filesystem")]))

    # Writes: 8 GB of X-like arrays on Lustre, then the raw filesystem.
    writes = {(w["trial"]): w for w in summary["writes"]
              if w["host"] == "node-13-07" and w["numpy_hugepage"] == "0"}
    gzip = next(w for w in summary["writes"] if w["trial"] == "h5py-gzip" and w["tier"] == "lustre")
    picks = [("h5py-anndata-chunks", "h5py, uncompressed (adata today)", 0),
             ("zarr3-shard-none-default", "Zarr v3, uncompressed", 1),
             ("zarr3-shard-none-zarrs-t32", "Zarr v3 + zarrs, uncompressed", 1),
             ("zarr3-shard-none-zarrs-t32-direct", "… with direct I/O", 1),
             ("zarr3-shard-zstd-default", "Zarr v3, zstd", 1),
             ("zarr3-shard-zstd-zarrs-t32", "Zarr v3 + zarrs, zstd", 1),
             ("zarr3-shard-zstd-zarrs-t32-direct", "… with direct I/O", 1)]
    rows = [("Writing 8 GiB of values and indices (median of 3 rounds)", None, 0, None, None)]
    rows.append((None, "h5py, gzip (one run)", gzip["median_mb_s"], SERIES[0],
                 f"h5py with gzip: {gzip['median_mb_s']:.0f} MB/s, one run on {gzip['host']}"))
    for trial, label, slot in picks:
        w = writes[trial]
        rows.append((None, label, w["median_mb_s"], SERIES[slot],
                     f"{trial}: {w['median_mb_s']:.0f} MB/s (runs {', '.join(f'{v:.0f}' for v in w['mb_s'])}), "
                     f"{w['disk_gb']} GiB on disk"))
    rows.append(("Raw bytes, no format (median of 3 rounds)", None, 0, None, None))
    for trial, label in [("write-buffered-t1", "one stream"), ("write-buffered-t8", "8 threads"),
                         ("write-direct-t8", "direct I/O, 8 in flight"),
                         ("write-direct-t16", "direct I/O, 16 in flight")]:
        c = ceiling[("node-13-16", trial)]
        rows.append((None, label, c["median_mb_s"], SERIES[2],
                     f"{label}: {c['median_mb_s']:,} MB/s ({c['min_mb_s']:,}–{c['max_mb_s']:,})"))
    (out / "lustre-writes.svg").write_text(hbar_chart(
        rows, title="Writing on Lustre: engines against the raw filesystem",
        unit="MB/s of uncompressed data, fsync included",
        legend=[(SERIES[0], "adata's writer (h5py)"), (SERIES[1], "other engines"),
                (SERIES[2], "raw filesystem")]))

    # Where the time goes: the 1/4 slice of the 55 GB store, and the spatial store's loom.
    profiles = {(p["label"], p["step"]): p for p in summary["profiles"]}
    order = ["subset_obs_h5ad", "split", "subset_obs_zarr", "convert_zarr", "convert_gzip",
             "tenx_h5", "tenx_h5_back", "tenx_mtx", "export_mtx", "import_mtx", "export_obs"]
    rows = [("A quarter of the 55 GB store's cells (15.7 GB)", "", None, "")]
    for step in order:
        p = profiles[("cells_obs4", step)]
        rows.append((STEP_NAMES[step], _minutes(p["wall_s"]), p["shares"], STEP_NAMES[step]))
    rows.append(("The 6.7 GB store (4.27M × 480)", "", None, ""))
    p = profiles[("spatial", "subset_obs_h5ad")]
    rows.append(("subset --obs, before the floor", _minutes(p["wall_s"]), p["shares"],
                 "subset --obs of the 6.7 GB store, before the floor"))
    p = profiles[("spatial", "loom")]
    rows.append(("convert to loom", _minutes(p["wall_s"]), p["shares"],
                 "convert to loom, 6.7 GB store"))
    (out / "lustre-time-split.svg").write_text(stacked_chart(
        rows, title="Where each command's time goes, on Lustre"))

    # The filesystems: reads and writes by tier, then each command on the 6.7 GB store.
    reads_by = {(r["tier"], r["trial"]): r for r in summary["reads"]}
    writes_by = {(w["tier"], w["trial"]): w for w in summary["writes"]
                 if w["host"] in ("node-14-17", "node-14-15") and w["numpy_hugepage"] == "default"}
    measures = [
        ("Reading with h5py, 32 MiB a read (adata)", lambda t: reads_by[(t, "h5py-32M")]["mb_s"]),
        ("Reading with zarr over HDF5 chunks, 32 in flight", lambda t: reads_by[(t, "zarr-pread-c32-32M")]["mb_s"]),
        ("Reading with DuckDB h5db, 8 threads", lambda t: reads_by[(t, "duckdb-h5db-t8")]["mb_s"]),
        ("Writing with h5py, uncompressed (adata)", lambda t: writes_by[(t, "h5py-anndata-chunks")]["median_mb_s"]),
        ("Writing with h5py, gzip (adata)", lambda t: writes_by[(t, "h5py-gzip")]["median_mb_s"]),
        ("Writing Zarr v3 with zarrs, zstd, 32 threads",
         lambda t: writes_by[(t, "zarr3-shard-zstd-zarrs-t32")]["median_mb_s"]),
    ]
    rows = []
    for heading, value in measures:
        rows.append((heading, None, 0, None, None))
        for i, (tier, name) in enumerate(TIERS):
            v = value(tier)
            rows.append((None, name, v, SERIES[i], f"{heading}, {name}: {v:,.0f} MB/s"))
    (out / "tiers-io.svg").write_text(hbar_chart(
        rows, title="Reading and writing on Lustre, node-local /tmp and NFS",
        unit="MB/s", label_w=150, legend=[(SERIES[i], name) for i, (_, name) in enumerate(TIERS)]))

    runs = {(c["step"], c["tier"]): c for c in summary["commands"]
            if c["label"] == "spatial" and c["exit"] == 0}
    order = ["subset_obs_h5ad", "subset_obs_zarr", "export_obs", "subset_var", "split",
             "convert_zarr", "convert_gzip", "tenx_h5", "tenx_h5_back", "tenx_mtx",
             "export_mtx", "import_mtx", "loom"]
    rows = []
    for step in order:
        pts = []
        for i, (tier, name) in enumerate(TIERS):
            run = runs[(step, tier)]
            others = [runs[(step, t)] for t, _ in TIERS if t != tier]
            held = stalled(run, others)
            tip = (f"{STEP_NAMES[step]} on {name}: {_minutes(run['wall_s'])}, "
                   f"{run['user_s']:.0f} s user and {run['sys_s']:.0f} s system time, on {run['host']}"
                   + (" (the node, not the filesystem: most of it in the kernel)" if held else ""))
            pts.append((run["wall_s"] / 60, SERIES[i], held, tip))
        rows.append((STEP_NAMES[step], pts))
    (out / "tiers-commands.svg").write_text(dot_chart(
        rows, title="The 6.7 GB store's commands on three filesystems",
        legend=[(SERIES[i], name) for i, (_, name) in enumerate(TIERS)],
        ticks=[0.5, 1, 2, 5, 10], unit="minutes (log scale); a hollow dot is a run its node held up"))

    # --chunk: wall time against the block size, on the main build.
    series = []
    for label, what, name, slot in [("spatial", "subset_obs", "subset, 6.7 GB", 0),
                                     ("spatial", "export_obs", "export obs, 6.7 GB", 1),
                                     ("cells", "export_obs", "export obs, 55 GB", 2)]:
        pts = []
        for c in summary["chunks"]:
            if c["label"] == label and c["what"] == what and c["build"] == "main" \
                    and c["host"] != "node-13-16":
                m = statistics.mean(c["wall_s"]) / 60
                pts.append((c["chunk"], m, f"{name} at --chunk {c['chunk']:,}: "
                            + ", ".join(_minutes(s) for s in c["wall_s"])
                            + f" (peak {c['rss_mb']:,} MB)"))
        series.append((name, SERIES[slot], pts))
    (out / "lustre-chunk.svg").write_text(line_chart(
        series, title="Wall time against --chunk on Lustre, before the floor"))

    # Before and after the 32 MiB floor, on one node.
    rows = [("subset --obs of half the 6.7 GB store's cells, node-13-16", None, 0, None, None)]
    for build, chunk, label, slot in [("main", 1024, "main, --chunk 1,024", 1),
                                      ("floor", 1024, "32 MiB floor, --chunk 1,024", 0),
                                      ("floor", 65536, "32 MiB floor, --chunk 65,536", 0)]:
        c = next(c for c in summary["chunks"] if c["build"] == build and c["chunk"] == chunk
                 and c["host"] == "node-13-16")
        m = statistics.mean(c["wall_s"]) / 60
        rows.append((None, label, m, SERIES[slot],
                     f"{label}: " + ", ".join(_minutes(s) for s in c["wall_s"])
                     + f", peak {c['rss_mb']:,} MB"))
    (out / "lustre-floor.svg").write_text(hbar_chart(
        rows, title="Sparse subset before and after the 32 MiB floor",
        unit="minutes, mean of 2 runs", label_w=220,
        legend=[(SERIES[1], "main"), (SERIES[0], "with the floor (#129)")],
        fmt=lambda v: f"{v:.1f} min"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarise")
    s.add_argument("results", type=Path)
    s.add_argument("profiles", type=Path)
    s.add_argument("-o", "--out", type=Path, required=True)
    c = sub.add_parser("charts")
    c.add_argument("summary", type=Path)
    c.add_argument("-o", "--out", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "summarise":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summarise(args.results, args.profiles), indent=1) + "\n")
    else:
        charts(json.loads(args.summary.read_text()), args.out)


if __name__ == "__main__":
    main()
