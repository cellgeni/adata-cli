"""Describe an h5ad for the probe and write the name lists its runs use.

    python layout.py INPUT OUTDIR

Writes into OUTDIR:
- `layout.json`: every dataset's shape, dtype, layout, chunks, filters and
  bytes, plus the matrix encoding, the split column chosen and the first
  obsm key;
- `obs_half.txt`, `var_half.txt`: every second name, for `subset`;
- `obs_first_4.txt`, `obs_first_16.txt`, `var_first_4.txt`,
  `var_first_16.txt`: the first quarter and sixteenth, for the size ladder.

Reads only metadata, the obs and var indexes, and the categories of
categorical obs columns.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np

#: Names that make a column the preferred `split --by`.
PREFERRED = ("sample", "donor", "batch", "dataset", "library", "lane")


def _attr(obj, name, default=None):
    value = obj.attrs.get(name, default)
    return value.decode() if isinstance(value, bytes) else value


def _strings(ds) -> np.ndarray:
    return ds.asstr()[...] if h5py.check_string_dtype(ds.dtype) else ds[...].astype(str)


def _index(group) -> np.ndarray:
    """The obs or var names, in row order.

    A categorical index is its categories taken by its codes: the categories
    alone are in another order, can include unused ones, and gave the wrong
    rows to the half and first-quarter selections and the wrong n_obs."""
    key = _attr(group, "_index", "_index")
    item = group[key]
    if isinstance(item, h5py.Group):
        if "codes" in item:  # categorical
            codes = item["codes"][...]
            if codes.size and int(codes.min()) < 0:
                raise ValueError(f"{group.name}/{key} has missing names")
            return _strings(item["categories"])[codes]
        item = item["values"]  # nullable string
    return _strings(item)


def _datasets(f) -> list:
    rows = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            plist = obj.id.get_create_plist()
            filters = [plist.get_filter(i)[0] for i in range(plist.get_nfilters())]
            rows.append({
                "path": name,
                "shape": list(obj.shape),
                "dtype": str(obj.dtype),
                "layout": {0: "compact", 1: "contiguous", 2: "chunked", 3: "virtual"}.get(
                    plist.get_layout(), "other"),
                "chunks": list(obj.chunks) if obj.chunks else None,
                "filters": filters,
                "storage_bytes": int(obj.id.get_storage_size()),
            })

    f.visititems(visit)
    return rows


def _split_column(obs) -> tuple:
    """A categorical obs column for `split --by`: a preferred name with 2-128
    categories, else the one with the most categories up to 128."""
    choices = []
    for key in obs:
        item = obs[key]
        if isinstance(item, h5py.Group) and _attr(item, "encoding-type") == "categorical":
            n = int(item["categories"].shape[0])
            if 2 <= n <= 128:
                preferred = any(p in key.lower() for p in PREFERRED)
                choices.append((not preferred, -n, key, n))
    if not choices:
        return None, 0
    choices.sort()
    return choices[0][2], choices[0][3]


def _write(path: Path, names) -> None:
    path.write_text("".join(f"{n}\n" for n in names))


def main(argv: list) -> None:
    source, out = Path(argv[0]), Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(source, "r") as f:
        obs_names, var_names = _index(f["obs"]), _index(f["var"])
        x = f["X"]
        encoding = _attr(x, "encoding-type", "array") if isinstance(x, h5py.Group) else "array"
        by, n_groups = _split_column(f["obs"])
        obsm = sorted(f["obsm"]) if "obsm" in f else []
        obsm_dense = [k for k in obsm if isinstance(f["obsm"][k], h5py.Dataset)
                      and f["obsm"][k].dtype.kind in "biuf"]
        x_data = x["data"] if isinstance(x, h5py.Group) else x
        layout = {
            "file": str(source),
            "file_bytes": source.stat().st_size,
            "n_obs": int(len(obs_names)),
            "n_var": int(len(var_names)),
            "x_encoding": encoding,
            "x_itemsize": int(x_data.dtype.itemsize),
            "dense_bytes": int(len(obs_names)) * int(len(var_names)) * int(x_data.dtype.itemsize),
            "split_by": by,
            "split_groups": n_groups,
            "obsm_first": obsm_dense[0] if obsm_dense else None,
            "layers": sorted(f["layers"]) if "layers" in f else [],
            "datasets": _datasets(f),
        }
    (out / "layout.json").write_text(json.dumps(layout, indent=1))
    _write(out / "obs_half.txt", obs_names[::2])
    _write(out / "var_half.txt", var_names[::2])
    for k in (4, 16):
        _write(out / f"obs_first_{k}.txt", obs_names[: max(1, len(obs_names) // k)])
        _write(out / f"var_first_{k}.txt", var_names[: max(1, len(var_names) // k)])
    print(json.dumps({k: v for k, v in layout.items() if k != "datasets"}))


if __name__ == "__main__":
    main(sys.argv[1:])
