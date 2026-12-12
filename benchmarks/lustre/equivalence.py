"""Job S's output equivalence: what an output holds, read in bounded blocks.

    python equivalence.py manifest OUTPUT [-o MANIFEST.json.gz]
    python equivalence.py compare A B
    python equivalence.py integer-text FILE.mtx[.gz]
    python equivalence.py selftest

A manifest describes an output's content and none of its location, so two
runs' outputs compare by their manifests, and an output need not be kept
for a later run to be compared with it:

- an HDF5 store: every group, dataset and link by path; each dataset's
  shape, dtype and HDF5 type, layout, chunking, maxshape, filter pipeline
  (filter ids, flags and settings, so gzip's level and shuffle count) and
  fill value; every attribute; and its values, hashed 64 MiB of rows at a
  time. The bytes of compressed chunks are not compared: the candidate
  compresses gzip chunks on worker threads, and they need only decode to
  the same values under the same filters.
- a text file, gzipped or not: its bytes after decompression, 16 MiB at a
  time, so a gzip written as one stream and one written as many members
  are equal when their text is. For a Matrix Market file it also records
  the header and whether every entry is an integer.
- a folder: each file under it, by relative path.

Each value hash is kept for every block as well as for the whole, so a
difference is located to a row range rather than only to a dataset.
Memory is a block at a time whatever the output's size.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

BLOCK_BYTES = 64 << 20
TEXT_BLOCK_BYTES = 16 << 20
#: What a variable-length element is assumed to hold when sizing a block of
#: them: their real width is known only once read.
VLEN_GUESS_BYTES = 256
GZIP_MAGIC = b"\x1f\x8b"
#: What an integer Matrix Market entry line may hold.
INTEGER_TEXT = b"0123456789 \t\r\n+-"


def _hasher():
    return hashlib.blake2b(digest_size=16)


def _short(payload) -> str:
    return hashlib.blake2b(payload, digest_size=8).hexdigest()


# ---------------------------------------------------------------------------
# HDF5


def _canonical(value, f):
    """An attribute or fill value as plain JSON, the same for the same content."""
    if isinstance(value, h5py.Empty):
        return {"empty": str(value.dtype)}
    if isinstance(value, h5py.Reference):
        return {"ref": f[value].name if value else None}
    if isinstance(value, (bytes, np.bytes_)):
        return {"bytes": bytes(value).hex()}
    if isinstance(value, np.ndarray):
        return {"dtype": value.dtype.str, "shape": list(value.shape),
                "values": [_canonical(v, f) for v in value.ravel().tolist()]}
    if isinstance(value, np.generic):
        return {"dtype": value.dtype.str, "value": _canonical(value.item(), f)}
    if isinstance(value, float) and not math.isfinite(value):
        return {"float": repr(value)}
    if isinstance(value, (list, tuple)):
        return [_canonical(v, f) for v in value]
    return value


def _attrs(obj, f) -> dict:
    out = {}
    for name in sorted(obj.attrs):
        try:
            value = _canonical(obj.attrs[name], f)
        except Exception as error:  # an attribute h5py cannot read is still content
            value = {"unreadable": f"{type(error).__name__}: {error}"}
        out[name] = hashlib.blake2b(json.dumps(value, sort_keys=True).encode(),
                                    digest_size=8).hexdigest()
    return out


def _type_info(ds) -> dict:
    t = ds.id.get_type()
    info = {"class": int(t.get_class()), "size": int(t.get_size())}
    for key, getter in (("order", "get_order"), ("cset", "get_cset"),
                        ("strpad", "get_strpad"), ("vlen_str", "is_variable_str")):
        try:
            info[key] = int(getattr(t, getter)())
        except Exception:
            pass
    return info


def _variable(dtype: np.dtype) -> bool:
    return dtype.kind == "O"


def _encode(block: np.ndarray, ds, f) -> bytes:
    """A block's values as bytes, length-prefixed where elements vary in width."""
    if not _variable(ds.dtype):
        array = np.ascontiguousarray(block)
        try:
            return memoryview(array).cast("B")
        except (TypeError, ValueError):
            return array.tobytes()
    ref = h5py.check_ref_dtype(ds.dtype)
    parts = []
    for item in np.asarray(block, dtype=object).ravel():
        if ref is not None:
            item = (f[item].name if item else "").encode()
        elif isinstance(item, str):
            item = item.encode("utf-8", "surrogatepass")
        elif isinstance(item, np.ndarray):
            item = np.ascontiguousarray(item).tobytes()
        elif not isinstance(item, (bytes, np.bytes_)):
            item = repr(item).encode()
        parts.append(len(item).to_bytes(8, "little"))
        parts.append(bytes(item))
    return b"".join(parts)


def _values(ds, f) -> dict:
    whole, blocks = _hasher(), []
    if ds.shape is None:  # a null dataspace holds nothing
        return {"digest": whole.hexdigest(), "block_rows": 0, "blocks": []}
    if ds.ndim == 0:
        payload = _encode(np.asarray(ds[()]), ds, f)
        whole.update(payload)
        return {"digest": whole.hexdigest(), "block_rows": 1, "blocks": [_short(payload)]}
    width = VLEN_GUESS_BYTES if _variable(ds.dtype) else ds.dtype.itemsize
    # Rows a block, from the shape and dtype alone: two outputs with the same
    # shape and dtype cut the same blocks whatever their chunking, so a block
    # list locates a difference even between differently chunked outputs.
    rows = max(1, BLOCK_BYTES // max(1, math.prod(ds.shape[1:]) * width))
    for lo in range(0, ds.shape[0], rows):
        payload = _encode(ds[lo:lo + rows], ds, f)
        whole.update(payload)
        blocks.append(_short(payload))
        del payload
    return {"digest": whole.hexdigest(), "block_rows": rows, "blocks": blocks}


def _dataset(ds, f) -> dict:
    plist = ds.id.get_create_plist()
    filters = []
    for i in range(plist.get_nfilters()):
        code, flags, settings = plist.get_filter(i)[:3]
        filters.append([int(code), int(flags), [int(v) for v in settings]])
    try:
        fill = _canonical(ds.fillvalue, f)
    except Exception as error:
        fill = {"unreadable": type(error).__name__}
    meta = {
        "shape": None if ds.shape is None else list(ds.shape),
        "dtype": ds.dtype.str,
        "string": None if h5py.check_string_dtype(ds.dtype) is None
        else [h5py.check_string_dtype(ds.dtype).encoding, h5py.check_string_dtype(ds.dtype).length],
        "type": _type_info(ds),
        "layout": int(plist.get_layout()),
        "chunks": list(ds.chunks) if ds.chunks else None,
        "maxshape": None if ds.maxshape is None else list(ds.maxshape),
        "filters": filters,
        "fillvalue": fill,
    }
    return {"kind": "dataset", "attrs": _attrs(ds, f), "meta": meta, "values": _values(ds, f)}


def _hdf5(path: Path) -> dict:
    objects = {}
    with h5py.File(path, "r") as f:
        def walk(group, name):
            objects[name] = {"kind": "group", "attrs": _attrs(group, f)}
            for key in sorted(group):
                child = f"{name.rstrip('/')}/{key}"
                link = group.get(key, getlink=True)
                if isinstance(link, h5py.SoftLink):
                    objects[child] = {"kind": "softlink", "target": link.path}
                elif isinstance(link, h5py.ExternalLink):
                    objects[child] = {"kind": "externallink", "file": link.filename,
                                      "target": link.path}
                elif isinstance(group[key], h5py.Group):
                    walk(group[key], child)
                else:
                    objects[child] = _dataset(group[key], f)
        walk(f, "/")
    return {"kind": "hdf5", "objects": objects}


# ---------------------------------------------------------------------------
# text


def _text(path: Path) -> dict:
    with open(path, "rb") as raw:
        gzipped = raw.read(2) == GZIP_MAGIC
    whole, blocks, total = _hasher(), [], 0
    first_line = None
    integer = True
    in_header = True  # Matrix Market comment lines lead the file
    with (gzip.open(path, "rb") if gzipped else open(path, "rb")) as fh:
        carry = b""
        while True:
            block = fh.read(TEXT_BLOCK_BYTES)
            if not block:
                break
            whole.update(block)
            blocks.append(_short(block))
            total += len(block)
            if first_line is None:
                first_line = block.split(b"\n", 1)[0][:200]
            if not first_line.startswith(b"%%MatrixMarket"):
                continue
            body = carry + block
            carry = b""
            pos = 0
            while in_header and pos < len(body):
                if not body.startswith(b"%", pos):
                    in_header = False
                    break
                end = body.find(b"\n", pos)
                if end < 0:  # a comment line runs on into the next block
                    carry, pos = body[pos:], len(body)
                    break
                pos = end + 1
            if not in_header and body[pos:].translate(None, INTEGER_TEXT):
                integer = False
    out = {"kind": "text", "gzip": gzipped, "bytes": total, "digest": whole.hexdigest(),
           "block_bytes": TEXT_BLOCK_BYTES, "blocks": blocks}
    if first_line is not None and first_line.startswith(b"%%MatrixMarket"):
        out["mtx_header"] = first_line.decode("ascii", "replace").strip()
        out["integer_text"] = integer
    return out


# ---------------------------------------------------------------------------
# manifests and their differences


def manifest(path) -> dict:
    path = Path(path)
    if path.is_dir():
        return {"kind": "folder", "entries": {
            str(p.relative_to(path)): manifest(p) for p in sorted(path.rglob("*")) if p.is_file()
        }}
    if h5py.is_hdf5(path):
        return _hdf5(path)
    return _text(path)


def digest(m: dict) -> str:
    """One hash of a whole manifest: equal manifests, equal digests."""
    return hashlib.blake2b(json.dumps(m, sort_keys=True).encode(), digest_size=16).hexdigest()


def _first_block(a: dict, b: dict):
    for i, (x, y) in enumerate(zip(a["blocks"], b["blocks"])):
        if x != y:
            return i
    return min(len(a["blocks"]), len(b["blocks"]))


def diff(a: dict, b: dict, where: str = "") -> list:
    """How manifest `b` differs from `a`, as readable lines; empty when equal."""
    here = where or "."
    if a.get("kind") != b.get("kind"):
        return [f"{here}: {a.get('kind')} against {b.get('kind')}"]
    kind, out = a["kind"], []
    if kind == "folder":
        for name in sorted(set(a["entries"]) | set(b["entries"])):
            if name not in b["entries"]:
                out.append(f"{name}: only in the reference")
            elif name not in a["entries"]:
                out.append(f"{name}: only in this output")
            else:
                out += diff(a["entries"][name], b["entries"][name], name)
        return out
    if kind == "text":
        for key in ("gzip", "mtx_header", "integer_text", "bytes"):
            if a.get(key) != b.get(key):
                out.append(f"{here}: {key} {a.get(key)!r} against {b.get(key)!r}")
        if a["digest"] != b["digest"]:
            i = _first_block(a, b)
            out.append(f"{here}: decompressed text differs from byte {i * a['block_bytes']:,}")
        return out
    if kind != "hdf5":
        return [f"{here}: cannot compare a {kind}"]
    oa, ob = a["objects"], b["objects"]
    for name in sorted(set(oa) | set(ob)):
        if name not in ob:
            out.append(f"{name}: only in the reference")
            continue
        if name not in oa:
            out.append(f"{name}: only in this output")
            continue
        x, y = oa[name], ob[name]
        if x["kind"] != y["kind"]:
            out.append(f"{name}: {x['kind']} against {y['kind']}")
            continue
        if x["kind"] in ("softlink", "externallink"):
            if x != y:
                out.append(f"{name}: link target differs")
            continue
        for attr in sorted(set(x["attrs"]) | set(y["attrs"])):
            if x["attrs"].get(attr) != y["attrs"].get(attr):
                out.append(f"{name}: attribute {attr} differs")
        if x["kind"] != "dataset":
            continue
        for key in sorted(set(x["meta"]) | set(y["meta"])):
            if x["meta"].get(key) != y["meta"].get(key):
                out.append(f"{name}: {key} {x['meta'].get(key)!r} against {y['meta'].get(key)!r}")
        if x["values"]["digest"] != y["values"]["digest"]:
            if x["values"]["block_rows"] == y["values"]["block_rows"]:
                i = _first_block(x["values"], y["values"])
                rows = x["values"]["block_rows"]
                out.append(f"{name}: values differ from row {i * rows:,} (block of {rows:,} rows)")
            else:
                out.append(f"{name}: values differ")
    return out


def save(m: dict, path: Path, **extra) -> None:
    """Write a manifest gzipped, atomically, with any extra fields beside it."""
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    with gzip.open(tmp, "wt") as fh:
        json.dump({**extra, "manifest": m}, fh, sort_keys=True)
    tmp.replace(path)


def load(path: Path) -> dict:
    with gzip.open(path, "rt") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# self-check


def _selftest() -> None:
    import zlib

    def store(path, *, raw=False, level=4, chunks=(1000,), change=None, attr=None):
        rng = np.random.default_rng(0)
        data = rng.integers(0, 50, 25_000).astype(np.float32)
        if change is not None:
            data[change] += 1
        with h5py.File(path, "w") as f:
            f.attrs["encoding-type"] = "anndata"
            x = f.create_group("X")
            x.attrs["encoding-type"] = "csr_matrix"
            x.attrs["shape"] = np.array([100, 1000])
            ds = x.create_dataset("data", shape=data.shape, dtype=data.dtype, chunks=chunks,
                                  compression="gzip", compression_opts=level, maxshape=(None,))
            if raw:  # complete chunks compressed outside HDF5, as the candidate's workers do
                for lo in range(0, data.size, chunks[0]):
                    piece = np.zeros(chunks, dtype=data.dtype)
                    part = data[lo:lo + chunks[0]]
                    piece[:part.size] = part
                    ds.id.write_direct_chunk((lo,), zlib.compress(piece.tobytes(), level))
            else:
                ds[...] = data
            obs = f.create_group("obs")
            names = np.array([f"cell-{i}é" for i in range(100)], dtype=object)
            obs.create_dataset("_index", data=names, dtype=h5py.string_dtype())
            if attr is not None:
                obs.attrs[attr] = "x"

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        store(tmp / "a.h5ad")
        store(tmp / "raw.h5ad", raw=True)
        store(tmp / "changed.h5ad", change=24_999)
        store(tmp / "level.h5ad", level=6)
        store(tmp / "chunks.h5ad", chunks=(500,))
        store(tmp / "attr.h5ad", attr="extra")
        ref = manifest(tmp / "a.h5ad")
        assert diff(ref, manifest(tmp / "a.h5ad")) == []
        assert digest(ref) == digest(manifest(tmp / "a.h5ad"))
        assert diff(ref, manifest(tmp / "raw.h5ad")) == [], diff(ref, manifest(tmp / "raw.h5ad"))
        changed = diff(ref, manifest(tmp / "changed.h5ad"))
        assert changed == ["/X/data: values differ from row 0 (block of 16,777,216 rows)"], changed
        assert any("filters" in line for line in diff(ref, manifest(tmp / "level.h5ad")))
        assert any("chunks" in line for line in diff(ref, manifest(tmp / "chunks.h5ad")))
        assert diff(ref, manifest(tmp / "attr.h5ad")) == ["/obs: attribute extra differs"]

        text = b"%%MatrixMarket matrix coordinate real general\n%\n3 3 2\n1 1 4\n3 2 17\n"
        (tmp / "one.mtx.gz").write_bytes(gzip.compress(text, mtime=0))
        # The same text as two members, as the candidate's workers write it.
        (tmp / "two.mtx.gz").write_bytes(gzip.compress(text[:50], mtime=0)
                                          + gzip.compress(text[50:], mtime=0))
        (tmp / "real.mtx.gz").write_bytes(gzip.compress(text.replace(b"17\n", b"1.5\n")))
        one = manifest(tmp / "one.mtx.gz")
        assert one["integer_text"] is True and one["mtx_header"].endswith("real general")
        assert diff(one, manifest(tmp / "two.mtx.gz")) == []
        real = manifest(tmp / "real.mtx.gz")
        assert real["integer_text"] is False
        assert any("decompressed text differs" in line for line in diff(one, real))

        (tmp / "folder").mkdir()
        (tmp / "folder" / "matrix.mtx.gz").write_bytes((tmp / "one.mtx.gz").read_bytes())
        folder = manifest(tmp / "folder")
        (tmp / "folder" / "barcodes.tsv").write_text("a\n")
        assert diff(folder, manifest(tmp / "folder")) == ["barcodes.tsv: only in this output"]

        save(ref, tmp / "ref.json.gz", run={"variant": "base"})
        assert load(tmp / "ref.json.gz")["manifest"] == ref
    print("equivalence selftest passed")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    one = sub.add_parser("manifest", help="describe an output")
    one.add_argument("output", type=Path)
    one.add_argument("-o", "--out", type=Path, help="save it gzipped here, not to stdout")
    two = sub.add_parser("compare", help="compare two outputs, or two saved manifests")
    two.add_argument("a", type=Path)
    two.add_argument("b", type=Path)
    text = sub.add_parser("integer-text", help="exit 0 if a Matrix Market file holds integers only")
    text.add_argument("file", type=Path)
    sub.add_parser("selftest")
    args = parser.parse_args(argv)

    if args.action == "selftest":
        _selftest()
        return 0
    if args.action == "manifest":
        m = manifest(args.output)
        if args.out:
            save(m, args.out, digest=digest(m))
        else:
            json.dump(m, sys.stdout, sort_keys=True)
        print(digest(m), file=sys.stderr)
        return 0
    if args.action == "integer-text":
        m = manifest(args.file)
        found = m.get("integer_text")
        print(f"{m.get('mtx_header')}: integer_text={found}")
        return 0 if found else 1

    def side(path):
        return load(path)["manifest"] if path.name.endswith(".json.gz") else manifest(path)
    lines = diff(side(args.a), side(args.b))
    print("\n".join(lines) if lines else "equivalent")
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main())
