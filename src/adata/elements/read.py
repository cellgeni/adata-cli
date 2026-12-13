"""Reading AnnData elements, in every layout the spec has ever used.

Elements that logically hold one column of text are stored four different ways
depending on which anndata wrote the file:

* a plain dataset of bytes or vlen str (`string-array`, or untagged in 0.7.x),
* a group of `categories` + `codes` (`categorical`),
* a dataset of codes plus a `categories` attribute (legacy 0.7.x categorical),
* a group of `values` + `mask` (`nullable-string-array`, what anndata >= 0.11
  writes for every string column *including the dataframe index*).

The last case is why this module exists: code that assumed an index was always
a dataset fails outright on any recent file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from adata.elements import spec
from adata.storage import (
    decode_chunks,
    is_dataset,
    is_group,
    is_hdf5_dataset,
    is_zarr_array,
    refuse_outside_data,
)

#: Bytes of text a read of a store's array holds at once: the one budget
#: every such read is sized by. Text stored at a fixed width costs that
#: width for every row read, however short its values, and a compressed
#: dataset reads back as wide as it says, so such a dataset is read as many
#: rows at a time as this holds (`text_rows`, which caps a block and never
#: grows one), and one whose single row is wider is refused. A loom's
#: global attributes may hold no more than this once read
#: (`conversion.scope.MAX_METADATA_BYTES` is this); other text a converter
#: holds whole (a loom's gene attributes, a 10x matrix's features) is
#: refused past this only when it also holds more than `STORED_RATIO`
#: times what the file stores of it (`check_held`).
#:
#: Not `formats.textio.TEXT_BLOCK_BYTES`: that is the 16 MiB block raw text
#: files (MTX, TSV, CSV) are read in, and the longest line their Matrix
#: Market readers take (`MAX_LINE_BYTES`).
TEXT_BYTES = 64 << 20

#: What a value of text costs once read beyond its own bytes: its Python
#: str's header and its slot in an object array. Text held whole costs it
#: for every value, however short, or never written, the values are.
VALUE_BYTES = 64

#: How many times what a file stores of text held whole that text may
#: hold once read, past `TEXT_BYTES`. Text compresses a few times, some ten
#: at most in what Cell Ranger and loompy write; a crafted file a thousand.
STORED_RATIO = 64

#: The dtype kinds that hold text: bytes and unicode at a fixed width, and
#: variable-length text, as Python objects or numpy's StringDType ("T"),
#: which zarr-python 3 reports for VariableLengthUTF8 (v3) and VLenUTF8 (v2).
TEXT_KINDS = "SUOT"

#: Bytes a categorical's labels may take once read, `VALUE_BYTES` a label
#: included, to be held whole between blocks of the column. A larger
#: dictionary is read a window of rows at a time, only the labels those
#: rows' codes use (`_Dictionary`): held whole, a column of 4,268,662 cell
#: ids took 0.74 GB to export to CSV, whatever --chunk was.
CATEGORY_CACHE_BYTES = 8 << 20

#: Labels of variable-length text read to judge what the whole dictionary
#: would take: the first this many. A dictionary no longer than this is that
#: read, and kept.
CATEGORY_SAMPLE = 1024

#: Rows of a column whose labels are read together, when its dictionary is
#: too large to hold: the block asked for, or this many from its first row
#: when the block is shorter. Each block of --chunk rows reading its own
#: labels decoded, on Zarr, every chunk of the dictionary its codes touch,
#: all of them when the codes are scattered: 200 blocks of 10,000 rows took
#: 34 s against 6 s for the dictionary held whole.
LABEL_WINDOW_ROWS = 1 << 16

#: A window's labels are read as the one slice they span when it holds at
#: most this many labels for each one the window uses. Further apart, they
#: are read by index: a slice costs each label it spans, while a read by
#: index costs a microsecond or so a label on HDF5, and on Zarr the chunks
#: it touches.
SPAN_RATIO = 8

#: Labels one read of a dictionary takes at most, slice or index alike, and
#: fewer of fixed-width text that `TEXT_BYTES` holds fewer of.
GATHER_LABELS = 1 << 16


def _object_array(values: List[str], shape: Tuple[int, ...]) -> np.ndarray:
    """`values` as an object array of `shape`, each its own Python str."""
    out = np.empty(len(values), dtype=object)
    out[:] = values
    return out.reshape(shape)


def decode_str_array(array: np.ndarray) -> np.ndarray:
    """Decode an array of bytes, text or numbers to an object array of str.

    Each value costs its own length. A numpy `<U` array is as wide as its
    longest value in every row, so one long value made a block of short ones
    cost the block's rows times that value: a 100,000-character note made
    a 10,000-row block of an obs column take 4 GB.
    """
    arr = np.asarray(array)
    kind = arr.dtype.kind
    if kind in ("S", "O", "T"):
        decoded = [
            (
                v.decode("utf-8", errors="replace")
                if isinstance(v, (bytes, np.bytes_))
                else str(v)
            )
            for v in arr.reshape(-1)
        ]
    elif kind == "U":
        decoded = arr.reshape(-1).tolist()
    else:
        # Numbers as numpy writes them: a float32 0.1 as "0.1", not as the
        # float64 it widens to. A number's text is never long.
        decoded = arr.astype(str).reshape(-1).tolist()
    return _object_array(decoded, arr.shape)


def location(obj: Any) -> str:
    """An element's path, and the file that holds it where that is known,
    for a refusal to name: `row_attrs/Gene in pbmc.loom`."""
    name = str(getattr(obj, "name", None) or "?").lstrip("/") or "/"
    file = getattr(obj, "file", None)  # h5py
    if file is not None:
        filename = getattr(file, "filename", None)
    else:  # zarr, its store perhaps wrapped (a WrapperStore keeps it as `_store`)
        store = getattr(getattr(obj, "store_path", None), "store", None)
        while store is not None and not hasattr(store, "root") and hasattr(store, "_store"):
            store = store._store
        filename = getattr(store, "root", None)
    return f"{name} in {Path(str(filename)).name}" if filename else name


def text_width(obj: Any) -> int:
    """The bytes one row of a fixed-width text dataset takes, as stored and
    as read: 0 for numbers and variable-length text, whose rows take what
    their values hold."""
    dtype = np.dtype(getattr(obj, "dtype", np.float64))
    if dtype.kind not in "SU":
        return 0
    shape = tuple(getattr(obj, "shape", ()) or ())
    return dtype.itemsize * int(np.prod(shape[1:], dtype=np.int64))


def chunk_bytes(obj: Any) -> int:
    """Bytes one of a dataset's chunks holds: what a read of any row of it
    unpacks, since a compressed chunk is decompressed whole, whatever the
    read takes of it. 0 for a dataset stored whole. The chunk's shape is
    the file's to say: it can be larger than the dataset."""
    chunks = getattr(obj, "chunks", None)
    if not chunks:
        return 0
    return np.dtype(obj.dtype).itemsize * int(np.prod(chunks, dtype=np.int64))


def check_chunks(obj: Any) -> None:
    """Refuse a dataset whose chunks hold more than `TEXT_BYTES`: no read
    of it, however few rows, holds less."""
    size = chunk_bytes(obj)
    if size > TEXT_BYTES:
        raise ValueError(
            f"{location(obj)} is stored in chunks of {size:,} bytes, more than the "
            f"{TEXT_BYTES:,} bytes adata reads at once: a read of any row of it "
            "unpacks a whole chunk."
        )


def check_row_width(obj: Any) -> int:
    """Refuse a dataset of any dtype one row of which, or one chunk of
    which, holds more than `TEXT_BYTES`, so that no block read of it need;
    return the row's width. For records holding text, and matrices, which
    are read a whole number of rows at a time."""
    shape = tuple(getattr(obj, "shape", ()) or ())
    width = np.dtype(obj.dtype).itemsize * int(np.prod(shape[1:], dtype=np.int64))
    if width > TEXT_BYTES:
        raise ValueError(
            f"{location(obj)} stores {width:,} bytes a row, more than the "
            f"{TEXT_BYTES:,} bytes adata reads at once."
        )
    check_chunks(obj)
    return width


def check_text_width(obj: Any) -> int:
    """Refuse a fixed-width text dataset one row of which, or one chunk of
    which (`check_chunks`), holds more than `TEXT_BYTES`, so that no read of
    it can hold less; return its row's width. What text held whole holds
    once read is `check_held_whole`'s to bound."""
    width = text_width(obj)
    if width > TEXT_BYTES:
        raise ValueError(
            f"{location(obj)} stores text {width:,} bytes wide a row, more than "
            f"the {TEXT_BYTES:,} bytes of text adata reads at once."
        )
    if width:
        check_chunks(obj)
    return width


def stored_bytes(obj: Any) -> int:
    """Bytes a file stores of a dataset, compressed as it is: HDF5's
    allocated storage, 0 for one never written. Where that cannot be told,
    the dataset as read, which then bounds nothing."""
    get = getattr(getattr(obj, "id", None), "get_storage_size", None)
    if get is not None:
        return int(get())
    shape = tuple(getattr(obj, "shape", ()) or ())
    return np.dtype(obj.dtype).itemsize * int(np.prod(shape, dtype=np.int64))


def check_held(where: str, *, held: int, raw: int, stored: int) -> None:
    """Refuse text held whole that would hold `held` bytes once read, each
    value's cost included, from `raw` bytes as read and `stored` bytes in
    the file: more than `TEXT_BYTES`, and more than `STORED_RATIO` times
    what the file stores, which only a crafted file inflates to."""
    if held > TEXT_BYTES and raw > STORED_RATIO * stored:
        raise ValueError(
            f"{where} would hold {held:,} bytes of text once read, from {stored:,} "
            f"bytes stored: more than the {TEXT_BYTES:,} bytes of text adata reads "
            f"whole, and than {STORED_RATIO} times what the file stores."
        )


def check_held_whole(datasets: Sequence[Any], where: str) -> None:
    """Refuse text a converter holds whole together, as var holds a loom's
    gene attributes or a 10x matrix's features, by `check_held`: past
    `TEXT_BYTES` once read, and past `STORED_RATIO` times what the file
    stores of it.

    Together, since each dataset under a bound left their sum unbounded:
    16 gene attributes, each 60 MB once read, took 1.2 GB from a 985 KB
    loom. And against what the file stores, never declared sizes alone,
    which refused honest files: 2.3M ATAC peak ids stored 30 bytes wide
    declare 69 MB, from some 15 MB gzip'd. A value costs its str's header
    too (`VALUE_BYTES`), so text of short values, or of none
    (variable-length text never written), costs memory no width shows:
    5,000,000 unwritten names took 606 MB from a 17 KB file. Only text is
    counted: `datasets` may hold numbers too.
    """
    texts = [ds for ds in datasets if np.dtype(ds.dtype).kind in TEXT_KINDS]
    values = [int(np.prod(tuple(ds.shape or ()), dtype=np.int64)) for ds in texts]
    raw = sum(n * np.dtype(ds.dtype).itemsize for n, ds in zip(values, texts))
    check_held(
        where, held=raw + sum(values) * VALUE_BYTES, raw=raw,
        stored=sum(stored_bytes(ds) for ds in texts),
    )


def rows_within(width: int, most: int) -> int:
    """Rows `width` bytes wide that `TEXT_BYTES` holds, at most `most` and
    one at least: the budget caps a block, and never grows one."""
    return max(1, min(int(most), TEXT_BYTES // max(1, width)))


def text_rows(obj: Any, rows: int) -> int:
    """Rows of `obj` to read at once, at most `rows` and one at least: as
    many as `TEXT_BYTES` holds at its stored width, if it is fixed-width
    text (`check_text_width` refuses a row wider than that)."""
    width = check_text_width(obj)
    return rows_within(width, rows) if width else max(1, int(rows))


def read_block(obj: Any, start: int, end: int) -> np.ndarray:
    """Rows [start, end) of a dataset: numbers as stored, and text as an
    object array of str (`decode_str_array`).

    Fixed-width text is read `text_rows` rows at a time and decoded block
    by block, so it holds at most `TEXT_BYTES` at its stored width whatever
    the caller asks for: a compressed `S100000` column read 262,144 rows at
    once took 26 GB.
    """
    if np.dtype(obj.dtype).kind not in TEXT_KINDS:
        return np.asarray(obj[start:end])
    step = text_rows(obj, end - start)
    if end - start <= step:
        return decode_str_array(np.asarray(obj[start:end]))
    return np.concatenate(
        [
            decode_str_array(np.asarray(obj[lo : min(lo + step, end)]))
            for lo in range(start, end, step)
        ]
    )


def read_whole(obj: Any) -> np.ndarray:
    """A whole dataset, as `read_block` reads its rows; a scalar as a 0-d
    array."""
    shape = tuple(getattr(obj, "shape", ()) or ())
    if shape:
        return read_block(obj, 0, shape[0])
    value = np.asarray(obj[()])
    return decode_str_array(value) if value.dtype.kind in TEXT_KINDS else value


def element_len(obj: Any) -> int:
    """Length along the first axis, whether `obj` is a dataset or a group.

    Handles the masked (`values`/`mask`) and categorical group layouts, so
    callers never need to know how a column happens to be stored.
    """
    if is_dataset(obj):
        shape = getattr(obj, "shape", None)
        if not shape:
            raise ValueError("Element is a scalar and has no length.")
        return int(shape[0])

    if is_group(obj):
        enc = spec.encoding_type(obj)
        if enc in spec.MASKED_TYPES or "values" in obj:
            return int(obj["values"].shape[0])
        if enc == spec.CATEGORICAL or "codes" in obj:
            return int(obj["codes"].shape[0])
        raise TypeError(
            f"Cannot determine length of group with encoding {enc!r}: "
            "expected 'values' or 'codes'."
        )

    raise TypeError(f"Unsupported element type: {type(obj)}")


def resolve_index(group: Any, axis: Optional[str] = None) -> Tuple[Any, str]:
    """Return the ``(index_element, index_name)`` of a dataframe group.

    Honours the declared ``_index`` attribute first and only then falls back to
    the ``obs_names``/``var_names`` convention -- the reverse of that order
    picks the wrong column on a file carrying both.
    """
    index_name = spec.decode_attr(group.attrs.get("_index", None))

    candidates: List[str] = []
    if index_name:
        candidates.append(str(index_name))
    if axis == "obs":
        candidates.append("obs_names")
    elif axis == "var":
        candidates.append("var_names")
    else:
        candidates.extend(("obs_names", "var_names"))
    candidates.append("_index")

    for name in candidates:
        if name in group:
            return group[name], name

    raise KeyError(
        f"Could not find an index in group {getattr(group, 'name', '?')!r}; "
        f"tried {candidates}."
    )


def dataframe_columns(group: Any, index_name: Optional[str] = None) -> List[str]:
    """Return a dataframe group's data columns in their authored order.

    The spec records original column order in the `column-order` attribute;
    without it the order would be whatever the backend enumerates, which is
    alphabetical on HDF5. Columns present on disk but absent from the
    attribute are appended so nothing is ever dropped.
    """
    if index_name is None:
        try:
            _, index_name = resolve_index(group)
        except KeyError:
            index_name = None

    skip = set(spec.RESERVED_DATAFRAME_KEYS)
    if index_name:
        skip.add(index_name)

    present = [k for k in group.keys() if k not in skip]

    declared = group.attrs.get("column-order", None)
    if declared is None:
        return present

    ordered = [
        str(spec.decode_attr(c))
        for c in np.asarray(declared).reshape(-1).tolist()
    ]
    seen = set()
    out = [c for c in ordered if c in present and not (c in seen or seen.add(c))]
    out.extend(c for c in present if c not in seen)
    return out


def _categorical_cache_key(col: Any, parent_group: Any | None = None) -> str:
    col_name = getattr(col, "name", None)
    if isinstance(col_name, str) and col_name:
        return col_name

    if parent_group is not None:
        parent_name = getattr(parent_group, "name", "")
        rel_name = getattr(col, "path", "")
        if parent_name or rel_name:
            return f"{parent_name}/{rel_name}"

    return repr(col)


def categories_dataset(col: Any, parent_group: Any | None = None) -> Any:
    """The dataset holding a categorical column's labels, modern or legacy,
    unread: its length says how many there are without reading them."""
    if is_group(col):
        return col["categories"]

    cats_ref = col.attrs.get("categories", None)
    if cats_ref is not None and is_hdf5_dataset(col):
        # Legacy 0.7.x HDF5: an object reference into __categories. It can
        # reach an object no link names, which no walk of the file met.
        labels = col.file[cats_ref]
        if labels.name is None:
            raise ValueError(
                f"The categories of {col.name} are an object with no name in "
                "the file, which adata does not read."
            )
        refuse_outside_data(labels)
        return labels

    if parent_group is not None and "__categories" in parent_group:
        col_name = str(getattr(col, "name", "")).split("/")[-1]
        cats_grp = parent_group["__categories"]
        if col_name in cats_grp:
            return cats_grp[col_name]

    if cats_ref is not None and isinstance(cats_ref, (str, bytes)):
        # Legacy Zarr: `categories` names the labels' array by path, relative
        # to the frame (`__categories/<key>`, as anndata 0.7 wrote it).
        path = spec.decode_attr(cats_ref).lstrip("/")
        if parent_group is not None and path.split("/")[-1] in parent_group:
            return parent_group[path.split("/")[-1]]

    raise KeyError(
        f"Cannot find categories for categorical column "
        f"{getattr(col, 'name', '?')!r}."
    )


def read_categories(col: Any, parent_group: Any | None = None) -> np.ndarray:
    """Read the category labels of a categorical column, modern or legacy,
    as an object array of str: numeric categories as numpy writes them."""
    return decode_str_array(read_whole(categories_dataset(col, parent_group))).reshape(-1)


def is_ordered(col: Any, parent_group: Any | None = None) -> bool:
    """Whether a categorical column declares an order over its categories.

    anndata 0.7 kept a column's `ordered` on its labels, in `__categories`,
    not on the codes, so a legacy column (a dataset of codes) is looked up
    there too: reading only the codes made every such column unordered.
    """
    if spec.decode_attr(col.attrs.get("ordered", False)):
        return True
    if is_dataset(col) and "categories" in col.attrs:
        try:
            labels = categories_dataset(col, parent_group)
        except KeyError:
            return False
        return bool(spec.decode_attr(labels.attrs.get("ordered", False)))
    return False


class _Dictionary:
    """A categorical's labels, too many to hold whole: read for a window of
    rows at a time, only those the window's codes use.

    It keeps the window's codes, and the labels they use beside the codes
    of those labels (sorted, unique), so the blocks a caller reads in turn
    find theirs here until one runs past the window.
    """

    __slots__ = ("labels", "size", "start", "codes", "used", "found")

    def __init__(self, labels: Any, size: int) -> None:
        self.labels = labels
        self.size = size
        self.start = 0
        self.codes = np.empty(0, dtype=np.int64)
        self.used = np.empty(0, dtype=np.int64)
        self.found = np.empty(0, dtype=object)

    def codes_for(self, codes: Any, start: int, end: int) -> np.ndarray:
        """Codes of rows [start, end), read with the next
        `LABEL_WINDOW_ROWS` rows' and their labels unless the window held
        already covers them."""
        end = max(start, min(end, int(codes.shape[0])))
        if not self.start <= start <= end <= self.start + self.codes.size:
            stop = min(int(codes.shape[0]), max(end, start + LABEL_WINDOW_ROWS))
            window = np.asarray(codes[start:stop], dtype=np.int64)
            self.used = np.unique(window[(window >= 0) & (window < self.size)])
            self.found = _gather_labels(self.labels, self.used)
            self.start, self.codes = start, window
        return self.codes[start - self.start : end - self.start]


def _labels_between(labels: Any, lo: int, hi: int) -> np.ndarray:
    """Labels [lo, hi) as str, numbers as numpy writes them."""
    return decode_str_array(read_block(labels, lo, hi)).reshape(-1)


def _dictionary(col: Any, parent_group: Any | None = None) -> Any:
    """A categorical's labels as an object array of str, if they take at
    most `CATEGORY_CACHE_BYTES` once read; otherwise a `_Dictionary` to read
    them from a window of rows at a time.

    What fixed-width text and numbers take is told by their dtype. What
    variable-length text takes is judged from its first `CATEGORY_SAMPLE`
    labels, which are the whole dictionary when it has no more: an estimate,
    which a sorted dictionary whose later labels are far longer exceeds.
    """
    labels = categories_dataset(col, parent_group)
    size = int(labels.shape[0])
    kind = np.dtype(labels.dtype).kind
    sample = np.empty(0, dtype=object)
    if kind in "OT":
        sample = _labels_between(labels, 0, min(size, CATEGORY_SAMPLE))
        if size <= CATEGORY_SAMPLE:
            return sample
        each = sum(map(len, sample.tolist())) / len(sample)
    elif kind in "SU":
        each = text_width(labels)
    else:
        each = 32  # a number's text is never longer
    if size * (each + VALUE_BYTES) <= CATEGORY_CACHE_BYTES:
        rest = _labels_between(labels, sample.size, size)
        return np.concatenate([sample, rest]) if sample.size else rest
    return _Dictionary(labels, size)


def _gather_labels(labels: Any, wanted: np.ndarray) -> np.ndarray:
    """The labels at `wanted`, which is sorted and unique, as str.

    As the one slice they span when that is at most `SPAN_RATIO` labels for
    each one wanted, read `GATHER_LABELS` at a time; otherwise by index, as
    many at once, a read on Zarr touching no more chunks than they fill.
    Either way a read holds a bounded number of labels, however many the
    dictionary has.
    """
    out = np.empty(wanted.size, dtype=object)
    if not wanted.size:
        return out
    step = text_rows(labels, GATHER_LABELS)
    first, last = int(wanted[0]), int(wanted[-1]) + 1
    if last - first <= SPAN_RATIO * wanted.size:
        for lo in range(first, last, step):
            hi = min(lo + step, last)
            a, b = np.searchsorted(wanted, [lo, hi])
            if b > a:
                out[a:b] = _labels_between(labels, lo, hi)[wanted[a:b] - lo]
        return out
    # Both backends take an index only sorted, which `wanted` is. Zarr
    # decodes every chunk one read touches at once, so a read by index
    # across all of them held the whole dictionary, decoded, for a moment:
    # there a read touches no more chunks than `step` labels fill, one at
    # least. HDF5 decodes a read's chunks one at a time.
    zarr = is_zarr_array(labels)
    unit = (decode_chunks(labels) or (0,))[0] if zarr else 0
    bounds = [0, wanted.size]
    if unit:
        ids = wanted // unit
        firsts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        bounds = firsts[:: max(1, step // unit)].tolist() + [wanted.size]
    by_index = labels.oindex if zarr else labels
    for lo, hi in zip(bounds, bounds[1:]):
        for a in range(lo, hi, step):
            b = min(a + step, hi)
            out[a:b] = decode_str_array(np.asarray(by_index[wanted[a:b]])).reshape(-1)
    return out


def read_categorical_column(
    col: Any,
    start: int,
    end: int,
    cache: Dict[str, Any],
    parent_group: Any | None = None,
) -> List[str]:
    """Read rows [start, end) of a categorical column as strings.

    Codes outside the category range -- notably -1 -- render as empty, which is
    how the spec denotes a missing value.

    `cache` keeps, between blocks of a column, its labels when they take at
    most `CATEGORY_CACHE_BYTES`. A larger dictionary is read a window of
    rows at a time, only the labels those rows' codes use (`_Dictionary`),
    so memory follows the block, or `LABEL_WINDOW_ROWS`, and not the number
    of categories.
    """
    key = _categorical_cache_key(col, parent_group)
    if key not in cache:
        cache[key] = _dictionary(col, parent_group)
    cats = cache[key]

    codes_ds = col["codes"] if is_group(col) else col
    if isinstance(cats, _Dictionary):
        codes = cats.codes_for(codes_ds, start, end)
    else:
        codes = np.asarray(codes_ds[start:end], dtype=np.int64)
    valid = (codes >= 0) & (codes < cats.size)
    out = np.empty(codes.size, dtype=object)
    out[:] = ""
    if isinstance(cats, _Dictionary):
        out[valid] = cats.found[np.searchsorted(cats.used, codes[valid])]
    else:
        out[valid] = cats[codes[valid]]
    return out.tolist()


def _format_values(values: np.ndarray) -> List[str]:
    """Render a numeric or text array as strings without a lossy detour.

    A float32 or float16 is written at its own precision, the shortest text
    that reads back as the same value, as pandas writes it: widened to a
    Python float first, 0.1 became 0.10000000149011612.
    """
    arr = np.asarray(values)
    if arr.dtype.kind in ("O", "S", "U", "T"):
        return decode_str_array(arr).tolist()
    if arr.dtype.kind == "f" and arr.dtype.itemsize < 8:
        return [str(v) for v in arr.reshape(-1)]
    return [str(v) for v in arr.tolist()]


def read_masked_column(
    col: Any, start: int, end: int, na_repr: str = ""
) -> List[str]:
    """Read rows [start, end) of a `values`/`mask` group as strings.

    A True mask marks a missing entry, rendered as `na_repr`.
    """
    values = read_block(col["values"], start, end)
    mask = np.asarray(col["mask"][start:end], dtype=bool)
    rendered = _format_values(values)
    return [na_repr if m else v for v, m in zip(rendered, mask)]


def read_str_chunk(
    obj: Any,
    start: int,
    end: int,
    cache: Optional[Dict[str, Any]] = None,
    parent_group: Any | None = None,
    na_repr: str = "",
) -> List[str]:
    """Read rows [start, end) of any column-like element as strings.

    This is the one entry point for turning a column into text, whatever
    layout it uses on disk.
    """
    if cache is None:
        cache = {}

    if is_dataset(obj):
        if "categories" in obj.attrs:
            return read_categorical_column(obj, start, end, cache, parent_group)
        arr = read_block(obj, start, end)
        if arr.ndim != 1:
            arr = arr.reshape(-1)
        return _format_values(arr)

    if is_group(obj):
        enc = spec.encoding_type(obj)

        if enc == spec.CATEGORICAL or (enc is None and "codes" in obj):
            return read_categorical_column(obj, start, end, cache, parent_group)

        if enc in spec.MASKED_TYPES or (enc is None and "values" in obj and "mask" in obj):
            return read_masked_column(obj, start, end, na_repr=na_repr)

        raise ValueError(
            f"Unsupported group encoding {enc!r} for element "
            f"{getattr(obj, 'name', '?')!r}."
        )

    raise TypeError(f"Unsupported element type: {type(obj)}")


def read_str_all(obj: Any, chunk_size: int = 200_000, **kwargs: Any) -> List[str]:
    """Read an entire column-like element as strings, in chunks."""
    n = element_len(obj)
    cache: Dict[str, Any] = {}
    out: List[str] = []
    for start in range(0, n, chunk_size):
        out.extend(
            read_str_chunk(obj, start, min(start + chunk_size, n), cache, **kwargs)
        )
    return out


def col_chunk_as_strings(
    group: Any,
    col_name: str,
    start: int,
    end: int,
    cat_cache: Dict[str, Any],
) -> List[str]:
    """Read rows [start, end) of a named column within a dataframe group."""
    if col_name not in group:
        raise RuntimeError(
            f"Column {col_name!r} not found in group "
            f"{getattr(group, 'name', '?')!r}"
        )
    return read_str_chunk(group[col_name], start, end, cat_cache, parent_group=group)
