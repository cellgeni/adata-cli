"""Frame metadata changes inside an already staged AnnData store.

The caller validates the planned namespace before creating an output. Axis
indexes also name the rows of aligned dataframes; those change together.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, List, Optional, Sequence

import h5py
import numpy as np

from adata.elements import spec
from adata.elements.read import (
    _format_values, categories_dataset, check_row_width, dataframe_columns,
    element_len, read_str_chunk, resolve_index, text_rows,
)
from adata.elements.write import set_column_order, write_string_array
from adata.storage import (
    VLEN_ELEMENT_BYTES, RowWriter, backend_chunks, copy_attrs, copy_tree, create_dataset,
    dataset_create_kwargs, fit_chunks, is_dataset, is_group, is_hdf5_dataset, is_zarr_group,
    with_compression, write_unit_rows, zarr_format_of,
)
from adata.util.names import column_name_problem, same_file_key

TEXT_BYTES = 8 << 20
TEXT_ROWS = 4096


@dataclass(frozen=True)
class FrameSchema:
    index: str = "_index"
    columns: Sequence[str] = ()

    @classmethod
    def read(cls, frame: Any) -> FrameSchema:
        _, index = resolve_index(frame)
        return cls(index, tuple(dataframe_columns(frame, index)))

    def adding(self, names: Sequence[tuple], *, portable: bool) -> None:
        taken = [self.index, *self.columns, "__categories"]
        for option, name in names:
            problem = column_name_problem(name)
            if "\x00" in name:
                problem = "a name cannot contain a NUL character"
            if problem:
                raise ValueError(f"{option} {name!r} cannot name an obs column: {problem}.")
            if any(name == old or (portable and same_file_key(name) == same_file_key(old)) for old in taken):
                raise ValueError(f"{option} {name!r} collides with an existing obs member or another added column.")
            taken.append(name)


def _missing(values: np.ndarray) -> np.ndarray:
    if values.dtype.kind in "fc":
        return np.isnan(values)
    if values.dtype.kind == "O":
        return np.asarray([value is None for value in values], dtype=bool)
    return np.zeros(values.shape, dtype=bool)


def _index_labels(values: np.ndarray) -> List[str]:
    """Labels as text the way a pandas index makes them (`Index.astype(str)`),
    which is what anndata's names hold once a column becomes them: a number
    as the Python value it reads as. A float32 or float16 is widened to a
    float first, as an index holds it: 0.1 becomes 0.10000000149011612,
    where `_format_values` writes a column's 0.1 at its own precision."""
    arr = np.asarray(values)
    if arr.dtype.kind in ("O", "S", "U", "T"):
        return _format_values(arr)
    return [str(v) for v in arr.reshape(-1).tolist()]


def _strings(obj: Any, frame: Any, lo: int, hi: int, *, as_index: bool = False) -> List[str]:
    categorical = (
        is_group(obj) and (spec.encoding_type(obj) == spec.CATEGORICAL or "codes" in obj)
    ) or (is_dataset(obj) and "categories" in obj.attrs)
    if not categorical and not as_index:
        return read_str_chunk(obj, lo, hi, parent_group=frame)
    if not categorical:
        values = np.asarray((obj["values"] if is_group(obj) else obj)[lo:hi])
        missing = _missing(values)
        if is_group(obj):
            missing |= np.asarray(obj["mask"][lo:hi], dtype=bool)
        if np.any(missing):
            row = lo + int(np.flatnonzero(missing)[0])
            raise ValueError(f"New index has a missing label at row {row + 1:,}.")
        return _index_labels(values)
    # An index can have as many categories as rows. Gather only the labels
    # this block uses instead of caching the entire dictionary.
    codes = np.asarray((obj["codes"] if is_group(obj) else obj)[lo:hi], dtype=np.int64)
    labels = categories_dataset(obj, frame)
    if as_index and np.any((codes < 0) | (codes >= labels.shape[0])):
        row = lo + int(np.flatnonzero((codes < 0) | (codes >= labels.shape[0]))[0])
        raise ValueError(f"New index has a missing or invalid categorical label at row {row + 1:,}.")
    valid = np.unique(codes[(codes >= 0) & (codes < labels.shape[0])])
    values = np.asarray(labels[valid]) if valid.size else np.asarray([], dtype=str)
    if as_index and np.any(_missing(values)):
        missing = np.isin(codes, valid[_missing(values)])
        row = lo + int(np.flatnonzero(missing)[0])
        raise ValueError(f"New index has a missing label at row {row + 1:,}.")
    found = dict(zip(valid.tolist(), (_index_labels if as_index else _format_values)(values)))
    return [found.get(int(code), "") for code in codes]


def _rows_array(obj: Any) -> Any:
    """The array read a row at a time: the dataset itself, a nullable
    group's values or a categorical group's codes."""
    if is_group(obj) and "codes" in obj:
        return obj["codes"]
    if is_group(obj) and "values" in obj:
        return obj["values"]
    return obj


def _aligned(rows: int, unit: int) -> int:
    """`rows`, cut to a whole number of `unit`s when one fits."""
    return rows // unit * unit if 1 < unit <= rows else rows


def _name_rows(obj: Any, frame: Any, suffix: str, rows: int) -> int:
    data = obj
    if (is_group(obj) and "codes" in obj) or (is_dataset(obj) and "categories" in obj.attrs):
        data = categories_dataset(obj, frame)
    elif is_group(obj) and "values" in obj:
        data = obj["values"]
    check_row_width(data)
    step = text_rows(data, rows)
    width = data.dtype.itemsize if data.dtype.kind in ("S", "U") else 8
    # Include the stored bytes and the widest decoded representation, as
    # well as the suffix. A nullable group has no dtype of its own.
    per_row = 64 + 5 * width + len(suffix.encode("utf-8")) * 4
    if per_row > TEXT_BYTES:
        raise ValueError(f"Index {getattr(obj, 'name', '?')} has a text row exceeding {TEXT_BYTES:,} bytes.")
    return max(1, min(step, TEXT_BYTES // per_row))


def name_blocks(
    obj: Any, frame: Any, *, suffix: str = "", rows: Optional[int] = None,
    as_index: bool = False,
) -> Iterator[np.ndarray]:
    """Names in bounded row blocks, with fixed-width and output byte caps.

    At most `rows` a block (`TEXT_ROWS` by default), cut to whole chunks of
    the array read, so a block decodes each chunk once rather than once a
    block. A variable-length value has no readable length until decoded.
    An oversized returned block is refused rather than buffered by
    RowWriter.

    `as_index` reads a column that is to become an index: a missing label
    is refused, and labels are made text as a pandas index makes them
    (`_index_labels`).
    """
    step = _name_rows(obj, frame, suffix, TEXT_ROWS if rows is None else rows)
    step = _aligned(step, int((getattr(_rows_array(obj), "chunks", None) or (1,))[0]))
    for lo in range(0, element_len(obj), step):
        values = _strings(obj, frame, lo, lo + step, as_index=as_index)
        if sum(64 + 4 * (len(value) + len(suffix)) for value in values) > TEXT_BYTES:
            raise ValueError(f"Index {getattr(obj, 'name', '?')} has a text block exceeding {TEXT_BYTES:,} bytes.")
        yield np.asarray([value + suffix for value in values], dtype=object)


def aligned_frames(root: Any, axis: str) -> Iterator[Any]:
    """Only dataframe entries of the mapping owned by this axis."""
    mapping = {"obs": "obsm", "var": "varm", "raw/var": "raw/varm"}.get(axis)
    if mapping is not None and mapping in root:
        for key in root[mapping].keys():
            obj = root[mapping][key]
            if is_group(obj) and spec.encoding_type(obj) == spec.DATAFRAME:
                yield obj


#: Rows of variable-length text read at once to measure them: zarr decodes
#: a whole chunk for any read of it, and h5py makes an object a value.
WIDEST_ROWS = 1 << 17


def _utf8_text(ds: Any) -> bool:
    """Variable-length UTF-8 text, which a name with any suffix fits."""
    if is_hdf5_dataset(ds):
        info = h5py.check_string_dtype(ds.dtype)
        return info is not None and info.length is None and info.encoding == "utf-8"
    return np.dtype(ds.dtype).kind == "T"


def _widest(ds: Any, frame: Any, suffix: str) -> int:
    """What the widest of `ds`'s names costs held as text with `suffix`, in
    `name_blocks`' terms. Fixed-width text is reckoned by its width and
    numbers as `name_blocks` writes them; variable-length text is measured
    a run of whole chunks at a time, without making a str of each value."""
    _name_rows(ds, frame, suffix, TEXT_ROWS)  # refuses rows or chunks too wide
    extra = len(suffix)
    kind = np.dtype(ds.dtype).kind
    if kind == "S":
        return 64 + 4 * (ds.dtype.itemsize + extra)
    if kind == "U":
        return 64 + 4 * (ds.dtype.itemsize // 4 + extra)
    if kind not in "OT":
        return max((64 + 4 * len(v) for block in name_blocks(ds, frame, suffix=suffix) for v in block), default=64)
    longest = 0
    n = element_len(ds)
    step = _aligned(WIDEST_ROWS, int((getattr(ds, "chunks", None) or (1,))[0]))
    for lo in range(0, n, step):
        raw = np.asarray(ds[lo : lo + step]).reshape(-1)
        if raw.size == 0:
            continue
        if raw.dtype.kind == "T":
            longest = max(longest, int(np.strings.str_len(raw).max()))
        else:
            longest = max(longest, max((len(v) for v in raw if v is not None), default=0))
    return 64 + 4 * (longest + extra)


#: The most characters a number's label holds, by dtype kind: a bool's
#: "False", a 64-bit integer's 20 digits with its sign, a float's repr
#: ("-1.7976931348623157e+308"), and a complex's two of those.
NUMBER_CHARS = {"b": 5, "i": 20, "u": 20, "f": 24, "c": 52}


def label_cost(obj: Any, frame: Any, rows: int = TEXT_ROWS) -> int:
    """What the widest label of `obj`, a column, costs held as text, in
    `name_blocks`' terms (64 bytes and 4 a character). Fixed-width text is reckoned by its width and a number's
    text is no longer than `NUMBER_CHARS`, unread. Variable-length text, a
    categorical's by its labels, is measured without making a str of each
    value, in blocks of `rows` raised to whole chunks as `name_blocks`
    reads them."""
    data = _rows_array(obj)
    if (is_group(obj) and "codes" in obj) or (is_dataset(obj) and "categories" in obj.attrs):
        data = categories_dataset(obj, frame)
    kind = np.dtype(data.dtype).kind
    if kind in "SU":
        return _widest(data, frame, "")
    if kind not in "OT":
        return 64 + 4 * NUMBER_CHARS.get(kind, 64)
    unit = int((getattr(data, "chunks", None) or (1,))[0])
    step = _aligned(_name_rows(data, frame, "", max(rows, unit)), unit)
    longest = 0
    for lo in range(0, element_len(data), step):
        raw = np.asarray(data[lo : lo + step]).reshape(-1)
        if raw.size == 0:
            continue
        if raw.dtype.kind == "T":
            longest = max(longest, int(np.strings.str_len(raw).max()))
        else:
            longest = max(longest, max((len(v) for v in raw if v is not None), default=0))
    return 64 + 4 * longest


def label_rows(obj: Any, rows: int, cost: int) -> int:
    """Rows of `obj` to read a block at a time: `rows`, raised to one whole
    chunk of the array read where that chunk's labels fit `TEXT_BYTES` at
    `cost` each, and never more than fit. Blocks of whole chunks decode
    each chunk once: anndata's Zarr text comes in chunks of 62,500 rows,
    which blocks of 4,096 decoded 15 times over."""
    most = max(1, TEXT_BYTES // max(1, cost))
    unit = int((getattr(_rows_array(obj), "chunks", None) or (1,))[0])
    return _aligned(max(1, min(max(rows, unit), most)), unit)


def _set_aside(parent: Any, name: str) -> str:
    """Move `parent[name]` to a free temporary name, returned. HDF5 renames
    it; Zarr cannot, so it is copied, its layout kept."""
    temporary = f"__adata_old_{name}"
    taken = {same_file_key(key) for key in parent.keys()}
    while same_file_key(temporary) in taken:
        temporary += "_"
    if is_zarr_group(parent):
        copy_tree(parent[name], parent, temporary)
        del parent[name]
    else:
        parent.move(name, temporary)
    return temporary


def text_layout(like: Any, parent: Any, n: int, rows: int, compression: Optional[str]) -> dict:
    """Creation kwargs for `n` names under `parent`, laid out as `like` (an
    array of the same rows): its chunks, shards and codecs, or
    `--compression` when given, with each write unit cut to `rows` rows,
    as many as a writer holds. Without chunks, an HDF5 dataset stays
    contiguous, as anndata writes text, unless it is compressed."""
    backend = "zarr" if is_zarr_group(parent) else "hdf5"
    kw = dataset_create_kwargs(like, target_backend=backend, dst_parent=parent) if like is not None else {}
    for key in ("scaleoffset", "shuffle", "fletcher32", "fillvalue", "fill_value", "filters"):
        kw.pop(key, None)
    if compression is not None:
        kw = with_compression(kw, compression, shape=(n,), dtype=str, backend=backend,
                              zarr_format=zarr_format_of(parent))
    if n and not kw.get("chunks") and (backend == "zarr" or kw.get("compression")):
        kw["chunks"] = (n,)
    return fit_chunks(kw, (n,), backend=backend, itemsize=1, unit_bytes=max(1, rows))


def _suffix_names(parent: Any, name: str, frame: Any, suffix: str, compression: Optional[str]) -> Any:
    """Append `suffix` to every name in `parent[name]`, a 1-D array of text
    or numbers; return the array that holds them.

    Each write unit is encoded once: `RowWriter` holds a whole unit, and no
    unit holds more rows than the widest name allows in `TEXT_BYTES`. An
    array of UTF-8 text whose units fit is rewritten where it is. Anything
    else -- other text, numbers, units too large to hold -- is replaced by
    UTF-8 text laid out as it was (`text_layout`), its units cut to fit.
    """
    old = parent[name]
    n = element_len(old)
    widest = _widest(old, frame, suffix)
    if widest > TEXT_BYTES:
        raise ValueError(f"Index {getattr(old, 'name', '?')} has a text row exceeding {TEXT_BYTES:,} bytes.")
    rows = max(1, TEXT_BYTES // widest)
    temporary = None
    if _utf8_text(old) and "categories" not in old.attrs and write_unit_rows(old) <= rows:
        source = target = old
    else:
        backend = "zarr" if is_zarr_group(parent) else "hdf5"
        attrs = dict(old.attrs)
        temporary = _set_aside(parent, name)
        source = parent[temporary]
        target = create_dataset(parent, name, shape=(n,), dtype=str,
                                **text_layout(source, parent, n, rows, compression))
        copy_attrs({k: v for k, v in attrs.items() if k not in ("categories", "ordered")},
                   target.attrs, target_backend=backend)
        if spec.encoding_type(source) is not None:
            spec.set_encoding(target, spec.STRING_ARRAY)
    unit = write_unit_rows(target)
    writer = RowWriter(target, budget=rows * int(getattr(target.dtype, "itemsize", 0) or VLEN_ELEMENT_BYTES))
    for block in name_blocks(source, frame, suffix=suffix, rows=_aligned(rows, unit)):
        writer.write(np.asarray(block, dtype=target.dtype))
    writer.flush()
    if temporary is not None:
        del parent[temporary]
    return target


def suffix_index(frame: Any, suffix: str, compression: Optional[str] = None) -> Any:
    """Append `suffix` to each name of `frame`'s index, keeping its encoding:
    a categorical's labels are suffixed and its codes left as they are, so
    labels are read in order once whatever order the codes are in; a
    nullable array's values, its mask left as it is; anything else becomes
    a string array (an anndata 0.7 categorical too, which a copy has made a
    current one before this sees it). Returns the index."""
    old, name = resolve_index(frame)
    if is_group(old) and "codes" in old:
        _suffix_names(old, "categories", frame, suffix, compression)
    elif is_group(old) and "values" in old:
        _suffix_names(old, "values", frame, suffix, compression)
    else:
        _suffix_names(frame, name, frame, suffix, compression)
        spec.set_encoding(frame[name], spec.STRING_ARRAY)
    return frame[name]


def _copy_index(index: Any, frame: Any) -> None:
    """Make `frame`'s index a copy of `index`, the axis's own."""
    _, name = resolve_index(frame)
    del frame[name]
    copy_tree(index, frame, name)


def _codes_layout(group: Any, like: Any, n: int, compression: Optional[str]) -> dict:
    """Creation kwargs for a label's codes, laid out as the index (`like`,
    the array its rows are read from): chunks, shards and codecs, or
    `--compression` when given."""
    backend = "zarr" if is_zarr_group(group) else "hdf5"
    kw = dataset_create_kwargs(like, target_backend=backend, dst_parent=group)
    for key in ("scaleoffset", "shuffle", "fletcher32", "fillvalue", "fill_value", "filters"):
        kw.pop(key, None)
    if compression is not None:
        kw = with_compression(kw, compression, shape=(n,), dtype=np.int8, backend=backend,
                              zarr_format=zarr_format_of(group))
    return fit_chunks(backend_chunks(group, kw, (n,), np.int8), (n,), backend=backend, itemsize=1)


def sample_identity(root: Any, *, key: Optional[str], delimiter: Optional[str],
                    label: Optional[str], keep: Optional[str],
                    compression: Optional[str] = None) -> None:
    """Apply a preflighted sample transform; matrices are never visited.

    `compression` is `--compression`: what the names and codes written here
    are compressed with, as the rest of the output is. Without it they keep
    the index's own layout.
    """
    obs = root["obs"]
    index, name = resolve_index(obs, "obs")
    columns = dataframe_columns(obs, name)
    if keep is not None:
        copy_tree(index, obs, keep)
        columns.append(keep)
    if delimiter is not None:
        index = suffix_index(obs, delimiter + key, compression)
        # Aligned frames are named as the axis is: a copy of its new index.
        for frame in aligned_frames(root, "obs"):
            _copy_index(index, frame)
    if label is not None:
        n = element_len(index)
        group = obs.create_group(label)
        spec.set_encoding(group, spec.CATEGORICAL)
        group.attrs["ordered"] = False
        write_string_array(group, "categories", [key])
        codes = create_dataset(group, "codes", shape=(n,), dtype=np.int8,
                               **_codes_layout(group, _rows_array(index), n, compression))
        # As anndata tags them: untagged, anndata reads them with a warning.
        spec.set_encoding(codes, spec.ARRAY)
        writer = RowWriter(codes)
        for lo in range(0, n, TEXT_ROWS):
            writer.write(np.zeros(min(TEXT_ROWS, n - lo), dtype=np.int8))
        writer.flush()
        columns.append(label)
    set_column_order(obs, columns)
