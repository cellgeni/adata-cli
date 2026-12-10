"""Frame metadata changes inside an already staged AnnData store.

The caller validates the planned namespace before creating an output. Axis
indexes also name the rows of aligned dataframes; those change together.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, List, Optional, Sequence

import numpy as np

from adata.elements import spec
from adata.elements.read import (
    _format_values, categories_dataset, check_row_width, dataframe_columns,
    element_len, read_str_chunk, resolve_index, text_rows,
)
from adata.elements.strings import is_string_dtype
from adata.elements.write import set_column_order, write_string_array
from adata.storage import (
    RowWriter, copy_attrs, copy_tree, create_dataset, dataset_create_kwargs,
    backend_chunks, fit_chunks, is_dataset, is_group, is_zarr_group,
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


def _strings(obj: Any, frame: Any, lo: int, hi: int, *, present: bool = False) -> List[str]:
    categorical = (
        is_group(obj) and (spec.encoding_type(obj) == spec.CATEGORICAL or "codes" in obj)
    ) or (is_dataset(obj) and "categories" in obj.attrs)
    if not categorical and not present:
        return read_str_chunk(obj, lo, hi, parent_group=frame)
    if not categorical:
        values = np.asarray((obj["values"] if is_group(obj) else obj)[lo:hi])
        missing = _missing(values)
        if is_group(obj):
            missing |= np.asarray(obj["mask"][lo:hi], dtype=bool)
        if np.any(missing):
            row = lo + int(np.flatnonzero(missing)[0])
            raise ValueError(f"New index has a missing label at row {row + 1:,}.")
        return _format_values(values)
    # An index can have as many categories as rows. Gather only the labels
    # this block uses instead of caching the entire dictionary.
    codes = np.asarray((obj["codes"] if is_group(obj) else obj)[lo:hi], dtype=np.int64)
    labels = categories_dataset(obj, frame)
    if present and np.any((codes < 0) | (codes >= labels.shape[0])):
        row = lo + int(np.flatnonzero((codes < 0) | (codes >= labels.shape[0]))[0])
        raise ValueError(f"New index has a missing or invalid categorical label at row {row + 1:,}.")
    valid = np.unique(codes[(codes >= 0) & (codes < labels.shape[0])])
    values = np.asarray(labels[valid]) if valid.size else np.asarray([], dtype=str)
    if present and np.any(_missing(values)):
        missing = np.isin(codes, valid[_missing(values)])
        row = lo + int(np.flatnonzero(missing)[0])
        raise ValueError(f"New index has a missing label at row {row + 1:,}.")
    found = dict(zip(valid.tolist(), _format_values(values)))
    return [found.get(int(code), "") for code in codes]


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


def name_blocks(obj: Any, frame: Any, *, suffix: str = "", rows: int = TEXT_ROWS,
                present: bool = False) -> Iterator[np.ndarray]:
    """Names in bounded row blocks, with fixed-width and output byte caps.

    A variable-length value has no readable length until decoded. An
    oversized returned block is refused rather than buffered by RowWriter.
    """
    step = _name_rows(obj, frame, suffix, min(rows, TEXT_ROWS))
    for lo in range(0, element_len(obj), step):
        values = _strings(obj, frame, lo, lo + step, present=present)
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


def _write_names(frame: Any, source: Any, source_frame: Any, suffix: str) -> None:
    old, name = resolve_index(frame)
    same = getattr(old, "name", None) == getattr(source, "name", None)
    direct = is_dataset(old) and is_string_dtype(old.dtype) and old.dtype.kind in "OT" and "categories" not in old.attrs
    backend = "zarr" if is_zarr_group(frame) else "hdf5"
    temporary = None
    if direct:
        target = old
    else:
        # Preserve the source while replacing a categorical or fixed-width
        # index with variable-length UTF-8. Ordinary indexes update directly.
        if same:
            temporary = "__adata_old_index"
            taken = {same_file_key(key) for key in frame.keys()}
            while same_file_key(temporary) in taken:
                temporary += "_"
            copy_tree(old, frame, temporary)
            source = frame[temporary]
        attrs = dict(old.attrs)
        kw = dataset_create_kwargs(old, target_backend=backend, dst_parent=frame) if is_dataset(old) else {}
        for key in ("scaleoffset", "shuffle", "fletcher32", "fillvalue"):
            kw.pop(key, None)
        del frame[name]
        target = create_dataset(frame, name, shape=(element_len(source),), dtype=str, **kw)
        copy_attrs({k: v for k, v in attrs.items() if k not in ("categories", "ordered")}, target.attrs, target_backend=backend)
        spec.set_encoding(target, spec.STRING_ARRAY)
    # Check width before RowWriter buffers a physical unit of variable text.
    # A large existing unit stays on disk; it is never held beyond this cap.
    widest = max((max((64 + 4 * len(value) for value in block), default=1)
                  for block in name_blocks(source, source_frame, suffix=suffix)), default=1)
    writer = RowWriter(target, budget=TEXT_BYTES // widest * target.dtype.itemsize)
    for block in name_blocks(source, source_frame, suffix=suffix):
        writer.write(np.asarray(block, dtype=target.dtype))
    writer.flush()
    if temporary is not None:
        del frame[temporary]


def sample_identity(root: Any, *, key: Optional[str], delimiter: Optional[str],
                    label: Optional[str], keep: Optional[str]) -> None:
    """Apply a preflighted sample transform; matrices are never visited."""
    obs = root["obs"]
    index, name = resolve_index(obs, "obs")
    columns = dataframe_columns(obs, name)
    if keep is not None:
        copy_tree(index, obs, keep)
        columns.append(keep)
    if delimiter is not None:
        suffix = delimiter + key
        # Aligned frames read the original axis before it is changed.
        for frame in aligned_frames(root, "obs"):
            _write_names(frame, index, obs, suffix)
        _write_names(obs, index, obs, suffix)
    if label is not None:
        group = obs.create_group(label)
        spec.set_encoding(group, spec.CATEGORICAL)
        group.attrs["ordered"] = False
        write_string_array(group, "categories", [key])
        n = element_len(resolve_index(obs, "obs")[0])
        backend = "zarr" if is_zarr_group(group) else "hdf5"
        kw = fit_chunks(backend_chunks(group, {}, (n,), np.int8), (n,), backend=backend, itemsize=1)
        codes = create_dataset(group, "codes", shape=(n,), dtype=np.int8, **kw)
        writer = RowWriter(codes)
        for lo in range(0, n, TEXT_ROWS):
            writer.write(np.zeros(min(TEXT_ROWS, n - lo), dtype=np.int8))
        writer.flush()
        columns.append(label)
    set_column_order(obs, columns)
