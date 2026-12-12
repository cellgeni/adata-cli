"""Disk-backed inner selections and streamed dataframe subsets.

The matrix writers retain subset's axis-pointer/remap metadata model. Join
keys, selected positions and categorical positions stay in named scratch;
frame values are read and written in bounded blocks, never gathered whole.
"""

from __future__ import annotations

import warnings
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
from rich.console import Console

from adata.core.frame import TEXT_BYTES, TEXT_ROWS
from adata.core.join import FrameJoin, source_keys
from adata.core.keys import MatchCounts, RowMapping, left_mapping, row_key, row_number, sorted_records
from adata.core.set_index import _copyable_namespace
from adata.elements import spec
from adata.elements.read import (
    categories_dataset, check_row_width, dataframe_columns, element_len,
    is_ordered, location, read_block, read_whole, resolve_index,
)
from adata.elements.strings import is_string_dtype, target_dtype
from adata.storage import (
    RowWriter, backend_chunks, copy_attrs, copy_tree, create_dataset,
    dataset_create_kwargs, fit_chunks, is_dataset, is_group, is_zarr_group,
)
from adata.util.staging import scratch_file

#: What a decoded text value costs beyond its characters: a Python str's
#: header, as `name_blocks` and `set_index` charge it.
VALUE_BYTES = 64


def _name(obj: Any) -> str:
    """An element's path inside its store, as h5py and zarr both name it."""
    return str(getattr(obj, "name", "") or "").strip("/") or "?"


def widest_text(obj: Any, rows: int) -> int:
    """What the costliest row of variable-length text `obj` takes once read.

    Read in blocks that shrink to what the widest row seen so far allows,
    so a column of long values is not read `rows` rows at a time again.
    A row (one value, in a frame column) over `TEXT_BYTES` is refused:
    no block of it, however short, fits the allowance.
    """
    n = int(obj.shape[0]) if obj.shape else 0
    widest, lo = VALUE_BYTES, 0
    step = max(1, min(int(rows), TEXT_ROWS))
    while lo < n:
        hi = min(lo + step, n)
        values = read_block(obj, lo, hi).reshape(-1)
        lengths = np.fromiter(map(len, values), dtype=np.int64, count=values.size)
        costs = (VALUE_BYTES + 4 * lengths).reshape(hi - lo, -1).sum(axis=1)
        top = int(costs.argmax()) if costs.size else 0
        if costs.size and costs[top] > TEXT_BYTES:
            raise ValueError(
                f"{location(obj)} holds text at row {lo + top + 1:,} that takes {int(costs[top]):,} bytes "
                f"once read, more than the {TEXT_BYTES:,} bytes adata reads at once. Nothing was written."
            )
        widest = max(widest, int(costs.max()) if costs.size else widest)
        lo = hi
        step = max(1, min(int(rows), TEXT_ROWS, TEXT_BYTES // widest))
    return widest


def _row_text_cost(source: Any, widths: Dict[str, int], rows: int) -> Optional[int]:
    """The most a row of text `source` takes once read; None for numbers.

    Fixed-width text is bounded by its width; variable-length text by the
    widest row, measured before the output exists (`check_frames`) or here.
    """
    dtype = np.dtype(source.dtype)
    if not is_string_dtype(dtype):
        return None
    values = int(np.prod(tuple(source.shape)[1:], dtype=np.int64))
    if dtype.kind in "SU":
        # At most one character a stored byte (S), or four bytes (U).
        characters = dtype.itemsize if dtype.kind == "S" else dtype.itemsize // 4
        return values * (VALUE_BYTES + 4 * characters)
    key = _name(source)
    if key not in widths:
        widths[key] = widest_text(source, rows)
    return widths[key]


@contextmanager
def disk_rows(rows, beside: Path) -> Iterator[np.ndarray]:
    """Sorted row positions, buffered to disk before a matrix writer uses them."""
    path = scratch_file(beside)
    array = None
    try:
        count, previous, block = 0, -1, []
        with path.open("wb") as output:
            for row in rows:
                if not previous < row <= np.iinfo(np.int64).max:
                    raise ValueError("An inner selection must be sorted, unique nonnegative rows.")
                previous = row
                block.append(row)
                count += 1
                if len(block) == 65536:
                    output.write(np.asarray(block, dtype="<i8").tobytes())
                    block.clear()
            if block:
                output.write(np.asarray(block, dtype="<i8").tobytes())
        array = np.memmap(path, dtype="<i8", mode="r", shape=(count,)) if count else np.empty(0, dtype=np.int64)
        yield array
    finally:
        if isinstance(array, np.memmap):
            array._mmap.close()
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            warnings.warn(f"Could not remove inner-selection scratch {path}: {error}", stacklevel=2)


def matched_rows(mapping: RowMapping):
    with mapping.records.read() as records:
        for source, _ in records:
            yield row_number(source)


@contextmanager
def inner_mapping(mapping: RowMapping, beside: Path) -> Iterator[RowMapping]:
    """Incoming values mapped onto compact output rows, still in source order."""
    def compact():
        with mapping.records.read() as records:
            for row, (_, table) in enumerate(records):
                yield row_key(row), table
    count = mapping.counts
    with sorted_records(compact(), beside) as records:
        yield RowMapping(records, MatchCounts(count.matched, count.table_rows, count.matched, count.used))


def _unique(records):
    previous, row = None, 0
    with records.read() as stream:
        for key, _ in stream:
            if key != previous:
                yield key, row_key(row)
                previous = key
                row += 1


@contextmanager
def raw_selection(root: Any, selection: np.ndarray, beside: Path, *, chunk: int, console: Console):
    """Match selected var names against raw's independent axis, including repeats.

    Reports what `subset` reports for raw/var: the rows kept, and how many
    of the kept var names raw/var does not hold.
    """
    def keys(path):
        frame = root[path]
        index, name = resolve_index(frame)
        plan = FrameJoin(path, element_len(index), name, (name,), (), ())
        return source_keys(root, plan, chunk=chunk), plan.rows

    source, _ = keys("var")
    def selected():
        at = 0
        for key, value in source:
            row = row_number(value)
            while at < len(selection) and selection[at] < row:
                at += 1
            if at < len(selection) and selection[at] == row:
                yield key, value
    raw, rows = keys("raw/var")
    with sorted_records(selected(), beside) as names, sorted_records(_unique(names), beside) as right:
        with sorted_records(raw, beside) as left, left_mapping(left, right, beside, source_rows=rows) as mapping:
            with disk_rows(matched_rows(mapping), beside) as positions:
                # The same lines `_fan_out_raw` prints for `subset`'s var names.
                console.print(f"[green]Selected {len(positions)} raw/var (of {rows})[/]")
                missing = mapping.counts.unused
                if missing:
                    console.print(f"[yellow]Warning: {missing} var names not found in raw/var[/]")
                yield positions


def _frames(parent: Any, mapping: str) -> List[Any]:
    if mapping not in parent or not is_group(parent[mapping]):
        return []
    group = parent[mapping]
    return [group[name] for name in group.keys()
            if is_group(group[name]) and spec.encoding_type(group[name]) == spec.DATAFRAME]


def _categorical(obj: Any) -> bool:
    return (is_group(obj) and "codes" in obj) or (is_dataset(obj) and "categories" in obj.attrs)


def _masked(obj: Any) -> bool:
    return is_group(obj) and "values" in obj and "mask" in obj


def _written_arrays(frame: Any) -> Iterator[Any]:
    """Every array `FrameSubset.frame` streams out of `frame`."""
    for name in frame.keys():
        if name == "__categories":
            continue
        column = frame[name]
        if _categorical(column):
            yield column["codes"] if is_group(column) else column
            yield categories_dataset(column, frame)
        elif is_dataset(column):
            yield column
        elif _masked(column):
            yield column["values"]
            yield column["mask"]


def _check_aligned(frame: Any, column: str, rows: int) -> None:
    """Refuse a column an inner join cannot narrow with its frame's rows."""
    obj = frame[column]
    where = f"{_name(frame)}/{column}"

    def refuse(why: str) -> None:
        raise ValueError(f"--how inner cannot subset {where}: {why}. Nothing was written.")

    if is_group(obj):
        enc = spec.encoding_type(obj)
        if enc == spec.CATEGORICAL or (enc is None and "codes" in obj):
            arrays = [obj["codes"]]
        elif enc in spec.MASKED_TYPES or (enc is None and _masked(obj)):
            arrays = [obj["values"], obj["mask"]]
        else:
            refuse(f"it is a group encoded as {enc or 'nothing'}, not a dataframe column")
    else:
        arrays = [obj]
    if any(not is_dataset(array) or tuple(array.shape) != (rows,) for array in arrays):
        refuse(f"it does not hold one value for each of the frame's {rows:,} rows")
    if _categorical(obj):
        if arrays[0].dtype.kind not in "iu":
            refuse("its categorical codes are not integers")
        labels = categories_dataset(obj, frame)
        if not is_dataset(labels) or len(labels.shape) != 1:
            refuse("its categories are not a one-dimensional array")
        arrays = [labels]
    elif _masked(obj) and obj["mask"].dtype.kind != "b":
        refuse("its mask is not boolean")
    for array in arrays:
        kind = array.dtype.kind
        if kind not in "biufcSUTO" or (kind == "O" and not is_string_dtype(array.dtype)):
            refuse(f"it holds {array.dtype} values, which an inner join does not copy")


def check_frames(root: Any, axis: str, *, portable: bool, chunk: int) -> Dict[str, int]:
    """Validate every frame `FrameSubset` writes, before the output exists.

    Frames an `axis` join narrows (that axis, its aligned dataframes and,
    for var, raw's) must hold one value a row in every column. Every frame
    it writes, the ones it copies whole too, is streamed a block at a time,
    so each is checked for rows and chunks a block cannot hold, and its
    variable-length text is measured: a value over the allowance is refused
    here, and the widest value sizes that column's blocks during the write.
    Returns those widths by path, for `FrameSubset`.
    """
    other = "var" if axis == "obs" else "obs"
    raw = root["raw"] if "raw" in root and is_group(root["raw"]) else None
    raw_frames = [] if raw is None else ([raw["var"]] if "var" in raw else []) + _frames(raw, "varm")
    # A var join narrows raw only through raw/var's names (`raw_selection`).
    raw_narrowed = axis == "var" and raw is not None and "var" in raw
    narrowed = ([root[axis]] if axis in root else []) + _frames(root, axis + "m")
    narrowed += raw_frames if raw_narrowed else []
    whole = ([root[other]] if other in root else []) + _frames(root, other + "m")
    whole += [] if raw_narrowed else raw_frames
    # Structure first, then the text, which takes a read of each column.
    for frame in narrowed:
        index, index_name = resolve_index(frame)
        rows = element_len(index)
        for column in (index_name, *dataframe_columns(frame, index_name)):
            _check_aligned(frame, column, rows)
    frames = narrowed + whole
    for frame in frames:
        _copyable_namespace(frame, portable)
        for array in _written_arrays(frame):
            check_row_width(array)
    widths: Dict[str, int] = {}
    for frame in frames:
        for array in _written_arrays(frame):
            _row_text_cost(array, widths, chunk)
    return widths


@dataclass(frozen=True)
class CategoryRows:
    """Keep positions for later colors, without an open mapping per column."""

    path: Path
    count: int

    @contextmanager
    def open(self):
        rows = np.memmap(self.path, dtype="<i8", mode="r", shape=(self.count,))
        try:
            yield rows
        finally:
            rows._mmap.close()


class FrameSubset:
    """A frame/color writer whose categorical scratch lives through the copy."""

    def __init__(self, scratch: ExitStack, beside: Path, chunk: int,
                 widths: Optional[Dict[str, int]] = None):
        self.scratch, self.beside, self.chunk = scratch, beside, chunk
        # Widest text row by path, from `check_frames`; others measured here.
        self.widths: Dict[str, int] = dict(widths or {})

    def _row_bytes(self, source) -> int:
        """What one row of `source` holds once read: text by its widest row."""
        width = check_row_width(source)
        text = _row_text_cost(source, self.widths, self.chunk)
        return max(1, 8 * width) if text is None else text

    def blocks(self, source, selection):
        # Text blocks are cut by what their widest row takes once decoded,
        # so a column of long values is read in fewer rows, not refused.
        step = max(1, min(self.chunk, TEXT_ROWS, TEXT_BYTES // self._row_bytes(source)))
        for lo in range(0, source.shape[0], step):
            hi = min(lo + step, source.shape[0])
            if selection is not None:
                a, b = np.searchsorted(selection, (lo, hi))
                if a == b:
                    continue
            block = read_block(source, lo, hi)
            yield block if selection is None else block[selection[a:b] - lo]

    def array(self, source, parent, name, selection, *, transform=None):
        backend = "zarr" if is_zarr_group(parent) else "hdf5"
        shape = (len(selection) if selection is not None else source.shape[0], *source.shape[1:])
        dtype = target_dtype(source.dtype, backend)
        options = dataset_create_kwargs(source, target_backend=backend, dst_parent=parent)
        # A unit RowWriter holds is cut by what a value takes once read: for
        # text, the widest value's decoded size, at least a str's header.
        itemsize = source.dtype.itemsize
        if is_string_dtype(source.dtype):
            values = int(np.prod(tuple(source.shape)[1:], dtype=np.int64))
            itemsize = max(VALUE_BYTES, -(-self._row_bytes(source) // max(1, values)))
        options = fit_chunks(backend_chunks(parent, options, shape, dtype), shape, backend=backend,
                             itemsize=itemsize)
        result = create_dataset(parent, name, shape=shape, dtype=dtype, **options)
        copy_attrs({key: value for key, value in source.attrs.items() if key != "categories"}, result.attrs, target_backend=backend)
        spec.set_encoding(result, spec.STRING_ARRAY if is_string_dtype(source.dtype) else spec.ARRAY)
        writer = RowWriter(result)
        for block in self.blocks(source, selection):
            writer.write(block if transform is None else transform(block))
        writer.flush()
        return result

    def frame(self, source, destination, selection, *, prune=False):
        backend = "zarr" if is_zarr_group(destination) else "hdf5"
        copy_attrs(source.attrs, destination.attrs, target_backend=backend)
        spec.set_encoding(destination, spec.DATAFRAME)
        _, index_name = resolve_index(source)
        destination.attrs["_index"] = index_name
        pruned = {}
        for name in source.keys():
            column = source[name]
            if name == "__categories":
                continue
            categorical = (is_group(column) and "codes" in column) or (is_dataset(column) and "categories" in column.attrs)
            if categorical:
                codes = column["codes"] if is_group(column) else column
                labels = categories_dataset(column, source)
                count = element_len(labels)
                kept = None
                if prune:
                    def used():
                        for block in self.blocks(codes, selection):
                            if np.any(block >= count) or (block.dtype.kind == "i" and np.any(block < -1)):
                                raise ValueError("A categorical subset has an invalid code.")
                            for code in np.unique(block[block >= 0]):
                                yield row_key(int(code)), b""
                    # Only distinct positions are needed by codes and colors;
                    # release the larger sort runs before the next column.
                    with sorted_records(used(), self.beside) as records:
                        kept = self.scratch.enter_context(disk_rows((row_number(key) for key, _ in _unique(records)), self.beside))
                    pruned[name] = (kept, count)
                group = destination.create_group(name)
                if is_group(column):
                    copy_attrs(column.attrs, group.attrs, target_backend=backend)
                spec.set_encoding(group, spec.CATEGORICAL)
                group.attrs["ordered"] = is_ordered(column, source)
                self.array(labels, group, "categories", kept)
                def remap(block):
                    out = block.copy()
                    present = block >= 0
                    out[present] = np.searchsorted(kept, block[present])
                    return out
                self.array(codes, group, "codes", selection, transform=remap if prune else None)
                if isinstance(kept, np.memmap):
                    pruned[name] = (CategoryRows(Path(kept.filename), len(kept)), count)
                    kept._mmap.close()
            elif is_dataset(column):
                self.array(column, destination, name, selection)
            elif is_group(column) and "values" in column and "mask" in column:
                group = destination.create_group(name)
                copy_attrs(column.attrs, group.attrs, target_backend=backend)
                for member in ("values", "mask"):
                    self.array(column[member], group, member, selection)
            else:
                copy_tree(column, destination, name)
        return pruned

    def colors(self, uns, pruned):
        for column, (kept, count) in pruned.items():
            key = f"{column}_colors"
            if key not in uns or not is_dataset(uns[key]):
                continue
            source = uns[key]
            if source.ndim == 0:
                # The established subset rule turns a scalar into one color.
                # Its scalar encoding (`string`) no longer fits: anndata read
                # the one-element array back from Zarr as the text "['red']".
                attrs, value = dict(source.attrs), read_whole(source).reshape(1)
                del uns[key]
                result = create_dataset(uns, key, data=value)
                copy_attrs(attrs, result.attrs, target_backend="zarr" if is_zarr_group(uns) else "hdf5")
                spec.set_encoding(result, spec.STRING_ARRAY if is_string_dtype(value.dtype) else spec.ARRAY)
            elif source.shape[0] != count:
                del uns[key]
            elif kept is not None:
                temporary = "_adata_subset_colors"
                while temporary in uns:
                    temporary += "_"
                if isinstance(kept, CategoryRows):
                    with kept.open() as rows:
                        self.array(source, uns, temporary, rows)
                else:
                    self.array(source, uns, temporary, kept)
                del uns[key]
                copy_tree(uns[temporary], uns, key)
                del uns[temporary]
