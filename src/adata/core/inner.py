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
from typing import Any, Iterator

import numpy as np

from adata.core.frame import TEXT_BYTES, TEXT_ROWS
from adata.core.join import FrameJoin, source_keys
from adata.core.keys import MatchCounts, RowMapping, left_mapping, row_key, row_number, sorted_records
from adata.core.set_index import _check_column, _copyable_namespace
from adata.elements import spec
from adata.elements.read import (
    categories_dataset, check_row_width, dataframe_columns, element_len,
    is_ordered, read_block, resolve_index,
)
from adata.elements.strings import is_string_dtype, target_dtype
from adata.storage import (
    RowWriter, backend_chunks, copy_attrs, copy_tree, create_dataset,
    dataset_create_kwargs, fit_chunks, is_dataset, is_group, is_zarr_group,
)
from adata.util.staging import scratch_file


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
def raw_selection(root: Any, selection: np.ndarray, beside: Path, *, chunk: int):
    """Match selected var names against raw's independent axis, including repeats."""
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
                yield positions


def check_frames(root: Any, *, portable: bool) -> None:
    """Validate every frame the subset writer will narrow, before output exists."""
    frames = [root[name] for name in ("obs", "var") if name in root]
    for parent, mappings in ((root, ("obsm", "varm")),
                             (root["raw"] if "raw" in root and is_group(root["raw"]) else {}, ("varm",))):
        if parent is not root and "var" in parent:
            frames.append(parent["var"])
        for mapping in mappings:
            if mapping in parent:
                frames.extend(parent[mapping][name] for name in parent[mapping].keys()
                              if is_group(parent[mapping][name]) and spec.encoding_type(parent[mapping][name]) == spec.DATAFRAME)
    for frame in frames:
        _copyable_namespace(frame, portable)
        index, name = resolve_index(frame)
        rows = element_len(index)
        for column in (name, *dataframe_columns(frame, name)):
            _check_column(frame[column], frame, rows)
            obj = frame[column]
            if is_group(obj) and "mask" in obj and obj["mask"].dtype.kind != "b":
                raise ValueError("A nullable dataframe column must have a boolean mask.")
            if is_group(obj):
                arrays = [obj["codes"], obj["categories"]] if "codes" in obj else [obj["values"], obj["mask"]]
            else:
                arrays = [obj]
                if "categories" in obj.attrs:
                    arrays.append(categories_dataset(obj, frame))
            for array in arrays:
                check_row_width(array)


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

    def __init__(self, scratch: ExitStack, beside: Path, chunk: int):
        self.scratch, self.beside, self.chunk = scratch, beside, chunk

    def blocks(self, source, selection):
        width = check_row_width(source)
        step = max(1, min(self.chunk, TEXT_ROWS, TEXT_BYTES // max(1, 8 * width)))
        for lo in range(0, source.shape[0], step):
            hi = min(lo + step, source.shape[0])
            if selection is not None:
                a, b = np.searchsorted(selection, (lo, hi))
                if a == b:
                    continue
            block = read_block(source, lo, hi)
            if is_string_dtype(source.dtype) and sum(64 + 4 * len(str(value)) for value in block.flat) > TEXT_BYTES:
                raise ValueError("A dataframe subset text block exceeds its byte allowance; reduce --chunk.")
            yield block if selection is None else block[selection[a:b] - lo]

    def array(self, source, parent, name, selection, *, transform=None):
        backend = "zarr" if is_zarr_group(parent) else "hdf5"
        shape = (len(selection) if selection is not None else source.shape[0], *source.shape[1:])
        dtype = target_dtype(source.dtype, backend)
        options = dataset_create_kwargs(source, target_backend=backend, dst_parent=parent)
        options = fit_chunks(backend_chunks(parent, options, shape, dtype), shape, backend=backend,
                             itemsize=max(64, source.dtype.itemsize) if is_string_dtype(source.dtype) else source.dtype.itemsize)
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
                attrs, value = dict(source.attrs), np.asarray(source[()])[None]
                del uns[key]
                result = create_dataset(uns, key, data=value)
                copy_attrs(attrs, result.attrs, target_backend="zarr" if is_zarr_group(uns) else "hdf5")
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
