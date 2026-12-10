"""Bounded column writes for a source-ordered, many-to-one dataframe join.

The caller feeds already typed blocks, with the audited format reader owning
decoding and its read limits. Each column is spooled once, then externally
sorted into source order. No complete column or row map is loaded.
Several spools may be fed from one table pass: idle spools hold neither open
files nor buffers. All scratch must live inside the output's staging lock.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from adata.core.keys import RowMapping, SortedRecords, row_number, sorted_records
from adata.elements import spec
from adata.elements.read import element_len
from adata.elements.strings import is_string_dtype, target_dtype
from adata.storage import (
    RowWriter, backend_chunks, copy_attrs, copy_tree, create_dataset,
    dataset_create_kwargs, fit_chunks, is_dataset, is_group, is_zarr_group,
)
from adata.util.staging import scratch_file

COLUMN_BYTES = 32 << 20
_REFERENCE = np.dtype([("offset", "<u8"), ("length", "<u8"), ("missing", "?")])


def validate_mapping(mapping: RowMapping) -> None:
    """Validate row references and counts before a destination is created."""
    counts = mapping.counts
    if not (0 <= counts.matched <= counts.source_rows <= np.iinfo(np.int64).max
            and 0 <= counts.used <= counts.table_rows <= np.iinfo(np.int64).max
            and counts.used <= counts.matched):
        raise ValueError("Invalid row counts in a merge mapping.")
    previous, count = -1, 0
    with mapping.records.read() as records:
        for source, table in records:
            row, target = row_number(source), row_number(table)
            if not previous < row < counts.source_rows or target >= counts.table_rows:
                raise ValueError("Invalid or repeated row in a merge mapping.")
            previous = row
            count += 1
    if count != counts.matched:
        raise ValueError("The merge mapping does not match its row counts.")


def _exact(handle: Any, count: int) -> bytes:
    value = handle.read(count)
    if len(value) != count:
        raise ValueError("Merge scratch changed or was truncated while it was read.")
    return value


@contextmanager
def column_spool(source: Any, beside: Path, *, budget: int = COLUMN_BYTES) -> Iterator["ColumnSpool"]:
    """Spool blocks using a current AnnData column as the type/layout template.

    Only template metadata is inspected; the caller supplies its values via
    `add`, including a mask for a nullable column. After all table rows have
    arrived, `write` creates one mapped destination column. Source and target
    stores belong to the caller's staged transaction, including close errors.
    """
    column = ColumnSpool(source, budget)
    column.beside = Path(beside)
    paths = []
    try:
        for _ in range(2):
            paths.append(scratch_file(Path(beside)))
        column.data, column.index = paths
        yield column
    finally:
        column.closed = True
        for path in paths:
            try:
                path.unlink(missing_ok=True)
            except OSError as error:
                warnings.warn(f"Could not remove merge scratch {path}: {error}", stacklevel=2)


class ColumnSpool:
    def __init__(self, source: Any, budget: int):
        if budget < 4096:
            raise ValueError("A merge column needs a byte allowance of at least 4096.")
        self.source, self.budget = source, budget
        self.encoding = spec.encoding_type(source)
        self.mask = None
        self.categories = None
        if is_group(source) and self.encoding == spec.CATEGORICAL:
            self.values, self.categories = source["codes"], source["categories"]
        elif is_group(source) and self.encoding in spec.MASKED_TYPES:
            self.values, self.mask = source["values"], source["mask"]
        elif is_dataset(source) and self.encoding in (None, "", spec.ARRAY, spec.STRING_ARRAY):
            if "categories" in source.attrs:
                raise ValueError("Merge column templates must use current categorical encodings.")
            self.values = source
        else:
            raise ValueError("A merge column must be a numeric, string, categorical or nullable column.")
        if not is_dataset(self.values) or len(self.values.shape) != 1:
            raise ValueError("A merge column must be one-dimensional.")
        self.dtype = np.dtype(self.values.dtype)
        self.text = is_string_dtype(self.dtype)
        if not self.text and (self.dtype.kind not in "biufc" or self.dtype.metadata):
            raise ValueError("Unsupported merge column dtype.")
        if self.categories is not None and self.dtype.kind != "i":
            raise ValueError("Categorical merge codes must use signed integers.")
        if self.mask is not None:
            expected = {spec.NULLABLE_INTEGER: "iu", spec.NULLABLE_BOOLEAN: "b",
                        spec.NULLABLE_STRING_ARRAY: "OSUT"}[self.encoding]
            if self.dtype.kind not in expected or not is_dataset(self.mask) or (
                self.mask.shape != self.values.shape or self.mask.dtype.kind != "b"
            ):
                raise ValueError("Invalid values or mask in a nullable merge column.")
        self.table_rows = int(self.values.shape[0])
        self.done, self.size, self.max_bytes = 0, 0, 0
        self.row_bytes = self.dtype.itemsize if not self.text else 64
        self.failed, self.closed = False, False
        self.buffer = min(16384, budget // 8)

    def _ready(self) -> None:
        if self.closed or self.failed:
            raise ValueError("This merge column spool is closed or failed.")

    def add(self, values: np.ndarray, mask: Optional[np.ndarray] = None) -> None:
        """Append the next bounded, typed block in table order.

        Numeric precision is never inferred or narrowed here. Category codes
        alone may arrive in a wider integer type, after their range is checked.
        The format reader must bound decoding before handing this block over.
        """
        self._ready()
        try:
            self._add(values, mask)
        except BaseException:
            self.failed = True
            raise

    def _add(self, values: np.ndarray, mask: Optional[np.ndarray]) -> None:
        values = np.asarray(values)
        if values.ndim != 1 or self.done + len(values) > self.table_rows:
            raise ValueError("A merge block has the wrong shape or too many table rows.")
        if values.nbytes > self.budget:
            raise ValueError("A merge input block exceeds its byte allowance.")
        if (mask is None) != (self.mask is None):
            raise ValueError("A merge mask is required exactly for nullable input columns.")
        if mask is not None:
            mask = np.asarray(mask)
            if mask.shape != values.shape or mask.dtype.kind != "b":
                raise ValueError("A merge mask must be boolean and match its values.")
        if self.categories is not None:
            if values.dtype.kind not in "iu" or np.any(values < -1) or np.any(values >= element_len(self.categories)):
                raise ValueError("A merge category code is outside its categories.")
        elif self.text:
            if not is_string_dtype(values.dtype):
                raise ValueError("A string merge column needs text values.")
        elif not np.can_cast(values.dtype, self.dtype, casting="equiv"):
            raise ValueError("A merge block must retain its column's numeric dtype.")
        # Index records are bounded too, including for tiny integers or empty
        # strings whose input array has far more rows than a numeric block.
        step = max(1, min(65536, self.budget // (8 * (_REFERENCE.itemsize + max(8, self.dtype.itemsize)))))
        with self.data.open("ab", buffering=self.buffer) as data, self.index.open("ab", buffering=self.buffer) as index:
            for lo in range(0, len(values), step):
                block = values[lo:lo + step]
                refs = np.zeros(len(block), dtype=_REFERENCE)
                if mask is not None:
                    refs["missing"] = mask[lo:lo + len(block)]
                if self.text:
                    for i, value in enumerate(block):
                        if not isinstance(value, (str, bytes, np.str_, np.bytes_)):
                            raise ValueError("A string merge value must be UTF-8 text.")
                        if len(value) > self.budget // 16:
                            raise ValueError("A merge text value exceeds its byte allowance.")
                        encoded = value if isinstance(value, bytes) else value.encode("utf-8")
                        encoded.decode("utf-8")
                        if b"\0" in encoded:
                            raise ValueError("A merge string contains a NUL character.")
                        cost = 4 * len(encoded) + 64
                        if cost > self.budget // 4:
                            raise ValueError("A merge text value exceeds its byte allowance.")
                        refs[i] = (self.size, len(encoded), refs[i]["missing"])
                        data.write(encoded)
                        self.size += len(encoded)
                        self.max_bytes = max(self.max_bytes, len(encoded))
                        self.row_bytes = max(self.row_bytes, cost)
                else:
                    block = np.asarray(block, dtype=self.dtype)
                    refs["offset"] = self.size + np.arange(len(block), dtype=np.uint64) * self.dtype.itemsize
                    refs["length"] = self.dtype.itemsize
                    data.write(block.tobytes())
                    self.size += block.nbytes
                index.write(refs.tobytes())
        self.done += len(values)

    def _array(self, parent: Any, name: str, template: Any, rows: int, *, mask: bool = False) -> Any:
        backend = "zarr" if is_zarr_group(parent) else "hdf5"
        dtype = np.dtype(bool) if mask else target_dtype(self.dtype, backend)
        kw = {} if template is None else dataset_create_kwargs(template, target_backend=backend, dst_parent=parent)
        kw = fit_chunks(backend_chunks(parent, kw, (rows,), dtype), (rows,), backend=backend,
                        itemsize=1 if mask else self.row_bytes, unit_bytes=self.budget // 4)
        result = create_dataset(parent, name, shape=(rows,), dtype=dtype, **kw)
        if template is not None:
            copy_attrs(template.attrs, result.attrs, target_backend=backend)
        spec.set_encoding(result, spec.STRING_ARRAY if self.text and not mask else spec.ARRAY)
        return result

    def _create(self, parent: Any, name: str, mapping: RowMapping) -> tuple:
        enc = self.encoding
        if self.categories is None and self.mask is None and mapping.counts.unmatched:
            if self.text:
                enc = spec.NULLABLE_STRING_ARRAY
            elif self.dtype.kind in "iu":
                enc = spec.NULLABLE_INTEGER
            elif self.dtype.kind == "b":
                enc = spec.NULLABLE_BOOLEAN
        rows = mapping.counts.source_rows
        if enc == spec.CATEGORICAL or enc in spec.MASKED_TYPES:
            result = parent.create_group(name)
            copy_attrs(self.source.attrs, result.attrs, target_backend="zarr" if is_zarr_group(parent) else "hdf5")
            spec.set_encoding(result, enc)
            values = self._array(result, "codes" if enc == spec.CATEGORICAL else "values", self.values, rows)
            if enc == spec.CATEGORICAL:
                copy_tree(self.categories, result, "categories")
                return result, values, None
            return result, values, self._array(result, "mask", self.mask, rows, mask=True)
        values = self._array(parent, name, self.values, rows)
        return values, values, None

    def _mapped_values(self, order: SortedRecords) -> Iterator[tuple]:
        # Traverse the value spool in table order. Random gathers here would
        # turn a shuffled large table into a seek/read per row on Lustre.
        with self.data.open("rb", buffering=self.buffer) as data, self.index.open("rb", buffering=self.buffer) as index, order.read() as records:
            previous = None
            payload = b""
            for table_row, source_row in records:
                if table_row == previous:
                    yield source_row, payload
                    continue
                previous = table_row
                row = row_number(table_row)
                index.seek(row * _REFERENCE.itemsize)
                ref = np.frombuffer(_exact(index, _REFERENCE.itemsize), dtype=_REFERENCE)[0]
                offset, length = int(ref["offset"]), int(ref["length"])
                if self.text and (length > self.max_bytes or offset + length > self.size):
                    raise ValueError("Invalid text reference in merge scratch.")
                if not self.text and (offset != row * self.dtype.itemsize or length != self.dtype.itemsize):
                    raise ValueError("Invalid numeric reference in merge scratch.")
                data.seek(offset)
                payload = bytes([bool(ref["missing"])]) + _exact(data, length)
                yield source_row, payload

    @contextmanager
    def _ordered(self, mapping: RowMapping) -> Iterator[SortedRecords]:
        def targets():
            with mapping.records.read() as records:
                for source, table in records:
                    yield table, source

        # Text is capped at a sixteenth of the column allowance in add().
        # A fan-in of eight leaves room for every live record, including a
        # long value, inside the sorter's byte budget. Tiny test allowances
        # need fewer streams because Python record overhead is fixed.
        fan_in = 8 if self.budget >= 16384 else 2
        with sorted_records(targets(), self.beside, budget=self.budget, fan_in=fan_in) as order:
            with sorted_records(self._mapped_values(order), self.beside, budget=self.budget, fan_in=fan_in) as result:
                yield result

    def write(self, parent: Any, name: str, mapping: RowMapping, *, chunk: int = 65536) -> Any:
        """Write the mapped column, preserving source row order and join gaps.

        A replacement is a whole new column: unmatched rows get missing
        values, never values from the old destination. Namespace planning,
        removal of a replaced column and frame column order are the caller's.
        """
        self._ready()
        if chunk < 1 or self.done != self.table_rows or self.table_rows != mapping.counts.table_rows:
            raise ValueError("Merge column row counts or chunk size do not match the plan.")
        validate_mapping(mapping)
        if name in parent:
            raise ValueError(f"Merge destination {name!r} already exists.")
        if self.data.stat().st_size != self.size or self.index.stat().st_size != self.done * _REFERENCE.itemsize:
            raise ValueError("Merge scratch changed or was truncated while it was read.")
        if mapping.counts.unmatched and self.dtype.kind in "fc" and getattr(self.values, "scaleoffset", None) is not None:
            raise ValueError("HDF5 scale-offset compression cannot preserve missing floating-point join values.")
        # Validate and reorder on disk before creating any destination data.
        with self._ordered(mapping) as ordered:
            return self._write(parent, name, mapping, ordered, chunk)

    def _write(self, parent: Any, name: str, mapping: RowMapping, ordered: SortedRecords, chunk: int) -> Any:
        result, values, mask = self._create(parent, name, mapping)
        writer = RowWriter(values, budget=self.budget // 4)
        mask_writer = None if mask is None else RowWriter(mask, budget=self.budget // 4)
        fill = "" if self.text else (-1 if self.categories is not None else (np.nan if self.dtype.kind in "fc" else 0))
        # Reserve space for decoded text, a live sorted record and both
        # RowWriter buffers, not only the output's dtype width.
        step = max(1, min(chunk, self.budget // (8 * (self.row_bytes + 128))))
        with ordered.read() as records:
            current = next(records, None)
            for lo in range(0, mapping.counts.source_rows, step):
                hi = min(lo + step, mapping.counts.source_rows)
                block = np.full(hi - lo, fill, dtype=values.dtype)
                missing = np.ones(hi - lo, dtype=bool)
                while current is not None and row_number(current[0]) < hi:
                    row, payload = row_number(current[0]) - lo, current[1]
                    missing[row] = bool(payload[0])
                    block[row] = payload[1:].decode("utf-8") if self.text else np.frombuffer(payload, dtype=self.dtype, offset=1)[0]
                    current = next(records, None)
                writer.write(block)
                if mask_writer is not None:
                    mask_writer.write(missing)
        writer.flush()
        if mask_writer is not None:
            mask_writer.flush()
        return result
