"""Bounded column writes for a source-ordered, many-to-one dataframe join.

The caller feeds already typed blocks, with the audited format reader owning
decoding and its read limits. Each column is spooled once, then externally
sorted into source order. No complete column or row map is loaded.
Several spools may be fed from one table pass: idle spools hold no open
files or buffers, only their scratch files on disk. All scratch must live
inside the output's staging lock.

A merge validates its mapping and sorts it by table row once, for every
column (`join_order`), and runs each column's `check` before it opens the
output, so that a refusal writes nothing:

    spools = [stack.enter_context(column_spool(template, beside)) for ...]
    ...                                    # one table pass feeds every spool
    for spool, name in ...:
        spool.check(name, mapping.counts, backend=..., zarr_format=...)
    with join_order(mapping, beside) as order:
        ...                                # open the output
        for spool, name in ...:
            spool.write(frame, name, order)
"""

from __future__ import annotations

import re
import unicodedata
import warnings
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy as np

from adata.core.keys import (
    MatchCounts, RowMapping, SortedRecords, record_limit, row_key, row_number, sorted_records,
)
from adata.elements import spec
from adata.elements.read import element_len
from adata.elements.strings import is_string_dtype, target_dtype
from adata.elements.write import _codes_dtype
from adata.storage import (
    VLEN_ELEMENT_BYTES, RowWriter, backend_chunks, copy_attrs, copy_tree, create_dataset,
    dataset_create_kwargs, fit_chunks, is_dataset, is_group, is_zarr_group, write_unit_rows,
    zarr_format_of,
)
from adata.util.names import column_name_problem
from adata.util.staging import scratch_file

COLUMN_BYTES = 32 << 20
#: A text row's place in its spool: where its UTF-8 starts, how long it is,
#: and whether the template's mask marks it missing.
_REFERENCE = np.dtype([("offset", "<u8"), ("length", "<u8"), ("missing", "?")])
#: What a str in a block costs besides its text: object header and pointer.
_TEXT_ROW = 96
_DIGITS = re.compile(r"(\d+)")

#: Zarr filters that keep NaN as NaN: byte reorderings, checksums, lossless
#: compressors, zarr v3's layout codecs, and quantize, which rounds finite
#: values only. Any other filter (fixedscaleoffset, astype, delta, bitround,
#: packbits, zfpy, ...) is refused for a float column that gets join gaps:
#: an integer cast turned the gaps into 0.0, and delta spreads a NaN to
#: every value after it.
_NAN_SAFE_FILTERS = frozenset({
    "shuffle", "adler32", "crc32", "crc32c", "fletcher32", "jenkins_lookup3",
    "blosc", "bz2", "gzip", "lz4", "lzma", "zlib", "zstd", "pcodec",
    "bytes", "endian", "transpose", "sharding_indexed", "quantize",
})


def _check_counts(counts: MatchCounts) -> None:
    if not (0 <= counts.matched <= counts.source_rows <= np.iinfo(np.int64).max
            and 0 <= counts.used <= counts.table_rows <= np.iinfo(np.int64).max
            and counts.used <= counts.matched):
        raise ValueError("Invalid row counts in a merge mapping.")


def validate_mapping(mapping: RowMapping) -> None:
    """Validate row references and counts before a destination is created."""
    counts = mapping.counts
    _check_counts(counts)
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


def _fan_in(record: int, budget: int) -> int:
    """The widest merge whose record allowance holds `record` bytes."""
    for fan_in in (8, 4):
        if record_limit(budget, fan_in) >= record:
            return fan_in
    return 2


class JoinOrder:
    """A validated mapping and its rows sorted by table row, shared by
    every column a merge writes. Each column sorted the same mapping again,
    about two fifths of a column's time at a million rows."""

    def __init__(self, mapping: RowMapping, by_table: SortedRecords):
        self.mapping, self.counts, self.by_table = mapping, mapping.counts, by_table


@contextmanager
def join_order(mapping: RowMapping, beside: Path, *, budget: int = COLUMN_BYTES) -> Iterator[JoinOrder]:
    """Validate `mapping` and sort it by table row, once for every column."""
    validate_mapping(mapping)

    def targets():
        with mapping.records.read() as records:
            for source, table in records:
                yield table, source

    with sorted_records(targets(), beside, budget=budget, fan_in=_fan_in(16, budget)) as by_table:
        yield JoinOrder(mapping, by_table)


def _exact(handle: Any, count: int) -> bytes:
    value = handle.read(count)
    if len(value) != count:
        raise ValueError("Merge scratch changed or was truncated while it was read.")
    return value


def _length(value: int) -> bytes:
    """A length whose bytes sort in its order: one byte below 255, else nine."""
    return bytes([value]) if value < 255 else b"\xff" + row_key(value)


def category_key(text: str) -> bytes:
    """Bytes that sort as `util.names.natural_sorted` orders text.

    That is natsort's order, in which anndata puts the categories it makes
    from strings: digit runs compared as numbers, text in NFD form, and
    equal keys ("01" and "1") in plain order. Text parts end in 00 01 (a 0
    byte inside one is 00 ff), digit runs carry their length, and the text
    itself follows a 0 byte, which sorts below anything a longer natural
    key goes on with.
    """
    parts = []
    for i, part in enumerate(_DIGITS.split(unicodedata.normalize("NFD", text))):
        if i % 2:
            digits = ("".join(str(unicodedata.decimal(c)) for c in part).lstrip("0") or "0").encode("ascii")
            parts.append(_length(len(digits)) + digits)
        else:
            parts.append(part.encode("utf-8").replace(b"\x00", b"\x00\xff") + b"\x00\x01")
    return b"".join(parts) + b"\x00" + text.encode("utf-8")


def _codec_name(codec: Any) -> str:
    name = getattr(codec, "codec_id", None)
    if not name:
        try:
            name = codec.to_dict().get("name")
        except Exception:  # pragma: no cover - a codec without a description
            name = None
    name = str(name or type(codec).__name__).lower()
    return name[len("numcodecs."):] if name.startswith("numcodecs.") else name


def _nan_problem(kw: dict, backend: str) -> Optional[str]:
    """What, in a float array's creation kwargs, cannot hold NaN."""
    if backend == "hdf5":
        return "HDF5 scale-offset compression" if kw.get("scaleoffset") is not None else None
    filters = kw.get("filters") or ()
    for codec in (filters if isinstance(filters, (list, tuple)) else (filters,)):
        name = _codec_name(codec)
        if name not in _NAN_SAFE_FILTERS:
            return f"the Zarr filter {name!r}"
    return None


def _backend(parent: Any) -> str:
    return "zarr" if is_zarr_group(parent) else "hdf5"


@contextmanager
def column_spool(source: Any, beside: Path, *, budget: int = COLUMN_BYTES) -> Iterator["ColumnSpool"]:
    """Spool blocks using a current AnnData column as the type/layout template.

    Only template metadata is inspected; the caller supplies its values via
    `add`, including a mask for a nullable column. After all table rows have
    arrived, `write` creates one mapped destination column. Source and target
    stores belong to the caller's staged transaction, including close errors.
    A number's place in its spool is its row, so only text and masked
    columns keep a second, per-row file.
    """
    column = ColumnSpool(source, budget)
    column.beside = Path(beside)
    paths = []
    try:
        paths.append(scratch_file(Path(beside)))
        if column.text or column.mask is not None:
            paths.append(scratch_file(Path(beside)))
        column.data = paths[0]
        column.index = paths[1] if len(paths) > 1 else None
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
        self.failed, self.closed = False, False
        self.buffer = min(16384, budget // 8)
        self.index: Optional[Path] = None

    def _ready(self) -> None:
        if self.closed or self.failed:
            raise ValueError("This merge column spool is closed or failed.")

    @property
    def _index_width(self) -> int:
        return _REFERENCE.itemsize if self.text else 1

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
        with ExitStack() as stack:
            data = stack.enter_context(self.data.open("ab", buffering=self.buffer))
            index = None if self.index is None else stack.enter_context(
                self.index.open("ab", buffering=self.buffer))
            if self.text:
                self._add_text(values, mask, data, index)
            else:
                block = np.asarray(values, dtype=self.dtype)
                data.write(block.tobytes())
                self.size += block.nbytes
                if index is not None:
                    index.write(np.asarray(mask, dtype=bool).tobytes())
        self.done += len(values)

    def _add_text(self, values: np.ndarray, mask: Optional[np.ndarray], data: Any, index: Any) -> None:
        # Index records are bounded too, for empty strings whose block has
        # far more rows than a numeric one.
        step = max(1, min(65536, self.budget // (8 * (_REFERENCE.itemsize + 8))))
        for lo in range(0, len(values), step):
            block = values[lo:lo + step]
            refs = np.zeros(len(block), dtype=_REFERENCE)
            if mask is not None:
                refs["missing"] = mask[lo:lo + len(block)]
            for i, value in enumerate(block):
                if not isinstance(value, (str, bytes, np.str_, np.bytes_)):
                    raise ValueError("A string merge value must be UTF-8 text.")
                if len(value) > self.budget // 16:
                    raise ValueError("A merge text value exceeds its byte allowance.")
                encoded = value if isinstance(value, bytes) else value.encode("utf-8")
                encoded.decode("utf-8")
                if b"\0" in encoded:
                    raise ValueError("A merge string contains a NUL character.")
                if 4 * len(encoded) + 64 > self.budget // 4:
                    raise ValueError("A merge text value exceeds its byte allowance.")
                refs[i] = (self.size, len(encoded), refs[i]["missing"])
                data.write(encoded)
                self.size += len(encoded)
                self.max_bytes = max(self.max_bytes, len(encoded))
            index.write(refs.tobytes())

    def _categorize(self, counts: MatchCounts) -> bool:
        """Plain text that gets join gaps is written as a categorical with
        code -1 for them, as `core/concat.py::_write_text` writes text with
        missing values: anndata 0.8 to 0.10 cannot open a file that holds a
        nullable-string-array at all."""
        return self.text and self.categories is None and self.mask is None and counts.unmatched > 0

    def _target(self, counts: MatchCounts) -> str:
        if self.categories is not None or self._categorize(counts):
            return spec.CATEGORICAL
        if self.mask is not None:
            return self.encoding
        if counts.unmatched and self.dtype.kind in "iu":
            return spec.NULLABLE_INTEGER
        if counts.unmatched and self.dtype.kind == "b":
            return spec.NULLABLE_BOOLEAN
        return spec.STRING_ARRAY if self.text else spec.ARRAY

    def check(self, name: str, counts: MatchCounts, *, backend: str,
              zarr_format: Optional[int] = None) -> None:
        """Refuse what the template and the plan alone show, before the
        output exists: a name no column can have, row counts that do not
        match, changed scratch, and join gaps in a float column whose
        output layout cannot hold NaN. `backend` is "hdf5" or "zarr";
        `zarr_format` is the Zarr output's version, which decides whether
        the template's filters travel. `write` runs it again."""
        self._ready()
        if backend not in ("hdf5", "zarr"):
            raise ValueError(f"Unknown merge output backend {backend!r}.")
        problem = column_name_problem(name) if isinstance(name, str) else "it is not text"
        if problem:
            raise ValueError(f"Cannot name a merged column {name!r}: {problem}.")
        if self.done != self.table_rows or self.table_rows != counts.table_rows:
            raise ValueError("Merge column row counts do not match the plan.")
        _check_counts(counts)
        if self.data.stat().st_size != self.size or (
            self.index is not None and self.index.stat().st_size != self.done * self._index_width
        ):
            raise ValueError("Merge scratch changed or was truncated while it was read.")
        if counts.unmatched and self._target(counts) == spec.ARRAY and self.dtype.kind in "fc":
            kw = dataset_create_kwargs(self.values, target_backend=backend, zarr_format=zarr_format)
            problem = _nan_problem(kw, backend)
            if problem:
                raise ValueError(f"The merged column {name!r} has unmatched rows, which need NaN, "
                                 f"but {problem} cannot hold NaN.")

    def write(self, parent: Any, name: str, mapping: Any, *, chunk: int = 65536) -> Any:
        """Write the mapped column, preserving source row order and join gaps.

        `mapping` is the `join_order` every column of a merge shares, or a
        `RowMapping` for a single column, validated and sorted here. A
        replacement is a whole new column: unmatched rows get missing
        values, never values from the old destination. Removal of a
        replaced column and frame column order are the caller's.
        """
        self._ready()
        if chunk < 1:
            raise ValueError("Merge column row counts or chunk size do not match the plan.")
        backend = _backend(parent)
        self.check(name, mapping.counts, backend=backend,
                   zarr_format=zarr_format_of(parent) if backend == "zarr" else None)
        if name in parent:
            raise ValueError(f"Merge destination {name!r} already exists.")
        if isinstance(mapping, JoinOrder):
            return self._write(parent, name, mapping, chunk)
        with join_order(mapping, self.beside, budget=self.budget) as order:
            return self._write(parent, name, order, chunk)

    def _mapped_values(self, by_table: SortedRecords) -> Iterator[tuple]:
        # Traverse the value spool in table order. Random gathers here would
        # turn a shuffled large table into a seek/read per row on Lustre.
        with ExitStack() as stack:
            data = stack.enter_context(self.data.open("rb", buffering=self.buffer))
            index = None if self.index is None else stack.enter_context(
                self.index.open("rb", buffering=self.buffer))
            records = stack.enter_context(by_table.read())
            previous, payload = None, b""
            for table_row, source_row in records:
                if table_row != previous:
                    previous = table_row
                    row = row_number(table_row)
                    if row >= self.table_rows:
                        raise ValueError("Invalid table row in a merge mapping.")
                    if self.text:
                        index.seek(row * _REFERENCE.itemsize)
                        ref = np.frombuffer(_exact(index, _REFERENCE.itemsize), dtype=_REFERENCE)[0]
                        offset, length, missing = int(ref["offset"]), int(ref["length"]), bool(ref["missing"])
                        if length > self.max_bytes or offset + length > self.size:
                            raise ValueError("Invalid text reference in merge scratch.")
                    else:
                        offset, length, missing = row * self.dtype.itemsize, self.dtype.itemsize, False
                        if index is not None:
                            index.seek(row)
                            missing = _exact(index, 1) != b"\x00"
                    data.seek(offset)
                    payload = (b"\x01" if missing else b"\x00") + _exact(data, length)
                yield source_row, payload

    def _array(self, parent: Any, name: str, template: Any, rows: int, dtype: Any, *,
               itemsize: int, text: bool = False, layout_only: bool = False) -> Any:
        """A destination array with `template`'s chunks (or shards) and
        compression. `layout_only` takes no more than that from a template
        of another dtype: its filters, scale-offset and fill value belong
        to the template's own values."""
        backend = _backend(parent)
        kw = {} if template is None else dataset_create_kwargs(template, target_backend=backend, dst_parent=parent)
        if layout_only:
            for key in ("filters", "scaleoffset", "fillvalue", "fill_value"):
                kw.pop(key, None)
        kw = fit_chunks(backend_chunks(parent, kw, (rows,), dtype), (rows,), backend=backend,
                        itemsize=itemsize, unit_bytes=self.budget // 4)
        result = create_dataset(parent, name, shape=(rows,), dtype=dtype, **kw)
        if template is not None and not layout_only:
            copy_attrs(template.attrs, result.attrs, target_backend=backend)
        spec.set_encoding(result, spec.STRING_ARRAY if text else spec.ARRAY)
        return result

    def _values_array(self, parent: Any, name: str, rows: int) -> Any:
        dtype = target_dtype(self.dtype, _backend(parent))
        itemsize = VLEN_ELEMENT_BYTES if self.text else self.dtype.itemsize
        return self._array(parent, name, self.values, rows, dtype, itemsize=itemsize, text=self.text)

    def _group(self, parent: Any, name: str, enc: str) -> Any:
        result = parent.create_group(name)
        # Group attributes, `ordered` and a nullable-string-array's
        # `na-value` among them, come with the template, as concat keeps
        # its inputs' `na-value`.
        copy_attrs(self.source.attrs, result.attrs, target_backend=_backend(parent))
        spec.set_encoding(result, enc)
        return result

    def _write(self, parent: Any, name: str, order: JoinOrder, chunk: int) -> Any:
        if self._categorize(order.counts):
            return self._write_categorized(parent, name, order, chunk)
        enc = self._target(order.counts)
        rows = order.counts.source_rows
        record = 8 + 1 + (self.max_bytes if self.text else self.dtype.itemsize)
        # Reorder on disk before creating any destination data.
        with sorted_records(self._mapped_values(order.by_table), self.beside, budget=self.budget,
                            fan_in=_fan_in(record, self.budget)) as ordered:
            mask = None
            if enc == spec.CATEGORICAL:
                result = self._group(parent, name, enc)
                values = self._array(result, "codes", self.values, rows, self.dtype, itemsize=self.dtype.itemsize)
                copy_tree(self.categories, result, "categories")
            elif enc in spec.MASKED_TYPES:
                result = self._group(parent, name, enc)
                values = self._values_array(result, "values", rows)
                # A mask the template lacks takes the values' layout.
                mask = self._array(result, "mask", self.mask if self.mask is not None else self.values, rows,
                                   np.dtype(bool), itemsize=1, layout_only=self.mask is None)
            else:
                result = values = self._values_array(parent, name, rows)
            if self.text:
                decode: Callable[[bytes], Any] = _text
                fill: Any = ""
            else:
                dtype = self.dtype
                decode = lambda payload: np.frombuffer(payload, dtype=dtype, offset=1)[0]  # noqa: E731
                fill = -1 if enc == spec.CATEGORICAL else (np.nan if self.dtype.kind in "fc" else 0)
            with ordered.read() as records:
                self._fill(values, rows, records, fill=fill, decode=decode, chunk=chunk, mask=mask)
        return result

    def _write_categorized(self, parent: Any, name: str, order: JoinOrder, chunk: int) -> Any:
        """Text with join gaps: categories in anndata's natural order, from
        one sort of the matched values, then each row's code in row order.
        Every category is a value some row has, as anndata makes them."""
        rows = order.counts.source_rows

        def by_category():
            for source_row, payload in self._mapped_values(order.by_table):
                text = payload[1:]
                yield category_key(text.decode("utf-8")), source_row + row_key(len(text))

        distinct = 0

        def coded():
            nonlocal distinct
            previous = None
            with by_value.read() as stream:
                for key, payload in stream:
                    if key != previous:
                        previous = key
                        distinct += 1
                    yield payload[:8], b"\x00" + row_key(distinct - 1)

        def labels():
            previous, index = None, 0
            with by_value.read() as stream:
                for key, payload in stream:
                    if key != previous:
                        previous = key
                        size = row_number(payload[8:])
                        yield row_key(index), b"\x00" + key[len(key) - size:]
                        index += 1

        # A natural key holds at most about three times its text (NFD and
        # digit-run lengths), and the text follows it.
        with sorted_records(by_category(), self.beside, budget=self.budget,
                            fan_in=_fan_in(4 * self.max_bytes + 64, self.budget)) as by_value, \
                sorted_records(coded(), self.beside, budget=self.budget,
                               fan_in=_fan_in(17, self.budget)) as codes:
            backend = _backend(parent)
            result = self._group(parent, name, spec.CATEGORICAL)
            result.attrs["ordered"] = False
            categories = self._array(result, "categories", self.values, distinct,
                                     target_dtype(self.dtype, backend), itemsize=VLEN_ELEMENT_BYTES,
                                     text=True, layout_only=True)
            code_dtype = np.dtype(_codes_dtype(distinct))
            values = self._array(result, "codes", self.values, rows, code_dtype,
                                 itemsize=code_dtype.itemsize, layout_only=True)
            self._fill(categories, distinct, labels(), fill="", decode=_text, chunk=chunk)
            with codes.read() as records:
                self._fill(values, rows, records, fill=-1, decode=lambda payload: row_number(payload[1:]),
                           chunk=chunk)
        return result

    def _fill(self, ds: Any, rows: int, records: Iterator[tuple], *, fill: Any,
              decode: Callable[[bytes], Any], chunk: int, mask: Any = None) -> None:
        """Write `rows` rows of `ds` (and `mask`) from `records`, (row key,
        missing flag + value) in row order; rows without one get `fill`.

        Blocks end on the destination's units (shards, or chunks), so each
        is encoded once. Numbers go through `RowWriter`. Text is written
        from the block itself, which also ends once the text it holds
        reaches the allowance: RowWriter holds a unit by rows, and text's
        size is in its values. Sized by the column's longest value instead,
        one long value cut the chunks of the whole column to a few rows.
        """
        text = is_string_dtype(ds.dtype)
        cap = max(1, self.budget // 4)
        unit = write_unit_rows(ds)
        fixed = VLEN_ELEMENT_BYTES if text else max(1, ds.dtype.itemsize)
        most = max(1, min(chunk, cap // fixed))
        if unit > 1 and unit * fixed <= cap:
            most = max(unit, most // unit * unit)
        writer = None if text else RowWriter(ds, budget=cap)
        masks = None if mask is None else RowWriter(mask, budget=cap)
        current = next(records, None)
        lo = 0
        while lo < rows:
            end = min(rows, lo + most)
            if unit > 1 and end < rows and end // unit * unit > lo:
                end = end // unit * unit
            block = np.full(end - lo, fill, dtype=ds.dtype)
            missing = np.ones(end - lo, dtype=bool)
            held, stop = 0, end
            while current is not None:
                row = row_number(current[0])
                if row >= end:
                    break
                if row < lo:
                    raise ValueError("Invalid or repeated row in merge scratch.")
                if held >= cap:
                    stop = row
                    break
                payload = current[1]
                block[row - lo] = decode(payload)
                missing[row - lo] = payload[0] != 0
                if text:
                    held += _TEXT_ROW + len(payload)
                current = next(records, None)
            if writer is None:
                ds[lo:stop] = block[:stop - lo]
            else:
                writer.write(block[:stop - lo])
            if masks is not None:
                masks.write(missing[:stop - lo])
            lo = stop
        if current is not None:
            raise ValueError("Invalid or repeated row in merge scratch.")
        if writer is not None:
            writer.flush()
        if masks is not None:
            masks.flush()


def _text(payload: bytes) -> str:
    return payload[1:].decode("utf-8")
