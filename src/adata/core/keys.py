"""Byte-bounded external keys for metadata matching and index uniqueness.

Call inside the output's staging lock, before creating the output store.
Scratch uses the output's name so an interrupted run is detected by staging.
No list of all rows, keys, run paths or row mappings is held in memory.
"""

from __future__ import annotations

import heapq
import struct
import warnings
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable, Iterator, Optional, Sequence, Tuple

import numpy as np

from adata.util.staging import scratch_file

SORT_BYTES = 8 << 20
MERGE_INPUTS = 16
FILE_BUFFER = 16 << 10
_PAIR = struct.Struct("<QQ")
_OFFSET = struct.Struct("<Q")
_ROW = struct.Struct(">Q")
Record = Tuple[bytes, bytes]


def row_key(row: int) -> bytes:
    """An unsigned row number whose bytes sort in numeric order."""
    return _ROW.pack(row)


def row_number(value: bytes) -> int:
    if len(value) != _ROW.size:
        raise ValueError("A key row reference must hold exactly eight bytes.")
    return _ROW.unpack(value)[0]


def composite_key(fields: Sequence[Optional[str]]) -> Optional[bytes]:
    """Lossless UTF-8 fields; None means an unmatched missing source key.

    Lengths and arity distinguish empty fields, separators inside fields,
    and keys with different numbers of columns. No text is normalised.
    """
    if not fields:
        raise ValueError("A key needs at least one field.")
    if any(field is None for field in fields):
        return None
    parts = [_ROW.pack(len(fields))]
    for field in fields:
        value = field.encode("utf-8")
        parts.extend((_ROW.pack(len(value)), value))
    return b"".join(parts)


class _Scratch:
    def __init__(self, beside: Path):
        self.beside = Path(beside)
        self.paths = set()

    def new(self) -> Path:
        path = scratch_file(self.beside)
        self.paths.add(path)
        return path

    def remove(self, path: Path) -> None:
        path.unlink()
        self.paths.discard(path)

    def close(self) -> None:
        for path in self.paths:
            try:
                path.unlink(missing_ok=True)
            except OSError as error:
                warnings.warn(f"Could not remove key scratch {path}: {error}", stacklevel=2)
        self.paths.clear()


def _exact(handle: BinaryIO, n: int) -> bytes:
    data = handle.read(n)
    if len(data) != n:
        raise ValueError("Key scratch changed or was truncated while it was read.")
    return data


def _records(handle: BinaryIO, start: int, end: int, limit: int) -> Iterator[Record]:
    handle.seek(start)
    while handle.tell() < end:
        key_size, value_size = _PAIR.unpack(_exact(handle, _PAIR.size))
        if key_size + value_size > limit or handle.tell() + key_size + value_size > end:
            raise ValueError("Key scratch has an invalid record size.")
        yield _exact(handle, key_size), _exact(handle, value_size)
    if handle.tell() != end:
        raise ValueError("Key scratch has an invalid run boundary.")


def _put(handle: BinaryIO, record: Record) -> None:
    key, value = record
    handle.write(_PAIR.pack(len(key), len(value)))
    handle.write(key)
    handle.write(value)


@dataclass
class _Runs:
    data: Path
    index: Path
    count: int
    records: int


def _initial(records: Iterable[Record], scratch: _Scratch, budget: int, limit: int) -> _Runs:
    runs = _Runs(scratch.new(), scratch.new(), 0, 0)
    pending = []
    held = 0
    with runs.data.open("wb", buffering=FILE_BUFFER) as data, runs.index.open("wb") as index:
        def flush():
            if not pending:
                return
            pending.sort()
            start = data.tell()
            for record in pending:
                _put(data, record)
            index.write(_PAIR.pack(start, data.tell()))
            runs.count += 1
            pending.clear()

        for key, value in records:
            if not isinstance(key, bytes) or not isinstance(value, bytes):
                raise TypeError("External keys and their payloads must be bytes.")
            size = len(key) + len(value)
            if size > limit:
                raise ValueError(f"A key record holds {size:,} bytes, above the {limit:,}-byte allowance.")
            # Tuple, two bytes objects, list pointers and TimSort's temporary
            # pointers are charged as well as the encoded contents.
            cost = size + 256
            if pending and held + cost > budget:
                flush()
                held = 0
            pending.append((key, value))
            held += cost
            runs.records += 1
        flush()
    return runs


def _merge(runs: _Runs, scratch: _Scratch, fan_in: int, limit: int) -> _Runs:
    merged = _Runs(scratch.new(), scratch.new(), 0, runs.records)
    with runs.index.open("rb") as old_index, merged.data.open("wb", buffering=FILE_BUFFER) as data, merged.index.open("wb") as index:
        for first in range(0, runs.count, fan_in):
            start = data.tell()
            with ExitStack() as stack:
                readers = []
                for _ in range(min(fan_in, runs.count - first)):
                    lo, hi = _PAIR.unpack(_exact(old_index, _PAIR.size))
                    handle = stack.enter_context(runs.data.open("rb", buffering=FILE_BUFFER))
                    readers.append(_records(handle, lo, hi, limit))
                for record in heapq.merge(*readers):
                    _put(data, record)
            index.write(_PAIR.pack(start, data.tell()))
            merged.count += 1
    scratch.remove(runs.data)
    scratch.remove(runs.index)
    return merged


class SortedRecords:
    """Sorted records on disk, alive only within `sorted_records`."""

    def __init__(self, runs: _Runs, scratch: _Scratch, limit: int):
        self.path, self.count, self.limit = runs.data, runs.records, limit
        self.size = self.path.stat().st_size
        self._scratch = scratch
        self._offsets = None

    @contextmanager
    def read(self) -> Iterator[Iterator[Record]]:
        with self.path.open("rb", buffering=FILE_BUFFER) as handle:
            yield _records(handle, 0, self.size, self.limit)

    @contextmanager
    def search(self):
        """An on-disk membership lookup, without a Python set of names."""
        if self._offsets is None:
            self._offsets = self._scratch.new()
            with self.path.open("rb", buffering=FILE_BUFFER) as data, self._offsets.open("wb") as offsets:
                for _ in range(self.count):
                    offsets.write(_OFFSET.pack(data.tell()))
                    key_size, value_size = _PAIR.unpack(_exact(data, _PAIR.size))
                    if key_size + value_size > self.limit or data.tell() + key_size + value_size > self.size:
                        raise ValueError("Key scratch has an invalid record size.")
                    data.seek(key_size + value_size, 1)
        with self.path.open("rb", buffering=FILE_BUFFER) as data, self._offsets.open("rb") as offsets:
            def contains(key: bytes) -> bool:
                lo, hi = 0, self.count
                while lo < hi:
                    mid = (lo + hi) // 2
                    offsets.seek(mid * _OFFSET.size)
                    data.seek(_OFFSET.unpack(_exact(offsets, _OFFSET.size))[0])
                    key_size, _ = _PAIR.unpack(_exact(data, _PAIR.size))
                    if key_size > self.limit:
                        raise ValueError("Key scratch has an invalid record size.")
                    found = _exact(data, key_size)
                    if found == key:
                        return True
                    if found < key:
                        lo = mid + 1
                    else:
                        hi = mid
                return False
            yield contains


class RecordSpool:
    """A bounded record sink for a scanner that calls back with row blocks."""

    def __init__(self, handle: BinaryIO, limit: int):
        self.handle, self.limit = handle, limit
        self.count = 0
        self.size = None

    def append(self, key: bytes, value: bytes) -> None:
        if self.size is not None:
            raise ValueError("A key spool cannot be extended after it is read.")
        if not isinstance(key, bytes) or not isinstance(value, bytes):
            raise TypeError("External keys and their payloads must be bytes.")
        size = len(key) + len(value)
        if size > self.limit:
            raise ValueError(f"A key record holds {size:,} bytes, above the {self.limit:,}-byte allowance.")
        _put(self.handle, (key, value))
        self.count += 1

    def read(self) -> Iterator[Record]:
        """Finish the scan, then iterate its records without another CSV pass."""
        if self.size is None:
            self.handle.flush()
            self.size = self.handle.tell()
        yield from _records(self.handle, 0, self.size, self.limit)


@contextmanager
def record_spool(beside: Path, *, budget: int = SORT_BYTES,
                 fan_in: int = MERGE_INPUTS) -> Iterator[RecordSpool]:
    """A named scratch sink, with the same record limit as its later sort."""
    if budget < 4096 or not 2 <= fan_in <= 64:
        raise ValueError("Key sorting needs at least 4096 bytes and a fan-in from 2 to 64.")
    limit = budget // (fan_in + 2) - 256
    if limit < 16:
        raise ValueError("The key budget is too small for the requested merge fan-in.")
    scratch = _Scratch(beside)
    try:
        with scratch.new().open("w+b", buffering=FILE_BUFFER) as handle:
            yield RecordSpool(handle, limit)
    finally:
        scratch.close()


@contextmanager
def sorted_records(records: Iterable[Record], beside: Path, *, budget: int = SORT_BYTES,
                   fan_in: int = MERGE_INPUTS) -> Iterator[SortedRecords]:
    """Sort keys and payloads with byte-bounded runs and fixed fan-in.

    Run boundaries live on disk too. A single record is limited to a share
    of the allowance so merging never holds `fan_in` oversized records.
    """
    if budget < 4096 or not 2 <= fan_in <= 64:
        raise ValueError("Key sorting needs at least 4096 bytes and a fan-in from 2 to 64.")
    limit = budget // (fan_in + 2) - 256
    if limit < 16:
        raise ValueError("The key budget is too small for the requested merge fan-in.")
    scratch = _Scratch(beside)
    try:
        runs = _initial(records, scratch, budget, limit)
        while runs.count > 1:
            runs = _merge(runs, scratch, fan_in, limit)
        yield SortedRecords(runs, scratch, limit)
    finally:
        scratch.close()


@dataclass
class Duplicates:
    rows: int = 0
    first_row: Optional[int] = None
    first_key: Optional[bytes] = None


def duplicates(records: SortedRecords) -> Duplicates:
    """Repeated occurrences, with the first one in original row order."""
    result = Duplicates()
    previous = None
    with records.read() as stream:
        for key, value in stream:
            if key == previous:
                result.rows += 1
                row = row_number(value)
                if result.first_row is None or row < result.first_row:
                    result.first_row, result.first_key = row, key
            previous = key
    return result


@contextmanager
def unique_names(records: SortedRecords, beside: Path, *, budget: int = SORT_BYTES,
                 fan_in: int = MERGE_INPUTS) -> Iterator[SortedRecords]:
    """anndata's '-1', '-2', ... names, returned in original row order.

    `records` holds raw UTF-8 names and `row_key` payloads. Every generated
    name ends in '-' and a canonical positive integer, so different base
    names cannot generate the same candidate. Only the original names need
    a membership lookup; a growing in-memory set is unnecessary.
    """
    def renamed():
        previous = None
        counter = 0
        with records.read() as stream, records.search() as contains:
            for key, row in stream:
                if key != previous:
                    previous, counter = key, 0
                    yield row, key
                    continue
                while True:
                    counter += 1
                    candidate = key + b"-" + str(counter).encode("ascii")
                    if not contains(candidate):
                        yield row, candidate
                        break

    with sorted_records(renamed(), beside, budget=budget, fan_in=fan_in) as result:
        yield result


class DuplicateKey(ValueError):
    def __init__(self, key: bytes, first_row: int, second_row: int):
        self.key, self.first_row, self.second_row = key, first_row, second_row
        super().__init__(f"Duplicate table key {key!r} at rows {first_row + 1} and {second_row + 1}.")


@dataclass
class MatchCounts:
    source_rows: int
    table_rows: int
    matched: int = 0
    used: int = 0

    @property
    def unmatched(self) -> int:
        return self.source_rows - self.matched

    @property
    def unused(self) -> int:
        return self.table_rows - self.used


def _matches(left: SortedRecords, right: SortedRecords, counts: MatchCounts) -> Iterator[Record]:
    with left.read() as source, right.read() as table:
        previous = None

        def next_table():
            nonlocal previous
            record = next(table, None)
            if record is not None:
                if previous is not None and record[0] == previous[0]:
                    raise DuplicateKey(record[0], row_number(previous[1]), row_number(record[1]))
                previous = record
            return record

        current = next_table()
        used = None
        for key, source_row in source:
            row = row_number(source_row)
            if row >= counts.source_rows:
                raise ValueError("A source key has a row outside the source frame.")
            while current is not None and current[0] < key:
                current = next_table()
            if current is not None and key == current[0]:
                counts.matched += 1
                if used != key:
                    counts.used += 1
                    used = key
                yield source_row, current[1]
        # Duplicate unused keys still invalidate the entire table, including
        # when no source row has a match or the source has no keys at all.
        while current is not None:
            current = next_table()


@dataclass
class RowMapping:
    records: SortedRecords
    counts: MatchCounts

    def blocks(self, rows: int = 65536) -> Iterator[Tuple[int, np.ndarray]]:
        """Table row per source row, -1 for missing, without a full array."""
        if rows < 1:
            raise ValueError("Mapping block rows must be positive.")
        with self.records.read() as stream:
            current = next(stream, None)
            previous = -1
            for lo in range(0, self.counts.source_rows, rows):
                hi = min(lo + rows, self.counts.source_rows)
                values = np.full(hi - lo, -1, dtype=np.int64)
                while current is not None and row_number(current[0]) < hi:
                    row, table = row_number(current[0]), row_number(current[1])
                    if row <= previous or table >= self.counts.table_rows:
                        raise ValueError("Invalid or repeated row in a key mapping.")
                    values[row - lo] = table
                    previous = row
                    current = next(stream, None)
                yield lo, values


@contextmanager
def left_mapping(left: SortedRecords, right: SortedRecords, beside: Path, *, source_rows: int,
                 budget: int = SORT_BYTES, fan_in: int = MERGE_INPUTS) -> Iterator[RowMapping]:
    """Unique table keys to repeated source keys, restoring source order.

    Missing source keys are omitted from `left` by the caller. Table row
    payloads enumerate every row from zero, including unused rows. All
    duplicate checks finish before this context yields to an output writer.
    """
    if source_rows < 0:
        raise ValueError("The number of source rows cannot be negative.")
    counts = MatchCounts(source_rows, right.count)
    with sorted_records(_matches(left, right, counts), beside, budget=budget, fan_in=fan_in) as result:
        yield RowMapping(result, counts)
