"""The two CSV passes for a dataframe merge, using the common table codec."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from rich.console import Console

from adata.core.keys import RecordSpool, composite_key, row_key
from adata.formats.dataframe import ScannedTable, _check_unchanged, _stamp, configure_columns
from adata.formats.table import TABLE_BLOCK_BYTES, column_values, iter_table_blocks, scan_table


@dataclass
class MergeTable:
    table: ScannedTable
    keys: Sequence[str]
    row_bytes: int


def scan_merge(path: Path, obj: str, *, keys: Optional[Sequence[str]], categorical: Sequence[str],
               auto_categorical: bool, records: RecordSpool, validate: Callable,
               console: Console) -> MergeTable:
    """Type values and spool lexical keys in one validated CSV scan."""
    stamp = _stamp(path)
    positions = None
    resolved = ()
    values_at = ()
    row, widest = 0, 0

    def header(names):
        nonlocal positions, resolved, values_at
        if positions is not None:
            return
        resolved = tuple(keys) if keys is not None else (names[0],)
        missing = [name for name in resolved if name not in names]
        if missing:
            raise ValueError(f"Table key column(s) {', '.join(map(repr, missing))} are absent from {path.name!r}.")
        positions = tuple(names.index(name) for name in resolved)
        values_at = tuple(i for i, name in enumerate(names) if name not in resolved)
        validate([names[i] for i in values_at], resolved)

    def consume(names, rows):
        nonlocal row, widest
        header(names)
        for fields in rows:
            records.append(composite_key([fields[i] for i in positions]), row_key(row))
            widest = max(widest, sum(96 + 4 * len(fields[i]) for i in values_at))
            row += 1

    scan = scan_table(path, index=None if keys is None else keys[0],
                      exclude=() if keys is None else keys[1:], on_rows=consume,
                      block_bytes=TABLE_BLOCK_BYTES)
    header(scan.header)
    forced = list(dict.fromkeys(categorical))
    available = {column.name for column in scan.columns}
    absent = [name for name in forced if name not in available]
    if absent:
        raise ValueError(f"--categorical names {', '.join(map(repr, absent))}, which are not incoming value columns.")
    table = ScannedTable(obj, scan, forced, stamp)
    _check_unchanged(table)
    configure_columns(table, console, auto_categorical=auto_categorical)
    return MergeTable(table, resolved, max(widest, 96 * len(available)))


def feed_columns(table: MergeTable, columns: dict, lookups: dict, *, chunk: int) -> None:
    """Feed all typed column spools in the existing second table pass."""
    checked, scan = table.table, table.table.scan
    _check_unchanged(checked)
    done = 0
    for names, values in iter_table_blocks(scan, block_bytes=TABLE_BLOCK_BYTES):
        for lo in range(0, len(names), chunk):
            hi = min(lo + chunk, len(names))
            for column in scan.columns:
                columns[column.name].add(column_values(scan, column, values[column.name][lo:hi],
                                                       lookups.get(column.name, {})))
        done += len(names)
    _check_unchanged(checked)
    if done != scan.n_rows:
        raise ValueError(f"The table supplied {done:,} rows where {scan.n_rows:,} were planned.")
