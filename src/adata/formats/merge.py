"""The two CSV passes for a dataframe merge, using the common table codec."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Union

import numpy as np
from rich.console import Console

from adata.core.join import resolve_columns
from adata.core.keys import RecordSpool, composite_key, row_key, row_number
from adata.formats.dataframe import ScannedTable, _check_unchanged, _stamp, configure_columns
from adata.formats.table import TABLE_BLOCK_BYTES, column_values, iter_table_blocks, scan_table


@dataclass
class MergeTable:
    table: ScannedTable
    keys: Sequence[str]
    #: UTF-8 bytes of each value column over every row, for the space check.
    text_bytes: Dict[str, int] = field(default_factory=dict)


def scan_merge(path: Path, obj: str, *, keys: Union[None, str, Sequence[str]], categorical: Sequence[str],
               auto_categorical: bool, records: RecordSpool, validate: Callable,
               console: Console) -> MergeTable:
    """Type values and spool lexical keys in one validated CSV scan.

    `keys` is `--index-column` as given: resolved against the header as
    `resolve_columns` does, the first column when None.
    """
    stamp = _stamp(path)
    positions = None
    resolved: tuple = ()
    values_at: tuple = ()
    sizes: Dict[str, int] = {}
    row = 0

    def resolve(names):
        nonlocal resolved
        if not resolved:
            resolved = resolve_columns(keys, names, "--index-column", repr(path.name)) or (names[0],)
        return resolved[0], resolved[1:]

    def header(names):
        nonlocal positions, values_at
        if positions is not None:
            return
        resolve(names)
        positions = tuple(names.index(name) for name in resolved)
        values_at = tuple(i for i, name in enumerate(names) if name not in resolved)
        for i in values_at:
            sizes[names[i]] = 0
        validate([names[i] for i in values_at], resolved)

    def consume(names, rows):
        nonlocal row
        header(names)
        by_field = list(zip(*rows))
        for i in values_at:
            text = "".join(by_field[i])
            sizes[names[i]] += len(text) if text.isascii() else len(text.encode("utf-8"))
        for fields in rows:
            records.append(composite_key([fields[i] for i in positions]), row_key(row))
            row += 1

    scan = scan_table(path, on_header=resolve, on_rows=consume, block_bytes=TABLE_BLOCK_BYTES)
    header(scan.header)
    forced = list(dict.fromkeys(categorical))
    available = {column.name for column in scan.columns}
    absent = [name for name in forced if name not in available]
    if absent:
        raise ValueError(f"--categorical names {', '.join(map(repr, absent))}, which are not incoming value columns.")
    table = ScannedTable(obj, scan, forced, stamp)
    _check_unchanged(table)
    configure_columns(table, console, auto_categorical=auto_categorical)
    return MergeTable(table, resolved, sizes)


def feed_columns(table: MergeTable, columns: dict, lookups: dict, *, chunk: int,
                 order: Any = None) -> Dict[str, np.ndarray]:
    """Feed all typed column spools in the existing second table pass.

    With `order` (a `join_order`, sorted by table row) the pass also notes
    which categories the matched table rows use, for every categorical
    column, as `write_table` does for a subset: returned by column name.
    """
    checked, scan = table.table, table.table.scan
    used = {name: np.zeros(len(lookup), dtype=bool) for name, lookup in lookups.items()
            if columns[name].categories is not None}
    _check_unchanged(checked)
    done = 0
    with ExitStack() as stack:
        stream = stack.enter_context(order.by_table.read()) if order is not None and used else None
        current = None if stream is None else next(stream, None)
        for names, values in iter_table_blocks(scan, block_bytes=TABLE_BLOCK_BYTES):
            end = done + len(names)
            hit = None
            if stream is not None:
                # Table rows a source row maps to, repeated once per source row.
                hit = np.zeros(len(names), dtype=bool)
                while current is not None and row_number(current[0]) < end:
                    hit[row_number(current[0]) - done] = True
                    current = next(stream, None)
            for lo in range(0, len(names), chunk):
                hi = min(lo + chunk, len(names))
                for column in scan.columns:
                    spool = columns[column.name]
                    block = column_values(scan, column, values[column.name][lo:hi], lookups.get(column.name, {}))
                    if hit is not None and column.name in used:
                        codes = block[hit[lo:hi]]
                        used[column.name][codes[codes >= 0]] = True
                    # A nullable template's own gaps are none: the CSV's
                    # missing text stays as the scanner reads it.
                    spool.add(block, None if spool.mask is None else np.zeros(len(block), dtype=bool))
            done = end
    _check_unchanged(checked)
    if done != scan.n_rows:
        raise ValueError(f"The table supplied {done:,} rows where {scan.n_rows:,} were planned.")
    return used
