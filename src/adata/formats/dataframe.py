from __future__ import annotations

import csv
import io
import os
import sys
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

from rich.console import Console

from adata.core.read import col_chunk_as_strings
from adata.elements.read import dataframe_columns, element_len, resolve_index
from adata.elements.write import write_mapping
from adata.formats.common import _resolve, stdout_reader_may_stop
from adata.formats.table import (
    CATEGORY_CAP,
    TableScan,
    scan_table,
    write_table,
)
from adata.formats.textio import create_binary
from adata.formats.validate import check_element_name, check_target, validate_dimensions
from adata.storage import is_dataset, is_group
from adata.util.markup import literal


def export_dataframe(
    root: Any,
    axis: str,
    columns: Optional[List[str]],
    out: Optional[Path],
    chunk_rows: int,
    head: Optional[int],
    console: Console,
) -> None:
    """Stream a dataframe group out as CSV.

    `axis` is any path to a dataframe-encoded group, not only "obs" or "var" --
    a store may hold dataframes in obsm, varm, uns or raw as well.

    Everything that can be refused is checked before `out` is opened, so a
    refusal leaves no partial file behind: a column that is not one value
    a row of the index among them (`_check_column`). Lines end in `\n`
    alone, and `head=0` writes the header and no rows. An `out` that ends
    in `.gz` is gzipped, as `export sparse` gzips one.
    """
    group = _resolve(root, axis)
    if not is_group(group):
        raise ValueError(f"'{axis}' is not a group and cannot be exported as CSV.")
    if head is not None and head < 0:
        raise ValueError(f"--head must be 0 or more, not {head}.")

    try:
        index, index_name = resolve_index(group)
    except KeyError as exc:
        raise ValueError(
            f"'{axis}' is not a dataframe: it has no index. "
            "CSV export needs a dataframe-encoded group such as 'obs', 'var' "
            "or 'raw/var'."
        ) from exc
    n_rows = element_len(index)

    if isinstance(index_name, bytes):
        index_name = index_name.decode("utf-8")

    available = dataframe_columns(group, index_name)
    if columns:
        col_names = list(columns)
        absent = [c for c in col_names if c != index_name and c not in group]
        if absent:
            raise ValueError(
                f"'{axis}' has no column {', '.join(map(repr, absent))}; it has: "
                f"{', '.join(available) or 'only its index'}."
            )
    else:
        col_names = available

    if index_name not in col_names:
        col_names.insert(0, index_name)
    else:
        col_names = [index_name] + [c for c in col_names if c != index_name]
    for col in col_names[1:]:
        _check_column(group, axis, col, n_rows)

    if head is not None:
        n_rows = min(n_rows, head)

    to_stdout = out is None or str(out) == "-"
    with ExitStack() as files, stdout_reader_may_stop():
        if to_stdout:
            out_fh = sys.stdout
        else:
            binary = files.enter_context(
                create_binary(Path(out), gzipped=Path(out).suffix == ".gz")
            )
            # Closed before the file under it, so its last block is flushed
            # into the gzip stream before the stream ends.
            out_fh = files.enter_context(
                io.TextIOWrapper(binary, encoding="utf-8", newline="")
            )
        writer = csv.writer(out_fh, lineterminator="\n")
        writer.writerow(col_names)
        cat_cache = {}

        status_ctx = (
            nullcontext()
            if to_stdout
            else console.status(f"[magenta]Exporting {literal(axis)} table to {literal(str(out))}...[/]")
        )

        with status_ctx as status:
            for start in range(0, n_rows, chunk_rows):
                end = min(start + chunk_rows, n_rows)
                if status:
                    status.update(
                        f"[magenta]Exporting rows {start}-{end} of {n_rows}...[/]"
                    )
                cols_data: List[List[str]] = []
                for col in col_names:
                    cols_data.append(
                        col_chunk_as_strings(group, col, start, end, cat_cache)
                    )
                writer.writerows(zip(*cols_data))


def _check_column(group: Any, axis: str, name: str, n_rows: int) -> None:
    """Refuse a column that is not one value a row of the index.

    Each block is read as rows `[start, end)` of every column, so a column
    shorter than the index ended the CSV at its own length, with exit 0,
    and a 2-D one was flattened and cut to the index's length: a row's
    second value became the next row's. Of a categorical its codes are
    checked, and of a nullable column its values and mask.
    """
    column = group[name]
    parts = [column] if is_dataset(column) else [
        column[member] for member in ("codes", "values", "mask") if member in column
    ]
    for part in parts:
        shape = tuple(int(n) for n in part.shape)
        if len(shape) != 1:
            raise ValueError(
                f"'{axis}/{name}' has shape {shape}, so it is no column of "
                "a dataframe: a column holds one value a row."
            )
        if shape[0] != n_rows:
            raise ValueError(
                f"'{axis}/{name}' has {shape[0]:,} values, but the index of "
                f"'{axis}' has {n_rows:,}: the dataframe is malformed, and "
                "anndata would not read it either."
            )


def import_dataframe(
    root: Any,
    obj: str,
    input_file: Path,
    index_column: Optional[str],
    console: Console,
    categorical: Optional[List[str]] = None,
    auto_categorical: bool = True,
) -> None:
    """Replace a dataframe at `obj` with the contents of a CSV file, or a
    tab-separated one (`table.delimiter_of`).

    `obj` is any dataframe path, not only "obs" or "var". The file is read
    in two passes through `formats.table`, so memory is set by its block,
    not by the file: the first types each column as `pd.read_csv` would
    (missing numbers are NaN, True/False is bool) and checks every row's
    width; the second writes the frame as anndata writes it, a text column
    that repeats a value as a categorical. `categorical` names columns to
    read as text and make categoricals whatever their values, numbers
    included, and `auto_categorical=False` keeps every other text column as
    strings. The two steps are `scan_dataframe` and `write_dataframe`.
    """
    write_dataframe(
        root,
        scan_dataframe(obj, input_file, index_column, categorical=categorical),
        console,
        auto_categorical=auto_categorical,
    )


@dataclass
class ScannedTable:
    """A CSV read once through, and checked, for `import dataframe`.

    `obj` is the normalised target, `scan` the table's columns and types
    from the first pass, and `forced` the columns `--categorical` names.
    `stamp` is the file as it was when the scan began (`_stamp`).
    """

    obj: str
    scan: TableScan
    forced: List[str]
    stamp: Tuple[int, int, int]


def _stamp(path: Path) -> Tuple[int, int, int]:
    """A file's size, modification time and inode: what changes when it is
    rewritten or replaced."""
    info = os.stat(path)
    return (info.st_size, info.st_mtime_ns, info.st_ino)


def _check_unchanged(table: ScannedTable) -> None:
    """Refuse a CSV that changed after its scan began.

    The write's pass takes each column's type, and a text column's
    categories, from the scan, and with the scan made before the store is
    copied the two passes can be a long copy apart. A value the scan never
    saw would be written as a gap, and a row count that changed is caught
    only once the frame is written.
    """
    if _stamp(table.scan.path) != table.stamp:
        raise ValueError(
            f"{table.scan.path.name} changed while it was read; import it again."
        )


def scan_dataframe(
    obj: str,
    input_file: Path,
    index_column: Optional[str],
    *,
    categorical: Optional[List[str]] = None,
) -> ScannedTable:
    """The first step of `import_dataframe`: the target checked, and the CSV
    scanned (its first pass), with everything refused that the file alone
    can show. Nothing is read from the store, so this can run before the
    store is copied, and `write_dataframe` writes from what it returns.
    """
    obj = check_target(obj, "dataframe")
    input_file = Path(input_file)
    stamp = _stamp(input_file)
    # A comma or a tab, as the file's header line says (`table.delimiter_of`).
    scan = scan_table(input_file, index=index_column, delimiter=None)
    by_name = {column.name: column for column in scan.columns}
    if "" in by_name:
        raise ValueError(
            f"{input_file.name} has a column with no name, as pandas writes an "
            "unnamed index. Name it, or make it the index: without "
            "--index-column, the first column is."
        )
    for name in by_name:
        check_element_name(name, f"{input_file.name}'s header")
    if "_index" in by_name:
        raise ValueError(
            f"{input_file.name} has a column named '_index' besides its index "
            f"column {scan.index!r}; anndata keeps that name for the index."
        )
    forced = list(dict.fromkeys(categorical or ()))
    unknown = [name for name in forced if name not in by_name]
    if unknown:
        raise ValueError(
            f"--categorical names {', '.join(map(repr, unknown))}, which "
            f"{input_file.name} does not have as a column (other than its index)."
        )
    return ScannedTable(obj=obj, scan=scan, forced=forced, stamp=stamp)


def write_dataframe(
    root: Any,
    table: ScannedTable,
    console: Console,
    *,
    auto_categorical: bool = True,
) -> None:
    """The second step of `import_dataframe`: `table`'s length checked
    against the store, and the CSV written at its path (its second pass),
    provided the file is still the one that was scanned."""
    obj, scan, forced = table.obj, table.scan, table.forced
    _check_unchanged(table)
    validate_dimensions(root, obj, (scan.n_rows,), console)

    configure_columns(table, console, auto_categorical=auto_categorical)

    parts = obj.split("/")
    parent = root
    for part in parts[:-1]:
        parent = parent[part] if part in parent else write_mapping(parent, part)
    if parts[-1] in parent:
        del parent[parts[-1]]
    write_table(parent, parts[-1], scan)
    _check_unchanged(table)

    n_categorical = sum(scan.dtype_of(c) == "category" for c in scan.columns)
    detail = f" ({n_categorical} categorical)" if n_categorical else ""
    console.print(
        f"[green]Imported[/] {scan.n_rows} rows x {len(scan.columns)} columns "
        f"into '{literal(obj)}'{detail}"
    )


def configure_columns(table: ScannedTable, console: Console, *, auto_categorical: bool) -> None:
    """Apply the common CSV typing flags before a replacement or merge."""
    scan, forced = table.scan, table.forced
    for column in scan.columns:
        kind = scan.dtype_of(column)
        if column.name in forced:
            # A forced column is read as text whatever its values look like:
            # leiden's "0", "1", "10" are labels, and "007" keeps its zeros.
            # The scan kept every column's distinct values as written, so
            # numbers and True/False have their text to hand; what pandas
            # reads as missing stays a gap, as `dtype=str` leaves it.
            if column.seen is None:
                console.print(
                    f"[yellow]Warning:[/] {literal(repr(column.name))} has more than "
                    f"{CATEGORY_CAP:,} distinct values, so it is written as strings."
                )
                scan.overrides[column.name] = "str"
            else:
                scan.overrides[column.name] = "category"
        elif kind == "category" and not auto_categorical:
            scan.overrides[column.name] = "str"
