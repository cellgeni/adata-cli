"""Attach CSV metadata in a single staged join/subset transaction."""

from __future__ import annotations

import warnings
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Optional, Sequence, Set, Union

import numpy as np
from rich.console import Console

from adata.core.join import plan_join, source_keys
from adata.core.keys import SORT_BYTES, DuplicateKey, MatchCounts, left_mapping, record_spool, sorted_records
from adata.core.merge import COLUMN_BYTES, column_spool, join_order
from adata.core.set_index import copy_for_index
from adata.core.inner import FrameSubset, check_frames, disk_rows, inner_mapping, matched_rows, raw_selection
from adata.core.subset import check_subsettable, plan_subset, write_subset
from adata.elements import spec
from adata.elements.strings import string_dtype_for
from adata.elements.write import _codes_dtype, set_column_order
from adata.formats.merge import MergeTable, feed_columns, scan_merge
from adata.formats.table import TABLE_BLOCK_BYTES, create_columns, create_rows, drop_unused
from adata.formats.validate import _is_mudata, check_layout, check_target
from adata.storage import copy_attrs, create_dataset, detect_backend, is_group, is_zarr_group, open_store
from adata.util.markup import literal
from adata.util.path import output_target
from adata.util.staging import check_free_space, disk_size, scratch_file, staged_outputs

#: A sorted record's framing: its key and payload lengths.
_RECORD = 16
#: A row reference, as `keys.row_key` packs it.
_ROW = 8
#: What an HDF5 variable-length string costs beside its bytes.
_VLEN = 16
#: Zarr's format when the source is HDF5, as `open_store` leaves it.
_ZARR_FORMAT = 3


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        warnings.warn(f"Could not remove merge template scratch {path}: {error}", stacklevel=2)


def _duplicate(error: DuplicateKey, input_file: Path) -> str:
    fields = error.fields
    shown = repr(fields[0]) if len(fields) == 1 else "(" + ", ".join(map(repr, fields)) + ")"
    return (f"Duplicate table key {shown} in {input_file.name!r} at data rows "
            f"{error.first_row + 1:,} and {error.second_row + 1:,}; table keys must be unique.")


def _nullable_text(group: Any, name: str, rows: int) -> None:
    """Replace a text template with a nullable-string-array one, whose
    join gaps stay text: `--no-auto-categorical` asks for no categoricals."""
    del group[name]
    nullable = group.create_group(name)
    spec.set_encoding(nullable, spec.NULLABLE_STRING_ARRAY)
    spec.set_encoding(create_rows(nullable, "values", (rows,), string_dtype_for("hdf5")), spec.STRING_ARRAY)
    spec.set_encoding(create_dataset(nullable, "mask", shape=(rows,), dtype=bool), spec.ARRAY)


def _scratch_needed(table: MergeTable, counts: MatchCounts, nullable: Set[str]) -> int:
    """Bytes a merge adds to its disk once its mapping is made, beside a
    copy of the source: every column's spool, the mapping sorted by table
    row (two generations while it sorts), the largest single column's
    reorder (two generations), and the new columns. Columns are reordered
    and written one at a time, so only one reorder is ever on disk."""
    scan = table.table.scan
    n, matched, rows = scan.n_rows, counts.matched, counts.source_rows
    gaps = counts.unmatched > 0
    spools = outputs = largest = 0
    for column in scan.columns:
        kind = scan.dtype_of(column)
        size = table.text_bytes.get(column.name, 0)
        if kind == "str":
            mean = -(-size // max(1, n))
            spools += size + 17 * n
            outputs += rows * (mean + _VLEN) + (rows if column.name in nullable else 0)
            if gaps and column.name not in nullable:
                # Categories sort by a natural key of up to three times the
                # text, beside the codes' own sort.
                reorder = 2 * matched * (2 * _RECORD + _ROW + 16 + 3 * mean) + 2 * matched * (_RECORD + _ROW + 9)
            else:
                reorder = 2 * matched * (_RECORD + _ROW + 1 + mean)
        else:
            width = 1 if kind == "bool" else 8
            if kind == "category":
                width = np.dtype(_codes_dtype(len(column.categories or ()))).itemsize
            spools += n * width
            outputs += rows * (width + (1 if gaps and kind in ("int64", "uint64", "bool") else 0))
            reorder = 2 * matched * (_RECORD + _ROW + 1 + width)
        largest = max(largest, reorder)
    return spools + 2 * matched * (_RECORD + 2 * _ROW) + largest + outputs


def merge_dataframe(file: Path, frame: str, input_file: Path, output: Optional[Path], inplace: bool,
                    console: Console, *, on: Union[None, str, Sequence[str]] = None,
                    index_columns: Union[None, str, Sequence[str]] = None, how: str = "left",
                    suffix: Optional[str] = None, replace: bool = False,
                    categorical: Sequence[str] = (), auto_categorical: bool = True,
                    chunk: int = 4096, space_check: bool = True) -> Path:
    """`on` and `index_columns` are text as typed, resolved against the
    frame and the header (`resolve_columns`), or sequences of exact names."""
    target = output_target(file, output, inplace, others=[input_file])
    frame = check_target(frame, "dataframe")
    if how not in ("left", "inner"):
        raise ValueError("--how must be left or inner.")
    if how == "inner" and frame not in ("obs", "var"):
        raise ValueError("--how inner supports only root AnnData obs or var.")
    if chunk < 1:
        raise ValueError("--chunk must be at least 1.")
    if suffix is not None and replace:
        raise ValueError("--suffix and --replace are mutually exclusive.")
    backend = detect_backend(target)
    with staged_outputs([target]) as (temp,):
        check_free_space(target, lambda: disk_size(file) + disk_size(input_file), check=space_check)
        with open_store(file, "r") as source, ExitStack() as scratch:
            check_layout(source.root, frame)
            zarr_format = None if backend != "zarr" else (source.zarr_format or _ZARR_FORMAT)
            widths = None
            if how == "inner":
                if _is_mudata(source.root) or str(spec.encoding_type(source.root)).lower() == "mudata":
                    raise ValueError("--how inner does not support MuData axes.")
                # Every refusal the store alone decides comes before the
                # table is scanned, sorted and joined.
                check_subsettable(source.root)
                widths = check_frames(source.root, frame, portable=backend == "zarr", chunk=chunk)
            plan = None

            def validate(incoming, table_keys):
                nonlocal plan
                plan = plan_join(source.root, frame, incoming, on=on, suffix=suffix, replace=replace,
                                 portable=backend == "zarr")
                if len(plan.keys) != len(table_keys):
                    raise ValueError("--on and --index-column must name the same number of key columns.")

            # The key spools and sorts are done with once the mapping is
            # made; only the mapping stays for the writes.
            with ExitStack() as keys:
                raw = keys.enter_context(record_spool(target, budget=SORT_BYTES))
                table = scan_merge(input_file, frame, keys=index_columns, categorical=categorical,
                                   auto_categorical=auto_categorical, records=raw, validate=validate,
                                   console=console)
                right = keys.enter_context(sorted_records(raw.read(), target, budget=SORT_BYTES))
                left = keys.enter_context(sorted_records(source_keys(source.root, plan, chunk=chunk), target,
                                                         budget=SORT_BYTES))
                try:
                    mapping = scratch.enter_context(left_mapping(left, right, target, source_rows=plan.rows,
                                                                 budget=SORT_BYTES))
                except DuplicateKey as error:
                    raise ValueError(_duplicate(error, input_file)) from error
            counts = mapping.counts
            subset = None
            values_mapping = mapping
            if how == "inner":
                if counts.matched == 0:
                    raise ValueError("No source rows matched; --how inner would produce an empty selection. Nothing was written.")
                selection = scratch.enter_context(disk_rows(matched_rows(mapping), target))
                raw_var = None
                if frame == "var" and "raw" in source.root and is_group(source.root["raw"]) and "var" in source.root["raw"]:
                    raw_var = scratch.enter_context(raw_selection(source.root, selection, target, chunk=chunk,
                                                                  console=console))
                subset = plan_subset(source.root, selection if frame == "obs" else None,
                                     selection if frame == "var" else None, raw_var_idx=raw_var)
                values_mapping = scratch.enter_context(inner_mapping(mapping, target))
            written = values_mapping.counts
            scan = table.table.scan
            nullable = ({column.name for column in scan.columns if scan.dtype_of(column) == "str"}
                        if written.unmatched and not auto_categorical else set())
            check_free_space(target, lambda: disk_size(file) + _scratch_needed(table, written, nullable),
                             check=space_check)
            # One validated mapping, sorted by table row, serves every column.
            order = scratch.enter_context(join_order(values_mapping, target, budget=COLUMN_BYTES))
            template_path = scratch_file(target)
            scratch.callback(_remove, template_path)
            templates = scratch.enter_context(open_store(template_path, "w"))
            _, lookups = create_columns(templates.root, scan, scan.n_rows)
            for name in nullable:
                _nullable_text(templates.root, name, scan.n_rows)
            spools = {column.name: scratch.enter_context(column_spool(templates.root[column.name], target, budget=COLUMN_BYTES))
                      for column in scan.columns}
            used = feed_columns(table, spools, lookups, chunk=chunk, order=order)
            # Everything the plan can refuse is refused before the output exists.
            for name, output_name in plan.incoming:
                spools[name].check(output_name, written, backend=backend, zarr_format=zarr_format)
            with open_store(temp, "w", zarr_format=zarr_format) as destination:
                if subset is None:
                    copy_for_index(source.root, destination.root, (frame,))
                else:
                    # Keep the store's own attributes, as a left merge does.
                    copy_attrs(source.root.attrs, destination.root.attrs,
                               target_backend="zarr" if is_zarr_group(destination.root) else "hdf5")
                    writer = FrameSubset(scratch, target, chunk, widths)
                    write_subset(source.root, destination.root, subset, chunk_rows=chunk, console=console,
                                 frame_writer=writer.frame, color_writer=writer.colors)
                result = destination.root[frame]
                for name, output_name in plan.incoming:
                    if output_name in result:
                        del result[output_name]
                    spools[name].write(result, output_name, order, chunk=chunk)
                    if name in used and not used[name].all():
                        # Categories only unused table rows have, which a
                        # pandas merge written by anndata would not keep.
                        drop_unused(result, output_name, used[name], written.source_rows,
                                    block_rows=max(1, TABLE_BLOCK_BYTES // 8))
                set_column_order(result, plan.columns)
    if counts.matched == 0:
        console.print("[yellow]Warning:[/] No source rows matched; all incoming values are missing.")
    console.print(f"Merged into {literal(frame)}: {counts.matched:,} matched source rows, "
                  f"{counts.unmatched:,} unmatched source rows, {counts.unused:,} unused table rows → {literal(str(target))}")
    return target
