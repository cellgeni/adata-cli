"""Attach CSV metadata in a single staged join/subset transaction."""

from __future__ import annotations

import warnings
from contextlib import ExitStack
from pathlib import Path
from typing import Optional, Sequence

from rich.console import Console

from adata.core.join import plan_join, source_keys
from adata.core.keys import SORT_BYTES, DuplicateKey, left_mapping, record_spool, sorted_records
from adata.core.merge import COLUMN_BYTES, column_spool
from adata.core.set_index import copy_for_index
from adata.core.inner import FrameSubset, check_frames, disk_rows, inner_mapping, matched_rows, raw_selection
from adata.core.subset import check_subsettable, plan_subset, write_subset
from adata.elements import spec
from adata.elements.write import set_column_order
from adata.formats.merge import feed_columns, scan_merge
from adata.formats.table import create_columns
from adata.formats.validate import _is_mudata, check_layout, check_target
from adata.storage import copy_attrs, detect_backend, is_group, is_zarr_group, open_store
from adata.util.markup import literal
from adata.util.path import output_target
from adata.util.staging import check_free_space, disk_size, scratch_file, staged_outputs


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        warnings.warn(f"Could not remove merge template scratch {path}: {error}", stacklevel=2)


def merge_dataframe(file: Path, frame: str, input_file: Path, output: Optional[Path], inplace: bool,
                    console: Console, *, on: Optional[Sequence[str]] = None,
                    index_columns: Optional[Sequence[str]] = None, how: str = "left",
                    suffix: Optional[str] = None, replace: bool = False,
                    categorical: Sequence[str] = (), auto_categorical: bool = True,
                    chunk: int = 4096, space_check: bool = True) -> Path:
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
    for option, names in (("--on", on), ("--index-column", index_columns)):
        if names is not None and (not names or len(set(names)) != len(names)):
            raise ValueError(f"{option} needs at least one distinct key column.")
    with staged_outputs([target]) as (temp,):
        check_free_space(target, lambda: 3 * disk_size(file) + 4 * disk_size(input_file), check=space_check)
        with open_store(file, "r") as source, ExitStack() as scratch:
            check_layout(source.root, frame)
            widths = None
            if how == "inner":
                if _is_mudata(source.root) or str(spec.encoding_type(source.root)).lower() == "mudata":
                    raise ValueError("--how inner does not support MuData axes.")
                # Every refusal the store alone decides comes before the
                # table is scanned, sorted and joined.
                check_subsettable(source.root)
                widths = check_frames(source.root, frame, portable=detect_backend(target) == "zarr", chunk=chunk)
            plan = None

            def validate(incoming, table_keys):
                nonlocal plan
                plan = plan_join(source.root, frame, incoming, on=on, suffix=suffix, replace=replace,
                                 portable=detect_backend(target) == "zarr")
                if len(plan.keys) != len(table_keys):
                    raise ValueError("--on and --index-column must name the same number of key columns.")

            raw = scratch.enter_context(record_spool(target, budget=SORT_BYTES))
            table = scan_merge(input_file, frame, keys=index_columns, categorical=categorical,
                               auto_categorical=auto_categorical, records=raw, validate=validate, console=console)
            right = scratch.enter_context(sorted_records(raw.read(), target, budget=SORT_BYTES))
            left = scratch.enter_context(sorted_records(source_keys(source.root, plan, chunk=chunk), target, budget=SORT_BYTES))
            try:
                mapping = scratch.enter_context(left_mapping(left, right, target, source_rows=plan.rows, budget=SORT_BYTES))
            except DuplicateKey as error:
                raise ValueError(f"Duplicate table key in {input_file.name!r} at data rows {error.first_row + 1:,} and {error.second_row + 1:,}.") from error
            subset = None
            values_mapping = mapping
            if how == "inner":
                if mapping.counts.matched == 0:
                    raise ValueError("No source rows matched; --how inner would produce an empty selection. Nothing was written.")
                selection = scratch.enter_context(disk_rows(matched_rows(mapping), target))
                raw = None
                if frame == "var" and "raw" in source.root and is_group(source.root["raw"]) and "var" in source.root["raw"]:
                    raw = scratch.enter_context(raw_selection(source.root, selection, target, chunk=chunk,
                                                              console=console))
                subset = plan_subset(source.root, selection if frame == "obs" else None,
                                     selection if frame == "var" else None, raw_var_idx=raw)
                values_mapping = scratch.enter_context(inner_mapping(mapping, target))
            scan = table.table.scan
            # The scan measures uncompressed text. Include spools, references,
            # both generations of sort runs and worst matched-row expansion
            # before opening either writable HDF5 store.
            needed = (left.size + right.size) * 4 + mapping.records.size * 4
            needed += 96 * scan.n_rows * len(scan.columns) + sum(4 * c.chars for c in scan.columns)
            needed += 4 * plan.rows * table.row_bytes
            check_free_space(target, lambda: 2 * disk_size(file) + needed, check=space_check)
            template_path = scratch_file(target)
            scratch.callback(_remove, template_path)
            templates = scratch.enter_context(open_store(template_path, "w"))
            _, lookups = create_columns(templates.root, scan, scan.n_rows)
            spools = {column.name: scratch.enter_context(column_spool(templates.root[column.name], target, budget=COLUMN_BYTES))
                      for column in scan.columns}
            feed_columns(table, spools, lookups, chunk=chunk)
            with open_store(temp, "w", zarr_format=source.zarr_format) as destination:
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
                    spools[name].write(result, output_name, values_mapping, chunk=chunk)
                set_column_order(result, plan.columns)
    counts = mapping.counts
    if counts.matched == 0:
        console.print("[yellow]Warning:[/] No source rows matched; all incoming values are missing.")
    console.print(f"Merged into {literal(frame)}: {counts.matched:,} matched source rows, "
                  f"{counts.unmatched:,} unmatched source rows, {counts.unused:,} unused table rows → {literal(str(target))}")
    return target
