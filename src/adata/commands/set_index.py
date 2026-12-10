"""Staged dataframe index changes, validated before the output exists."""

from contextlib import ExitStack
from pathlib import Path
from typing import Optional

from rich.console import Console

from adata.core.keys import duplicates, sorted_records, unique_names
from adata.core.set_index import (
    apply_index, check_alignment, copy_for_index, index_records, plan_index, result_blocks,
)
from adata.storage import detect_backend, open_store
from adata.util.markup import literal
from adata.util.path import output_target
from adata.util.staging import check_free_space, disk_size, staged_outputs


def set_index(file: Path, frame: str, column: str, output: Optional[Path], console: Console,
              *, inplace: bool = False, keep_old: Optional[str] = None, drop_old: bool = False,
              make_unique: bool = False, chunk: int = 4096, space_check: bool = True) -> Path:
    target = output_target(file, output, inplace)
    if chunk < 1:
        raise ValueError("--chunk must be at least 1.")
    with staged_outputs([target]) as (temp,):
        # Sorting can hold both generations of runs as well as the output.
        # The second check uses measured key bytes before any HDF5 write.
        check_free_space(target, lambda: 3 * disk_size(file), check=space_check)
        with open_store(file, "r") as source, ExitStack() as scratch:
            plan = plan_index(source.root, frame, column, keep_old=keep_old,
                              drop_old=drop_old, portable=detect_backend(target) == "zarr")
            keys = scratch.enter_context(sorted_records(index_records(source.root, plan, chunk), target))
            repeated = duplicates(keys)
            if repeated.rows and not make_unique:
                raise ValueError(f"New index has {repeated.rows:,} duplicate label(s); the first is {repeated.first_key.decode('utf-8')!r} at row {repeated.first_row + 1:,}. Use --make-unique to add suffixes.")
            renamed = scratch.enter_context(unique_names(keys, target)) if repeated.rows else None
            blocks = lambda: result_blocks(source.root, plan, chunk, renamed)
            check_alignment(source.root, plan, blocks)
            check_free_space(target, lambda: disk_size(file) + (keys.size + (renamed.size if renamed else 0)) * (2 + len(plan.aligned)), check=space_check)
            with open_store(temp, "w", zarr_format=source.zarr_format) as destination:
                copy_for_index(source.root, destination.root, (plan.path, *plan.aligned))
                apply_index(destination.root, plan, blocks, rewrite=renamed is not None)
    console.print(f"Set {literal(frame)} index to {literal(column)} → {literal(str(target))}")
    return target
