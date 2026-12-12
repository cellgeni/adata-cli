"""Staged dataframe index changes, validated before the output exists."""

from contextlib import ExitStack
from pathlib import Path
from typing import Optional

from rich.console import Console

from adata.core.keys import _key_fields, duplicates, sorted_records, unique_names
from adata.core.set_index import (
    apply_index, check_alignment, copy_for_index, index_records, plan_index, result_blocks,
)
from adata.storage import detect_backend, open_store
from adata.util.markup import literal
from adata.util.path import output_target
from adata.util.staging import check_free_space, disk_size, staged_outputs

#: What a sorted key record holds besides its text: its two lengths and
#: its row. The sort holds two generations of records while it merges.
KEY_RECORD_BYTES = 16 + 8


def key_scratch_floor(rows: int) -> int:
    """The least the key sort takes on disk for `rows` labels: two
    generations of records, before their text, which only the sort can
    measure (`set_index` checks again with it before writing)."""
    return 2 * KEY_RECORD_BYTES * rows


def set_index(file: Path, frame: str, column: str, output: Optional[Path], console: Console,
              *, inplace: bool = False, keep_old: Optional[str] = None, drop_old: bool = False,
              make_unique: bool = False, chunk: int = 4096, space_check: bool = True) -> Path:
    target = output_target(file, output, inplace)
    if chunk < 1:
        raise ValueError("--chunk must be at least 1.")
    with staged_outputs([target]) as (temp,):
        with open_store(file, "r") as source, ExitStack() as scratch:
            # Every refusal the plan can make comes before any estimate: a
            # misspelt column is reported as one, whatever the disk holds.
            plan = plan_index(source.root, frame, column, keep_old=keep_old,
                              drop_old=drop_old, portable=detect_backend(target) == "zarr",
                              chunk=chunk)
            # The output is a copy of the source; the key sort's scratch
            # goes beside it. Key scratch that fills the disk fails as any
            # file write does; HDF5 might not, so its need is measured once
            # sorted, before the output is opened.
            check_free_space(target, lambda: disk_size(file) + key_scratch_floor(plan.rows), check=space_check)
            keys = scratch.enter_context(sorted_records(index_records(source.root, plan, chunk), target))
            repeated = duplicates(keys)
            if repeated.rows and not make_unique:
                raise ValueError(
                    f"New index has {repeated.rows:,} duplicate label(s); the first is "
                    f"{_key_fields(repeated.first_key)[0]!r} at row {repeated.first_row + 1:,}. "
                    "Use --make-unique to add suffixes."
                )
            renamed = scratch.enter_context(unique_names(keys, target)) if repeated.rows else None
            blocks = lambda: result_blocks(source.root, plan, chunk, renamed)
            check_alignment(source.root, plan, blocks)
            # The key scratch is on disk already. The output adds the new
            # names, no more than their records, to the frame and to each
            # aligned frame.
            names = (renamed or keys).size
            check_free_space(target, lambda: disk_size(file) + names * (1 + len(plan.aligned)),
                             check=space_check)
            with open_store(temp, "w", zarr_format=source.zarr_format) as destination:
                copy_for_index(source.root, destination.root, (plan.path, *plan.aligned))
                apply_index(destination.root, plan, blocks, rewrite=renamed is not None)
    console.print(f"Set {literal(frame)} index to {literal(column)} → {literal(str(target))}")
    return target
