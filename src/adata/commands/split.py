"""`split` -- write one store per distinct value of an annotation column.

Requested in issue #2, modelled on cellgeni/scraft's `split_h5ad` but
streaming: the source is never loaded into memory, only the column being split
on is read, and each output is produced by the same subset machinery used by
`adata subset`, fanned out so every matrix is read once for all groups.

Every output is written beside its destination and renamed into place only
once all of them are complete, so a split that fails leaves no partial stores
(and existing outputs as they were). The manifest is written last, so it
exists only when everything it lists does.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from rich.console import Console

from adata.core.select import group_indices
from adata.core.subset import check_subsettable, estimated_size, split_h5ad
from adata.storage import detect_backend, open_store
from adata.util.markup import literal
from adata.util.names import unique_names
from adata.util.path import check_output
from adata.util.staging import check_free_space, staged_outputs


def split_store(
    file: Path,
    column: str,
    output_dir: Path,
    console: Console,
    axis: str = "obs",
    suffix: Optional[str] = None,
    dry_run: bool = False,
    manifest: bool = True,
    min_size: int = 1,
    chunk_rows: int = 1024,
    zarr_format: Optional[int] = None,
    space_check: bool = True,
) -> List[Tuple[Optional[str], Path, int]]:
    """Split `file` into one store per distinct value of `column`.

    Returns ``(label, path, n_rows)`` for each group written, with None for
    the rows whose value is missing: they get a store of their own, `NA`,
    apart from any rows labelled "". Groups smaller than `min_size` are
    skipped with a warning rather than producing tiny stores nobody asked
    for; a `min_size` that skips every group is refused, before anything
    is written.

    `zarr_format` overrides the Zarr version of the outputs; without it they
    follow the source store's.
    """
    if axis not in ("obs", "var"):
        raise ValueError("--axis must be 'obs' or 'var'.")
    if chunk_rows < 1:
        raise ValueError("--chunk must be at least 1.")

    if suffix is None:
        suffix = ".zarr" if detect_backend(file) == "zarr" else ".h5ad"

    with open_store(file, "r") as store:
        check_subsettable(store.root)
        groups, order = group_indices(store.root, axis, column)
        if zarr_format is None:
            zarr_format = store.zarr_format

    if not groups:
        raise ValueError(f"Column {column!r} produced no groups.")

    # The missing values (None) claim NA before any label that sanitises to
    # it ("" or "NA"), so NA always holds the rows with no value.
    names = unique_names(order)
    console.print(
        f"[cyan]Splitting on {literal(f'{axis}[{column}]')}: "
        f"{len(order)} group{'s' if len(order) != 1 else ''}[/]"
    )

    planned: List[Tuple[Optional[str], Path, int]] = []
    for label in order:
        indices = groups[label]
        out_path = output_dir / f"{names[label]}{suffix}"
        if len(indices) < min_size:
            console.print(
                f"[yellow]Skipping {_shown(label)}: {len(indices)} "
                f"{axis} < --min-size {min_size}[/]"
            )
            continue
        planned.append((label, out_path, len(indices)))

    if not planned:
        # A split that writes nothing is never what was meant. It exited 0,
        # having made the folder and replaced any manifest with one listing
        # nothing (F187).
        largest = max(order, key=lambda label: len(groups[label]))
        raise ValueError(
            f"Every group of {axis}[{column}] is smaller than --min-size "
            f"{min_size}: the largest, {_named(largest)}, has "
            f"{len(groups[largest])} {axis}. Nothing was written; lower "
            "--min-size."
        )

    for label, out_path, count in planned:
        console.print(f"  {_shown(label)} -> {literal(str(out_path))} ({count} {axis})")

    for _, out_path, _ in planned:
        try:
            check_output(out_path, [file])
        except ValueError as error:
            raise ValueError(f"{error} Choose another --output-dir.") from None
    if manifest:
        # Checked with the stores, so it cannot be refused once they exist.
        check_output(_manifest_path(file, output_dir), [file], store=False)

    if dry_run:
        console.print("[yellow]Dry run: nothing written.[/]")
        return planned

    selections = [
        (groups[label], None) if axis == "obs" else (None, groups[label])
        for label, _, _ in planned
    ]
    # Before the folder is made, so a refusal leaves nothing behind.
    check_free_space(
        planned[0][1], lambda: _needed(file, selections), check=space_check
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # One call for every group, so each matrix is read once rather than once
    # per group.
    with staged_outputs([out_path for _, out_path, _ in planned]) as temps:
        split_h5ad(
            file,
            [
                (
                    temp,
                    np.sort(groups[label]) if axis == "obs" else None,
                    np.sort(groups[label]) if axis == "var" else None,
                )
                for (label, _, _), temp in zip(planned, temps)
            ],
            chunk_rows=chunk_rows,
            console=console,
            zarr_format=zarr_format,
        )

    if manifest:
        _write_manifest(file, output_dir, column, planned, console)

    console.print(f"[green]Wrote[/] {len(planned)} stores to {literal(str(output_dir))}")
    return planned


def _shown(label: Optional[str]) -> str:
    """A label as a message prints it, escaped: labels are data, not markup."""
    return "(missing)" if label is None else literal(repr(label))


def _named(label: Optional[str]) -> str:
    """A label as an error names it; `_fail` escapes the whole message."""
    return "(missing)" if label is None else repr(label)


def _needed(file: Path, selections: list) -> float:
    """Bytes the split's stores take on disk, about, for the free-space check."""
    with open_store(file, "r") as store:
        return estimated_size(file, store.root, selections)


def _manifest_path(file: Path, output_dir: Path) -> Path:
    return output_dir / f"{file.stem if file.suffix else file.name}_manifest.csv"


def _write_manifest(
    file: Path,
    output_dir: Path,
    column: str,
    planned: List[Tuple[Optional[str], Path, int]],
    console: Console,
) -> Path:
    """Record what was written, for downstream pipelines to consume.

    A missing value is written as an empty `value`, as is a label that is
    the empty string; their stores (`NA` for the missing values) tell
    them apart.
    """
    source_id = file.stem if file.suffix else file.name
    path = _manifest_path(file, output_dir)
    with staged_outputs([path]) as (temp,):
        with open(temp, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["id", "column", "value", "anndatas", "n"])
            for label, out_path, count in planned:
                value = "" if label is None else label
                writer.writerow([source_id, column, value, str(out_path), count])
    console.print(f"[dim]Manifest written to {literal(str(path))}[/]")
    return path
