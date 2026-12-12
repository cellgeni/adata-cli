"""The `convert` command: rewrite a store in another format.

What the input's layout and the options can show is refused while building
the plan, before an output exists; what only the data shows, such as an
index out of range, stops the copy. Either way the outputs are written beside
their destination and moved into place only once complete. A conversion that
fails therefore leaves nothing behind, and never a half-written store that
the next command would read as a whole one.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
from rich.console import Console

from adata.conversion import (
    ConversionPlan,
    Options,
    check_options,
    converter_for,
    detect_format,
    output_format,
)
from adata.conversion import sample
from adata.core.frame import sample_identity
from adata.storage import check_hdf5_inputs, open_store
from adata.util.markup import literal
from adata.util.path import check_not_input, check_output, is_zarr_path
from adata.util.staging import check_free_space, disk_size, staged_outputs

#: Printed for a plain HDF5 input's dataset named with --key, which until
#: 1.0.0 keeps its old meaning when no sample operation is asked for.
LEGACY_KEY_WARNING = (
    "--key naming an HDF5 dataset is deprecated and will be removed in 1.0.0; "
    "use --dataset-key instead. --key now names a sample for --index-unique "
    "and --label."
)

#: What a Matrix Market folder written by `--to 10x-mtx` holds. A folder
#: holding anything else is not replaced, even with --overwrite.
MTX_FILES = frozenset(
    f"{name}{ext}"
    for name in ("matrix.mtx", "barcodes.tsv", "features.tsv", "genes.tsv")
    for ext in ("", ".gz")
)


def convert_store(
    file: Path,
    output: Path,
    console: Console,
    *,
    src_format: Optional[str] = None,
    dst_format: Optional[str] = None,
    options: Options = Options(),
    space_check: bool = True,
) -> List[Path]:
    """Convert `file` into `output`; return the paths written."""
    file, output = Path(file), Path(output)
    if str(output) == "-":
        raise ValueError(
            "convert writes a store, which cannot go to stdout; give a path "
            "with -o."
        )
    if options.zarr_format not in (None, 2, 3):
        raise ValueError("--zarr-format must be 2 or 3.")

    # Every input is checked as one: CellBender's --raw is read as much as
    # the source. The HDF5 guard comes before the format is told, since a
    # sniffer opening a file to look at its groups follows its external
    # links (one to a FIFO hung the run).
    inputs = [file] + ([Path(options.raw)] if options.raw is not None else [])
    for source in inputs:
        check_hdf5_inputs(source)

    src_format = src_format or detect_format(file)
    dst_format = output_format(output, dst_format)
    legacy_key = (src_format == "hdf5" and options.key is not None
                  and options.dataset_key is None and options.index_unique is None
                  and options.label is None)
    if legacy_key:
        # Before 0.18, --key selected a plain HDF5 dataset. A sample key
        # requires a naming operation, so that old spelling is unambiguous
        # when neither --index-unique nor --label was requested. `given`
        # keeps --key, so the importer's refusals name the flag typed. The
        # warning comes first: a refusal while planning must not hide it.
        options = dataclasses.replace(options, key=None, dataset_key=options.key)
        console.print(f"[yellow]Warning:[/] {literal(LEGACY_KEY_WARNING)}")
    converter = converter_for(src_format, dst_format)
    check_options(converter, options, src_format, dst_format)

    plan = converter.plan(file, output, src_format, dst_format, options)
    if sample.requested(options):
        sample.check_schema(converter, plan, options)
    for out in plan.outputs:
        # Writing a Zarr store over its own source empties it before a
        # single element has been read; and --overwrite replaces a store,
        # never a folder of other files that -o named by mistake.
        if dst_format != "10x-mtx":
            check_output(out, inputs)
        else:
            check_not_input(out, inputs)
            if out.exists() and not out.is_dir():
                raise ValueError(
                    f"'{out}' is a file: an MTX output is a folder. Name a new "
                    "folder to write."
                )
            if out.is_dir() and any(p.name not in MTX_FILES for p in out.iterdir()):
                raise ValueError(
                    f"'{out}' holds files other than a Matrix Market folder's: "
                    "refusing to replace it. Name a new folder to write."
                )
        if out.exists() and not options.overwrite:
            raise FileExistsError(
                f"'{out}' already exists. Pass --overwrite to replace it."
            )
    # A full disk part way through an HDF5 copy can abort inside the
    # library, past any cleanup. An MTX folder is text, which fails as an
    # ordinary error.
    if plan.outputs and dst_format != "10x-mtx":
        check_free_space(
            plan.outputs[0], lambda: _source_bytes(file, plan, options.raw),
            check=space_check,
        )

    console.print(f"[cyan]Converting[/] {literal(str(file))}: {literal(plan.summary)}")
    for warning in plan.warnings:
        console.print(f"[yellow]Warning:[/] {literal(warning)}")

    with staged_outputs(plan.outputs) as staged:
        converter.write(plan, staged, console)
        if sample.requested(options):
            for path in staged:
                with open_store(path, "r+") as store:
                    sample_identity(store.root, key=options.key, delimiter=options.index_unique,
                                    label=options.label, keep=options.keep_obs_names,
                                    compression=options.compression)

    for out in plan.outputs:
        console.print(f"[green]Wrote[/] {literal(str(out))}")
    return plan.outputs


def _source_bytes(file: Path, plan: ConversionPlan, raw: Optional[Path] = None) -> int:
    """About as much as the outputs will hold: what the conversion reads.

    A Zarr store is measured whole, a file that is a link counted as the
    file it points at: datalad, git-annex and DVC keep every file of a
    store as one. A folder of outputs (Space Ranger's outs/, a Xenium
    bundle, an MTX or Parse folder) also holds images, BAMs and matrices
    the conversion never reads, so only the files its plan names are
    measured: the matrix and the tables beside it, which `write` reads. So
    are they beside a file source, a Visium or Xenium matrix named on its
    own. A converter that unpacks files beside the output while it writes
    (Xenium's analysis.tar.gz) counts them as `unpacked_bytes` in its plan's
    detail. CellBender's --raw is left out: the output takes only the
    cells' rows of a matrix of every droplet.
    """
    if is_zarr_path(file):
        return _bytes_through_links(file)
    named = _named_files(plan.detail) + ([file] if file.is_file() else [])
    left_out = {os.path.realpath(raw)} if raw is not None else set()
    counted: Set[str] = set()
    total = 0
    for path in named:
        real = os.path.realpath(path)
        if real not in counted and real not in left_out:
            counted.add(real)
            total += disk_size(path)
    return total + int(getattr(plan.detail, "unpacked_bytes", 0) or 0)


def _bytes_through_links(store: Path) -> int:
    """The bytes a store's files hold, a link counted as what it points at
    (and a link to a folder not gone into)."""
    total = 0
    for folder, _, names in os.walk(store):
        for name in names:
            try:
                total += os.stat(os.path.join(folder, name)).st_size
            except OSError:  # a link to nothing
                pass
    return total


def _named_files(detail: Any) -> List[Path]:
    """Every existing file a plan's detail names, once each.

    Converters keep what `write` reads as paths, in dataclasses, lists,
    tuples and dicts; nothing else in a plan (arrays, h5py objects) is
    looked into, nor a list or dict whose first item is text or a number,
    such as the text importer's millions of row names.
    """
    found: Dict[str, Path] = {}
    seen: Set[int] = set()
    pending: List[Any] = [detail]
    while pending:
        item = pending.pop()
        if isinstance(item, Path):
            if item.is_file():
                found.setdefault(os.path.realpath(item), item)
            continue
        if id(item) in seen:
            continue
        seen.add(id(item))
        if dataclasses.is_dataclass(item) and not isinstance(item, type):
            pending.extend(getattr(item, f.name) for f in dataclasses.fields(item))
        elif isinstance(item, Mapping):
            if _may_name_files(next(iter(item.values()), None)):
                pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            if item and _may_name_files(item[0]):
                pending.extend(item)
    return list(found.values())


def _may_name_files(item: Any) -> bool:
    """Could a container whose first item is `item` hold a path?"""
    return not isinstance(item, (str, bytes, int, float, np.generic, type(None)))
