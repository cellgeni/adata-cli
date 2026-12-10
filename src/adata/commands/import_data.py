"""Import command helpers for creating/replacing objects in h5ad/zarr stores.

An import never edits a store in place. The source is copied beside its
destination (the source itself with --inplace, or -o), the element is
written into the copy, and the copy is moved into place only once that has
succeeded: an import that is refused or fails part way leaves the source and
any existing output as they were.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, List, Optional, Tuple, Union

import h5py
import numpy as np
from rich.console import Console

from adata.formats.array import IMPORT_CHUNK_ELEMENTS, import_npy
from adata.formats.dataframe import ScannedTable, scan_dataframe, write_dataframe
from adata.formats.image import image_shape, image_target, import_image
from adata.formats.json_data import PlannedJson, plan_json, write_json
from adata.formats.mtx import check_rows, read_header
from adata.formats.sparse import import_mtx, store_axes
from adata.formats.validate import check_layout, check_target, validate_dimensions
from adata.storage import (
    check_hdf5_inputs,
    check_zarr_contents,
    copy_path,
    copy_store_contents,
    detect_backend,
    name_refused_codec,
    open_store,
)
from adata.util.markup import literal
from adata.util.path import output_target
from adata.util.staging import check_free_space, disk_size, staged_outputs


EXTENSION_FORMAT = {
    ".csv": "csv",
    ".npy": "npy",
    ".mtx": "mtx",
    ".json": "json",
}


def _copy_source(file: Path, temp: Path, output: Path, inplace: bool) -> Optional[str]:
    """Copy `file` to `temp`, converting it if `output` is the other backend.

    Returns what to say about the copy once the import has succeeded, or
    None for nothing: said straight away, `Copied in.h5ad → out.h5ad`
    stood above the error of an import that then failed, for an output
    that never appeared.
    """
    src_backend = detect_backend(file)
    dst_backend = detect_backend(temp)
    if src_backend == dst_backend:
        copy_path(file, temp)
        if inplace:
            return None
        return f"[dim]Copied {literal(str(file))} → {literal(str(output))}[/]"

    with open_store(file, "r") as src_store, open_store(temp, "w") as dst_store:
        copy_store_contents(src_store.root, dst_store.root)
    return (
        f"[dim]Converted {literal(str(file))} ({src_backend}) → {literal(str(output))} ({dst_backend})[/]"
    )


def _npy_shape(path: Path) -> Optional[Tuple[int, ...]]:
    """A .npy's shape, read as the import maps it, or None to leave a file
    the import refuses (Python objects, a truncated file) to say so there."""
    try:
        return tuple(np.load(path, mmap_mode="r").shape)
    except (OSError, ValueError):
        return None


@contextmanager
def _source_root(file: Path) -> Iterator[Any]:
    """The source as the import will see it in its copy: a Zarr store's
    members as they are on disk, not as a consolidated index (possibly
    stale) lists them, and no warning about the root's attributes.

    The source is not opened through `open_store`, so its checks are made
    here. Any failure to open a Zarr store goes to `name_refused_codec`,
    the helper `open_store` passes zarr's codec errors to, since metadata
    altered to hide a codec off the lists can also keep zarr from finding
    the group: such a store was refused in zarr's own words ("No group
    found") or without the array's name, where the copy, made next, would
    have named it. An HDF5 source goes through `check_hdf5_inputs` first:
    a named pipe, which opening waits on for ever, hung every import, and
    a file reading data from elsewhere was refused only once the copy
    opened it."""
    if detect_backend(file) == "zarr":
        import zarr

        try:
            root = zarr.open_group(str(file), mode="r", use_consolidated=False)
            check_zarr_contents(root, file)
        except Exception as error:
            name_refused_codec(file, error)
            raise
        yield root
        return
    check_hdf5_inputs(file)
    with h5py.File(file, "r") as handle:
        yield handle


def _precheck(
    file: Path,
    obj: str,
    input_file: Path,
    kind: str,
    *,
    index_column: Optional[str] = None,
    categorical: Optional[List[str]] = None,
) -> Union[ScannedTable, PlannedJson, None]:
    """The refusals an import makes of its target and its input, made
    first; returns what was read of the input for the import to write from.

    Against the source, before it is copied: a target the layout forbids,
    or an input of the wrong shape, used to be found only after a copy of
    the whole store, which can take as long, and as much room, as the store
    is large. `kind` is the subcommand: "array", "sparse", "dataframe",
    "dict" or "image". The shape is read as the import reads it: from a
    .npy's, an MTX's or an image's header, and from a CSV's rows. A CSV has
    no header that counts them, so its first pass (`scan_dataframe`, with
    the import's `index_column` and `categorical`) is made here, and
    returned for the write, which makes only its second. A JSON file is
    read and planned whole (`plan_json`), and the plan returned for the
    write; it sets no axis's length. Every kind's target is then judged
    against the source's layout (`check_layout`), JSON's too, and a shape
    against its dimensions. The checks are the import's own, so a refusal
    carries the import's message. The layout is judged once the input's
    header is read, so it can come before a refusal the import makes of
    the input's contents, such as a .npy that holds Python objects.
    """
    checked: Union[ScannedTable, PlannedJson, None] = None
    shape: Optional[Tuple[int, ...]] = None
    header = None
    if kind == "image":
        obj = image_target(obj)
        shape = image_shape(input_file)
    elif kind == "dataframe":
        checked = scan_dataframe(obj, input_file, index_column, categorical=categorical)
        obj, shape = checked.obj, (checked.scan.n_rows,)
    elif kind == "dict":
        checked = plan_json(obj, input_file)
        obj = checked.obj
    else:
        obj = check_target(obj, kind)
        if kind == "sparse":
            header = read_header(input_file)
            shape = (header.n_rows, header.n_cols)
        else:
            shape = _npy_shape(input_file)
    with _source_root(file) as root:
        check_layout(root, obj)
        if shape is not None:
            validate_dimensions(root, obj, shape, Console(quiet=True))
        if header is not None:
            # An MTX's rows size what its import holds: bounded by its
            # entries or the store's axes where no axis checked them (F222).
            check_rows(header, store_axes(root))
    return checked


def import_into(
    file: Path,
    output: Optional[Path],
    inplace: bool,
    write: Callable[[Path, Any], None],
    console: Console,
    *,
    input_file: Optional[Path] = None,
    obj: Optional[str] = None,
    kind: Optional[str] = None,
    index_column: Optional[str] = None,
    categorical: Optional[List[str]] = None,
    space_check: bool = True,
) -> Path:
    """Copy `file`, call `write` on the copy's path, and move it into place.

    The destination is `output`, or with `inplace` the source itself.
    `kind` names the subcommand (see `_precheck`), which has `obj` and the
    input checked against the source before anything is copied;
    `index_column` and `categorical` are a CSV's, as `import dataframe`
    reads it. `write` is called with the copy's path and what the check
    read of the input: a CSV's scan or a JSON file's plan, which the import
    writes from, and None for the other kinds. Returns the path written.
    """
    others = [input_file] if input_file is not None else []
    target = output_target(file, output, inplace, others=others)
    checked = None
    if kind is not None and obj is not None and input_file is not None:
        checked = _precheck(
            file, obj, input_file, kind, index_column=index_column, categorical=categorical
        )
    with staged_outputs([target]) as (temp,):
        check_free_space(
            target,
            lambda: disk_size(file) + (disk_size(input_file) if input_file else 0),
            check=space_check,
        )
        copied = _copy_source(file, temp, target, inplace)
        write(temp, checked)
    if copied:
        console.print(copied)
    return target


def import_object(
    file: Path,
    obj: str,
    input_file: Path,
    output_file: Optional[Path],
    inplace: bool,
    index_column: Optional[str],
    console: Console,
) -> None:
    suffixes = [x.lower() for x in input_file.suffixes]
    # A gzipped matrix is still a matrix: `counts.mtx.gz` imports as `.mtx`.
    ext = suffixes[-2] if len(suffixes) > 1 and suffixes[-1] == ".gz" else input_file.suffix.lower()

    if ext not in EXTENSION_FORMAT:
        raise ValueError(
            f"Unsupported input file extension '{ext}'. "
            f"Supported: {', '.join(sorted(EXTENSION_FORMAT.keys()))}"
        )

    fmt = EXTENSION_FORMAT[ext]

    if index_column and (fmt != "csv" or obj not in ("obs", "var")):
        raise ValueError("--index-column is only valid for CSV import into 'obs' or 'var'.")

    def write(target: Path, checked: Any) -> None:
        if fmt == "csv":
            _import_csv(target, checked, console)
        elif fmt == "npy":
            _import_npy(target, obj, input_file, console)
        elif fmt == "mtx":
            _import_mtx(target, obj, input_file, console)
        elif fmt == "json":
            _import_json(target, checked, console)

    import_into(
        file, output_file, inplace, write, console,
        input_file=input_file, obj=obj,
        kind={"npy": "array", "mtx": "sparse", "csv": "dataframe", "json": "dict"}[fmt],
        index_column=index_column,
    )


def _import_csv(
    file: Path,
    table: ScannedTable,
    console: Console,
    auto_categorical: bool = True,
) -> None:
    """Write a CSV that `_precheck` has already scanned, its second pass."""
    with open_store(file, "a") as store:
        write_dataframe(store.root, table, console, auto_categorical=auto_categorical)


def _import_npy(
    file: Path,
    obj: str,
    input_file: Path,
    console: Console,
    chunk_elements: int = IMPORT_CHUNK_ELEMENTS,
) -> None:
    with open_store(file, "a") as store:
        import_npy(
            store.root, obj=obj, input_file=input_file, console=console,
            chunk_elements=chunk_elements,
        )


def _import_mtx(
    file: Path,
    obj: str,
    input_file: Path,
    console: Console,
) -> None:
    with open_store(file, "a") as store:
        import_mtx(store.root, obj=obj, input_file=input_file, console=console)


def _import_image(
    file: Path,
    obj: str,
    input_file: Path,
    console: Console,
) -> None:
    with open_store(file, "a") as store:
        import_image(store.root, obj=obj, input_file=input_file, console=console)


def _import_json(file: Path, planned: PlannedJson, console: Console) -> None:
    """Write a JSON file that `_precheck` has already read and planned."""
    with open_store(file, "a") as store:
        write_json(store.root, planned, console)
