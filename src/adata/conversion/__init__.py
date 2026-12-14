"""Format conversion: what `adata convert` reads and writes.

AnnData is the hub. Every other format has an importer (to AnnData), an
exporter (from AnnData), or both, and moving between two AnnData backends is
a copy of the store. Nothing converts directly between two other formats:
that would be a converter per pair rather than per format, and going through
an h5ad costs one extra command.

A new format is one `Format` entry in `FORMATS`, with the converters that
read and write it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, FrozenSet, List, Optional

import h5py

from adata.conversion import (
    cellbender, cistopic, hdf5, loom, mtx, mudata, parse, tenx, text, visium, xenium,
)
from adata.formats import pickled
from adata.conversion.anndata_copy import AnnDataCopy
from adata.conversion.base import ConversionPlan, Converter, Format, Options
from adata.conversion import sample
from adata.storage import has_valid_anndata_root_attrs, is_zarr_path

__all__ = [
    "ConversionPlan",
    "Converter",
    "FORMATS",
    "Format",
    "Options",
    "check_options",
    "converter_for",
    "detect_format",
    "output_format",
    "writable_formats",
]


def _sniff_h5ad(path: Path) -> bool:
    """An HDF5 file with an AnnData root, or one structured like it.

    anndata 0.7 wrote no root attributes, so `obs` and `var` groups are taken
    as enough on their own.
    """
    if path.is_dir() or not h5py.is_hdf5(path):
        return False
    # A MuData's root has obs and var too, beside its modalities: only a
    # root that is one (by its attributes or muon's userblock) is turned away.
    if mudata.sniff(path):
        return False
    with h5py.File(path, "r") as handle:
        if has_valid_anndata_root_attrs(handle):
            return True
        return all(
            isinstance(handle.get(key), h5py.Group) for key in ("obs", "var")
        )


def _sniff_zarr(path: Path) -> bool:
    """A Zarr store, unless it is a MuData's."""
    return is_zarr_path(path) and not mudata.sniff(path)


FORMATS: Dict[str, Format] = {
    "h5ad": Format(
        name="h5ad",
        description="AnnData, HDF5 backend",
        extensions=(".h5ad",),
        anndata=True,
        sniff=_sniff_h5ad,
    ),
    "zarr": Format(
        name="zarr",
        description="AnnData, Zarr backend (v2 or v3)",
        extensions=(".zarr",),
        anndata=True,
        sniff=_sniff_zarr,
    ),
    # Its root has obs and var, so it would pass for an h5ad; non-AnnData
    # sniffers run first.
    "mudata": Format(
        name="mudata",
        description="MuData (.h5mu, or a MuData Zarr store): one AnnData per modality",
        extensions=(".h5mu",),
        sniff=mudata.sniff,
        importer=mudata.MudataImport(),
        exporter=mudata.MudataExport(),
    ),
    # Before 10x-h5: a CellBender file is a 10x matrix too, and the first
    # sniffer to match wins. `--from 10x-h5` still reads one as plain 10x.
    "cellbender": Format(
        name="cellbender",
        description="CellBender remove-background output (0.2 and later)",
        extensions=(".h5",),
        sniff=cellbender.sniff,
        importer=cellbender.CellbenderImport(),
    ),
    "10x-h5": Format(
        name="10x-h5",
        description="10x Genomics feature-barcode matrix (Cell Ranger v2 or v3)",
        extensions=(".h5",),
        sniff=tenx.sniff,
        importer=tenx.TenxImport(),
        exporter=tenx.TenxExport(),
    ),
    # Folders, and before 10x-mtx: a Space Ranger outs/ or a Xenium bundle
    # holds its matrix as MEX folders too, which 10x-mtx would take for a
    # Cell Ranger 2 genome layout. A bare .h5 is no folder, so it stays 10x-h5.
    "visium": Format(
        name="visium",
        description="Space Ranger output for standard Visium: matrix, spot positions, images",
        extensions=(),
        sniff=visium.sniff,
        importer=visium.VisiumImport(),
    ),
    "xenium": Format(
        name="xenium",
        description="Xenium output bundle: cell matrix, cell table and centroids, Xenium's analysis",
        extensions=(),
        sniff=xenium.sniff,
        importer=xenium.XeniumImport(),
    ),
    "loom": Format(
        name="loom",
        description="Loom (loompy, velocyto, kallisto|bustools, SCope; spec 2 and 3)",
        extensions=(".loom",),
        sniff=loom.sniff,
        importer=loom.LoomImport(),
        exporter=loom.LoomExport(),
    ),
    # No content sniff: text has no signature, so the extension decides.
    "text": Format(
        name="text",
        description="Delimited text matrix (.csv, .tsv, .txt; gzipped too), as anndata's read_csv reads it",
        extensions=tuple(
            ext + gz for ext in text.EXTENSIONS for gz in ("", ".gz")
        ),
        importer=text.TextImport(),
    ),
    # No content sniff: any HDF5 file would pass one, h5ad files among them.
    # A plain `.h5` is read with `--from hdf5`.
    "hdf5": Format(
        name="hdf5",
        description="One 2-D dataset of a plain HDF5 file, as anndata's read_hdf reads it",
        extensions=hdf5.EXTENSIONS,
        importer=hdf5.Hdf5Import(),
    ),
    # Content sniffed without unpickling: pickletools reads the opcodes only.
    "cistopic": Format(
        name="cistopic",
        description="A pycisTopic pickle: a CistopicObject or CistopicImputedFeatures",
        extensions=cistopic.EXTENSIONS,
        sniff=pickled.sniff,
        importer=cistopic.CistopicImport(),
    ),
    # A folder, so no extension: chosen as output with `--to 10x-mtx`.
    "10x-mtx": Format(
        name="10x-mtx",
        description="10x Genomics / STARsolo Matrix Market folder",
        extensions=(),
        sniff=mtx.sniff,
        importer=mtx.MtxImport(),
        exporter=mtx.MtxExport(),
    ),
    # A folder too; read only.
    "parse": Format(
        name="parse",
        description="Parse Biosciences split-pipe output (a run, sample or DGE folder)",
        extensions=(),
        sniff=parse.sniff,
        importer=parse.ParseImport(),
    ),
}

_ANNDATA_COPY = AnnDataCopy()

#: Flags every conversion accepts, whatever its formats.
COMMON_OPTIONS: FrozenSet[str] = frozenset({"--force", "--overwrite"})


def _names() -> str:
    return ", ".join(FORMATS)


def writable_formats() -> List[str]:
    """The formats `convert` can write: AnnData, and those with an exporter."""
    return [
        name for name, fmt in FORMATS.items()
        if fmt.anndata or fmt.exporter is not None
    ]


def detect_format(path: Path) -> str:
    """Name the format of an existing input: by content, then by extension.

    Content comes first because extensions lie: Cell Ranger, loompy and
    plenty of hand-rolled pipelines all write `.h5`. The AnnData check runs
    last, since its fallback -- `obs` and `var` groups -- is the weakest test.
    Only AnnData falls back to the extension: another format's content check
    is the final word, so a plain HDF5 file named `.h5` is not taken for 10x.
    """
    path = Path(path)
    for fmt in FORMATS.values():
        if not fmt.anndata and fmt.sniff is not None and fmt.sniff(path):
            return fmt.name
    for fmt in FORMATS.values():
        if fmt.anndata and fmt.sniff is not None and fmt.sniff(path):
            return fmt.name
    suffix = path.suffix.lower()
    name = path.name.lower()
    for fmt in FORMATS.values():
        if (fmt.anndata or fmt.sniff is None) and (
            suffix in fmt.extensions
            # A compound extension: `.csv.gz`.
            or any(ext.count(".") > 1 and name.endswith(ext) for ext in fmt.extensions)
        ):
            return fmt.name
    if suffix in (".mtx", ".gz") and path.name.lower().endswith((".mtx", ".mtx.gz")):
        raise ValueError(
            f"'{path.name}' is a single Matrix Market file, which `convert` "
            "does not read on its own: give the folder holding it with its "
            "barcodes and features, or use `adata import sparse`."
        )
    if path.is_file() and h5py.is_hdf5(path):
        raise ValueError(
            f"'{path.name}' is HDF5, but no format this reads: pass --from hdf5 "
            "with --dataset-key to read one of its datasets as X."
        )
    raise ValueError(
        f"Cannot tell what format '{path}' is. Pass --from, one of: {_names()}."
    )


def output_format(path: Path, requested: Optional[str] = None) -> str:
    """The format to write to `path`: `requested`, else from its extension.

    A request that contradicts a known extension is refused rather than
    obeyed, because the extension is what picks the backend: `--to zarr -o
    out.h5ad` would otherwise write HDF5 while claiming to write Zarr.
    """
    path = Path(path)
    if requested is not None and requested not in FORMATS:
        raise ValueError(
            f"Unknown format {requested!r}; use one of: {', '.join(writable_formats())}."
        )
    if requested is not None and requested not in writable_formats():
        raise ValueError(
            f"{requested} can be read but not written; --to takes one of: "
            f"{', '.join(writable_formats())}."
        )

    suffix = path.suffix.lower()
    # Only formats that can be written: `.h5` names CellBender output too,
    # but an `.h5` output is a 10x matrix.
    by_extension = next(
        (
            fmt.name
            for fmt in FORMATS.values()
            if suffix in fmt.extensions and (fmt.anndata or fmt.exporter is not None)
        ),
        None,
    )
    if requested is None:
        if by_extension is None:
            raise ValueError(
                f"Cannot tell the output format from '{path.name}'. "
                f"Use a known extension or pass --to, one of: {', '.join(writable_formats())} "
                "(--to 10x-mtx for a folder)."
            )
        return by_extension

    if by_extension is not None and by_extension != requested:
        extensions = FORMATS[requested].extensions
        raise ValueError(
            f"--to {requested} contradicts the output's extension, which means "
            f"{by_extension}. Name the output "
            + (
                f"with one of: {', '.join(extensions)}."
                if extensions
                else "as a folder, without an extension."
            )
        )
    if (requested == "zarr") != (suffix == ".zarr"):
        raise ValueError(
            "A Zarr output needs a name ending in .zarr, and only a Zarr "
            "output may have one."
        )
    return requested


def converter_for(src_format: str, dst_format: str) -> Converter:
    """The converter for a pair of formats, or a refusal that says why not."""
    for name in (src_format, dst_format):
        if name not in FORMATS:
            raise ValueError(f"Unknown format {name!r}; use one of: {_names()}.")
    src, dst = FORMATS[src_format], FORMATS[dst_format]

    if src.anndata and dst.anndata:
        return _ANNDATA_COPY
    if dst.anndata:
        if src.importer is None:
            raise ValueError(f"{src_format} can be written but not read.")
        return src.importer
    if src.anndata:
        if dst.exporter is None:
            raise ValueError(f"{dst_format} can be read but not written.")
        return dst.exporter
    raise ValueError(
        f"Cannot convert {src_format} to {dst_format} directly; convert it to "
        f".h5ad first, then from that to {dst_format}."
    )


def check_options(
    converter: Converter, options: Options, src_format: str, dst_format: str
) -> None:
    """Refuse a flag the conversion would ignore, rather than ignoring it."""
    accepted = set(COMMON_OPTIONS) | set(converter.options)
    sample.check_options(options, dst_format)
    if dst_format in ("h5ad", "zarr"):
        accepted.update(sample.FLAGS)
    if dst_format == "zarr":
        accepted.add("--zarr-format")
    unused: List[str] = sorted(set(options.given) - accepted)
    if unused:
        raise ValueError(
            f"{', '.join(unused)} {'does' if len(unused) == 1 else 'do'} not "
            f"apply when converting {src_format} to {dst_format}."
        )
