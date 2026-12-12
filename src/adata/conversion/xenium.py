"""Xenium Onboard Analysis output: counts, cells, and Xenium's own analysis.

A Xenium output bundle holds the cells x features matrix
(`cell_feature_matrix.h5`, a 10x matrix), a table of the cells
(`cells.csv.gz`: centroid, counts per kind of probe, cell and nucleus area),
and, in `analysis/`, the clustering, UMAP and PCA Xenium Explorer shows. It
is recognised by `experiment.xenium`.

The AnnData produced:

* obs: the cell table's columns, typed as pandas reads them, indexed by
  `cell_id` (the matrix's barcodes); `graphclust`, Xenium's graph-based
  clusters, as a categorical;
* `obsm["spatial"]`: each cell's centroid, `[x, y]` in microns, as
  spatialdata-io places it; `obsm["X_umap"]` and `obsm["X_pca"]` from
  `analysis/`.

Xenium ships `analysis/` packed as `analysis.tar.gz`; the three tables used
are read from it when it has not been unpacked. Planning only lists the
archive: the tables are unpacked beside the output once every check has
passed, while the output is written, and removed when the write ends,
whether it succeeds or not.

The cell table can hold a million rows. It is matched to the matrix's
barcodes while it is scanned, and Xenium writes both in the same order, so
it is then written straight through; a table in another order goes through
`core.scatter`. Boundaries, transcripts and morphology images are not read.
"""

from __future__ import annotations

import shutil
import tarfile
import tempfile
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import h5py
import numpy as np
from rich.console import Console

from adata.conversion import tenx
from adata.core.frame import FrameSchema
from adata.conversion.base import ConversionPlan, Converter, Options
from adata.conversion.features import STRING_STEP, Target, describe_import, write_obs_index, write_var
from adata.conversion.spatial import (
    ANALYSIS_CLUSTERS,
    ANALYSIS_PROJECTIONS,
    Analysis,
    Sink,
    Table,
    analysis_paths,
    check_analysis,
    numbers,
    require_numeric,
    scan_analysis,
    scan_joined,
    table_blocks,
    used_codes,
    write_analysis,
    write_rows,
)
from adata.core.subset import fan_out_sparse_matrix
from adata.elements import spec
from adata.elements.read import decode_str_array
from adata.elements.write import ensure_anndata_skeleton, set_column_order
from adata.formats.table import column_values, create_columns, drop_unused
from adata.storage import create_dataset, is_zarr_path, open_store
from adata.util.markup import literal

_CENTROIDS = ("x_centroid", "y_centroid")
_CELL_TABLES = ("cells.csv.gz", "cells.csv")


def sniff(path: Path) -> bool:
    """A Xenium output bundle: `experiment.xenium` beside the cell matrix."""
    path = Path(path)
    return (
        path.is_dir()
        and not is_zarr_path(path)
        and (path / "experiment.xenium").is_file()
        and ((path / "cell_feature_matrix.h5").is_file() or (path / "cell_feature_matrix").is_dir())
    )


@dataclass
class _Plan:
    matrix: Any
    matrix_path: Path
    targets: List[Target]
    cells: Table
    analysis: Analysis = field(default_factory=Analysis)
    zarr_format: Optional[int] = None
    #: analysis.tar.gz, when the bundle has no analysis/ folder: the tables
    #: in it are unpacked and read while writing, not while planning.
    archive: Optional[Path] = None
    #: What those tables take on disk once unpacked, which the free-space
    #: check counts (`commands.convert`).
    unpacked_bytes: int = 0
    #: What the analysis holds ("clusters", "X_umap", ...), as planning
    #: found it: reading analysis.tar.gz again means decompressing it whole.
    found: List[str] = field(default_factory=list)


def _bundle(source: Path) -> Path:
    if source.is_file() and source.name != "cell_feature_matrix.h5":
        raise ValueError(
            f"--from xenium reads a bundle: give its folder, or its "
            f"cell_feature_matrix.h5, not {source.name}."
        )
    bundle = source.parent if source.is_file() else source
    if not (bundle / "cell_feature_matrix.h5").is_file():
        if (bundle / "cell_feature_matrix").is_dir():
            raise ValueError(
                f"{bundle} has the cell matrix as a Matrix Market folder only, not "
                "cell_feature_matrix.h5, which this reads. Convert "
                "cell_feature_matrix/ with --from 10x-mtx, without the cell table."
            )
        raise ValueError(f"{bundle} has no cell_feature_matrix.h5.")
    return bundle


#: Where each table this reads is in analysis.tar.gz, by the path it
#: would have under analysis/.
_PACKED = {str(Path("analysis") / p): p for p in analysis_paths()}


def _packed_tables(archive: Path) -> Dict[Path, int]:
    """The analysis tables analysis.tar.gz holds, by their path under
    analysis/, with the bytes each takes unpacked. Only the archive's
    headers are read; nothing is written."""
    tables: Dict[Path, int] = {}
    with tarfile.open(archive, "r:*") as tar:
        for member in tar:
            relative = _PACKED.get(member.name.lstrip("./"))
            if relative is not None and member.isfile():
                tables[relative] = tables.get(relative, 0) + member.size
    return tables


def _packed_found(tables: Dict[Path, int]) -> List[str]:
    """What `Analysis.found` will say of the tables an archive holds."""
    found = ["clusters"] if any(p in tables for p in ANALYSIS_CLUSTERS) else []
    return found + [
        key for key, paths in ANALYSIS_PROJECTIONS.items()
        if any(p in tables for p in paths)
    ]


@contextmanager
def _unpacked(archive: Path, beside: Path) -> Iterator[Path]:
    """The analysis tables this reads, out of Xenium's analysis.tar.gz, in
    a folder that is gone when the block ends, however it ends.

    Only those members, each copied to a path built here rather than the
    one the archive names, so the archive cannot write anywhere else. Into
    a folder beside the output rather than the system's temporary one,
    which on a cluster node is often too small for a large run's PCA. Made
    while writing, inside staging, once every check has passed: a refusal
    unpacks nothing. Removed here rather than by a finalizer, which a
    failed run, ended by `os._exit`, never runs.
    """
    try:
        holder = Path(tempfile.mkdtemp(prefix=".adata-xenium-", dir=beside))
    except OSError as exc:
        raise ValueError(f"Cannot unpack {archive.name} in {beside}: {exc.strerror or exc}.") from None
    try:
        with tarfile.open(archive, "r:*") as tar:
            for member in tar:
                relative = _PACKED.get(member.name.lstrip("./"))
                if relative is None or not member.isfile():
                    continue
                target = holder / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, open(target, "wb") as out:
                    shutil.copyfileobj(source, out)
        yield holder
    finally:
        shutil.rmtree(holder, ignore_errors=True)


class XeniumImport(Converter):
    options = tenx.TenxImport.options

    def plan(
        self,
        source: Path,
        output: Path,
        src_format: str,
        dst_format: str,
        options: Options,
    ) -> ConversionPlan:
        source = Path(source)
        bundle = _bundle(source)
        matrix_path = bundle / "cell_feature_matrix.h5"
        cell_file = next((bundle / n for n in _CELL_TABLES if (bundle / n).is_file()), None)
        if cell_file is None:
            parquet = " It has cells.parquet only, which is not read yet." if (
                bundle / "cells.parquet"
            ).is_file() else ""
            raise ValueError(f"{bundle} has no cells.csv.gz.{parquet}")

        analysis = bundle / "analysis"
        archive: Optional[Path] = None
        packed: Dict[Path, int] = {}
        if not analysis.is_dir() and (bundle / "analysis.tar.gz").is_file():
            archive = bundle / "analysis.tar.gz"
            packed = _packed_tables(archive)
        warnings: List[str] = []
        with h5py.File(matrix_path, "r") as handle:
            if not tenx.sniff(matrix_path):
                raise ValueError(f"{matrix_path.name} is not a 10x HDF5 matrix.")
            matrix, outputs, targets, warnings = tenx.plan_matrix_import(handle, output, options)
            barcodes = handle[matrix.group]["barcodes"]
            cells = scan_joined(cell_file, "cell_id", barcodes)
            tables = scan_analysis(analysis, barcodes)

        require_numeric(cells.scan, _CENTROIDS)
        cells.join.check(cell_file.name)
        if cells.join.n_extra:
            warnings.append(
                f"{cells.join.n_extra:,} cells of {cell_file.name} are not in the "
                "matrix; they are left out."
            )
        check_analysis(tables, warnings)
        found = tables.found() if archive is None else _packed_found(packed)
        if archive is not None and not packed:
            warnings.append(
                "analysis.tar.gz holds none of the clustering, UMAP or PCA tables "
                "this reads (analysis/clustering/gene_expression_graphclust, ...)."
            )
        elif archive is None and not analysis.is_dir():
            warnings.append("No analysis/ or analysis.tar.gz: no clusters, UMAP or PCA to bring in.")

        described = describe_import(matrix.n_barcodes, matrix.n_features, matrix.feature_types, targets)
        return ConversionPlan(
            source=source,
            src_format=src_format,
            dst_format=dst_format,
            outputs=outputs,
            summary=(
                f"Xenium → {dst_format}, {described}, cells from {cell_file.name}"
                + (f", analysis: {', '.join(found)}" if found else "")
            ),
            warnings=warnings,
            detail=_Plan(
                matrix=matrix,
                matrix_path=matrix_path,
                targets=targets,
                cells=cells,
                analysis=tables,
                zarr_format=(options.zarr_format or 3) if dst_format == "zarr" else None,
                archive=archive if packed else None,
                unpacked_bytes=sum(packed.values()),
                found=list(found),
            ),
        )

    def obs_schemas(self, plan: ConversionPlan) -> Sequence[FrameSchema]:
        detail = plan.detail
        columns = [c.name for c in detail.cells.scan.columns if c.name not in _CENTROIDS]
        if detail.analysis.clusters is not None or (detail.archive is not None and "clusters" in detail.found):
            columns.append("graphclust")
        return [FrameSchema(columns=columns) for _ in plan.outputs]

    def write(self, plan: ConversionPlan, staged: Sequence[Path], console: Console) -> None:
        detail: _Plan = plan.detail
        matrix = detail.matrix

        with h5py.File(detail.matrix_path, "r") as handle, ExitStack() as stack:
            group = handle[matrix.group]
            analysis = detail.analysis
            if detail.archive is not None:
                # Beside the staged outputs, whose folder staging has made.
                folder = stack.enter_context(_unpacked(detail.archive, Path(staged[0]).parent))
                analysis = scan_analysis(folder, group["barcodes"])
                notes: List[str] = []
                check_analysis(analysis, notes)
                for note in notes:
                    console.print(f"[yellow]Warning:[/] {literal(note)}")
            roots = [
                stack.enter_context(open_store(path, "w", zarr_format=detail.zarr_format)).root
                for path in staged
            ]
            for root, target in zip(roots, detail.targets):
                with console.status("[cyan]Writing obs, var and the cell table...[/]"):
                    obs = _write_obs_index(root, group)
                    ensure_anndata_skeleton(root)
                    columns = _write_cells(root, obs, detail.cells)
                    columns += write_analysis(root, obs, analysis)
                    set_column_order(obs, columns)
                    write_var(root, target)
                    tenx._write_uns(root, matrix)

            with console.status("[cyan]Copying X...[/]"):
                fan_out_sparse_matrix(
                    tenx._AsCsr(group, (matrix.n_barcodes, matrix.n_features)),
                    "X",
                    [(root, None, target.keep) for root, target in zip(roots, detail.targets)],
                )


def _write_obs_index(root: Any, group: h5py.Group) -> Any:
    barcodes = group["barcodes"]
    return write_obs_index(
        root, barcodes.shape[0],
        ([str(v) for v in decode_str_array(block)] for _, block in tenx.barcode_blocks(barcodes)),
    )


def _write_cells(root: Any, obs: Any, table: Table) -> List[str]:
    """The cell table's columns into obs, its centroids into `obsm["spatial"]`."""
    scan, join = table.scan, table.join
    n = join.n_out
    columns, lookups = create_columns(obs, scan, n, exclude=_CENTROIDS)
    spatial = create_dataset(root["obsm"], "spatial", shape=(n, 2), dtype=np.float64)
    spec.set_encoding(spatial, spec.ARRAY)

    by_name = {c.name: c for c in scan.columns}
    sinks = [
        Sink(
            dest,
            lambda block, column=by_name[name]: column_values(
                scan, column, block[column.name], lookups.get(column.name, {})
            ),
        )
        for name, dest in columns.items()
    ]
    sinks.append(Sink(spatial, lambda block: numbers(scan, _CENTROIDS, block)))
    write_rows(table_blocks(scan), join, sinks, root)

    if join.n_extra:
        # Categories only the left-out cells used go, as anndata's
        # subsetting drops them.
        for name in lookups:
            used = used_codes(columns[name], len(lookups[name]), n)
            if not used.all():
                drop_unused(obs, name, used, n, block_rows=STRING_STEP)
    return list(columns)
