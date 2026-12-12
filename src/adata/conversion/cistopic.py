"""pycisTopic's pickles: a `CistopicObject`, or a `CistopicImputedFeatures`.

pycisTopic, the scATAC half of SCENIC+, saves its objects as pickles and
nothing else. They are read here without pycisTopic, through the
allowlisted unpickler in `formats/pickled.py`, which runs nothing from the
file; pandas and scipy, which rebuild their frames and matrices, come with
the `pickle` extra.

A `CistopicObject` becomes:

* X: `fragment_matrix`, regions x cells, as CSR cells x regions, its dtype
  kept; `layers["binary"]`: `binary_matrix`;
* obs and var: `cell_data` and `region_data`, in `cell_names` and
  `region_names` order;
* from the selected topic model: `obsm["X_topic"]` (`cell_topic`, cells x
  topics; `X_topic_harmony` too, when there is one) and `varm["topic_region"]`;
* `obsm["X_<name>"]` and `varm["X_<name>"]`: its cell and region projections;
* `uns["pycistopic"]`: the project, the fragment files, the topic names, and
  the model's tables and parameters.

A `CistopicImputedFeatures` (imputed accessibility, gene activity) becomes X,
cells x features, CSR, or dense with `--dense`.

A pickle cannot be read in part, so the object is held in memory, as it was
when pycisTopic saved it. What is written from it is not copied again: the
fragment matrix, regions x cells CSR, is the same three arrays as a CSC cells
x regions, and is turned into CSR on disk by the streaming transpose. A
dense imputed matrix is written `BLOCK_ENTRIES` at a time, which is also
the dense output's chunk, so neither grows with the number of features; a
sparse one asked for dense goes through that CSR on disk first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from rich.console import Console

from adata.core.frame import FrameSchema
from adata.conversion.base import ConversionPlan, Converter, Options
from adata.conversion.features import STRING_STEP, Target, write_obs_index, write_var
from adata.core.csr_build import CsrAppender, scratch_group
from adata.core.recast import describe, transpose_sparse_streaming
from adata.elements import spec
from adata.elements.write import (
    ensure_anndata_skeleton,
    set_column_order,
    write_dense,
    write_mapping,
    write_scalar,
    set_shape_attr,
    write_sparse,
    write_string_array,
)
from adata.formats import pickled
from adata.storage import COMPRESSIONS, create_dataset, is_zarr_group, open_store, with_compression
from adata.util.markup import literal
from adata.util.names import claim, count_duplicates, make_index_unique, sanitize_label, storable

EXTENSIONS = (".pkl", ".pickle", ".pkl.gz", ".pickle.gz")

#: Attributes of a CistopicObject and of its model that the mapping reads.
OBJECT_ATTRS = frozenset({
    "fragment_matrix", "binary_matrix", "cell_names", "region_names", "cell_data",
    "region_data", "project", "path_to_fragments", "selected_model", "projections",
})
MODEL_TABLES = ("metrics", "coherence", "marg_topic", "topic_ass", "parameters", "topic_qc_metrics")
MODEL_SCALARS = ("n_topic", "n_cells", "n_regions")
MODEL_ATTRS = frozenset({
    *MODEL_TABLES, *MODEL_SCALARS, "cell_topic", "cell_topic_harmony", "region_topic",
    "topic_region",
})

#: Entries of an imputed matrix written at once: a block of cells, every
#: feature of each, or a run of one cell's features when a cell has more.
#: Also the chunk of a dense output. Sparse output from a dense matrix takes
#: about 40 bytes an entry while a block is sorted out, so 40 MiB at most.
BLOCK_ENTRIES = 1 << 20


def require_extra() -> None:
    try:
        import pandas  # noqa: F401
        import scipy.sparse  # noqa: F401
    except ImportError:
        raise ValueError(
            "Reading a pycisTopic pickle needs pandas and scipy, which rebuild its "
            "tables and matrices: pip install 'pyadata-cli[pickle]'."
        ) from None


def _is_frame(value: Any) -> bool:
    import pandas as pd

    return isinstance(value, pd.DataFrame)


@dataclass
class _Import:
    kind: str
    obj: Any
    n_obs: int
    n_var: int
    obs_names: List[str]
    var_names: List[str]
    cell_data: Any = None
    region_data: Any = None
    #: (obsm or varm, key, values): topics and projections.
    arrays: List[Tuple[str, str, np.ndarray]] = field(default_factory=list)
    topics: Optional[List[str]] = None
    projections: Dict[str, str] = field(default_factory=dict)
    dense: bool = False
    compression: Optional[str] = None
    zarr_format: Optional[int] = None


class CistopicImport(Converter):
    options = frozenset({"--compression", "--make-unique", "--dense"})

    def plan(
        self,
        source: Path,
        output: Path,
        src_format: str,
        dst_format: str,
        options: Options,
    ) -> ConversionPlan:
        require_extra()
        backend = "zarr" if dst_format == "zarr" else "hdf5"
        if options.compression is not None and options.compression not in COMPRESSIONS[backend]:
            raise ValueError(
                f"--compression {options.compression} is not available for "
                f"{dst_format}; use one of: {', '.join(COMPRESSIONS[backend])}."
            )
        name = Path(source).name
        try:
            obj = pickled.load(source)
        except pickled.RefusedPickle as exc:
            raise ValueError(f"{name}: {exc}") from None
        except Exception as exc:  # numpy's, scipy's or pandas' own refusal, or a file cut short
            raise ValueError(f"{name} could not be read as a pycisTopic pickle: {exc}") from None
        kind = getattr(obj, "kind", type(obj).__name__)
        warnings: List[str] = []
        if kind == "CistopicObject":
            if options.dense:
                raise ValueError(
                    "--dense applies to an imputed-features pickle; a CistopicObject's "
                    "fragment matrix is sparse."
                )
            detail = _plan_object(obj, name, warnings)
        elif kind == "CistopicImputedFeatures":
            detail = _plan_imputed(obj, name)
        else:
            raise ValueError(
                f"{name} holds a {kind}; convert reads pickles of a CistopicObject "
                "or a CistopicImputedFeatures."
            )
        if options.make_unique:
            detail.var_names = make_index_unique(detail.var_names)
        elif count_duplicates(detail.var_names):
            warnings.append(
                f"{count_duplicates(detail.var_names):,} var names repeat an earlier one. "
                "Pass --make-unique to suffix them as anndata's var_names_make_unique does."
            )
        detail.dense = options.dense
        detail.compression = options.compression or ("gzip" if backend == "hdf5" else None)
        detail.zarr_format = (options.zarr_format or 3) if dst_format == "zarr" else None

        features = "regions" if kind == "CistopicObject" else "features"
        extra = []
        if detail.topics:
            extra.append(f"{len(detail.topics)} topics")
        if detail.projections:
            extra.append(", ".join(detail.projections))
        return ConversionPlan(
            source=source,
            src_format=src_format,
            dst_format=dst_format,
            outputs=[output],
            summary=(
                f"pycisTopic {kind} → {dst_format}, {detail.n_obs:,} cells x "
                f"{detail.n_var:,} {features}" + "".join(f", {e}" for e in extra)
                + (", dense" if options.dense else "")
            ),
            warnings=warnings,
            detail=detail,
        )

    def obs_schemas(self, plan: ConversionPlan) -> Sequence[FrameSchema]:
        from adata.formats.pandas_frame import _column_keys, label_text

        frame = plan.detail.cell_data
        columns = [] if frame is None else _column_keys(
            [label_text(c, "An obs column") for c in frame.columns], [], "obs"
        )
        return [FrameSchema(columns=[c for c in columns if c is not None])]

    def write(
        self, plan: ConversionPlan, staged: Sequence[Path], console: Console
    ) -> None:
        detail: _Import = plan.detail
        warnings: List[str] = []
        with open_store(staged[0], "w", zarr_format=detail.zarr_format) as store:
            root = store.root
            with console.status("[cyan]Writing obs and var...[/]"):
                _write_axis(root, "obs", detail.cell_data, detail.obs_names, warnings)
                _write_axis(root, "var", detail.region_data, detail.var_names, warnings)
                ensure_anndata_skeleton(root)
            with console.status("[cyan]Writing the matrices...[/]"):
                if detail.kind == "CistopicObject":
                    _write_fragments(root, "X", detail.obj.fragment_matrix, detail)
                    binary = getattr(detail.obj, "binary_matrix", None)
                    if _is_sparse(binary) and binary.shape == detail.obj.fragment_matrix.shape:
                        _write_fragments(root["layers"], "binary", binary, detail)
                else:
                    _write_imputed(root, detail)
            for key, label, values in detail.arrays:
                write_dense(root[key], label, values)
            _write_uns(root["uns"], detail, warnings)
        for message in warnings:
            console.print(f"[yellow]Warning:[/] {literal(message)}")


def _is_sparse(value: Any) -> bool:
    import scipy.sparse as sp

    return sp.issparse(value)


#: What a name may be: text, or a number written as text.
_NAMES = (str, bytes, int, float, np.generic, type(None))


def _names(values: Any, what: str, name: str) -> List[str]:
    """Names as text. Each must be text or a number: anything else may
    share its parts with itself many times over (a tuple of the same tuple
    at each level) and spell out as text far longer than it is held."""
    listed = list(values)
    for value in listed:
        if not isinstance(value, _NAMES):
            raise ValueError(f"{name}: its {what} holds a {type(value).__name__}, not a name.")
    return [str(v) for v in listed]


def _count(values: Any, what: str, name: str) -> int:
    """How many names `values` holds, counted without listing them: they
    are compared with the matrix before anything is made of them. Only a
    sequence of names lists as many as it counts: a frame's length is its
    rows, but listing it gives its columns."""
    import pandas as pd

    if isinstance(values, (list, tuple, range, pd.Index, pd.Series)) or (
        isinstance(values, np.ndarray) and values.ndim == 1
    ):
        return len(values)
    raise ValueError(f"{name}: its {what} is a {type(values).__name__}, not a list of names.")


def _check_samples(fragments: Any, name: str) -> None:
    """`path_to_fragments`' samples, as keys a store can hold. A sample
    holding `/`, or empty, is refused rather than renamed: cell_data's
    `sample_id` and every cell name's suffix name it as it is, and a
    renamed key would no longer match them."""
    if not isinstance(fragments, dict):
        return
    seen = set()
    for sample, path in fragments.items():
        key = str(sample)
        if not isinstance(path, (str, bytes)):
            raise ValueError(f"{name}: path_to_fragments gives the sample {key!r} a {type(path).__name__}, not a path.")
        if storable(key) != key:
            raise ValueError(
                f"{name}: path_to_fragments names the sample {key!r}, which an h5ad or Zarr "
                "store cannot hold as a key: '/' separates its paths, and it has no empty names."
            )
        if key in seen:
            raise ValueError(f"{name}: path_to_fragments names the sample {key!r} twice.")
        seen.add(key)


def _ordered(frame: Any, names: List[str], axis: str, what: str, warnings: List[str]) -> Any:
    """`frame` with its rows (or, `axis="columns"`, columns) in `names` order."""
    from adata.formats.pandas_frame import label_text

    labels = [label_text(v, f"A row of {what}" if axis == "index" else f"A column of {what}")
              for v in (frame.index if axis == "index" else frame.columns)]
    if labels == names:
        return frame
    frame = frame.copy()
    if axis == "index":
        frame.index = labels
    else:
        frame.columns = labels
    missing = len(set(names) - set(frame.index if axis == "index" else frame.columns))
    if missing:
        warnings.append(f"{what} lacks {missing:,} of the names; they are missing values.")
    return frame.reindex(index=names) if axis == "index" else frame.reindex(columns=names)


def _plan_object(obj: Any, name: str, warnings: List[str]) -> _Import:
    matrix = getattr(obj, "fragment_matrix", None)
    if not _is_sparse(matrix):
        raise ValueError(f"{name}: its CistopicObject holds no sparse fragment_matrix.")
    n_regions = _count(getattr(obj, "region_names", None), "region_names", name)
    n_cells = _count(getattr(obj, "cell_names", None), "cell_names", name)
    if matrix.shape != (n_regions, n_cells):
        raise ValueError(
            f"{name}: fragment_matrix is {matrix.shape[0]:,} x {matrix.shape[1]:,}, but "
            f"the object names {n_regions:,} regions and {n_cells:,} cells."
        )
    _check_samples(getattr(obj, "path_to_fragments", None), name)
    cells, regions = _names(obj.cell_names, "cell_names", name), _names(obj.region_names, "region_names", name)
    detail = _Import("CistopicObject", obj, len(cells), len(regions), cells, regions)
    if _is_frame(getattr(obj, "cell_data", None)):
        detail.cell_data = _ordered(obj.cell_data, cells, "index", "cell_data", warnings)
    if _is_frame(getattr(obj, "region_data", None)):
        detail.region_data = _ordered(obj.region_data, regions, "index", "region_data", warnings)

    taken = set()
    model = getattr(obj, "selected_model", None)
    if isinstance(model, pickled.PycistopicObject):
        cell_topic = getattr(model, "cell_topic", None)
        if _is_frame(cell_topic):
            detail.topics = _names(cell_topic.index, "model's topics", name)
            frame = _ordered(cell_topic, cells, "columns", "cell_topic", warnings)
            detail.arrays.append(("obsm", claim("X_topic", taken), frame.to_numpy().T))
            harmony = getattr(model, "cell_topic_harmony", None)
            if _is_frame(harmony):
                frame = _ordered(harmony, cells, "columns", "cell_topic_harmony", warnings)
                detail.arrays.append(("obsm", claim("X_topic_harmony", taken), frame.to_numpy().T))
        region_topic = getattr(model, "region_topic", None)
        if not _is_frame(region_topic):
            region_topic = getattr(model, "topic_region", None)
        if _is_frame(region_topic):
            frame = _ordered(region_topic, regions, "index", "topic_region", warnings)
            detail.arrays.append(("varm", "topic_region", frame.to_numpy()))
        extra = sorted(set(vars(model)) - MODEL_ATTRS)
        if extra:
            warnings.append(f"Not read: the model's {', '.join(extra)}.")

    projections = getattr(obj, "projections", None)
    for target, key, labels in (("cell", "obsm", cells), ("region", "varm", regions)):
        found = projections.get(target, {}) if isinstance(projections, dict) else {}
        for label, frame in found.items():
            if not _is_frame(frame):
                continue
            frame = _ordered(frame, labels, "index", f"projection {label}", warnings)
            slot = claim(f"X_{sanitize_label(str(label))}", taken)
            detail.arrays.append((key, slot, frame.to_numpy(dtype=np.float64)))
            detail.projections[slot] = str(label)
    extra = sorted(set(vars(obj)) - OBJECT_ATTRS)
    if extra:
        warnings.append(f"Not read: the CistopicObject's {', '.join(extra)}.")
    return detail


def _plan_imputed(obj: Any, name: str) -> _Import:
    matrix = getattr(obj, "mtx", None)
    n_features = _count(getattr(obj, "feature_names", None), "feature_names", name)
    n_cells = _count(getattr(obj, "cell_names", None), "cell_names", name)
    if matrix is None or tuple(matrix.shape) != (n_features, n_cells):
        shape = "nothing" if matrix is None else f"{matrix.shape[0]:,} x {matrix.shape[1]:,}"
        raise ValueError(
            f"{name}: its matrix is {shape}, but it names {n_features:,} features "
            f"and {n_cells:,} cells."
        )
    features, cells = _names(obj.feature_names, "feature_names", name), _names(obj.cell_names, "cell_names", name)
    if not _is_sparse(matrix):
        if not isinstance(matrix, np.ndarray) or matrix.ndim != 2:
            raise ValueError(f"{name}: its matrix is a {type(matrix).__name__}, not an array.")
        if matrix.dtype.kind not in "biuf":
            raise ValueError(f"{name}: its matrix holds {matrix.dtype} values, not numbers.")
    return _Import("CistopicImputedFeatures", obj, len(cells), len(features), cells, features)


def _write_axis(root: Any, key: str, frame: Any, names: List[str], warnings: List[str]) -> None:
    if frame is not None:
        from adata.formats.pandas_frame import write_frame

        write_frame(root, key, frame, index=names, categorize=True, warnings=warnings, what=key)
        return
    if key == "obs":
        group = write_obs_index(
            root, len(names), (names[lo : lo + STRING_STEP] for lo in range(0, len(names), STRING_STEP))
        )
        set_column_order(group, [])
    else:
        write_var(root, Target(label=None, keep=None, var_names=names, columns={}))


def _write_fragments(parent: Any, name: str, matrix: Any, detail: _Import) -> None:
    """A regions x cells sparse matrix as CSR cells x regions."""
    shape = (detail.n_obs, detail.n_var)
    if matrix.format == "csc":
        # regions x cells CSC is cells x regions CSR already.
        _write_csr(parent, name, matrix, shape, detail)
        return
    if matrix.format != "csr":
        matrix = matrix.tocsr()
    index_dtype = np.dtype(np.int32 if detail.n_var < 2**31 else np.int64)
    with scratch_group(parent, "__cistopic_scratch__") as scratch:
        # The same three arrays, read as a CSC of the transpose: nothing copied.
        write_sparse(scratch, "csc", matrix.data, matrix.indices, matrix.indptr, shape,
                     enc_type=spec.CSC_MATRIX)
        transpose_sparse_streaming(
            describe(scratch["csc"]), parent, name, data_dtype=matrix.dtype,
            index_dtype=index_dtype, compression=detail.compression,
        )


def _write_csr(parent: Any, name: str, matrix: Any, shape: Tuple[int, int], detail: _Import) -> None:
    """A CSR group from the matrix's three arrays, compressed as asked."""
    group = parent.create_group(name)
    spec.set_encoding(group, spec.CSR_MATRIX)
    set_shape_attr(group, shape)
    backend = "zarr" if is_zarr_group(parent) else "hdf5"
    for key in ("data", "indices", "indptr"):
        values = np.asarray(getattr(matrix, key))
        kw: Dict[str, Any] = {}
        if detail.compression is not None and values.size:
            kw = with_compression(
                {"chunks": (min(values.size, 1 << 20),)}, detail.compression,
                shape=values.shape, dtype=values.dtype, backend=backend,
                zarr_format=detail.zarr_format,
            )
        create_dataset(group, key, data=values, **kw)


def _tiles(n_cells: int, n_features: int) -> Tuple[int, int]:
    """Cells and features a block holds, `BLOCK_ENTRIES` at most: whole
    cells when one fits, else a run of one cell's features."""
    budget = max(1, BLOCK_ENTRIES)
    if n_features <= budget:
        return max(1, budget // max(1, n_features)), max(1, n_features)
    return 1, budget


def _blocks(n_cells: int, n_features: int) -> Iterator[Tuple[slice, slice]]:
    """(cells, features) of each block, in row order: a cell is split only
    when it is a block of its own."""
    rows, cols = _tiles(n_cells, n_features)
    for lo in range(0, n_cells, rows):
        for start in range(0, n_features, cols):
            yield slice(lo, min(lo + rows, n_cells)), slice(start, min(start + cols, n_features))


def _dense_target(root: Any, detail: _Import, dtype: np.dtype) -> Any:
    """X, dense, chunked as the blocks it is written in."""
    shape = (detail.n_obs, detail.n_var)
    kw: Dict[str, Any] = {}
    if all(shape):  # no chunk is larger than the array, nor compressed without one
        rows, cols = _tiles(*shape)
        kw = {"chunks": (min(rows, shape[0]), min(cols, shape[1]))}
        if detail.compression is not None:
            kw = with_compression(
                kw, detail.compression, shape=shape, dtype=dtype,
                backend="zarr" if is_zarr_group(root) else "hdf5", zarr_format=detail.zarr_format,
            )
    target = create_dataset(root, "X", shape=shape, dtype=dtype, **kw)
    spec.set_encoding(target, spec.ARRAY)
    return target


def _write_imputed(root: Any, detail: _Import) -> None:
    """The features x cells matrix as cells x features, a block at a time."""
    matrix = detail.obj.mtx
    if _is_sparse(matrix):
        if detail.dense:
            _write_dense_from_sparse(root, matrix, detail)
        else:
            _write_fragments(root, "X", matrix, detail)
        return
    shape = (detail.n_obs, detail.n_var)
    dtype = np.dtype(matrix.dtype.str)
    if detail.dense:
        target = _dense_target(root, detail, dtype)
        for cells, features in _blocks(*shape):
            target[cells, features] = matrix[features, cells].T
        return
    appender = CsrAppender(root, "X", shape=shape, data_dtype=dtype, compression=detail.compression)
    for cells, features in _blocks(*shape):
        block = matrix[features, cells].T
        rows, cols = np.nonzero(block)
        appender.append(rows + cells.start, cols + features.start, block[rows, cols])
    appender.finish()


def _write_dense_from_sparse(root: Any, matrix: Any, detail: _Import) -> None:
    """A sparse features x cells matrix as dense cells x features: as CSR
    first, on disk through the streaming transpose, then a block of cells at
    a time from that, entries repeated at a place summed as scipy sums
    them."""
    dtype = np.dtype(matrix.dtype.str)
    with scratch_group(root, "__cistopic_dense__") as scratch:
        _write_fragments(scratch, "csr", matrix, detail)
        csr = scratch["csr"]
        indptr = np.asarray(csr["indptr"][...], dtype=np.int64)
        target = _dense_target(root, detail, dtype)
        read = None  # the cells whose entries are held: one read for all their runs of features
        for cells, features in _blocks(detail.n_obs, detail.n_var):
            if read != cells:
                read = cells
                start, end = int(indptr[cells.start]), int(indptr[cells.stop])
                cols = np.asarray(csr["indices"][start:end], dtype=np.int64)
                values = np.asarray(csr["data"][start:end])
                rows = np.repeat(np.arange(cells.stop - cells.start), np.diff(indptr[cells.start : cells.stop + 1]))
            block = np.zeros((cells.stop - cells.start, features.stop - features.start), dtype=dtype)
            keep = (cols >= features.start) & (cols < features.stop)
            np.add.at(block, (rows[keep], cols[keep] - features.start), values[keep])
            target[cells, features] = block


def _write_uns(uns: Any, detail: _Import, warnings: List[str]) -> None:
    from adata.formats.pandas_frame import write_frame

    obj = detail.obj
    meta = write_mapping(uns, "pycistopic")
    write_scalar(meta, "kind", detail.kind)
    project = getattr(obj, "project", None)
    if isinstance(project, str):
        write_scalar(meta, "project", project)
    fragments = getattr(obj, "path_to_fragments", None)
    if isinstance(fragments, dict) and fragments:
        group = write_mapping(meta, "path_to_fragments")
        for sample, path in fragments.items():
            write_scalar(group, str(sample), str(path))
    if detail.topics:
        write_string_array(meta, "topics", detail.topics)
    if detail.projections:
        group = write_mapping(meta, "projections")
        for slot, label in detail.projections.items():
            write_scalar(group, slot, label)
    model = getattr(obj, "selected_model", None)
    if isinstance(model, pickled.PycistopicObject):
        group = write_mapping(meta, "model")
        for key in MODEL_TABLES:
            value = getattr(model, key, None)
            if _is_frame(value):
                write_frame(group, key, value, warnings=warnings, what=f"uns/pycistopic/model/{key}")
        for key in MODEL_SCALARS:
            value = getattr(model, key, None)
            if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
                write_scalar(group, key, value)
