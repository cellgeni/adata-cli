"""10x Genomics feature-barcode matrices in HDF5.

Cell Ranger's `filtered_feature_bc_matrix.h5` and `raw_feature_bc_matrix.h5`,
and the same layout from Space Ranger, Xenium and CellBender. Two layouts:

* v3 (Cell Ranger 3 onwards): `/matrix/{data,indices,indptr,shape,barcodes}`
  and `/matrix/features/{id,name,feature_type,genome,...}`.
* v2 (Cell Ranger 2): one group per genome,
  `/<genome>/{data,indices,indptr,shape,barcodes,genes,gene_names}`.

The matrix is stored genes x cells in CSC, which is byte for byte cells x
genes in CSR -- AnnData's layout for X. So the arrays are streamed straight
across in both directions and nothing is transposed, unless the AnnData side
holds CSC or dense.

With `--var-names gene_symbols`, the AnnData produced has the names and
columns `scanpy.read_10x_h5(gex_only=False)` gives, so code written against
scanpy's output works on ours; by default features are named by gene id
instead. Other differences: X keeps Cell Ranger's integer counts, where
scanpy converts them to float32; text outside ASCII, which Cell Ranger
writes as XML character references, is read as the characters they stand
for; and the run's metadata, which scanpy drops, is kept in
`uns["cellranger"]` so an export can write it back.
"""

from __future__ import annotations

import re
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import h5py
import numpy as np
from rich.console import Console

from adata.core.frame import FrameSchema
from adata.conversion.base import ConversionPlan, Converter, Options
from adata.conversion.dense import sparse_dtype
from adata.conversion.features import (
    STRING_STEP,
    ExportFeatures,
    Target,
    cellranger_meta,
    check_import_options,
    describe_import,
    plan_matrix_source,
    plan_targets,
    recorded_target_sets,
    resolve,
    write_obs_index,
    write_var,
)
from adata.storage import RowWriter
from adata.core.recast import describe, sparsify, transpose_sparse_streaming
from adata.core.subset import fan_out_sparse_matrix
from adata.elements import spec
from adata.elements.read import (
    check_held_whole,
    check_text_width,
    decode_str_array,
    element_len,
    read_str_all,
    read_str_chunk,
    location,
    read_whole,
    resolve_index,
    rows_within,
    text_rows,
)
from adata.elements.write import (
    ensure_anndata_skeleton,
    set_column_order,
    write_dense,
    write_mapping,
    write_scalar,
    write_string_array,
)
from adata.formats.validate import check_element_name
from adata.storage import (
    GZIP_LEVEL,
    copy_dataset,
    has_valid_anndata_root_attrs,
    is_dataset,
    open_store,
)
from adata.util.markup import literal

#: What a group must hold to be a matrix, in each layout.
_V3_KEYS = frozenset({"barcodes", "data", "indices", "indptr", "shape", "features"})
_V2_KEYS = frozenset(
    {"barcodes", "data", "indices", "indptr", "shape", "genes", "gene_names"}
)

#: Feature datasets that do not become a var column of the same name.
_FEATURE_CORE = frozenset({"name", "feature_type", "id", "gene_id", "_all_tag_keys"})

#: Root attributes describing the run. A v2 file's other root attributes are
#: PyTables bookkeeping; carried into a v3 file they would make Seurat read
#: it as v2.
_RUN_ATTRS = (
    "chemistry_description",
    "filetype",
    "library_ids",
    "original_gem_groups",
    "software_version",
    "version",
    # Xenium 4's protein values are scaled by this; spatialdata-io divides.
    "protein_scaling_factor",
    "protein_metric",
)



# ---------------------------------------------------------------------------
# reading the layout


def _is_v3(handle: h5py.File) -> bool:
    group = handle.get("matrix")
    return (
        isinstance(group, h5py.Group)
        and _V3_KEYS <= set(group.keys())
        and isinstance(group["features"], h5py.Group)
    )


def _v2_genomes(handle: h5py.File) -> List[str]:
    return [
        name
        for name, obj in handle.items()
        if isinstance(obj, h5py.Group) and _V2_KEYS <= set(obj.keys())
    ]


def sniff(path: Path) -> bool:
    path = Path(path)
    if path.is_dir() or not h5py.is_hdf5(path):
        return False
    with h5py.File(path, "r") as handle:
        if has_valid_anndata_root_attrs(handle):
            return False
        return _is_v3(handle) or bool(_v2_genomes(handle))


#: An XML character reference, as Cell Ranger writes text outside ASCII.
_REFERENCE = re.compile(r"&#(?:([0-9]+)|x([0-9a-fA-F]+));")


def _character(match: "re.Match[str]") -> str:
    """The character a reference stands for, if XML allows it; otherwise the
    reference as it is -- a NUL or a lone surrogate cannot be stored."""
    decimal, hexadecimal = match.groups()
    code = int(decimal) if decimal is not None else int(hexadecimal, 16)
    allowed = (
        code in (0x9, 0xA, 0xD) or 0x20 <= code <= 0xD7FF
        or 0xE000 <= code <= 0xFFFD or 0x10000 <= code <= 0x10FFFF
    )
    return chr(code) if allowed else match.group(0)


def decode_text(values: np.ndarray) -> np.ndarray:
    """Strings as Cell Ranger means them: decoded, and the XML character
    references it writes for text outside ASCII turned back into text."""
    text = decode_str_array(values)
    flat = text.reshape(-1).tolist()
    if any("&#" in v for v in flat):
        text = np.array([_REFERENCE.sub(_character, v) for v in flat], dtype=object).reshape(text.shape)
    return text


def _strings(dataset: Any) -> np.ndarray:
    """A feature dataset's text, read a byte budget at a time (`read_whole`);
    `_check_widths` has bounded what it holds."""
    return decode_text(read_whole(dataset))


def _check_widths(group: h5py.Group, version: int) -> None:
    """Refuse text the reads below cannot bound, before any is read.

    Cell Ranger stores text at a fixed width, which every value read costs
    however short it is or however well the file compressed it: 40 feature
    names stored 2,000,000 bytes wide took 491 MB from a 90 KB file. The
    features are held whole, as var, so together they may hold no more than
    `TEXT_BYTES` once read unless the file stores at least a
    `STORED_RATIO`th of that (`check_held_whole`): an honest feature set
    compresses a few times, a crafted one hundreds. No value may be wider
    than `TEXT_BYTES`, nor any chunk hold more, and the barcodes are read
    a block at a time, so neither may theirs.
    """
    check_text_width(group["barcodes"])
    if version == 3:
        holder = group["features"]
        features = [item for item in holder.values() if isinstance(item, h5py.Dataset)]
    else:
        holder = group
        features = [item for item in (group["genes"], group["gene_names"]) if isinstance(item, h5py.Dataset)]
    for item in features:
        check_text_width(item)
    check_held_whole(features, location(holder))


@dataclass
class _Matrix:
    """A 10x matrix: where it is and what describes its features."""

    version: int
    group: str
    n_barcodes: int
    n_features: int
    names: np.ndarray
    ids: np.ndarray
    #: var columns other than the names, in scanpy's order.
    columns: Dict[str, np.ndarray]
    feature_types: Optional[np.ndarray]
    tag_keys: List[str]
    #: The feature datasets read into var besides ids and types, tags or not.
    feature_keys: List[str]
    attrs: Dict[str, Any]
    #: `features/target_sets` (Flex, targeted assays): each set's features
    #: by id, None without the group; and the sets left out because they
    #: hold no feature indices.
    target_sets: Optional[Dict[str, np.ndarray]] = None
    skipped_target_sets: List[str] = field(default_factory=list)


def _read_matrix(handle: h5py.File, genome: Optional[str]) -> _Matrix:
    """Everything about the matrix but its entries, checked for consistency."""
    if _is_v3(handle):
        version, name = 3, "matrix"
    else:
        genomes = _v2_genomes(handle)
        if not genomes:
            raise ValueError("Not a 10x matrix: no /matrix group or genome groups.")
        if genome is not None:
            if genome not in genomes:
                raise ValueError(
                    f"No genome {genome!r} in this file; it has: {', '.join(genomes)}."
                )
            name = genome
        elif len(genomes) > 1:
            raise ValueError(
                f"This Cell Ranger 2 file holds {len(genomes)} genomes "
                f"({', '.join(genomes)}); pick one with --genome."
            )
        else:
            name = genomes[0]
        version = 2

    group = handle[name]
    _check_widths(group, version)
    n_features, n_barcodes = (int(v) for v in np.asarray(group["shape"][...])[:2])
    problems = []
    if group["barcodes"].shape[0] != n_barcodes:
        problems.append(f"{group['barcodes'].shape[0]} barcodes")
    if "filtered_barcodes" in group and len(group["filtered_barcodes"]) != n_barcodes:
        problems.append(f"{len(group['filtered_barcodes'])} filtered_barcodes")
    if group["indptr"].shape[0] != n_barcodes + 1:
        problems.append(f"an indptr of {group['indptr'].shape[0]}")
    elif (problem := _indptr_problem(group["indptr"], group["data"].shape[0])) is not None:
        problems.append(problem)
    if group["indices"].shape[0] != group["data"].shape[0]:
        problems.append("indices and data of different lengths")

    columns: Dict[str, np.ndarray] = {}
    feature_types = None
    tag_keys: List[str] = []
    feature_keys: List[str] = []
    target_sets: Optional[Dict[str, np.ndarray]] = None
    skipped_sets: List[str] = []
    if version == 3:
        features = group["features"]
        if "_all_tag_keys" in features:
            tag_keys = list(_strings(features["_all_tag_keys"]))
        problems += [f"no feature {key}" for key in ("id", "name", "feature_type") if key not in features]
        for key, item in features.items():
            # scanpy reads every one of these into var, so each must have
            # one entry per feature.
            if isinstance(item, h5py.Dataset) and key != "_all_tag_keys" and item.shape[:1] != (n_features,):
                problems.append(f"{item.shape[0] if item.ndim else 'a scalar'} feature {key}")
    else:
        for key in ("genes", "gene_names"):
            if group[key].shape[:1] != (n_features,):
                problems.append(f"{group[key].shape[0]} feature {key}")
    if problems:
        raise ValueError(
            f"Inconsistent 10x matrix: shape says {n_features} features x "
            f"{n_barcodes} barcodes, but it has {' and '.join(problems)}."
        )

    if version == 3:
        ids, names = _strings(features["id"]), _strings(features["name"])
        if "gene_id" in features:
            # A probe-barcode matrix (Flex): `id` names probes, not genes.
            columns["gene_ids"] = _strings(features["gene_id"])
            columns["probe_ids"] = ids
        else:
            columns["gene_ids"] = ids
        feature_types = _strings(features["feature_type"])
        columns["feature_types"] = feature_types
        for key, item in features.items():
            if key in _FEATURE_CORE or not isinstance(item, h5py.Dataset) or item.ndim != 1:
                continue
            values = read_whole(item)
            columns[key] = values.astype(bool) if values.dtype.kind == "b" else decode_text(values)
            feature_keys.append(key)
        target_sets, skipped_sets = _target_sets(features, ids, n_features)
    else:
        ids, names = _strings(group["genes"]), _strings(group["gene_names"])
        columns["gene_ids"] = ids

    attrs = {
        key: handle.attrs[key] for key in _RUN_ATTRS if key in handle.attrs
    }
    return _Matrix(
        version=version,
        group=name,
        n_barcodes=n_barcodes,
        n_features=n_features,
        names=names,
        ids=ids,
        columns=columns,
        feature_types=feature_types,
        tag_keys=tag_keys,
        feature_keys=feature_keys,
        attrs=attrs,
        target_sets=target_sets,
        skipped_target_sets=skipped_sets,
    )


def _target_sets(
    features: h5py.Group, ids: np.ndarray, n_features: int
) -> Tuple[Optional[Dict[str, np.ndarray]], List[str]]:
    """`features/target_sets`, which Flex and targeted assays write: each
    set's features, by id (None without the group), and the names of the
    sets left out.

    Cell Ranger writes each set as the sorted indices of its features. They
    are kept as ids, which follow var through a subset where indices would
    point at other features; an export writes them back as indices
    (`features.recorded_target_sets`). A set that is not a list of indices
    into the features, or whose name no store can hold, is left out, with
    a warning: scanpy ignores the sets, and the matrix reads without them.
    Each set is read whole; it holds no more entries than there are
    features, as each feature dataset does.
    """
    group = features.get("target_sets")
    if not isinstance(group, h5py.Group):
        return None, []
    sets: Dict[str, np.ndarray] = {}
    skipped: List[str] = []
    for name, item in group.items():
        usable = (
            isinstance(item, h5py.Dataset) and item.ndim == 1
            and item.dtype.kind in "iu" and item.shape[0] <= n_features
        )
        try:
            check_element_name(name, "features/target_sets")
        except ValueError:
            usable = False
        indices = np.asarray(item[...]) if usable else np.zeros(0, dtype=np.int64)
        if not usable or (indices.size and (indices.min() < 0 or indices.max() >= n_features)):
            skipped.append(name)
            continue
        sets[name] = ids[np.unique(indices.astype(np.int64))]
    return sets, skipped


def _indptr_problem(indptr: h5py.Dataset, nnz: int, step: int = 1 << 20) -> Optional[str]:
    """What is wrong with `indptr`, if anything: it must run from 0 to the
    number of entries without going back. Read a block at a time."""
    if indptr.shape[0] == 0 or int(indptr[0]) != 0:
        return "an indptr that does not start at 0"
    if int(indptr[-1]) != nnz:
        return f"an indptr that ends at {int(indptr[-1])} for {nnz} entries"
    previous = 0
    for lo in range(0, indptr.shape[0], step):
        block = np.asarray(indptr[lo : lo + step], dtype=np.int64)
        if block[0] < previous or (np.diff(block) < 0).any():
            return "an indptr that goes back"
        previous = int(block[-1])
    return None


class _CheckedIndices(h5py.Dataset):
    """A 10x matrix's `indices`, refusing any outside its features as they
    are read: a stray index would otherwise be copied into X unnoticed, or
    taken from the end of a feature filter's lookup."""

    def __init__(self, dataset: h5py.Dataset, n_features: int) -> None:
        super().__init__(dataset.id)
        self._n_features = n_features

    def __getitem__(self, args: Any, new_dtype: Any = None) -> Any:
        values = (
            super().__getitem__(args) if new_dtype is None
            else super().__getitem__(args, new_dtype)
        )
        array = np.asarray(values)
        if array.size and (array.min() < 0 or array.max() >= self._n_features):
            bad = int(array.max()) if array.max() >= self._n_features else int(array.min())
            raise ValueError(
                f"Inconsistent 10x matrix: an entry has feature index {bad}, "
                f"outside its {self._n_features} features."
            )
        return values


class _Widened(h5py.Dataset):
    """A float16 `data`, read as float32: scipy has no float16 sparse
    matrix, so neither anndata nor scanpy could read X back otherwise."""

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.float32)

    def __getitem__(self, args: Any, new_dtype: Any = None) -> Any:
        values = (
            super().__getitem__(args) if new_dtype is None
            else super().__getitem__(args, new_dtype)
        )
        return np.asarray(values).astype(np.float32)


class _AsCsr:
    """A 10x matrix group, seen as the AnnData CSR matrix it already is.

    Lets the streaming subset writer read it unchanged: that writer wants
    the encoding and shape as attributes, where 10x keeps neither.
    """

    def __init__(self, group: h5py.Group, shape: Tuple[int, int]) -> None:
        self._group = group
        self._n_features = int(shape[1])
        self.attrs = {
            "encoding-type": spec.CSR_MATRIX,
            "encoding-version": spec.CURRENT_VERSION[spec.CSR_MATRIX],
            "shape": tuple(shape),
        }

    def __getitem__(self, key: str) -> Any:
        if key == "indices":
            return _CheckedIndices(self._group[key], self._n_features)
        if key == "data" and _data_dtype(self._group[key].dtype) != self._group[key].dtype:
            return _Widened(self._group[key].id)
        return self._group[key]


# ---------------------------------------------------------------------------
# import


def plan_matrix_import(
    handle: h5py.File, output: Path, options: Options
) -> Tuple[_Matrix, List[Path], List[Target], List[str]]:
    """Read a 10x matrix's description and plan the AnnData outputs from it.

    Shared by every format built on a 10x matrix: the import flags mean the
    same thing for all of them.
    """
    check_import_options(options)
    matrix = _read_matrix(handle, options.genome)

    keep = np.ones(matrix.n_features, dtype=bool)
    if options.genome is not None and matrix.version == 3:
        genomes = matrix.columns.get("genome")
        if genomes is None:
            raise ValueError("This file records no genome per feature to filter on.")
        if options.genome not in set(genomes):
            raise ValueError(
                f"No features of genome {options.genome!r}; this file has: "
                f"{', '.join(sorted(set(genomes)))}."
            )
        keep &= genomes == options.genome

    outputs, targets, warnings = plan_targets(
        output, matrix.names, matrix.columns, matrix.feature_types, keep, options,
        noun="file", untyped="Cell Ranger 2's layout records no feature types",
    )
    if matrix.skipped_target_sets:
        warnings.append(
            f"Not kept: features/target_sets {', '.join(matrix.skipped_target_sets)}. "
            "A target set is a 1-D array of feature indices, each below "
            f"{matrix.n_features:,}, under a name every store can hold."
        )
    return matrix, outputs, targets, warnings


class TenxImport(Converter):
    options = frozenset(
        {"--genome", "--var-names", "--make-unique", "--feature-type",
         "--split-feature-types"}
    )

    def plan(
        self,
        source: Path,
        output: Path,
        src_format: str,
        dst_format: str,
        options: Options,
    ) -> ConversionPlan:
        with h5py.File(source, "r") as handle:
            matrix, outputs, targets, warnings = plan_matrix_import(
                handle, output, options
            )
            has_filtered = "filtered_barcodes" in handle[matrix.group]
        described = describe_import(
            matrix.n_barcodes, matrix.n_features, matrix.feature_types, targets
        )

        return ConversionPlan(
            source=source,
            src_format=src_format,
            dst_format=dst_format,
            outputs=outputs,
            summary=f"10x h5 v{matrix.version} → {dst_format}, {described}",
            warnings=warnings,
            detail={
                "matrix": matrix,
                "targets": targets,
                "filtered_barcodes": has_filtered,
                "zarr_format": (options.zarr_format or 3) if dst_format == "zarr" else None,
            },
        )

    def obs_schemas(self, plan: ConversionPlan) -> Sequence[FrameSchema]:
        columns = ["filtered_barcodes"] if plan.detail["filtered_barcodes"] else []
        return [FrameSchema(columns=columns) for _ in plan.outputs]

    def write(
        self, plan: ConversionPlan, staged: Sequence[Path], console: Console
    ) -> None:
        detail = plan.detail
        matrix: _Matrix = detail["matrix"]
        targets: List[Target] = detail["targets"]

        with h5py.File(plan.source, "r") as handle, ExitStack() as stack:
            group = handle[matrix.group]
            roots = [
                stack.enter_context(
                    open_store(path, "w", zarr_format=detail["zarr_format"])
                ).root
                for path in staged
            ]
            for root, target in zip(roots, targets):
                with console.status("[cyan]Writing obs and var...[/]"):
                    _write_obs(group, root, detail["filtered_barcodes"])
                    write_var(root, target)
                ensure_anndata_skeleton(root)
                _write_uns(root, matrix)

            # One pass over the matrix, shared out among every output.
            with console.status("[cyan]Copying X...[/]"):
                fan_out_sparse_matrix(
                    _AsCsr(group, (matrix.n_barcodes, matrix.n_features)),
                    "X",
                    [(root, None, target.keep) for root, target in zip(roots, targets)],
                )


def barcode_blocks(
    barcodes: h5py.Dataset, step: int = STRING_STEP
) -> Iterator[Tuple[int, np.ndarray]]:
    """A 10x matrix's barcodes as stored, a block at a time, each with the
    row it starts at: `step` of them, or fewer where so many, at the width
    they are stored at, would hold more than `TEXT_BYTES`. The budget caps
    a block and never grows one. Read 262,144 a block whatever their width,
    fixed-width barcodes cost that width for every one."""
    n = barcodes.shape[0]
    step = text_rows(barcodes, step)
    for lo in range(0, n, step):
        yield lo, np.asarray(barcodes[lo : lo + step])


def _write_obs(group: h5py.Group, root: Any, filtered_barcodes: bool) -> None:
    """obs: the barcodes, streamed, and Space Ranger's `filtered_barcodes`."""
    barcodes = group["barcodes"]
    obs = write_obs_index(
        root,
        barcodes.shape[0],
        ([str(v) for v in decode_text(block)] for _, block in barcode_blocks(barcodes)),
    )

    columns = []
    if filtered_barcodes:
        write_dense(obs, "filtered_barcodes", np.asarray(group["filtered_barcodes"][...]).astype(bool))
        columns.append("filtered_barcodes")
    set_column_order(obs, columns)


def _write_uns(root: Any, matrix: _Matrix) -> None:
    """The run's metadata, which scanpy drops and an export puts back."""
    meta = write_mapping(root["uns"], "cellranger")
    write_scalar(meta, "layout", matrix.version)
    if matrix.version == 2:
        write_scalar(meta, "genome", matrix.group)
    if matrix.tag_keys:
        write_string_array(meta, "feature_tag_keys", matrix.tag_keys)
    if matrix.feature_keys:
        # So an export writes them back, tags or not (Flex's `filtered_probes`
        # is not a tag).
        write_string_array(meta, "feature_keys", matrix.feature_keys)
    if matrix.target_sets is not None:
        # By id, so a set still names its features after var is subset. An
        # output that keeps some of the features (--genome, --feature-type)
        # holds each set whole; an export writes the features of each that
        # var still has.
        sets = write_mapping(meta, "target_sets")
        for name, ids in matrix.target_sets.items():
            write_string_array(sets, name, ids)
    if matrix.attrs:
        attrs = write_mapping(meta, "attrs")
        for key, value in matrix.attrs.items():
            _write_value(attrs, key, value)


def _write_value(parent: Any, key: str, value: Any) -> None:
    """An HDF5 attribute value, as the AnnData element that holds it."""
    if isinstance(value, (bytes, np.bytes_, str)):
        text = value.decode("utf-8", "replace") if isinstance(value, (bytes, np.bytes_)) else value
        write_scalar(parent, key, text)
        return
    array = np.asarray(value)
    if array.ndim == 0:
        write_scalar(parent, key, array.item())
    elif array.dtype.kind in ("S", "O", "U"):
        write_string_array(parent, key, decode_str_array(array))
    else:
        write_dense(parent, key, array)


# ---------------------------------------------------------------------------
# export


def _read_value(obj: Any) -> Any:
    """An AnnData element read back as the attribute value it came from."""
    enc = spec.encoding_type(obj)
    if enc == spec.STRING_ARRAY:
        return np.array([s.encode("utf-8") for s in read_str_all(obj)])
    value = obj[()] if getattr(obj, "shape", None) == () else np.asarray(obj[...])
    # Cell Ranger writes a single string as variable-length and an array of
    # them as fixed-width; h5py does the same with a str and an `S` array.
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", "replace")
    if isinstance(value, str):
        return str(value)
    return value


class TenxExport(Converter):
    options = frozenset(
        {"--layer", "--gene-ids-column", "--gene-names-column", "--feature-types-column"}
    )

    def plan(
        self,
        source: Path,
        output: Path,
        src_format: str,
        dst_format: str,
        options: Options,
    ) -> ConversionPlan:
        warnings: List[str] = []
        matrix = plan_matrix_source(source, options, warnings)
        if _data_dtype(matrix.dtype) != matrix.dtype:
            warnings.append(
                f"{matrix.path}'s float16 values are written as float32: scipy "
                "has no float16 sparse matrix, so nothing could read them back."
            )
        text = [v for v in (*matrix.features.ids, *matrix.features.names) if not v.isascii()]
        if text:
            warnings.append(_ascii_warning(len(text), "feature ids and names", text[0]))
        with open_store(source, "r", require_anndata=False) as store:
            attrs = _run_attrs(store.root)
            target_sets = recorded_target_sets(store.root, matrix.features.ids, warnings)
        path, n_obs, n_var = matrix.path, matrix.n_obs, matrix.n_var

        return ConversionPlan(
            source=source,
            src_format=src_format,
            dst_format=dst_format,
            outputs=[output],
            summary=(
                f"{src_format} → 10x h5, {n_obs:,} barcodes x {n_var:,} features "
                f"from {path}"
            ),
            warnings=warnings,
            detail={
                "path": path, "features": matrix.features, "attrs": attrs,
                "target_sets": target_sets,
            },
        )

    def write(
        self, plan: ConversionPlan, staged: Sequence[Path], console: Console
    ) -> None:
        detail = plan.detail
        features: ExportFeatures = detail["features"]
        with open_store(plan.source, "r", require_anndata=False) as store, h5py.File(
            staged[0], "w"
        ) as out:
            root = store.root
            matrix = describe(resolve(root, detail["path"]))
            with console.status(f"[cyan]Copying {literal(detail['path'])}...[/]"):
                group = _write_matrix(matrix, out)
            n_obs, n_var = matrix.shape
            group.create_dataset("shape", data=np.array([n_var, n_obs], dtype=np.int32))

            obs = root["obs"]
            obs_index, _ = resolve_index(obs, "obs")
            n_text, example = _write_fixed_strings_streamed(group, "barcodes", obs_index, obs)
            if n_text:
                console.print(f"[yellow]Warning:[/] {literal(_ascii_warning(n_text, 'barcodes', example))}")
            flags = obs.get("filtered_barcodes")
            if is_dataset(flags) and "categories" not in flags.attrs and flags.dtype.kind == "b":
                # Space Ranger's and Flex's barcodes in the filtered matrix,
                # which the import read into obs.
                _copy_cast(flags, group, "filtered_barcodes", np.dtype(bool), STRING_STEP)

            feats = group.create_group("features")
            for key, values in (
                ("id", features.ids),
                ("name", features.names),
                ("feature_type", features.types),
                *features.fields.items(),
            ):
                if isinstance(values, np.ndarray) and values.dtype.kind == "b":
                    _create(feats, key, len(values), np.dtype(bool))[...] = values
                else:
                    _write_fixed_strings(feats, key, values)
            if detail["target_sets"] is not None:
                sets = feats.create_group("target_sets")
                for name, indices in detail["target_sets"].items():
                    _create(sets, name, indices.size, np.dtype(np.uint32))[...] = indices
            _write_fixed_strings(feats, "_all_tag_keys", features.tag_keys)

            for key, value in detail["attrs"].items():
                out.attrs[key] = value


def _run_attrs(root: Any) -> Dict[str, Any]:
    """Root attributes: the recorded run's, with Cell Ranger's format markers."""
    attrs: Dict[str, Any] = {}
    meta = cellranger_meta(root)
    if meta is not None and "attrs" in meta:
        for key in _RUN_ATTRS:
            if key in meta["attrs"] and is_dataset(meta["attrs"][key]):
                attrs[key] = _read_value(meta["attrs"][key])
    # Always the current format, whatever the source recorded: a v2 source's
    # attributes describe a layout this file does not have.
    attrs["filetype"] = "matrix"
    attrs["version"] = np.int64(2)
    return attrs


def _data_dtype(dtype: np.dtype) -> np.dtype:
    """The dtype `data` is written as: float16, in either byte order,
    widened to float32, since scipy has no float16 sparse matrix, so neither
    scanpy nor anndata could read it back (`dense.sparse_dtype`)."""
    return sparse_dtype(dtype)


def _write_matrix(matrix: Any, out: h5py.File) -> h5py.Group:
    """`/matrix/{data,indices,indptr}`, gzip-compressed whatever the source used.

    lzf and Blosc are not readable by PyTables or R's hdf5r, which is how
    CellBender and Seurat read these files.
    """
    index_dtype = np.dtype("int64")
    data_dtype = _data_dtype(matrix.dtype)
    if matrix.kind == spec.CSR_MATRIX:
        group = out.create_group("matrix")
        for key in ("data", "indices", "indptr"):
            if key == "data" and data_dtype != matrix.dtype:
                _copy_cast(matrix.obj[key], group, key, data_dtype)
                continue
            copy_dataset(matrix.obj[key], group, key, compression="gzip")
            for attr in list(group[key].attrs):
                del group[key].attrs[attr]
        return group

    if matrix.kind == spec.CSC_MATRIX:
        transpose_sparse_streaming(
            matrix, out, "matrix", data_dtype=data_dtype,
            index_dtype=index_dtype, compression="gzip",
        )
    else:
        sparsify(
            matrix, out, "matrix", enc=spec.CSR_MATRIX, data_dtype=data_dtype,
            index_dtype=index_dtype, compression="gzip",
        )
    group = out["matrix"]
    for attr in list(group.attrs):
        del group.attrs[attr]
    return group


def _copy_cast(src: Any, parent: h5py.Group, name: str, dtype: np.dtype, step: int = 1 << 20) -> None:
    """`src` as `dtype`, a block at a time."""
    n = src.shape[0]
    dataset = _create(parent, name, n, dtype)
    writer = RowWriter(dataset)
    for lo in range(0, n, step):
        writer.write(np.asarray(src[lo : lo + step]).astype(dtype))
    writer.flush()


def _ascii_warning(n: int, what: str, example: str) -> str:
    return (
        f"{n:,} {what} are not ASCII (such as {example!r}). They are written "
        "as XML character references, as Cell Ranger writes them: adata "
        "reads them back as written, scanpy shows the references."
    )


def _ascii(values: Sequence[str]) -> List[bytes]:
    """Text as Cell Ranger writes it: 7-bit ASCII, with XML character
    references for anything else. scanpy decodes these files as ASCII, and
    fails on any other byte."""
    return [v.encode("ascii", "xmlcharrefreplace") for v in values]


def _create(parent: h5py.Group, name: str, n: int, dtype: Any) -> h5py.Dataset:
    """A gzip'd 1-D dataset, in chunks of 65,536 values, or as many as
    `TEXT_BYTES` holds: one value of 100,000 characters made a chunk of
    6.5 GB, which HDF5 holds whole to compress, and refuses past 4 GiB."""
    kw: Dict[str, Any] = {}
    if n:
        rows = rows_within(np.dtype(dtype).itemsize, min(n, 1 << 16))
        kw = {"chunks": (rows,), "compression": "gzip", "compression_opts": GZIP_LEVEL}
    return parent.create_dataset(name, shape=(n,), dtype=dtype, **kw)


def _write_fixed_strings(parent: h5py.Group, name: str, values: Sequence[str]) -> None:
    """Fixed-width ASCII bytes, as Cell Ranger writes them, a block of rows
    at a time (`rows_within`), not padded all at once to the longest value:
    text written at a fixed width is as wide as its longest value in every
    row.

    Not variable-length strings: PyTables, which CellBender reads these
    files with, does not support them.
    """
    encoded = _ascii(values)
    dtype = np.dtype(f"S{max([1, *map(len, encoded)])}")
    dataset = _create(parent, name, len(encoded), dtype)
    step = rows_within(dtype.itemsize, max(1, len(encoded)))
    for lo in range(0, len(encoded), step):
        dataset[lo : lo + step] = np.array(encoded[lo : lo + step], dtype=dtype)


def _write_fixed_strings_streamed(
    parent: h5py.Group, name: str, column: Any, frame: Any
) -> Tuple[int, str]:
    """Like `_write_fixed_strings`, for a column too long to hold: one pass
    for the width, one for the data. Returns how many values are not ASCII,
    and the first of them."""
    n = element_len(column)
    cache: Dict[str, np.ndarray] = {}
    width, n_text, example = 1, 0, ""
    for lo in range(0, n, STRING_STEP):
        block = read_str_chunk(column, lo, min(lo + STRING_STEP, n), cache, frame)
        text = [v for v in block if not v.isascii()]
        if text and not n_text:
            example = text[0]
        n_text += len(text)
        width = max(width, *map(len, _ascii(block)))
    dataset = _create(parent, name, n, f"S{width}")
    # Padded to the longest value: a block of 262,144 holding one name of
    # 100,000 characters took 26 GB.
    step = rows_within(width, STRING_STEP)
    for lo in range(0, n, step):
        hi = min(lo + step, n)
        block = read_str_chunk(column, lo, hi, cache, frame)
        dataset[lo:hi] = np.array(_ascii(block), dtype=f"S{width}")
    return n_text, example
