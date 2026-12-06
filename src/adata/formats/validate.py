from __future__ import annotations

from typing import Optional, Tuple, Any

from rich.console import Console

from adata.core.info import axis_len
from adata.elements import spec
from adata.elements.read import element_len, resolve_index
from adata.storage import is_group
from adata.util.markup import literal
from adata.util.path import norm_path


#: Paths aligned to an axis: the prefix, the axis, and how many of the
#: input's dimensions it fixes (obsp and varp are square). A prefix is an
#: entry of a group or a column of a frame, never the bare letters: a
#: top-level `variance_explained` is no entry of var.
_ALIGNED = (
    ("obs/", "obs", 1),
    ("obsm/", "obs", 1),
    ("obsp/", "obs", 2),
    ("var/", "var", 1),
    ("varm/", "var", 1),
    ("varp/", "var", 2),
)

#: What a row of each axis is, for messages.
_ROW = {"obs": "cell", "var": "feature"}

#: The elements of a store's top level. anndata hands every member there to
#: `AnnData()`, so it cannot read a store holding any other: a top-level
#: `variance_explained` is an unexpected argument, and `raw.X` beside `raw`
#: is a second raw.
TOP_LEVEL = ("X", "obs", "var", "obsm", "varm", "obsp", "varp", "layers", "uns", "raw")

#: A MuData store's own top-level groups, written to as they are: an .h5mu
#: is an HDF5 file like any other here, and its modalities, such as
#: `mod/rna/obsm/X_umap`, are AnnData. `check_target` cannot see the store
#: and lets them through; `check_layout`, which can, refuses them in a store
#: that is no MuData, where anndata could not read them.
_MUDATA_TOP_LEVEL = ("mod", "obsmap", "varmap")

#: Paths that must hold a dataframe, so writing an array there would corrupt
#: the store rather than merely mis-size it.
DATAFRAME_PATHS = frozenset({"obs", "var", "raw/var"})

#: Groups that hold one element per key: each key is replaceable, the group
#: itself is not.
MAPPING_PATHS = frozenset({"obsm", "varm", "obsp", "varp", "layers", "uns", "raw/varm"})

#: Where an entry may not be of a given kind: a dataframe's columns are 1-D
#: arrays, a matrix is no mapping, and obsp, varp and layers hold matrices.
_REFUSED_UNDER = {
    "obs": {"sparse", "dict", "dataframe"},
    "var": {"sparse", "dict", "dataframe"},
    "raw/var": {"sparse", "dict", "dataframe"},
    "obsm": {"dict"},
    "varm": {"dict"},
    "raw/varm": {"dict"},
    "obsp": {"dict", "dataframe"},
    "varp": {"dict", "dataframe"},
    "layers": {"dict", "dataframe"},
}

_WHAT = {
    "array": "an array",
    "sparse": "a sparse matrix",
    "dict": "JSON",
    "dataframe": "a dataframe",
}

_UNREADABLE = "would leave a store anndata cannot read"

#: The files Zarr keeps a group's or an array's metadata in: a member of
#: that name would overwrite them, or vanish behind them.
_ZARR_METADATA = frozenset({".zarray", ".zattrs", ".zgroup", ".zmetadata", "zarr.json"})


def check_element_name(name: str, where: str) -> None:
    """Refuse a name no element can have in every backend, before writing.

    `where` says what holds the name, for the message: a JSON object, or a
    CSV header. A name holding '/' would make nested groups, and an empty
    one, '.' or '..' names no member at all.
    """
    if name in ("", ".", "..") or "/" in name or name in _ZARR_METADATA:
        raise ValueError(
            f"{where} has the name {name!r}, which cannot name an element: names "
            "may not be empty, '.' or '..', hold '/', or be one of Zarr's "
            f"metadata files ({', '.join(sorted(_ZARR_METADATA))})."
        )


def parent_of(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else ""


def _outside_layout(path: str, what: str, note: str = "") -> ValueError:
    """The refusal of a path outside the layout's top level."""
    return ValueError(
        f"'{path}' is outside the AnnData layout, whose top level holds only "
        f"{', '.join(TOP_LEVEL[:-1])} and {TOP_LEVEL[-1]}: writing {what} there "
        f"{_UNREADABLE}.{note} Put it in uns, such as 'uns/{path}'."
    )


def check_target(obj_path: str, kind: str) -> str:
    """The normalised path, once it is known that a `kind` element may go
    there: "array", "sparse", "dict" or "dataframe".

    Run before anything is read or written. An element of the wrong kind
    where the layout fixes one (an array in place of `obs`, a matrix in
    place of the whole of `obsm`) used to be written, and anndata could
    then not read the store at all. An entry the user names inside such a
    group (`obsm/X_pca`, `uns/params`) is theirs to replace. A name outside
    the layout's top level is refused: a top-level `variance_explained` was
    measured against var, as if it were one of var's, and refused for that
    (F202), but written it would leave a store anndata cannot read.
    MuData's own groups pass here, for `check_layout` to judge.
    """
    path = norm_path(obj_path).strip("/")
    what = _WHAT[kind]
    if path in ("", "raw"):
        raise ValueError(
            f"'{path or '/'}' is a group of elements, not one; name the entry "
            "to write, such as 'X', 'obsm/X_pca' or 'uns/params'."
        )
    if path.split("/", 1)[0] not in TOP_LEVEL + _MUDATA_TOP_LEVEL:
        raise _outside_layout(path, what)
    if path in DATAFRAME_PATHS:
        if kind != "dataframe":
            raise ValueError(
                f"'{path}' must hold a dataframe; writing {what} there {_UNREADABLE}. "
                "Use `adata import dataframe` for a table."
            )
        return path
    if path == "uns" and kind == "dict":
        return path
    if path in MAPPING_PATHS:
        hint = "a JSON object, with `adata import dict`, or " if path == "uns" else ""
        raise ValueError(
            f"'{path}' holds one element per key; writing {what} in its place "
            f"{_UNREADABLE}. Write {hint}an entry inside it, such as '{path}/name'."
        )
    if path in ("X", "raw/X") and kind in ("dict", "dataframe"):
        raise ValueError(f"'{path}' must hold a matrix; writing {what} there {_UNREADABLE}.")
    parent = parent_of(path)
    if kind in _REFUSED_UNDER.get(parent, ()):
        raise ValueError(
            f"'{path}' is an entry of '{parent}', which cannot hold {what}: "
            f"writing it {_UNREADABLE}."
        )
    return path


def _get_axis_length(root: Any, axis: str) -> Optional[int]:
    try:
        return axis_len(root, axis)
    except Exception:
        return None


def _raw_var_length(root: Any) -> Optional[int]:
    """Number of variables in `raw`, which is its own axis.

    Taken from `raw/X`'s declared width where possible: that is the invariant
    a replacement `raw/var` has to keep, and it usually differs from the main
    object's var count.
    """
    if "raw" not in root:
        return None
    raw = root["raw"]

    if "X" in raw:
        shape = raw["X"].attrs.get("shape", None)
        if shape is not None and len(shape) >= 2:
            return int(shape[1])
        x_shape = getattr(raw["X"], "shape", None)
        if x_shape is not None and len(x_shape) >= 2:
            return int(x_shape[1])

    if "var" in raw:
        try:
            return axis_len(raw, "var")
        except Exception:
            return None
    return None


def _member(root: Any, path: str) -> Optional[Any]:
    """The element at `path`, or None where the store has none."""
    node = root
    for part in path.split("/"):
        if not is_group(node) or part not in node:
            return None
        node = node[part]
    return node


def _is_mudata(root: Any) -> bool:
    """Is the store laid out as a MuData, with its modalities under `mod`?

    Asked of the layout, not of the root's encoding as
    `conversion/mudata.is_mudata_root` asks: `open_store` stamps AnnData's
    encoding on any store it opens to write, so the copy an import writes
    into says "anndata" even when it is an .h5mu.
    """
    return "mod" in root and is_group(root["mod"])


def check_layout(root: Any, obj_path: str) -> None:
    """Refuse a MuData store's own groups (`mod`, `obsmap`, `varmap`) in a
    store that is no MuData, where they leave one anndata cannot read.

    `check_target` cannot see the store, and lets them through. This asks
    the store, whatever is written: `import` runs it on the source before
    the copy, for every kind, and again on the copy as it writes, through
    `validate_dimensions` or, for JSON, `write_json`. It was asked only in
    `validate_dimensions`, which `import dict` never calls, since JSON has
    no shape, so `mod/x` was written into an AnnData store (F202).
    """
    path = norm_path(obj_path).strip("/")
    top = path.split("/", 1)[0]
    if top in _MUDATA_TOP_LEVEL and not _is_mudata(root):
        raise _outside_layout(path, "it", f" '{top}' belongs to a MuData store, and this is none.")


def _check_ndim(
    path: str, data_shape: Tuple[int, ...], ndim: int, n: Optional[int], row: str
) -> None:
    """Refuse an input with fewer dimensions than `path` is aligned on,
    naming the shape it needs: `ndim` axes of `n` rows, a `row` each.

    A scalar into obsm, varm, obsp or raw/varm used to fail on its first
    dimension with 'tuple index out of range' (F201), and a 1-D array into
    obsp or varp was written, though anndata cannot read a store with one.
    """
    if len(data_shape) >= ndim:
        return
    if ndim == 1:
        needed = f"one row per {row}" + (f" ({n})" if n is not None else "")
    else:
        square = f"a {n}×{n} matrix" if n is not None else "a square matrix"
        needed = f"{square}, a row and a column per {row}"
    given = (
        f"{len(data_shape)}-D ({'×'.join(map(str, data_shape))})" if data_shape else "a scalar"
    )
    raise ValueError(f"'{path}' needs {needed}, but the input is {given}.")


#: The axis each frame the layout fixes is indexed by, for `resolve_index`.
_FRAME_AXIS = {"obs": "obs", "var": "var", "raw/var": "var"}


def _frame_of(root: Any, path: str) -> Optional[str]:
    """The dataframe `path` would be a column of, or None.

    obs, var and raw/var are frames by the layout, whether or not this
    store has them; elsewhere (a frame in obsm or uns) a group is one when
    its encoding says so.
    """
    parent = parent_of(path)
    if parent in DATAFRAME_PATHS:
        return parent
    group = _member(root, parent) if parent else None
    if group is not None and is_group(group) and spec.encoding_type(group) == spec.DATAFRAME:
        return parent
    return None


def _validate_column(
    root: Any, path: str, data_shape: Tuple[int, ...]
) -> Optional[Tuple[str, Optional[int]]]:
    """Refuse what no column of a dataframe can be, where `path` names one.

    Returns the frame's path and its number of rows (None if unknown), or
    None when `path` is no column. A column is 1-D, in a frame the store
    holds, and not the frame's index: written there, the array would
    replace the index. Nor is it `_index`, which anndata keeps for the
    index, or `__categories`, where anndata 0.7 kept categoricals' labels.

    A frame with no encoding at all is one anndata reads every member of
    as a column, as older writers left obs; a group encoded as anything but
    a dataframe (such as the dict a column of a missing raw/var used to
    make) takes no column anndata would read.
    """
    frame_path = _frame_of(root, path)
    if frame_path is None:
        return None
    if len(data_shape) != 1:
        raise ValueError(
            f"'{path}' would be a column of '{frame_path}', which holds 1-D arrays, "
            f"but the input's shape is {'×'.join(map(str, data_shape)) or 'a scalar'}."
        )
    frame = _member(root, frame_path)
    encoding = spec.encoding_type(frame) if frame is not None and is_group(frame) else None
    if frame is None or not is_group(frame) or encoding not in (None, "", spec.DATAFRAME):
        raise ValueError(
            f"'{path}' would be a column of '{frame_path}', which this store "
            "does not hold as a dataframe."
        )
    name = path.rsplit("/", 1)[1]
    declared = spec.decode_attr(frame.attrs.get("_index", None))
    try:
        index, index_name = resolve_index(frame, _FRAME_AXIS.get(frame_path))
    except KeyError:
        index, index_name = None, None
    if name in {str(n) for n in (declared, index_name) if n}:
        raise ValueError(
            f"'{path}' is the index of '{frame_path}', not a column: an array "
            "imported there would replace its names. To change them, import "
            "the whole frame with `adata import dataframe`."
        )
    if name in spec.RESERVED_DATAFRAME_KEYS:
        raise ValueError(
            f"'{path}' cannot be a column of '{frame_path}': anndata keeps "
            f"'{name}' for a dataframe's own members, its index or, in older "
            "stores, its categories."
        )
    try:
        rows = element_len(index) if index is not None else None
    except (TypeError, ValueError):
        rows = None
    return frame_path, rows


def _validate_raw(root: Any, obj_path: str, data_shape: Tuple[int, ...]) -> bool:
    """Validate a path under `raw/`. Returns whether the path was recognised."""
    if not obj_path.startswith("raw/"):
        return False

    n_raw_var = _raw_var_length(root)
    n_obs = _get_axis_length(root, "obs")
    rest = obj_path[len("raw/"):]

    if rest == "var":
        _check_ndim(obj_path, data_shape, 1, n_raw_var, "variable of raw")
        if n_raw_var is not None and data_shape[0] != n_raw_var:
            raise ValueError(
                f"Row count mismatch: input has {data_shape[0]} rows, but raw "
                f"has {n_raw_var} variables. Replacing raw/var with a "
                "different length would leave raw/X inconsistent."
            )
        return True

    if rest.startswith("var/") and "/" not in rest[len("var/"):]:
        # A column of raw/var, which `_validate_column` has found 1-D. It
        # used to pass unchecked, and a column of any length was written
        # (F200). A path inside one, such as a categorical's `categories`,
        # is no column: it is left to the note, as before.
        if n_raw_var is not None and data_shape[0] != n_raw_var:
            raise ValueError(
                f"Row count mismatch: input has {data_shape[0]} rows, but raw "
                f"has {n_raw_var} variables."
            )
        return True

    if rest == "X":
        if len(data_shape) < 2:
            raise ValueError(
                f"raw/X requires 2D data, got {len(data_shape)}D."
            )
        if n_obs is not None and data_shape[0] != n_obs:
            raise ValueError(
                f"First dimension mismatch: input has {data_shape[0]} rows, "
                f"but obs has {n_obs} cells."
            )
        if n_raw_var is not None and data_shape[1] != n_raw_var:
            raise ValueError(
                f"Second dimension mismatch: input has {data_shape[1]} columns, "
                f"but raw has {n_raw_var} variables."
            )
        return True

    if rest.startswith("varm/"):
        _check_ndim(obj_path, data_shape, 1, n_raw_var, "variable of raw")
        if n_raw_var is not None and data_shape[0] != n_raw_var:
            raise ValueError(
                f"First dimension mismatch: input has {data_shape[0]} rows, "
                f"but raw has {n_raw_var} variables."
            )
        return True

    return False


def _validate_aligned(root: Any, path: str, data_shape: Tuple[int, ...]) -> bool:
    """Validate a path aligned to obs or var: the frames themselves, X,
    layers, the entries of obsm, obsp, varm and varp, and the columns of
    obs and var. Returns whether the path was recognised."""
    n_obs = _get_axis_length(root, "obs")
    n_var = _get_axis_length(root, "var")

    for frame, n in (("obs", n_obs), ("var", n_var)):
        if path == frame:
            _check_ndim(path, data_shape, 1, n, _ROW[frame])
            if n is not None and data_shape[0] != n:
                raise ValueError(
                    f"Row count mismatch: input has {data_shape[0]} rows, "
                    f"but {frame} has {n} {_ROW[frame]}s."
                )
            return True

    if path == "X" or path.startswith("layers/"):
        if len(data_shape) < 2:
            raise ValueError(
                f"Matrix data requires 2D shape, got {len(data_shape)}D."
            )
        if n_obs is not None and data_shape[0] != n_obs:
            raise ValueError(
                f"First dimension mismatch: input has {data_shape[0]} rows, "
                f"but obs has {n_obs} cells."
            )
        if n_var is not None and data_shape[1] != n_var:
            raise ValueError(
                f"Second dimension mismatch: input has {data_shape[1]} columns, "
                f"but var has {n_var} features."
            )
        return True

    for prefix, axis, ndim in _ALIGNED:
        if not path.startswith(prefix):
            continue
        n = n_obs if axis == "obs" else n_var
        _check_ndim(path, data_shape, ndim, n, _ROW[axis])
        if n is None:
            return True
        if data_shape[0] != n:
            raise ValueError(
                f"First dimension mismatch: input has {data_shape[0]} rows, "
                f"but {axis} has {n} {_ROW[axis]}s."
            )
        if ndim == 2 and data_shape[1] != n:
            raise ValueError(
                f"{prefix[:-1]} matrix must be square (n_{axis} × n_{axis}): "
                f"got {data_shape[0]}×{data_shape[1]}, expected {n}×{n}."
            )
        return True

    return False


def validate_dimensions(
    root: Any,
    obj_path: str,
    data_shape: Tuple[int, ...],
    console: Console,
) -> None:
    """Refuse an input whose shape cannot go where `obj_path` puts it.

    A path aligned to an axis is measured against it: X, layers, obsm,
    obsp and obs's columns against obs; varm, varp and var's columns
    against var; raw's var, its columns and raw/varm against raw's own
    variables, and raw/X against obs and them. A column of any dataframe,
    obs's or one in obsm or uns, is also 1-D, as long as the frame, and not
    named as its index. A path none of this covers passes, with a note.

    MuData's own groups (`mod`, `obsmap`, `varmap`), which `check_target`
    lets through, are refused unless the store is a MuData (`check_layout`):
    written into an AnnData store, they leave one anndata cannot read.
    """
    path = norm_path(obj_path).strip("/")
    data_shape = tuple(data_shape)

    # The path as given, which check_layout normalises as above: normalising
    # it twice would refuse "/" outright and judge "/ mod/x" as "mod/x".
    check_layout(root, obj_path)

    column = _validate_column(root, path, data_shape)
    known = _validate_raw(root, path, data_shape) or _validate_aligned(root, path, data_shape)
    if column is not None:
        # obs's, var's and raw/var's columns were measured against their
        # axis, in its words, above; this covers a frame no axis names.
        frame_path, rows = column
        if rows is not None and data_shape[0] != rows:
            raise ValueError(
                f"Row count mismatch: input has {data_shape[0]} rows, but "
                f"'{frame_path}' has {rows} rows."
            )
    elif not known:
        console.print(f"[dim]Note: No dimension validation for path '{literal(path)}'[/]")
