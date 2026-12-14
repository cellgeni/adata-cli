"""Plan and apply a dataframe index change inside a staged store."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import zip_longest
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

from adata.core.frame import (
    TEXT_BYTES, TEXT_ROWS, _rows_array, aligned_frames, label_cost, label_rows, name_blocks, text_layout,
)
from adata.core.keys import SortedRecords, _field_bytes, row_key, row_number
from adata.elements import spec
from adata.elements.read import categories_dataset, dataframe_columns, element_len, resolve_index
from adata.elements.strings import is_string_dtype
from adata.elements.write import set_column_order
from adata.storage import (
    VLEN_ELEMENT_BYTES, RowWriter, copy_attrs, copy_tree, create_dataset,
    is_dataset, is_group, is_zarr_group,
)
from adata.util.names import column_name_problem, same_file_key
from adata.util.path import norm_path

#: What `keys.unique_names` may add to a name: '-' and a 64-bit counter.
SUFFIX_CHARS = 1 + len(str(2**64 - 1))
#: The names anndata keeps for a frame's own members, compared as a file
#: system that ignores case compares them on a Zarr output.
_RESERVED_KEYS = frozenset(same_file_key(name) for name in spec.RESERVED_DATAFRAME_KEYS)
#: Attributes of the column or index a rewritten index replaces that a
#: plain string array does not take: a categorical's, and a masked array's.
_NOT_TEXT_ATTRS = ("categories", "ordered", "na-value")


def _frame(root: Any, path: str) -> Any:
    node = root
    parts = path.split("/")
    for i, part in enumerate(parts):
        raw_parent = i == 1 and parts[0] == "raw"
        if not is_group(node) or (i and not raw_parent and spec.encoding_type(node) not in (None, spec.DICT)):
            raise ValueError(f"The parent of {path!r} is not a mapping group.")
        if part not in node:
            raise ValueError(f"No dataframe at {path!r}.")
        node = node[part]
    if not is_group(node) or not (
        spec.encoding_type(node) == spec.DATAFRAME
        or (path in ("obs", "var", "raw/var") and "column-order" in node.attrs)
    ):
        raise ValueError(f"{path!r} is not a dataframe.")
    return node


def _namespace(names: Sequence[str], *, portable: bool, during: Sequence[str] = ()) -> None:
    """Refuse a frame whose members after the change, `names`, are invalid
    or alike. `during` are members that stay beside them until the change
    is done -- an old index, deleted last -- which must not be a different
    spelling of one of them either: on a file system that ignores case, a
    Zarr output's `BARCODE` and `barcode` are one directory, and deleting
    the old one deleted the new one with it."""
    taken = {}
    for name in names:
        problem = column_name_problem(name)
        if "\x00" in name:
            problem = "a name cannot contain a NUL character"
        if not problem and portable and same_file_key(name) in _RESERVED_KEYS:
            problem = "anndata keeps it, in another case, for a frame's own index and categories"
        if problem:
            raise ValueError(f"Index/column name {name!r} is invalid: {problem}.")
        key = same_file_key(name) if portable else name
        if key in taken:
            raise ValueError(f"Index/column name {name!r} collides with another frame member.")
        taken[key] = name
    for name in during:
        key = same_file_key(name) if portable else name
        if taken.get(key, name) != name:
            raise ValueError(f"Index/column name {taken[key]!r} collides with {name!r}, which the frame "
                             "holds until the change is done, in a Zarr copy.")


def _copyable_namespace(frame: Any, portable: bool) -> None:
    if not portable:
        return
    taken = set()
    for name in frame.keys():
        key = same_file_key(name)
        if key in taken:
            raise ValueError(f"Frame member {name!r} collides with another name in a Zarr copy.")
        taken.add(key)


def _check_column(obj: Any, frame: Any, n: int) -> None:
    arrays = [obj]
    if is_group(obj):
        enc = spec.encoding_type(obj)
        if enc == spec.CATEGORICAL or (enc is None and "codes" in obj):
            arrays = [obj["codes"]]
        elif enc in spec.MASKED_TYPES or (enc is None and "values" in obj and "mask" in obj):
            arrays = [obj["values"], obj["mask"]]
        else:
            raise ValueError("The new index must come from a one-dimensional column.")
    if any(not is_dataset(a) or tuple(a.shape) != (n,) for a in arrays):
        raise ValueError("The new index column must have one value for each frame row.")
    if "categories" in obj.attrs or (is_group(obj) and "codes" in obj):
        if arrays[0].dtype.kind not in "iu":
            raise ValueError("Categorical index codes must be integers.")
        labels = categories_dataset(obj, frame)
        if not is_dataset(labels) or len(labels.shape) != 1:
            raise ValueError("Categorical index labels must be a one-dimensional array.")
        arrays = [labels]
    if any(a.dtype.kind not in "biufcSUTO" or (a.dtype.kind == "O" and not is_string_dtype(a.dtype))
           for a in arrays):
        raise ValueError("The new index must contain text, numeric or boolean labels.")


@dataclass(frozen=True)
class IndexPlan:
    path: str
    column: str
    old_index: str
    keep: Optional[str]
    columns: Sequence[str]
    aligned: Sequence[str]
    owner: Optional[str]
    rows: int
    #: What the widest new label costs held as text (`label_cost`), its
    #: suffix from --make-unique not included.
    cost: int


def plan_index(root: Any, path: str, column: str, *, keep_old: Optional[str],
               drop_old: bool, portable: bool, chunk: int = TEXT_ROWS) -> IndexPlan:
    path = norm_path(path).strip("/")
    if keep_old is not None and drop_old:
        raise ValueError("--keep-old and --drop-old are mutually exclusive.")
    # A MuData axis also participates in global/modality maps. Until those
    # are updated together, even a seemingly local rename is unsafe.
    if "mod" in root and is_group(root["mod"]):
        raise ValueError("set-index does not yet support MuData stores; convert a modality to AnnData first.")
    if not (path in ("obs", "var", "raw/var") or path.startswith(("uns/", "obsm/", "varm/", "raw/varm/"))):
        raise ValueError(f"{path!r} is not an AnnData dataframe path.")
    frame = _frame(root, path)
    # Even a member dropped by the transform exists in the preceding
    # staged copy. Refuse aliases before that copy can overwrite a member.
    _copyable_namespace(frame, portable)
    old, index = resolve_index(frame)
    if column == index:
        raise ValueError(f"{column!r} is already the index of {path!r}; nothing to change.")
    columns = dataframe_columns(frame, index)
    if column not in columns:
        raise ValueError(f"No data column {column!r} in {path!r}.")
    n = element_len(old)
    _check_column(frame[column], frame, n)
    keep = None if drop_old else keep_old if keep_old is not None else ("index" if index == "_index" else index)
    final = ([keep] if keep is not None else []) + [name for name in columns if name != column]
    _namespace([column, *final], portable=portable, during=[index])
    aligned = tuple(str(child.name).strip("/") for child in aligned_frames(root, path))
    for child_path in aligned:
        child = root[child_path]
        _copyable_namespace(child, portable)
        old_child, child_index = resolve_index(child)
        if element_len(old_child) != n:
            raise ValueError(f"Aligned dataframe {child_path!r} has a different row count from {path!r}.")
        _namespace([column, *dataframe_columns(child, child_index)], portable=portable,
                   during=[child_index])
    owner = None
    for mapping, axis in (("obsm/", "obs"), ("varm/", "var"), ("raw/varm/", "raw/var")):
        if path.startswith(mapping):
            if "/" in path[len(mapping):]:
                raise ValueError(f"{path!r} is inside an aligned element, not an independent dataframe.")
            owner = axis
    return IndexPlan(path, column, index, keep, tuple(final), aligned, owner, n,
                     label_cost(frame[column], frame, chunk))


def _labels(root: Any, plan: IndexPlan, chunk: int) -> Iterator[np.ndarray]:
    """The new labels in blocks of whole chunks (`label_rows`), validated
    and made text as anndata's names would hold them."""
    frame = root[plan.path]
    column = frame[plan.column]
    yield from name_blocks(column, frame, rows=label_rows(column, chunk, plan.cost), as_index=True)


def index_records(root: Any, plan: IndexPlan, chunk: int) -> Iterator[tuple]:
    """Validate labels while streaming raw UTF-8 keys to the external sort."""
    row = 0
    for block in _labels(root, plan, chunk):
        for label in block:
            if "\x00" in label:
                raise ValueError(f"New index has a NUL character at row {row + 1:,}.")
            yield _field_bytes(label), row_key(row)
            row += 1


def result_blocks(root: Any, plan: IndexPlan, chunk: int,
                  renamed: Optional[SortedRecords] = None) -> Iterator[np.ndarray]:
    if renamed is None:
        yield from _labels(root, plan, chunk)
        return
    # Unique names are sorted by original row on disk, never as a list of
    # every label. Charge decoded text too, including unusually long names.
    with renamed.read() as records:
        block, held, count = [], 0, 0
        for key, value in records:
            if row_number(key) != count:
                raise ValueError("Index scratch has a missing or repeated row.")
            label = value.decode("utf-8")
            cost = 64 + 4 * len(label)
            if block and (len(block) >= chunk or held + cost > TEXT_BYTES):
                yield np.asarray(block, dtype=object)
                block, held = [], 0
            block.append(label)
            held += cost
            count += 1
        if block:
            yield np.asarray(block, dtype=object)
        if count != plan.rows:
            raise ValueError("Index scratch has a different row count from the frame.")


def check_alignment(root: Any, plan: IndexPlan, blocks: Callable) -> None:
    if plan.owner is None:
        return
    owner = root[plan.owner]
    index, _ = resolve_index(owner)
    expected = (value for block in name_blocks(index, owner) for value in block)
    actual = (value for block in blocks() for value in block)
    marker = object()
    if any(left != right for left, right in zip_longest(expected, actual, fillvalue=marker)):
        raise ValueError(f"The new index of {plan.path!r} differs from its owning axis {plan.owner!r}; set that axis's index instead.")


def copy_for_index(src: Any, dst: Any, paths: Sequence[str], prefix: str = "") -> None:
    """Expose just the edited frames to copy_tree's legacy-frame upgrade.

    Other subtrees still take the storage layer's ordinary copy, including
    HDF5's native matrix copy. A legacy categorical's references must be
    copied with its frame before a column can be promoted or renamed.
    """
    backend = "zarr" if is_zarr_group(dst) else "hdf5"
    copy_attrs(src.attrs, dst.attrs, target_backend=backend)
    for name in src.keys():
        path = prefix + name
        if any(target.startswith(path + "/") for target in paths):
            child = dst.create_group(name)
            copy_for_index(src[name], child, paths, path + "/")
        else:
            copy_tree(src[name], dst, name)


def _write_index(frame: Any, name: str, blocks: Callable, n: int, cost: int) -> None:
    """Write the new names as `frame[name]`, a string array laid out as the
    array it replaces (the column, or the old index) with each write unit
    cut to the rows `cost` lets `RowWriter` hold (`text_layout`), so each
    unit is encoded once. Kept whole, anndata 0.13's shard of a whole
    column was encoded again for every block written into it."""
    old, _ = resolve_index(frame)
    template = frame[name] if name in frame else old
    attrs = {key: value for key, value in template.attrs.items() if key not in _NOT_TEXT_ATTRS}
    backend = "zarr" if is_zarr_group(frame) else "hdf5"
    rows = max(1, TEXT_BYTES // max(1, cost))
    kw = text_layout(_rows_array(template), frame, n, rows, None)
    if name in frame:
        del frame[name]
    target = create_dataset(frame, name, shape=(n,), dtype=str, **kw)
    copy_attrs(attrs, target.attrs, target_backend=backend)
    spec.set_encoding(target, spec.STRING_ARRAY)
    writer = RowWriter(target, budget=rows * int(getattr(target.dtype, "itemsize", 0) or VLEN_ELEMENT_BYTES))
    for block in blocks():
        writer.write(np.asarray(block, dtype=target.dtype))
    writer.flush()


def apply_index(dst: Any, plan: IndexPlan, blocks: Callable, *, rewrite: bool) -> None:
    """`rewrite` is set when --make-unique renamed some labels: every name
    is then written, each up to `SUFFIX_CHARS` longer than its label."""
    cost = plan.cost + 4 * SUFFIX_CHARS if rewrite else plan.cost
    frame = dst[plan.path]
    old, old_name = resolve_index(frame)
    if plan.keep is not None and plan.keep != old_name:
        copy_tree(old, frame, plan.keep)
    # Suitable string columns are already present in the staged copy. Their
    # data stays untouched; promoting them is only a metadata operation.
    selected = frame[plan.column]
    direct = is_dataset(selected) and is_string_dtype(selected.dtype) and "categories" not in selected.attrs
    if rewrite or not direct:
        _write_index(frame, plan.column, blocks, plan.rows, cost)
    for path in plan.aligned:
        child = dst[path]
        _, child_index = resolve_index(child)
        _write_index(child, plan.column, blocks, plan.rows, cost)
        if child_index != plan.column:
            del child[child_index]
        child.attrs["_index"] = plan.column
    if plan.keep != old_name:
        del frame[old_name]
    frame.attrs["_index"] = plan.column
    set_column_order(frame, plan.columns)
