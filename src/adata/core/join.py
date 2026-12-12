"""Dataframe merge planning and lossless source-key blocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Optional, Sequence, Union

import numpy as np

from adata.core.frame import TEXT_BYTES, TEXT_ROWS, _missing, _name_rows
from adata.core.keys import composite_key, row_key
from adata.core.set_index import _check_column, _copyable_namespace, _namespace
from adata.elements import spec
from adata.elements.read import (
    _format_values, categories_dataset, check_row_width, dataframe_columns,
    element_len, resolve_index,
)
from adata.storage import is_dataset, is_group
from adata.util.names import same_file_key


@dataclass(frozen=True)
class FrameJoin:
    path: str
    rows: int
    index: str
    keys: Sequence[str]
    columns: Sequence[str]
    incoming: Sequence[tuple]


def resolve_columns(value: Union[None, str, Sequence[str]], names: Sequence[str], option: str,
                    where: str) -> Optional[tuple]:
    """The key columns `value` names among `names`, in order.

    A sequence names columns exactly. Text that names a column whole is that
    one column, so a header such as `cell,id` or `id ` can be a key; other
    text is a comma-separated list, each part stripped. A part that names
    nothing is refused, with the header's names that hold a comma or edge
    spaces, which only their whole text names.
    """
    if value is None:
        return None
    if isinstance(value, str):
        if value in names:
            return (value,)
        parts = tuple(part.strip() for part in value.split(","))
    else:
        parts = tuple(value)
    if not parts or any(not part for part in parts) or len(set(parts)) != len(parts):
        raise ValueError(f"{option} needs a comma-separated list of distinct, nonempty column names.")
    missing = [part for part in parts if part not in names]
    if missing:
        odd = [name for name in names if "," in name or name != name.strip()]
        hint = ("" if not odd else
                f" A name with a comma or leading or trailing spaces must be given whole, "
                f"as it is written: {', '.join(map(repr, odd))}.")
        raise ValueError(f"{option} names {', '.join(map(repr, missing))}, which {where} does not have.{hint}")
    return parts


def source_frame(root: Any, path: str) -> Any:
    node = root
    for i, part in enumerate(path.split("/")):
        if not is_group(node) or (i and spec.encoding_type(node) not in (None, spec.DICT, spec.ANNDATA, spec.RAW)):
            raise ValueError(f"The parent of {path!r} is not a mapping group.")
        if part not in node:
            raise ValueError(f"No dataframe at {path!r}; --merge needs an existing frame.")
        node = node[part]
    if not is_group(node) or not (spec.encoding_type(node) == spec.DATAFRAME or "column-order" in node.attrs):
        raise ValueError(f"{path!r} is not a dataframe.")
    return node


def plan_join(root: Any, path: str, incoming: Sequence[str], *, on: Union[None, str, Sequence[str]],
              suffix: Optional[str], replace: bool, portable: bool) -> FrameJoin:
    if suffix is not None and replace:
        raise ValueError("--suffix and --replace are mutually exclusive.")
    frame = source_frame(root, path)
    _copyable_namespace(frame, portable)
    index, index_name = resolve_index(frame)
    rows = element_len(index)
    columns = dataframe_columns(frame, index_name)
    keys = resolve_columns(on, (index_name, *columns), "--on", repr(path)) or (index_name,)
    for name in keys:
        _check_column(frame[name], frame, rows)
        if is_group(frame[name]) and "mask" in frame[name] and frame[name]["mask"].dtype.kind != "b":
            raise ValueError("A nullable source key must have a boolean mask.")
    if not incoming:
        raise ValueError("The table has no value columns to merge after excluding its key columns.")
    normal = same_file_key if portable else lambda value: value
    existing = {normal(name): name for name in (index_name, *columns, "__categories")}
    result = list(columns)
    additions = []
    for name in incoming:
        collision = existing.get(normal(name))
        destination = name
        if collision is not None:
            if suffix is not None:
                destination += suffix
            elif not replace or collision != name or name not in columns:
                raise ValueError(f"Incoming column {name!r} clashes with {collision!r}; use --suffix or --replace for data columns.")
        if destination in ("_index", "__categories") or normal(destination) == normal(index_name):
            raise ValueError(f"Incoming column {destination!r} collides with the dataframe index or a reserved member.")
        additions.append((name, destination))
        if not (replace and destination in columns):
            result.append(destination)
    # The existing index may legitimately be named _index; data columns
    # cannot use that reserved name, and index clashes were checked above.
    _namespace(result, portable=portable)
    return FrameJoin(path, rows, index_name, keys, tuple(result), tuple(additions))


def _key_values(obj: Any, frame: Any, lo: int, hi: int) -> list:
    categorical = (is_group(obj) and "codes" in obj) or (is_dataset(obj) and "categories" in obj.attrs)
    if not categorical:
        data = obj["values"] if is_group(obj) else obj
        values = np.asarray(data[lo:hi])
        missing = _missing(values)
        if is_group(obj):
            check_row_width(obj["mask"])
            missing |= np.asarray(obj["mask"][lo:hi], dtype=bool)
        return [None if absent else value for absent, value in zip(missing, _key_strings(values))]
    data = obj["codes"] if is_group(obj) else obj
    check_row_width(data)
    codes = np.asarray(data[lo:hi])
    labels = categories_dataset(obj, frame)
    if np.any(codes >= labels.shape[0]) or (codes.dtype.kind == "i" and np.any(codes < -1)):
        raise ValueError("A source key has an invalid categorical code.")
    codes = codes.astype(np.int64, copy=False)
    valid = np.unique(codes[codes >= 0])
    values = np.asarray(labels[valid]) if valid.size else np.asarray([], dtype=str)
    found = dict(zip(valid.tolist(), [None if absent else value for absent, value in zip(_missing(values), _key_strings(values))]))
    return [found.get(int(code)) for code in codes]


def _key_strings(values: np.ndarray) -> list:
    if values.dtype.kind in "OSUT":
        return [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values]
    return _format_values(values)


def source_keys(root: Any, plan: FrameJoin, *, chunk: int) -> Iterator[tuple]:
    """Lexical keys at stored numeric precision, with missing rows omitted.

    A block of keys holds at most `TEXT_BYTES` of decoded text: a block
    that holds more is read again in fewer rows, and the rows that follow
    keep the smaller block, so long keys narrow the block rather than
    refuse the merge.
    """
    frame = root[plan.path]
    columns = [frame[name] for name in plan.keys]
    most = max(1, min(chunk, TEXT_ROWS) // len(columns))
    step = min(_name_rows(column, frame, "", most) for column in columns)
    lo = 0
    while lo < plan.rows:
        hi = min(lo + step, plan.rows)
        blocks, held = [], 0
        for column in columns:
            values = _key_values(column, frame, lo, hi)
            held += sum(64 + 4 * len(value) for value in values if value is not None)
            if held > TEXT_BYTES:
                break
            blocks.append(values)
        if held > TEXT_BYTES:
            if hi - lo == 1:
                raise ValueError(f"The source key at row {lo + 1:,} holds more than {TEXT_BYTES:,} bytes of text.")
            # Rows of about this width that fit, with room to spare.
            step = max(1, min(hi - lo - 1, (hi - lo) * TEXT_BYTES // (2 * held)))
            continue
        for offset, fields in enumerate(zip(*blocks)):
            key = composite_key(fields)
            if key is not None:
                yield key, row_key(lo + offset)
        lo = hi
