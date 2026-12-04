"""A pandas DataFrame written in the AnnData on-disk spec, column by column.

Only the pickle path uses this: pandas is an optional extra here, and every
other reader builds its columns from numpy arrays and text. Each column is
written as anndata's writer would write it:

* numbers and booleans as arrays, their dtype kept;
* a Categorical as a `categorical`, its categories (text or numbers) and
  order kept;
* pandas' nullable integers and booleans as `nullable-integer` and
  `nullable-boolean`; nullable floats as floats with NaN;
* text as a `string-array`, or a categorical when a value is missing (its
  code -1), which every anndata release from 0.8 reads, where a
  `nullable-string-array` needs 0.11; in obs and var (`categorize=True`)
  text with a repeated value becomes a categorical too, as anndata's
  `strings_to_categoricals` makes it;
* an `object` column by what it holds (`pd.api.types.infer_dtype`): numbers
  as numbers (integers as int64, or uint64 past it, as pandas reads them),
  text as text, anything mixed as text with a warning, but only text,
  numbers and flat lists of them: anything nested deeper is left out, with
  a warning, as its text could double with each level it nests;
* datetimes as ISO text, with a warning. Anything else is left out, with a
  warning.

A column is written under its label, but for one that HDF5 and Zarr cannot
hold as a name: holding `/`, which they read as a path (`/var` would land at
the store's root), or `""`, `.` or `..`, which name the group itself or its
parent. Such a label is renamed (`/` to `_`, `""` to `_`) with a warning,
as `convert` renames a loom's fields.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np

from adata.elements import spec
from adata.elements.write import (
    _codes_dtype,
    set_column_order,
    write_categorical,
    write_dataframe_header,
    write_dense,
    write_masked,
    write_string_array,
)
from adata.util.names import claim, natural_sorted, storable


def write_frame(
    parent: Any,
    name: str,
    df: Any,
    *,
    index: Optional[Sequence[str]] = None,
    categorize: bool = False,
    warnings: Optional[List[str]] = None,
    what: str = "",
) -> Any:
    """`df` as a `dataframe` group `parent[name]`; returns the group.

    `index` replaces the frame's own index, which is written as text. `what`
    names the frame in warnings (`obs`, `uns/pycistopic/metrics`).
    """
    warnings = warnings if warnings is not None else []
    if df.attrs:
        # pandas deep-copies a frame's attrs into each column taken from it,
        # which would cost attrs once per column; nothing here reads them.
        df = df.copy(deep=False)
        df.attrs = {}
    labels = (
        [label_text(v, f"A row of {what or name}") for v in df.index] if index is None else [str(v) for v in index]
    )
    group = write_dataframe_header(parent, name, labels, [])
    written = []
    columns = [label_text(c, f"A column of {what or name}") for c in df.columns]
    for position, key in enumerate(_column_keys(columns, warnings, what or name)):
        if key is None:
            continue
        # By position: a repeated label selects every column it names.
        if write_column(group, key, df.iloc[:, position], categorize=categorize,
                        warnings=warnings, what=f"{what or name}[{key!r}]"):
            written.append(key)
    set_column_order(group, written)
    return group


#: Values written as text by their own short text.
_SCALARS = (str, bytes, bytearray, int, float, complex, bool, type(None), slice, range)


def _is_scalar(value: Any) -> bool:
    return type(value) in _SCALARS or isinstance(value, np.generic) or type(value).__name__ == "NAType"


def flat(value: Any) -> bool:
    """Whether `value` is written as text no longer than what holds it: a
    number or text, or a tuple or list of them. A value nested deeper (or
    an array, a frame, a dict) can hold one part many times over, a tuple
    of the same tuple at each level costing a pickle a few bytes a level,
    and its text would double with each level."""
    return _is_scalar(value) or (type(value) in (tuple, list) and all(_is_scalar(v) for v in value))


def label_text(value: Any, what: str) -> str:
    """A row's or a column's label as text: refused unless `flat`."""
    if not flat(value):
        raise ValueError(f"{what} is labelled by a {type(value).__name__} holding more than text and numbers.")
    return str(value)


def _column_keys(labels: List[str], warnings: List[str], what: str) -> List[Optional[str]]:
    """Each column's name in the store, None for one left out: a label a
    dataframe reserves, or one repeated, is left out with a warning. A label
    HDF5 and Zarr cannot hold as a name is renamed with a warning, to a name
    no other column has: the labels they can hold keep theirs first."""
    keys: List[Optional[str]] = []
    seen = set()
    for label in labels:
        if label in spec.RESERVED_DATAFRAME_KEYS or label in seen:
            warnings.append(f"Not written: {what} column {label!r}, a name a dataframe reserves or repeats.")
            keys.append(None)
        else:
            keys.append(label)
        seen.add(label)
    taken = {key for key in keys if key is not None and storable(key) == key} | set(spec.RESERVED_DATAFRAME_KEYS)
    renamed = []
    for position, key in enumerate(keys):
        if key is not None and storable(key) != key:
            keys[position] = claim(storable(key), taken)
            renamed.append(f"{key!r} as {keys[position]!r}")
    if renamed:
        warnings.append(
            f"Renamed in {what}: {', '.join(renamed)} -- HDF5 and Zarr read '/' in a name "
            "as a path, and '', '.' and '..' as the group itself or its parent."
        )
    return keys


def write_column(
    parent: Any, name: str, column: Any, *, categorize: bool, warnings: List[str], what: str
) -> bool:
    """One pandas Series as a column; False when it is left out."""
    import pandas as pd

    dtype = column.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        if not _categorical(parent, name, np.asarray(column.cat.codes), dtype.categories, dtype.ordered):
            warnings.append(f"Not written: {what}, whose categories are more than text and numbers.")
            return False
        return True
    if isinstance(dtype, pd.BooleanDtype) or (
        isinstance(dtype, pd.api.extensions.ExtensionDtype) and dtype.kind in "iu"
        and not isinstance(dtype, pd.CategoricalDtype)
    ):
        array = column.array
        mask = np.asarray(array.isna() if hasattr(array, "isna") else column.isna(), dtype=bool)
        fill = False if isinstance(dtype, pd.BooleanDtype) else 0
        values = column.to_numpy(dtype=dtype.numpy_dtype, na_value=fill)
        enc = spec.NULLABLE_BOOLEAN if isinstance(dtype, pd.BooleanDtype) else spec.NULLABLE_INTEGER
        write_masked(parent, name, values, mask, enc)
        return True
    if isinstance(dtype, pd.api.extensions.ExtensionDtype) and dtype.kind == "f":
        write_dense(parent, name, column.to_numpy(dtype=dtype.numpy_dtype, na_value=np.nan))
        return True
    if dtype.kind in "biufc":
        write_dense(parent, name, column.to_numpy())
        return True
    if dtype.kind == "M":
        warnings.append(f"{what} holds datetimes; written as ISO text.")
        _text(parent, name, [None if pd.isna(v) else pd.Timestamp(v).isoformat() for v in column],
              categorize=categorize)
        return True
    if dtype.kind in "OSU" or isinstance(dtype, pd.StringDtype):
        inferred = pd.api.types.infer_dtype(column, skipna=True)
        told = False
        if inferred in ("integer", "floating", "mixed-integer-float", "decimal"):
            try:
                values = pd.to_numeric(column, errors="coerce")
            except (OverflowError, ValueError):  # an integer past what any float holds
                warnings.append(f"{what} holds integers past what a float holds; written as text.")
                told = True
            else:
                if inferred == "integer" and values.dtype.kind in "iu":
                    # int64, or uint64 for integers past it: as pandas reads them.
                    write_dense(parent, name, values.to_numpy())
                    return True
                floats = values.to_numpy(dtype=np.float64)
                if inferred in ("integer", "mixed-integer-float") and _rounded(column, floats):
                    warnings.append(f"{what} holds integers no float holds exactly; written as floats, rounded.")
                write_dense(parent, name, floats)
                return True
        if inferred == "boolean" and not column.isna().any():
            write_dense(parent, name, column.to_numpy(dtype=bool))
            return True
        if not all(flat(v) for v in column):
            warnings.append(f"Not written: {what}, which holds more than text, numbers and flat lists of them.")
            return False
        if categorize and not told and inferred not in ("string", "empty", "unicode", "bytes"):
            # In obs and var a column of mixed values is worth a word; in a
            # table of parameters ("lda", 15, True) it is what is expected.
            warnings.append(f"{what} holds {inferred} values; written as text.")
        _text(
            parent, name,
            [None if _missing(v) else (v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v))
             for v in column],
            categorize=categorize,
        )
        return True
    warnings.append(f"Not written: {what}, of dtype {dtype}, which no column encoding holds.")
    return False


def _rounded(column: Any, floats: np.ndarray) -> bool:
    """Whether an integer in `column` is not the float written for it: one
    past 2**53 beside missing values, or past the 64 bits pandas reads
    integers into."""
    for value, written in zip(column, floats):
        if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            if not np.isfinite(written) or int(written) != int(value):
                return True
    return False


def _missing(value: Any) -> bool:
    import pandas as pd

    if not _is_scalar(value):  # pandas would make an array of a list
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _text(parent: Any, name: str, values: List[Optional[str]], *, categorize: bool) -> None:
    present = [v for v in values if v is not None]
    categories = natural_sorted(set(present))
    # A missing value makes a categorical anywhere: as a nullable-string-array
    # it made a converted file anndata 0.8 to 0.10 refuse whole.
    if len(present) < len(values) or (categorize and len(categories) < len(values)):
        lookup = {c: i for i, c in enumerate(categories)}
        write_categorical(parent, name, [lookup.get(v, -1) if v is not None else -1
                                         for v in values], categories)
        return
    write_string_array(parent, name, np.asarray(values, dtype=object))


def _categorical(parent: Any, name: str, codes: np.ndarray, categories: Any, ordered: bool) -> bool:
    """A Categorical as a `categorical`; False, writing nothing, when a
    category is not `flat`."""
    values = np.asarray(categories)
    if values.dtype.kind in "biuf":
        group = parent.create_group(name)
        spec.set_encoding(group, spec.CATEGORICAL)
        group.attrs["ordered"] = bool(ordered)
        write_dense(group, "categories", values)
        write_dense(group, "codes", codes.astype(_codes_dtype(len(values))))
        return True
    if not all(flat(v) for v in values):
        return False
    write_categorical(parent, name, codes, [str(v) for v in values], ordered=bool(ordered))
    return True
