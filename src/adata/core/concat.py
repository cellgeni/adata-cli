"""Concatenating AnnData stores on disk, along the obs axis.

Mirrors the useful core of `anndata.experimental.concat_on_disk`: inputs are
streamed a block of rows at a time and written straight into the output, so
peak memory is set by the block size rather than by the total size of the
inputs. Inputs are opened as they are needed, a bounded number at a time
(`_Inputs`), so neither file descriptors nor memory grow with how many there
are.

Columns of the concatenated axis follow `join`, in obs and in obsm's
dataframes alike; elements of the alternative axis (var's columns, varm,
varp) and of uns follow a `merge` strategy, since there is no single correct
way to reconcile values that differ between inputs.
"""

from __future__ import annotations

import errno
import hashlib
import os
import tempfile
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import h5py
import numpy as np
from rich.console import Console

from adata.core.info import axis_len
from adata.core.subset import _open_output_limit, _stored_size, aligned_rows
from adata.core.select import read_names
from adata.elements import spec
from adata.elements.read import (
    categories_dataset,
    dataframe_columns,
    decode_str_array,
    read_str_all,
    read_str_chunk,
    read_whole,
    is_ordered,
    resolve_index,
)
from adata.elements.write import (
    ensure_anndata_skeleton,
    set_column_order,
    set_shape_attr,
    write_categorical,
    write_dataframe_header,
    write_dense,
    write_masked,
    write_mapping,
    write_string_array,
)
from adata.elements.strings import is_string_dtype
from adata.storage import (
    RowWriter,
    row_bands,
    copy_tree,
    create_dataset,
    dataset_create_kwargs,
    entry_read_size,
    fit_chunks,
    is_dataset,
    is_zarr_group,
    widened_bytes,
    Store,
    is_group,
    detect_backend,
    open_store,
    zarr_format_of,
)
from adata.util.markup import literal
from adata.util.names import column_name_problem, natural_sorted, same_file_key
from adata.util.staging import (
    SCRATCH_TAG,
    check_free_space,
    disk_size,
    scratch_file,
    staged_outputs,
)

MERGE_STRATEGIES = ("same", "unique", "first", "only")
#: What the CLI accepts. "drop" is the default and maps to no merge at all.
MERGE_CHOICES = ("drop",) + MERGE_STRATEGIES

#: What an outer join puts in a dense matrix's cells that an input has no
#: value for, as `anndata.concat` does: a gene the input did not measure is
#: missing, not measured at zero. Sparse matrices leave them out, so they
#: read as zeros, as in anndata.
DEFAULT_FILL_VALUE = float("nan")

#: How many inputs concat holds open at once: 64, or a quarter of the file
#: descriptor limit if that is fewer, as split caps its open outputs. Beyond
#: that, inputs are closed and opened again as they are needed. Each open
#: HDF5 input costs about a megabyte, so the limit is not left to grow with
#: the descriptor limit, which a cluster may set in the thousands.
MAX_OPEN_INPUTS = min(64, _open_output_limit())


# ---------------------------------------------------------------------------
# inputs


class _Inputs:
    """The input stores, opened as they are needed, at most
    `MAX_OPEN_INPUTS` of them at once.

    Opening every input up front and holding all of them to the end ran out
    of file descriptors at about 253 HDF5 inputs under macOS's default limit
    (about 1,020 on Linux), and each open input's caches made memory grow
    with the number of inputs whatever --chunk was. An input is opened when
    it is next needed, and another closed to make room: the one used most
    recently. Every pass over the inputs goes from the first to the last, so
    the next pass then finds the first ones still open, where closing the
    one used longest ago would close each input just before it is needed.

    So an object read from an input stays valid only until another input is
    opened: code that comes back to an input looks its element up again,
    through `get`, `each` or a `_Column`, rather than holding on to it.
    """

    def __init__(self, files: Sequence[Path]) -> None:
        self.files = list(files)
        self._open: "OrderedDict[int, Store]" = OrderedDict()

    def __len__(self) -> int:
        return len(self.files)

    def __enter__(self) -> "_Inputs":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(suppress=exc_type is not None)

    def root(self, i: int) -> Any:
        store = self._open.get(i)
        if store is not None:
            self._open.move_to_end(i)
            return store.root
        while len(self._open) >= max(1, MAX_OPEN_INPUTS):
            self._open.popitem(last=True)[1].close()
        store = self._open[i] = _open_input(self.files[i])
        return store.root

    def get(self, i: int, path: str) -> Optional[Any]:
        """Input `i`'s element at `path`, or None if it has none."""
        root = self.root(i)
        return root[path] if path in root else None

    def each(self, path: str) -> Iterator[Optional[Any]]:
        """Each input's element at `path` in turn, None where it has none."""
        for i in range(len(self)):
            yield self.get(i, path)

    def keys(self, i: int, path: str) -> List[str]:
        """The members of input `i`'s group at `path`; none if it lacks it."""
        group = self.get(i, path)
        return list(group.keys()) if group is not None else []

    def close(self, suppress: bool = False) -> None:
        while self._open:
            self._open.popitem(last=False)[1].close(suppress=suppress)


def _open_input(path: Path) -> Store:
    try:
        return open_store(path, "r")
    except OSError as error:
        if error.errno != errno.EMFILE:
            raise
        raise OSError(
            f"Could not open '{path}': too many files are open. concat holds "
            f"at most {MAX_OPEN_INPUTS} inputs open at once, but the process "
            "has no descriptors left for them; raise its limit with `ulimit -n`."
        ) from error


class _Column:
    """One dataframe column across the inputs, looked up afresh on each pass.

    Iterating gives `(column, frame)` for each input in turn: `column` is
    None where the input lacks it, and `frame` is the dataframe it belongs
    to, which an anndata 0.7 categorical needs to find its categories.
    """

    def __init__(self, inputs: _Inputs, frame: str, name: str) -> None:
        self.inputs, self.frame, self.name = inputs, frame, name

    def __iter__(self) -> Iterator[Tuple[Optional[Any], Any]]:
        for i in range(len(self.inputs)):
            frame = self.inputs.get(i, self.frame)
            present = frame is not None and self.name in frame
            yield (frame[self.name] if present else None), frame

    def present(self) -> Iterator[Tuple[Any, Any]]:
        """`(column, frame)` for the inputs that have the column."""
        return ((column, frame) for column, frame in self if column is not None)


# ---------------------------------------------------------------------------
# indices


def _index_union(per_input: Sequence[List[str]]) -> List[str]:
    """Union of indices, in order of first appearance."""
    seen: Dict[str, None] = {}
    for names in per_input:
        for name in names:
            seen.setdefault(name, None)
    return list(seen)


def _index_intersection(per_input: Sequence[List[str]]) -> List[str]:
    """Intersection of indices, ordered by the first input."""
    common = set(per_input[0])
    for names in per_input[1:]:
        common &= set(names)
    return [name for name in per_input[0] if name in common]


def _var_union(per_input: Sequence[List[str]]) -> List[str]:
    """An outer join's var, in the order anndata gives it.

    anndata unions the inputs' indexes with pandas, which keeps the order
    when every input has the same var in the same order and sorts the union
    otherwise; an input with no variables has no say. First appearance, as
    an earlier version used, put the same genes in another order, so code
    aligning by position against an anndata-made reference saw another
    matrix.
    """
    named = [names for names in per_input if names]
    if not named:
        return []
    if all(names is named[0] or names == named[0] for names in named[1:]):
        return list(named[0])
    return sorted(_index_union(named))


def _column_map(source: List[str], target: List[str]) -> np.ndarray:
    """Map each source position to its target position, or -1 if dropped."""
    lookup = {name: i for i, name in enumerate(target)}
    return np.fromiter(
        (lookup.get(name, -1) for name in source), dtype=np.int64, count=len(source)
    )


def _per_var_list(var_names: List[List[str]], compute: Callable[[List[str]], Any]) -> List[Any]:
    """`compute(names)` for each input, once for inputs sharing a var list."""
    done: Dict[int, Any] = {}
    for names in var_names:
        if id(names) not in done:
            done[id(names)] = compute(names)
    return [done[id(names)] for names in var_names]


def _apply_index_unique(
    names: List[str], key: Optional[str], delimiter: Optional[str]
) -> List[str]:
    if delimiter is None or key is None:
        return names
    return [f"{name}{delimiter}{key}" for name in names]


def _read_axes(
    inputs: _Inputs, input_keys: List[str], index_unique: Optional[str]
) -> Tuple[List[List[str]], List[int], List[str], List[Optional[int]]]:
    """Each input's var names, obs count and Zarr version, and the output's
    obs names, reading the inputs one at a time.

    Inputs with the same var names share one list. An atlas's inputs
    usually do, and a copy each made memory grow by a gene list per input.
    """
    shared: Dict[Tuple[str, ...], List[str]] = {}
    var_names: List[List[str]] = []
    obs_counts: List[int] = []
    formats: List[Optional[int]] = []
    target_obs: List[str] = []
    for i, key in enumerate(input_keys):
        root = inputs.root(i)
        names = read_names(root, "var")
        var_names.append(shared.setdefault(tuple(names), names))
        obs_counts.append(axis_len(root, "obs"))
        formats.append(zarr_format_of(root))
        target_obs.extend(_apply_index_unique(read_names(root, "obs"), key, index_unique))
    return var_names, obs_counts, target_obs, formats


def _resolve_keys(
    files: Sequence[Path], keys: Optional[Sequence[str]]
) -> List[str]:
    """Name each input, defaulting to its filename stem.

    Keys must be distinct: `--label` writes them as categorical categories,
    which have to be unique, and `--index-unique` uses them to disambiguate obs
    names. Duplicates would otherwise produce an output that reports success
    but cannot be read back.
    """
    if keys is None:
        resolved = [f.stem if f.suffix else f.name for f in files]
        duplicates = _duplicates(resolved)
        if duplicates:
            raise ValueError(
                f"Inputs in different directories share the filename(s) "
                f"{', '.join(duplicates)}, so the default keys are not unique. "
                "Pass --keys to name them explicitly."
            )
        return resolved

    if len(keys) != len(files):
        raise ValueError(
            f"--keys has {len(keys)} entries but {len(files)} inputs were given."
        )
    duplicates = _duplicates(keys)
    if duplicates:
        raise ValueError(
            f"--keys must be unique; repeated: {', '.join(duplicates)}."
        )
    return list(keys)


def _refuse_repeated_var_names(files: Sequence[Path], var_names: List[List[str]]) -> None:
    """Refuse inputs whose var names repeat, naming them.

    Inputs are aligned by var name, so a name that occurs twice sends two
    source columns to one target column: CSR wrote both entries into it,
    dense kept the last, and an outer join lost a variable, all with exit 0.
    anndata.concat refuses the same inputs.
    """
    checked = set()
    for path, names in zip(files, var_names):
        if id(names) in checked:
            continue
        checked.add(id(names))
        repeated = _duplicates(names)
        if not repeated:
            continue
        shown = ", ".join(repeated[:10])
        if len(repeated) > 10:
            shown += f" and {len(repeated) - 10:,} more"
        raise ValueError(
            f"'{path}' repeats var names: {shown}. concat matches inputs by "
            "var name, so each name must be unique. Make them unique first, "
            "e.g. with anndata's var_names_make_unique()."
        )


def _duplicates(values: Sequence[str]) -> List[str]:
    seen: Dict[str, int] = {}
    for value in values:
        seen[value] = seen.get(value, 0) + 1
    return sorted(v for v, n in seen.items() if n > 1)


# ---------------------------------------------------------------------------
# merge strategies


def _merge_choice(values: Iterable[Any], strategy: Optional[str]) -> Optional[int]:
    """Which input's value of an element to keep, or None to drop it.

    The strategies match anndata's: "same" keeps a value only when every
    input agrees, "unique" when there is exactly one distinct value among
    those present, "first" takes the earliest present, and "only" keeps it
    when exactly one input has it at all.

    `values` is read lazily and at most two are held at once, a reference
    and the one compared with it, so that comparing an element across many
    inputs does not hold every input's copy; and the reading stops as soon
    as the answer is known.
    """
    if strategy is None:
        return None
    if strategy not in MERGE_STRATEGIES:
        raise ValueError(
            f"Unknown merge strategy {strategy!r}. "
            f"Choose from: {', '.join(MERGE_STRATEGIES)}"
        )
    chosen: Optional[int] = None
    reference: Any = _MISSING
    for i, value in enumerate(values):
        if value is _MISSING:
            if strategy == "same":
                return None
            continue
        if chosen is None:
            if strategy == "first":
                return i
            chosen, reference = i, value
        elif strategy == "only" or not _equal(value, reference):
            return None
    return chosen


def _merge_values(values: Iterable[Any], strategy: Optional[str]) -> Tuple[bool, Any]:
    """Reconcile one element's value across inputs: `(keep, value)`, as
    `_merge_choice` decides it."""
    values = list(values)
    chosen = _merge_choice(values, strategy)
    return (chosen is not None), (values[chosen] if chosen is not None else None)


class _Missing:
    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<missing>"


_MISSING = _Missing()


class _Present:
    """Stands for a column whose value was not read, only its presence."""

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<present>"


_PRESENT = _Present()


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, _Incomparable) or isinstance(b, _Incomparable):
        return False
    try:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.array_equal(np.asarray(a), np.asarray(b))
        return bool(a == b)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# obs columns


def _column_kind(obj: Any) -> str:
    """Classify a column by how it must be concatenated.

    A dataset with a `categories` attribute is a categorical as anndata 0.7
    wrote it: the dataset holds the codes and the attribute points at the
    labels. Taking it for a plain integer column mixed codes from different
    category sets.
    """
    enc = spec.encoding_type(obj)
    if enc == spec.CATEGORICAL or (is_group(obj) and "codes" in obj):
        return "categorical"
    if is_dataset(obj) and "categories" in obj.attrs:
        return "categorical"
    if enc in spec.MASKED_TYPES or (is_group(obj) and "values" in obj):
        return "masked"
    if is_dataset(obj):
        return "string" if is_string_dtype(obj.dtype) else "numeric"
    return "other"


def _masked_encoding(obj: Any) -> str:
    """A `values`/`mask` group's encoding, inferred from its values if untagged."""
    enc = spec.encoding_type(obj)
    if enc in spec.MASKED_TYPES:
        return enc
    dtype = obj["values"].dtype
    if is_string_dtype(dtype):
        return spec.NULLABLE_STRING_ARRAY
    return spec.NULLABLE_BOOLEAN if dtype.kind == "b" else spec.NULLABLE_INTEGER


def _family(obj: Any) -> str:
    """What a column holds, whatever its encoding: categories, text or numbers."""
    kind = _column_kind(obj)
    if kind == "masked":
        return "text" if _masked_encoding(obj) == spec.NULLABLE_STRING_ARRAY else "number"
    return {"string": "text", "numeric": "number"}.get(kind, kind)


def _codes(col: Any) -> Any:
    """A categorical's codes: its `codes` member, or the 0.7 dataset itself."""
    return col["codes"] if is_group(col) else col


def _categories(col: Any, frame: Any = None) -> np.ndarray:
    """A categorical's categories in their stored dtype: numbers stay numbers,
    and text is decoded to str, whichever backend spelled it. Read through
    `read_whole`, which reads text stored at a fixed width a byte budget at
    a time, as every text column here is read."""
    values = read_whole(categories_dataset(col, frame))
    if is_string_dtype(values.dtype):
        return np.asarray(decode_str_array(values).tolist(), dtype=object)
    return values


def _ordered(col: Any, frame: Any = None) -> bool:
    """Whether a categorical is ordered. anndata 0.7 kept the flag on the
    categories dataset rather than on the codes."""
    if is_group(col):
        return is_ordered(col)
    return is_ordered(col) or is_ordered(categories_dataset(col, frame))


def _category_labels(per_input: List[np.ndarray]) -> List[np.ndarray]:
    """Category sets cast to one dtype: their own when they are all numbers,
    or all booleans; text otherwise, the one form every value has. An empty
    set has no say: anndata writes an all-missing categorical's categories
    as float64, and this tool as text."""
    voters = [c for c in per_input if c.size]
    kinds = {c.dtype.kind for c in voters}
    if kinds and kinds <= set("iuf"):
        dtype = np.result_type(*[c.dtype for c in voters])
        return [c.astype(dtype) for c in per_input]
    if kinds == {"b"}:
        return [c.astype(bool) for c in per_input]
    return [
        c if c.dtype == object else np.asarray(decode_str_array(c).tolist(), dtype=object)
        for c in per_input
    ]


def _natural_order(values: List[Any], dtype: np.dtype) -> List[Any]:
    """`values` as natsort orders them: numbers by value, text naturally."""
    return sorted(values) if dtype.kind in "biuf" else natural_sorted(values)


def _merged_categories(
    labels: List[np.ndarray], ordered: List[bool], first_kept: bool = True
) -> Tuple[np.ndarray, bool]:
    """A merged categorical's categories, and whether it stays ordered, as
    anndata decides them.

    Unordered, the first input's categories keep their order when they
    already hold every input's and needed no cast (`first_kept`: integer
    categories meeting float ones are recast, and pandas then reorders
    them); otherwise the union is natsorted, as anndata sorts it. First appearance, as an earlier version
    used, gave other codes and another plotting order than anndata.concat.

    Ordered only when every input with categories is ordered and has the
    same ones in the same order. Otherwise the first input's order was kept,
    silently reversing what another input's meant; anndata gives up the
    order (plain values), and so the union is written unordered.
    """
    dtype = labels[0].dtype if labels else np.dtype(object)
    # Hash lookup, not list membership. `if category not in categories` on a
    # list is O(k) per probe and so O(k^2) over the union -- around 2 million
    # string comparisons at 1024 categories, and 5 billion at 100k. It reads
    # the same number of bytes either way, so only a comparison count sees it.
    union: Dict[Any, None] = {}
    for source in labels:
        for category in source.tolist():
            union.setdefault(category, None)
    if any(ordered):
        stated = [(c, o) for c, o in zip(labels, ordered) if c.size]
        if stated and all(
            o and c.size == len(union) and np.array_equal(c, stated[0][0]) for c, o in stated
        ):
            return stated[0][0], True
    elif first_kept and labels and labels[0].size == len(union):
        return labels[0], False
    return np.asarray(_natural_order(list(union), dtype), dtype=dtype), False


def _concat_categorical(
    parent: Any, name: str, column: _Column, lengths: List[int], console: Console
) -> None:
    """Concatenate categorical columns, unioning their category sets.

    Inputs rarely share a category order, so codes are remapped rather than
    concatenated directly. A row from an input lacking the column gets code
    -1, which anndata reads back as a missing value. Categories keep their
    dtype: integer categories stay integers rather than becoming '1', '2'.
    """
    labels: List[np.ndarray] = []
    ordered: List[bool] = []
    for col, frame in column.present():
        labels.append(_categories(col, frame))
        ordered.append(_ordered(col, frame))
    stored = [c.dtype for c in labels]
    labels = _category_labels(labels)
    categories, keeps_order = _merged_categories(
        labels, ordered, first_kept=bool(labels) and stored[0] == labels[0].dtype
    )
    if any(ordered) and not keeps_order:
        console.print(
            f"[yellow]Column {literal(repr(name))}: the inputs disagree on its category order, "
            "so it is written unordered (anndata keeps no order either).[/]"
        )
    lookup = {category: i for i, category in enumerate(categories.tolist())}

    codes = np.full(sum(lengths), -1, dtype=np.int64)
    offset = 0
    source_labels = iter(labels)
    for (col, _), length in zip(column, lengths):
        if col is not None:
            source = next(source_labels).tolist()
            remap = np.array([lookup[c] for c in source] + [-1], dtype=np.int64)
            source_codes = np.asarray(_codes(col)[...], dtype=np.int64)
            source_codes[(source_codes < 0) | (source_codes >= len(source))] = len(source)
            codes[offset : offset + length] = remap[source_codes]
        offset += length

    write_categorical(parent, name, codes, categories, ordered=keeps_order)


def _concat_numbers(
    parent: Any, name: str, column: _Column, lengths: List[int]
) -> None:
    """Concatenate number columns, plain or nullable, as pandas does.

    A nullable input makes the result nullable: int64 with Int64 is Int64,
    bool with boolean is boolean, and Int64 with boolean promotes to Int64,
    as numpy promotes bool to int. A column missing from some input needs a
    way to say "absent", as `_write_numbers` gives it.
    """
    kinds = [
        (_column_kind(c), (c["values"] if _column_kind(c) == "masked" else c).dtype)
        for c, _ in column.present()
    ]
    nullable = any(kind == "masked" for kind, _ in kinds)
    dtype = np.result_type(*[d for _, d in kinds])
    gaps = nullable or len(kinds) < len(lengths)

    total = sum(lengths)
    values = np.zeros(total, dtype=dtype)
    missing = np.ones(total, dtype=bool)
    offset = 0
    for (col, _), length in zip(column, lengths):
        if col is not None:
            if _column_kind(col) == "masked":
                values[offset : offset + length] = np.asarray(col["values"][...], dtype=dtype)
                missing[offset : offset + length] = np.asarray(col["mask"][...], dtype=bool)
            else:
                values[offset : offset + length] = np.asarray(col[...], dtype=dtype)
                missing[offset : offset + length] = False
        offset += length

    _write_numbers(parent, name, values, missing, nullable=nullable, gaps=gaps)


def _write_numbers(
    parent: Any, name: str, values: np.ndarray, missing: np.ndarray, *, nullable: bool, gaps: bool
) -> None:
    """Write a number column whose rows `missing` has no value for.

    Without `gaps` (nothing missing, nothing nullable) as it is. Otherwise
    as pandas pads a column: booleans become nullable-boolean; integers a
    nullable integer if an input was one, else float with NaN; floats,
    which have no nullable encoding, hold the missing values as NaN.
    """
    dtype = values.dtype
    if not gaps:
        write_dense(parent, name, values)
    elif dtype.kind == "b":
        write_masked(parent, name, values, missing, spec.NULLABLE_BOOLEAN)
    elif dtype.kind in "iu" and nullable:
        write_masked(parent, name, values, missing, spec.NULLABLE_INTEGER)
    elif dtype.kind in "iufc":
        values = values.astype(np.float64) if dtype.kind in "iu" else values.copy()
        values[missing] = np.nan
        write_dense(parent, name, values)
    else:
        write_dense(parent, name, values)


def _text(col: Any, frame: Any) -> Tuple[np.ndarray, np.ndarray]:
    """A text-like column as `(values, missing)`: str values, and True where
    a categorical's code is -1 or a nullable column's mask is set."""
    kind = _column_kind(col)
    if kind == "categorical":
        # Rendered as text, numeric categories too: this column is meeting
        # text in another input.
        labels = decode_str_array(_categories(col, frame))
        codes = np.asarray(_codes(col)[...], dtype=np.int64)
        missing = (codes < 0) | (codes >= len(labels))
        table = np.append(labels.astype(object), "")
        return table[np.where(missing, len(labels), codes)], missing
    if kind == "masked":
        values = decode_str_array(read_whole(col["values"])).astype(object)
        return values, np.asarray(col["mask"][...], dtype=bool)
    # Whole, but at a fixed width a budget at a time: a column stored
    # 100,000 bytes wide, its values however short, cost that for every row.
    values = decode_str_array(read_whole(col)).astype(object)
    return values, np.zeros(len(values), dtype=bool)


def _concat_text(
    parent: Any, name: str, column: _Column, lengths: List[int]
) -> None:
    """Concatenate text columns, whatever mix of plain strings, categoricals
    and nullable strings encodes them, keeping every missing value missing:
    an input's own (code -1, a set mask) and the rows of inputs that lack
    the column. Rendering them all as strings, as an earlier version did,
    turned the missing values into empty strings."""
    total = sum(lengths)
    values = np.empty(total, dtype=object)
    values[:] = ""
    missing = np.ones(total, dtype=bool)
    na_values: List[Optional[str]] = []
    offset = 0
    for (col, frame), length in zip(column, lengths):
        if col is not None:
            values[offset : offset + length], missing[offset : offset + length] = _text(col, frame)
            if _is_nullable_text(col):
                na_values.append(_na_value(col))
        offset += length
    _write_text(parent, name, values, missing, nullable=bool(na_values),
                na_value=_merged_na_value(na_values))


def _is_nullable_text(col: Any) -> bool:
    return _column_kind(col) == "masked" and _masked_encoding(col) == spec.NULLABLE_STRING_ARRAY


def _na_value(col: Any) -> Optional[str]:
    """A nullable-string-array's `na-value` attribute, or None if it has
    none: "NaN" for pandas' `str` (NaN for a missing value), "NA" or none
    for its `string` (pd.NA)."""
    value = spec.decode_attr(col.attrs.get("na-value", None))
    return None if value is None else str(value)


def _merged_na_value(na_values: Sequence[Optional[str]]) -> Optional[str]:
    """The `na-value` of nullable strings concatenated: theirs when they
    agree; otherwise "NA", as pandas makes a `string` of `str` meeting
    `string`. Plain strings and categoricals have no say: pandas keeps the
    nullable strings' kind when they meet either."""
    if len(set(na_values)) == 1:
        return na_values[0]
    return "NA" if na_values else None


def _write_text(
    parent: Any,
    name: str,
    values: np.ndarray,
    missing: np.ndarray,
    *,
    nullable: bool,
    na_value: Optional[str] = None,
) -> None:
    """Write a concatenated text column, choosing the encoding that holds it.

    The one place that choice is made. With nothing missing: plain strings.
    With missing values: a nullable-string-array if an input already used
    that encoding, so its readers need anndata 0.11 or later anyway; else a
    categorical whose missing rows have code -1, with categories in natural
    order. That is what anndata itself writes for a text column with missing
    values, and every release reads it, where 0.8, 0.9 and 0.10 cannot open
    a file holding a nullable-string-array at all.

    A nullable-string-array keeps its inputs' `na-value` (`_merged_na_value`).
    Written without it, anndata 0.13's pandas `str` column, whose missing
    value is NaN, read back as `string`, whose missing value is pd.NA, where
    anndata.concat keeps `str`; a comparison with a missing entry then gives
    NA rather than False.
    """
    if nullable:
        values = values.copy()
        values[missing] = ""
        write_masked(parent, name, values, missing, spec.NULLABLE_STRING_ARRAY, na_value=na_value)
    elif missing.any():
        # Coded through np.unique, so the Python work is per category, not
        # per row.
        distinct, inverse = np.unique(values[~missing], return_inverse=True)
        categories = natural_sorted(distinct.tolist())
        rank = {c: i for i, c in enumerate(categories)}
        codes = np.full(len(values), -1, dtype=np.int64)
        codes[~missing] = np.array([rank[c] for c in distinct.tolist()], dtype=np.int64)[inverse]
        write_categorical(parent, name, codes, categories)
    else:
        write_string_array(parent, name, values)


def _concat_obs_column(
    parent: Any,
    name: str,
    column: _Column,
    lengths: List[int],
    console: Console,
) -> bool:
    """Write one concatenated annotation column. Returns whether it was kept."""
    kinds = [(_family(c), _column_kind(c)) for c, _ in column.present()]
    families = {family for family, _ in kinds}
    # Text meeting nullable numbers is kept as text, the numbers rendered and
    # their mask kept; meeting plain numbers it is dropped below. Both as
    # before, since anndata cannot write either mix itself.
    nullable_numbers = all(kind == "masked" for family, kind in kinds if family == "number")

    if families == {"categorical"}:
        _concat_categorical(parent, name, column, lengths, console)
    elif families == {"number"}:
        _concat_numbers(parent, name, column, lengths)
    elif families <= {"text", "categorical", "number"} and nullable_numbers:
        _concat_text(parent, name, column, lengths)
    else:
        console.print(
            f"[yellow]Dropping column {literal(repr(name))}: "
            f"cannot concatenate encodings {literal(str(sorted({kind for _, kind in kinds})))}[/]"
        )
        return False
    return True


# ---------------------------------------------------------------------------
# matrices


def _matrix_kind(obj: Any) -> str:
    enc = spec.encoding_type(obj)
    if enc in spec.SPARSE_TYPES:
        return enc
    if is_dataset(obj):
        return "dense"
    return "other"


def _widen_to_hold(dtype: np.dtype, largest: int) -> np.dtype:
    """`dtype`, or the narrowest of int32/int64 wider than it that holds `largest`."""
    dtype = np.dtype(dtype)
    if largest <= np.iinfo(dtype).max:
        return dtype
    for candidate in (np.int32, np.int64):
        if largest <= np.iinfo(candidate).max:
            return np.dtype(np.result_type(dtype, candidate))
    return np.dtype(np.int64)


def _concat_index_dtypes(
    sources: Iterable[Any], n_minor: int
) -> Tuple[np.dtype, np.dtype]:
    """The `indices` and `indptr` dtypes for a concatenation of `sources`.

    The widest the inputs used, so int32 inputs give an int32 output rather
    than the int64 every output used to get. That is widened only when the
    result could not be addressed otherwise: `indices` must reach the
    output's minor dimension, and `indptr` its total nonzero count, which is
    known before writing as the sum of the inputs'. Both are checked against
    the chosen dtype's own limit, not int32's, since the spec allows
    narrower index arrays and an int16 `indptr` would otherwise wrap.
    `sources` is read once, so it may be a lazy pass over the inputs.
    """
    indices: List[np.dtype] = []
    indptr: List[np.dtype] = []
    nnz = 0
    for source in sources:
        indices.append(source["indices"].dtype)
        indptr.append(source["indptr"].dtype)
        nnz += int(source["data"].shape[0])
    return (
        _widen_to_hold(np.result_type(*indices), n_minor),
        _widen_to_hold(np.result_type(*indptr), nnz),
    )


def _write_indptr(
    group: Any, indptr: np.ndarray, dtype: np.dtype, template: Any
) -> None:
    from adata.core.subset import _sparse_dataset

    values = np.asarray(indptr, dtype=np.int64).astype(dtype, copy=False)
    _sparse_dataset(group, "indptr", dtype, values.size, template)[:] = values


def _sparse_group(dst_parent: Any, name: str, enc: str, shape: Tuple[int, int]) -> Any:
    group = dst_parent.create_group(name)
    spec.set_encoding(group, enc)
    set_shape_attr(group, shape)
    return group


def _entries_per_block(nnz: int, n_major: int, chunk_rows: int) -> int:
    """How many stored entries make a block: as many as `chunk_rows` rows
    hold on average, so a sparse matrix read by entries costs about what one
    read by rows does."""
    return max(1, chunk_rows) * max(1, -(-nnz // max(1, n_major)))


def _input_entry_bytes(source: Any, dtype: Any = None) -> int:
    """What an entry of a block holds at the peak of its reads.

    `indices` is read first and widened to int64, both copies live during the
    copy (`widened_bytes`); then `data` is read beside the widened indices,
    counted at the output's `dtype` when that is wider. Counted at 8 bytes
    alone, int32 indices beside one-byte data peaked at 12 bytes an entry
    where 9 were allowed for.
    """
    data = source["data"].dtype
    values = max(data.itemsize, np.dtype(dtype).itemsize if dtype is not None else 0)
    return max(widened_bytes(source["indices"].dtype, np.int64), 8 + values)


def _csr_row_blocks(indptr: np.ndarray, chunk_rows: int, entry_bytes: int) -> Iterator[Tuple[int, int]]:
    """Coalesce small CSR row reads without changing a large row's sort.

    A block still owns whole rows, so column remapping can sort each row
    once. Only add rows while their entries fit the read floor. Empty rows
    count against a separate pointer/count allowance: a long empty tail
    must not create a whole-axis count or arange temporary.
    """
    if chunk_rows < 1:
        raise ValueError("--chunk must be at least 1.")
    floor = entry_read_size(1, entry_bytes=entry_bytes)
    row_limit = max(chunk_rows, entry_read_size(1, entry_bytes=32))
    start, rows = 0, len(indptr) - 1
    while start < rows:
        end = min(start + chunk_rows, rows)
        if int(indptr[end]) - int(indptr[start]) < floor:
            stop = int(np.searchsorted(indptr, int(indptr[start]) + floor, side="right")) - 1
            end = max(end, min(stop, start + row_limit, rows))
        yield start, end
        start = end


def _concat_sparse(
    dst_parent: Any,
    name: str,
    inputs: _Inputs,
    path: str,
    col_maps: List[np.ndarray],
    n_rows: int,
    n_cols: int,
    chunk_rows: int,
) -> None:
    """Concatenate CSR matrices row-wise, remapping columns as they stream.

    Absent columns need no fill: a sparse matrix's zeros are implicit, so
    dropped entries simply do not appear in the output. An input whose var
    order differs from the target's has its rows re-sorted by target column,
    so the output stays canonical; appending them in source order wrote
    column indices out of order within a row.
    """
    from adata.core.subset import _append, _growable_like

    group = _sparse_group(dst_parent, name, spec.CSR_MATRIX, (n_rows, n_cols))
    dtype = np.result_type(*[s["data"].dtype for s in inputs.each(path)])
    index_dtype, pointer_dtype = _concat_index_dtypes(inputs.each(path), n_cols)
    template = inputs.get(0, path)
    out_data = _growable_like(group, "data", dtype, template["data"])
    out_indices = _growable_like(group, "indices", index_dtype, template["indices"])
    # One int64 array for the row pointers. A Python list of int objects
    # took 36 to 40 bytes a row against 8: 400 MB at 10M cells.
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    row = nnz = 0

    for i, col_map in enumerate(col_maps):
        source = inputs.get(i, path)
        src_indptr = np.asarray(source["indptr"][...], dtype=np.int64)
        src_data, src_indices = source["data"], source["indices"]
        kept_cols = col_map[col_map >= 0]
        increasing = bool(np.all(kept_cols[1:] > kept_cols[:-1]))

        for start, end in _csr_row_blocks(src_indptr, chunk_rows, _input_entry_bytes(source, dtype)):
            lo, hi = int(src_indptr[start]), int(src_indptr[end])
            block_idx = (
                np.asarray(src_indices[lo:hi], dtype=np.int64)
                if hi > lo
                else np.empty(0, dtype=np.int64)
            )
            block_data = (
                np.asarray(src_data[lo:hi]) if hi > lo else np.empty(0, dtype=dtype)
            )

            # Coalescing disk reads must not coalesce sorting/count arrays.
            for first in range(start, end, chunk_rows):
                last = min(first + chunk_rows, end)
                begin, stop = int(src_indptr[first]) - lo, int(src_indptr[last]) - lo
                rows = np.repeat(
                    np.arange(last - first), np.diff(src_indptr[first : last + 1])
                )
                mapped = col_map[block_idx[begin:stop]]
                keep = mapped >= 0
                rows, mapped, values = rows[keep], mapped[keep], block_data[begin:stop][keep]
                if not increasing:
                    # Rows stay in order and each row's entries sort by target
                    # column: one sort per block, not one per row.
                    order = np.lexsort((mapped, rows))
                    mapped, values = mapped[order], values[order]
                    del order

                counts = np.bincount(rows, minlength=last - first)
                indptr[row + 1 : row + 1 + last - first] = nnz + np.cumsum(counts)
                row += last - first
                nnz += int(counts.sum())
                _append(out_indices, mapped)
                _append(out_data, values.astype(dtype))
                del rows, mapped, values, keep, counts
            del block_data, block_idx
        # Let go of this input's pointers before reading the next one's,
        # rather than hold both: 8 bytes a row more at the peak.
        del src_indptr

    out_indices.flush()
    out_data.flush()
    _write_indptr(group, indptr, pointer_dtype, inputs.get(0, path)["indptr"])


def _dtype_holding(dtype: np.dtype, fill_value: float) -> np.dtype:
    """`dtype`, or float64 if it cannot hold `fill_value`: exactly, for
    integers and booleans; within its range, for floats."""
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        fits = not np.isfinite(fill_value) or abs(fill_value) <= float(np.finfo(dtype).max)
        return dtype if fits else np.dtype(np.float64)
    if dtype.kind not in "biu":
        return dtype
    if not np.isfinite(fill_value) or fill_value != int(fill_value):
        return np.dtype(np.float64)
    if dtype.kind == "b":
        return dtype if fill_value in (0, 1) else np.dtype(np.float64)
    info = np.iinfo(dtype)
    return dtype if info.min <= fill_value <= info.max else np.dtype(np.float64)


def _layout_like(src: Any, dst_parent: Any, shape: Tuple[int, ...], dtype: Any) -> Dict[str, Any]:
    """Creation kwargs that give a new array `src`'s chunking and
    compression, the chunks fitted to its own shape, as every copied
    dataset's are kept."""
    backend = "zarr" if is_zarr_group(dst_parent) else "hdf5"
    # A unit cut to what `RowWriter` holds, for the writers that fill it a
    # block of rows at a time.
    kw = fit_chunks(dataset_create_kwargs(src, target_backend=backend, dst_parent=dst_parent),
                    shape, backend=backend, itemsize=np.dtype(dtype).itemsize or None)
    if np.dtype(dtype) != np.dtype(src.dtype):
        # The source's fill value is of its own dtype, not the output's.
        kw.pop("fillvalue", None)
        kw.pop("fill_value", None)
    return kw


def _concat_dense(
    dst_parent: Any,
    name: str,
    inputs: _Inputs,
    path: str,
    col_maps: List[np.ndarray],
    n_rows: int,
    n_cols: int,
    chunk_rows: int,
    fill_value: float,
) -> None:
    """Concatenate dense matrices row-wise, scattering columns into place.

    The output keeps the first input's chunking and compression; written
    with the defaults, gzip-compressed inputs came out contiguous and
    uncompressed, 34 times their size for a matrix of zeros. Cells an input
    lacks (an outer join) get `fill_value`, NaN unless one is given, as
    anndata pads a dense matrix; 0, the old default, read as a gene measured
    at zero where it was not measured at all. Only then may the dtype
    change: to float64, if the inputs' cannot hold the fill, as an integer
    matrix cannot hold NaN. Promoting whenever a fill value was given made
    integer X float64 on an inner join, where nothing is filled.
    """
    dtype = np.result_type(*[s.dtype for s in inputs.each(path)])
    if any(np.count_nonzero(m >= 0) < n_cols for m in col_maps):
        dtype = _dtype_holding(dtype, fill_value)

    shape = (n_rows, n_cols)
    out = create_dataset(dst_parent, name, shape=shape, dtype=dtype,
                         **_layout_like(inputs.get(0, path), dst_parent, shape, dtype))
    spec.set_encoding(out, spec.ARRAY)

    # Whole shards (or chunks) at a time: a block of --chunk rows into the
    # first input's shard rewrote it once a block (F036).
    writer = RowWriter(out)
    for i, col_map in enumerate(col_maps):
        source = inputs.get(i, path)
        keep = col_map >= 0
        targets = col_map[keep]
        gaps = targets.size < n_cols
        n_src_rows = source.shape[0]

        for start, end in row_bands(source, chunk_rows):
            block = (np.full((end - start, n_cols), fill_value, dtype=dtype) if gaps
                     else np.empty((end - start, n_cols), dtype=dtype))
            block[:, targets] = np.asarray(source[start:end, :])[:, keep]
            writer.write(block)
    writer.flush()


@contextmanager
def _bucket_scratch(dst_parent: Any) -> Iterator[Any]:
    """A group for the buckets, in a temporary HDF5 file beside the output,
    whatever the output is, and gone afterwards.

    Beside the output and named after it (`staging.scratch_file`), so that a
    run killed outright leaves it where the next run's leftover check finds
    it. HDF5 for a Zarr output too: inside a Zarr store every write to a
    bucket rewrites that array's metadata, and putting a CSC matrix together
    there took sixty times as long.
    """
    if is_zarr_group(dst_parent):
        root = getattr(dst_parent.store, "root", None)
        store = Path(root) if root is not None else None
    else:
        store = Path(str(dst_parent.file.filename))
    if store is not None:
        path = scratch_file(store)
    else:  # pragma: no cover - a Zarr store with no folder of its own
        fd, name = tempfile.mkstemp(prefix="adata-", suffix=".concat-scratch.h5")
        os.close(fd)
        path = Path(name)
    try:
        with h5py.File(path, "w") as handle:
            yield handle.create_group("buckets")
    finally:
        os.unlink(path)


def _csc_bounds(indptr: np.ndarray, entries: int) -> np.ndarray:
    """Column bounds of the buckets: about `entries` entries each, as a
    transpose's are, and a column holding more than that alone in a bucket
    of its own, so that it can be streamed rather than read whole."""
    from adata.core.csr_build import MIN_BUCKET_ENTRIES, bucket_bounds

    bounds = bucket_bounds(indptr, chunk=entries)
    big = np.flatnonzero(np.diff(indptr) > max(MIN_BUCKET_ENTRIES, entries))
    return np.unique(np.concatenate((bounds, big, big + 1)))


class _ColumnBuckets:
    """Entries scattered into column-range buckets on disk, and read back a
    bucket at a time, each in column order and then row order.

    Every output column's size is known before an entry is read, so each
    bucket has a fixed region of three contiguous datasets (column, row and
    value) and a cursor into it. `csr_build.BucketSorter` grows three
    chunked datasets per bucket instead, and the buckets multiply as --chunk
    shrinks: each held about 57 KB of memory open and a whole chunk of each
    dataset, 1.3 MB, on disk however few entries it had. A CSC concat's
    memory and scratch grew with n_obs / --chunk that way. Here three
    datasets are open, and the scratch is exactly 16 bytes plus the value
    for each entry, what the free-space check counts.
    """

    def __init__(self, scratch: Any, indptr: np.ndarray, entries: int, dtype: np.dtype) -> None:
        self.bounds = _csc_bounds(indptr, entries)
        self.starts = indptr[self.bounds]
        self.cursor = self.starts[:-1].copy()
        total = int(indptr[-1])
        self.columns = scratch.create_dataset("columns", shape=(total,), dtype=np.int64)
        self.rows = scratch.create_dataset("rows", shape=(total,), dtype=np.int64)
        self.values = scratch.create_dataset("values", shape=(total,), dtype=dtype)

    def add(self, columns: np.ndarray, rows: np.ndarray, values: np.ndarray) -> None:
        """Entries in any order: one write per bucket they fall in."""
        if columns.size == 0:
            return
        which = np.searchsorted(self.bounds, columns, side="right") - 1
        order = np.argsort(which, kind="stable")
        which = which[order]
        cuts = np.concatenate(([0], np.flatnonzero(np.diff(which)) + 1, [which.size]))
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            bucket, pick = int(which[lo]), order[lo:hi]
            at = int(self.cursor[bucket])
            if at + pick.size > self.starts[bucket + 1]:
                raise ValueError("A CSC matrix holds more entries than its pointers say.")
            self.columns[at : at + pick.size] = columns[pick]
            self.rows[at : at + pick.size] = rows[pick]
            self.values[at : at + pick.size] = values[pick]
            self.cursor[bucket] = at + pick.size

    def runs(self, entries: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """The buckets' `(rows, values)`, column by column, each in row order.

        A bucket of several columns is read whole and sorted. A bucket of one
        column holding more than `entries` is streamed instead: its entries
        arrived input by input, each input's in row order, so they are sorted
        already -- unless some input stored that column out of order, which a
        first pass over the rows finds, and then it is sorted whole after
        all. Otherwise a gene expressed in most of a large atlas's cells
        would put millions of entries in memory at once.
        """
        if not np.array_equal(self.cursor, self.starts[1:]):
            raise ValueError("A CSC matrix holds fewer entries than its pointers say.")
        for b in range(len(self.bounds) - 1):
            lo, hi = int(self.starts[b]), int(self.starts[b + 1])
            if hi == lo:
                continue
            one_column = int(self.bounds[b + 1] - self.bounds[b]) == 1
            if one_column and hi - lo > entries and self._in_row_order(lo, hi, entries):
                for start in range(lo, hi, entries):
                    stop = min(start + entries, hi)
                    yield np.asarray(self.rows[start:stop]), np.asarray(self.values[start:stop])
                continue
            columns, rows = np.asarray(self.columns[lo:hi]), np.asarray(self.rows[lo:hi])
            order = np.lexsort((rows, columns))
            yield rows[order], np.asarray(self.values[lo:hi])[order]

    def _in_row_order(self, lo: int, hi: int, entries: int) -> bool:
        last = -1
        for start in range(lo, hi, entries):
            piece = np.asarray(self.rows[start : min(start + entries, hi)])
            if piece[0] < last or bool((piece[1:] < piece[:-1]).any()):
                return False
            last = int(piece[-1])
        return True


def _concat_csc(
    dst_parent: Any,
    name: str,
    inputs: _Inputs,
    path: str,
    col_maps: List[np.ndarray],
    row_counts: List[int],
    n_rows: int,
    n_cols: int,
    chunk_rows: int,
) -> None:
    """Concatenate CSC matrices row-wise, keeping the CSC encoding.

    Each output column holds that gene's entries from every input, so none
    is complete until every input has been read. Reading one column of
    every input at a time, as an earlier version did, made 2 x n_var x
    n_inputs reads, each decompressing a whole chunk (on sharded Zarr,
    fetching the shard index too) to take a few hundred entries: 37 times
    the input's size read on h5ad, 572 times on Zarr. Instead each input is
    read once, in blocks of entries sized by `chunk_rows`, and its entries
    scattered into column-range buckets on disk (`_ColumnBuckets`), as a
    streaming transpose's are; the buckets are then read back in turn,
    sorted and appended. The output's column pointers are known before any
    entry is read, from the inputs' own.
    """
    from adata.core.subset import _append, _growable_like

    group = _sparse_group(dst_parent, name, spec.CSC_MATRIX, (n_rows, n_cols))
    dtype = np.result_type(*[s["data"].dtype for s in inputs.each(path)])
    index_dtype, pointer_dtype = _concat_index_dtypes(inputs.each(path), n_rows)
    template = inputs.get(0, path)
    out_data = _growable_like(group, "data", dtype, template["data"])
    out_indices = _growable_like(group, "indices", index_dtype, template["indices"])

    counts = np.zeros(n_cols, dtype=np.int64)
    for source, col_map in zip(inputs.each(path), col_maps):
        kept = col_map >= 0
        counts[col_map[kept]] += np.diff(np.asarray(source["indptr"][...], dtype=np.int64))[kept]
    indptr = np.concatenate(([0], np.cumsum(counts)))
    total = int(indptr[-1])

    if total:
        entries = _entries_per_block(total, n_rows, chunk_rows)
        with _bucket_scratch(dst_parent) as scratch:
            buckets = _ColumnBuckets(scratch, indptr, entries, dtype)
            offset = 0
            for i, (col_map, n_src_rows) in enumerate(zip(col_maps, row_counts)):
                source = inputs.get(i, path)
                src_indptr = np.asarray(source["indptr"][...], dtype=np.int64)
                src_data, src_indices = source["data"], source["indices"]
                first = int(src_indptr[0]) if src_indptr.size else 0
                stored = int(src_indptr[-1]) if src_indptr.size else 0
                read_entries = entry_read_size(entries, entry_bytes=_input_entry_bytes(source, dtype))
                for lo in range(first, stored, read_entries):
                    hi = min(lo + read_entries, stored)
                    block_idx = np.asarray(src_indices[lo:hi], dtype=np.int64)
                    block_data = np.asarray(src_data[lo:hi])
                    for begin in range(0, hi - lo, entries):
                        end = min(begin + entries, hi - lo)
                        cols = np.searchsorted(src_indptr, np.arange(lo + begin, lo + end), side="right") - 1
                        target = col_map[cols]
                        keep = target >= 0
                        rows = block_idx[begin:end][keep] + offset
                        values = block_data[begin:end][keep].astype(dtype, copy=False)
                        buckets.add(target[keep], rows, values)
                        del cols, target, keep, rows, values
                    del block_idx, block_data
                offset += n_src_rows
            for rows, values in buckets.runs(entries):
                _append(out_indices, rows.astype(index_dtype, copy=False))
                _append(out_data, values)

    out_indices.flush()
    out_data.flush()
    _write_indptr(group, indptr, pointer_dtype, inputs.get(0, path)["indptr"])


def check_matrix_encodings(
    inputs: _Inputs, console: Console, row_counts: Optional[Sequence[int]] = None
) -> None:
    """Fail before writing anything if a matrix cannot be concatenated.

    Checked up front rather than mid-write: discovering this half way through
    would leave a partial store behind, and skipping the matrix would produce
    an output silently missing X. A matrix whose rows are not its input's
    obs is refused here too, rather than written out of step with obs.
    """
    def _check(label: str, path: str) -> None:
        kinds: Dict[str, None] = {}
        rows: List[int] = []
        for source in inputs.each(path):
            kind = _matrix_kind(source)
            kinds.setdefault(kind, None)
            rows.append(_shape(source)[0] if kind != "other" else -1)
        if set(kinds) in ({spec.CSR_MATRIX}, {spec.CSC_MATRIX}, {"dense"}):
            for file, got, expected in zip(inputs.files, rows, row_counts or rows):
                if got != expected:
                    raise ValueError(
                        f"Cannot concatenate {label!r}: '{file}' holds {got:,} rows "
                        f"of it but {expected:,} obs."
                    )
            return
        wanted = sorted(kinds)[0]
        raise ValueError(
            f"Cannot concatenate {label!r}: inputs use "
            f"{', '.join(sorted(kinds))}. Every input must use the same "
            f"encoding. Recast them to match first, e.g. "
            f"`adata recast INPUT {label} -o converted.h5ad --layout "
            f"{'dense' if wanted == 'dense' else wanted.removesuffix('_matrix')}`."
        )

    n = len(inputs)
    has_x = [inputs.get(i, "X") is not None for i in range(n)]
    if all(has_x):
        _check("X", "X")
    elif any(has_x):
        console.print("[yellow]Skipping X: not present in every input[/]")

    for name in _index_union([inputs.keys(i, "layers") for i in range(n)]):
        path = f"layers/{name}"
        if all(source is not None for source in inputs.each(path)):
            _check(path, path)

    # obsm entries are stacked only when every input stores them alike; a
    # sparse entry dense elsewhere is refused here, as X would be, rather
    # than dropped, and so is one whose rows are not its input's obs, which
    # was stacked out of line with the cells. Entries of different widths
    # are skipped later, whatever their encodings, and dataframes are not
    # matrices at all.
    for name in _index_union([inputs.keys(i, "obsm") for i in range(n)]):
        path = f"obsm/{name}"
        if not all(source is not None for source in inputs.each(path)):
            continue
        kinds, widths = set(), set()
        for source in inputs.each(path):
            kinds.add(_matrix_kind(source))
            if _matrix_kind(source) != "other":
                widths.add(_trailing_shape(source))
        if "other" not in kinds and len(widths) == 1:
            _check(path, path)


def _shape(obj: Any) -> Tuple[int, ...]:
    """A matrix's shape, sparse (from its `shape` attribute) or dense."""
    if spec.encoding_type(obj) in spec.SPARSE_TYPES:
        return tuple(int(d) for d in np.asarray(obj.attrs["shape"]).reshape(-1))
    return tuple(int(d) for d in obj.shape)


def _trailing_shape(obj: Any) -> Tuple[int, ...]:
    """An obsm entry's shape past the obs axis."""
    return _shape(obj)[1:]


def _concat_matrix(
    dst_parent: Any,
    name: str,
    inputs: _Inputs,
    path: str,
    col_maps: List[np.ndarray],
    row_counts: List[int],
    n_rows: int,
    n_cols: int,
    chunk_rows: int,
    fill_value: float,
) -> None:
    """Concatenate X or one layer across inputs.

    Encodings are validated by :func:`check_matrix_encodings` before the output
    store exists, so anything reaching here is concatenable.
    """
    kinds = {_matrix_kind(s) for s in inputs.each(path)}

    if kinds == {spec.CSR_MATRIX}:
        _concat_sparse(dst_parent, name, inputs, path, col_maps, n_rows, n_cols, chunk_rows)
    elif kinds == {spec.CSC_MATRIX}:
        _concat_csc(dst_parent, name, inputs, path, col_maps, row_counts, n_rows, n_cols, chunk_rows)
    elif kinds == {"dense"}:
        _concat_dense(dst_parent, name, inputs, path, col_maps, n_rows, n_cols, chunk_rows,
                      fill_value)
    else:
        # A backstop. `check_matrix_encodings` runs before the output store is
        # created and should have raised already; this catches an element it
        # does not cover, where failing late still beats writing nonsense.
        raise ValueError(
            f"Cannot concatenate {name!r}: inputs use {', '.join(sorted(kinds))}."
        )


def _concat_obsm(
    dst_parent: Any,
    name: str,
    inputs: _Inputs,
    path: str,
    n_rows: int,
    chunk_rows: int,
    console: Console,
    *,
    lengths: List[int],
    join: str = "inner",
    target_obs: Optional[List[str]] = None,
) -> bool:
    """Concatenate an obsm entry row-wise; its columns are not an axis.

    A dataframe in every input (a SCope import's `RegulonsAUC`) is
    concatenated as obs is, its columns following `join`.
    """
    if target_obs is not None and all(
        spec.encoding_type(s) == spec.DATAFRAME for s in inputs.each(path)
    ):
        _concat_frame(dst_parent, name, inputs, path, lengths, join, target_obs, console)
        return True
    kinds = {_matrix_kind(s) for s in inputs.each(path)}
    if "other" in kinds:
        console.print(f"[yellow]Skipping obsm/{literal(name)}: not an array, or not a dataframe, in every input[/]")
        return False

    widths = {_trailing_shape(s) for s in inputs.each(path)}
    if len(widths) != 1:
        console.print(
            f"[yellow]Skipping obsm/{literal(name)}: inputs disagree on shape {sorted(widths)}[/]"
        )
        return False
    if len(kinds) != 1:
        # A backstop: `check_matrix_encodings` refuses this before writing.
        raise ValueError(f"Cannot concatenate 'obsm/{name}': inputs use {', '.join(sorted(kinds))}.")

    trailing = widths.pop()
    if kinds != {"dense"}:
        # Sparse in every input, with one encoding (checked before writing):
        # stacked as X is, every column kept where it is.
        same = [np.arange(trailing[0], dtype=np.int64)] * len(inputs)
        if kinds == {spec.CSR_MATRIX}:
            _concat_sparse(dst_parent, name, inputs, path, same, n_rows, trailing[0], chunk_rows)
        else:
            _concat_csc(dst_parent, name, inputs, path, same, lengths, n_rows, trailing[0],
                        chunk_rows)
        return True

    dtype = np.result_type(*[s.dtype for s in inputs.each(path)])
    shape = (n_rows,) + trailing
    out = create_dataset(dst_parent, name, shape=shape, dtype=dtype,
                         **_layout_like(inputs.get(0, path), dst_parent, shape, dtype))
    spec.set_encoding(out, spec.ARRAY)

    writer = RowWriter(out)
    for source in inputs.each(path):
        for start, end in row_bands(source, chunk_rows):
            writer.write(source[start:end, ...])
    writer.flush()
    return True


def _concat_frame(
    dst_parent: Any,
    name: str,
    inputs: _Inputs,
    path: str,
    lengths: List[int],
    join: str,
    target_obs: List[str],
    console: Console,
) -> None:
    """Dataframes stacked row-wise, as obs is: their columns follow `join`."""
    per_input = [dataframe_columns(s, resolve_index(s, "obs")[1]) for s in inputs.each(path)]
    if join == "inner":
        shared = set(per_input[0]).intersection(*map(set, per_input[1:]))
        names = [c for c in per_input[0] if c in shared]
    else:
        names = _index_union(per_input)
    frame = write_dataframe_header(dst_parent, name, target_obs, [])
    written = [
        column for column in names
        if _concat_obs_column(frame, column, _Column(inputs, path, column), lengths, console)
    ]
    set_column_order(frame, written)


# ---------------------------------------------------------------------------
# varm and varp


def _digest(hasher: Any, values: np.ndarray) -> None:
    """Feed values to `hasher` exactly: bytes for numbers, so NaN equals NaN,
    and the text itself for strings, never object pointers."""
    if values.dtype.kind in "OSUT":
        for text in decode_str_array(values).reshape(-1).tolist():
            data = text.encode("utf-8", "surrogatepass")
            hasher.update(len(data).to_bytes(8, "little") + data)
    else:
        hasher.update(np.ascontiguousarray(values).tobytes())


def _array_snapshot(
    obj: Any, rows: np.ndarray, block_rows: int, columns: Optional[np.ndarray] = None
) -> Any:
    """A digest of an array on the target var, read a block of rows at a
    time: its rows put in the target's order, and for a pairwise entry its
    columns too. A digest, not the values, so that comparing an entry holds
    one block in memory rather than every input's whole entry at once."""
    hasher = hashlib.blake2b(digest_size=32)
    for start in range(0, len(rows), block_rows):
        block = aligned_rows(obj, rows[start:start + block_rows])
        _digest(hasher, block if columns is None else block[:, columns])
    kind = "text" if is_string_dtype(obj.dtype) else str(obj.dtype)
    shape = tuple(obj.shape[1:]) if columns is None else (len(columns),)
    return ("array", kind, shape, hasher.digest())


def _varm_snapshot(obj: Any, where: np.ndarray, block_rows: int) -> Any:
    """A comparable value of a varm entry, on the target var: a digest of an
    array, read a block of rows at a time; of each column, for a dataframe."""
    if is_dataset(obj):
        return _array_snapshot(obj, where, block_rows)
    if spec.encoding_type(obj) != spec.DATAFRAME:
        return _Incomparable()
    columns = []
    for name in dataframe_columns(obj, resolve_index(obj, "var")[1]):
        column = obj[name]
        kind = _column_kind(column)
        hasher = hashlib.blake2b(digest_size=32)
        if kind == "numeric":
            values = np.asarray(column[...])[where]
            _digest(hasher, values)
            columns.append((name, str(values.dtype), hasher.digest()))
        elif kind == "categorical":
            values, missing = _text(column, obj)
            _digest(hasher, missing[where])
            _digest(hasher, values[where])
            columns.append((name, "categorical", hasher.digest()))
        elif kind == "masked":
            _digest(hasher, np.asarray(column["mask"][...], dtype=bool)[where])
            _digest(hasher, read_whole(column["values"])[where])
            columns.append((name, "masked", hasher.digest()))
        else:
            _digest(hasher, np.asarray(read_str_all(column), dtype=object)[where])
            columns.append((name, "text", hasher.digest()))
    return ("dataframe", tuple(columns))


def _write_varm_array(parent: Any, name: str, obj: Any, take: np.ndarray, block_rows: int) -> None:
    """A varm array's rows on the target var, a block at a time, its
    chunking and compression kept as every other copied dataset's are."""
    shape = (len(take),) + tuple(obj.shape[1:])
    text = is_string_dtype(obj.dtype)
    out = create_dataset(parent, name, shape=shape, dtype=obj.dtype,
                         **_layout_like(obj, parent, shape, obj.dtype))
    spec.set_encoding(out, spec.STRING_ARRAY if text else spec.ARRAY)
    writer = RowWriter(out)
    for start in range(0, len(take), block_rows):
        writer.write(aligned_rows(obj, take[start:start + block_rows]))
    writer.flush()


def _entries_on(obj: Any, col_map: np.ndarray, entries: int) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """A sparse pairwise entry's stored entries on the target var, a block
    of `entries` at a time in the order they are stored: `(major, minor,
    values)`, both renumbered by `col_map`, and those of genes the target
    lacks left out."""
    indptr = np.asarray(obj["indptr"][...], dtype=np.int64)
    first = int(indptr[0]) if indptr.size else 0
    stored = int(indptr[-1]) if indptr.size else 0
    read_entries = entry_read_size(entries, entry_bytes=_input_entry_bytes(obj))
    for lo in range(first, stored, read_entries):
        hi = min(lo + read_entries, stored)
        block_idx = np.asarray(obj["indices"][lo:hi], dtype=np.int64)
        block_data = np.asarray(obj["data"][lo:hi])
        for begin in range(0, hi - lo, entries):
            end = min(begin + entries, hi - lo)
            major = col_map[np.searchsorted(indptr, np.arange(lo + begin, lo + end), side="right") - 1]
            minor = col_map[block_idx[begin:end]]
            keep = (major >= 0) & (minor >= 0)
            yield major[keep], minor[keep], block_data[begin:end][keep]
            del major, minor, keep
        del block_idx, block_data


#: Seeds for the two halves of a sparse entry's 128-bit digest.
_SEEDS = (0x243F6A8885A308D3, 0x13198A2E03707344)


def _splitmix(x: np.ndarray) -> np.ndarray:
    """splitmix64's finaliser, which spreads every input bit over the output."""
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _sparse_snapshot(obj: Any, col_map: np.ndarray, block_rows: int) -> Any:
    """A comparable value of a sparse pairwise entry on the target var.

    anndata compares sparse entries by value: a CSR and a CSC entry holding
    the same values are equal, float32 equals float64, and a stored zero is
    no different from an absent one. So the digest is of the nonzero
    `(row, column, value)` triples, each value as float64, and it is the sum
    of each triple's hash: the order the entries are stored in, and the
    input's gene order, do not matter, and they are read a block at a time.
    """
    csr = spec.encoding_type(obj) == spec.CSR_MATRIX
    shape = _shape(obj)
    nnz = int(obj["data"].shape[0])
    entries = _entries_per_block(nnz, shape[0], block_rows)
    totals = np.zeros(len(_SEEDS), dtype=np.uint64)
    count = 0
    for major, minor, values in _entries_on(obj, col_map, entries):
        nonzero = values != 0
        rows, cols = (major, minor) if csr else (minor, major)
        rows, cols = rows[nonzero].astype(np.uint64), cols[nonzero].astype(np.uint64)
        bits = values[nonzero].astype(np.float64)
        bits[np.isnan(bits)] = np.nan  # one NaN, whatever its payload
        bits = bits.view(np.uint64)
        for k, seed in enumerate(_SEEDS):
            mixed = _splitmix(_splitmix(_splitmix(rows ^ np.uint64(seed)) ^ cols) ^ bits)
            totals[k:k + 1] += mixed.sum(dtype=np.uint64)
        count += int(rows.size)
    return ("sparse", count, tuple(int(t) for t in totals))


def _pairwise_snapshot(obj: Any, take: np.ndarray, col_map: np.ndarray, block_rows: int) -> Any:
    """A comparable value of a varp entry on the target var."""
    if is_dataset(obj):
        return _array_snapshot(obj, take, block_rows, columns=take)
    if spec.encoding_type(obj) in spec.SPARSE_TYPES:
        return _sparse_snapshot(obj, col_map, block_rows)
    return _Incomparable()


def _write_pairwise(
    parent: Any, name: str, obj: Any, take: np.ndarray, col_map: np.ndarray, block_rows: int,
    console: Console,
) -> None:
    """A varp entry on the target var, rows and columns alike, a block at a
    time. A sparse entry already on the target's genes is copied as it is;
    one in another order is rebuilt through buckets on disk, as a
    transpose is, its entries read a block at a time in stored order."""
    from adata.core.csr_build import CsrAppender, write_runs

    n = len(take)
    if is_dataset(obj):
        out = create_dataset(parent, name, shape=(n, n), dtype=obj.dtype,
                             **_layout_like(obj, parent, (n, n), obj.dtype))
        spec.set_encoding(out, spec.STRING_ARRAY if is_string_dtype(obj.dtype) else spec.ARRAY)
        writer = RowWriter(out)
        for start in range(0, n, block_rows):
            writer.write(aligned_rows(obj, take[start:start + block_rows])[:, take])
        writer.flush()
        return
    enc = spec.encoding_type(obj)
    if enc not in spec.SPARSE_TYPES:
        console.print(f"[yellow]Skipping varp/{literal(name)}: neither an array nor a sparse matrix[/]")
        return
    if len(take) == _shape(obj)[0] and np.array_equal(take, np.arange(len(take))):
        copy_tree(obj, parent, name)
        return

    indptr = np.asarray(obj["indptr"][...], dtype=np.int64)
    kept = col_map >= 0
    # Entries a major keeps, counted before those of genes the target lacks
    # are dropped: an estimate, which only balances the buckets.
    counts = np.zeros(n, dtype=np.int64)
    counts[col_map[kept]] = np.diff(indptr)[kept]
    entries = _entries_per_block(int(indptr[-1]) if indptr.size else 0, n, block_rows)
    appender = CsrAppender(
        parent, name, shape=(n, n), data_dtype=obj["data"].dtype,
        index_dtype=_widen_to_hold(obj["indices"].dtype, n),
        templates=(obj["data"], obj["indices"], obj["indptr"]),
    )
    write_runs(
        _entries_on(obj, col_map, entries), n_rows=n, n_targets=1,
        destinations=[[appender]], scratch_parent=parent, grouped=False, canonical=False,
        counts=counts, value_dtype=obj["data"].dtype, chunk=entries, sum_duplicates=False,
    )
    appender.finish()
    # Built by major, which is what CSC's columns are too: n x n either way.
    spec.set_encoding(appender.group, enc)


def _write_varm(
    dst: Any,
    inputs: _Inputs,
    positions: List[np.ndarray],
    target_var: List[str],
    merge: Optional[str],
    console: Console,
    chunk_rows: int = 1024,
) -> None:
    """varm entries the merge strategy keeps, on the target var.

    An input lacking the entry, or some of the target's genes (an outer
    join), counts as missing: var's columns are padded for the genes an
    input lacks, as anndata pads them, but varm entries are not yet. `same`
    and `unique` compare digests read once per input, `first` and `only`
    presence alone. Arrays are read and written `chunk_rows` genes at a
    time.
    """
    names = _index_union([inputs.keys(i, "varm") for i in range(len(inputs))])
    if not names:
        return
    if merge is None:
        console.print(
            "[yellow]Dropping varm: pass --merge to keep the entries the inputs agree on.[/]"
        )
        return
    varm = write_mapping(dst, "varm")
    complete = _per_var_list(positions, lambda where: not (where < 0).any())
    compares = merge in ("same", "unique")
    for name in names:
        path = f"varm/{name}"

        def aligned() -> Iterator[Any]:
            for obj, where, whole in zip(inputs.each(path), positions, complete):
                if obj is None or not whole:
                    yield _MISSING
                elif compares:
                    yield _varm_snapshot(obj, where, chunk_rows)
                else:
                    yield _PRESENT

        source = _merge_choice(aligned(), merge)
        if source is None:
            continue
        obj, take = inputs.get(source, path), positions[source]
        if is_dataset(obj):
            _write_varm_array(varm, name, obj, take, chunk_rows)
        elif spec.encoding_type(obj) == spec.DATAFRAME:
            frame = write_dataframe_header(varm, name, target_var, [])
            columns = dataframe_columns(obj, resolve_index(obj, "var")[1])
            for column in columns:
                _write_var_column(frame, column, obj[column], take, obj)
            set_column_order(frame, columns)
        else:
            console.print(f"[yellow]Skipping varm/{literal(name)}: neither an array nor a dataframe[/]")


def _write_varp(
    dst: Any,
    inputs: _Inputs,
    positions: List[np.ndarray],
    col_maps: List[np.ndarray],
    merge: Optional[str],
    console: Console,
    chunk_rows: int = 1024,
) -> None:
    """varp entries the merge strategy keeps, on the target var, as varm's.

    varp relates genes, not cells, so it is merged as anndata merges it,
    like varm. It used to be dropped with obsp, whose pairwise values do
    have no meaning between cells from different inputs.
    """
    names = _index_union([inputs.keys(i, "varp") for i in range(len(inputs))])
    if not names:
        return
    if merge is None:
        console.print(
            "[yellow]Dropping varp: pass --merge to keep the entries the inputs agree on.[/]"
        )
        return
    varp = write_mapping(dst, "varp")
    complete = _per_var_list(positions, lambda where: not (where < 0).any())
    compares = merge in ("same", "unique")
    for name in names:
        path = f"varp/{name}"

        def aligned() -> Iterator[Any]:
            for obj, where, col_map, whole in zip(inputs.each(path), positions, col_maps, complete):
                if obj is None or not whole:
                    yield _MISSING
                elif compares:
                    yield _pairwise_snapshot(obj, where, col_map, chunk_rows)
                else:
                    yield _PRESENT

        source = _merge_choice(aligned(), merge)
        if source is not None:
            _write_pairwise(varp, name, inputs.get(source, path), positions[source],
                            col_maps[source], chunk_rows, console)


# ---------------------------------------------------------------------------
# orchestration


def _merge_group(
    dst_parent: Any,
    name: str,
    inputs: _Inputs,
    strategy: Optional[str],
    console: Console,
) -> None:
    """Merge a mapping (uns) across inputs under `strategy`, as anndata's
    `merge_nested` does: mappings every input holds under a key are merged
    member by member, whatever the strategy, and a mapping left with no
    members is dropped rather than written empty."""
    target = write_mapping(dst_parent, name)
    if strategy is None:
        return
    holders = [i for i in range(len(inputs)) if inputs.get(i, name) is not None]
    # An input without the mapping holds none of its keys, so `same` keeps
    # nothing, as anndata's intersection with an empty `uns` does.
    if strategy == "same" and len(holders) < len(inputs):
        holders = []
    _write_merged(target, _merge_plan(inputs, holders, name, strategy), inputs)


def _is_mapping(obj: Any) -> bool:
    """A group anndata reads as a dict: tagged so, or untagged (0.7)."""
    return (
        is_group(obj)
        and spec.encoding_type(obj) in (spec.DICT, None)
        and "h5sparse_format" not in obj.attrs
    )


def _merge_plan(inputs: _Inputs, holders: List[int], path: str, strategy: str) -> Dict[str, Any]:
    """What to keep of the mapping at `path` in the inputs `holders`, merged:
    for each key, `(input, path)` of the member to copy, or a nested plan for
    a mapping. `same` considers the keys every holder has, the other
    strategies the keys any holder has; only `same` and `unique` compare
    values, `first` and `only` decide by presence."""
    owners: Dict[str, List[int]] = {}
    for i in holders:
        for key in inputs.keys(i, path):
            owners.setdefault(key, []).append(i)
    if strategy == "same":
        owners = {k: v for k, v in owners.items() if len(v) == len(holders)}

    compares = strategy in ("same", "unique")
    plan: Dict[str, Any] = {}
    for key, members in owners.items():
        member = f"{path}/{key}"
        if all(_is_mapping(inputs.get(i, member)) for i in members):
            nested = _merge_plan(inputs, members, member, strategy)
            if nested:
                plan[key] = nested
            continue
        chosen = _merge_choice(
            (_readable_value(inputs.get(i, member)) if compares else _PRESENT for i in members),
            strategy,
        )
        if chosen is not None:
            plan[key] = (members[chosen], member)
    return plan


def _write_merged(target: Any, plan: Dict[str, Any], inputs: _Inputs) -> None:
    for key, value in plan.items():
        if isinstance(value, dict):
            _write_merged(write_mapping(target, key), value, inputs)
        else:
            copy_tree(inputs.get(*value), target, key)


#: Elements larger than this are not compared value-by-value.
MAX_COMPARABLE_ELEMENTS = 1_000_000


class _Incomparable:
    """Stands for a value too large to compare, and equal to nothing."""

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<incomparable>"


def _readable_value(obj: Any, budget: Optional[List[int]] = None) -> Any:
    """A comparable snapshot of an element, for the merge strategies.

    Recurses into groups and reads their datasets, including attributes. Using
    only child key names -- as an earlier version did -- would make two
    dataframes with the same columns but different values compare equal, so
    `same` and `unique` would keep conflicting metadata.

    Very large elements are reported as incomparable, which equals nothing and
    so is never kept by `same` or `unique`.
    """
    if budget is None:
        budget = [MAX_COMPARABLE_ELEMENTS]

    try:
        attrs = tuple(
            sorted(
                (str(k), _hashable(spec.decode_attr(v)))
                for k, v in obj.attrs.items()
                if k not in ("encoding-version",)
            )
        )

        if is_dataset(obj):
            size = int(np.prod(obj.shape)) if obj.shape else 1
            budget[0] -= size
            if budget[0] < 0:
                return _Incomparable()
            return ("dataset", attrs, _hashable(np.asarray(obj[...])))

        children = []
        for key in sorted(obj.keys()):
            value = _readable_value(obj[key], budget)
            if isinstance(value, _Incomparable):
                return value
            children.append((str(key), value))
        return ("group", attrs, tuple(children))
    except Exception:
        return _Incomparable()


def _hashable(value: Any) -> Any:
    """Reduce a value to something `_equal` can compare reliably.

    Text is compared decoded, as a tuple of str, whatever spelled it: HDF5
    hands back bytes, or an object array of bytes, where Zarr hands back str
    or StringDType, and comparing those undecoded meant a string never
    matched across an h5ad and a Zarr input. A list (how Zarr returns an
    array attribute) is compared as the array HDF5 returns for it.
    """
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", "surrogateescape")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        try:
            value = np.asarray(value)
        except ValueError:
            return tuple(_hashable(v) for v in value)
    if isinstance(value, np.ndarray):
        if value.dtype.names is not None:
            # A record array (scanpy's rank_genes_groups): its bytes hold
            # h5py's text as heap pointers, so two equal ones never matched.
            return ("records", value.shape, tuple((f, _hashable(value[f])) for f in value.dtype.names))
        if value.dtype.kind in "OSUT":
            return ("text", value.shape, tuple(decode_str_array(value).reshape(-1).tolist()))
        return (value.shape, value.dtype.kind, value.tobytes())
    return value


def _scratch_size(inputs: _Inputs) -> int:
    """The most scratch space concat needs at once: for the largest CSC
    matrix, each stored entry's row and column as int64 and its value."""
    n = len(inputs)
    paths = ["X"] + [f"{group}/{name}" for group in ("layers", "obsm")
                     for name in _index_union([inputs.keys(i, group) for i in range(n)])]
    largest = 0
    for path in paths:
        nnz, dtypes = 0, []
        for source in inputs.each(path):
            if source is None or spec.encoding_type(source) != spec.CSC_MATRIX:
                break
            nnz += int(source["data"].shape[0])
            dtypes.append(source["data"].dtype)
        else:
            largest = max(largest, nnz * (16 + np.result_type(*dtypes).itemsize))
    return largest


def _fill_growth(inputs: _Inputs, col_maps: List[np.ndarray], n_var: int, fill_value: float) -> float:
    """Bytes an outer join's dense fill adds to the output, about.

    Where an input lacks some of the genes, each dense X or layer grows by
    the cells filled for them, and an integer one becomes float64 if it
    cannot hold the fill, as it cannot hold the default NaN: eight bytes a
    cell where it had as few as one, in every input's rows. Measured from
    what the inputs store and their shapes, with no data read, and scaled
    by how well the first input compresses, since the output takes its
    layout (`_layout_like`): an uncompressed first input makes an
    uncompressed output, however well the others compress.
    """
    if all(np.count_nonzero(m >= 0) == n_var for m in col_maps):
        return 0.0
    paths = ["X"] + [f"layers/{name}" for name in
                     _index_union([inputs.keys(i, "layers") for i in range(len(inputs))])]
    growth = 0.0
    for path in paths:
        stored = raw = cells = 0
        ratios: List[float] = []
        dtypes: List[np.dtype] = []
        for source in inputs.each(path):
            if source is None or _matrix_kind(source) != "dense" or source.ndim != 2:
                break
            size = _stored_size(source)
            nbytes = int(np.prod(source.shape)) * source.dtype.itemsize
            if nbytes:
                ratios.append(size / nbytes)
            stored += size
            raw += nbytes
            cells += int(source.shape[0]) * n_var
            dtypes.append(source.dtype)
        else:
            dtype = _dtype_holding(np.result_type(*dtypes), fill_value)
            # The first input's ratio, or the first with any cells.
            ratio = ratios[0] if ratios else 1.0
            growth += max(0.0, cells * dtype.itemsize * ratio - stored)
    return growth


def _check_space(
    inputs: _Inputs, output: Path, check: bool, growth: Callable[[], float] = lambda: 0.0
) -> None:
    """Refuse to start if the disk cannot hold the output and the scratch.

    The output needs about the sum of the inputs (an inner join keeps less)
    and what an outer join's dense fill adds (`growth`, `_fill_growth`), and
    a CSC matrix's buckets go in an HDF5 file beside it. A full disk part
    way through an HDF5 write can abort inside the library with no cleanup,
    so the scratch is checked whatever the output is; a Zarr output itself
    is not, nor its inputs walked to size it, as `check_free_space`
    explains.
    """
    if not check:
        return
    if detect_backend(output) == "hdf5":
        check_free_space(
            output,
            lambda: _scratch_size(inputs) + sum(disk_size(f) for f in inputs.files) + growth(),
        )
        return
    scratch = _scratch_size(inputs)
    if scratch:
        # Where `scratch_file` puts it: beside the store an output that is a
        # symlink points at, which may be on another disk than the link.
        target = Path(os.path.realpath(output))
        check_free_space(target.with_name(f"{target.name}{SCRATCH_TAG}*.h5"), scratch)


def _check_label(label: str) -> None:
    """Refuse a `--label` that cannot name an obs column, before anything
    is opened (`names.column_name_problem`).

    An empty one, as `--label "$SAMPLE"` gives when the variable is unset,
    was taken for no label at all: exit 0, with no column and no word.
    Others, such as `_index`, failed part way through the write with the
    library's own error.
    """
    problem = column_name_problem(label)
    if problem is not None:
        raise ValueError(f"--label {label!r} cannot name an obs column: {problem}.")


def _inputs_zarr_format(formats: Sequence[Optional[int]]) -> Optional[int]:
    """The Zarr version the inputs agree on, or None to take the default.

    A Zarr output follows its inputs, as every other command's follows its
    source, so v2 inputs are not silently upgraded. h5ad inputs have no
    version and do not count; Zarr inputs of both versions get the default.
    """
    versions = set(formats) - {None}
    return versions.pop() if len(versions) == 1 else None


def concat_on_disk(
    files: Sequence[Path],
    output: Path,
    console: Console,
    *,
    join: str = "inner",
    label: Optional[str] = None,
    keys: Optional[Sequence[str]] = None,
    index_unique: Optional[str] = None,
    merge: Optional[str] = None,
    uns_merge: Optional[str] = None,
    fill_value: float = DEFAULT_FILL_VALUE,
    chunk_rows: int = 1024,
    zarr_format: Optional[int] = None,
    space_check: bool = True,
) -> None:
    """Concatenate stores along the obs axis, streaming each one in turn.

    `join` aligns var: "inner" keeps only variables present in every input,
    "outer" keeps their union. obs columns follow the same rule. Elements of
    the var axis (var's columns, varm, varp) and of uns are reconciled by
    `merge`/`uns_merge`, since inputs may legitimately disagree about them.

    obsp is not concatenated -- a pairwise value has no meaningful value
    between cells that came from different inputs, and anndata's own
    implementation refuses it too.

    Under an outer join, the cells of a dense matrix an input has no value
    for get `fill_value`, NaN as in anndata unless it is given; a sparse
    matrix leaves them out, as implicit zeros.
    """
    if len(files) < 2:
        raise ValueError("Concatenation needs at least two input stores.")
    if join not in ("inner", "outer"):
        raise ValueError("--join must be 'inner' or 'outer'.")
    if label is not None:
        _check_label(label)
    if output.exists():
        raise FileExistsError(f"'{output}' already exists.")

    input_keys = _resolve_keys(files, keys)

    with _Inputs(files) as inputs:
        var_names, obs_counts, target_obs, formats = _read_axes(inputs, input_keys, index_unique)
        _refuse_repeated_var_names(files, var_names)

        target_var = (
            _index_intersection(var_names) if join == "inner" else _var_union(var_names)
        )
        # Inputs with no variables at all concatenate to n_obs x 0, as in
        # anndata; the refusal is for inputs that have some but share none.
        if not target_var and any(var_names):
            raise ValueError(
                "No variables are shared by all inputs. Use --join outer to "
                "keep their union instead."
            )

        col_maps = _per_var_list(var_names, lambda names: _column_map(names, target_var))
        positions = _per_var_list(var_names, lambda names: _column_map(target_var, names))
        n_obs = sum(obs_counts)
        n_var = len(target_var)

        console.print(
            f"[cyan]Concatenating {len(files)} stores: "
            f"{n_obs} obs x {n_var} var ({literal(join)} join)[/]"
        )
        for f, key, count in zip(files, input_keys, obs_counts):
            console.print(f"  [dim]{literal(str(key))}[/]: {count} obs from {literal(f.name)}")

        if len(set(target_obs)) != len(target_obs):
            console.print(
                "[yellow]Warning: obs names are not unique across inputs. "
                "Pass --index-unique to disambiguate them.[/]"
            )

        # Validated before the output exists, so a mismatch cannot leave a
        # half-written store behind.
        check_matrix_encodings(inputs, console, obs_counts)
        _check_space(inputs, output, space_check,
                     lambda: _fill_growth(inputs, col_maps, n_var, fill_value))

        if zarr_format is None:
            zarr_format = _inputs_zarr_format(formats)

        # Written beside the output and renamed into place once complete, so
        # a failure part way leaves nothing that reads as a finished store.
        with staged_outputs([output]) as (temp,), open_store(
            temp, "w", zarr_format=zarr_format
        ) as dst_store:
            dst = dst_store.root
            _write_obs(
                dst, inputs, target_obs, obs_counts, join, label, input_keys, console
            )
            _write_var(dst, inputs, positions, target_var, merge, console, chunk_rows)
            ensure_anndata_skeleton(dst)

            _write_matrices(
                dst,
                inputs,
                col_maps,
                obs_counts,
                n_obs,
                n_var,
                chunk_rows,
                fill_value,
                console,
            )
            _write_obsm(dst, inputs, n_obs, chunk_rows, console,
                        lengths=obs_counts, join=join, target_obs=target_obs)
            _write_varm(dst, inputs, positions, target_var, merge, console, chunk_rows)
            _write_varp(dst, inputs, positions, col_maps, merge, console, chunk_rows)

            if any(inputs.get(i, "uns") is not None for i in range(len(inputs))):
                if uns_merge is None:
                    write_mapping(dst, "uns")
                else:
                    _merge_group(dst, "uns", inputs, uns_merge, console)

            if any(inputs.keys(i, "obsp") for i in range(len(inputs))):
                console.print(
                    "[yellow]Dropping obsp: pairwise values have no "
                    "meaning across concatenated inputs.[/]"
                )
            if any(inputs.get(i, "raw") is not None for i in range(len(inputs))):
                console.print("[yellow]Dropping raw/: not concatenated.[/]")

    console.print(f"[green]Wrote[/] {literal(str(output))} ({n_obs} obs x {n_var} var)")


def _write_obs(
    dst: Any,
    inputs: _Inputs,
    target_obs: List[str],
    obs_counts: List[int],
    join: str,
    label: Optional[str],
    input_keys: List[str],
    console: Console,
) -> None:
    """Write the concatenated obs frame, plus the batch column if requested."""
    per_input_cols = [
        dataframe_columns(g, resolve_index(g, "obs")[1]) for g in inputs.each("obs")
    ]

    if join == "inner":
        shared = set(per_input_cols[0]).intersection(*map(set, per_input_cols[1:]))
        names = [c for c in per_input_cols[0] if c in shared]
    else:
        names = _index_union(per_input_cols)

    written: List[str] = []
    obs_group = write_dataframe_header(dst, "obs", target_obs, [])

    for name in names:
        if _concat_obs_column(obs_group, name, _Column(inputs, "obs", name), obs_counts, console):
            written.append(name)

    if label is not None:
        if label in written:
            raise ValueError(
                f"--label {label!r} collides with an existing obs column."
            )
        if is_zarr_group(dst):
            # A Zarr store holds each column as a folder, and on a disk that
            # ignores case, as macOS's and Windows' do, `Batch` beside
            # `batch` was one folder: the write failed part way.
            alike = [c for c in written if same_file_key(c) == same_file_key(label)]
            if alike:
                raise ValueError(
                    f"--label {label!r} would share a folder with the obs column "
                    f"{alike[0]!r} in a Zarr store on a disk that ignores case or "
                    "accents, as macOS's and Windows' do. Choose another label."
                )
        codes = np.concatenate(
            [np.full(n, i, dtype=np.int64) for i, n in enumerate(obs_counts)]
        )
        write_categorical(obs_group, label, codes, input_keys, ordered=False)
        written.append(label)

    set_column_order(obs_group, written)


def _write_var(
    dst: Any,
    inputs: _Inputs,
    positions: List[np.ndarray],
    target_var: List[str],
    merge: Optional[str],
    console: Console,
    chunk_rows: int = 1024,
) -> None:
    """Write the aligned var frame, keeping columns the merge strategy allows.

    Each input's columns are taken on the output's genes first, as anndata
    reindexes them: under an outer join, an input lacking some genes still
    has its columns, missing for those genes (`where` is -1 there). It used
    to count as lacking every column, so a column that every input had was
    dropped under every strategy, `first` included.
    """
    var_group = write_dataframe_header(dst, "var", target_var, [])
    if merge is None:
        return

    per_input_cols = [
        dataframe_columns(g, resolve_index(g, "var")[1]) for g in inputs.each("var")
    ]
    candidates = _index_union(per_input_cols)
    written: List[str] = []

    # "first" and "only" decide on presence alone, so the column values are
    # never read for them.
    compares = merge in ("same", "unique")

    for name in candidates:

        def aligned() -> Iterator[Any]:
            for (column, group), where in zip(_Column(inputs, "var", name), positions):
                if column is None:
                    yield _MISSING
                elif not compares:
                    yield _PRESENT
                else:
                    # Read the column once and index the result. Reading it
                    # inside the generator -- as an earlier version did --
                    # re-read the whole column for every target variable,
                    # which is quadratic and turns a 36k-var merge into hours
                    # of pure CPU.
                    lacking = where < 0
                    kind, values = _comparable(column, group, padded=bool(lacking.any()),
                                               chunk_rows=chunk_rows)
                    yield kind, tuple(values[i] if i >= 0 else None for i in where.tolist())

        source = _merge_choice(aligned(), merge)
        if source is None:
            continue
        group = inputs.get(source, "var")
        _write_var_column(var_group, name, group[name], positions[source], group)
        written.append(name)

    set_column_order(var_group, written)


def _comparable(
    column: Any, frame: Any, *, padded: bool, chunk_rows: int
) -> Tuple[Any, List[Optional[str]]]:
    """A var column as the merge strategies compare it: `(dtype, values)`.

    anndata reindexes each input's var to the output's genes, then compares
    the columns with `Series.equals`, which asks for the same dtype as well
    as the same values, NaN equal to NaN. So `dtype` is the one pandas holds
    the column in by then: an integer column of an input that lacks some
    genes (`padded`) is float64, and a boolean one nullable (as anndata
    0.13.3 pads it, scverse/anndata#2609; 0.13.0 to 0.13.2 left it object);
    text, plain or nullable with NaN for a missing value, is pandas' `str`;
    a categorical is its categories, in order only when it is ordered.
    `values` are the values as text, None where one is missing: a code of
    -1, a set mask, NaN. Comparing the text alone, as an earlier version
    did, kept columns anndata drops (float32 meeting float64, a categorical
    meeting plain text), and dropped an integer column whose padding makes
    it equal to another input's floats.

    The dtype comes from the column's metadata, and the column is read once,
    in bands of `chunk_rows` rows (`row_bands`): a second whole read for
    the missing values made a column's comparison cost the column twice
    over, whatever --chunk was.

    Plain text counts as `str` whatever the backend, though anndata reads it
    from Zarr as object, which never equals `str`: as for uns, the values
    decide there, not how one backend hands them back.
    """
    kind = _column_kind(column)
    values: List[Optional[str]] = []
    if kind == "categorical":
        categories = _categories(column, frame)
        labels = [str(c) for c in categories.tolist()]
        ordered = _ordered(column, frame)
        dtype: Any = (
            "category", ordered, "text" if categories.dtype == object else str(categories.dtype),
            tuple(labels) if ordered else tuple(sorted(labels)),
        )
        codes = _codes(column)
        for start, end in row_bands(codes, chunk_rows):
            values.extend(
                labels[code] if 0 <= code < len(labels) else None
                for code in np.asarray(codes[start:end], dtype=np.int64).tolist()
            )
        return dtype, values

    if kind == "masked":
        enc = _masked_encoding(column)
        if enc == spec.NULLABLE_STRING_ARRAY:
            dtype = "str" if _na_value(column) == "NaN" else "string"
        elif enc == spec.NULLABLE_BOOLEAN:
            dtype = "boolean"
        else:
            number = column["values"].dtype
            dtype = f"{'U' if number.kind == 'u' else ''}Int{8 * number.itemsize}"
        for start, end in row_bands(column["values"], chunk_rows):
            values.extend(read_str_chunk(column, start, end, na_repr=None))
        return dtype, values

    if kind != "numeric":
        for start, end in row_bands(column, chunk_rows):
            values.extend(read_str_chunk(column, start, end))
        return "str", values

    number = np.dtype(column.dtype)
    dtype = str(number)
    widened = padded and number.kind in "iu"
    if widened:
        dtype = "float64"
    elif padded and number.kind == "b":
        dtype = "boolean"
    for start, end in row_bands(column, chunk_rows):
        text = read_str_chunk(column, start, end)
        if widened:
            # As the float64 pandas makes of it, so 1 reads as another
            # input's 1.0.
            values.extend(str(float(int(value))) for value in text)
        elif number.kind in "fc":
            # A float renders as "nan" only when it is NaN, and a complex
            # number holds "nan" only where a part is.
            values.extend(None if "nan" in value else value for value in text)
        else:
            values.extend(text)
    return dtype, values


def _write_var_column(
    parent: Any, name: str, column: Any, take: np.ndarray, frame: Any = None
) -> None:
    """Write one var column, reordered onto the target var index.

    Each encoding is rewritten as itself. Rendering everything as text -- as an
    earlier version did for nullable columns -- turned missing values into
    empty strings and lost the numeric and boolean dtypes. A categorical keeps
    its categories' dtype, and one written by anndata 0.7 (a dataset of
    codes) is found through `frame`, the dataframe it belongs to.

    Where `take` is -1, a gene the input lacks under an outer join, the
    value is missing, as anndata pads it: code -1 in a categorical, a set
    mask in a nullable column (its `na-value` kept), NaN in a float column.
    Columns with no way to say "missing" change as pandas changes them:
    integers become float64 with NaN, booleans nullable-boolean, and text a
    categorical with code -1 (`_write_text`), as anndata writes text with
    missing values.
    """
    kind = _column_kind(column)
    lacking = take < 0
    padded = bool(lacking.any())
    rows = take[~lacking]

    def on_target(values: np.ndarray, fill: Any) -> np.ndarray:
        """`values` on the target var: `fill` for the genes the input lacks."""
        if not padded:
            return values[take]
        out = np.empty(len(take), dtype=values.dtype)
        out[~lacking] = values[rows]
        out[lacking] = fill
        return out

    if kind == "categorical":
        categories = _categories(column, frame)
        codes = on_target(np.asarray(_codes(column)[...], dtype=np.int64), -1)
        write_categorical(parent, name, codes, categories, ordered=_ordered(column, frame))
        return

    if kind == "numeric":
        values = on_target(np.asarray(column[...]), 0)
        _write_numbers(parent, name, values, lacking, nullable=False, gaps=padded)
        return

    if kind == "masked":
        enc = _masked_encoding(column)
        mask = on_target(np.asarray(column["mask"][...], dtype=bool), True)
        raw_values = read_whole(column["values"])
        if enc == spec.NULLABLE_STRING_ARRAY:
            values = on_target(decode_str_array(raw_values).astype(object), "").tolist()
        else:
            values = on_target(raw_values, 0)
        write_masked(parent, name, values, mask, enc, na_value=_na_value(column))
        return

    values = on_target(np.asarray(read_str_all(column), dtype=object), "")
    if padded:
        _write_text(parent, name, values, lacking, nullable=False)
    else:
        write_string_array(parent, name, values.tolist())


def _write_matrices(
    dst: Any,
    inputs: _Inputs,
    col_maps: List[np.ndarray],
    row_counts: List[int],
    n_obs: int,
    n_var: int,
    chunk_rows: int,
    fill_value: float,
    console: Console,
) -> None:
    """Concatenate X and every layer shared by all inputs."""
    if all(x is not None for x in inputs.each("X")):
        _concat_matrix(dst, "X", inputs, "X", col_maps, row_counts, n_obs, n_var,
                       chunk_rows, fill_value)

    layer_names = _index_union([inputs.keys(i, "layers") for i in range(len(inputs))])
    if not layer_names:
        return

    layers = write_mapping(dst, "layers")
    for name in layer_names:
        path = f"layers/{name}"
        if not all(layer is not None for layer in inputs.each(path)):
            console.print(
                f"[yellow]Skipping layer {literal(repr(name))}: not present in every input[/]"
            )
            continue
        _concat_matrix(layers, name, inputs, path, col_maps, row_counts, n_obs, n_var,
                       chunk_rows, fill_value)


def _write_obsm(
    dst: Any,
    inputs: _Inputs,
    n_obs: int,
    chunk_rows: int,
    console: Console,
    *,
    lengths: List[int],
    join: str = "inner",
    target_obs: Optional[List[str]] = None,
) -> None:
    """Concatenate obsm entries shared by all inputs."""
    names = _index_union([inputs.keys(i, "obsm") for i in range(len(inputs))])
    if not names:
        return

    obsm = write_mapping(dst, "obsm")
    for name in names:
        path = f"obsm/{name}"
        if not all(entry is not None for entry in inputs.each(path)):
            console.print(
                f"[yellow]Skipping obsm/{literal(name)}: not present in every input[/]"
            )
            continue
        _concat_obsm(
            obsm, name, inputs, path, n_obs, chunk_rows, console,
            lengths=lengths, join=join, target_obs=target_obs,
        )
