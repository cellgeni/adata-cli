"""Reading pycisTopic's pickles without running anything from them.

`pickle.load` calls whatever callable the file names, so loading a pickle
from elsewhere runs its author's code. pycisTopic saves its objects only as
pickles, and the objects hold nothing but numpy arrays, scipy sparse
matrices, pandas frames, builtins, and its own classes. So the file is read
by an unpickler that resolves an allowlist of those names and refuses any
other: an `os.system` in the file is refused by name, never called.

The allowed names are not harmless whatever they are given, so what they
are given is checked too, before numpy, scipy or pandas act on it:

* numpy's dtypes and arrays must hold the state numpy itself writes for
  them (numpy trusts a pickled dtype's flags and item size, which would let
  raw bytes from the file stand for object pointers), and each is given its
  state once, before anything else holds it;
* classes are created empty and given their state, as every pickle of them
  does; they are never constructed from a file's arguments, so pandas never
  parses a dtype or a timezone from it (`dateutil/<path>` opens that path);
* every scipy and pandas object is checked the moment it is complete, and
  one created empty is held by nothing until it has its state: a sparse
  matrix's indices must lie within its shape and its `indptr` rise from 0
  to its entries, a Categorical's and a MultiIndex's codes lie within their
  categories, a nullable array's mask match its values, and a frame's
  blocks fill its rows and hold each column once. scipy's and pandas'
  compiled code indexes with all of these unchecked, and a pickle can hand
  an object to something that iterates or hashes it before the file ends;
* each class's state takes only the form pandas (1.5 to 3) or scipy
  pickles it in, its values of the kinds they hold there, checked before
  pandas builds from it: a frame's name and attrs, which pandas' setters
  hash, a manager's blocks, against its axes, before pandas makes room for
  each column and writes at each one a block names;
* the builtins that take what they are given apart are given only what a
  pickle of them holds: `set` and `frozenset` a list, `OrderedDict` a list
  of pairs, `slice`, `range` and `complex` numbers; and nothing is hashed
  (a dict's keys, a set's items, a name) but Python's and numpy's own
  values, so no pandas code runs to hash one;
* containers are filled only through `dict`, `list` and `set`, never by
  writing into an array that has been checked;
* a length the file names rather than holds (a `range`, a `RangeIndex`, an
  empty array's or a sparse matrix's shape) is at most the bytes the file
  holds (inflated, if gzipped), and anything made for a length (pandas'
  map of a frame's columns, Arrow text's values) is made only once it is
  counted against what holds it, so a pickle of a few hundred bytes cannot
  make the reader, or the conversion after it, allocate gigabytes.

That keeps a crafted file from corrupting memory or reading files through
what it names, but it is still parsed by numpy, scipy and pandas: a pickle
is trusted input, to be read only from a source one would trust with the
data itself.

The pure-Python unpickler is used, so that each opcode can be checked; it
is a few times slower than the C one, which is small beside writing the
data.

pycisTopic itself is not needed. Its classes become inert stand-ins that
hold the restored attributes (`__dict__`); none of its code exists here to
run. numpy, scipy and pandas are resolved to whatever versions are
installed: numpy 2's `numpy._core` for a numpy 1 pickle's `numpy.core`, and
pandas' own table of renamed classes (`pandas.compat.pickle_compat`) for a
pickle written by pycisTopic's pinned pandas 1.5. pyarrow is not needed
either: pandas 3 keeps text in Arrow arrays, and those are decoded here,
every offset checked against the text it indexes, into pandas' own string
arrays.

`sniff` tells a pycisTopic pickle by its first opcodes, read with
`pickletools`, which parses a pickle and executes none of it, from the
first `SNIFF_BYTES` of the file alone.
"""

from __future__ import annotations

import _compat_pickle
import copyreg
import gzip
import importlib
import io
import pickle
import pickletools
import reprlib
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, FrozenSet, Iterable, Iterator, Optional, Tuple

import numpy as np

#: Module prefix of pycisTopic's classes, as its pickles name them.
PYCISTOPIC = "pycisTopic."

#: Opcodes read before deciding a pickle is not pycisTopic's: its object is
#: the outermost one, so its class is named within the first few.
SNIFF_OPCODES = 64

#: Bytes read before deciding: those opcodes lie in the first few hundred.
#: Any file is sniffed, text tables too, and the first letters of a table
#: can read as an opcode taking gigabytes ("B" and a length of "arco").
SNIFF_BYTES = 1 << 16

#: Globals an object's reconstruction names before its class, in protocols
#: 0 and 1: `copy_reg._reconstructor(cls, object, state)`.
_HELPERS = frozenset({
    ("copy_reg", "_reconstructor"), ("copyreg", "_reconstructor"),
    ("__builtin__", "object"), ("builtins", "object"),
})

_NUMPY = {
    "_reconstruct", "scalar", "_frombuffer", "ndarray", "dtype",
}

#: The globals a pycisTopic pickle may name: module -> names. Dates and
#: times are not among them: pandas reads a timezone given as text from a
#: file named in it, and pycisTopic's objects hold none.
ALLOWED: Dict[str, FrozenSet[str]] = {
    **{module: frozenset(_NUMPY) for module in (
        "numpy", "numpy.core.multiarray", "numpy._core.multiarray",
        "numpy.core.numeric", "numpy._core.numeric",
    )},
    **{module: frozenset({f"{kind}_matrix", f"{kind}_array"}) for kind in ("csr", "csc", "coo")
       for module in (f"scipy.sparse._{kind}", f"scipy.sparse.{kind}")},
    "pandas.core.frame": frozenset({"DataFrame"}),
    "pandas.core.series": frozenset({"Series"}),
    "pandas.core.internals.managers": frozenset({"BlockManager", "SingleBlockManager"}),
    "pandas.core.internals.blocks": frozenset({"new_block", "Block", "ObjectBlock"}),
    "pandas._libs.internals": frozenset({"_unpickle_block", "BlockPlacement"}),
    "pandas._libs.arrays": frozenset({"__pyx_unpickle_NDArrayBacked"}),
    "pandas._libs.missing": frozenset({"NA"}),
    "pandas.core.arrays.categorical": frozenset({"Categorical"}),
    "pandas.core.dtypes.dtypes": frozenset({"CategoricalDtype"}),
    "pandas.core.indexes.base": frozenset({"_new_Index", "Index"}),
    "pandas.core.indexes.range": frozenset({"RangeIndex"}),
    "pandas.core.indexes.numeric": frozenset({"Int64Index", "Float64Index", "UInt64Index"}),
    "pandas.core.indexes.category": frozenset({"CategoricalIndex"}),
    "pandas.core.indexes.multi": frozenset({"MultiIndex"}),
    "pandas.core.arrays.integer": frozenset({"IntegerArray", *(
        f"{sign}Int{bits}Dtype" for sign in ("", "U") for bits in (8, 16, 32, 64)
    )}),
    "pandas.core.arrays.floating": frozenset({"FloatingArray", "Float32Dtype", "Float64Dtype"}),
    "pandas.core.arrays.boolean": frozenset({"BooleanArray", "BooleanDtype"}),
    "pandas.core.arrays.string_": frozenset({"StringArray", "StringDtype"}),
    # pandas 3 pickles its classes under their public names.
    "pandas": frozenset({
        "DataFrame", "Series", "Index", "RangeIndex", "MultiIndex", "CategoricalIndex",
        "Categorical", "CategoricalDtype", "StringDtype", "BooleanDtype",
        "Float32Dtype", "Float64Dtype", "NA", *(
            f"{sign}Int{bits}Dtype" for sign in ("", "U") for bits in (8, 16, 32, 64)
        ),
    }),
    "pandas.arrays": frozenset({
        "BooleanArray", "IntegerArray", "FloatingArray", "StringArray", "Categorical",
        "ArrowStringArray",
    }),
    # Text held in Arrow (pandas 3's default, and `string[pyarrow]` in 2.x),
    # and how pyarrow rebuilds the Arrow array: both read here without
    # pyarrow, which is never imported.
    "pandas.core.arrays.string_arrow": frozenset({"ArrowStringArray", "ArrowStringArrayNumpySemantics"}),
    "pyarrow.lib": frozenset({"_restore_array", "type_for_alias", "py_buffer"}),
    "builtins": frozenset({
        "slice", "set", "frozenset", "complex", "bytes", "bytearray", "range", "object",
    }),
    "collections": frozenset({"OrderedDict"}),
    "copyreg": frozenset({"_reconstructor"}),
    "_codecs": frozenset({"encode"}),
}

#: pandas' Arrow-backed string arrays, read as its Python-backed one.
_ARROW_STRING_ARRAYS = frozenset({"ArrowStringArray", "ArrowStringArrayNumpySemantics"})

#: pyarrow's names, and the method of the unpickler each stands for.
_ARROW_CALLS = {"_restore_array": "_arrow_array", "type_for_alias": "_arrow_type", "py_buffer": "_arrow_buffer"}

#: The Arrow types pandas keeps text in, by the alias pyarrow pickles them
#: with, and the width of their offsets.
_ARROW_TEXT = {"string": 4, "utf8": 4, "large_string": 8, "large_utf8": 8}

#: numpy dtype kinds an array may have: no structured or void dtypes,
#: which nothing pycisTopic holds uses.
_KINDS = frozenset("biufcOUSMm")

#: Classes a pickle calls with arguments, as the allowlist names them, and
#: the most arguments it passes: none of them parses a dtype from text, and
#: pandas' managers get no third, which would turn off their own check of
#: their blocks. Any other class is only ever created empty and given its
#: state. What each is given is checked too (`_Unpickler._arguments`).
_CONSTRUCTED = {
    **{("builtins", name): 3 for name in ("slice", "range", "bytes", "bytearray")},
    **{("builtins", name): 1 for name in ("set", "frozenset")},
    ("builtins", "complex"): 2,
    ("collections", "OrderedDict"): 1,
    ("pandas.core.internals.managers", "BlockManager"): 2,
    ("pandas.core.internals.managers", "SingleBlockManager"): 2,
    ("pandas._libs.internals", "BlockPlacement"): 1,
    ("pandas.core.arrays.string_", "StringDtype"): 2,  # (storage, na_value), from pandas 3
}

#: What pandas pickles a DataFrame's or Series' state with (pandas 1.5 to 3):
#: the state is set as attributes as it stands, so nothing else, such as a
#: cache of columns, gets in.
_FRAME_STATE = frozenset({"_mgr", "_data", "_typ", "_metadata", "attrs", "_attrs", "_flags", "name", "_name"})

#: What a scipy matrix pickles: its arrays, its shape, and how it prints.
#: The flags scipy caches about its indices are dropped, so that scipy works
#: them out again from the checked arrays.
_SPARSE_STATE = frozenset({"_shape", "data", "indices", "indptr", "coords", "maxprint", "_maxprint"})
_SPARSE_CACHED = frozenset({"has_canonical_format", "_has_canonical_format",
                            "has_sorted_indices", "_has_sorted_indices"})

#: The keys pandas' `_new_Index` is pickled with, across versions.
_INDEX_KEYS = frozenset({"data", "name", "names", "levels", "codes", "labels", "sortorder",
                         "start", "stop", "step"})

#: What an ArrowStringArray's state holds: its Arrow array (`_data` before
#: pandas 2.1), its dtype, and in pandas 3 a view's read-only flag (with its
#: cache, which every state may carry).
_ARROW_STATE = frozenset({"_pa_array", "_data", "_dtype", "_readonly"})

#: Keys whose hash and equality are Python's own: hashing anything else
#: runs its class's code (pandas' dtypes hash their categories).
_PLAIN = (str, bytes, int, float, complex, bool, type(None))

#: How deep a key may nest tuples: Python hashes them recursively, with no
#: guard on the depth.
_KEY_DEPTH = 32


class PycistopicObject:
    """A pycisTopic object, its attributes restored and nothing more.

    `kind` is its class name (`CistopicObject`, `CistopicLDAModel`, ...).
    """

    kind = "?"

    def __repr__(self) -> str:
        return f"<{self.kind}: {', '.join(sorted(vars(self)))}>"


_STAND_INS: Dict[str, type] = {}


def _stand_in(name: str) -> type:
    if name not in _STAND_INS:
        _STAND_INS[name] = type(name, (PycistopicObject,), {"kind": name})
    return _STAND_INS[name]


class RefusedPickle(pickle.UnpicklingError):
    """A pickle this does not read: it names, calls or holds something a
    pycisTopic object's pickle never does."""


class RefusedGlobal(RefusedPickle):
    pass


class _ArrayClass:
    """`numpy.ndarray` as a pickle names it: the class `_reconstruct` makes,
    and nothing a pickle may call."""

    def __repr__(self) -> str:
        return "numpy.ndarray"


_NDARRAY = _ArrayClass()


class _ArrowType:
    """An Arrow text type, as `type_for_alias` names it: the width of its
    offsets, and nothing a pickle may call."""

    def __init__(self, width: int) -> None:
        self.width = width


class _ArrowText:
    """An Arrow string array, decoded: its values, None where one is
    missing. Only an ArrowStringArray's state takes one."""

    def __init__(self, values: np.ndarray, missing: np.ndarray) -> None:
        self.values, self.missing = values, missing


#: Not found: unlike None, never an object a pickle holds.
_MISSING = object()


def _name(value: Any) -> str:
    if value is _NDARRAY:
        return "numpy.ndarray"
    module = getattr(value, "__module__", None) or type(value).__module__
    name = getattr(value, "__qualname__", None) or type(value).__qualname__
    return f"{module}.{name}"


def _refuse(message: str) -> RefusedPickle:
    return RefusedPickle(f"the pickle {message}, which a pycisTopic object's never does, so it is not read.")


class _Brief(reprlib.Repr):
    """reprlib's short reprs, but for an object other than Python's own
    containers and scalars only its type: its own repr could spell out
    what the pickle shares many times over, in full."""

    def repr_instance(self, value: Any, level: int) -> str:
        if type(value) in _PLAIN or type(value) is slice or isinstance(value, np.generic):
            return super().repr_instance(value, level)
        if value is _NDARRAY or isinstance(value, type) or callable(value):
            return _name(value)  # a class or a function: its name
        return _name(type(value))


_BRIEF = _Brief()
_BRIEF.maxlevel, _BRIEF.maxstring, _BRIEF.maxother = 3, 80, 80


def _shown(value: Any) -> str:
    """`value` as a refusal names it, in brief: a tuple made of the same
    tuple at each level is a few bytes a level in a pickle, and twice as
    long a level written out."""
    return _BRIEF.repr(value)


def _is_count(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) and value >= 0


def _is_integer(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _key_size(value: Any, sizes: Dict[int, int], depth: int = 0) -> Optional[int]:
    """How many values `value` comes to as it is hashed, if it is a key
    Python or numpy hashes without running anything of the pickle's: a
    number, text, None, pandas' NA, or a tuple, frozenset or slice of
    them; None if not. A part the pickle shares is walked once, `sizes`
    holding what it came to, but counted each time it appears, as hashing
    counts it."""
    if type(value) in _PLAIN or isinstance(value, np.generic):
        return 1
    if type(value).__name__ == "NAType" and type(value).__module__.startswith("pandas"):  # pandas' NA
        return 1
    if type(value) is slice:
        parts: Iterable[Any] = (value.start, value.stop, value.step)
    elif type(value) in (tuple, frozenset):
        parts = value
    else:
        return None
    known = sizes.get(id(value))
    if known is not None:
        return known
    if depth >= _KEY_DEPTH:
        raise _refuse(f"nests a key more than {_KEY_DEPTH} deep")
    size = 1
    for part in parts:
        counted = _key_size(part, sizes, depth + 1)
        if counted is None:
            return None
        size += counted
    sizes[id(value)] = size  # `value` is held by the key, and so alive, while `sizes` is used
    return size


def _shape(value: Any, what: str) -> Tuple[int, ...]:
    if type(value) is not tuple or not all(_is_count(n) for n in value):
        raise _refuse(f"gives {what} the shape {_shown(value)}")
    return tuple(int(n) for n in value)


def _size(shape: Tuple[int, ...]) -> int:
    size = 1
    for n in shape:
        size *= n
    return size


def _range_length(span: range) -> int:
    """How many numbers `span` names, even past what `len` can count."""
    if span.step > 0:
        return max(0, (span.stop - span.start + span.step - 1) // span.step)
    return max(0, (span.start - span.stop - span.step - 1) // -span.step)


def check_dtype(dtype: Any, what: str = "an array") -> np.dtype:
    """`dtype`, if it is one numpy builds for itself: a kind pycisTopic's
    arrays use, and the state numpy writes for it (flags, item size,
    alignment), which numpy trusts when it reads a pickle."""
    if not isinstance(dtype, np.dtype):
        raise _refuse(f"gives {what} the dtype {type(dtype).__name__}")
    if dtype.kind not in _KINDS or dtype.names is not None or dtype.subdtype is not None:
        raise _refuse(f"gives {what} the numpy dtype {dtype}")
    if dtype.__reduce__() != np.dtype(dtype.str).__reduce__():
        raise _refuse(f"gives {what} a numpy dtype {dtype.str} whose state numpy never writes for it")
    return dtype


def _array_dtype(dtype: Any) -> np.dtype:
    """An array's dtype: checked, and with items of some size. numpy sizes
    an unsized text dtype (`S`, `U`) to one before making an array of it,
    and an array of items of no size could name any number of them."""
    dtype = check_dtype(dtype)
    if not dtype.itemsize:
        raise _refuse(f"gives a numpy array the dtype {dtype.str}, whose items have no size")
    return dtype


def _vector(state: Dict[str, Any], key: str, kinds: str, what: str) -> np.ndarray:
    value = state.get(key)
    if type(value) is not np.ndarray or value.ndim != 1 or value.dtype.kind not in kinds:
        described = (
            f"a {value.ndim}-d {value.dtype} array" if type(value) is np.ndarray else type(value).__name__
        )
        raise _refuse(f"gives {what} {key} as {described}")
    return value


def _index(state: Dict[str, Any], key: str, what: str) -> np.ndarray:
    """An index array as scipy makes them, and its compiled routines take:
    int32 or int64, in the machine's byte order."""
    value = _vector(state, key, "i", what)
    if value.dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
        raise _refuse(f"gives {what} {key} as {value.dtype}")
    return value


def _within(values: np.ndarray, lo: int, hi: int, what: str) -> None:
    """Every value in [lo, hi)."""
    if values.size and (values.min() < lo or values.max() >= hi):
        raise _refuse(f"holds {what} out of range: from {values.min()} to {values.max()}, outside [{lo}, {hi})")


def check_sparse(matrix: Any) -> None:
    """A scipy matrix's state as scipy would have built it: an array of
    each kind its format needs, a 2-D shape, indices within the shape, and
    an `indptr` rising from 0 to the number of entries. scipy's C++ code
    trusts all of it."""
    kind = type(matrix).__name__.split("_")[0]  # by its class: `format` reads its state
    what = f"a scipy {type(matrix).__name__}"
    state = vars(matrix)
    unknown = sorted(set(state) - _SPARSE_STATE)
    if unknown:
        raise _refuse(f"gives {what} {', '.join(unknown)}")
    shape = state.get("_shape")
    if type(shape) is not tuple or len(shape) != 2 or not all(_is_count(n) for n in shape):
        raise _refuse(f"gives {what} the shape {_shown(shape)}")
    # Plain integers, as scipy makes them: it sizes its arrays from the
    # shape, and `np.uint8(255) + 1` is 0.
    n_rows, n_cols = (int(n) for n in shape)
    matrix._shape = (n_rows, n_cols)
    data = _vector(state, "data", "biufc", what)
    if not data.dtype.isnative:
        raise _refuse(f"gives {what} data as {data.dtype}")
    if kind == "coo":
        coords = state.get("coords")
        if type(coords) is not tuple or len(coords) != 2:
            raise _refuse(f"gives {what} coords that are not a row and a column")
        rows = _index({"row": coords[0]}, "row", what)
        cols = _index({"col": coords[1]}, "col", what)
        if not len(rows) == len(cols) == len(data):
            raise _refuse(f"gives {what} rows, columns and values of different length")
        _within(rows, 0, n_rows, f"{what}'s rows")
        _within(cols, 0, n_cols, f"{what}'s columns")
        matrix.has_canonical_format = False  # scipy sums duplicates when it needs to
        return
    indices = _index(state, "indices", what)
    indptr = _index(state, "indptr", what)
    n_major, n_minor = (n_rows, n_cols) if kind == "csr" else (n_cols, n_rows)
    if len(indptr) != n_major + 1:
        raise _refuse(f"gives {what} an indptr of {len(indptr):,} for {n_major:,} rows")
    bounds = indptr.astype(np.int64)
    if bounds[0] != 0 or (np.diff(bounds) < 0).any():
        raise _refuse(f"gives {what} an indptr that does not rise from 0")
    nnz = int(bounds[-1])
    if nnz > len(indices) or nnz > len(data):
        raise _refuse(f"gives {what} an indptr past its {min(len(indices), len(data)):,} entries")
    if len(indices) != nnz or len(data) != nnz:
        matrix.indices, matrix.data = indices[:nnz], data[:nnz]
        indices = matrix.indices
    _within(indices, 0, n_minor, f"{what}'s indices")


def _is_frame_or_series(value: Any) -> bool:
    import pandas as pd

    return isinstance(value, (pd.DataFrame, pd.Series))


def _placement(locs: Any) -> Any:
    """A block's placement as pandas holds it: from a slice (of integers, as
    a pickle can build one) or an array of integers. Its length comes from
    the slice's bounds or the array held, never by listing what a slice
    names."""
    from pandas._libs.internals import BlockPlacement

    if isinstance(locs, BlockPlacement):
        return locs
    if type(locs) is not slice and not (type(locs) is np.ndarray and locs.ndim == 1 and locs.dtype.kind in "iu"):
        raise _refuse(f"places a block at {type(locs).__name__}")
    try:
        return BlockPlacement(locs)
    except (TypeError, ValueError, OverflowError) as exc:
        raise _refuse(f"places a block at {_shown(locs)} ({exc})") from None


def _check_blocks(blocks: Any, axes: Any, single: bool, what: str, held: int) -> None:
    """A frame's or Series' blocks, (values, placement) pairs, against its
    axes: each block as many rows as the index and as many columns as it
    is placed at, and between them every column once. pandas checks none
    of it when it unpickles a frame, and indexes the blocks by the axes.

    The columns are listed only once they are counted: blocks hold as many
    columns as their data, but for a frame of no rows, whose columns may
    number no more than the `held` bytes."""
    import pandas as pd
    from pandas.api.extensions import ExtensionArray

    if type(axes) is not list or not all(isinstance(axis, pd.Index) for axis in axes):
        raise _refuse(f"gives {what} axes that are not indexes")
    if len(axes) != (1 if single else 2) or (single and len(blocks) != 1):
        raise _refuse(f"gives {what} {len(axes)} axes and {len(blocks)} blocks")
    n_rows = len(axes[-1])
    placed = 0
    for values, locs in blocks:
        if not (type(values) is np.ndarray or isinstance(values, ExtensionArray)):
            raise _refuse(f"gives {what} a block of {type(values).__name__}")
        n_locs = len(locs)
        if single:
            if values.shape != (n_rows,):
                raise _refuse(f"gives {what} {values.shape} values for {n_rows:,} rows")
            continue
        if not (values.shape == (n_locs, n_rows) or (values.ndim == 1 and n_locs == 1 and values.shape[0] == n_rows)):
            raise _refuse(
                f"gives {what} a block of shape {values.shape} for {n_locs:,} columns of {n_rows:,} rows"
            )
        placed += n_locs
    if single:
        return
    n_columns = len(axes[0])
    if placed != n_columns:
        raise _refuse(f"gives {what} blocks that do not hold each of its {n_columns:,} columns once")
    if not n_rows and n_columns > held:
        raise _refuse(f"gives {what} {n_columns:,} columns of no rows, more than the {held:,} bytes it holds")
    columns = (
        np.sort(np.concatenate([np.asarray(locs.as_array, dtype=np.int64) for _, locs in blocks]))
        if blocks else np.zeros(0, dtype=np.int64)
    )
    if not np.array_equal(columns, np.arange(n_columns)):
        raise _refuse(f"gives {what} blocks that do not hold each of its {n_columns:,} columns once")


def _check_manager(manager: Any, what: str, held: int) -> None:
    """A built manager: its blocks of its own number of dimensions, and
    filling its axes (`_check_blocks`)."""
    from pandas.core.internals.blocks import Block
    from pandas.core.internals.managers import SingleBlockManager

    axes, blocks = getattr(manager, "axes", None), getattr(manager, "blocks", None)
    single = isinstance(manager, SingleBlockManager)
    if type(blocks) is not tuple or not all(isinstance(b, Block) and b.ndim == (1 if single else 2) for b in blocks):
        raise _refuse(f"gives {what} a manager without its blocks")
    _check_blocks([(block.values, block.mgr_locs) for block in blocks], axes, single, what, held)


def _state_dict(name: str, state: Any, keys: Iterable[str], required: Iterable[str] = ()) -> Dict[str, Any]:
    """A state that is a dict of `keys` (`required` among them), as pandas
    pickles the class, without its `_cache`: what pandas worked out from
    the rest once the object was used (a dtype's numpy dtype), pickled with
    it, and dropped here for pandas to work out again from what is checked.
    A view's `_readonly` flag (pandas 3) must be a flag."""
    what = f"a {name}"
    if type(state) is not dict:
        raise _refuse(f"gives {what} the state {type(state).__name__}")
    unknown = sorted(map(str, set(state) - set(keys) - {"_cache"}))
    if unknown:
        raise _refuse(f"gives {what} {', '.join(unknown)}")
    missing = sorted(set(required) - set(state))
    if missing:
        raise _refuse(f"gives {what} no {', '.join(missing)}")
    if not isinstance(state.get("_readonly", False), (bool, np.bool_)):
        raise _refuse(f"gives {what} a _readonly of {type(state['_readonly']).__name__}")
    return {k: v for k, v in state.items() if k != "_cache"}


def _backed_state(name: str, state: Any) -> tuple:
    """A Categorical's or a StringArray's state as pandas pickles it: its
    dtype and values, and before pandas 3 a dict of its attributes, which
    pandas sets on it as they stand: empty, or a view's read-only flag."""
    if type(state) is not tuple or len(state) not in (2, 3):
        raise _refuse(f"gives a {name} the state {type(state).__name__}")
    if len(state) == 2:
        return state
    return state[0], state[1], _state_dict(name, state[2], {"_readonly"})


def _check_pandas(value: Any, held: int) -> None:
    """pandas objects whose integer codes its compiled code indexes with
    unchecked: within what they index. Frames and their managers are
    checked by the unpickler, once each."""
    import pandas as pd
    from pandas.core.arrays.masked import BaseMaskedArray

    if isinstance(value, pd.Categorical):
        what = "a Categorical"
        codes, dtype = value._ndarray, value._dtype
        categories = getattr(dtype, "_categories", None) if isinstance(dtype, pd.CategoricalDtype) else None
        if not isinstance(categories, pd.Index):
            raise _refuse(f"gives {what} no categories")
        if type(codes) is not np.ndarray or codes.ndim != 1 or codes.dtype.kind != "i":
            raise _refuse(f"gives {what} its codes as {type(codes).__name__}")
        _within(codes, -1, len(categories), f"{what}'s codes")
    elif isinstance(value, pd.CategoricalDtype):
        categories, ordered = getattr(value, "_categories", None), getattr(value, "_ordered", None)
        if not (categories is None or isinstance(categories, pd.Index)):
            raise _refuse(f"gives a CategoricalDtype the categories {type(categories).__name__}")
        if not (ordered is None or isinstance(ordered, (bool, np.bool_))):
            raise _refuse(f"gives a CategoricalDtype the order {type(ordered).__name__}")
    elif isinstance(value, pd.MultiIndex):
        levels, codes = list(value.levels), list(value.codes)
        if len(levels) != len(codes) or len({len(c) for c in codes}) > 1:
            raise _refuse("gives a MultiIndex levels and codes that do not match")
        for level, level_codes in zip(levels, codes):
            if type(level_codes) is not np.ndarray or level_codes.dtype.kind != "i":
                raise _refuse("gives a MultiIndex codes that are not integers")
            _within(level_codes, -1, len(level), "a MultiIndex's codes")
    elif isinstance(value, BaseMaskedArray):
        data, mask = getattr(value, "_data", None), getattr(value, "_mask", None)
        if (type(data) is not np.ndarray or type(mask) is not np.ndarray
                or mask.dtype != np.bool_ or data.shape != mask.shape):
            raise _refuse(f"gives a {type(value).__name__} a mask that does not match its values")
        if getattr(value.dtype, "numpy_dtype", None) != data.dtype:
            raise _refuse(f"gives a {type(value).__name__} {data.dtype} values for its dtype {value.dtype}")
    elif isinstance(value, pd.arrays.StringArray):
        values = value._ndarray
        if type(values) is not np.ndarray or values.ndim != 1 or values.dtype != object:
            raise _refuse("gives a StringArray values that are not text")
        if not isinstance(value._dtype, pd.StringDtype):
            raise _refuse(f"gives a StringArray the dtype {type(value._dtype).__name__}")
    if isinstance(value, pd.StringDtype) or isinstance(getattr(value, "_dtype", None), pd.StringDtype):
        dtype = value if isinstance(value, pd.StringDtype) else value._dtype
        missing = getattr(dtype, "na_value", None)
        if getattr(dtype, "storage", None) != "python" or not (
            missing is pd.NA or (isinstance(missing, float) and np.isnan(missing))
        ):
            raise _refuse("gives a StringDtype other than Python text missing values as NA or NaN")


class _Counted:
    """The file, its bytes counted as the unpickler reads them: what a
    length the pickle names is held to."""

    def __init__(self, file: BinaryIO) -> None:
        self._file = file
        self.count = 0

    def read(self, size: int = -1) -> bytes:
        data = self._file.read(size)
        self.count += len(data)
        return data

    def readline(self, size: int = -1) -> bytes:
        line = self._file.readline(size)
        self.count += len(line)
        return line


class _Unpickler(pickle._Unpickler):
    """The pure-Python unpickler, every opcode that calls a name, sets an
    object's state or fills a container checked first.

    `_fresh`: objects this pickle created and has not yet given their state;
    each is given it once. `_unbuilt`: those of them that nothing may hold
    until they have their state: numpy arrays and dtypes, and scipy's and
    pandas' objects (but for pandas' dtypes, which some pickles never give
    one).
    """

    dispatch = dict(pickle._Unpickler.dispatch)

    def __init__(self, file: BinaryIO) -> None:
        self._source = _Counted(file)
        super().__init__(self._source)
        self._fresh: Dict[int, Any] = {}
        self._unbuilt: Dict[int, Any] = {}
        self._dtype_args: Dict[int, Tuple[str, bool]] = {}
        self._own: Dict[Tuple[str, int], Callable[..., Any]] = {}
        self._classes: Optional[Dict[int, Tuple[type, int]]] = None
        #: The longest length the pickle names without holding the data
        #: for it, and what names it.
        self._named: Tuple[int, str] = (0, "")
        #: Managers checked, by identity: frames that share one check it once.
        self._managers: Dict[int, Any] = {}

    def load(self) -> Any:
        value = super().load()
        length, what = self._named
        if length > self._source.count:
            raise _refuse(f"names {what}, more than the {self._source.count:,} bytes it holds")
        return value

    def _names_length(self, length: int, what: str) -> None:
        """A length the pickle names rather than holds, held to its bytes
        once it is read."""
        if length > self._named[0]:
            self._named = (length, what)

    # -- names ---------------------------------------------------------

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith(PYCISTOPIC):
            return _stand_in(name)
        # Protocols 0-2 name Python 2's modules (`__builtin__`); the default
        # find_class maps them, so an override must too. Python 3's names
        # are not in the tables.
        if (module, name) in _compat_pickle.NAME_MAPPING:
            module, name = _compat_pickle.NAME_MAPPING[(module, name)]
        module = _compat_pickle.IMPORT_MAPPING.get(module, module)
        module, name = _renamed(module, name)
        if name not in ALLOWED.get(module, ()):
            raise RefusedGlobal(
                f"the pickle asks for {module}.{name}, which a pycisTopic object "
                "never holds, so it is not read."
            )
        if module == "pyarrow.lib":
            return getattr(self, _ARROW_CALLS[name])
        if name in _ARROW_STRING_ARRAYS:
            return _resolve("pandas.arrays", "StringArray")
        value = _resolve(module, name)
        if value is np.ndarray:
            return _NDARRAY
        own = self._wrappers().get(_key(value))
        return own if own is not None else value

    def _constructed(self) -> Dict[int, Tuple[type, int]]:
        """The classes called with arguments, by identity: each and the most
        arguments it is given."""
        if self._classes is None:
            self._classes = {}
            for (module, name), most in _CONSTRUCTED.items():
                try:
                    found = _resolve(module, name)
                except RefusedGlobal:  # pragma: no cover - pandas comes with the extra
                    continue
                self._classes[id(found)] = (found, most)
        return self._classes

    def _wrappers(self) -> Dict[Tuple[str, int], Callable[..., Any]]:
        """The allowlisted callables given checked arguments instead, by the
        real one's identity."""
        if not self._own:
            real = {
                np.dtype: self._dtype,
                copyreg._reconstructor: self._reconstructor,
                _resolve("_codecs", "encode"): self._encode,
                _resolve("numpy._core.multiarray", "_reconstruct"): self._reconstruct,
                _resolve("numpy._core.multiarray", "scalar"): self._scalar,
                _resolve("numpy._core.numeric", "_frombuffer"): self._frombuffer,
            }
            try:
                real[_resolve("pandas.core.indexes.base", "_new_Index")] = self._new_index
                real[_ndarray_backed()] = self._ndarray_backed
            except RefusedGlobal:  # pragma: no cover - pandas comes with the extra
                pass
            self._own = {_key(value): own for value, own in real.items()}
        return self._own

    # -- what may be held, and by what ---------------------------------

    def _created(self, obj: Any, *, fresh: bool = True, built: bool = False) -> Any:
        """`obj`, just made: `fresh` when the pickle may yet give it its
        state (once), `built` when it is complete. A scipy or pandas object
        is checked once complete, and until then is held by nothing (but
        for pandas' dtypes, which some pickles never give a state)."""
        if fresh:
            self._fresh[id(obj)] = obj
        if _is_checked(obj):
            if built:
                self._check(obj)
            elif _needs_state(obj):
                self._unbuilt[id(obj)] = obj
        return obj

    def _check(self, obj: Any) -> None:
        """A scipy or pandas object, complete: checked before anything can
        hold it. A frame's manager is checked once, however many frames
        share it."""
        if type(obj).__module__.startswith("scipy"):
            check_sparse(obj)
            self._names_length(max(obj._shape), f"a scipy {type(obj).__name__} of shape {obj._shape}")
            return
        import pandas as pd
        from pandas.core.internals.managers import BlockManager, SingleBlockManager

        manager = obj
        if _is_frame_or_series(obj):
            manager = vars(obj).get("_mgr")
            kind = SingleBlockManager if isinstance(obj, pd.Series) else BlockManager
            if type(manager) is not kind:
                raise _refuse(f"gives a {type(obj).__name__} a {type(manager).__name__} for its data")
        if type(manager) in (BlockManager, SingleBlockManager):
            if self._managers.get(id(manager)) is not manager:
                _check_manager(manager, f"a {type(obj).__name__}", self._source.count)
                self._managers[id(manager)] = manager
            return
        _check_pandas(obj, self._source.count)

    def _held(self, items: Iterable[Any], by: str) -> None:
        """Refuse an object handed on before it has its state: what it is
        handed to sees it empty."""
        unbuilt = self._unbuilt
        for item in items:
            if unbuilt.get(id(item), _MISSING) is item:
                raise _refuse(f"hands a {_name(type(item))} to {by} before giving it its state")

    def _keys(self, keys: Iterable[Any], as_what: str) -> None:
        """Refuse to hash anything but Python's or numpy's own values:
        hashing a key, or comparing it with another, runs its class's code
        on whatever the pickle gave it. Nor more values than the bytes the
        pickle holds: a key that shares its parts, a tuple of the same
        tuple at each level, is a few bytes a level and hashes twice as
        many values a level. `as_what` names what hashes it (`a key of a
        dict`)."""
        sizes: Dict[int, int] = {}
        for key in keys:
            size = _key_size(key, sizes)
            if size is None:
                raise _refuse(f"hashes a {_name(type(key))} as {as_what}")
            if size > self._source.count:
                raise _refuse(
                    f"hashes a key of {size:,} values as {as_what}, more than the "
                    f"{self._source.count:,} bytes it holds"
                )

    def _operands(self, count: Optional[int] = None) -> list:
        """The items an opcode is about to consume: the last `count`, or all
        since the mark."""
        return self.stack if count is None else self.stack[len(self.stack) - count:]

    # -- calls -----------------------------------------------------------

    def _call(self, func: Any, args: Any) -> Any:
        if type(args) is not tuple:
            raise _refuse(f"calls {_name(func)} with {type(args).__name__} as its arguments")
        self._held(args, _name(func))
        if getattr(func, "__self__", None) is self:
            return func(*args)
        if isinstance(func, type):
            if not args:
                return self._created(func(), built=True)
            found, most = self._constructed().get(id(func), (None, 0))
            if found is not func:
                raise _refuse(f"constructs {_name(func)} from arguments")
            if len(args) > most:
                raise _refuse(f"constructs {_name(func)} from {len(args)} arguments")
            if func.__module__.startswith("pandas") and func.__name__ == "StringDtype":
                return self._string_dtype(*args)
            self._arguments(func, args)
            made = func(*args)
            if func is range:
                self._names_length(_range_length(made), f"a range of {_range_length(made):,}")
            return self._created(made, fresh=False, built=True)
        module = getattr(func, "__module__", "") or ""
        if module.startswith("pandas") and getattr(func, "__name__", "") in ("_unpickle_block", "new_block"):
            self._block_arguments(args)
            return self._created(func(*args), fresh=False, built=True)
        raise _refuse(f"calls {_name(func)}")

    def _arguments(self, func: type, args: tuple) -> None:
        """What a pickle gives each class it constructs, as pickles of it
        hold: anything else would be taken apart (iterated, hashed, read as
        a number) by the class before it could be checked."""
        what = f"{func.__module__}.{func.__qualname__}"
        if func in (slice, range, complex):
            if func is slice:
                numbers = all(arg is None or _is_integer(arg) for arg in args)
            elif func is range:
                numbers = all(_is_integer(arg) for arg in args)
            else:
                numbers = all(isinstance(arg, (int, float, np.integer, np.floating)) for arg in args)
            if not numbers:
                raise _refuse(f"calls {what} with {', '.join(type(a).__name__ for a in args)}")
        elif func in (bytes, bytearray):
            if any(not isinstance(a, (str, bytes)) for a in args):
                raise _refuse(f"calls {func.__name__} with {', '.join(type(a).__name__ for a in args)}")
        elif func in (set, frozenset, OrderedDict):
            (items,) = args
            if type(items) is not list:
                raise _refuse(f"calls {what} with a {_name(type(items))}, where a pickle of one holds a list")
            if func is OrderedDict:
                if not all(type(pair) in (list, tuple) and len(pair) == 2 for pair in items):
                    raise _refuse(f"calls {what} with items that are not pairs")
                self._keys([pair[0] for pair in items], "a key of an OrderedDict")
            else:
                self._keys(items, f"an item of a {func.__name__}")
        else:
            self._manager_arguments(func, args)

    def _manager_arguments(self, func: type, args: tuple) -> None:
        """pandas' managers, given blocks and indexes, and its placements,
        given a slice or an array: before pandas acts on them."""
        import pandas as pd
        from pandas._libs.internals import BlockPlacement
        from pandas.core.internals.blocks import Block
        from pandas.core.internals.managers import SingleBlockManager

        what = f"a {func.__name__}"
        if func is BlockPlacement:
            _placement(args[0])
        elif func is SingleBlockManager:
            if len(args) != 2 or not isinstance(args[0], Block) or not isinstance(args[1], pd.Index):
                raise _refuse(f"builds {what} from {', '.join(type(a).__name__ for a in args)}")
        else:
            blocks, axes = (args + (None,))[:2]
            if (type(blocks) not in (tuple, list) or not all(isinstance(b, Block) for b in blocks)
                    or type(axes) is not list or len(axes) != 2
                    or not all(isinstance(a, pd.Index) for a in axes)):
                raise _refuse(f"builds {what} from something other than blocks and two indexes")
            if sum(len(_placement(block.mgr_locs)) for block in blocks) != len(axes[0]):
                raise _refuse(f"gives {what} blocks that do not hold each of its {len(axes[0]):,} columns once")

    def _block_arguments(self, args: tuple) -> None:
        """pandas' `_unpickle_block(values, placement, ndim)`."""
        from pandas.api.extensions import ExtensionArray

        described = ", ".join(type(a).__name__ for a in args)
        if len(args) != 3:
            raise _refuse(f"builds a pandas block from {described}")
        values, locs, ndim = args
        if not (type(values) is np.ndarray or isinstance(values, ExtensionArray)) or not (
            _is_integer(ndim) and ndim in (1, 2)
        ):
            raise _refuse(f"builds a pandas block from {described}")
        _placement(locs)

    def load_reduce(self) -> None:
        stack = self.stack
        args = stack.pop()
        stack[-1] = self._call(stack[-1], args)

    dispatch[pickle.REDUCE[0]] = load_reduce

    def _new(self, cls: Any, args: Any, kwargs: Any) -> Any:
        if not isinstance(cls, type):
            raise _refuse(f"creates an instance of {_shown(cls)}")
        if args or kwargs:
            raise _refuse(f"constructs {_name(cls)} from arguments")
        return self._created(cls.__new__(cls))

    def load_newobj(self) -> None:
        args = self.stack.pop()
        self.stack[-1] = self._new(self.stack[-1], args, None)

    dispatch[pickle.NEWOBJ[0]] = load_newobj

    def load_newobj_ex(self) -> None:
        kwargs = self.stack.pop()
        args = self.stack.pop()
        self.stack[-1] = self._new(self.stack[-1], args, kwargs)

    dispatch[pickle.NEWOBJ_EX[0]] = load_newobj_ex

    def _instantiate(self, klass: Any, args: Any) -> None:
        self.append(self._new(klass, args, None))

    # -- state -----------------------------------------------------------

    def load_build(self) -> None:
        stack = self.stack
        state = stack.pop()
        inst = stack[-1]
        if self._fresh.pop(id(inst), _MISSING) is not inst:
            raise _refuse(f"sets the state of a {_name(type(inst))} it did not just create, or more than once")
        self._held((state,), "a state")
        if isinstance(inst, np.dtype):
            self._build_dtype(inst, state)
        elif type(inst) is np.ndarray:
            self._build_array(inst, state)
        elif isinstance(inst, PycistopicObject):
            if type(state) is not dict or not all(type(k) is str for k in state):
                raise _refuse(f"gives a {inst.kind} the state {type(state).__name__}")
            inst.__dict__.update(state)
        elif type(inst).__module__.startswith("scipy"):
            if type(state) is not dict or not all(type(k) is str for k in state):
                raise _refuse(f"gives a {type(inst).__name__} the state {type(state).__name__}")
            state = {k: v for k, v in state.items() if k not in _SPARSE_CACHED}
            setstate = getattr(inst, "__setstate__", None)
            if setstate is not None:
                setstate(state)
            else:
                inst.__dict__.update(state)
            self._check(inst)
        elif type(inst).__module__.startswith("pandas"):
            self._build_pandas(inst, state)
        else:
            raise _refuse(f"sets the state of {_name(type(inst))}")
        self._unbuilt.pop(id(inst), None)

    dispatch[pickle.BUILD[0]] = load_build

    def _build_pandas(self, inst: Any, state: Any) -> None:
        """A pandas object's state, in the form pandas pickles its class
        with (pandas 1.5 to 3), checked before pandas builds from it, and the
        object checked once built. No other pandas object is given a state
        by a pickle: an index is rebuilt from `_new_Index`'s keys, a block by
        `_unpickle_block`."""
        import pandas as pd
        from pandas.core.arrays.masked import BaseMaskedArray
        from pandas.core.dtypes.dtypes import BaseMaskedDtype
        from pandas.core.internals.managers import BlockManager, SingleBlockManager

        if _is_frame_or_series(inst):
            self._check_frame_state(inst, state)
            inst.__setstate__(state)
        elif type(inst) in (BlockManager, SingleBlockManager):
            self._check_manager_state(inst, state)
            inst.__setstate__(state)
        elif isinstance(inst, pd.arrays.StringArray) and type(state) is dict and isinstance(
            state.get("_pa_array", state.get("_data")), _ArrowText
        ):
            inst.__setstate__(self._from_arrow(state))
        elif isinstance(inst, (pd.Categorical, pd.arrays.StringArray)):
            inst.__setstate__(_backed_state(type(inst).__name__, state))
        elif isinstance(inst, BaseMaskedArray):
            state = _state_dict(type(inst).__name__, state, {"_data", "_mask", "_dtype", "_readonly"},
                                required={"_data", "_mask"})
            if "_dtype" in state and not isinstance(state["_dtype"], BaseMaskedDtype):
                raise _refuse(f"gives a {type(inst).__name__} the dtype {type(state['_dtype']).__name__}")
            inst.__dict__.update(state)
        elif isinstance(inst, pd.CategoricalDtype):
            inst.__setstate__(_state_dict(type(inst).__name__, state, {"categories", "ordered"}))
        elif isinstance(inst, pd.StringDtype):
            # Before pandas 2.3, a StringDtype was pickled as its storage.
            # Text is held in Python strings here, Arrow's too.
            state = _state_dict(type(inst).__name__, state, {"storage", "_na_value"})
            if state.get("storage") == "pyarrow_numpy":
                state.update(storage="python", _na_value=np.nan)
            elif state.get("storage") == "pyarrow":
                state["storage"] = "python"
            setstate = getattr(inst, "__setstate__", None)
            if setstate is not None:
                setstate(state)
            else:  # pragma: no cover - pandas before 2.3, as the floors job has it
                inst.__dict__.update(state)
        elif isinstance(inst, BaseMaskedDtype):
            _state_dict(type(inst).__name__, state, set())  # complete when created: at most its cache
        else:
            raise _refuse(f"sets the state of a pandas {type(inst).__name__}")
        self._check(inst)

    def _check_frame_state(self, frame: Any, state: Any) -> None:
        """A DataFrame's or Series' state as pandas pickles it: a dict of
        `_FRAME_STATE`'s keys, each holding what pandas puts there. pandas
        sets a name and attrs through the class's own setters, which hash
        the name and attrs' keys: both must be Python's own values."""
        what = f"a {type(frame).__name__}"
        if type(state) is not dict:
            raise _refuse(f"gives {what} the state {type(state).__name__}")
        unknown = sorted(map(str, set(state) - _FRAME_STATE))
        if unknown:
            raise _refuse(f"gives {what} {', '.join(unknown)}")
        for key, value in state.items():
            if key in ("name", "_name"):
                self._keys([value], f"the name of {what}")
                fits = True
            elif key in ("attrs", "_attrs"):
                fits = value is None or type(value) is dict
                if fits and value:
                    self._keys(value, f"a key of {what}'s attrs")
            elif key == "_flags":
                fits = type(value) is dict and set(value) <= {"allows_duplicate_labels"} and all(
                    isinstance(v, (bool, np.bool_)) for v in value.values()
                )
            elif key == "_metadata":
                fits = type(value) is list and all(v in ("name", "_name") for v in value)
            elif key == "_typ":
                fits = type(value) is str
            else:  # its manager, checked once the frame is built
                fits = True
            if not fits:
                raise _refuse(f"gives {what} {key} of {type(value).__name__}")

    def _check_manager_state(self, manager: Any, state: Any) -> None:
        """A manager's state as pandas 1.5 pickles it, checked as a built
        manager is, but before pandas builds the manager from it: pandas
        makes room for each column it names, and writes at each column its
        blocks are placed at."""
        from pandas.core.internals.managers import SingleBlockManager

        what = f"a {type(manager).__name__}"
        legacy = state[3].get("0.14.1") if type(state) is tuple and len(state) >= 4 and type(state[3]) is dict else None
        axes = legacy.get("axes") if type(legacy) is dict else None
        blocks = legacy.get("blocks") if type(legacy) is dict else None
        if type(blocks) is not list or not all(type(block) is dict for block in blocks):
            raise _refuse(f"gives {what} a state without its axes and blocks")
        pairs = [(block.get("values"), _placement(block.get("mgr_locs"))) for block in blocks]
        _check_blocks(pairs, axes, isinstance(manager, SingleBlockManager), what, self._source.count)

    # -- containers: only dict, list and set are filled --------------------

    def _fill(self, target: Any, kinds: Tuple[type, ...], items: list, by: str, keys: list, as_what: str) -> None:
        if type(target) not in kinds:
            raise _refuse(f"{by} into a {_name(type(target))}")
        self._held(items, f"a {type(target).__name__}")
        self._keys(keys, f"{as_what} of a {type(target).__name__}")

    def load_append(self) -> None:
        self._fill(self.stack[-2], (list,), self.stack[-1:], "appends", [], "")
        super().load_append()

    dispatch[pickle.APPEND[0]] = load_append

    def load_appends(self) -> None:
        self._fill(self.metastack[-1][-1], (list,), self.stack, "appends", [], "")
        super().load_appends()

    dispatch[pickle.APPENDS[0]] = load_appends

    def load_setitem(self) -> None:
        self._fill(self.stack[-3], (dict, OrderedDict), self.stack[-2:], "writes", self.stack[-2:-1], "a key")
        super().load_setitem()

    dispatch[pickle.SETITEM[0]] = load_setitem

    def load_setitems(self) -> None:
        self._fill(self.metastack[-1][-1], (dict, OrderedDict), self.stack, "writes", self.stack[0::2], "a key")
        super().load_setitems()

    dispatch[pickle.SETITEMS[0]] = load_setitems

    def load_additems(self) -> None:
        self._fill(self.metastack[-1][-1], (set,), self.stack, "adds", self.stack, "an item")
        super().load_additems()

    dispatch[pickle.ADDITEMS[0]] = load_additems

    def _packed(load: Callable[[Any], None], count: Optional[int], hashed: Optional[Tuple[slice, str]]) -> Callable[[Any], None]:  # type: ignore[misc]
        def packed(self: "_Unpickler") -> None:
            operands = self._operands(count)
            if self._unbuilt:
                self._held(operands, "a tuple, list, dict or set")
            if hashed is not None:
                self._keys(operands[hashed[0]], hashed[1])
            load(self)

        return packed

    for _opcode, _count, _hashed in (
        (pickle.TUPLE, None, None), (pickle.TUPLE1, 1, None), (pickle.TUPLE2, 2, None),
        (pickle.TUPLE3, 3, None), (pickle.LIST, None, None),
        (pickle.DICT, None, (slice(0, None, 2), "a key of a dict")),
        (pickle.FROZENSET, None, (slice(None), "an item of a frozenset")),
    ):
        dispatch[_opcode[0]] = _packed(dispatch[_opcode[0]], _count, _hashed)
    del _opcode, _count, _hashed, _packed

    # -- numpy -----------------------------------------------------------

    def _dtype(self, spec: Any, align: Any = False, copy: Any = True) -> np.dtype:
        """`numpy.dtype(spec, align, copy)`, from a type's name only; always
        a copy, so the state set on it next is set on nothing else."""
        if type(spec) is not str:
            raise _refuse(f"builds a numpy dtype from {type(spec).__name__}")
        try:
            dtype = np.dtype(spec, bool(align), True)
        except (TypeError, ValueError) as exc:
            raise _refuse(f"builds the numpy dtype {spec!r} ({exc})") from None
        check_dtype(dtype, "a dtype")
        self._dtype_args[id(dtype)] = (spec, bool(align))
        self._unbuilt[id(dtype)] = dtype
        return self._created(dtype)

    def _build_dtype(self, dtype: np.dtype, state: Any) -> None:
        """The state set first on a copy, and only on `dtype` when the copy
        comes out as numpy builds that dtype: so `dtype`, which an array may
        already use, is never wrong, even until the refusal."""
        spec, align = self._dtype_args.pop(id(dtype))
        if type(state) is not tuple:
            raise _refuse(f"gives a numpy dtype the state {type(state).__name__}")
        probe = np.dtype(spec, align, True)
        try:
            probe.__setstate__(state)
        except Exception as exc:  # numpy's own refusal of the tuple
            raise _refuse(f"gives the numpy dtype {spec!r} the state {_shown(state)} ({exc})") from None
        check_dtype(probe, "a dtype")
        dtype.__setstate__(state)

    def _reconstruct(self, subtype: Any, shape: Any, typecode: Any = b"b") -> np.ndarray:
        """numpy's `_reconstruct`, as numpy pickles an array: an empty
        ndarray, given its state next."""
        if subtype is not _NDARRAY:
            raise _refuse(f"reconstructs {_shown(subtype)} through numpy's _reconstruct")
        if shape != (0,) or type(shape) is not tuple:
            raise _refuse(f"reconstructs an array of shape {_shown(shape)} through numpy's _reconstruct")
        array = np.ndarray.__new__(np.ndarray, (0,), np.dtype("b"))
        self._unbuilt[id(array)] = array
        return self._created(array)

    def _build_array(self, array: np.ndarray, state: Any) -> None:
        """An array's state: its shape, a checked dtype, and data that fills
        the shape exactly, as numpy writes it."""
        if type(state) is not tuple or len(state) not in (4, 5):
            raise _refuse(f"gives a numpy array the state {type(state).__name__}")
        shape, dtype, fortran, raw = state[-4:]
        if len(state) == 5 and not _is_count(state[0]):
            raise _refuse(f"gives a numpy array the version {_shown(state[0])}")
        shape = _shape(shape, "a numpy array")
        dtype = _array_dtype(dtype)
        if not isinstance(fortran, (bool, int)):
            raise _refuse(f"gives a numpy array the order {_shown(fortran)}")
        size = _size(shape)
        if dtype.hasobject:
            if type(raw) is not list or len(raw) != size:
                raise _refuse(f"gives a numpy object array of {size:,} items its data as {type(raw).__name__}")
        elif type(raw) not in (bytes, bytearray) or len(raw) != size * dtype.itemsize:
            length = len(raw) if isinstance(raw, (bytes, bytearray)) else type(raw).__name__
            raise _refuse(
                f"gives a numpy {dtype} array of shape {shape} {length} bytes of data, "
                f"not {size * dtype.itemsize:,}"
            )
        if not size and shape:
            self._names_length(max(shape), f"an empty numpy array of shape {shape}")
        array.__setstate__(state)

    def _frombuffer(self, buffer: Any, dtype: Any, shape: Any, order: Any) -> np.ndarray:
        """numpy's `_frombuffer` (protocol 5): a checked dtype, and a buffer
        the shape fills exactly."""
        from numpy import frombuffer

        dtype = _array_dtype(dtype)
        shape = _shape(shape, "a numpy array")
        if dtype.hasobject or type(buffer) not in (bytes, bytearray) or order not in ("C", "F"):
            raise _refuse(f"builds a numpy {dtype} array from {type(buffer).__name__}")
        if len(buffer) != _size(shape) * dtype.itemsize:
            raise _refuse(f"gives a numpy {dtype} array of shape {shape} {len(buffer):,} bytes of data")
        if not _size(shape) and shape:
            self._names_length(max(shape), f"an empty numpy array of shape {shape}")
        return frombuffer(buffer, dtype=dtype).reshape(shape, order=order)

    def _scalar(self, dtype: Any, raw: Any = None) -> Any:
        """numpy's `scalar`: bytes as wide as the dtype's items. numpy
        never pickles a scalar of objects, and refuses to read one."""
        dtype = check_dtype(dtype, "a scalar")
        if dtype.hasobject:
            raise _refuse("gives numpy a scalar of objects")
        if type(raw) is not bytes or len(raw) != dtype.itemsize:
            raise _refuse(f"gives a numpy {dtype} scalar {type(raw).__name__} of the wrong size")
        return np.frombuffer(raw, dtype=dtype)[0]

    # -- builtins and pandas -------------------------------------------

    def _encode(self, text: Any, encoding: Any = "utf-8") -> bytes:
        """`_codecs.encode`, which protocols 0-2 write bytes with."""
        if type(text) is not str or encoding not in ("latin1", "latin-1"):
            raise _refuse(f"encodes {type(text).__name__} as {_shown(encoding)}")
        return text.encode("latin-1")

    def _reconstructor(self, cls: Any, base: Any, state: Any) -> Any:
        """`copyreg._reconstructor` as protocols 0 and 1 write it: an empty
        instance, given its state next."""
        if base is not object or state is not None or not isinstance(cls, type):
            raise _refuse(f"calls copyreg._reconstructor for {_shown(cls)} from {_shown(base)}")
        return self._created(object.__new__(cls))

    def _new_index(self, cls: Any, d: Any) -> Any:
        """pandas' `_new_Index(cls, d)`, which passes `d` to the class: only
        the keys pandas pickles an index with, so never a dtype or a
        timezone to parse, and each of the kind pandas pickles there."""
        import pandas as pd
        from pandas.api.extensions import ExtensionArray
        from pandas.core.indexes.base import _new_Index

        if not (isinstance(cls, type) and issubclass(cls, pd.Index)) or type(d) is not dict:
            raise _refuse(f"builds an index with pandas' _new_Index from {_shown(cls)}")
        unknown = sorted(set(d) - _INDEX_KEYS)
        if unknown:
            raise _refuse(f"builds a {cls.__name__} with {', '.join(map(str, unknown))}")
        what = f"builds a {cls.__name__} from"
        data = d.get("data", None)
        if not (data is None or type(data) is np.ndarray or isinstance(data, ExtensionArray)):
            raise _refuse(f"{what} {type(data).__name__}")
        if not all(d.get(key) is None or _is_integer(d[key]) for key in ("start", "stop", "step", "sortorder")):
            raise _refuse(f"{what} bounds that are not integers")
        levels, codes = d.get("levels"), d.get("codes", d.get("labels"))
        if levels is not None or codes is not None:
            if (type(levels) is not list or not all(isinstance(level, pd.Index) for level in levels)
                    or type(codes) is not list
                    or not all(type(c) is np.ndarray and c.ndim == 1 for c in codes)):
                raise _refuse(f"{what} levels and codes that are not indexes and arrays")
        names = d.get("names")
        if names is not None and type(names) not in (list, tuple):
            raise _refuse(f"{what} names given as {type(names).__name__}")
        self._keys([d.get("name"), *(names or ())], f"the name of a {cls.__name__}")
        index = _new_Index(cls, d)
        self._names_length(len(index), f"an index of {len(index):,}")
        return self._created(index, fresh=False, built=True)

    def _ndarray_backed(self, cls: Any, checksum: Any, state: Any = None) -> Any:
        """pandas' unpickling of its Categorical and StringArray."""
        import pandas as pd

        if cls not in (pd.Categorical, pd.arrays.StringArray):
            raise _refuse(f"builds {_shown(cls)} through pandas' __pyx_unpickle_NDArrayBacked")
        if state is not None:
            state = _backed_state(cls.__name__, state)
        built = _ndarray_backed()(cls, checksum, state)
        return self._created(built, fresh=state is None, built=state is not None)

    def _string_dtype(self, storage: Any = None, na_value: Any = _MISSING) -> Any:
        """pandas' `StringDtype(storage, na_value)`, held in Python strings
        whatever storage it names: Arrow's text is decoded here, so pyarrow
        is not needed. Missing values are pandas' NA, or NaN as pandas 3's
        `str` has them, where this pandas has that."""
        import pandas as pd

        if storage not in (None, "python", "pyarrow", "pyarrow_numpy"):
            raise _refuse(f"builds a StringDtype held in {_shown(storage)}")
        if storage == "pyarrow_numpy":
            na_value = np.nan
        if na_value is _MISSING or na_value is pd.NA:
            return pd.StringDtype("python")
        if not (isinstance(na_value, float) and np.isnan(na_value)):
            raise _refuse(f"builds a StringDtype whose missing values are {_shown(na_value)}")
        try:
            return pd.StringDtype("python", na_value=np.nan)
        except TypeError:  # pragma: no cover - pandas before 2.3, whose text misses values as NA only
            return pd.StringDtype("python")

    # -- Arrow text, read without pyarrow --------------------------------

    def _arrow_type(self, alias: Any) -> _ArrowType:
        """pyarrow's `type_for_alias`, for the types pandas keeps text in:
        `string`, whose offsets are int32, and `large_string`, int64."""
        width = _ARROW_TEXT.get(alias) if type(alias) is str else None
        if width is None:
            raise _refuse(f"rebuilds an Arrow array of type {_shown(alias)}")
        return _ArrowType(width)

    def _arrow_buffer(self, data: Any) -> bytes:
        """pyarrow's `py_buffer`: the bytes, as they are."""
        if type(data) not in (bytes, bytearray):
            raise _refuse(f"builds an Arrow buffer from {type(data).__name__}")
        return bytes(data)

    def _arrow_array(self, data: Any) -> _ArrowText:
        """pyarrow's `_restore_array`, for an Arrow string array: decoded to
        Python strings. Its length is held to the offsets it has before
        anything is made for its values, every offset is checked to rise
        within the text it indexes, the validity bitmap to cover the values,
        and the text to be UTF-8."""
        if type(data) is not tuple or len(data) != 7:
            raise _refuse(f"rebuilds an Arrow array from {type(data).__name__}")
        kind, length, null_count, offset, buffers, children, dictionary = data
        if type(kind) is not _ArrowType:
            raise _refuse(f"rebuilds an Arrow array of {_name(type(kind))}")
        if not (_is_count(length) and _is_count(offset) and _is_integer(null_count)):
            raise _refuse("rebuilds an Arrow array whose length or offset is not a count")
        if (children != [] or dictionary is not None or type(buffers) is not list or len(buffers) != 3
                or not all(b is None or type(b) is bytes for b in buffers)):
            raise _refuse("rebuilds an Arrow string array from parts a string array never has")
        validity, offsets, text = buffers
        length, offset, width = int(length), int(offset), kind.width
        if not length:
            return _ArrowText(np.empty(0, dtype=object), np.zeros(0, dtype=bool))
        if offsets is None or len(offsets) // width < offset + length + 1:
            raise _refuse(f"gives an Arrow string array of {length:,} values too few offsets")
        bounds = np.frombuffer(offsets, dtype=f"<i{width}", count=offset + length + 1)[offset:].astype(np.int64)
        text = text or b""
        if bounds[0] < 0 or bounds[-1] > len(text) or (np.diff(bounds) < 0).any():
            raise _refuse(f"gives an Arrow string array offsets outside its {len(text):,} bytes of text")
        missing = np.zeros(length, dtype=bool)
        if validity is not None:
            if len(validity) * 8 < offset + length:
                raise _refuse("gives an Arrow string array a validity bitmap shorter than its values")
            bits = np.unpackbits(np.frombuffer(validity, dtype=np.uint8), count=offset + length, bitorder="little")
            missing = ~bits[offset:].astype(bool)
        values = np.full(length, None, dtype=object)
        starts, ends = bounds[:-1].tolist(), bounds[1:].tolist()
        try:
            for i in np.flatnonzero(~missing).tolist():
                values[i] = text[starts[i] : ends[i]].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _refuse(f"gives an Arrow string array text that is not UTF-8 ({exc.reason})") from None
        return _ArrowText(values, missing)

    def _from_arrow(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """An ArrowStringArray's state, as the StringArray it is read as:
        the decoded text, missing values as its dtype has them. Its cache
        and its read-only flag (pandas 3 sets one on a view, such as the
        text index of every Series it pickles) are dropped with it: the
        decoded values are its own."""
        import pandas as pd

        state = _state_dict("ArrowStringArray", state, _ARROW_STATE)
        text, dtype = state.get("_pa_array", state.get("_data")), state.get("_dtype")
        if not isinstance(dtype, pd.StringDtype):
            raise _refuse(f"gives an ArrowStringArray the dtype {type(dtype).__name__}")
        values = text.values.copy()
        values[text.missing] = dtype.na_value
        return {"_ndarray": values, "_dtype": dtype}


def _is_checked(obj: Any) -> bool:
    """An object of scipy's or pandas', checked once complete."""
    return not isinstance(obj, (PycistopicObject, np.dtype, np.ndarray)) and (
        type(obj).__module__.startswith(("scipy", "pandas"))
    )


def _needs_state(obj: Any) -> bool:
    """Whether an object created empty is incomplete until it has its state:
    every one of scipy's and pandas' but pandas' dtypes, which pickles of
    some (`Int64Dtype`) never give one, and whose empty instances are
    plain Python objects."""
    if type(obj).__module__.startswith("scipy"):
        return True
    from pandas.api.extensions import ExtensionDtype

    return not isinstance(obj, ExtensionDtype)


def _ndarray_backed() -> Callable[..., Any]:
    # Looked up by name: in a class body, `__pyx_...` would be mangled.
    return _resolve("pandas._libs.arrays", "__pyx_unpickle_NDArrayBacked")


def _key(value: Any) -> Tuple[str, int]:
    return ("callable", id(value))


def _renamed(module: str, name: str) -> Tuple[str, str]:
    """pandas' table of classes renamed or moved since they were pickled."""
    if module.startswith("pandas"):
        from pandas.compat import pickle_compat

        renames = getattr(pickle_compat, "_class_locations_map", {})
        if (module, name) in renames:
            return renames[(module, name)]
    return module, name


def _resolve(module: str, name: str) -> Any:
    if module.startswith("numpy.core") or module.startswith("numpy._core"):
        # numpy 2 renamed numpy.core to numpy._core, and keeps the old name
        # only as a deprecated alias.
        suffix = module.split(".", 2)[2]
        for candidate in (f"numpy._core.{suffix}", f"numpy.core.{suffix}"):
            try:
                return getattr(importlib.import_module(candidate), name)
            except (ImportError, AttributeError):
                continue
    if module.startswith("scipy.sparse"):
        import scipy.sparse

        return getattr(scipy.sparse, name)
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError):
        raise RefusedGlobal(
            f"the pickle asks for {module}.{name}, which this pandas or numpy "
            "does not have."
        ) from None


@contextmanager
def open_pickle(path: Path) -> Iterator[BinaryIO]:
    """The file as bytes, inflated if gzipped (by its magic bytes, not its name)."""
    with open(path, "rb") as raw:
        gzipped = raw.read(2) == b"\x1f\x8b"
    if gzipped:
        with gzip.open(path, "rb") as fh:
            yield fh
    else:
        with open(path, "rb") as fh:
            yield fh


def load(path: Path) -> Any:
    """Unpickle `path` through the allowlist and the checks."""
    with open_pickle(path) as fh:
        return _Unpickler(fh).load()


def pickled_class(path: Path) -> Optional[str]:
    """The pycisTopic class a pickle holds (`CistopicObject`, ...), from its
    first opcodes alone, in its first `SNIFF_BYTES`; None for any other
    file."""
    try:
        with open_pickle(path) as fh:
            head = fh.read(SNIFF_BYTES)
    except Exception:  # unreadable, or a gzip that is not one: not this format
        return None
    # A pickle opens with PROTO (protocol 2 and later) or, in protocols 0
    # and 1, with the GLOBAL that names its object's class or copy_reg's.
    if head[:1] not in (b"\x80", b"c"):
        return None
    strings: list = []
    try:
        for i, (op, arg, _) in enumerate(pickletools.genops(io.BytesIO(head))):
            if i >= SNIFF_OPCODES:
                return None
            if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
                strings.append(arg)
            elif op.name in ("STACK_GLOBAL", "GLOBAL"):
                if op.name == "GLOBAL":
                    module, _, name = str(arg).partition(" ")
                elif len(strings) >= 2:
                    module, name = strings[-2], strings[-1]
                else:
                    return None
                if (module, name) in _HELPERS:
                    continue  # the class itself comes next
                return name if module.startswith(PYCISTOPIC) else None
    except Exception:  # not a pickle, or one cut short within the head: not this format
        return None
    return None


def sniff(path: Path) -> bool:
    path = Path(path)
    return path.is_file() and pickled_class(path) is not None
