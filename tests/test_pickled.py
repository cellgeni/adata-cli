"""The restricted unpickler: what a crafted pickle cannot get past.

`formats/pickled.py` reads pycisTopic's pickles through an allowlist of the
names a pycisTopic object holds, and checks what numpy, scipy and pandas are
given before any of them acts on it. Every crafted pickle here names only
allowlisted globals: the checks are what refuse it.

The crafted files are loaded in a child process, because before the checks
some of them crashed the interpreter, which would have taken the test run
with it. The child loads the file and then uses what it got, as a
conversion would, so a pickle that slipped through shows as a crash or a
wrong answer rather than as nothing. Once the child shows a file refused,
it is loaded here too, where the same check refuses it and coverage sees
which one did.
"""

from __future__ import annotations

import copyreg
import io
import pickle
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest

from adata.formats import pickled
from tests.conftest import _pycistopic_classes, write_cistopic_pickle, write_imputed_pickle

pd = pytest.importorskip("pandas")
sp = pytest.importorskip("scipy.sparse")

_reconstruct = np.ndarray.__reduce__(np.zeros(1))[0]

try:  # the oracle for Arrow text, where it is installed; the reader never needs it
    import pyarrow as pa
except ImportError:  # pragma: no cover - pyarrow comes with the dev extra
    pa = None


class _Crafted:
    """Pickles as `func(*args)`, then `state` set on what that returned:
    the REDUCE and BUILD a crafted file holds."""

    def __init__(self, func, args, state=None):
        self.func, self.args, self.state = func, args, state

    def __reduce__(self):
        if self.state is None:
            return self.func, self.args
        return self.func, self.args, self.state


class _New:
    """Pickles as `cls.__new__(cls)` (NEWOBJ), then `state` set on it: how
    protocol 2 and later write a class's instance. `__class__` is what the
    pickler checks NEWOBJ's class against."""

    def __init__(self, cls, state):
        self.cls, self.state = cls, state

    @property
    def __class__(self):
        return self.cls

    def __reduce_ex__(self, protocol):
        return copyreg.__newobj__, (self.cls,), self.state


class _Global:
    """A global as a crafted pickle names it, by its name alone: pyarrow's
    functions are named so whether or not pyarrow is installed."""

    def __init__(self, module, name):
        self.module, self.name = module, name

    def __call__(self, *args):  # pragma: no cover - only ever pickled
        raise NotImplementedError


class _Pickler(pickle._Pickler):
    """Python's pickler, writing a `_Global` as the GLOBAL it names."""

    dispatch = dict(pickle._Pickler.dispatch)

    def _save_by_name(self, obj):
        self.write(pickle.GLOBAL + f"{obj.module}\n{obj.name}\n".encode())

    dispatch[_Global] = _save_by_name


def _dumps(obj, protocol: int = 4) -> bytes:
    out = io.BytesIO()
    _Pickler(out, protocol).dump(obj)
    return out.getvalue()


def _array(dtype, shape, raw):
    """An ndarray as numpy pickles one, with whatever state is given."""
    return _Crafted(_reconstruct, (np.ndarray, (0,), b"b"), (1, shape, dtype, False, raw))


def _dtype(spec, state):
    """A numpy dtype as numpy pickles one, with whatever state is given."""
    return _Crafted(np.dtype, (spec, False, True), state)


# The child: load, then use what was loaded as a conversion would. Exit 1
# with REFUSED when the unpickler refuses; OPENED lists the watched path if
# anything opened it.
_CHILD = r"""
import sys
watched = sys.argv[2] if len(sys.argv) > 2 else None
opened = []
if watched:
    sys.addaudithook(lambda event, args: opened.append(args[0])
                     if event == "open" and str(args[0]) == watched else None)
from adata.formats import pickled
try:
    try:
        obj = pickled.load(sys.argv[1])
    except pickled.RefusedPickle as exc:
        print("REFUSED", exc)
        sys.exit(1)
    import numpy as np
    import scipy.sparse as sp
    values = list(vars(obj).values()) if isinstance(obj, pickled.PycistopicObject) else [obj]
    for value in values:
        if sp.issparse(value):
            print(value.tocsr().toarray().sum())
        else:
            print(repr(value)[:200])
    print("LOADED")
finally:
    if opened:
        print("OPENED", opened)
"""


def _load_isolated(path: Path, watched: Path = None) -> subprocess.CompletedProcess:
    args = [sys.executable, "-c", _CHILD, str(path)] + ([str(watched)] if watched else [])
    return subprocess.run(args, capture_output=True, text=True, timeout=120)


def _write(path: Path, obj, protocol: int = 4) -> Path:
    path.write_bytes(_dumps(obj, protocol=protocol))
    return path


def _refused(result: subprocess.CompletedProcess, *phrases: str) -> str:
    output = result.stdout + result.stderr
    assert result.returncode == 1 and "REFUSED" in result.stdout, (result.returncode, output[-2000:])
    for phrase in phrases:
        assert phrase in result.stdout, result.stdout
    assert "OPENED" not in result.stdout, result.stdout
    # Refused in the child, so refused here by the same check, before
    # anything acts on what the file holds.
    with pytest.raises(pickled.RefusedPickle):
        pickled.load(result.args[3])
    return result.stdout


# ---------------------------------------------------------------------------
# numpy: dtypes and arrays


@pytest.mark.parametrize(
    "dtype, raw",
    [
        # A structured dtype with an object field whose pickled flags were
        # cleared: numpy then treats the field's pointer as plain bytes.
        (_dtype("V8", (3, "|", None, ("f0",), {"f0": (np.dtype("O"), 0)}, 8, 1, 0)), b"\x41" * 8),
        # A plain object dtype with its flags cleared: the raw bytes become
        # the array's object pointers.
        (_dtype("O8", (3, "|", None, None, None, -1, -1, 0)), b"\x41" * 8),
        # A text dtype claiming 7 bytes an item, which UCS-4 text never is.
        (_dtype("U1", (3, "<", None, None, None, 7, 3, 8)), b"\x41" * 7),
    ],
    ids=["structured", "object", "itemsize"],
)
def test_a_dtype_whose_pickled_state_numpy_never_writes_is_refused(tmp_path, dtype, raw):
    """F040: numpy trusts the flags and item size a pickled dtype carries,
    so a dtype could claim no objects while holding them, and raw bytes
    from the file were read as object pointers: the interpreter crashed
    (or worse), with only allowlisted names in the file."""
    path = _write(tmp_path / "evil.pkl", _array(dtype, (1,), raw))
    _refused(_load_isolated(path), "dtype")


def test_the_crafted_dtype_is_refused_inside_a_cistopic_object_too(tmp_path):
    """F040, end to end: the crafted array as a CistopicObject's cell
    names, which the converter iterates while planning."""
    import scipy.sparse as sp

    classes = _pycistopic_classes()
    obj = classes["CistopicObject"]()
    obj.fragment_matrix = sp.csr_matrix(np.ones((1, 1), dtype=np.int32))
    obj.region_names = ["r0"]
    obj.cell_names = _array(_dtype("O8", (3, "|", None, None, None, -1, -1, 0)), (1,), b"\x41" * 8)
    path = _write(tmp_path / "evil.pkl", obj)
    out = tmp_path / "out.h5ad"
    result = subprocess.run(
        [sys.executable, "-c", "from adata.cli import app; app()", "convert", str(path), "-o", str(out)],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 1, (result.returncode, result.stdout[-2000:], result.stderr[-2000:])
    assert "whose state numpy never writes" in " ".join((result.stdout + result.stderr).split())
    assert not out.exists()


def test_array_data_that_does_not_fill_the_shape_is_refused(tmp_path):
    path = _write(tmp_path / "short.pkl", _array(np.dtype("<i8"), (4,), b"\x00" * 8))
    _refused(_load_isolated(path), "array")


def _assemble(*ops: bytes) -> bytes:
    return b"\x80\x02" + b"".join(ops) + b"."


def _global(module: str, name: str) -> bytes:
    return b"c" + module.encode() + b"\n" + name.encode() + b"\n"


# dtype('<i8') as numpy pickles it: dtype('i8', False, True), then its state.
_INT64 = (
    _global("numpy", "dtype") + b"X\x02\x00\x00\x00i8\x89\x88\x87R"
    + b"(K\x03X\x01\x00\x00\x00<NNNJ\xff\xff\xff\xffJ\xff\xff\xff\xffK\x00tb"
)


# An int64 array of one element, its raw data `raw`: numpy's own opcodes.
def _int_array_ops(raw: bytes) -> bytes:
    return (
        _global(_reconstruct.__module__, "_reconstruct") + _global("numpy", "ndarray")
        + b"K\x00\x85" + b"C\x01b" + b"\x87R"                      # _reconstruct(ndarray, (0,), b'b')
        + b"(K\x01K\x01\x85" + _INT64
        + b"\x89C" + bytes([len(raw)]) + raw + b"tb"               # BUILD (1, (1,), dtype('i8'), False, raw)
    )


def test_an_array_cannot_be_rebuilt_after_it_was_checked(tmp_path):
    """Checks made when an array is built mean nothing if the pickle can
    build it again later with other contents (or write into it): neither
    happens in a pickle numpy writes."""
    rebuilt = _assemble(
        _int_array_ops(b"\x00" * 8), b"q\x00",
        b"(K\x01K\x01\x85" + _INT64
        + b"\x89C\x08" + b"\xff" * 8 + b"tb",                      # a second BUILD on the same array
    )
    _refused(_load_isolated(_bytes(tmp_path / "rebuilt.pkl", rebuilt)), "once")

    written = _assemble(_int_array_ops(b"\x00" * 8), b"K\x00K\x07s")  # array[0] = 7
    _refused(_load_isolated(_bytes(tmp_path / "written.pkl", written)), "ndarray")


def _bytes(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def test_an_array_cannot_be_used_before_it_is_built(tmp_path):
    """An array is empty until its state is set: one handed to something
    else first, then filled, would bypass whatever that something checked."""
    used_early = _assemble(
        _global(_reconstruct.__module__, "_reconstruct") + _global("numpy", "ndarray")
        + b"K\x00\x85C\x01b\x87R" + b"q\x00"
        + b"]q\x01h\x00a"                                          # [array] before the array's BUILD
        + b"0h\x00"
        + b"(K\x01K\x01\x85" + _INT64
        + b"\x89C\x08" + b"\x00" * 8 + b"tb0h\x01",
    )
    _refused(_load_isolated(_bytes(tmp_path / "early.pkl", used_early)), "before")


def test_numpys_own_reconstruction_is_not_callable_with_other_arguments(tmp_path):
    """`numpy.ndarray` is named by a pickle only as the class
    `_reconstruct` makes; called itself, it can view any buffer."""
    called = _assemble(_global("numpy", "ndarray") + b"K\x01\x85\x85R")  # ndarray((1,))
    _refused(_load_isolated(_bytes(tmp_path / "called.pkl", called)), "numpy.ndarray")

    big = _assemble(
        _global(_reconstruct.__module__, "_reconstruct") + _global("numpy", "ndarray")
        + b"J\x00\x00\x00\x40\x85C\x01b\x87R"                       # _reconstruct(ndarray, (2**30,), b'b')
    )
    _refused(_load_isolated(_bytes(tmp_path / "big.pkl", big)), "_reconstruct")


def test_a_scalar_whose_bytes_do_not_fit_its_dtype_is_refused(tmp_path):
    scalar = np.int64(1).__reduce__()[0]  # numpy's `scalar`, as a pickle names it
    path = _write(tmp_path / "scalar.pkl", _Crafted(scalar, (np.dtype("<i8"), b"\x01\x02")))
    _refused(_load_isolated(path), "scalar")
    forged = _dtype("O8", (3, "|", None, None, None, -1, -1, 0))
    path = _write(tmp_path / "objscalar.pkl", _Crafted(scalar, (forged, b"\x41" * 8)))
    _refused(_load_isolated(path), "dtype")


# ---------------------------------------------------------------------------
# scipy: sparse matrices


def _sparse_with(kind: str, **state):
    m = {"csr": sp.csr_matrix, "csc": sp.csc_matrix, "coo": sp.coo_matrix}[kind](
        np.array([[1, 0, 2], [0, 3, 0]], dtype=np.int32)
    )
    for key, value in state.items():
        setattr(m, key, value)
    return m


@pytest.mark.parametrize(
    "kind, state, phrase",
    [
        # coo_tocsr wrote out of bounds on the heap for a coordinate past
        # the shape: silently for a small overshoot, SIGBUS for a large one.
        ("coo", {"coords": (np.array([0, 5, 1], dtype=np.int32), np.array([0, 2, 1], dtype=np.int32))}, "out of range"),
        ("coo", {"coords": (np.array([0, 10**9, 1]), np.array([0, 2, 1]))}, "out of range"),
        ("coo", {"coords": (np.array([0, -1, 1]), np.array([0, 2, 1]))}, "out of range"),
        ("coo", {"coords": (np.array([0, 1]), np.array([0, 2]))}, "length"),
        # A CSC's indices were written to X as they were.
        ("csc", {"indices": np.array([0, 7, 0], dtype=np.int32)}, "out of range"),
        ("csr", {"indices": np.array([0, 2, -3], dtype=np.int32)}, "out of range"),
        ("csr", {"indptr": np.array([0, 2, 1], dtype=np.int32)}, "indptr"),
        ("csr", {"indptr": np.array([0, 2, 9], dtype=np.int32)}, "indptr"),
        ("csr", {"indptr": np.array([0, 2], dtype=np.int32)}, "indptr"),
        ("csr", {"indices": np.array([0.0, 2.0, 1.0])}, "indices"),
        ("csr", {"data": np.array(["a", "b", "c"], dtype=object)}, "data"),
        ("csr", {"_shape": (2, -3)}, "shape"),
        ("csr", {"_shape": (2, 2)}, "out of range"),
        ("csr", {"_format": "csc"}, "_format"),
    ],
    ids=[
        "coo-row-past-shape", "coo-row-far-past-shape", "coo-negative", "coo-short",
        "csc-index", "csr-negative-index", "csr-indptr-falls", "csr-indptr-past-nnz",
        "csr-indptr-short", "csr-float-indices", "csr-object-data", "csr-negative-shape",
        "csr-shape-too-narrow", "csr-claims-another-format",
    ],
)
def test_a_sparse_matrix_that_is_not_well_formed_is_refused_before_scipy_uses_it(tmp_path, kind, state, phrase):
    """F038: a pickled scipy matrix is restored without any check, and
    scipy's C++ routines index with what it holds: coordinates past the
    shape wrote out of bounds on the heap, and a CSC's out-of-range indices
    reached the output."""
    path = _write(tmp_path / "evil.pkl", _sparse_with(kind, **state))
    _refused(_load_isolated(path), phrase)


@pytest.mark.parametrize("kind", ["csr", "csc", "coo", "csr_array"])
def test_well_formed_sparse_matrices_still_read(tmp_path, kind):
    dense = np.array([[1, 0, 2], [0, 3, 0]], dtype=np.float32)
    m = getattr(sp, f"{kind}_matrix" if "_" not in kind else kind)(dense)
    loaded = pickled.load(_write(tmp_path / "ok.pkl", m))
    assert type(loaded) is type(m)
    assert np.array_equal(loaded.toarray(), dense)


# ---------------------------------------------------------------------------
# pandas


def test_a_categorical_whose_codes_pass_its_categories_is_refused(tmp_path):
    """A Categorical's codes index its categories in pandas' C code without a
    bounds check: one past the end read out of bounds (SIGBUS)."""
    cat = pd.Categorical(np.array([1.5, 2.5]))
    func, args = cat.__reduce__()[:2]
    crafted = _Crafted(func, (args[0], args[1], (cat.dtype, np.array([0, 10**8], dtype=np.int64))))
    _refused(_load_isolated(_write(tmp_path / "cat.pkl", crafted)), "codes")


def _frame_of(manager):
    """A DataFrame around `manager`, as pandas 1.5 pickles one: created
    empty, then given its manager in its state."""
    state = {"_mgr": manager, "_typ": "dataframe", "_metadata": [], "attrs": {},
             "_flags": {"allows_duplicate_labels": True}}
    return _Crafted(copyreg._reconstructor, (pd.DataFrame, object, None), state)


def _manager_state(columns, rows, blocks):
    """BlockManager's state as pandas 1.5 (pycisTopic's) pickles it."""
    return ([], [], [], {"0.14.1": {"axes": [columns, rows], "blocks": [
        {"values": values, "mgr_locs": locs} for values, locs in blocks
    ]}})


def _short_frames():
    """Frames that claim 4,000 rows but whose one block holds a single
    value, by the two routes pandas' pickles build a frame's manager."""
    from pandas._libs.internals import _unpickle_block
    from pandas.core.internals.managers import BlockManager

    with pd.option_context("future.infer_string", False):
        rows = pd.Index([f"c{k}" for k in range(4000)])
        columns = pd.Index(["score"])
    note = np.empty((1, 1), dtype=object)
    note[0, 0] = "hi"
    old = lambda values: _New(BlockManager, _manager_state(columns, rows, [(values, slice(0, 1, 1))]))
    unchecked = _Crafted(BlockManager, ((_Crafted(_unpickle_block, (np.array([[1.5]]), slice(0, 1, 1), 2)),),
                                        [columns, rows], False))
    return {"float": _frame_of(old(np.array([[7.25]]))), "object": _frame_of(old(note)),
            "unverified": _frame_of(unchecked)}


@pytest.mark.parametrize("route", ["float", "object", "unverified"])
def test_a_frame_whose_blocks_do_not_fill_its_rows_is_refused(tmp_path, route):
    """Review of #101: pandas does not check, when it unpickles a frame,
    that its blocks hold as many rows as its index; a reindex then read
    past the block: heap words written into the output for a float
    column, a crash for an object one. Both of pandas' routes to a
    manager (its pandas 1.5 state, and its constructor told not to
    verify) are checked."""
    path = _write(tmp_path / "short.pkl", _short_frames()[route])
    _refused(_load_isolated(path), "rows" if route != "unverified" else "BlockManager")


def test_a_frame_whose_blocks_do_not_cover_its_columns_once_is_refused(tmp_path):
    """Two blocks for column x and none for y: pandas' constructor counts
    the columns, not which ones."""
    from pandas._libs.internals import _unpickle_block
    from pandas.core.internals.managers import BlockManager

    with pd.option_context("future.infer_string", False):
        rows, columns = pd.Index(["a", "b"]), pd.Index(["x", "y"])
    blocks = tuple(_Crafted(_unpickle_block, (np.full((1, 2), v), slice(0, 1, 1), 2)) for v in (0.0, 1.0))
    manager = _Crafted(BlockManager, (blocks, [columns, rows]))
    _refused(_load_isolated(_write(tmp_path / "twice.pkl", _frame_of(manager))), "columns")


def test_a_frame_holds_only_what_pandas_pickles_a_frame_with(tmp_path):
    """A frame's state is set as attributes as it stands: one naming
    pandas' cache of columns could hand back any Series for a column."""
    with pd.option_context("future.infer_string", False):
        frame = pd.DataFrame({"x": [1.0, 2.0]})
        state = {**frame.__getstate__(), "_item_cache": {"x": pd.Series([1.0])}}
    crafted = _Crafted(copyreg._reconstructor, (pd.DataFrame, object, None), state)
    _refused(_load_isolated(_write(tmp_path / "cache.pkl", crafted)), "_item_cache")


def test_a_sparse_shape_given_as_numpy_scalars_is_read_as_plain_numbers(tmp_path):
    """Review of #101: a shape of `np.uint8(255)` passed the bounds check,
    and scipy then sized its `indptr` as 255 + 1 in uint8, which is 0, and
    wrote past it converting to CSR. The shape is plain integers once
    read."""
    import warnings

    m = sp.coo_matrix(np.zeros((255, 3), dtype=np.float32))
    m.data = np.array([1.0, 2.0], dtype=np.float32)
    m.coords = (np.array([0, 254], dtype=np.int32), np.array([0, 2], dtype=np.int32))
    m._shape = (np.uint8(255), 3)
    loaded = pickled.load(_write(tmp_path / "u8.pkl", m))
    assert all(type(n) is int for n in loaded._shape)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        csr = loaded.tocsr()
    assert len(csr.indptr) == 256 and csr[254, 2] == 2.0


@pytest.mark.parametrize("key, value", [
    ("indices", np.array([0, 2, 1], dtype=np.uint8)),
    ("indptr", np.array([0, 2, 3], dtype=">i4")),
    ("data", np.array([1, 2, 3], dtype=">i4")),
])
def test_sparse_arrays_must_be_of_the_dtypes_scipy_makes(tmp_path, key, value):
    """scipy's compiled routines take int32 or int64 indices in the
    machine's byte order, as scipy builds them; anything else is refused
    rather than handed over."""
    _refused(_load_isolated(_write(tmp_path / "dtype.pkl", _sparse_with("csr", **{key: value}), protocol=5)), key)


def test_a_nullable_array_whose_mask_does_not_match_is_refused(tmp_path):
    arr = pd.array([1, None, 3], dtype="Int64")
    arr._mask = np.array([False])
    _refused(_load_isolated(_write(tmp_path / "masked.pkl", arr)), "mask")


@pytest.fixture
def tz_file(tmp_path):
    path = tmp_path / "zone"
    path.write_bytes(b"not a zone file")
    return path


def _tz_routes(tz: str):
    from pandas.core.indexes.base import _new_Index

    return {
        "dtype": _Crafted(pd.DatetimeTZDtype, ("ns", tz)),
        "timestamp": _Crafted(pd.Timestamp(0).__reduce__()[0], (0, None, tz, 10)),
        "index-dtype": _Crafted(_new_Index, (pd.Index, {"data": np.array(["2020-01-01"], dtype=object),
                                                        "dtype": f"datetime64[ns, {tz}]"})),
        "datetime-index": _Crafted(_new_Index, (pd.DatetimeIndex, {"data": np.array([0]), "tz": tz})),
        "interval": _Crafted(pd.IntervalDtype, (f"datetime64[ns, {tz}]",)),
        "series": _Crafted(pd.Series, (np.array(["2020-01-01"], dtype=object), None, f"datetime64[ns, {tz}]")),
    }


@pytest.mark.parametrize("route", ["dtype", "timestamp", "index-dtype", "datetime-index", "interval", "series"])
def test_a_pickle_cannot_make_pandas_open_a_file_as_a_timezone(tmp_path, tz_file, route):
    """F140: pandas reads a timezone named `dateutil/<path>` from that
    path, so a pickle naming one made the process open any local file."""
    path = _write(tmp_path / "tz.pkl", _tz_routes(f"dateutil/{tz_file}")[route])
    _refused(_load_isolated(path, watched=tz_file))


def test_a_class_is_never_constructed_from_a_pickles_arguments(tmp_path):
    """pandas' and scipy's classes are created empty and given their state;
    their constructors, which parse dtypes and build from anything, are not
    run on what a file holds."""
    path = _write(tmp_path / "frame.pkl", _Crafted(pd.DataFrame, ({"a": [1, 2]},)))
    _refused(_load_isolated(path), "pandas.DataFrame")
    path = _write(tmp_path / "csr.pkl", _Crafted(sp.csr_matrix, ((np.array([1]), np.array([5]), np.array([0, 1])),)))
    _refused(_load_isolated(path), "csr_matrix")
    path = _write(tmp_path / "recon.pkl", _Crafted(copyreg._reconstructor, (pd.DataFrame, pd.DataFrame, {"a": [1]})))
    _refused(_load_isolated(path), "_reconstructor")


# ---------------------------------------------------------------------------
# what the file hands on before it ends


def _bad_csc():
    """A CSC matrix of 4 x 1 whose one entry's row is 2**40: converting it
    to CSR, scipy counts that entry at the row's place in a 5-entry array."""
    state = {"_shape": (4, 1), "data": np.array([1.0]), "indices": np.array([1 << 40], dtype=np.int64),
             "indptr": np.array([0, 1], dtype=np.int64), "maxprint": 50}
    return _New(sp.csc_matrix, state)


def _bad_categorical():
    """A Categorical of two categories whose second code is 10**8."""
    cat = pd.Categorical(np.array([1.5, 2.5]))
    func, args = cat.__reduce__()[:2]
    return _Crafted(func, (args[0], args[1], (cat.dtype, np.array([0, 10**8], dtype=np.int64))))


@pytest.mark.parametrize("consumer", [set, frozenset, OrderedDict], ids=["set", "frozenset", "OrderedDict"])
@pytest.mark.parametrize("payload", ["csc", "categorical"])
def test_a_crafted_object_is_refused_before_anything_in_the_file_takes_it_apart(tmp_path, consumer, payload):
    """F174: sparse matrices and Categoricals were checked only once the
    whole file was read, but `set`, `frozenset` and `OrderedDict`, which a
    pickle may call, take apart what they are given while it is read: a
    CSC matrix with a row of 2**40 crashed the reader (SIGSEGV: scipy
    writes at that row's place converting it to CSR), and a Categorical
    with a code of 10**8 read past its categories (SIGBUS). Each object is
    now checked the moment it is complete, before anything can hold it.
    The oracle: scipy's and pandas' own validators call both invalid."""
    if payload == "csc":
        with pytest.raises(ValueError):
            sp.csc_matrix((np.array([1.0]), np.array([1 << 40]), np.array([0, 1])), shape=(4, 1)).check_format(
                full_check=True
            )
        bad, phrase = _bad_csc(), "indices out of range"
    else:
        with pytest.raises(ValueError):
            pd.Categorical.from_codes([0, 10**8], categories=[1.5, 2.5])
        bad, phrase = _bad_categorical(), "codes out of range"
    _refused(_load_isolated(_write(tmp_path / "evil.pkl", _Crafted(consumer, (bad,)))), phrase)


def test_convert_refuses_a_crafted_cistopic_object_with_an_error_line(tmp_path):
    """F174, end to end: a CistopicObject that sniffs as one, with the
    crafted matrix in a set in its `project`, killed `adata convert` with
    SIGSEGV and printed no Error: line."""
    classes = _pycistopic_classes()
    obj = classes["CistopicObject"]()
    obj.fragment_matrix = sp.csr_matrix(np.ones((1, 1), dtype=np.int32))
    obj.cell_names, obj.region_names = ["c0"], ["r0"]
    obj.project = _Crafted(set, (_bad_csc(),))
    path = _write(tmp_path / "evil.pkl", obj)
    out = tmp_path / "out.h5ad"
    result = subprocess.run(
        [sys.executable, "-c", "from adata.cli import app; app()", "convert", str(path), "-o", str(out)],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 1, (result.returncode, result.stdout[-2000:], result.stderr[-2000:])
    message = " ".join(result.stderr.split())
    assert "Error: evil.pkl: the pickle holds a scipy csc_matrix's indices out of range" in message, message
    assert not out.exists()


def _body(obj) -> bytes:
    """`obj` as a protocol 2 pickle's opcodes, without PROTO and STOP: a
    piece to build a crafted pickle from."""
    return pickle.dumps(obj, protocol=2)[2:-1]


@pytest.mark.parametrize("route", [
    "setitem", "setitems", "dict", "additems", "frozenset", "set-call", "ordereddict-call", "index-name",
    "inside-a-tuple",
])
def test_nothing_but_pythons_own_values_is_hashed_while_the_file_is_read(tmp_path, route):
    """F174, by hashing: a dict's keys, a set's items and an index's name
    are hashed while the file is read, and hashing one of pandas' dtypes
    runs pandas' code on what the file gave it. A CategoricalDtype hashes
    its categories by listing them: over a RangeIndex of 10**12 of them,
    that ran on past a minute. A key must be a number, text, None, NA, or
    a tuple of them."""
    from pandas.core.indexes.base import _new_Index

    key = pd.CategoricalDtype([1.5, 2.5])
    body = _body(key)
    raw = {
        "setitem": b"}" + body + b"K\x01s",          # EMPTY_DICT, key, value, SETITEM
        "setitems": b"}(" + body + b"K\x01u",        # EMPTY_DICT, MARK, key, value, SETITEMS
        "dict": b"(" + body + b"K\x01d",             # MARK, key, value, DICT
        "additems": b"\x8f(" + body + b"\x90",       # EMPTY_SET, MARK, item, ADDITEMS
        "frozenset": b"(" + body + b"\x91",          # MARK, item, FROZENSET
    }
    crafted = {
        "set-call": _Crafted(set, ([key],)),
        "ordereddict-call": _Crafted(OrderedDict, ([[key, 1]],)),
        "index-name": _Crafted(_new_Index, (pd.Index, {"data": np.array([1, 2]), "name": key})),
        "inside-a-tuple": _Crafted(set, ([(1, (2, key))],)),
    }
    path = tmp_path / "key.pkl"
    if route in raw:
        path.write_bytes(b"\x80\x02" + raw[route] + b".")
    else:
        _write(path, crafted[route])
    _refused(_load_isolated(path), "builtins.tuple as" if route == "inside-a-tuple" else "CategoricalDtype as")


@pytest.mark.parametrize("crafted, phrase", [
    (lambda: _Crafted(set, (sp.csr_matrix(np.eye(2)),)), "where a pickle of one holds a list"),
    (lambda: _Crafted(frozenset, (range(10**10),)), "where a pickle of one holds a list"),
    (lambda: _Crafted(OrderedDict, ([[1, 2, 3]],)), "not pairs"),
    (lambda: _Crafted(slice, (0, 2.5)), "builtins.slice with int, float"),
    (lambda: _Crafted(range, (np.float64(4.0),)), "builtins.range with float64"),
    (lambda: _Crafted(complex, ("1", 2)), "builtins.complex with str, int"),
    (lambda: _Crafted(bytes, (3,)), "calls bytes with int"),
], ids=["set-of-a-matrix", "frozenset-of-a-range", "ordereddict-of-triples", "slice", "range", "complex", "bytes"])
def test_a_builtin_a_pickle_may_call_is_given_only_what_its_pickle_holds(tmp_path, crafted, phrase):
    """F174 and F180: the builtins a pickle may call take apart what they
    are given, so each is given only what a pickle of it holds: `set` and
    `frozenset` a list (`set(range(10**10))` would list ten billion
    numbers), `OrderedDict` a list of pairs, `slice`, `range` and
    `complex` numbers, `bytes` text."""
    _refused(_load_isolated(_write(tmp_path / "builtin.pkl", crafted())), phrase)


# ---------------------------------------------------------------------------
# what the file names but does not hold


def test_a_frame_naming_columns_its_blocks_do_not_hold_is_refused_before_pandas_makes_room(tmp_path):
    """F180: a pickle of a few hundred bytes, a frame naming a RangeIndex
    of 2e7 columns and no blocks, had pandas build its map of the 2e7
    columns, and the check list them, before it was refused: hundreds of
    MiB, and at 1e10 columns a kill for memory rather than a refusal. The
    blocks' columns are counted against those named first."""
    from pandas.core.internals.managers import BlockManager

    from tests.perf_counters import count_allocations

    with pd.option_context("future.infer_string", False):
        rows = pd.Index([], dtype=object)
    crafted = _frame_of(_New(BlockManager, _manager_state(pd.RangeIndex(20_000_000), rows, [])))
    path = _write(tmp_path / "tiny.pkl", crafted)
    assert path.stat().st_size < 1000
    _refused(_load_isolated(path), "do not hold each of its 20,000,000 columns once")
    with count_allocations() as peak:
        with pytest.raises(pickled.RefusedPickle):
            pickled.load(path)
    assert peak[0] < 1 << 20, f"{peak[0]:,} bytes to refuse a {path.stat().st_size}-byte pickle"


@pytest.mark.parametrize("route", ["pandas-1.5-state", "constructor"])
def test_columns_of_no_rows_number_no_more_than_the_bytes_the_pickle_holds(tmp_path, route):
    """F180 without any data at all: a block of 10**9 columns of no rows
    holds no bytes, so its columns count as many as the frame names, and
    pandas would make room for a billion of them. With no rows, the
    columns a frame names are held to the bytes of the pickle."""
    from pandas._libs.internals import _unpickle_block
    from pandas.core.internals.managers import BlockManager

    n = 10**9
    columns, rows, values = pd.RangeIndex(n), pd.RangeIndex(0), np.empty((n, 0))
    if route == "constructor":
        block = _Crafted(_unpickle_block, (values, slice(0, n, 1), 2))
        manager = _Crafted(BlockManager, ((block,), [columns, rows]))
    else:
        manager = _New(BlockManager, _manager_state(columns, rows, [(values, slice(0, n, 1))]))
    _refused(_load_isolated(_write(tmp_path / "wide.pkl", _frame_of(manager))), "1,000,000,000 columns of no rows")


@pytest.mark.parametrize("value, phrase", [
    (range(10**10), "a range of 10,000,000,000"),
    (pd.RangeIndex(10**12), "an index of 1,000,000,000,000"),
    (np.empty((10**9, 0)), "an empty numpy array of shape (1000000000, 0)"),
    (sp.csr_matrix((1, 10**10), dtype=np.float32), "a scipy csr_matrix of shape (1, 10000000000)"),
    (pd.Categorical.from_codes([0, 1], categories=pd.RangeIndex(10**12)), "an index of 1,000,000,000,000"),
], ids=["range", "RangeIndex", "empty-array", "sparse-shape", "categories"])
def test_a_length_the_pickle_names_is_held_to_the_bytes_it_holds(tmp_path, value, phrase):
    """F180: a length a pickle names costs it no data, and what it names is
    listed in full after the read (the cells' names, a Categorical's
    categories, an index), so a pickle of a few hundred bytes could ask
    for gigabytes. A range, an index, an empty array's or a sparse
    matrix's shape is no longer than the bytes the pickle holds."""
    _refused(_load_isolated(_write(tmp_path / "named.pkl", value)), phrase, "more than the")


def _peak_refusing(path: Path) -> int:
    """The most Python and numpy hold at once while `path` is refused here."""
    from tests.perf_counters import count_allocations

    with count_allocations() as peak:
        with pytest.raises(pickled.RefusedPickle):
            pickled.load(path)
    return peak[0]


def test_an_arrow_array_naming_more_values_than_its_offsets_is_refused_before_room_is_made(tmp_path):
    """F180 in F179's decoder, found in review: an Arrow string array of 2e8
    values and no buffers, a pickle of about a hundred bytes, had room made
    for its values (1.5 GB) before its offsets were found missing. The
    offsets are counted first."""
    path = _bytes(tmp_path / "text.pkl", _dumps(_arrow("string", 2 * 10**8, 0, 0, [None, None, None])))
    _refused(_load_isolated(path), "too few offsets")
    assert _peak_refusing(path) < 1 << 20


@pytest.mark.parametrize("key, value, phrase", [
    ("name", "dtype", "CategoricalDtype as the name of a Series"),
    ("attrs", "pairs", "attrs of list"),
    ("attrs", "keyed", "CategoricalDtype as a key of a dict"),
], ids=["name", "attrs-pairs", "attrs-key"])
def test_what_pandas_hashes_as_it_sets_a_frames_state_is_pythons_own(tmp_path, key, value, phrase):
    """F174 and F180, found in review: pandas sets a Series' name and a
    frame's attrs through their setters, which hash the name and attrs'
    keys; a name, or a key, that was a CategoricalDtype over a RangeIndex
    of 1e8 had pandas list the 1e8 categories (2 GB) before the length was
    refused at the end of the file. Both must be Python's own values."""
    dtype = _New(pd.CategoricalDtype, {"categories": pd.RangeIndex(10**8), "ordered": False})
    with pd.option_context("future.infer_string", False):
        state = dict(pd.Series([1.0, 2.0]).__getstate__())
    state[key] = {"dtype": dtype, "pairs": [(dtype, 1)], "keyed": {dtype: 1}}[value]
    path = _write(tmp_path / "series.pkl", _New(pd.Series, state))
    _refused(_load_isolated(path), phrase)
    assert _peak_refusing(path) < 1 << 20


@pytest.mark.parametrize("locs, phrase", [
    (slice(0, 10**8, 1), "a block of shape (1, 1) for 100,000,000 columns of 1 rows"),
    (np.array([10**7]), "do not hold each of its 1 columns once"),
    (np.array([-(10**7)]), "do not hold each of its 1 columns once"),
    (slice(5, 6, 1), "do not hold each of its 1 columns once"),
], ids=["wide", "far", "negative", "past-the-end"])
def test_a_pandas_15_manager_state_is_checked_as_a_built_one_before_pandas_builds_it(tmp_path, locs, phrase):
    """F174 and F180, found in review: pandas 1.5's state of a manager was
    checked for its count of columns alone before pandas built from it,
    and pandas makes room for each column named and writes at each column
    a block is placed at. A one-row frame naming 1e8 columns, its one
    value placed at all of them, took 1.6 GB before it was refused, and a
    block placed outside the columns met pandas' own bounds check, an
    error, rather than a refusal. The state is checked as a built manager
    is, before pandas builds anything."""
    from pandas._libs.internals import BlockPlacement
    from pandas.core.internals.managers import BlockManager

    with pd.option_context("future.infer_string", False):
        rows = pd.Index(["a"])
    columns = pd.RangeIndex(len(BlockPlacement(locs)))
    state = _manager_state(columns, rows, [(np.ones((1, 1)), locs)])
    path = _write(tmp_path / "frame.pkl", _frame_of(_New(BlockManager, state)))
    _refused(_load_isolated(path), phrase)
    assert _peak_refusing(path) < 1 << 20


def test_frames_sharing_a_manager_check_it_once(tmp_path, monkeypatch):
    """Found in review: each frame checked its manager in full, so a pickle
    of 400 frames over one manager of 1e6 columns took ten times as long
    as pickle's own reading. A manager is checked once, however many
    frames share it; pandas, the oracle, reads the frames equal."""
    with pd.option_context("future.infer_string", False):
        frame = pd.DataFrame(np.arange(50.0).reshape(1, 50))
    frames = [_New(pd.DataFrame, dict(frame.__getstate__())) for _ in range(20)]
    data = _dumps(frames)
    calls = []
    real = pickled._check_manager
    monkeypatch.setattr(pickled, "_check_manager", lambda *args: calls.append(1) or real(*args))
    got = pickled.load(_bytes(tmp_path / "frames.pkl", data))
    assert len(calls) == 1
    truth = pickle.loads(data)
    assert len(got) == 20 and all(f._mgr is got[0]._mgr for f in got)
    for mine, theirs in zip(got, truth):
        pd.testing.assert_frame_equal(mine, theirs)


def _shared(depth: int) -> tuple:
    """A tuple of the same tuple at each level: a pickle memoizes each level
    once, a few bytes a level, and it comes to 2**depth values as it is
    hashed or written out."""
    shared = (1,)
    for _ in range(depth):
        shared = (shared, shared)
    return shared


@pytest.mark.parametrize("route, depth, phrase", [
    ("dict-key", 24, "more than the"),
    ("set-item", 24, "more than the"),
    ("series-name", 24, "more than the"),
    ("dict-key", 40, "nests a key more than 32 deep"),
], ids=["dict-key", "set-item", "series-name", "too-deep"])
def test_a_key_that_shares_its_parts_is_counted_before_it_is_hashed(tmp_path, route, depth, phrase):
    """Found in review: a key made of the same tuple at each level is a few
    bytes a level, and hashing it walks every value it comes to: a 117-byte
    dict key of depth 24 took 8 s to hash, four times as long each two
    levels more. A key is counted, its shared parts walked once, against
    the bytes the pickle holds before anything hashes it; and Python's
    hash recurses with no guard on the depth, so a key is nested 32 deep
    at most."""
    key = _shared(depth)
    if route == "series-name":
        with pd.option_context("future.infer_string", False):
            state = dict(pd.Series([1.0]).__getstate__())
        path = _write(tmp_path / "key.pkl", _New(pd.Series, {**state, "name": key}))
    else:
        ops = b"}" + _body(key) + b"K\x01s" if route == "dict-key" else b"\x8f(" + _body(key) + b"\x90"
        path = _bytes(tmp_path / "key.pkl", b"\x80\x02" + ops + b".")
    assert path.stat().st_size < 1000
    _refused(_load_isolated(path), phrase)


def test_a_refusal_names_what_the_pickle_gave_in_brief(tmp_path):
    """Found in review: a refusal named the value a pickle gave in full,
    and a tuple of the same tuple at each level spells out twice as long
    a level: NEWOBJ on one of depth 22, a pickle of 120 bytes, was refused
    with a message of 33.5 million characters. Values are named in brief."""
    path = _bytes(tmp_path / "newobj.pkl", _assemble(_body((_shared(40), np.zeros(2))) + b")\x81"))
    stdout = _refused(_load_isolated(path), "creates an instance of", "numpy.ndarray")
    assert len(stdout) < 300, len(stdout)


def test_an_array_of_items_of_no_size_is_refused(tmp_path):
    """numpy sizes `S` and `U` to one before it makes an array of them, so
    it never pickles an array of items of no size; one would name any
    number of items in no bytes."""
    dtype = _dtype("S0", (3, "|", None, None, None, 0, 1, 0))
    _refused(_load_isolated(_write(tmp_path / "empty.pkl", _array(dtype, (10**9,), b""))), "no size")


# ---------------------------------------------------------------------------
# every check, and what the checks let through

# The child for many files: one line each, REFUSED and the refusal or
# LOADED, so that one child reads them all; a crash ends it, and the lines
# before say which file did it.
_CHILD_MANY = r"""
import sys
from adata.formats import pickled
for path in sys.argv[1:]:
    try:
        pickled.load(path)
        print("LOADED", flush=True)
    except pickled.RefusedPickle as exc:
        print("REFUSED", " ".join(str(exc).split()), flush=True)
"""


def _check_cases():
    """A pickle for each check, and what its refusal says."""
    import _codecs
    import importlib

    from pandas._libs.internals import BlockPlacement, _unpickle_block
    from pandas.core.indexes.base import _new_Index
    from pandas.core.internals.managers import BlockManager, SingleBlockManager

    frombuffer = importlib.import_module("numpy._core.numeric")._frombuffer
    scalar = np.int64(1).__reduce__()[0]
    backed, (_, checksum, _) = pd.Categorical([1.5]).__reduce__()[:2]
    empty, int64, one = (np.ndarray, (0,), b"b"), np.dtype("<i8"), np.ones((1, 1))
    stand_in = _global("pycisTopic.cistopic_class", "CistopicObject")

    def block(values, ndim=2):
        return _Crafted(_unpickle_block, (values, slice(0, len(values), 1), ndim))

    def backed_with(cls, dtype, values):
        return _Crafted(backed, (cls, checksum, (dtype, values)))

    def index(cls, **d):
        return _Crafted(_new_Index, (cls, d))

    return {
        # numpy
        "array-shape": (_array(int64, [1], b"\0" * 8), "the shape [1]"),
        "array-dtype": (_array("<i8", (1,), b"\0" * 8), "the dtype str"),
        "array-state": (_Crafted(_reconstruct, empty, [1]), "a numpy array the state list"),
        "array-version": (_Crafted(_reconstruct, empty, (-1, (1,), int64, False, b"\0" * 8)), "the version -1"),
        "array-order": (_Crafted(_reconstruct, empty, (1, (1,), int64, "F", b"\0" * 8)), "the order 'F'"),
        "object-array-data": (_Crafted(_reconstruct, empty, (1, (1,), np.dtype("O"), False, b"x")), "data as bytes"),
        "reconstruct-class": (_Crafted(_reconstruct, (pd.DataFrame, (0,), b"b")), "through numpy's _reconstruct"),
        "dtype-from-int": (_Crafted(np.dtype, (1, False, True)), "builds a numpy dtype from int"),
        "dtype-unknown": (_Crafted(np.dtype, ("zz9", False, True)), "builds the numpy dtype 'zz9'"),
        "dtype-state-list": (_dtype("i8", [1]), "gives a numpy dtype the state list"),
        "dtype-state-short": (_dtype("i8", (3, "<")), "gives the numpy dtype 'i8' the state"),
        "frombuffer-order": (_Crafted(frombuffer, (b"\0" * 8, int64, (1,), "X")), "array from bytes"),
        "frombuffer-short": (_Crafted(frombuffer, (b"\0" * 4, int64, (1,), "C")), "4 bytes of data"),
        "object-scalar": (_Crafted(scalar, (np.dtype("O"), "x")), "a scalar of objects"),
        "encode": (_Crafted(_codecs.encode, ("x", "utf-8")), "encodes str as 'utf-8'"),
        "missing-name": (_assemble(_global("numpy.core.multiarray", "_frombuffer")), "this pandas or numpy does not have"),
        # calls, states and containers
        "arguments-list": (_assemble(_global("builtins", "set") + b"]R"), "with list as its arguments"),
        "newobj-of-a-function": (_assemble(_global("numpy", "dtype") + b")\x81"), "creates an instance of"),
        "newobj-arguments": (_assemble(_global("pandas", "DataFrame") + b"K\x01\x85\x81"), "DataFrame from arguments"),
        "newobj-ex-arguments": (_assemble(stand_in + b")}\x8c\x01aK\x01s\x92"), "CistopicObject from arguments"),
        "set-state": (_assemble(_global("builtins", "set") + b")\x81}b"), "sets the state of builtins.set"),
        "stand-in-state": (_assemble(stand_in + b")\x81]b"), "gives a CistopicObject the state list"),
        # scipy
        "coo-coords": (_sparse_with("coo", coords=(np.array([0, 1, 1], dtype=np.int32),)), "not a row and a column"),
        "sparse-state": (_New(sp.csr_matrix, [1]), "gives a csr_matrix the state list"),
        # pandas
        "index-state": (_Crafted(copyreg._reconstructor, (pd.Index, object, None), {"_data": np.array([1])}),
                        "sets the state of a pandas Index"),
        "dtype-state": (_New(pd.Int64Dtype, {"_cache": {}, "type": 1}), "gives a Int64Dtype type"),
        "masked-dtype-state-list": (_New(pd.Int64Dtype, [1]), "gives a Int64Dtype the state list"),
        "frame-state-ordered": (_New(pd.DataFrame, OrderedDict(_mgr=None)), "gives a DataFrame the state OrderedDict"),
        "frame-flags": (_New(pd.DataFrame, {"_flags": {"allows_duplicate_labels": True, "x": 1}}), "_flags of dict"),
        "frame-metadata": (_New(pd.DataFrame, {"_metadata": ["_mgr"]}), "_metadata of list"),
        "frame-typ": (_New(pd.DataFrame, {"_typ": 1}), "_typ of int"),
        "masked-slots": (_New(pd.arrays.IntegerArray, ({"_data": np.array([1]), "_mask": np.array([False])},
                                                       {"_dtype": pd.CategoricalDtype([1.5])})),
                         "gives a IntegerArray the state tuple"),
        "masked-missing": (_New(pd.arrays.IntegerArray, {"_data": np.array([1])}), "gives a IntegerArray no _mask"),
        "masked-dtype": (_New(pd.arrays.IntegerArray, {"_data": np.array([1]), "_mask": np.array([False]),
                                                       "_dtype": pd.CategoricalDtype([1.5])}), "the dtype CategoricalDtype"),
        "masked-readonly": (_New(pd.arrays.IntegerArray, {"_data": np.array([1]), "_mask": np.array([False]),
                                                          "_readonly": "no"}), "a _readonly of str"),
        "masked-values": (_New(pd.arrays.BooleanArray, {"_data": np.array([1.5]), "_mask": np.array([False]),
                                                        "_dtype": pd.BooleanDtype()}), "float64 values for its dtype"),
        "categorical-attributes": (
            _Crafted(backed, (pd.Categorical, checksum, (pd.CategoricalDtype([1.5]), np.array([0], dtype=np.int8),
                                                         {"isna": 1}))), "gives a Categorical isna"),
        "categorical-dict-state": (_Crafted(backed, (pd.Categorical, checksum, None),
                                            {"_codes": np.array([0], dtype=np.int8)}),
                                   "gives a Categorical the state dict"),
        "string-dtype-missing": (_New(pd.StringDtype, {"storage": "python", "_na_value": 0.0}),
                                 "other than Python text missing values as NA or NaN"),
        "categories-array": (_New(pd.CategoricalDtype, {"categories": np.array([1.5]), "ordered": False}),
                             "the categories ndarray"),
        "categories-order": (_New(pd.CategoricalDtype, {"categories": None, "ordered": "yes"}), "the order str"),
        "categorical-without-categories": (
            backed_with(pd.Categorical, pd.CategoricalDtype(), np.array([0], dtype=np.int8)), "no categories"),
        "categorical-float-codes": (
            backed_with(pd.Categorical, pd.CategoricalDtype([1.5]), np.array([0.0])), "its codes as ndarray"),
        "string-array-numbers": (
            backed_with(pd.arrays.StringArray, pd.StringDtype("python"), np.array([1, 2])), "values that are not text"),
        "backed-class": (_Crafted(backed, (pd.DataFrame, checksum, None)), "__pyx_unpickle_NDArrayBacked"),
        "index-class": (index(pd.DataFrame), "_new_Index from"),
        "index-data": (index(pd.Index, data=[1, 2]), "from list"),
        "index-bounds": (index(pd.RangeIndex, start=0, stop=2.5, step=1), "bounds that are not integers"),
        "index-levels": (index(pd.MultiIndex, levels=[[1, 2]], codes=[np.array([0])]), "not indexes and arrays"),
        "index-names": (index(pd.Index, data=np.array([1]), names="x"), "names given as str"),
        "multiindex-codes": (index(pd.MultiIndex, levels=[pd.Index([1.5]), pd.Index([2.5])], names=[None, None],
                                   codes=[np.array([0, 0], dtype=np.int8), np.array([0], dtype=np.int8)]),
                             "levels and codes that do not match"),
        "placement-list": (_Crafted(_unpickle_block, (one, [0], 2)), "places a block at list"),
        "placement-unbounded": (_Crafted(_unpickle_block, (one, slice(None, None), 2)), "unbounded slice"),
        "block-arguments": (_Crafted(_unpickle_block, (one, slice(0, 1, 1))), "a pandas block from ndarray, slice"),
        "block-values": (_Crafted(_unpickle_block, ([1.0], slice(0, 1, 1), 2)), "a pandas block from list, slice, int"),
        "block-placement": (_Crafted(BlockPlacement, ([0, 1],)), "places a block at list"),
        "single-manager-arguments": (_Crafted(SingleBlockManager, (np.array([1.0]), pd.RangeIndex(1))),
                                     "a SingleBlockManager from ndarray, RangeIndex"),
        "single-manager-short": (_Crafted(SingleBlockManager, (block(np.array([1.0]), 1), pd.RangeIndex(3))),
                                 "(1,) values for 3 rows"),
        "manager-arguments": (_Crafted(BlockManager, ([np.array([1.0])], [pd.RangeIndex(1), pd.RangeIndex(1)])),
                              "other than blocks and two indexes"),
        "manager-columns": (_Crafted(BlockManager, ((block(np.ones((1, 2))),), [pd.RangeIndex(2), pd.RangeIndex(2)])),
                            "do not hold each of its 2 columns once"),
        "manager-state-axes": (_New(BlockManager, ([], [], [], {"0.14.1": {"axes": "x", "blocks": []}})),
                               "axes that are not indexes"),
        "manager-state-blocks": (_New(BlockManager, ([], [], [], {"0.14.1": {"axes": [], "blocks": "x"}})),
                                 "a state without its axes and blocks"),
        "manager-state-axes-count": (_New(BlockManager, _manager_state(pd.RangeIndex(1), pd.RangeIndex(1), [])[:3]
                                          + ({"0.14.1": {"axes": [pd.RangeIndex(1)], "blocks": []}},)),
                                     "1 axes and 0 blocks"),
        "manager-state-block": (_New(BlockManager, _manager_state(pd.RangeIndex(1), pd.RangeIndex(1),
                                                                  [([1.0], slice(0, 1, 1))])), "a block of list"),
        "frame-of-a-series-manager": (
            _frame_of(_Crafted(SingleBlockManager, (block(np.array([1.0]), 1), pd.RangeIndex(1)))),
            "a DataFrame a SingleBlockManager for its data"),
    }


def test_every_check_refuses_what_it_is_there_for(tmp_path):
    """F178: the unpickler's checks were the least covered lines in src
    (83%): most of their refusals were reached only in a child process,
    which coverage does not see. Each is reached here by a pickle crafted
    for it, first in one child, so that one that slipped through could
    crash nothing but the child, then here."""
    cases = _check_cases()
    paths = []
    for name, (crafted, _) in cases.items():
        paths.append(_bytes(tmp_path / f"{name}.pkl", crafted if isinstance(crafted, bytes) else _dumps(crafted)))
    result = subprocess.run([sys.executable, "-c", _CHILD_MANY, *map(str, paths)],
                            capture_output=True, text=True, timeout=300)
    lines = result.stdout.splitlines()
    assert result.returncode == 0 and len(lines) == len(cases), (result.returncode, lines, result.stderr[-3000:])
    for (name, (_, phrase)), line in zip(cases.items(), lines):
        assert line.startswith("REFUSED") and phrase in line, (name, line)
    for path in paths:
        with pytest.raises(pickled.RefusedPickle):
            pickled.load(path)


def test_what_is_pickled_less_often_reads_back_as_python_numpy_and_pandas_read_it(tmp_path):
    """What the checks must let through, read back as Python's, numpy's,
    scipy's and pandas' own reading has it (the oracle): Python 2's names
    (protocol 2 writes `range` as `__builtin__.xrange`), a range counting
    down, tuple, slice, frozenset and NA keys, a frame with attrs and a
    named Series, pandas 1.5's Int64Index, an instance made by the OBJ
    opcode, a placement on its own, and a sparse matrix whose arrays run
    past its entries (scipy's `prune` trims them; so does the reader)."""
    from pandas._libs.internals import BlockPlacement
    from pandas.core.indexes.base import _new_Index

    long_arrays = sp.csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.int32))
    long_arrays.indices = np.array([0, 1, 1], dtype=np.int32)
    long_arrays.data = np.array([1, 2, 9], dtype=np.int32)
    with pd.option_context("future.infer_string", False):
        frame = pd.DataFrame({"x": [1.0, 2.0]}, index=["a", "b"])
        frame.attrs.update({"source": "pycisTopic", ("run", 2): [1, 2]})
        named = pd.Series([1.0, 2.0], name=("topic", 1))
    cases = {
        "xrange": pickle.dumps(range(3), protocol=2),
        "down": _dumps(range(10, 0, -3)),
        "keys": _dumps({(1, "a"): 1, slice(0, 2): 2, frozenset({3}): 3, np.int64(4): 4, None: 5, pd.NA: 6}),
        "attrs": _dumps(frame),
        "named": _dumps(named),
        "int64index": _dumps(_Crafted(_new_Index, (_Global("pandas.core.indexes.numeric", "Int64Index"),
                                                    {"data": np.array([1, 2]), "name": "n"}))),
        "placement": _dumps(_Crafted(BlockPlacement, (slice(0, 2, 1),))),
        "long-arrays": _dumps(long_arrays),
    }
    for name, data in cases.items():
        got, truth = pickled.load(_bytes(tmp_path / f"{name}.pkl", data)), pd.read_pickle(io.BytesIO(data))
        if name == "long-arrays":
            truth.prune()
            assert np.array_equal(got.indices, truth.indices) and np.array_equal(got.data, truth.data)
            assert np.array_equal(got.toarray(), truth.toarray())
        elif name == "attrs":
            pd.testing.assert_frame_equal(got, truth)
            assert got.attrs == truth.attrs == frame.attrs
        elif name == "named":
            pd.testing.assert_series_equal(got, truth)
        elif name == "int64index":
            pd.testing.assert_index_equal(got, truth)
        elif name == "placement":
            assert np.array_equal(got.as_array, truth.as_array)
        else:
            assert got == truth, name
    made = pickled.load(_bytes(tmp_path / "obj.pkl", _assemble(b"(" + _global("pycisTopic.cistopic_class", "X") + b"o")))
    assert isinstance(made, pickled.PycistopicObject) and made.kind == "X" and not vars(made)


@pytest.mark.parametrize("crafted, na_value", [
    (lambda: _New(pd.StringDtype, {"storage": "python"}), "NA"),
    (lambda: _New(pd.StringDtype, {"storage": "pyarrow"}), "NA"),
    (lambda: _New(pd.StringDtype, {"storage": "pyarrow_numpy"}), "nan"),
    (lambda: _Crafted(pd.StringDtype, ("pyarrow_numpy",)), "nan"),
], ids=["python", "pyarrow", "pyarrow_numpy", "pyarrow_numpy-built"])
def test_a_string_dtype_as_pandas_before_2_3_pickled_it_holds_python_text(tmp_path, crafted, na_value):
    """pandas before 2.3 pickled a StringDtype as its storage, or built it
    from that. Text is held in Python strings here, Arrow's too, so the
    storage read is Python's; missing values stay what the storage named
    misses them as (`pyarrow_numpy`, pandas 2.2's, as NaN), where this
    pandas has text missing as NaN (2.3 and later)."""
    try:
        pd.StringDtype("python", na_value=np.nan)
    except TypeError:  # pragma: no cover - pandas before 2.3, as the floors job has it
        na_value = "NA"
    got = pickled.load(_write(tmp_path / "dtype.pkl", crafted()))
    assert got.storage == "python"
    assert (got.na_value is pd.NA) if na_value == "NA" else (isinstance(got.na_value, float) and np.isnan(got.na_value))


# ---------------------------------------------------------------------------
# pandas 3's text, held in Arrow

#: pandas 3's own `str`, with NaN for a missing value: the oracle below.
_PANDAS_3 = int(pd.__version__.split(".")[0]) >= 3

_RESTORE = _Global("pyarrow.lib", "_restore_array")


def _arrow(alias, length, null_count, offset, buffers, children=(), dictionary=None):
    """An Arrow array as pyarrow pickles one: `_restore_array` of its type,
    length, null count, offset, buffers, children and dictionary."""
    kind = _Crafted(_Global("pyarrow.lib", "type_for_alias"), (alias,))
    parts = [None if b is None else _Crafted(_Global("pyarrow.lib", "py_buffer"), (b,)) for b in buffers]
    return _Crafted(_RESTORE, ((kind, length, null_count, offset, parts, list(children), dictionary),))


def _layout(values, width, skip=0):
    """The buffers of an Arrow string array of `values` (None missing),
    after `skip` values its offset steps over."""
    values = ["x"] * skip + list(values)
    encoded = [b"" if v is None else v.encode() for v in values]
    offsets = np.concatenate([[0], np.cumsum([len(e) for e in encoded])]).astype(f"<i{width}")
    validity = np.packbits([v is not None for v in values], bitorder="little").tobytes()
    return [validity, offsets.tobytes(), b"".join(encoded)]


def _arrow_strings(arrow, storage="pyarrow", na_value=np.nan):
    """An ArrowStringArray as pandas pickles one: created empty, then given
    its Arrow array and its dtype."""
    dtype = _Crafted(pd.StringDtype, (storage, na_value))
    return _New(pd.arrays.ArrowStringArray, {"_pa_array": arrow, "_dtype": dtype})


@pytest.mark.parametrize("alias, skip", [("large_string", 0), ("string", 0), ("large_string", 3)],
                         ids=["large_string", "string", "offset"])
def test_arrow_text_reads_without_pyarrow_as_pandas_reads_it(tmp_path, alias, skip):
    """F179: pandas 3 keeps text in Arrow arrays, which pickle as pyarrow's
    own `_restore_array`, outside the allowlist: a CistopicObject saved by
    pandas 3 was refused. The Arrow string layout is decoded here, without
    pyarrow, to the values pandas reads: missing ones, empty and multibyte
    text, int32 and int64 offsets, and an array that starts part way into
    its buffers. The oracle is pandas reading the same bytes with pyarrow."""
    values = ["B", None, "", "NK", "é", None]
    width = 8 if alias.startswith("large") else 4
    data = _dumps(_arrow_strings(_arrow(alias, len(values), 2, skip, _layout(values, width, skip))))
    got = pickled.load(_bytes(tmp_path / "text.pkl", data))
    assert isinstance(got, pd.arrays.StringArray) and got.dtype.storage == "python"
    assert [None if pd.isna(v) else v for v in got] == values
    if pa is not None and _PANDAS_3:
        truth = pickle.loads(data)
        assert [None if pd.isna(v) else v for v in truth] == values
        assert got.dtype.na_value is truth.dtype.na_value


@pytest.mark.skipif(not (_PANDAS_3 and pa is not None), reason="needs pandas 3 and pyarrow to write the pickle")
@pytest.mark.parametrize("made", ["cached", "view", "series"])
def test_arrow_text_pandas_3_cached_or_viewed_reads(tmp_path, made):
    """Found in review: pandas 3 pickles an ArrowStringArray with what it
    has cached once used, and with a read-only flag when it is a view, as
    the text index of every Series it pickles is, or a frame's after a
    slice or set_index; such text was refused. Both are dropped with the
    Arrow array, and the values read are what pandas, the oracle, reads."""
    if made == "cached":
        value = pd.Series(["a", None, "b"]).array
        value._can_hold_na  # noqa: B018 - read once, so that pandas caches it
        assert "_cache" in vars(value), "pandas caches what it works out"
    elif made == "view":
        value = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=["a", "b", "c"]).iloc[1:]
    else:
        value = pd.Series([1.0, 2.0], index=["a", "b"])
    data = pickle.dumps(value, protocol=4)
    got, truth = pickled.load(_bytes(tmp_path / "text.pkl", data)), pickle.loads(data)
    if made == "cached":
        assert [None if pd.isna(v) else v for v in got] == [None if pd.isna(v) else v for v in truth]
    elif made == "view":  # the same labels and values, the text in Python's strings
        pd.testing.assert_frame_equal(got, truth, check_index_type=False, check_column_type=False)
        assert list(got.index) == ["b", "c"]
    else:
        assert list(got.index) == ["a", "b"] and got.tolist() == truth.tolist()


def _broken(alias="large_string", length=2, offset=0, **change):
    """The parts of an Arrow string array of "ab" and "c", some changed."""
    validity, offsets, text = _layout(["ab", "c"], 8 if alias.startswith("large") else 4)
    buffers = change.get("buffers", [validity, offsets, text])
    return alias, length, offset, buffers, change.get("children", ()), change.get("dictionary")


@pytest.mark.parametrize("parts, phrase", [
    (_broken(alias="int64"), "of type 'int64'"),
    (_broken(buffers=[None, np.array([0, 2, 9], dtype="<i8").tobytes(), b"abc"]), "outside its 3 bytes"),
    (_broken(buffers=[None, np.array([0, 2, 1], dtype="<i8").tobytes(), b"abc"]), "outside its 3 bytes"),
    (_broken(buffers=[None, np.array([-1, 2, 3], dtype="<i8").tobytes(), b"abc"]), "outside its 3 bytes"),
    (_broken(buffers=[None, np.array([0, 2], dtype="<i8").tobytes(), b"abc"]), "too few offsets"),
    (_broken(offset=5), "too few offsets"),
    (_broken(length=20, buffers=[b"\xff", np.arange(21, dtype="<i8").tobytes(), b"a" * 20]), "validity bitmap"),
    (_broken(buffers=[None, np.array([0, 2, 3], dtype="<i8").tobytes(), b"a\xffb"]), "not UTF-8"),
    (_broken(children=[("x",)]), "parts a string array never has"),
    (_broken(dictionary=("x",)), "parts a string array never has"),
    (_broken(buffers=[None, None]), "parts a string array never has"),
    (_broken(length=-1), "not a count"),
], ids=["type", "past-the-text", "falling", "negative", "short-offsets", "offset-past-them", "short-validity",
        "utf8", "children", "dictionary", "two-buffers", "negative-length"])
def test_arrow_text_that_is_not_well_formed_is_refused_before_it_is_read(tmp_path, parts, phrase):
    """F179's decoder takes nothing on trust: the offsets must rise within
    the text they index and cover the values, the validity bitmap must
    cover them too, the text must be UTF-8, and a string array has no
    children or dictionary. The oracle, where pyarrow is installed, is
    its own full validation of the same buffers."""
    alias, length, offset, buffers, children, dictionary = parts
    crafted = _arrow_strings(_arrow(alias, length, 0, offset, buffers, children, dictionary))
    _refused(_load_isolated(_bytes(tmp_path / "text.pkl", _dumps(crafted))), phrase)
    if pa is not None and alias == "large_string" and not children and dictionary is None and len(buffers) == 3 \
            and length >= 0:
        with pytest.raises((pa.lib.ArrowException, ValueError, IndexError)):
            pa.Array.from_buffers(
                pa.large_string(), length, [None if b is None else pa.py_buffer(b) for b in buffers], offset=offset
            ).validate(full=True)


_EMPTY_TEXT = [None, None, None]


@pytest.mark.parametrize("crafted, phrase", [
    (lambda: _Crafted(pd.StringDtype, ("rust", None)), "held in 'rust'"),
    (lambda: _Crafted(pd.StringDtype, ("python", 0.0)), "missing values are 0.0"),
    (lambda: _New(pd.arrays.ArrowStringArray, {"_pa_array": _arrow("string", 0, 0, 0, _EMPTY_TEXT),
                                               "_dtype": _Crafted(pd.StringDtype, ("pyarrow", np.nan)),
                                               "_cache": {}, "_extra": 1}), "_extra"),
    (lambda: _New(pd.arrays.ArrowStringArray, {"_pa_array": _arrow("string", 0, 0, 0, _EMPTY_TEXT),
                                               "_dtype": pd.CategoricalDtype([1.5])}), "the dtype CategoricalDtype"),
    (lambda: _Crafted(_Global("pyarrow.lib", "py_buffer"), ("text",)), "Arrow buffer from str"),
    (lambda: _Crafted(_RESTORE, ([1, 2],)), "Arrow array from list"),
    (lambda: _Crafted(_RESTORE, ((1, 2, 0, 0, [], [], None),)), "Arrow array of builtins.int"),
    (lambda: _Crafted(_Global("pyarrow.lib", "chunked_array"), ([],)), "pyarrow.lib.chunked_array"),
], ids=["storage", "na-value", "state", "dtype", "buffer", "array", "type", "unlisted"])
def test_what_pandas_3_pickles_its_text_with_is_checked_too(tmp_path, crafted, phrase):
    """F179: the StringDtype, the ArrowStringArray's state and pyarrow's
    pieces take only what pandas and pyarrow pickle them with, and pyarrow
    is named for nothing else."""
    _refused(_load_isolated(_bytes(tmp_path / "text.pkl", _dumps(crafted()))), phrase)


def test_a_text_array_whose_dtype_is_not_pythons_text_is_refused(tmp_path):
    """Text is held in Python strings here whatever storage a pickle names;
    a StringArray given any other dtype is refused rather than left at odds
    with itself."""
    func, args = pd.array(["a"], dtype=pd.StringDtype("python")).__reduce__()[:2]
    crafted = _Crafted(func, (args[0], args[1], (pd.CategoricalDtype([1.5]), np.array(["a"], dtype=object))))
    _refused(_load_isolated(_write(tmp_path / "text.pkl", crafted)), "gives a StringArray the dtype")


# ---------------------------------------------------------------------------
# sniffing


@pytest.mark.parametrize("gz", [False, True], ids=["plain", "gzipped"])
def test_sniffing_reads_only_the_head_of_a_file(tmp_path, monkeypatch, gz):
    """F177: format detection sniffs every input for a pickle, text tables
    too, and pickletools read a table whose header starts "Barcode" as the
    opcode BINBYTES with "arco", 1.87 GB, as its length (the oracle below),
    so it read on into the table, a gzipped one inflated, only to decide it
    was not a pickle. Sniffing reads `SNIFF_BYTES` at most, whatever the
    file."""
    import gzip
    import struct
    from contextlib import contextmanager

    from adata.conversion import detect_format

    header = b"Barcode," + b",".join(b"g%d" % i for i in range(200)) + b"\n"
    assert struct.unpack("<I", header[1:5])[0] > 1_800_000_000
    data = header + (b"AAACCTGAGAAACCAT-1," + b",".join([b"0"] * 200) + b"\n") * 20_000
    path = tmp_path / ("counts.csv.gz" if gz else "counts.csv")
    path.write_bytes(gzip.compress(data, compresslevel=1) if gz else data)
    counts = []
    real = pickled.open_pickle

    @contextmanager
    def counted(source):
        with real(source) as fh:
            reader = pickled._Counted(fh)
            yield reader
        counts.append(reader.count)

    monkeypatch.setattr(pickled, "open_pickle", counted)
    assert detect_format(path) == "text"
    assert counts and max(counts) <= pickled.SNIFF_BYTES < len(data), counts


@pytest.mark.parametrize("head", [
    b"BINBYTES", b"\x80\x04\x95", b"c" + b"x" * 70_000, b"(", b"", b"\x1f\x8b" + b"\0" * 16,
    b"\x80\x02" + b"N" * 100 + b".", b"\x80\x04\x93.",
], ids=["text", "cut-short", "global-past-the-head", "no-proto", "empty", "broken-gzip", "no-class-in-64-opcodes",
        "global-of-nothing"])
def test_a_file_that_does_not_open_as_a_pycistopic_pickle_is_not_one(tmp_path, head):
    path = tmp_path / "head.pkl"
    path.write_bytes(head)
    assert not pickled.sniff(path)


# ---------------------------------------------------------------------------
# what pycisTopic writes still reads


@pytest.mark.parametrize("protocol", [0, 1, 2, 3, 4, 5])
def test_real_cistopic_pickles_read_under_every_protocol(tmp_path, protocol):
    truth = write_cistopic_pickle(tmp_path / "obj.pkl", harmony=True)
    _write(truth.path, truth.obj, protocol=protocol)
    obj = pickled.load(truth.path)
    assert np.array_equal(obj.fragment_matrix.toarray(), truth.obj.fragment_matrix.toarray())
    pd.testing.assert_frame_equal(obj.cell_data, truth.obj.cell_data)
    pd.testing.assert_frame_equal(obj.selected_model.cell_topic, truth.obj.selected_model.cell_topic)

    imputed = write_imputed_pickle(tmp_path / "imputed.pkl")
    _write(imputed.path, imputed.obj, protocol=protocol)
    assert np.array_equal(pickled.load(imputed.path).mtx, imputed.obj.mtx)


def test_what_numpy_and_pandas_pickle_besides_reads_back_equal(tmp_path):
    """Values a pycisTopic object may hold beyond the fixtures: numpy
    scalars, big-endian and Fortran-ordered arrays, text and bytes, empty
    arrays, nullable columns with missing values (pd.NA), sets."""
    with pd.option_context("future.infer_string", False):
        frame = pd.DataFrame({
            "n": pd.array([1, None], dtype="Int64"),
            "f": pd.array([0.5, None], dtype="Float64"),
            "b": pd.array([True, None], dtype="boolean"),
            "s": pd.array(["a", None], dtype=pd.StringDtype("python")),
            "c": pd.Categorical(["x", None]),
        }, index=pd.Index(["c0", "c1"], name="cell"))
        multi = pd.Series([1, 2], index=pd.MultiIndex.from_tuples([("a", 1), ("b", 2)]))
    value = {
        "scalars": [np.int64(3), np.float32(0.5), np.bool_(True), np.str_("x")],
        "big": np.arange(4, dtype=">i4"),
        "fortran": np.asfortranarray(np.arange(6.0).reshape(2, 3)),
        "text": np.array(["a", "bb"]), "bytes": np.array([b"a", b"bb"]),
        "objects": np.array(["a", 1, None], dtype=object),
        "empty": np.zeros((0, 3)),
        "frame": frame,
        "multi": multi,
        "sets": ({1, 2}, frozenset({3})),
    }
    for protocol in (0, 2, 4, 5):
        got = pickled.load(_write(tmp_path / f"p{protocol}.pkl", value, protocol=protocol))
        expected = pickle.loads(pickle.dumps(value, protocol=protocol))  # numpy's own reading
        assert got["scalars"] == value["scalars"]
        for key in ("big", "fortran", "text", "bytes", "objects", "empty"):
            assert got[key].dtype == expected[key].dtype and np.array_equal(got[key], value[key]), key
        assert got["fortran"].flags.f_contiguous
        pd.testing.assert_frame_equal(got["frame"], frame)
        pd.testing.assert_series_equal(got["multi"], value["multi"])
        assert got["sets"] == value["sets"]


def test_a_pandas_15_pickle_reads_with_pd_na_in_its_text(tmp_path):
    """pandas 1.5 (pycisTopic's) pickles a nullable text column's missing
    values as `pandas._libs.missing.NA`, which the allowlist lacked."""
    data = _assemble(_global("pandas._libs.missing", "NA"))
    assert pickled.load(_bytes(tmp_path / "na.pkl", data)) is pd.NA
