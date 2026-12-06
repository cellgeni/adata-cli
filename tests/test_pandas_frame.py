"""Tests for writing a pandas DataFrame in the on-disk spec (the pickle path).

Each dtype is written into uns, read back by anndata on every backend, and
compared with the frame it came from.
"""

from __future__ import annotations

import numpy as np
import pytest

from adata.formats.pandas_frame import write_frame

ad = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")


def _read(path):
    return ad.read_zarr(path) if str(path).endswith(".zarr") else ad.read_h5ad(path)


def _frame():
    return pd.DataFrame(
        {
            "int": np.arange(4, dtype=np.int32),
            "float": [0.5, 1.5, np.nan, 2.0],
            "bool": [True, False, True, True],
            "cat": pd.Categorical(["b", "a", "b", None], categories=["b", "a"], ordered=True),
            "numcat": pd.Categorical([3, 1, 3, 1]),
            "nullint": pd.array([1, None, 3, 4], dtype="Int64"),
            "nullbool": pd.array([True, None, False, True], dtype="boolean"),
            "nullfloat": pd.array([1.0, None, 3.0, 4.0], dtype="Float64"),
            "text": ["w", "x", "y", "z"],
            "gaps": ["w", None, "y", "z"],
            "object_ints": np.array([1, 2, 3, 4], dtype=object),
            "mixed": ["a", 1, True, 2.5],
            "when": pd.to_datetime(["2024-01-01", "2024-01-02", None, "2024-01-04"]),
        },
        index=["r0", "r1", "r2", "r3"],
    )


def test_each_dtype_reads_back_as_anndata_writes_it(new_store):
    path, opener = new_store()
    warnings = []
    with opener("a") as root:
        write_frame(root["uns"], "table", _frame(), warnings=warnings, what="t")
    got = _read(path).uns["table"]
    df = _frame()
    assert list(got.index) == list(df.index)
    assert list(got.columns) == list(df.columns), "the column order is kept"
    assert got["int"].dtype == np.int32 and got["int"].tolist() == [0, 1, 2, 3]
    assert np.array_equal(got["float"], df["float"], equal_nan=True)
    assert got["bool"].dtype == bool
    assert list(got["cat"].cat.categories) == ["b", "a"] and got["cat"].cat.ordered
    assert got["cat"].isna().tolist() == [False, False, False, True]
    assert list(got["numcat"].cat.categories) == [1, 3], "numeric categories stay numbers"
    assert str(got["nullint"].dtype) == "Int64" and got["nullint"].isna().tolist() == [False, True, False, False]
    assert str(got["nullbool"].dtype) == "boolean" and pd.isna(got["nullbool"].iloc[1])
    assert np.isnan(got["nullfloat"].iloc[1]) and got["nullfloat"].iloc[2] == 3.0
    assert got["text"].tolist() == ["w", "x", "y", "z"]
    assert pd.isna(got["gaps"].iloc[1]) and got["gaps"].iloc[2] == "y"
    assert got["object_ints"].dtype == np.int64
    assert got["mixed"].tolist() == ["a", "1", "True", "2.5"]
    assert got["when"].tolist()[0] == "2024-01-01T00:00:00"
    assert any("datetimes" in w for w in warnings)
    assert not any("mixed" in w for w in warnings), "uns tables say nothing of mixed values"


def test_obs_text_with_repeats_is_categorical(new_store):
    """In obs and var, repeated text becomes a categorical, as anndata's
    strings_to_categoricals makes it; a mixed column is worth a warning."""
    path, opener = new_store()
    warnings = []
    frame = pd.DataFrame({"kind": ["a", "b", "a"], "mixed": ["a", 1, "b"]}, index=["c1", "c2", "c3"])
    with opener("a") as root:
        del root["obs"]
        write_frame(root, "obs", frame, categorize=True, warnings=warnings, what="obs")
    got = _read(path).obs
    assert got["kind"].dtype == "category" and got["kind"].tolist() == ["a", "b", "a"]
    assert any("obs['mixed'] holds mixed" in w for w in warnings)


def test_text_with_a_missing_value_in_a_table_is_a_categorical_every_release_reads(new_store):
    """F133: written as a nullable-string-array, a model table's text column
    holding a None (random_state=None) made a converted file that anndata
    0.8 to 0.10 refused whole. A categorical with code -1 is what every
    release reads, and pandas reads the gap back as missing."""
    from adata.elements import spec
    from adata.storage import open_store

    path, opener = new_store()
    frame = pd.DataFrame({"Parameter": ["lda", None, "15"]}, index=["algorithm", "random_state", "n_iter"])
    with opener("a") as root:
        write_frame(root["uns"], "parameters", frame)
    with open_store(path, "r") as store:
        column = store.root["uns/parameters/Parameter"]
        assert spec.encoding_type(column) == spec.CATEGORICAL
        assert column["codes"][1] == -1
    got = _read(path).uns["parameters"]["Parameter"]
    assert got.tolist()[0] == "lda" and pd.isna(got.iloc[1]) and got.iloc[2] == "15"


def test_a_label_a_store_cannot_hold_as_a_name_is_renamed_with_a_warning(new_store):
    """F175: a column label was used as the member's name as it stood, and
    HDF5 and Zarr read `/` in a name as a path: a label "/uns/injected"
    wrote a stray uns["injected"] at the store's root, "a/b" a nested
    group, and "/var" an h5ad anndata could not open, all with exit 0. A
    label holding `/`, or empty, is renamed with a warning, to a name no
    other column has; anndata, the oracle, reads every value back under
    the new names, and the store holds nothing else."""
    path, opener = new_store()
    warnings = []
    labels = ["a/b", "/uns/injected", "/var", "", "a_b", ".", "_var"]
    frame = pd.DataFrame({label: [float(i), i + 0.5] for i, label in enumerate(labels)}, index=["r0", "r1"])
    with opener("a") as root:
        write_frame(root["uns"], "table", frame, warnings=warnings, what="t")
    got = _read(path)
    assert list(got.uns) == ["table"], "nothing written outside the frame"
    names = {"a/b": "a_b_1", "/uns/injected": "_uns_injected", "/var": "_var_1", "": "_", "a_b": "a_b", ".": "_.",
             "_var": "_var"}
    table = got.uns["table"]
    assert list(table.columns) == [names[label] for label in labels]
    for label in labels:
        assert table[names[label]].tolist() == frame[label].tolist(), label
    renamed = [w for w in warnings if w.startswith("Renamed in t:")]
    assert len(renamed) == 1 and "'a/b' as 'a_b_1'" in renamed[0] and "'' as '_'" in renamed[0], warnings


def test_object_integers_keep_their_values_past_int64(new_store):
    """F176: an object column of Python integers holding 2**63, which
    pandas reads as uint64, was forced to int64 and came back as -2**63,
    with exit 0. Integers keep the dtype pandas reads them as (the oracle:
    `pd.to_numeric`), int64 or uint64; any that neither holds, or that sit
    beside a missing value past what a float holds exactly, are written as
    floats with a warning that they are rounded."""
    path, opener = new_store()
    warnings = []
    columns = {
        "big": [2**63, 1], "past_uint64": [2**64 + 1, 1], "both_signs": [-1, 2**63 + 1],
        "gap": [2**53 + 1, None], "small_gap": [3, None],
    }
    frame = pd.DataFrame({k: pd.Series(v, dtype=object, index=["r0", "r1"]) for k, v in columns.items()})
    with opener("a") as root:
        write_frame(root["uns"], "table", frame, warnings=warnings, what="t")
    got = _read(path).uns["table"]
    assert pd.to_numeric(frame["big"]).dtype == np.uint64
    assert got["big"].dtype == np.uint64 and [int(v) for v in got["big"]] == [2**63, 1]
    for column in ("past_uint64", "both_signs", "gap"):
        assert got[column].dtype == np.float64
        assert np.array_equal(got[column], pd.to_numeric(frame[column]).to_numpy(dtype=np.float64), equal_nan=True)
        assert any(w.startswith(f"t[{column!r}] holds integers no float holds exactly") for w in warnings), column
    assert got["small_gap"].tolist()[0] == 3.0 and np.isnan(got["small_gap"].iloc[1])
    assert not any("small_gap" in w for w in warnings), "3 is a float exactly"


def test_object_integers_past_any_float_are_written_as_text(new_store):
    """Found in review: an object column holding 10**400, past what any
    float holds, made `pd.to_numeric` raise mid-write and the conversion
    fail. It is written as text, with a warning; the text is Python's own
    (the oracle: `str`)."""
    path, opener = new_store()
    warnings = []
    frame = pd.DataFrame({"huge": pd.Series([10**400, 1], dtype=object, index=["r0", "r1"])})
    with opener("a") as root:
        write_frame(root["uns"], "table", frame, warnings=warnings, what="t")
    assert _read(path).uns["table"]["huge"].tolist() == [str(10**400), "1"]
    assert any(w.startswith("t['huge'] holds integers past what a float holds") for w in warnings), warnings


def test_only_text_numbers_and_flat_lists_of_them_are_written_as_text(new_store):
    """Found in review: a value made of the same tuple at each level costs
    a pickle a few bytes a level, and its text doubles with each level, and
    object columns, categories and labels were written as their text. Text
    is written only of text, numbers and flat lists or tuples of them (as
    Python's `str` spells them, the oracle); a column holding anything else
    is left out with a warning, and such a label is refused."""
    shared = (1,)
    for _ in range(30):
        shared = (shared, shared)
    index = ["r0", "r1"]
    frame = pd.DataFrame({
        "deep": pd.Series([shared, "x"], dtype=object, index=index),
        "flat": pd.Series([(1, "a"), ["b", 2.5]], dtype=object, index=index),
        "nested_categories": pd.Categorical([((1,), (2,)), "x"]),
        "numbers": [1.0, 2.0],
    }, index=index)
    path, opener = new_store()
    warnings = []
    with opener("a") as root:
        write_frame(root["uns"], "table", frame, warnings=warnings, what="t")
        with pytest.raises(ValueError, match="labelled by a tuple holding more than text and numbers"):
            write_frame(root["uns"], "labels", pd.DataFrame({"x": [1.0]}, index=[shared]))
    got = _read(path).uns["table"]
    assert list(got.columns) == ["flat", "numbers"]
    assert got["flat"].tolist() == [str((1, "a")), str(["b", 2.5])]
    assert any(w.startswith("Not written: t['deep'], which holds more than text") for w in warnings), warnings
    assert any(w.startswith("Not written: t['nested_categories'], whose categories") for w in warnings), warnings


def test_a_frames_attrs_are_copied_at_most_once_however_many_columns(new_store):
    """Found in review: pandas deep-copies a frame's attrs into each column
    taken from it, so writing a frame cost its attrs once per column, 12.6
    s for a frame of 200 columns with large attrs. They are copied at most
    once; anndata, the oracle, reads every column back."""
    copies = []

    class Counted:
        def __deepcopy__(self, memo):
            copies.append(1)
            return self

    path, opener = new_store()
    frame = pd.DataFrame({f"c{i}": [float(i), i + 0.5] for i in range(30)}, index=["r0", "r1"])
    frame.attrs["note"] = Counted()
    with opener("a") as root:
        write_frame(root["uns"], "table", frame)
    assert len(copies) <= 1, len(copies)
    got = _read(path).uns["table"]
    assert all(got[c].tolist() == frame[c].tolist() for c in frame.columns)
    assert frame.attrs["note"].__class__ is Counted, "the frame given is left as it was"
