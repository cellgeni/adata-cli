"""Unit tests for the element layer, across HDF5, Zarr v2 and Zarr v3.

Everything else in the codebase reads and writes through these functions, so
a gap here shows up as a subtle corruption several layers away. Each test runs
against all three backends, because the two most expensive bugs in this
project's history -- variable-length strings and group-valued indices -- were
both cases where one backend behaved differently from the other.
"""

from __future__ import annotations

import numpy as np
import pytest

from adata.elements import spec
from adata.elements import write as ew
from adata.elements.read import (
    dataframe_columns,
    decode_str_array,
    element_len,
    is_ordered,
    read_categories,
    read_masked_column,
    read_str_all,
    read_str_chunk,
    resolve_index,
)
from adata.elements.strings import (
    as_str_array,
    is_string_dtype,
    is_string_element,
    string_dtype_for,
    target_dtype,
)
from adata.storage import create_dataset, is_dataset, is_group


# ---------------------------------------------------------------------------
# spec


def test_every_encoding_has_a_declared_version():
    """A type missing from the table would be written without a version."""
    names = {
        v
        for k, v in vars(spec).items()
        if k.isupper() and isinstance(v, str) and not k.endswith("_TYPES")
    }
    for name in names:
        if name in spec.CURRENT_VERSION:
            assert spec.CURRENT_VERSION[name].count(".") == 2


def test_decode_attr_normalises_both_backends_spellings():
    assert spec.decode_attr(b"dataframe") == "dataframe"
    assert spec.decode_attr("dataframe") == "dataframe"
    assert spec.decode_attr(np.str_("x")) == "x"
    assert spec.decode_attr(np.True_) is True
    assert spec.decode_attr(None) is None


def test_encoding_of_reports_none_for_untagged_elements():
    class Bare:
        attrs: dict = {}

    assert spec.encoding_of(Bare()) == (None, None)
    assert spec.encoding_type(Bare()) is None


# ---------------------------------------------------------------------------
# strings


@pytest.mark.parametrize(
    "dtype,expected",
    [
        (np.dtype("S5"), True),
        (np.dtype("<U3"), True),
        (np.dtype(object), True),
        (np.dtypes.StringDType(), True),
        (np.dtype("float32"), False),
        (np.dtype("int64"), False),
        (np.dtype(bool), False),
        (None, False),
        (str, True),
    ],
)
def test_is_string_dtype(dtype, expected):
    assert is_string_dtype(dtype) is expected


def test_target_dtype_maps_text_per_backend_and_passes_others_through():
    assert target_dtype(np.dtype("S5"), "zarr") is str
    assert target_dtype(np.dtype("S5"), "hdf5") == string_dtype_for("hdf5")
    assert target_dtype(np.dtype("float32"), "zarr") == np.dtype("float32")


def test_as_str_array_decodes_and_keeps_shape():
    out = as_str_array(np.array([[b"a", b"bb"], [b"ccc", b"d"]], dtype=object))
    assert out.shape == (2, 2)
    assert out[0, 1] == "bb"


def test_as_str_array_handles_non_ascii():
    assert as_str_array([b"caf\xc3\xa9"])[0] == "café"


# ---------------------------------------------------------------------------
# write -> read, on every backend


def test_string_array_round_trips(new_store):
    path, opener = new_store()
    values = ["alpha", "", "café", "a longer one"]
    with opener("a") as root:
        ew.write_string_array(root["uns"], "s", values)
    with opener("r") as root:
        ds = root["uns"]["s"]
        assert spec.encoding_of(ds) == (spec.STRING_ARRAY, "0.2.0")
        assert read_str_all(ds) == values
        assert is_string_element(ds)


def test_string_array_keeps_multidimensional_shape(new_store):
    path, opener = new_store()
    grid = np.array([["a", "b"], ["c", "d"]], dtype=object)
    with opener("a") as root:
        ew.write_string_array(root["uns"], "grid", grid)
    with opener("r") as root:
        assert root["uns"]["grid"].shape == (2, 2)


@pytest.mark.parametrize("ordered", [True, False])
def test_categorical_round_trips_with_order(new_store, ordered):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_categorical(
            root["uns"], "c", [0, 2, -1, 1], ["x", "y", "z"], ordered=ordered
        )
    with opener("r") as root:
        col = root["uns"]["c"]
        assert spec.encoding_of(col) == (spec.CATEGORICAL, "0.2.0")
        assert is_ordered(col) is ordered
        assert list(read_categories(col)) == ["x", "y", "z"]
        # -1 denotes missing and must render empty, not index from the end.
        assert read_str_chunk(col, 0, 4) == ["x", "z", "", "y"]


def _stream_every_dictionary(monkeypatch, *, window: int = 16, gather: int = 8) -> None:
    """Budgets small enough that a fixture of a few hundred labels takes the
    path a dictionary of millions does: none held whole, labels read for
    windows of `window` rows, `gather` at a time."""
    from adata.elements import read as read_module

    monkeypatch.setattr(read_module, "CATEGORY_CACHE_BYTES", 0)
    monkeypatch.setattr(read_module, "CATEGORY_SAMPLE", 4)
    monkeypatch.setattr(read_module, "LABEL_WINDOW_ROWS", window)
    monkeypatch.setattr(read_module, "GATHER_LABELS", gather)


def _codes_in(order: str, n_rows: int, n_labels: int) -> np.ndarray:
    """Codes as a column might hold them: in the labels' order, scattered
    over all of them, or in runs; each way with missing (-1) and out of
    range codes, which read as empty."""
    rng = np.random.default_rng(7)
    if order == "in order":
        codes = np.arange(n_rows) * n_labels // n_rows
    elif order == "scattered":
        codes = rng.integers(0, n_labels, n_rows)
    else:
        codes = np.concatenate(
            [np.arange(s, s + 20) for s in rng.integers(0, n_labels - 20, n_rows // 20)]
        )
    codes[::11] = -1
    codes[5::37] = n_labels
    codes[9::53] = -7
    codes[100:140] = -1  # a window that names no label at all
    return codes


@pytest.mark.parametrize("order", ["in order", "scattered", "in runs"])
def test_a_dictionary_too_large_to_hold_reads_the_labels_its_codes_name(
    new_store, monkeypatch, order
):
    """A categorical's labels were held whole between blocks, so exporting a
    column of 4,268,662 cell ids took 0.74 GB whatever --chunk was. Past
    `CATEGORY_CACHE_BYTES` they are read a window of rows at a time, only
    those the codes use; each row must still read its own label, and a
    missing or out of range code nothing."""
    _stream_every_dictionary(monkeypatch)
    n_labels, n_rows = 300, 500
    labels = [f"cell-{i:04d}-β" for i in range(n_labels)]
    codes = _codes_in(order, n_rows, n_labels)
    expected = [labels[c] if 0 <= c < n_labels else "" for c in codes]
    path, opener = new_store()
    with opener("a") as root:
        group = ew.write_categorical(root["obs"], "id", codes, labels)
        # Chunks of five labels, so a read by index on Zarr spans several.
        del group["categories"]
        spec.set_encoding(
            create_dataset(group, "categories", data=np.asarray(labels, dtype=object),
                           chunks=(5,)),
            spec.STRING_ARRAY,
        )
    with opener("r") as root:
        col, cache = root["obs"]["id"], {}
        blocks = [read_str_chunk(col, lo, lo + 7, cache, root["obs"]) for lo in range(0, n_rows, 7)]
        assert [v for block in blocks for v in block] == expected
        # In one read, as a caller with a larger block makes it, and
        # backwards, so each block falls outside the window held.
        assert read_str_chunk(col, 0, n_rows, {}, root["obs"]) == expected
        cache = {}
        for lo in reversed(range(0, n_rows, 50)):
            assert read_str_chunk(col, lo, lo + 50, cache, root["obs"]) == expected[lo : lo + 50]
        assert read_str_chunk(col, n_rows - 3, n_rows + 10, cache, root["obs"]) == expected[-3:]
        assert read_str_chunk(col, 60, 40, cache, root["obs"]) == []
        assert read_str_chunk(col, n_rows + 5, n_rows + 9, cache, root["obs"]) == []


def test_a_dictionary_held_whole_past_its_sample_reads_each_label_once(new_store, monkeypatch):
    """The labels read to judge a dictionary's size were read again with the
    rest when it was small enough to hold: its first `CATEGORY_SAMPLE` labels
    twice, and on Zarr its first chunk decoded twice."""
    from adata.elements import read as read_module
    from tests.perf_counters import count_io

    monkeypatch.setattr(read_module, "CATEGORY_SAMPLE", 4)
    labels = [f"t{i}" for i in range(30)]
    codes = _codes_in("scattered", 90, len(labels))
    path, opener = new_store()
    with opener("a") as root:
        ew.write_categorical(root["obs"], "c", codes, labels)
    with opener("r") as root:
        with count_io() as io:
            got = read_str_chunk(root["obs"]["c"], 0, codes.size, {}, root["obs"])
    assert got == [labels[c] if 0 <= c < len(labels) else "" for c in codes]
    read = {name: n for name, n in io.by_name.items() if name.endswith("categories")}
    assert list(read.values()) == [len(labels)], read


@pytest.mark.parametrize("dtype", ["int64", "float32", "bool"])
def test_a_dictionary_of_numbers_too_large_to_hold_reads_as_it_did_whole(
    new_store, monkeypatch, dtype
):
    """Numbers as numpy writes each, a float32 0.1 as "0.1", whether the
    labels are read whole or only those a window's codes use."""
    categories = (np.arange(40) / 10).astype(dtype) if dtype != "bool" else np.array([False, True])
    codes = _codes_in("scattered", 120, categories.size)
    path, opener = new_store()
    with opener("a") as root:
        ew.write_categorical(root["obs"], "x", codes, categories)
    with opener("r") as root:
        col = root["obs"]["x"]
        whole = read_str_chunk(col, 0, codes.size)
        _stream_every_dictionary(monkeypatch, window=8, gather=4)
        cache: dict = {}
        streamed = [v for lo in range(0, codes.size, 5) for v in read_str_chunk(col, lo, lo + 5, cache)]
    labels = decode_str_array(categories).tolist()
    assert whole == streamed == [labels[c] if 0 <= c < categories.size else "" for c in codes]


def test_a_fixed_width_dictionary_too_large_to_hold_reads_as_it_did_whole(tmp_path, monkeypatch):
    """Labels stored at a fixed width, as tools other than anndata write
    them, judged by that width and read a window at a time."""
    import h5py

    labels = np.array([f"g{i:03d}-ü".encode() for i in range(200)], dtype="S12")
    codes = _codes_in("in runs", 300, labels.size)
    with h5py.File(tmp_path / "fixed.h5", "w") as f:
        group = ew.write_categorical(f, "x", codes, ["placeholder"] * labels.size)
        del group["categories"]
        group.create_dataset("categories", data=labels, chunks=(16,))
    with h5py.File(tmp_path / "fixed.h5", "r") as f:
        whole = read_str_chunk(f["x"], 0, codes.size)
        _stream_every_dictionary(monkeypatch)
        cache: dict = {}
        streamed = [v for lo in range(0, codes.size, 9) for v in read_str_chunk(f["x"], lo, lo + 9, cache)]
    text = [v.decode() for v in labels.tolist()]
    assert whole == streamed == [text[c] if 0 <= c < labels.size else "" for c in codes]


@pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
def test_a_legacy_dictionary_too_large_to_hold_is_found_and_read(tmp_path, monkeypatch, fmt):
    """anndata 0.7 kept a column's labels apart from its codes, in
    `__categories`; reading them a window at a time must find them there."""
    from adata.storage import open_store
    from tests.reference_stores import legacy_store

    src = legacy_store(fmt, tmp_path)
    with open_store(src, "r") as store:
        obs = store.root["obs"]
        col = obs["cell_type"]
        whole = read_str_chunk(col, 0, element_len(col), {}, obs)
        _stream_every_dictionary(monkeypatch, window=2, gather=1)
        monkeypatch.setattr("adata.elements.read.CATEGORY_SAMPLE", 1)
        cache: dict = {}
        streamed = [v for lo in range(element_len(col)) for v in read_str_chunk(col, lo, lo + 1, cache, obs)]
    assert streamed == whole and set(whole) <= {"A", "B", "C", ""} and whole


def test_categorical_codes_are_tagged_as_arrays(new_store):
    """Untagged codes make anndata fall back to its legacy reader."""
    path, opener = new_store()
    with opener("a") as root:
        ew.write_categorical(root["uns"], "c", [0, 1], ["x", "y"])
    with opener("r") as root:
        assert spec.encoding_type(root["uns"]["c"]["codes"]) == spec.ARRAY
        assert spec.encoding_type(root["uns"]["c"]["categories"]) == spec.STRING_ARRAY


@pytest.mark.parametrize(
    "n_categories,expected",
    [(2, np.int8), (200, np.int16), (40_000, np.int32)],
)
def test_categorical_code_dtype_widens_with_category_count(n_categories, expected):
    from adata.elements.write import _codes_dtype

    assert _codes_dtype(n_categories) is expected


@pytest.mark.parametrize(
    "enc,values,mask",
    [
        (spec.NULLABLE_INTEGER, np.array([1, 2, 3], dtype="int32"), [False, True, False]),
        (spec.NULLABLE_BOOLEAN, np.array([True, False, True]), [False, False, True]),
        (spec.NULLABLE_STRING_ARRAY, ["a", "b", "c"], [True, False, False]),
    ],
)
def test_masked_elements_round_trip(new_store, enc, values, mask):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_masked(root["uns"], "m", values, mask, enc)
    with opener("r") as root:
        col = root["uns"]["m"]
        assert spec.encoding_type(col) == enc
        assert element_len(col) == 3
        rendered = read_masked_column(col, 0, 3, na_repr="NA")
        for i, is_missing in enumerate(mask):
            assert (rendered[i] == "NA") is bool(is_missing)


def test_masked_write_records_na_value(new_store):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_masked(
            root["uns"], "m", ["a"], [True], spec.NULLABLE_STRING_ARRAY,
            na_value="NaN",
        )
    with opener("r") as root:
        assert spec.decode_attr(root["uns"]["m"].attrs["na-value"]) == "NaN"


def test_write_masked_rejects_a_non_masked_encoding(new_store):
    path, opener = new_store()
    with opener("a") as root:
        with pytest.raises(ValueError, match="not a masked encoding"):
            ew.write_masked(root["uns"], "m", [1], [False], spec.ARRAY)


@pytest.mark.parametrize(
    "value,enc",
    [
        ("hello", spec.STRING),
        (42, spec.NUMERIC_SCALAR),
        (3.5, spec.NUMERIC_SCALAR),
        (True, spec.NUMERIC_SCALAR),
        (np.float32(1.5), spec.NUMERIC_SCALAR),
    ],
)
def test_scalars_are_written_as_the_right_encoding(new_store, value, enc):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_scalar(root["uns"], "s", value)
    with opener("r") as root:
        ds = root["uns"]["s"]
        assert spec.encoding_type(ds) == enc
        assert ds.shape == ()


def test_null_round_trips(new_store):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_null(root["uns"], "n")
    with opener("r") as root:
        assert spec.encoding_type(root["uns"]["n"]) == spec.NULL


def test_sparse_shape_attr_is_written_in_the_backends_own_form(new_store):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_sparse(root["uns"], "m", [1.0], [0], [0, 1], (1, 2))
    with opener("r") as root:
        group = root["uns"]["m"]
        assert spec.encoding_type(group) == spec.CSR_MATRIX
        assert [int(d) for d in group.attrs["shape"]] == [1, 2]


def test_write_sparse_rejects_a_non_sparse_encoding(new_store):
    path, opener = new_store()
    with opener("a") as root:
        with pytest.raises(ValueError, match="not a sparse encoding"):
            ew.write_sparse(
                root["uns"], "m", [1.0], [0], [0, 1], (1, 2), spec.ARRAY
            )


def test_mappings_are_tagged_and_reused(new_store):
    path, opener = new_store()
    with opener("a") as root:
        first = ew.write_mapping(root["uns"], "m")
        ew.write_scalar(first, "x", 1)
        again = ew.write_mapping(root["uns"], "m")
        assert "x" in again, "an existing mapping must be reused, not cleared"
    with opener("r") as root:
        assert spec.encoding_of(root["uns"]["m"]) == (spec.DICT, "0.1.0")


def test_write_mapping_replace_clears_existing_contents(new_store):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_scalar(ew.write_mapping(root["uns"], "m"), "x", 1)
        ew.write_mapping(root["uns"], "m", replace=True)
    with opener("r") as root:
        assert list(root["uns"]["m"].keys()) == []


def test_skeleton_creates_every_optional_mapping(new_store):
    path, opener = new_store()
    with opener("r") as root:
        for key in ("layers", "obsm", "obsp", "varm", "varp", "uns"):
            assert key in root
            assert spec.encoding_type(root[key]) == spec.DICT


# ---------------------------------------------------------------------------
# read helpers


def test_element_len_handles_every_column_layout(new_store):
    path, opener = new_store()
    with opener("a") as root:
        uns = root["uns"]
        ew.write_string_array(uns, "plain", ["a", "b", "c"])
        ew.write_categorical(uns, "cat", [0, 1, 0], ["x", "y"])
        ew.write_masked(
            uns, "nul", ["a", "b", "c"], [False] * 3, spec.NULLABLE_STRING_ARRAY
        )
    with opener("r") as root:
        for key in ("plain", "cat", "nul"):
            assert element_len(root["uns"][key]) == 3


def test_element_len_rejects_a_scalar(new_store):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_scalar(root["uns"], "s", 1)
    with opener("r") as root:
        with pytest.raises(ValueError, match="scalar"):
            element_len(root["uns"]["s"])


def test_element_len_rejects_an_unrecognised_group(new_store):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_mapping(root["uns"], "m")
    with opener("r") as root:
        with pytest.raises(TypeError, match="expected 'values' or 'codes'"):
            element_len(root["uns"]["m"])


def test_resolve_index_prefers_the_declared_index(new_store):
    """A store carrying both `_index` and a stale `obs_names` must not guess."""
    path, opener = new_store()
    with opener("a") as root:
        ew.write_string_array(root["obs"], "obs_names", ["wrong", "wrong", "wrong"])
    with opener("r") as root:
        index, name = resolve_index(root["obs"], "obs")
        assert name == "_index"
        assert read_str_all(index) == ["c1", "c2", "c3"]


def test_resolve_index_falls_back_to_the_naming_convention(new_store):
    path, opener = new_store()
    with opener("a") as root:
        group = ew.write_mapping(root["uns"], "frame")
        ew.write_string_array(group, "obs_names", ["a", "b"])
    with opener("r") as root:
        _, name = resolve_index(root["uns"]["frame"], "obs")
        assert name == "obs_names"


def test_resolve_index_reports_what_it_looked_for(new_store):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_mapping(root["uns"], "frame")
    with opener("r") as root:
        with pytest.raises(KeyError, match="tried"):
            resolve_index(root["uns"]["frame"], "obs")


def test_dataframe_columns_follows_column_order(new_store):
    path, opener = new_store()
    with opener("a") as root:
        del root["obs"]
        group = ew.write_dataframe_header(
            root, "obs", ["c1", "c2"], ["zebra", "apple"]
        )
        ew.write_dense(group, "apple", [1, 2])
        ew.write_dense(group, "zebra", [3, 4])
    with opener("r") as root:
        # Not alphabetical, which is what the backend would otherwise give.
        assert dataframe_columns(root["obs"], "_index") == ["zebra", "apple"]


def test_dataframe_columns_appends_undeclared_columns(new_store):
    """A column on disk but missing from column-order must not vanish."""
    path, opener = new_store()
    with opener("a") as root:
        del root["obs"]
        group = ew.write_dataframe_header(root, "obs", ["c1", "c2"], ["declared"])
        ew.write_dense(group, "declared", [1, 2])
        ew.write_dense(group, "extra", [5, 6])
    with opener("r") as root:
        assert dataframe_columns(root["obs"], "_index") == ["declared", "extra"]


def test_read_str_chunk_rejects_an_unsupported_group(new_store):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_mapping(root["uns"], "m")
    with opener("r") as root:
        with pytest.raises(ValueError, match="Unsupported group encoding"):
            read_str_chunk(root["uns"]["m"], 0, 1)


def test_read_str_chunk_renders_numbers_without_a_string_detour(new_store):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_dense(root["uns"], "n", np.array([1, 2, 3], dtype="int64"))
    with opener("r") as root:
        assert read_str_chunk(root["uns"]["n"], 0, 3) == ["1", "2", "3"]


def test_read_str_chunk_reads_a_window(new_store):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_string_array(root["uns"], "s", [f"v{i}" for i in range(10)])
    with opener("r") as root:
        assert read_str_chunk(root["uns"]["s"], 3, 6) == ["v3", "v4", "v5"]


def test_read_str_all_spans_chunk_boundaries(new_store):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_string_array(root["uns"], "s", [f"v{i}" for i in range(25)])
    with opener("r") as root:
        assert read_str_all(root["uns"]["s"], chunk_size=4) == [
            f"v{i}" for i in range(25)
        ]


def test_read_categories_reports_a_column_with_none(new_store):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_dense(root["uns"], "plain", [1, 2])
    with opener("r") as root:
        with pytest.raises(KeyError, match="Cannot find categories"):
            read_categories(root["uns"]["plain"])


@pytest.mark.parametrize(
    "given,expected",
    [
        (np.array([b"a", b"bb"]), ["a", "bb"]),
        (np.array(["a", "bb"], dtype=object), ["a", "bb"]),
        (np.array([1, 2]), ["1", "2"]),
        (np.array([b"caf\xc3\xa9"], dtype=object), ["café"]),
    ],
)
def test_decode_str_array(given, expected):
    assert decode_str_array(given).tolist() == expected


def test_decode_str_array_preserves_shape():
    assert decode_str_array(np.array([[b"a", b"b"]])).shape == (1, 2)


def test_decode_str_array_replaces_undecodable_bytes():
    assert "�" in decode_str_array(np.array([b"\xff\xfe"]))[0]


@pytest.mark.perf
def test_a_block_of_text_costs_its_values_not_its_longest_one(tmp_path):
    """F220, as the audit measured it: every block of text was decoded into
    a numpy `<U` array, as wide as its longest value in every row, so one
    100,000-character value in an obs column of 20,000 made `export
    dataframe --chunk 2000` of a 2 MB file add 802 MB."""
    ad = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    from tests.perf_counters import peak_rss

    n = 20_000
    note = [f"n{i}" for i in range(n)]
    note[5] = "y" * 100_000
    path = tmp_path / "long.h5ad"
    ad.AnnData(obs=pd.DataFrame({"note": note}, index=[f"c{i}" for i in range(n)])).write_h5ad(path)
    assert path.stat().st_size < 4e6
    out = tmp_path / "obs.csv"

    rss = peak_rss(["export", "dataframe", str(path), "obs", "-o", str(out), "--chunk", "2000"])

    # A block holds 2,000 values of a few characters, and the long one once:
    # padded, it took 2,000 x 400 KB.
    assert rss.added < 64e6, f"export dataframe added {rss.added / 1e6:.0f} MB"
    written = pd.read_csv(out, index_col=0, keep_default_na=False)
    expected = ad.read_h5ad(path).obs
    assert written.index.tolist() == expected.index.tolist()
    assert written["note"].tolist() == expected["note"].tolist()


@pytest.mark.perf
def test_text_stored_in_chunks_past_the_budget_is_refused_unread(new_store, monkeypatch):
    """F218, F219, found in review: a read unpacks whole chunks, whose
    shape the file chooses and can make larger than the dataset itself,
    so reading three rows of text chunked 5,000 to a chunk at 100,000 bytes
    a value took 544 MB however few rows were asked for. Text stored in
    chunks holding more than `TEXT_BYTES` is refused before it is read."""
    from adata.elements import read as er
    from tests.perf_counters import count_io

    monkeypatch.setattr(er, "TEXT_BYTES", 4096)
    stored = np.array([b"a", b"b", b"c"], dtype="S100")
    path, opener = new_store()
    with opener("a") as root:
        uns = root["uns"]
        if hasattr(uns, "create_array"):
            uns.create_array("fixed", shape=(3,), dtype="S100", chunks=(1000,))[:] = stored
        else:
            uns.create_dataset("fixed", data=stored, chunks=(1000,), maxshape=(None,), compression="gzip")
    with opener("r") as root, count_io() as io:
        with pytest.raises(ValueError, match=r"uns/fixed in \S+ is stored in chunks of 100,000 bytes, more than the 4,096 bytes"):
            read_str_chunk(root["uns"]["fixed"], 0, 1)
    assert not io.read_bytes, "refused before it was read"


@pytest.mark.perf
@pytest.mark.parametrize("dtype", ["S100", "U25"])
def test_fixed_width_text_is_read_a_byte_budget_at_a_time(new_store, monkeypatch, dtype):
    """F218, F219, in the store reader they share with every command: text
    stored at a fixed width costs that width for every row read, however
    short its values, so a block of `--chunk` rows of a compressed `S100000`
    column took 100 KB a row. Such text is read as many rows at a time as
    `TEXT_BYTES` holds, and comes back as the backend itself decodes it."""
    from adata.elements import read as er
    from tests.perf_counters import count_io

    monkeypatch.setattr(er, "TEXT_BYTES", 4096)
    stored = np.array([f"v{i}" for i in range(1000)]).astype(dtype)
    path, opener = new_store()
    with opener("a") as root:
        uns = root["uns"]
        if hasattr(uns, "create_array"):  # zarr; adata's own writers write text variable-length
            uns.create_array("fixed", shape=stored.shape, dtype=stored.dtype, chunks=(20,))[:] = stored
        elif dtype[0] == "U":
            pytest.skip("HDF5 has no fixed-width unicode")
        else:
            uns.create_dataset("fixed", data=stored)
    with opener("r") as root:
        item = root["uns"]["fixed"]
        with count_io() as io:
            text = read_str_chunk(item, 0, 1000)
        as_read = np.asarray(item[...])
    expected = [v.decode() if isinstance(v, bytes) else str(v) for v in as_read.tolist()]
    assert text == expected
    assert io.largest_read <= 4096, f"a read of {io.largest_read:,} bytes, past the 4,096 budget"
    assert io.read_bytes >= stored.nbytes  # every row was read, in blocks


# ---------------------------------------------------------------------------
# rendering numbers, and dtypes h5py calls object


@pytest.mark.parametrize("dtype", ["float32", "float16", "float64"])
def test_floats_render_at_their_own_precision(new_store, dtype):
    """F125: a float32 was widened to a Python float first, so 0.1 printed as
    0.10000000149011612; pandas writes the shortest text for the dtype."""
    pd = pytest.importorskip("pandas")
    values = np.array([0.1, 2.3, 33.7, -0.0, 1e4, 0.003], dtype=dtype)
    path, opener = new_store()
    with opener("a") as root:
        ew.write_dense(root["uns"], "v", values)
        got = read_str_chunk(root["uns"]["v"], 0, len(values))
    assert got == pd.Series(values).to_csv(index=False, header=False).splitlines()


def test_h5py_object_dtypes_other_than_text_are_not_text():
    """F126: every object dtype was text, so variable-length numbers and
    references were copied as their string forms."""
    import h5py

    assert is_string_dtype(h5py.string_dtype())
    assert is_string_dtype(h5py.string_dtype("ascii"))
    assert is_string_dtype(np.dtype(object)), "an in-memory object array of str"
    assert not is_string_dtype(h5py.vlen_dtype(np.int32))
    assert not is_string_dtype(h5py.ref_dtype)
    assert target_dtype(h5py.vlen_dtype(np.int32), "hdf5") == h5py.vlen_dtype(np.int32)


def test_record_dtypes_respell_text_fields_for_each_backend():
    """F017: as anndata writes a rec-array, text fields are variable-length
    str on HDF5 and `<U` of the longest value on Zarr."""
    import h5py

    from adata.elements.strings import as_records, record_dtype, text_field_widths

    hdf5 = np.dtype([("a", h5py.string_dtype()), ("b", "f4"), ("c", "S3")])
    records = np.array([(b"x", 1.0, b"p"), ("yyyy".encode(), 2.0, b"q")], dtype=hdf5)
    widths = text_field_widths(records)
    assert widths == {"a": 4}
    zarr_dtype = record_dtype(hdf5, "zarr", widths)
    assert zarr_dtype == np.dtype([("a", "<U4"), ("b", "f4"), ("c", "S3")])
    assert as_records(records, zarr_dtype).tolist() == [("x", 1.0, b"p"), ("yyyy", 2.0, b"q")]
    back = record_dtype(zarr_dtype, "hdf5")
    assert h5py.check_string_dtype(back.fields["a"][0]) is not None
    assert as_records(as_records(records, zarr_dtype), back)["a"].tolist() == ["x", "yyyy"]


@pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
def test_a_legacy_column_reads_its_order_from_its_labels(tmp_path, fmt):
    """F072: anndata 0.7 kept `ordered` on `__categories/<key>`; reading it
    from the codes made every such column unordered."""
    from adata.storage import open_store
    from tests.reference_stores import legacy_store

    src = legacy_store(fmt, tmp_path)
    with open_store(src, "r") as store:
        obs = store.root["obs"]
        assert "ordered" not in obs["cell_type"].attrs, "0.7.8 put it on the labels"
        assert is_ordered(obs["cell_type"], obs)
        assert not is_ordered(obs["unordered"], obs)
        assert read_categories(obs["cell_type"], obs).tolist() == ["A", "B", "C"]
