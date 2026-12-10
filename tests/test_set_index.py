"""Index promotion against pandas and anndata, without whole-column keys."""

import importlib
import re

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from rich.console import Console
from typer.testing import CliRunner

from adata.cli import app
from adata.commands.set_index import set_index
from adata.core import frame as frame_io
from adata.core import set_index as index_io
from adata.elements import spec
from adata.elements.read import resolve_index
from adata.elements.write import (
    set_column_order, write_categorical, write_dataframe_header, write_dense,
    write_mapping, write_masked, write_string_array,
)
from adata.storage import copy_tree, is_zarr_group, open_store
from tests.perf_counters import count_io

runner = CliRunner()
QUIET = Console(quiet=True)
command = importlib.import_module("adata.commands.set_index")


def _out(result):
    return " ".join(re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", result.output).split())


def _read(path):
    return ad.read_zarr(path) if path.suffix == ".zarr" else ad.read_h5ad(path)


def _source(new_store, *, named=False):
    source, reopen = new_store()
    with reopen() as root:
        obs = root["obs"]
        if named:
            copy_tree(obs["_index"], obs, "old_id")
            del obs["_index"]
            obs.attrs["_index"] = "old_id"
        write_string_array(obs, "barcode", ["β", "a-1", "a"])
        write_dense(obs, "score", np.arange(3, dtype=np.int32))
        set_column_order(obs, ["score", "barcode"])
        write_dense(root, "X", np.arange(6, dtype=np.float32).reshape(3, 2))
        write_dense(root["layers"], "counts", np.arange(6).reshape(3, 2))
        for mapping, names, n in (("obsm", ["c1", "c2", "c3"], 3), ("varm", ["g1", "g2"], 2)):
            child = write_dataframe_header(root[mapping], "scores", names, ["value"])
            write_dense(child, "value", np.arange(n, dtype=np.float32))
        table = write_dataframe_header(root["uns"], "table", ["r1", "r2", "r3"], ["id"])
        write_string_array(table, "id", ["z", "y", "x"])
        write_string_array(root["var"], "symbol", ["Gα", "Gβ"])
        set_column_order(root["var"], ["symbol"])
        raw = root.create_group("raw")
        spec.set_encoding(raw, spec.RAW)
        raw_var = write_dataframe_header(raw, "var", ["raw1", "raw2", "raw3", "raw4"], ["symbol"])
        write_string_array(raw_var, "symbol", ["A", "B", "C", "D"])
        write_dense(raw, "X", np.arange(12, dtype=np.float32).reshape(3, 4))
        rawm = write_mapping(raw, "varm")
        scores = write_dataframe_header(rawm, "scores", ["raw1", "raw2", "raw3", "raw4"], ["value"])
        write_dense(scores, "value", np.arange(4))
    return source, reopen


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("keep,drop", [(None, False), ("original", False), (None, True)])
def test_promoting_a_column_matches_pandas_and_updates_aligned_frames(new_store, named, keep, drop):
    source, _ = _source(new_store, named=named)
    before = _read(source)
    output = source.with_name("out" + source.suffix)
    set_index(source, "obs", "barcode", output, QUIET, keep_old=keep, drop_old=drop, chunk=1)
    got = _read(output)
    expected = before.obs.copy()
    if not drop:
        expected = expected.reset_index(names=keep or expected.index.name or "index")
    expected = expected.set_index("barcode")
    # anndata reads a Zarr string-array index as pandas str, but the same
    # encoding as a data column as object. Compare the pandas operation
    # with those independent on-disk dtype conventions.
    expected.index = expected.index.astype(before.obs.index.dtype)
    if not drop:
        saved = keep or before.obs.index.name or "index"
        expected[saved] = expected[saved].astype(before.obs["barcode"].dtype)
    pd.testing.assert_frame_equal(got.obs, expected)
    aligned = before.obsm["scores"].copy()
    aligned.index = got.obs_names
    pd.testing.assert_frame_equal(got.obsm["scores"], aligned)
    pd.testing.assert_frame_equal(got.var, before.var)
    np.testing.assert_array_equal(got.X, before.X)
    np.testing.assert_array_equal(got.layers["counts"], before.layers["counts"])
    np.testing.assert_array_equal(got.raw.X, before.raw.X)
    pd.testing.assert_frame_equal(_read(source).obs, before.obs)
    with open_store(source, "r") as old, open_store(output, "r") as new:
        assert old.zarr_format == new.zarr_format


@pytest.mark.parametrize("axis", ["var", "raw/var", "uns/table"])
def test_other_axes_and_independent_frames_keep_their_positional_data(new_store, axis):
    source, _ = _source(new_store)
    before = _read(source)
    output = source.with_name("out" + source.suffix)
    column = "id" if axis == "uns/table" else "symbol"
    set_index(source, axis, column, output, QUIET)
    got = _read(output)
    original = before.uns["table"] if axis == "uns/table" else before.raw.var if axis == "raw/var" else before.var
    actual = got.uns["table"] if axis == "uns/table" else got.raw.var if axis == "raw/var" else got.var
    expected = original.reset_index().set_index(column)
    expected.index = expected.index.astype(original.index.dtype)
    expected["index"] = expected["index"].astype(original[column].dtype)
    pd.testing.assert_frame_equal(actual, expected)
    if axis != "uns/table":
        aligned = got.raw.varm["scores"] if axis == "raw/var" else got.varm["scores"]
        pd.testing.assert_index_equal(aligned.index, actual.index)
    np.testing.assert_array_equal(got.X, before.X)
    np.testing.assert_array_equal(got.raw.X, before.raw.X)
    pd.testing.assert_frame_equal(got.obs, before.obs)


@pytest.mark.parametrize("kind", ["category", "integer", "float32", "nullable-int", "nullable-string", "boolean", "fixed"])
def test_non_plain_labels_are_converted_at_their_stored_precision(new_store, kind):
    source, reopen = _source(new_store)
    with reopen() as root:
        obs = root["obs"]
        del obs["barcode"]
        if kind == "category":
            write_categorical(obs, "barcode", [2, 0, 1], ["a", "b", "c"], ordered=True)
            expected = ["c", "a", "b"]
        elif kind == "nullable-string":
            expected = ["", "007", "NA"]
            write_masked(obs, "barcode", expected, [False] * 3, spec.NULLABLE_STRING_ARRAY, na_value="NA")
        elif kind == "nullable-int":
            expected = ["1", "2", "3"]
            write_masked(obs, "barcode", np.arange(1, 4), [False] * 3, spec.NULLABLE_INTEGER)
        elif kind == "fixed":
            expected = ["aa", "b", "cc"]
            if is_zarr_group(obs):
                write_string_array(obs, "barcode", expected)
            else:
                ds = obs.create_dataset("barcode", data=np.asarray(expected, dtype="S2"))
                spec.set_encoding(ds, spec.STRING_ARRAY)
        else:
            values = np.asarray([.1, .2, .3], dtype="f4") if kind == "float32" else np.asarray([2**63, 2**63+1, 2**63+2], dtype="u8") if kind == "integer" else np.asarray([True, False, True])
            write_dense(obs, "barcode", values)
            expected = [str(v) for v in values]
    output = source.with_name("out" + source.suffix)
    set_index(source, "obs", "barcode", output, QUIET, make_unique=True, chunk=2)
    assert _read(output).obs_names.tolist() == ad.utils.make_index_unique(pd.Index(expected)).tolist()


@pytest.mark.parametrize("kind", ["float", "category", "bad-category", "nullable-int", "nullable-string"])
def test_missing_names_are_refused_before_any_copy(new_store, monkeypatch, kind):
    source, reopen = _source(new_store)
    with reopen() as root:
        obs = root["obs"]
        del obs["barcode"]
        if kind == "float":
            write_dense(obs, "barcode", [1.0, np.nan, 3.0])
        elif "category" in kind:
            write_categorical(obs, "barcode", [0, 9 if kind == "bad-category" else -1, 1], ["a", "b"])
        else:
            enc = spec.NULLABLE_INTEGER if kind == "nullable-int" else spec.NULLABLE_STRING_ARRAY
            write_masked(obs, "barcode", [1, 2, 3] if kind == "nullable-int" else ["a", "", "c"], [False, True, False], enc)
    monkeypatch.setattr(command, "copy_for_index", lambda *a: pytest.fail("copied before refusing missing names"))
    output = source.with_name("out" + source.suffix)
    with pytest.raises(ValueError, match="missing.*row 2"):
        set_index(source, "obs", "barcode", output, QUIET, make_unique=True, chunk=1)
    assert not output.exists()
    assert not list(source.parent.glob("*.adata-*"))


def test_duplicate_suffixes_match_anndata_and_preserve_original_names(new_store):
    source, reopen = _source(new_store)
    with reopen() as root:
        write_string_array(root["obs"], "barcode", ["a", "a", "a-1"], replace=True)
    output = source.with_name("out" + source.suffix)
    with pytest.raises(ValueError, match="first is 'a' at row 2"):
        set_index(source, "obs", "barcode", output, QUIET)
    assert not output.exists()
    set_index(source, "obs", "barcode", output, QUIET, make_unique=True)
    got = _read(output)
    assert got.obs_names.tolist() == ad.utils.make_index_unique(pd.Index(["a", "a", "a-1"])).tolist()
    assert got.obs["index"].tolist() == ["c1", "c2", "c3"]
    pd.testing.assert_index_equal(got.obsm["scores"].index, got.obs_names)


@pytest.mark.parametrize("kwargs,message", [
    ({"keep_old": "barcode"}, "collides"),
    ({"keep_old": "score"}, "collides"),
    ({"keep_old": "_index"}, "invalid"),
    ({"keep_old": "a/b"}, "invalid"),
    ({"keep_old": ".ZATTRS"}, "invalid"),
    ({"keep_old": "old", "drop_old": True}, "mutually exclusive"),
])
def test_name_conflicts_are_refused_before_copying(new_store, monkeypatch, kwargs, message):
    source, _ = _source(new_store)
    monkeypatch.setattr(command, "copy_for_index", lambda *a: pytest.fail("copied before refusing a clash"))
    with pytest.raises(ValueError, match=message):
        set_index(source, "obs", "barcode", source.with_name("out" + source.suffix), QUIET, **kwargs)


def test_aligned_column_clashes_are_refused_before_copying(new_store, monkeypatch):
    source, reopen = _source(new_store)
    with reopen() as root:
        write_dense(root["obsm/scores"], "barcode", [1, 2, 3])
        set_column_order(root["obsm/scores"], ["value", "barcode"])
    monkeypatch.setattr(command, "copy_for_index", lambda *a: pytest.fail("copied before refusing aligned clash"))
    with pytest.raises(ValueError, match="collides"):
        set_index(source, "obs", "barcode", source.with_name("out" + source.suffix), QUIET)


@pytest.mark.parametrize("equal", [False, True])
def test_an_aligned_frame_cannot_change_its_own_axis(new_store, equal):
    source, reopen = _source(new_store)
    with reopen() as root:
        write_string_array(root["obsm/scores"], "id", ["c1", "c2", "c3"] if equal else ["other", "c2", "c3"])
        set_column_order(root["obsm/scores"], ["value", "id"])
    output = source.with_name("out" + source.suffix)
    if not equal:
        with pytest.raises(ValueError, match="owning axis 'obs'"):
            set_index(source, "obsm/scores", "id", output, QUIET)
        assert not output.exists()
    else:
        set_index(source, "obsm/scores", "id", output, QUIET)
        got = _read(output)
        assert got.obsm["scores"].index.tolist() == got.obs_names.tolist()


def test_a_legacy_frame_is_upgraded_before_promoting_its_categorical(sample_legacy_v010_h5ad, tmp_path):
    source = sample_legacy_v010_h5ad
    output = tmp_path / "out.h5ad"
    with h5py.File(source, "r+") as handle:
        set_column_order(handle["obs"], ["cell_type", "n_counts"])
        set_column_order(handle["var"], [])
    before = ad.read_h5ad(source)
    set_index(source, "obs", "cell_type", output, QUIET, make_unique=True)
    got = ad.read_h5ad(output)
    assert got.obs_names.tolist() == ad.utils.make_index_unique(pd.Index(before.obs["cell_type"].astype(str))).tolist()
    assert got.obs["obs_names"].tolist() == before.obs_names.tolist()
    np.testing.assert_array_equal(got.X, before.X)
    with h5py.File(output) as handle:
        assert handle["obs"].attrs["encoding-version"] == "0.2.0"
        assert "__categories" not in handle["obs"]


def test_an_inplace_change_follows_a_symlink_and_leaves_it_intact(new_store):
    source, _ = _source(new_store)
    link = source.with_name("link" + source.suffix)
    link.symlink_to(source)
    result = runner.invoke(app, ["set-index", str(link), "obs", "barcode", "--inplace", "--chunk", "1"])
    assert result.exit_code == 0, _out(result)
    assert link.is_symlink()
    assert _read(source).obs_names.tolist() == ["β", "a-1", "a"]
    assert result.stdout == ""


@pytest.mark.parametrize("how", ["output-alias", "already-index", "missing-column", "invalid-path", "zero-chunk"])
def test_cli_refusals_leave_the_source_unchanged(new_store, how):
    source, _ = _source(new_store)
    before = _read(source)
    output = source.with_name("out" + source.suffix)
    args = ["set-index", str(source), "obs" if how != "invalid-path" else "obs/barcode", "_index" if how == "already-index" else "missing" if how == "missing-column" else "barcode", "-o", str(source if how == "output-alias" else output)]
    if how == "zero-chunk":
        args += ["--chunk", "0"]
    result = runner.invoke(app, args)
    assert result.exit_code != 0
    assert not output.exists()
    pd.testing.assert_frame_equal(_read(source).obs, before.obs)


@pytest.mark.parametrize("where", ["copy", "write", "close"])
def test_a_failed_change_keeps_the_source_and_previous_output(new_store, monkeypatch, where):
    source, _ = _source(new_store)
    output, _ = new_store("out")
    before = _read(output)
    def fail(*a, **kw):
        raise OSError("injected failure")
    if where == "copy":
        monkeypatch.setattr(command, "copy_for_index", fail)
    elif where == "write":
        monkeypatch.setattr(index_io, "_write_index", fail)
    else:
        from adata.storage import Store
        old = Store.close
        def bad_close(self, **kwargs):
            old(self, **kwargs)
            if "adata-tmp" in str(self.path):
                fail()
        monkeypatch.setattr(Store, "close", bad_close)
    with pytest.raises(OSError, match="injected failure"):
        set_index(source, "obs", "barcode", output, QUIET)
    pd.testing.assert_frame_equal(_read(output).obs, before.obs)
    assert _read(source).obs_names.tolist() == ["c1", "c2", "c3"]
    assert not list(source.parent.glob("*.adata-*"))


@pytest.mark.perf
def test_string_promotion_never_rewrites_the_column_or_reads_the_matrix(new_store, monkeypatch):
    source, reopen = _source(new_store)
    with reopen() as root:
        del root["obsm/scores"]
    def refuse(*a, **kw):
        pytest.fail("promoting a string column rewrote its values")
    monkeypatch.setattr(index_io, "_write_index", refuse)
    with count_io() as counts:
        set_index(source, "obs", "barcode", source.with_name("out" + source.suffix), QUIET, chunk=1)
    # The required backend copy may stream X on Zarr. No second pass is
    # needed for the metadata change; HDF5 takes its native copy.
    matrix = sum(counts.by_name.get(name, 0) for name in ("X", "/X"))
    assert matrix <= 6
    assert sum(counts.by_name.get(name, 0) for name in ("obs/barcode", "/obs/barcode")) >= 3


@pytest.mark.perf
def test_categorical_uniqueness_reads_only_a_block_of_labels(new_store, monkeypatch):
    source, reopen = _source(new_store)
    with reopen() as root:
        del root["obsm/scores"]
        del root["obs/barcode"]
        write_categorical(root["obs"], "barcode", [900, 8, 12], [str(i) for i in range(1000)])
    monkeypatch.setattr(frame_io, "TEXT_ROWS", 2)
    with count_io() as counts:
        set_index(source, "obs", "barcode", source.with_name("out" + source.suffix), QUIET, chunk=2)
    # HDF5 copy does not decode categories; Zarr's required staged copy
    # does. The set-index read itself is tested separately from that copy.
    with open_store(source, "r") as store:
        plan = index_io.plan_index(store.root, "obs", "barcode", keep_old=None, drop_old=False, portable=False)
        with count_io() as reads:
            assert len(list(index_io.index_records(store.root, plan, 2))) == 3
    label_reads = {key: value for key, value in reads.largest_elements_by_name.items() if key.endswith("barcode/categories")}
    assert label_reads and max(label_reads.values()) <= 2


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_an_interrupted_change_removes_key_scratch_and_keeps_the_source(new_store, monkeypatch, error):
    source, reopen = _source(new_store)
    with reopen() as root:
        write_string_array(root["obs"], "barcode", ["a", "a", "a-1"], replace=True)
    def interrupt(*args, **kwargs):
        raise error()
    monkeypatch.setattr(command, "apply_index", interrupt)
    with pytest.raises(error):
        set_index(source, "obs", "barcode", None, QUIET, inplace=True, make_unique=True)
    assert _read(source).obs_names.tolist() == ["c1", "c2", "c3"]
    assert not list(source.parent.glob("*.adata-*"))


def test_mudata_is_refused_before_a_local_rename_can_break_its_maps(new_store, monkeypatch):
    source, reopen = _source(new_store)
    with reopen() as root:
        write_mapping(root, "mod")
    monkeypatch.setattr(command, "copy_for_index", lambda *args: pytest.fail("MuData was copied"))
    with pytest.raises(ValueError, match="MuData"):
        set_index(source, "obs", "barcode", None, QUIET, inplace=True)


@pytest.mark.parametrize("name", ["Score", ".ZATTRS", "__categories", "x\x00y"])
def test_a_zarr_output_checks_the_complete_new_namespace(new_store, monkeypatch, name):
    source, _ = _source(new_store)
    monkeypatch.setattr(command, "copy_for_index", lambda *args: pytest.fail("copied before namespace validation"))
    with pytest.raises(ValueError, match="collides|invalid"):
        set_index(source, "obs", "barcode", source.with_name("out.zarr"), QUIET, keep_old=name)


def test_a_dropped_index_alias_is_refused_before_the_staged_zarr_copy(tmp_path, monkeypatch):
    """The old index exists during copying even when --drop-old removes it later."""
    source = tmp_path / "in.h5ad"
    obj = ad.AnnData(np.zeros((3, 2)), obs=pd.DataFrame({"barcode": list("xyz")}, index=pd.Index(list("abc"), name="BARCODE")))
    obj.write_h5ad(source)
    monkeypatch.setattr(command, "copy_for_index", lambda *args: pytest.fail("copied aliased frame members"))
    with pytest.raises(ValueError, match="Zarr copy"):
        set_index(source, "obs", "barcode", tmp_path / "out.zarr", QUIET, drop_old=True)


@pytest.mark.parametrize("kind", ["wide", "short", "group"])
def test_a_non_column_target_is_refused_before_copying(new_store, monkeypatch, kind):
    source, reopen = _source(new_store)
    with reopen() as root:
        obs = root["obs"]
        del obs["barcode"]
        if kind == "group":
            write_mapping(obs, "barcode")
        else:
            write_dense(obs, "barcode", np.zeros((3, 2)) if kind == "wide" else np.zeros(2))
    monkeypatch.setattr(command, "copy_for_index", lambda *args: pytest.fail("copied before column validation"))
    with pytest.raises(ValueError, match="column"):
        set_index(source, "obs", "barcode", None, QUIET, inplace=True)


def test_numeric_promotion_preserves_compatible_layout_and_attributes(tmp_path):
    source = tmp_path / "in.h5ad"
    obj = ad.AnnData(np.zeros((4, 2)), obs=pd.DataFrame(index=list("abcd")))
    obj.write_h5ad(source)
    with open_store(source, "r+") as store:
        ds = write_dense(store.root["obs"], "id", np.arange(4), chunks=(2,), compression="gzip", compression_opts=9, shuffle=True)
        ds.attrs["description"] = "author metadata"
        set_column_order(store.root["obs"], ["id"])
    output = tmp_path / "out.h5ad"
    set_index(source, "obs", "id", output, QUIET, chunk=1)
    with h5py.File(output) as handle:
        ds = handle["obs/id"]
        assert ds.chunks == (2,) and ds.compression == "gzip" and ds.compression_opts == 9
        assert not ds.shuffle
        assert ds.attrs["description"] == "author metadata"
    assert ad.read_h5ad(output).obs_names.tolist() == list("0123")


def test_changing_backends_keeps_values_and_aligned_names(new_store):
    source, _ = _source(new_store)
    output = source.with_name("out.h5ad" if source.suffix == ".zarr" else "out.zarr")
    before = _read(source)
    set_index(source, "obs", "barcode", output, QUIET)
    got = _read(output)
    assert got.obs_names.tolist() == ["β", "a-1", "a"]
    pd.testing.assert_index_equal(got.obsm["scores"].index, got.obs_names)
    assert got.obs["index"].tolist() == before.obs_names.tolist()
    np.testing.assert_array_equal(got.X, before.X)
    np.testing.assert_array_equal(got.raw.X, before.raw.X)


def test_a_retained_categorical_index_keeps_its_categories_and_order(new_store):
    source, reopen = _source(new_store)
    with reopen() as root:
        del root["obs/_index"]
        write_categorical(root["obs"], "_index", [2, 0, 1], ["c2", "c3", "c1", "unused"], ordered=True)
    output = source.with_name("out" + source.suffix)
    set_index(source, "obs", "barcode", output, QUIET)
    got = _read(output)
    assert got.obs["index"].tolist() == ["c1", "c2", "c3"]
    assert got.obs["index"].cat.categories.tolist() == ["c2", "c3", "c1", "unused"]
    assert got.obs["index"].cat.ordered


@pytest.mark.perf
def test_set_index_key_memory_does_not_grow_with_the_column(tmp_path, monkeypatch):
    from adata.core import keys
    from tests.perf_counters import count_allocations

    sort = keys.sorted_records
    monkeypatch.setattr(command, "sorted_records", lambda records, beside: sort(records, beside, budget=32 << 10, fan_in=4))
    peaks = []
    for n in (2000, 32000):
        source = tmp_path / f"in{n}.h5ad"
        with open_store(source, "w") as store:
            obs = write_dataframe_header(store.root, "obs", [str(i) for i in range(n)], ["id"])
            write_string_array(obs, "id", [f"cell{i}" for i in range(n)])
            write_dataframe_header(store.root, "var", ["g"], [])
            write_dense(store.root, "X", np.zeros((n, 1), dtype=np.float32))
        with count_allocations() as peak:
            set_index(source, "obs", "id", tmp_path / f"out{n}.h5ad", QUIET, chunk=64)
        peaks.append(peak[0])
    assert max(peaks) < 2 << 20, peaks
    assert peaks[1] < peaks[0] + (512 << 10), peaks
