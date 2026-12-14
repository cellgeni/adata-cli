"""CSV metadata joins against pandas and anndata, including staged failures."""

import gc
import re
import tracemalloc
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from rich.console import Console
from typer.testing import CliRunner

from adata.cli import app
from adata.commands import merge as command
from adata.elements import spec, write as ew
from adata.formats import table as table_codec
from adata.storage import Store, open_store

runner = CliRunner()
QUIET = Console(quiet=True)


def _out(result):
    return " ".join(re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", result.output).split())


def _read(path):
    return ad.read_zarr(path) if path.is_dir() else ad.read_h5ad(path)


def _source(new_store):
    path, opening = new_store("source")
    with opening() as root:
        names = {"obs": ["b", "a", "b", "x"], "var": ["b", "a", "x"]}
        for axis in ("obs", "var"):
            frame = ew.write_dataframe_header(root, axis, names[axis], ["retained"])
            ew.write_dense(frame, "retained", np.arange(len(names[axis]), dtype=np.int32))
        ew.write_dense(root, "X", np.arange(12, dtype=np.float32).reshape(4, 3), replace=True)
        ew.write_dense(root["layers"], "counts", np.arange(12, dtype=np.int64).reshape(4, 3) + 100)
        for mapping, axis in (("obsm", "obs"), ("varm", "var"), ("uns", "obs")):
            frame = ew.write_dataframe_header(root[mapping], "table", names[axis], ["retained"])
            ew.write_dense(frame, "retained", np.arange(len(names[axis]), dtype=np.int32))
        raw = ew.write_mapping(root, "raw")
        spec.set_encoding(raw, spec.RAW)
        raw_names = ["b", "a", "b", "x", "y"]
        var = ew.write_dataframe_header(raw, "var", raw_names, ["retained"])
        ew.write_dense(var, "retained", np.arange(5, dtype=np.int32))
        ew.write_dense(raw, "X", np.arange(20, dtype=np.float64).reshape(4, 5))
        varm = ew.write_mapping(raw, "varm")
        frame = ew.write_dataframe_header(varm, "table", raw_names, ["retained"])
        ew.write_dense(frame, "retained", np.arange(5, dtype=np.int32))
    return path, opening


def _frame(adata, path):
    if path == "raw/var":
        return adata.raw.var
    if path == "raw/varm/table":
        return adata.raw.varm["table"]
    if "/" in path:
        parent, name = path.split("/")
        return getattr(adata, parent)[name]
    return getattr(adata, path)


def _invoke(source, table, output, *options, frame="obs"):
    return runner.invoke(app, ["import", "dataframe", str(source), frame, str(table),
                               "-o", str(output), "--merge", "--chunk", "2", *options])


@pytest.mark.parametrize("frame", ["obs", "var", "raw/var", "obsm/table", "varm/table", "raw/varm/table", "uns/table"])
def test_left_merges_match_pandas_and_preserve_every_matrix(new_store, tmp_path, frame):
    source, _ = _source(new_store)
    original = _read(source)
    table = tmp_path / "metadata.csv"
    table.write_text("id,value,flag,note,group\na,3,True,A,g1\nb,7,False,B,g1\nunused,9,True,C,g2\n")
    output = tmp_path / ("out.zarr" if source.is_dir() else "out.h5ad")
    result = _invoke(source, table, output, frame=frame)
    assert result.exit_code == 0, _out(result)
    incoming = pd.read_csv(table, index_col=0).astype({"value": "Int64", "flag": "boolean"})
    expected = _frame(original, frame).join(incoming, how="left", sort=False)
    # Text with join gaps is a categorical of the values present, as anndata
    # writes a pandas merge; g2, only an unused table row's, is no category.
    for name in ("note", "group"):
        expected[name] = expected[name].astype("category")
    got = _read(output)
    pd.testing.assert_frame_equal(_frame(got, frame), expected)
    np.testing.assert_array_equal(got.X, original.X)
    np.testing.assert_array_equal(got.layers["counts"], original.layers["counts"])
    np.testing.assert_array_equal(got.raw.X, original.raw.X)
    assert list(got.obs_names) == list(original.obs_names)
    assert list(got.var_names) == list(original.var_names)
    assert "1 unused table rows" in _out(result)
    if source.is_dir():
        with open_store(source, "r") as src, open_store(output, "r") as dst:
            assert src.zarr_format == dst.zarr_format


@pytest.mark.parametrize("mode", ["suffix", "replace"])
def test_clashes_have_explicit_column_order_and_missing_value_rules(new_store, tmp_path, mode):
    source, _ = _source(new_store)
    original = _read(source)
    table = tmp_path / "metadata.csv"
    table.write_text("id,retained,new_value\na,100,9\nb,200,8\n")
    output = tmp_path / "out.h5ad"
    options = ["--suffix", "_meta"] if mode == "suffix" else ["--replace"]
    result = _invoke(source, table, output, *options)
    assert result.exit_code == 0, _out(result)
    incoming = pd.read_csv(table, index_col=0).astype("Int64")
    expected = original.obs.copy()
    for name in incoming:
        target = name + "_meta" if name in expected and mode == "suffix" else name
        expected[target] = incoming[name].reindex(expected.index)
    pd.testing.assert_frame_equal(_read(output).obs, expected)
    assert pd.isna(_read(output).obs.iloc[-1]["retained" if mode == "replace" else "retained_meta"])


def test_composite_keys_keep_lexemes_and_do_not_confuse_field_boundaries(new_store, tmp_path):
    source, opening = _source(new_store)
    with opening() as root:
        ew.write_string_array(root["obs"], "batch", ["007", "7", "a\x1fb", "a"])
        ew.write_string_array(root["obs"], "barcode", ["NA", "", "c", "b\x1fc"])
        ew.set_column_order(root["obs"], ["retained", "batch", "barcode"])
    table = tmp_path / "metadata.csv"
    pd.DataFrame({"sample": ["a", "007", "a\x1fb", "7"], "cell": ["b\x1fc", "NA", "c", ""],
                  "value": [4, 1, 3, 2]}).to_csv(table, index=False)
    output = tmp_path / "out.h5ad"
    result = _invoke(source, table, output, "--on", "batch,barcode", "-i", "sample,cell")
    assert result.exit_code == 0, _out(result)
    got = _read(output)
    assert got.obs["value"].tolist() == [1, 2, 3, 4]
    assert list(got.obs.columns) == ["retained", "batch", "barcode", "value"]
    assert list(got.obs_names) == ["b", "a", "b", "x"]


@pytest.mark.parametrize("kind", ["float", "categorical", "nullable", "empty"])
def test_source_keys_keep_precision_and_missing_separate_from_empty(new_store, tmp_path, kind):
    source, opening = _source(new_store)
    with opening() as root:
        if kind == "float":
            ew.write_dense(root["obs"], "key", np.array([0.1, 2.5, np.nan, 0.1], dtype=np.float32))
            text = "id,value\n0.1,1\n2.5,2\nnan,3\n0.10000000149011612,4\n"
        elif kind == "categorical":
            ew.write_categorical(root["obs"], "key", [0, 1, -1, 0], ["007", "NA"])
            text = "id,value\n007,1\nNA,2\n,3\n7,4\n"
        elif kind == "nullable":
            ew.write_masked(root["obs"], "key", ["", "NA", "hidden", ""], [False, False, True, False], spec.NULLABLE_STRING_ARRAY)
            text = "id,value\n,1\nNA,2\nhidden,3\n"
        else:
            ew.write_string_array(root["obs"], "key", ["", "NA", "unmatched", ""])
            text = "id,value\n,1\nNA,2\n"
        ew.set_column_order(root["obs"], ["retained", "key"])
    table, output = tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    table.write_text(text)
    result = _invoke(source, table, output, "--on", "key")
    assert result.exit_code == 0, _out(result)
    pd.testing.assert_series_equal(_read(output).obs["value"].reset_index(drop=True),
                                   pd.Series(pd.array([1, 2, pd.NA, 1], dtype="Int64"), name="value"))


@pytest.mark.parametrize("body", ["id,value\nnone,1\n", "id,value\n"])
def test_zero_match_left_joins_keep_the_source_and_report_missing_values(new_store, tmp_path, body):
    source, _ = _source(new_store)
    table, output = tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    table.write_text(body)
    result = _invoke(source, table, output)
    assert result.exit_code == 0, _out(result)
    got = _read(output)
    assert got.n_obs == 4 and got.obs["value"].isna().all()
    assert "No source rows matched" in _out(result)
    assert "0 matched source rows, 4 unmatched source rows" in _out(result)


@pytest.mark.parametrize("key", ["a", "unused", ""])
def test_duplicate_table_keys_are_refused_even_if_unused(new_store, tmp_path, monkeypatch, key):
    source, _ = _source(new_store)
    table, output = tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    table.write_text(f"id,value\n{key},1\n{key},2\n")
    monkeypatch.setattr(command, "copy_for_index", lambda *args: pytest.fail("copied before validating table keys"))
    result = _invoke(source, table, output)
    assert result.exit_code == 1
    assert "Duplicate table key" in _out(result) and "rows 1 and 2" in _out(result)
    assert f"key {key!r} in 'metadata.csv'" in _out(result)
    assert not output.exists() and not list(tmp_path.glob("*.adata-*"))


@pytest.mark.parametrize("options,header", [
    ([], "id,retained"), (["--replace", "--suffix", "_x"], "id,value"),
    (["--on", "missing"], "id,value"), (["--on", "retained,retained"], "id,value"),
    (["--on", "retained,"], "id,value"), (["-i", "id,id"], "id,value"),
    (["-i", "missing"], "id,value"), (["-i", "id,value"], "id,value,other"),
    (["--suffix", "_meta"], "id,retained,retained_meta"),
    ([], "id,value,value"), ([], "id,bad/name"), ([], "id,_index"),
    ([], "id"), (["--categorical", "id"], "id,value"),
    (["--how", "outer"], "id,value"),
])
def test_invalid_merge_plans_do_not_copy_the_store(new_store, tmp_path, monkeypatch, options, header):
    source, _ = _source(new_store)
    table, output = tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    fields = len(header.split(","))
    table.write_text(header + "\n" + ",".join(["a"] + ["1"] * (fields - 1)) + "\n")
    monkeypatch.setattr(command, "copy_for_index", lambda *args: pytest.fail("copied before refusing a bad merge plan"))
    result = _invoke(source, table, output, *options)
    assert result.exit_code == 1, _out(result)
    assert "Error:" in _out(result)
    assert not output.exists() and not list(tmp_path.glob("*.adata-*"))


@pytest.mark.parametrize("options", [["--on", "retained"], ["--suffix", "_x"], ["--replace"], ["--how", "left"],
                                     ["--chunk", "2"], ["-C", "4096"]])
def test_merge_options_require_the_merge_flag(new_store, tmp_path, options):
    source, _ = _source(new_store)
    table = tmp_path / "metadata.csv"
    table.write_text("id,value\na,1\n")
    result = runner.invoke(app, ["import", "dataframe", str(source), "obs", str(table), "--inplace", *options])
    assert result.exit_code == 1 and "require --merge" in _out(result)


@pytest.mark.parametrize("flags", [[], ["--no-auto-categorical"], ["--categorical", "cluster"]])
def test_merge_uses_the_existing_csv_typing_options(new_store, tmp_path, flags):
    source, _ = _source(new_store)
    table, output = tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    table.write_text("id,cluster,text\na,007,z\nb,010,z\nunused,000,a\n")
    result = _invoke(source, table, output, *flags)
    assert result.exit_code == 0, _out(result)
    got = _read(output).obs
    if "--categorical" in flags:
        assert isinstance(got.cluster.dtype, pd.CategoricalDtype)
        assert got.cluster.iloc[:3].tolist() == ["010", "007", "010"]
    else:
        assert str(got.cluster.dtype) == "Int64"
        assert got.cluster.iloc[:3].tolist() == [10, 7, 10]
    assert isinstance(got.text.dtype, pd.CategoricalDtype) == ("--no-auto-categorical" not in flags)


def test_default_dataframe_import_still_replaces_the_whole_frame(new_store, tmp_path):
    source, _ = _source(new_store)
    table, output = tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    table.write_text("id,value\nb,1\na,2\nb,3\nx,4\n")
    result = runner.invoke(app, ["import", "dataframe", str(source), "obs", str(table), "-o", str(output)])
    assert result.exit_code == 0, _out(result)
    assert list(_read(output).obs.columns) == ["value"]


def test_table_changes_between_passes_keep_an_existing_output(new_store, tmp_path, monkeypatch):
    source, _ = _source(new_store)
    table, output = tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    table.write_text("id,value\na,1\nb,2\n")
    with open_store(output, "w") as existing:
        existing.root.attrs["sentinel"] = "keep"
    original = command.feed_columns

    def changed(*args, **kwargs):
        table.write_text("id,value\na,100000\nb,2\n")
        return original(*args, **kwargs)

    monkeypatch.setattr(command, "feed_columns", changed)
    result = _invoke(source, table, output)
    assert result.exit_code == 1 and "changed while it was read" in _out(result)
    with open_store(output, "r") as existing:
        assert existing.root.attrs["sentinel"] == "keep"
    assert not list(tmp_path.glob("*.adata-*"))


@pytest.mark.parametrize("where", ["write", "close", "scratch-close", "interrupt"])
@pytest.mark.parametrize("how", ["left", "inner"])
def test_a_failed_merge_never_replaces_an_existing_output(new_store, tmp_path, monkeypatch, where, how):
    from adata.core.merge import ColumnSpool

    source, _ = _source(new_store)
    table, output = tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    table.write_text("id,value,second\na,1,9\nb,2,8\n")
    with open_store(output, "w") as existing:
        existing.root.attrs["sentinel"] = "keep"
    if where in ("close", "scratch-close"):
        original = Store.close

        def failed(store, suppress=False):
            original(store, suppress=suppress)
            marker = ".adata-tmp" if where == "close" else ".adata-scratch-"
            if marker in store.path.name and not suppress:
                raise OSError("injected close failure")

        monkeypatch.setattr(Store, "close", failed)
    else:
        original = ColumnSpool.write
        calls = 0

        def failed(spool, *args, **kwargs):
            nonlocal calls
            calls += 1
            result = original(spool, *args, **kwargs)
            if calls == 1:
                if where == "interrupt":
                    raise KeyboardInterrupt
                raise OSError("injected write failure")
            return result

        monkeypatch.setattr(ColumnSpool, "write", failed)
    result = _invoke(source, table, output, "--how", how)
    assert result.exit_code != 0
    with open_store(output, "r") as existing:
        assert existing.root.attrs["sentinel"] == "keep"
    assert not list(tmp_path.glob("*.adata-*"))


@pytest.mark.parametrize("how", ["left", "inner"])
def test_inplace_merge_preserves_a_source_symlink(new_store, tmp_path, how):
    source, _ = _source(new_store)
    link = tmp_path / ("link.zarr" if source.is_dir() else "link.h5ad")
    link.symlink_to(source, target_is_directory=source.is_dir())
    table = tmp_path / "metadata.csv"
    table.write_text("id,value\na,1\nb,2\n")
    result = runner.invoke(app, ["import", "dataframe", str(link), "obs", str(table), "--merge", "--inplace", "--how", how])
    assert result.exit_code == 0, _out(result)
    assert link.is_symlink() and "value" in _read(source).obs


def test_an_output_alias_is_refused_before_opening_the_source(new_store, tmp_path, monkeypatch):
    source, _ = _source(new_store)
    table = tmp_path / "metadata.csv"
    table.write_text("id,value\na,1\n")
    alias = tmp_path / ("alias.zarr" if source.is_dir() else "alias.h5ad")
    alias.symlink_to(source, target_is_directory=source.is_dir())
    monkeypatch.setattr(command, "open_store", lambda *a, **k: pytest.fail("opened before checking the output"))
    result = _invoke(source, table, alias)
    assert result.exit_code == 1


@pytest.mark.parametrize("columns", [["Name"], ["Name", "name"]])
def test_zarr_aliases_are_refused_before_the_copy(tmp_path, monkeypatch, columns):
    source, table, output = tmp_path / "in.h5ad", tmp_path / "metadata.csv", tmp_path / "out.zarr"
    with open_store(source, "w") as store:
        obs = ew.write_dataframe_header(store.root, "obs", ["a"], columns)
        for name in columns:
            ew.write_dense(obs, name, np.array([1]))
    table.write_text("id,name\na,2\n")
    monkeypatch.setattr(command, "copy_for_index", lambda *args: pytest.fail("copied before a Zarr alias refusal"))
    result = _invoke(source, table, output, "--replace")
    assert result.exit_code == 1 and not output.exists()


@pytest.mark.parametrize("frame", ["obs", "mod/rna/obs"])
def test_left_merge_preserves_mudata_maps_and_modality_matrices(tmp_path, frame):
    from tests.conftest import write_h5mu

    source, table, output = tmp_path / "in.h5mu", tmp_path / "metadata.csv", tmp_path / "out.h5mu"
    write_h5mu(source, n_cells=8)
    table.write_text("id,annotation\nc0,7\nc7,9\n")
    with open_store(source, "r") as old:
        before = ad.io.read_elem(old.root[frame])
        maps = ad.io.read_elem(old.root["obsmap"])
        matrix = ad.io.read_elem(old.root["mod/rna/X"])
    result = _invoke(source, table, output, frame=frame)
    assert result.exit_code == 0, _out(result)
    with open_store(output, "r") as new:
        got = ad.io.read_elem(new.root[frame])
        pd.testing.assert_frame_equal(got[list(before)], before)
        assert got.annotation.isna().sum() == 6
        assert got.annotation.iloc[[0, 7]].tolist() == [7, 9]
        for name, values in maps.items():
            np.testing.assert_array_equal(ad.io.read_elem(new.root["obsmap"][name]), values)
        assert (ad.io.read_elem(new.root["mod/rna/X"]) != matrix).nnz == 0


@pytest.mark.parametrize("fmt", [None, 3])
@pytest.mark.parametrize("how", ["left", "inner"])
def test_merging_a_legacy_frame_preserves_its_original_columns(sample_legacy_v010_h5ad, tmp_path, fmt, how):
    source = sample_legacy_v010_h5ad
    with h5py.File(source, "r+") as handle:
        ew.set_column_order(handle["obs"], ["cell_type", "n_counts"])
        ew.set_column_order(handle["var"], [])
    before = _read(source)
    table = tmp_path / "metadata.csv"
    pd.DataFrame({"id": before.obs_names[:2], "annotation": [7, 9]}).to_csv(table, index=False)
    output = tmp_path / ("out.h5ad" if fmt is None else "out.zarr")
    result = _invoke(source, table, output, "--how", how)
    assert result.exit_code == 0, _out(result)
    got = _read(output)
    if how == "inner":
        before = before[:2].copy()
    for name in before.obs:
        pd.testing.assert_series_equal(got.obs[name], before.obs[name], check_dtype=False,
                                       check_index_type=False, check_categorical=False)
        if isinstance(before.obs[name].dtype, pd.CategoricalDtype):
            assert got.obs[name].cat.categories.tolist() == before.obs[name].cat.categories.tolist()
            assert got.obs[name].cat.ordered == before.obs[name].cat.ordered
    assert got.obs.annotation.iloc[:2].tolist() == [7, 9]


def test_no_space_check_is_honoured_by_both_merge_preflights(new_store, tmp_path, monkeypatch):
    source, _ = _source(new_store)
    table, output = tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    table.write_text("id,value\na,1\nb,2\n")
    checks = []
    monkeypatch.setattr(command, "check_free_space", lambda *a, **k: checks.append(k["check"]))
    result = _invoke(source, table, output, "--no-space-check")
    assert result.exit_code == 0, _out(result)
    assert checks == [False, False]


def _space_case(tmp_path, n=3000, extra=1000):
    """A merge of every kind of column, with unmatched and unused rows."""
    source, table, output = tmp_path / "in.h5ad", tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    names = [f"cell{i:06d}" for i in range(n)]
    with open_store(source, "w") as store:
        ew.write_dataframe_header(store.root, "obs", names, [])
        ew.write_dataframe_header(store.root, "var", [f"g{j}" for j in range(4)], [])
        ew.write_dense(store.root, "X", np.ones((n, 4), np.float32), replace=True)
    keys = names[: n - n // 10] + [f"unused{i}" for i in range(extra)]
    with table.open("w") as handle:
        handle.write("id,count,score,flag,label,group,note\n")
        for i, key in enumerate(keys):
            handle.write(f"{key},{i},{i / 7:.6f},{i % 2 == 0},label{i},g{i % 5},{'x' * 30}\n")
    return source, table, output


def test_the_space_estimate_is_close_to_what_a_merge_writes(tmp_path, monkeypatch):
    """The second check charged every column's reorder at once, at 96 bytes
    a column a row, and twice the source: 13 times the disk a merge used,
    so merges that fitted were refused."""
    from adata.core import merge as writer
    from adata.util.staging import disk_size

    source, table, output = _space_case(tmp_path)
    estimates, base, samples = [], [], []

    def used():
        return sum(path.stat().st_size for path in tmp_path.iterdir()
                   if path.name.startswith("out.") and not path.name.endswith("lock"))

    def spy(target, needed, check=True):
        estimates.append(needed() if callable(needed) else needed)
        base.append(used())

    def sampled(original):
        def call(*args, **kwargs):
            samples.append(used())
            return original(*args, **kwargs)
        return call

    monkeypatch.setattr(command, "check_free_space", spy)
    # A column's reorder is on disk while it fills, beside the output so far.
    monkeypatch.setattr(writer.ColumnSpool, "_fill", sampled(writer.ColumnSpool._fill))
    monkeypatch.setattr(command, "set_column_order", sampled(command.set_column_order))
    command.merge_dataframe(source, "obs", table, output, False, QUIET)
    assert estimates[0] == disk_size(source) + disk_size(table)
    # What the merge added once the mapping was made, its output included.
    measured = max(max(samples) - base[1], output.stat().st_size)
    assert measured <= estimates[1] <= 3 * measured


def test_a_merge_that_fits_the_disk_is_not_refused(tmp_path, monkeypatch):
    import shutil
    from collections import namedtuple

    source, table, output = _space_case(tmp_path)
    command.merge_dataframe(source, "obs", table, tmp_path / "probe.h5ad", False, QUIET)
    # The probe's output plus its scratch is under twice the output's size
    # (`test_the_space_estimate_is_close_to_what_a_merge_writes`).
    room = 2 * (tmp_path / "probe.h5ad").stat().st_size + 2 * (1 << 20)
    usage = namedtuple("usage", "total used free")
    for free, refused in ((room, False), (room // 8, True)):
        monkeypatch.setattr(shutil, "disk_usage", lambda path, free=free: usage(1 << 40, 0, free))
        target = output.with_name(f"out{free}.h5ad")
        result = _invoke(source, table, target)
        assert (result.exit_code == 1) == refused, _out(result)
        assert target.exists() != refused
        assert ("Not enough free space" in _out(result)) == refused
        assert not list(tmp_path.glob("*.adata-*"))


def test_categories_only_unused_table_rows_have_are_dropped_as_anndata_writes_a_pandas_merge(new_store, tmp_path):
    """Categories came from every table row, so a category only an unused
    row had was kept, where anndata writing a pandas merge has none."""
    source, _ = _source(new_store)
    original = _read(source)
    table, output = tmp_path / "metadata.csv", tmp_path / ("out.zarr" if source.is_dir() else "out.h5ad")
    table.write_text("id,group,code\na,g1,1\nb,g1,1\nunused,g2,2\nother,g3,3\n")
    result = _invoke(source, table, output, "--categorical", "code")
    assert result.exit_code == 0, _out(result)
    merged = original.obs.join(pd.read_csv(table, index_col=0, dtype={"code": str}), how="left", sort=False)
    ad.AnnData(obs=merged).write_h5ad(tmp_path / "oracle.h5ad")
    expected = ad.read_h5ad(tmp_path / "oracle.h5ad").obs
    got = _read(output).obs
    pd.testing.assert_frame_equal(got[["group", "code"]], expected[["group", "code"]])
    assert got.group.cat.categories.tolist() == ["g1"] and got.code.cat.categories.tolist() == ["1"]


def test_long_source_keys_narrow_the_key_block_at_the_default_chunk(tmp_path):
    """Keys of some 500 characters or more were refused unless --chunk was
    lowered: a key block of 4,096 rows passed the text allowance."""
    source, table, output = tmp_path / "in.h5ad", tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    names = ["K" * 700 + str(i) for i in range(5000)]
    with open_store(source, "w") as store:
        ew.write_dataframe_header(store.root, "obs", names, [])
        ew.write_dataframe_header(store.root, "var", ["g"], [])
    table.write_text("id,value\n" + "".join(f"{name},{i}\n" for i, name in enumerate(names[::-1])))
    result = runner.invoke(app, ["import", "dataframe", str(source), "obs", str(table), "-o", str(output), "--merge"])
    assert result.exit_code == 0, _out(result)
    assert _read(output).obs["value"].tolist() == list(range(4999, -1, -1))


def test_a_duplicate_composite_key_is_named_by_its_fields(tmp_path):
    source, table, output = tmp_path / "in.h5ad", tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    with open_store(source, "w") as store:
        obs = ew.write_dataframe_header(store.root, "obs", ["a", "b"], ["sample"])
        ew.write_string_array(obs, "sample", ["s1", "s1"])
    table.write_text("sample,cell,value\ns1,a,1\ns2,a,2\ns1,a,3\n")
    result = _invoke(source, table, output, "--on", "sample,_index", "-i", "sample,cell")
    assert result.exit_code == 1
    assert "Duplicate table key ('s1', 'a') in 'metadata.csv' at data rows 1 and 3" in _out(result)
    assert not output.exists()


@pytest.mark.parametrize("name", ["cell,id", "id "])
def test_a_key_column_named_with_a_comma_or_spaces_is_one_column(tmp_path, name):
    """`-i` and `--on` were split on commas and stripped, so a column named
    "cell,id" or "id " could not be a key."""
    source, table, output = tmp_path / "in.h5ad", tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    with open_store(source, "w") as store:
        obs = ew.write_dataframe_header(store.root, "obs", ["r0", "r1", "r2"], [name])
        ew.write_string_array(obs, name, ["b", "a", "z"])
    pd.DataFrame({name: ["a", "b"], "value": [1, 2]}).to_csv(table, index=False)
    result = _invoke(source, table, output, "--on", name, "-i", name)
    assert result.exit_code == 0, _out(result)
    assert _read(output).obs["value"].tolist() == [2, 1, pd.NA]


@pytest.mark.parametrize("side", ["table", "source"])
def test_a_key_list_that_names_nothing_explains_names_with_commas_or_spaces(tmp_path, side):
    source, table, output = tmp_path / "in.h5ad", tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    with open_store(source, "w") as store:
        obs = ew.write_dataframe_header(store.root, "obs", ["a"], ["id "])
        ew.write_string_array(obs, "id ", ["a"])
    table.write_text('"id ",value\na,1\n')
    option = ["-i", "id"] if side == "table" else ["--on", "id", "-i", "id "]
    result = _invoke(source, table, output, *option)
    assert result.exit_code == 1
    assert "must be given whole" in _out(result) and "'id '" in _out(result)
    assert not output.exists()


@pytest.mark.parametrize("refuse", [False, True])
def test_every_column_is_checked_before_the_output_is_opened(tmp_path, monkeypatch, refuse):
    from adata.core.merge import ColumnSpool

    source, table, output = tmp_path / "in.h5ad", tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    with open_store(source, "w") as store:
        ew.write_dataframe_header(store.root, "obs", ["a", "b", "c"], [])
        ew.write_dataframe_header(store.root, "var", ["g"], [])
    table.write_text("id,one,two,three\na,1,x,1.5\nb,2,y,2.5\n")
    events = []
    check, copy = ColumnSpool.check, command.copy_for_index

    def checked(spool, name, counts, **kwargs):
        events.append(("check", name, kwargs["backend"], kwargs["zarr_format"]))
        if refuse and name == "two":
            raise ValueError("refused by check")
        return check(spool, name, counts, **kwargs)

    monkeypatch.setattr(ColumnSpool, "check", checked)
    monkeypatch.setattr(command, "copy_for_index", lambda *args: (events.append("copy"), copy(*args)))
    result = _invoke(source, table, output)
    if refuse:
        assert result.exit_code == 1 and "refused by check" in _out(result)
        assert "copy" not in events and not output.exists()
        assert not list(tmp_path.glob("*.adata-*"))
    else:
        assert result.exit_code == 0, _out(result)
        first = [event[1] for event in events[:3]]
        assert first == ["one", "two", "three"] and events[3] == "copy"
        assert all(event[2:] == ("hdf5", None) for event in events[:3])


@pytest.mark.parametrize("fmt", [None, 2, 3])
def test_the_check_is_given_the_outputs_own_zarr_format(tmp_path, monkeypatch, fmt):
    from adata.core.merge import ColumnSpool

    source = tmp_path / ("in.h5ad" if fmt is None else "in.zarr")
    table, output = tmp_path / "metadata.csv", tmp_path / "out.zarr"
    with open_store(source, "w", zarr_format=fmt) as store:
        ew.write_dataframe_header(store.root, "obs", ["a", "b"], [])
        ew.write_dataframe_header(store.root, "var", ["g"], [])
    table.write_text("id,value\na,1.5\n")
    formats, check = [], ColumnSpool.check

    def checked(spool, name, counts, **kwargs):
        formats.append((kwargs["backend"], kwargs["zarr_format"]))
        return check(spool, name, counts, **kwargs)

    monkeypatch.setattr(ColumnSpool, "check", checked)
    result = _invoke(source, table, output)
    assert result.exit_code == 0, _out(result)
    with open_store(output, "r") as written:
        actual = written.zarr_format
    # The command's own check, and the writer's again as it writes.
    assert set(formats) == {("zarr", actual)} and actual == (fmt or 3)


@pytest.mark.parametrize("bad", ["category", "unsigned-category", "mask", "utf8"])
def test_malformed_source_keys_are_refused_before_copying(tmp_path, monkeypatch, bad):
    """Unsigned categorical codes must not wrap to the missing-value code."""
    source, table, output = tmp_path / "in.h5ad", tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    with open_store(source, "w") as store:
        obs = ew.write_dataframe_header(store.root, "obs", ["a"], ["key"])
        if bad == "category":
            ew.write_categorical(obs, "key", [3], ["a"])
        elif bad == "unsigned-category":
            # Cast before validation used to turn uint64 max into -1,
            # silently accepting corrupt categorical codes as missing.
            group = obs.create_group("key")
            spec.set_encoding(group, spec.CATEGORICAL)
            ew.write_dense(group, "codes", np.array([2**64 - 1], dtype=np.uint64))
            ew.write_string_array(group, "categories", ["a"])
        elif bad == "mask":
            group = obs.create_group("key")
            spec.set_encoding(group, spec.NULLABLE_INTEGER)
            ew.write_dense(group, "values", np.array([1]))
            ew.write_dense(group, "mask", np.array([2], dtype=np.int32))
        else:
            obs.create_dataset("key", data=np.array([b"\xff"], dtype="S1"))
    table.write_text("id,value\na,1\n")
    monkeypatch.setattr(command, "copy_for_index", lambda *args: pytest.fail("copied before validating source keys"))
    result = _invoke(source, table, output, "--on", "key")
    assert result.exit_code == 1 and not output.exists()
    if bad in ("category", "unsigned-category"):
        assert "invalid categorical code" in _out(result)


@pytest.mark.perf
@pytest.mark.parametrize("columns", [1, 6])
def test_the_mapping_is_validated_and_sorted_once_whatever_the_column_count(tmp_path, monkeypatch, columns):
    """Each column's write validated the mapping and sorted it by table row
    again, about two fifths of a column's time."""
    from adata.core import merge as writer

    source, table, output = tmp_path / "in.h5ad", tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    with open_store(source, "w") as store:
        ew.write_dataframe_header(store.root, "obs", [f"c{i % 50}" for i in range(200)], [])
        ew.write_dataframe_header(store.root, "var", ["g"], [])
    names = [f"v{j}" for j in range(columns)]
    table.write_text("id," + ",".join(names) + "\n" + "".join(
        f"c{i}," + ",".join(str(i + j) for j in range(columns)) + "\n" for i in range(40)))
    validated, ordered = [], []
    validate, order = writer.validate_mapping, writer.join_order

    def counted(mapping, *args, **kwargs):
        ordered.append(1)
        return order(mapping, *args, **kwargs)

    monkeypatch.setattr(writer, "validate_mapping", lambda mapping: (validated.append(1), validate(mapping))[1])
    monkeypatch.setattr(writer, "join_order", counted)
    monkeypatch.setattr(command, "join_order", counted)
    command.merge_dataframe(source, "obs", table, output, False, QUIET)
    assert len(validated) == 1 and len(ordered) == 1
    assert list(_read(output).obs.columns) == names


@pytest.mark.perf
@pytest.mark.parametrize("grow", ["source", "unused-table"])
def test_whole_merge_memory_is_bounded_when_either_input_grows(tmp_path, monkeypatch, grow):
    from adata.formats import merge as csv_merge

    monkeypatch.setattr(command, "SORT_BYTES", 32768)
    monkeypatch.setattr(command, "COLUMN_BYTES", 32768)
    monkeypatch.setattr(csv_merge, "TABLE_BLOCK_BYTES", 4096)

    def measured(n):
        source, table, output = tmp_path / f"in{n}.h5ad", tmp_path / f"table{n}.csv", tmp_path / f"out{n}.h5ad"
        rows = n if grow == "source" else 4
        table_rows = 97 if grow == "source" else n
        with open_store(source, "w") as store:
            ew.write_dataframe_header(store.root, "obs", [f"k{i % 97}" for i in range(rows)], [])
            ew.write_dataframe_header(store.root, "var", ["g"], [])
            store.root.create_dataset("X", shape=(rows, 1), dtype=np.float32)
        with table.open("w") as handle:
            handle.write("id,value\n")
            for i in range(table_rows):
                handle.write(f"k{i},1\n")
        gc.collect()
        tracemalloc.start()
        try:
            command.merge_dataframe(source, "obs", table, output, False, QUIET, chunk=32)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        with open_store(output, "r") as result:
            assert result.root["obs/value"].shape == (rows,)
        return peak

    small, large = measured(1024), measured(65536)
    assert large < 2_000_000
    assert large < small + 256000


@pytest.mark.perf
def test_a_merge_reads_the_csv_exactly_twice(new_store, tmp_path, monkeypatch):
    source, _ = _source(new_store)
    table, output = tmp_path / "metadata.csv", tmp_path / "out.h5ad"
    table.write_text("id,value\na,1\nb,2\n")
    original, passes = table_codec._rows, []

    def counted(path, *args, **kwargs):
        passes.append(Path(path))
        yield from original(path, *args, **kwargs)

    monkeypatch.setattr(table_codec, "_rows", counted)
    result = _invoke(source, table, output)
    assert result.exit_code == 0, _out(result)
    assert passes == [table, table]
