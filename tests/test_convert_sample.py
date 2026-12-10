"""Sample identity at ingest, against anndata's concat and axis setters."""

import re

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from rich.console import Console
from scipy import sparse
from typer.testing import CliRunner

from adata.cli import app
from adata.commands.convert import convert_store
from adata.conversion import Options
from adata.core import frame
from adata.elements import spec
from adata.elements.write import write_categorical, write_dense, write_string_array
from adata.storage import is_zarr_group, open_store
from tests.conftest import (
    write_10x_h5, write_10x_mtx, write_cellbender_h5, write_cistopic_pickle,
    write_h5mu, write_hdf5_matrix, write_loom, write_parse_run, write_scope_loom,
    write_text_matrix, write_visium_outs, write_xenium_bundle,
)

runner = CliRunner()
QUIET = Console(quiet=True)


def _out(result):
    return " ".join(re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", result.output).split())


def _read(path):
    return ad.read_zarr(path) if path.suffix == ".zarr" else ad.read_h5ad(path)


def _dense(values):
    return values.toarray() if sparse.issparse(values) else values


def _source(tmp_path, family):
    counts = np.arange(40, dtype="i4").reshape(10, 4)
    kw = dict(barcodes=[f"cell{i}" for i in range(10)], ids=list("abcd"), names=list("ABCD"))
    if family == "10x-h5":
        return write_10x_h5(tmp_path / "in.h5", counts, **kw), {}
    if family == "10x-mtx":
        return write_10x_mtx(tmp_path / "mex", counts, **kw), {}
    if family == "cellbender":
        return write_cellbender_h5(tmp_path / "in.h5", counts, **kw).path, {}
    if family == "loom":
        return write_loom(tmp_path / "in.loom").path, {}
    if family == "scope":
        return write_scope_loom(tmp_path / "in.loom").path, {}
    if family == "hdf5":
        return write_hdf5_matrix(tmp_path / "plain.h5").path, {"dataset_key": "data/matrix"}
    if family == "text":
        return write_text_matrix(tmp_path / "in.csv").path, {}
    if family == "parse":
        return write_parse_run(tmp_path / "run").root, {"all_samples": True}
    if family == "visium":
        return write_visium_outs(tmp_path / "run", analysis=True).outs, {}
    if family == "xenium":
        return write_xenium_bundle(tmp_path / "run").bundle, {}
    if family == "cistopic":
        return write_cistopic_pickle(tmp_path / "in.pkl").path, {}
    if family == "mudata":
        return write_h5mu(tmp_path / "in.h5mu").path, {}
    path = tmp_path / "in.h5ad"
    obj = ad.AnnData(counts, obs=pd.DataFrame({"batch": pd.Categorical(["a", "b"] * 5)},
                                           index=pd.Index(kw["barcodes"], name="barcode")))
    obj.obsm["scores"] = pd.DataFrame({"score": np.arange(10)}, index=obj.obs_names)
    obj.write_h5ad(path)
    return path, {}


@pytest.mark.parametrize("family", ["h5ad", "10x-h5", "10x-mtx", "cellbender", "loom", "scope",
                                    "hdf5", "text", "parse", "visium", "xenium", "cistopic", "mudata"])
@pytest.mark.parametrize("zarr_format", [None, 2, 3], ids=["h5ad", "zarr2", "zarr3"])
def test_every_import_can_attach_sample_identity_without_changing_existing_values(tmp_path, family, zarr_format):
    source, options = _source(tmp_path, family)
    suffix = ".h5ad" if zarr_format is None else ".zarr"
    options["zarr_format"] = zarr_format
    src = "hdf5" if family == "hdf5" else None
    baseline = convert_store(source, tmp_path / ("base" + suffix), QUIET,
                             src_format=src, options=Options(**options))
    results = convert_store(source, tmp_path / ("sample" + suffix), QUIET,
                            src_format=src, options=Options(**options, key="sα", index_unique="::",
                                                          label="ingest_sample", keep_obs_names="original_barcode"))
    assert len(results) == len(baseline)
    for path, original in zip(results, baseline):
        reference, got = _read(original), _read(path)
        expected = ad.concat([reference], keys=["sα"], index_unique="::", label="ingest_sample").obs
        pd.testing.assert_frame_equal(got.obs.drop(columns="original_barcode"), expected)
        assert got.obs["original_barcode"].tolist() == reference.obs_names.tolist()
        np.testing.assert_array_equal(_dense(got.X), _dense(reference.X))
        pd.testing.assert_frame_equal(got.var, reference.var)
        assert list(got.obs["ingest_sample"].cat.categories) == ["sα"]
        assert not got.obs["ingest_sample"].cat.ordered
        for key in reference.obsm:
            if isinstance(reference.obsm[key], pd.DataFrame):
                expected_frame = reference.obsm[key].copy()
                expected_frame.index = got.obs_names
                pd.testing.assert_frame_equal(got.obsm[key], expected_frame)


@pytest.mark.parametrize("extra,message", [
    (["--index-unique", "_"], "require --key"),
    (["--label", "sample"], "require --key"),
    (["--key", "a"], "needs --index-unique or --label"),
    (["--keep-obs-names", "barcode"], "collides"),
    (["--keep-obs-names", "_index"], "cannot name"),
    (["--keep-obs-names", "a/b"], "cannot name"),
    (["--key", "a", "--label", "batch"], "collides"),
    (["--key", "a", "--label", "saved", "--keep-obs-names", "saved"], "collides"),
])
def test_bad_sample_options_are_refused_before_the_converter_writes(tmp_path, monkeypatch, extra, message):
    source, _ = _source(tmp_path, "h5ad")
    output = tmp_path / "out.h5ad"
    from adata.conversion.anndata_copy import AnnDataCopy

    def forbidden(*args):
        pytest.fail("writer ran before sample option validation")

    monkeypatch.setattr(AnnDataCopy, "write", forbidden)
    result = runner.invoke(app, ["convert", str(source), "-o", str(output), *extra])
    assert result.exit_code == 1
    assert message in _out(result)
    assert not output.exists()


def test_zarr_column_aliases_are_refused_before_writing(tmp_path):
    source, _ = _source(tmp_path, "h5ad")
    result = runner.invoke(app, ["convert", str(source), "-o", str(tmp_path / "out.zarr"),
                                 "--keep-obs-names", "BATCH"])
    assert result.exit_code == 1 and "collides" in _out(result)
    assert not (tmp_path / "out.zarr").exists()


def test_plain_hdf5_selects_the_dataset_and_sample_with_separate_keys(tmp_path):
    source, _ = _source(tmp_path, "hdf5")
    output = tmp_path / "out.h5ad"
    result = runner.invoke(app, ["convert", str(source), "--from", "hdf5", "--dataset-key", "data/matrix",
                                 "-o", str(output), "--key", "s1", "--index-unique", "",
                                 "--label", "sample"])
    assert result.exit_code == 0, _out(result)
    assert all(name.endswith("s1") for name in _read(output).obs_names)


def test_preserving_names_alone_keeps_the_original_index(tmp_path):
    source, _ = _source(tmp_path, "h5ad")
    output = tmp_path / "out.h5ad"
    result = runner.invoke(app, ["convert", str(source), "-o", str(output), "--keep-obs-names", "saved"])
    assert result.exit_code == 0, _out(result)
    got = _read(output)
    assert got.obs["saved"].tolist() == got.obs_names.tolist()


@pytest.mark.parametrize("flag", ["--key", "--dataset-key"])
def test_legacy_and_explicit_hdf5_dataset_keys_keep_the_same_matrix(tmp_path, flag):
    source = write_hdf5_matrix(tmp_path / "plain.hdf5")
    output = tmp_path / "out.h5ad"
    result = runner.invoke(app, ["convert", str(source.path), "-o", str(output),
                                 flag, source.key, "--keep-obs-names", "barcode"])
    assert result.exit_code == 0, _out(result)
    got = _read(output)
    with h5py.File(source.path) as handle:
        np.testing.assert_array_equal(_dense(got.X), handle[source.key][...])
    assert got.obs["barcode"].tolist() == got.obs_names.tolist()
    assert ("deprecated until 1.0.0" in _out(result)) == (flag == "--key")
    if flag == "--key":
        assert "use --dataset-key instead" in _out(result)


def test_a_sample_key_never_doubles_as_the_hdf5_dataset_selector(tmp_path):
    source = write_hdf5_matrix(tmp_path / "plain.hdf5")
    output = tmp_path / "out.h5ad"
    result = runner.invoke(app, ["convert", str(source.path), "-o", str(output),
                                 "--key", source.key, "--label", "sample"])
    assert result.exit_code == 1
    assert "name the dataset that becomes X with --dataset-key" in _out(result)
    assert not output.exists()


def test_explicit_hdf5_selection_does_not_hide_a_sample_key_without_an_operation(tmp_path):
    source = write_hdf5_matrix(tmp_path / "plain.hdf5")
    output = tmp_path / "out.h5ad"
    result = runner.invoke(app, ["convert", str(source.path), "-o", str(output),
                                 "--dataset-key", source.key, "--key", "s1"])
    assert result.exit_code == 1
    assert "--key needs --index-unique or --label" in _out(result)
    assert not output.exists()


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_a_same_format_copy_keeps_the_zarr_version_and_source_names(tmp_path, zarr_format):
    original, _ = _source(tmp_path, "h5ad")
    source, output = tmp_path / "in.zarr", tmp_path / "out.zarr"
    convert_store(original, source, QUIET, options=Options(zarr_format=zarr_format))
    before = _read(source).obs_names.tolist()
    convert_store(source, output, QUIET, options=Options(key="s", index_unique="_"))
    with open_store(output, "r") as store:
        assert store.zarr_format == zarr_format
    assert _read(source).obs_names.tolist() == before
    assert _read(output).obs_names.tolist() == [name + "_s" for name in before]


def test_a_label_alone_preserves_indexes_and_aligned_frames(tmp_path):
    source, _ = _source(tmp_path, "h5ad")
    output = tmp_path / "out.h5ad"
    convert_store(source, output, QUIET, options=Options(key="s", label="sample"))
    original, got = _read(source), _read(output)
    pd.testing.assert_index_equal(got.obs_names, original.obs_names)
    pd.testing.assert_frame_equal(got.obsm["scores"], original.obsm["scores"])


def test_sample_options_require_an_anndata_output(tmp_path):
    source, _ = _source(tmp_path, "h5ad")
    output = tmp_path / "out.loom"
    result = runner.invoke(app, ["convert", str(source), "-o", str(output), "--key", "s", "--label", "sample"])
    assert result.exit_code == 1
    assert "AnnData output" in _out(result)
    assert not output.exists()


@pytest.mark.parametrize("family", ["cellbender", "loom", "scope", "parse", "visium", "xenium", "cistopic", "mudata"])
def test_imported_columns_are_checked_before_any_output_is_created(tmp_path, monkeypatch, family):
    from adata.commands import convert

    source, options = _source(tmp_path, family)
    originals = convert_store(source, tmp_path / "base.h5ad", QUIET, options=Options(**options))
    clash = _read(originals[-1]).obs.columns[0]

    def forbidden(*args):
        pytest.fail("staging entered before schema validation")

    monkeypatch.setattr(convert, "staged_outputs", forbidden)
    with pytest.raises(ValueError, match="collides"):
        convert_store(source, tmp_path / "out.h5ad", QUIET,
                      options=Options(**options, key="s", label=str(clash)))


def test_names_repeated_within_a_sample_remain_repeated(tmp_path):
    source = tmp_path / "in.h5ad"
    obj = ad.AnnData(np.ones((3, 2)), obs=pd.DataFrame(index=["a", "a", "b"]))
    obj.write_h5ad(source)
    output = tmp_path / "out.h5ad"
    convert_store(source, output, QUIET, options=Options(key="s", index_unique="_"))
    assert _read(output).obs_names.tolist() == ["a_s", "a_s", "b_s"]


@pytest.mark.parametrize("kind", ["fixed", "categorical", "number"])
def test_indexes_that_cannot_be_suffixed_in_place_become_strings(new_store, kind):
    path, reopen = new_store()
    with reopen() as root:
        obs = root["obs"]
        for key in list(obs.keys()):
            del obs[key]
        obs.attrs["_index"] = "_index"
        if kind == "categorical":
            write_categorical(obs, "_index", [0, 1, 0], ["a", "b"])
            expected = ["a", "b", "a"]
        elif kind == "number":
            write_dense(obs, "_index", np.arange(3))
            expected = ["0", "1", "2"]
        else:
            # HDF5 can carry an old fixed-width index; Zarr's public writer
            # normalises strings, exercising both replacement paths.
            if is_zarr_group(obs):
                write_string_array(obs, "_index", ["a", "b", "c"])
            else:
                obs.create_dataset("_index", data=np.array([b"a", b"b", b"c"], dtype="S1"))
            spec.set_encoding(obs["_index"], spec.STRING_ARRAY)
            expected = ["a", "b", "c"]
        frame.sample_identity(root, key="sample", delimiter="_", label=None, keep=None)
        from adata.elements.read import read_str_all
        assert read_str_all(obs["_index"]) == [name + "_sample" for name in expected]


def test_a_failed_transform_keeps_every_old_output(tmp_path, monkeypatch):
    source, _ = _source(tmp_path, "h5ad")
    output = tmp_path / "out.h5ad"
    ad.AnnData(np.zeros((2, 2))).write_h5ad(output)
    before = output.read_bytes()

    def fail(*args, **kwargs):
        raise ValueError("failed names")

    monkeypatch.setattr(frame, "_write_names", fail)
    with pytest.raises(ValueError, match="failed names"):
        convert_store(source, output, QUIET, options=Options(overwrite=True, key="s", index_unique="_"))
    assert output.read_bytes() == before
    assert not list(tmp_path.glob("*.adata-tmp.*"))


@pytest.mark.perf
def test_sample_identity_does_not_read_the_matrix_again(tmp_path, monkeypatch):
    source, _ = _source(tmp_path, "h5ad")
    from tests.perf_counters import count_io

    with count_io() as baseline:
        convert_store(source, tmp_path / "base.h5ad", QUIET)
    with count_io() as transformed:
        convert_store(source, tmp_path / "sample.h5ad", QUIET,
                      options=Options(key="s", index_unique="_", label="sample", keep_obs_names="saved"))
    assert transformed.by_name.get("/X", 0) == baseline.by_name.get("/X", 0)


@pytest.mark.perf
def test_categorical_indexes_look_up_labels_in_bounded_blocks(new_store, monkeypatch):
    _, reopen = new_store()
    with reopen() as root:
        obs = root["obs"]
        del obs["_index"]
        n = 16000
        write_categorical(obs, "_index", np.arange(n), [f"c{i}" for i in range(n)])
        monkeypatch.setattr(frame, "TEXT_ROWS", 64)
        from tests.perf_counters import count_io

        with count_io() as counted:
            frame.sample_identity(root, key="s", delimiter="_", label=None, keep=None)
        # The initial staged copy uses storage's independently bounded copy;
        # name lookup must never cache that copied dictionary as a whole.
        reads = {key.lstrip("/"): value for key, value in counted.largest_elements_by_name.items()}
        assert reads["obs/__adata_old_index/categories"] <= 64


def _fixed_index(root, kind, *, rows, width, chunk):
    if kind == "plain":
        return root.create_dataset("index", shape=(rows,), dtype=f"S{width}", chunks=(chunk,))
    group = root.create_group("index")
    if kind == "nullable":
        spec.set_encoding(group, spec.NULLABLE_STRING_ARRAY)
        group.create_dataset("values", shape=(rows,), dtype=f"S{width}", chunks=(chunk,))
        group.create_dataset("mask", data=np.zeros(rows, dtype=bool))
    else:
        spec.set_encoding(group, spec.CATEGORICAL)
        group.create_dataset("categories", shape=(rows,), dtype=f"S{width}", chunks=(chunk,))
        group.create_dataset("codes", data=np.arange(rows, dtype=np.int32))
    return group


@pytest.mark.parametrize("kind", ["plain", "nullable", "categorical"])
def test_index_names_refuse_oversized_physical_chunks_before_reading(tmp_path, monkeypatch, kind):
    """A short slice still decodes its whole HDF5/Zarr storage chunk."""
    from adata.elements import read

    with h5py.File(tmp_path / "wide.h5ad", "w") as root:
        index = _fixed_index(root, kind, rows=128, width=32, chunk=128)
        monkeypatch.setattr(read, "TEXT_BYTES", 2048)

        def refused(*args, **kwargs):
            pytest.fail("oversized text was read before its chunk was checked")

        monkeypatch.setattr(h5py.Dataset, "__getitem__", refused)
        with pytest.raises(ValueError, match="chunk"):
            list(frame.name_blocks(index, root))


@pytest.mark.perf
@pytest.mark.parametrize("kind", ["plain", "nullable", "categorical"])
def test_fixed_index_read_blocks_include_the_underlying_values_width(tmp_path, monkeypatch, kind):
    """Nullable groups used to hide their fixed-width values from sizing."""
    from tests.perf_counters import count_io

    with h5py.File(tmp_path / "wide.h5ad", "w") as root:
        index = _fixed_index(root, kind, rows=30, width=128, chunk=2)
        monkeypatch.setattr(frame, "TEXT_BYTES", 2048)
        with count_io() as counts:
            values = [value for block in frame.name_blocks(index, root, suffix="_s") for value in block]
        assert values == ["_s"] * 30
        assert 128 <= counts.largest_read <= 2 * 128


def test_a_name_wider_than_the_output_allowance_is_refused_before_reading(tmp_path, monkeypatch):
    """A single fixed-width row must fit before it is decoded."""
    with h5py.File(tmp_path / "wide.h5ad", "w") as root:
        index = _fixed_index(root, "plain", rows=1, width=1024, chunk=1)
        monkeypatch.setattr(frame, "TEXT_BYTES", 2048)

        def refused(*args, **kwargs):
            pytest.fail("oversized text was read before its row was checked")

        monkeypatch.setattr(h5py.Dataset, "__getitem__", refused)
        with pytest.raises(ValueError, match="text row exceeding"):
            list(frame.name_blocks(index, root))
