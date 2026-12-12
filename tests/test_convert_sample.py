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
    assert ("deprecated and will be removed in 1.0.0" in _out(result)) == (flag == "--key")
    if flag == "--key":
        assert "use --dataset-key instead" in _out(result)


def test_a_legacy_dataset_key_that_names_nothing_is_refused_by_the_flag_typed(tmp_path):
    """The refusal named --dataset-key, a flag the command never had, and the
    deprecation warning was lost because it was added only once planning
    succeeded."""
    source = write_hdf5_matrix(tmp_path / "plain.hdf5")
    output = tmp_path / "out.h5ad"
    result = runner.invoke(app, ["convert", str(source.path), "-o", str(output), "--key", "nope"])
    assert result.exit_code == 1
    text = _out(result)
    assert "Warning: --key naming an HDF5 dataset is deprecated and will be removed in 1.0.0" in text
    assert "Error: --key nope: plain.hdf5 holds nothing there" in text
    assert "--dataset-key nope" not in text
    assert not output.exists()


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
def test_indexes_that_cannot_be_suffixed_in_place_keep_their_names_and_encoding(new_store, kind):
    """A categorical index stays categorical, its labels suffixed and its
    codes untouched; fixed-width text and numbers become a string array."""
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
        encoding = spec.CATEGORICAL if kind == "categorical" else spec.STRING_ARRAY
        assert spec.encoding_type(obs["_index"]) == encoding
        assert not [key for key in obs.keys() if key.startswith("__adata")]


def test_a_failed_transform_keeps_every_old_output(tmp_path, monkeypatch):
    source, _ = _source(tmp_path, "h5ad")
    output = tmp_path / "out.h5ad"
    ad.AnnData(np.zeros((2, 2))).write_h5ad(output)
    before = output.read_bytes()

    def fail(*args, **kwargs):
        raise ValueError("failed names")

    monkeypatch.setattr(frame, "suffix_index", fail)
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
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_suffixed_zarr_names_encode_each_unit_once(tmp_path, monkeypatch, zarr_format):
    """The index was rewritten a block of 4,096 names at a time into chunks
    of up to 131,072, which a writer was not allowed to hold: each block
    decoded and encoded its whole chunk again, some 30 times over. Its
    chunks are now cut to what a writer holds, and each is written once."""
    from tests.perf_counters import count_io

    # A writer may then hold some 6,000 of these names, a tenth of a chunk.
    monkeypatch.setattr(frame, "TEXT_BYTES", 1 << 20)
    n = 40_000
    counts = np.zeros((n, 2), dtype="i4")
    source = write_10x_h5(tmp_path / "in.h5", counts, barcodes=[f"AAACCTGAGAAACCAT-{i}" for i in range(n)],
                          ids=["a", "b"], names=["A", "B"])
    output = tmp_path / "out.zarr"
    with count_io() as counted:
        convert_store(source, output, QUIET, options=Options(zarr_format=zarr_format, key="s1", index_unique="_"))
    encoded, written = counted.encoded_by_name["/obs/_index"], counted.written_by_name["/obs/_index"]
    assert encoded <= 1.5 * written, (encoded, written)
    assert _read(output).obs_names[-1] == f"AAACCTGAGAAACCAT-{n - 1}_s1"


def _categorical_index_store(path, n):
    """anndata 0.13's sharded Zarr v3, its obs names a categorical in an
    order of their own: pandas sorts the labels, so the codes are shuffled."""
    from tests.perf_fixtures import write_anndata

    names = np.array([f"AAACCTG-{i}" for i in range(n)], dtype=object)[np.random.default_rng(0).permutation(n)]
    obj = ad.AnnData(sparse.random(n, 2, density=0.5, format="csr", dtype="f4", random_state=0),
                     obs=pd.DataFrame(index=pd.CategoricalIndex(names)))
    return write_anndata(obj, path, "zarr3"), names


@pytest.mark.perf
def test_a_categorical_index_decodes_its_labels_a_linear_number_of_times(tmp_path, monkeypatch):
    """Each block of codes gathered its labels from wherever they were, and
    shuffled codes reach every chunk of labels from every block: the labels
    were decoded once a block, quadratic in the cells. The labels are now
    suffixed in order and the codes left as they are."""
    from tests.perf_counters import assert_grows_linearly, count_io

    monkeypatch.setattr(frame, "TEXT_ROWS", 64)

    def decoded(n):
        source, _ = _categorical_index_store(tmp_path / f"in{n}.zarr", n)
        output = tmp_path / f"out{n}.zarr"
        convert_store(source, output, QUIET)
        with open_store(output, "r+") as store, count_io() as counted:
            frame.sample_identity(store.root, key="s", delimiter="_", label=None, keep=None)
        return counted.decoded_bytes

    assert_grows_linearly(decoded, what="decoded bytes", axis="n_obs", sizes=(500, 2000, 8000))


def test_a_shuffled_categorical_index_keeps_its_names_in_order(tmp_path):
    source, names = _categorical_index_store(tmp_path / "in.zarr", 300)
    output = tmp_path / "out.zarr"
    convert_store(source, output, QUIET, options=Options(key="s", index_unique="_", label="sample"))
    got = _read(output)
    assert got.obs_names.tolist() == [name + "_s" for name in names]
    assert isinstance(got.obs.index, pd.CategoricalIndex)
    assert got.obs["sample"].tolist() == ["s"] * 300


@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_an_anndata_07_categorical_index_is_suffixed(tmp_path, suffix):
    """anndata 0.7 kept a categorical's labels in `__categories`, which its
    codes reference; the copy makes it a current categorical, whose labels
    are suffixed, and the obsm frame takes a copy of the new index."""
    source = tmp_path / "in.h5ad"
    with h5py.File(source, "w") as f:
        for axis, names in (("obs", [b"a", b"b", b"c"]), ("var", [b"g1", b"g2"])):
            group = f.create_group(axis)
            group.attrs.update({"_index": "_index", "encoding-type": "dataframe", "encoding-version": "0.1.0"})
            group.attrs["column-order"] = np.array(["n"], dtype=h5py.string_dtype())
            group.create_dataset("n", data=np.arange(len(names)))
            if axis == "var":
                group.create_dataset("_index", data=np.array(names))
                continue
            labels = group.create_group("__categories").create_dataset("_index", data=np.array(names))
            codes = group.create_dataset("_index", data=np.array([2, 0, 1], dtype=np.int8))
            codes.attrs["categories"] = labels.ref
        f.create_dataset("X", data=np.ones((3, 2), "f4"))
        scores = f.create_group("obsm").create_group("scores")
        scores.attrs.update({"_index": "_index", "encoding-type": "dataframe", "encoding-version": "0.2.0"})
        scores.attrs["column-order"] = np.array(["score"], dtype=h5py.string_dtype())
        write_string_array(scores, "_index", ["c", "a", "b"])
        write_dense(scores, "score", np.arange(3.0))
    output = tmp_path / ("out" + suffix)
    convert_store(source, output, QUIET, options=Options(key="s", index_unique="_", label="sample"))
    got = _read(output)
    assert got.obs_names.tolist() == ["c_s", "a_s", "b_s"]
    assert got.obsm["scores"].index.tolist() == ["c_s", "a_s", "b_s"]
    assert got.obs["sample"].tolist() == ["s"] * 3


def _ascii_index(path):
    """An h5ad whose obs index, and an obsm frame's, are variable-length
    ASCII text, as HDF5 writers other than anndata may store names."""
    obj = ad.AnnData(np.ones((3, 2), dtype="f4"), obs=pd.DataFrame({"b": [1, 2, 3]}, index=["a", "b", "c"]))
    obj.obsm["scores"] = pd.DataFrame({"score": [0.5, 1.5, 2.5]}, index=obj.obs_names)
    obj.write_h5ad(path)
    with h5py.File(path, "a") as f:
        for where in ("obs", "obsm/scores"):
            group = f[where]
            name = group.attrs["_index"]
            del group[name]
            ds = group.create_dataset(name, data=np.array([b"a", b"b", b"c"], dtype=object),
                                      dtype=h5py.string_dtype("ascii"))
            spec.set_encoding(ds, spec.STRING_ARRAY)
    return path


@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_an_ascii_index_takes_a_key_that_is_not_ascii(tmp_path, suffix):
    """ASCII text was rewritten where it was, and a key or delimiter outside
    ASCII failed after the whole conversion: `'ascii' codec can't encode`."""
    source = _ascii_index(tmp_path / "in.h5ad")
    output = tmp_path / ("out" + suffix)
    result = runner.invoke(app, ["convert", str(source), "-o", str(output), "--key", "sα", "--index-unique", "–"])
    assert result.exit_code == 0, _out(result)
    got = _read(output)
    assert got.obs_names.tolist() == ["a–sα", "b–sα", "c–sα"]
    assert got.obsm["scores"].index.tolist() == got.obs_names.tolist()


def _layout(array):
    if isinstance(array, h5py.Dataset):
        return array.chunks, array.compression, array.compression_opts
    return array.chunks, getattr(array, "shards", None), [type(c).__name__ for c in array.compressors or ()]


@pytest.mark.parametrize("compression", [None, "gzip"])
@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_suffixed_names_and_label_codes_keep_the_index_layout(tmp_path, suffix, compression):
    """A nullable or categorical index was replaced by a string array with
    no chunks or codecs, and the label's codes were uncompressed whatever
    `--compression` said."""
    source = tmp_path / "in.h5ad"
    n = 5000
    ad.AnnData(np.ones((n, 2), dtype="f4"),
               obs=pd.DataFrame({"b": np.arange(n)}, index=[f"c{i}" for i in range(n)])).write_h5ad(
        source, compression="gzip")
    extra = [] if compression is None else ["--compression", compression]
    base, output = tmp_path / ("base" + suffix), tmp_path / ("out" + suffix)
    assert runner.invoke(app, ["convert", str(source), "-o", str(base), *extra]).exit_code == 0
    result = runner.invoke(app, ["convert", str(source), "-o", str(output), *extra,
                                 "--key", "s", "--index-unique", "_", "--label", "sample"])
    assert result.exit_code == 0, _out(result)
    with open_store(base, "r") as before, open_store(output, "r") as after:
        old, new = before.root["obs/_index"], after.root["obs/_index"]
        assert spec.encoding_type(new) == spec.encoding_type(old) == spec.NULLABLE_STRING_ARRAY
        assert _layout(new["values"]) == _layout(old["values"])
        codes = after.root["obs/sample/codes"]
        assert _layout(codes)[1:] == _layout(old["values"])[1:]
        assert spec.encoding_type(codes) == spec.ARRAY
        if suffix == ".h5ad":
            assert new["values"].compression == codes.compression == "gzip"
        elif compression == "gzip":
            assert "Gzip" in _layout(codes)[2][0]
    assert _read(output).obs_names[:2].tolist() == ["c0_s", "c1_s"]


@pytest.mark.parametrize("extra", [["--key", "s", "--label", "sample"], ["--key", "s", "--index-unique", "_"],
                                   ["--keep-obs-names", "orig"]])
def test_a_source_without_obs_is_refused_by_name(tmp_path, extra):
    """The refusal was h5py's `object 'obs' doesn't exist`."""
    source, output = tmp_path / "in.h5ad", tmp_path / "out.h5ad"
    with h5py.File(source, "w") as f:
        f.attrs["encoding-type"], f.attrs["encoding-version"] = "anndata", "0.1.0"
        x = f.create_dataset("X", data=np.ones((3, 2), "f4"))
        spec.set_encoding(x, spec.ARRAY)
    result = runner.invoke(app, ["convert", str(source), "-o", str(output), *extra])
    assert result.exit_code == 1
    assert "'in.h5ad' has no obs, which --keep-obs-names, --index-unique and --label change" in _out(result)
    assert not output.exists()


@pytest.mark.parametrize("option", ["--key", "--label", "--index-unique", "--keep-obs-names"])
def test_option_values_that_are_not_utf8_are_refused_by_name(tmp_path, option):
    """The refusal was the codec's: `surrogates not allowed`."""
    source, _ = _source(tmp_path, "h5ad")
    output = tmp_path / "out.h5ad"
    values = {"--key": "s", "--label": "sample", option: "a\udcff"}
    args = [arg for flag, value in values.items() for arg in (flag, value)]
    result = runner.invoke(app, ["convert", str(source), "-o", str(output), *args])
    assert result.exit_code == 1
    assert f"{option} is not valid UTF-8 text" in _out(result)
    assert not output.exists()


def test_a_packed_xenium_analysis_is_read_once_while_planning(tmp_path, monkeypatch):
    """The preflight listed analysis.tar.gz a second time: a gzip'd tar is
    read whole to list it."""
    import shutil

    from adata.conversion import xenium

    truth = write_xenium_bundle(tmp_path / "run")
    shutil.make_archive(str(truth.bundle / "analysis"), "gztar", truth.bundle, "analysis")
    shutil.rmtree(truth.bundle / "analysis")
    listed = []
    original = xenium._packed_tables

    def counted(archive):
        listed.append(archive)
        return original(archive)

    monkeypatch.setattr(xenium, "_packed_tables", counted)
    with pytest.raises(ValueError, match="collides"):
        convert_store(truth.bundle, tmp_path / "out.h5ad", QUIET, options=Options(key="s", label="graphclust"))
    assert len(listed) == 1
    listed.clear()
    convert_store(truth.bundle, tmp_path / "out.h5ad", QUIET, options=Options(key="s", label="sample"))
    assert len(listed) == 1
    assert "graphclust" in _read(tmp_path / "out.h5ad").obs


def _sample_store(path, key, n):
    rng = np.random.default_rng(len(key) + n)
    obj = ad.AnnData(sparse.random(n, 4, density=0.5, format="csr", dtype="f4", random_state=rng),
                     obs=pd.DataFrame({"batch": pd.Categorical(["x", "y"] * (n // 2))},
                                      index=[f"AAAC-{i}" for i in range(n)]))
    obj.obsm["scores"] = pd.DataFrame({"score": rng.random(n)}, index=obj.obs_names)
    obj.write_h5ad(path)
    return path


@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_naming_each_sample_then_concatenating_matches_concat_with_keys(tmp_path, suffix):
    """The acceptance in #168: each raw sample converted with its key and
    then concatenated plainly gives what concat gives the raw samples with
    --keys, --index-unique and --label, values, names and aligned frames
    alike. The label's categories differ only in order: concatenating
    per-sample labels unifies them in natural order, as anndata does, while
    --keys keeps the order given."""
    keys = ["s10", "s2", "s1"]
    raw = [_sample_store(tmp_path / f"raw_{key}.h5ad", key, 6) for key in keys]
    named = []
    for key, path in zip(keys, raw):
        out = tmp_path / f"{key}{suffix}"
        result = runner.invoke(app, ["convert", str(path), "-o", str(out), "--key", key,
                                     "--index-unique", "_", "--label", "sample"])
        assert result.exit_code == 0, _out(result)
        named.append(out)
    pooled, direct = tmp_path / f"pooled{suffix}", tmp_path / f"direct{suffix}"
    assert runner.invoke(app, ["concat", *map(str, named), "-o", str(pooled)]).exit_code == 0
    result = runner.invoke(app, ["concat", *map(str, raw), "-o", str(direct), "--keys", ",".join(keys),
                                 "--index-unique", "_", "--label", "sample"])
    assert result.exit_code == 0, _out(result)
    got, expected = _read(pooled), _read(direct)
    pd.testing.assert_index_equal(got.obs_names, expected.obs_names)
    np.testing.assert_array_equal(_dense(got.X), _dense(expected.X))
    pd.testing.assert_frame_equal(got.var, expected.var)
    assert got.obs["sample"].astype(str).tolist() == expected.obs["sample"].astype(str).tolist()
    assert got.obs["batch"].astype(str).tolist() == expected.obs["batch"].astype(str).tolist()
    pd.testing.assert_frame_equal(got.obsm["scores"], expected.obsm["scores"], check_index_type=False)
    assert list(expected.obs["sample"].cat.categories) == keys
    assert list(got.obs["sample"].cat.categories) == ["s1", "s2", "s10"]
    oracle = ad.concat([_read(path) for path in named])
    assert list(oracle.obs["sample"].cat.categories) == ["s1", "s2", "s10"]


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
