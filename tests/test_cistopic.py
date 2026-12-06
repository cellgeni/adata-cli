"""Tests for `adata convert` of pycisTopic pickles.

Fixtures are pickled as pycisTopic pickles its objects (see conftest), with
stand-ins for its classes under its module names; the converter reads them
without pycisTopic, through an allowlist. Checked against the objects the
fixtures were built from; the real GEO pickle, written with pycisTopic's
pandas 1.5, is checked the same way in the release verification.
"""

from __future__ import annotations

import pickle
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from adata.cli import app
from tests.conftest import _pycistopic_classes, write_cistopic_pickle, write_imputed_pickle

ad = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")
sparse = pytest.importorskip("scipy.sparse")

try:  # to write pickles as pandas 3 writes them; reading them needs none
    import pyarrow  # noqa: F401

    _ARROW_TEXT = int(pd.__version__.split(".")[0]) >= 3
except ImportError:  # pragma: no cover - pyarrow comes with the dev extra
    _ARROW_TEXT = False

runner = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


def _out(result) -> str:
    text = result.stdout + (result.stderr or "")
    return " ".join(_ANSI.sub("", text).split())


def _read(path: Path):
    return ad.read_zarr(path) if path.suffix == ".zarr" else ad.read_h5ad(path)


def _convert(*args):
    return runner.invoke(app, ["convert", *map(str, args)])


def _ok(*args):
    result = _convert(*args)
    assert result.exit_code == 0, _out(result)
    return result


@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_a_cistopic_object_reads_with_its_model_and_metadata(tmp_path, suffix):
    truth = write_cistopic_pickle(tmp_path / "cistopic_obj.pkl")
    obj = truth.obj
    out = tmp_path / f"out{suffix}"
    result = _ok(truth.path, "-o", out)
    assert "pycisTopic CistopicObject → " in _out(result)
    assert "20 cells x 30 regions, 4 topics, X_UMAP" in _out(result)

    got = _read(out)
    assert sparse.issparse(got.X) and got.X.format == "csr" and got.X.dtype == np.int32
    assert np.array_equal(got.X.toarray(), obj.fragment_matrix.T.toarray())
    assert np.array_equal(got.layers["binary"].toarray(), obj.binary_matrix.T.toarray())
    assert list(got.obs_names) == obj.cell_names and list(got.var_names) == obj.region_names

    cell_data = obj.cell_data.loc[obj.cell_names]
    assert got.obs["cisTopic_nr_frag"].dtype == np.int64, "numbers held as object are numbers"
    assert got.obs["cisTopic_nr_frag"].tolist() == cell_data["cisTopic_nr_frag"].tolist()
    assert list(got.obs["sample_id"].cat.categories) == ["sample0", "sample1"]
    assert got.obs["sample_id"].tolist() == cell_data["sample_id"].tolist()
    assert np.array_equal(got.obs["TSS_enrichment"], cell_data["TSS_enrichment"])
    assert str(got.obs["doublet"].dtype) == "boolean"
    assert got.obs["doublet"].isna().tolist() == cell_data["doublet"].isna().tolist()
    assert str(got.obs["n_peaks"].dtype) == "Int64" and pd.isna(got.obs["n_peaks"].iloc[-1]) == pd.isna(cell_data["n_peaks"].iloc[-1])
    assert got.obs["celltype"].dtype == "category", "repeated text is categorical, as anndata writes it"
    assert got.obs["note"].tolist() == cell_data["note"].tolist()
    assert got.var["Start"].dtype == np.int32 and got.var["Chromosome"].tolist()[:2] == ["chr1", "chr2"]

    model = obj.selected_model
    assert np.array_equal(got.obsm["X_topic"], model.cell_topic[obj.cell_names].to_numpy().T)
    assert np.array_equal(got.varm["topic_region"], model.region_topic.to_numpy())
    assert np.array_equal(got.obsm["X_UMAP"], obj.projections["cell"]["UMAP"].loc[obj.cell_names].to_numpy())

    meta = got.uns["pycistopic"]
    assert meta["project"] == "demo" and meta["kind"] == "CistopicObject"
    assert meta["path_to_fragments"]["sample1"] == "/data/s1/fragments.tsv.gz"
    assert list(meta["topics"]) == ["Topic1", "Topic2", "Topic3", "Topic4"]
    assert meta["projections"]["X_UMAP"] == "UMAP"
    assert meta["model"]["n_topic"] == 4
    assert meta["model"]["metrics"].loc["Metric", "Mimno_2011"] == pytest.approx(-1.3)
    assert meta["model"]["parameters"].loc["package", "Parameter"] == "lda"


def test_a_gzipped_pickle_without_a_model_reads(tmp_path):
    truth = write_cistopic_pickle(tmp_path / "obj.pkl.gz", gz=True, model=False, projections=False)
    out = tmp_path / "out.h5ad"
    result = _ok(truth.path, "-o", out)
    assert "topics" not in _out(result)
    got = _read(out)
    assert np.array_equal(got.X.toarray(), truth.obj.fragment_matrix.T.toarray())
    assert "X_topic" not in got.obsm and "model" not in got.uns["pycistopic"]


def test_harmony_topics_are_kept_too(tmp_path):
    truth = write_cistopic_pickle(tmp_path / "obj.pkl", harmony=True)
    out = tmp_path / "out.h5ad"
    _ok(truth.path, "-o", out)
    got = _read(out)
    harmony = truth.obj.selected_model.cell_topic_harmony
    assert np.array_equal(got.obsm["X_topic_harmony"], harmony[truth.obj.cell_names].to_numpy().T)


@pytest.mark.parametrize("budget", [20, 5], ids=["cells", "features"])
@pytest.mark.parametrize("dense", [False, True], ids=["csr", "dense"])
@pytest.mark.parametrize("suffix", [".h5ad", ".zarr2", ".zarr3"])
def test_an_imputed_features_pickle_is_cells_by_features(tmp_path, dense, suffix, budget, monkeypatch):
    """Blocks of a few cells (8 features to a cell fit `cells`), or runs of
    one cell's features (they do not fit `features`), straddling the edges."""
    from adata.conversion import cistopic

    monkeypatch.setattr(cistopic, "BLOCK_ENTRIES", budget, raising=False)
    truth = write_imputed_pickle(tmp_path / "imputed_acc_obj.pkl")
    out = tmp_path / f"out{suffix[:5]}"
    zarr = ["--zarr-format", suffix[-1]] if suffix != ".h5ad" else []
    result = _ok(truth.path, "-o", out, *zarr, *(["--dense"] if dense else []))
    assert f"pycisTopic CistopicImputedFeatures → {suffix[1:5]}, 15 cells x 8 features" in _out(result)
    got = _read(out)
    assert isinstance(got.X, np.ndarray) == dense
    X = got.X if dense else got.X.toarray()
    assert X.dtype == np.float32 and np.array_equal(X, truth.obj.mtx.T)
    assert list(got.var_names) == truth.obj.feature_names
    assert list(got.obs_names) == truth.obj.cell_names


@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_dense_output_chunks_are_bounded_in_bytes_however_wide_the_matrix(tmp_path, suffix, monkeypatch):
    """F007: `--dense` chunked X as (4096 cells, every feature), so a chunk
    grew with the features: 3.2 GB at 200,000 float32 ones, and past
    262,144 HDF5 refused it (a chunk must be under 4 GB). A chunk now holds
    a fixed number of entries, a run of one cell's features when even one
    cell is wider than that."""
    import h5py
    import zarr

    from adata.conversion import cistopic

    monkeypatch.setattr(cistopic, "BLOCK_ENTRIES", 64, raising=False)
    for n_features, expected in ((16, (4, 16)), (1000, (1, 64))):
        truth = write_imputed_pickle(tmp_path / f"wide{n_features}.pkl", n_cells=10, n_features=n_features)
        out = tmp_path / f"wide{n_features}{suffix}"
        _ok(truth.path, "-o", out, "--dense")
        if suffix == ".h5ad":
            with h5py.File(out, "r") as f:
                chunks = f["X"].chunks
        else:
            chunks = zarr.open_group(out, mode="r")["X"].chunks
        assert chunks == expected, chunks
        assert np.array_equal(_read(out).X, truth.obj.mtx.T)


def _sparse_imputed(tmp_path, fmt):
    truth = write_imputed_pickle(tmp_path / f"gene_act_{fmt}.pkl", n_cells=15, n_features=8)
    truth.obj.mtx = getattr(sparse, f"{fmt}_matrix")(truth.obj.mtx)
    truth.path.write_bytes(pickle.dumps(truth.obj, protocol=4))
    return truth


@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
@pytest.mark.parametrize("suffix", [".h5ad", ".zarr2", ".zarr3"])
def test_dense_is_honoured_for_a_sparse_imputed_matrix(tmp_path, fmt, suffix, monkeypatch):
    """F100: gene activity is pickled with a sparse `mtx`, and `--dense` was
    then ignored: the summary said dense and X came out CSR. It is written
    dense, a block of cells at a time from the CSR the transpose makes."""
    from adata.conversion import cistopic

    monkeypatch.setattr(cistopic, "BLOCK_ENTRIES", 20, raising=False)
    truth = _sparse_imputed(tmp_path, fmt)
    out = tmp_path / f"out{suffix[:5]}"
    zarr = ["--zarr-format", suffix[-1]] if suffix != ".h5ad" else []
    result = _ok(truth.path, "-o", out, "--dense", *zarr)
    assert ", dense" in _out(result)
    got = _read(out)
    assert isinstance(got.X, np.ndarray), type(got.X)
    assert got.X.dtype == np.float32 and np.array_equal(got.X, truth.obj.mtx.T.toarray())
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([truth.path.name, out.name])
    if suffix == ".h5ad":
        import h5py

        with h5py.File(out, "r") as f:
            assert not [k for k in f if k.startswith("__cistopic")], "scratch left behind"
    else:
        import zarr

        assert not [k for k in zarr.open_group(out, mode="r") if k.startswith("__cistopic")]


@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
def test_a_sparse_imputed_matrix_is_csr_without_dense(tmp_path, fmt):
    truth = _sparse_imputed(tmp_path, fmt)
    out = tmp_path / "out.h5ad"
    _ok(truth.path, "-o", out)
    got = _read(out)
    assert got.X.format == "csr" and np.array_equal(got.X.toarray(), truth.obj.mtx.T.toarray())


def test_an_imputed_matrix_that_is_not_numbers_is_refused(tmp_path):
    truth = write_imputed_pickle(tmp_path / "imputed.pkl", n_cells=3, n_features=2)
    truth.obj.mtx = truth.obj.mtx.astype(object)
    truth.path.write_bytes(pickle.dumps(truth.obj, protocol=4))
    result = _convert(truth.path, "-o", tmp_path / "out.h5ad")
    assert result.exit_code == 1
    assert "its matrix holds object values, not numbers" in _out(result)


@pytest.mark.perf
@pytest.mark.parametrize("dense", [False, True], ids=["csr", "dense"])
def test_writing_an_imputed_matrix_holds_a_block_not_every_feature_of_4096_cells(tmp_path, dense, monkeypatch):
    """F025 (and F007's copy): each block was 4096 cells x every feature,
    and CSR took about 9x its bytes in `np.nonzero`'s int64 coordinates: 3
    GB for 4096 x 20,000, about 50 GB at 500,000 regions, where loading the
    pickle took 360 MB. A block now holds a fixed number of entries, so
    what writing allocates does not grow with the features."""
    from adata.conversion import cistopic
    from adata.conversion.base import Options
    from adata.storage import open_store
    from tests.perf_counters import FLAT_SIZES, assert_independent_of, count_allocations

    # 256 cells of 64 features are one block; of 4096, 64 blocks of 4 cells.
    monkeypatch.setattr(cistopic, "BLOCK_ENTRIES", 1 << 14, raising=False)

    def measure(n_features: int) -> int:
        truth = write_imputed_pickle(tmp_path / f"imputed{n_features}.pkl", n_cells=256, n_features=n_features)
        out = tmp_path / f"out{n_features}{int(dense)}.h5ad"
        plan = cistopic.CistopicImport().plan(
            truth.path, out, "cistopic", "h5ad", Options(dense=dense, given=frozenset())
        )
        with open_store(out, "w") as store:
            with count_allocations() as peak:
                cistopic._write_imputed(store.root, plan.detail)
        return peak[0]

    assert_independent_of(measure, what="bytes allocated writing X", axis="n_features", sizes=FLAT_SIZES)


def test_a_pickle_that_asks_for_code_is_refused_unrun(tmp_path):
    """The point of the allowlist: a global that a pycisTopic object never
    holds is refused by name, and never called."""
    marker = tmp_path / "ran"

    class Payload:
        def __reduce__(self):
            import os

            return (os.system, (f"touch {marker}",))

    truth = write_cistopic_pickle(tmp_path / "obj.pkl")
    truth.obj.project = Payload()
    truth.path.write_bytes(pickle.dumps(truth.obj, protocol=4))
    out = tmp_path / "out.h5ad"
    result = _convert(truth.path, "-o", out)
    assert result.exit_code == 1
    assert re.search(r"asks for (posix|os|nt)\.system, which a pycisTopic object never holds", _out(result))
    assert not marker.exists(), "the payload ran"
    assert not out.exists()


def test_a_pickle_numpy_or_pandas_cannot_read_is_named_as_such(tmp_path):
    """A pickle cut short, or one whose contents pandas itself refuses,
    failed with the library's bare error; the file is named."""
    truth = write_cistopic_pickle(tmp_path / "obj.pkl", model=False, projections=False)
    data = truth.path.read_bytes()
    truth.path.write_bytes(data[: len(data) // 2])
    out = tmp_path / "out.h5ad"
    result = _convert(truth.path, "-o", out)
    assert result.exit_code == 1
    assert "obj.pkl could not be read as a pycisTopic pickle" in _out(result)
    assert not out.exists()


def test_a_pickle_that_is_not_pycistopics_needs_from(tmp_path):
    path = tmp_path / "other.pkl"
    path.write_bytes(pickle.dumps({"a": [1, 2, 3]}))
    result = _convert(path, "-o", tmp_path / "out.h5ad")
    assert result.exit_code == 1
    assert "Cannot tell what format" in _out(result)

    from adata.formats.pickled import sniff

    assert not sniff(tmp_path / "missing.pkl")
    (tmp_path / "junk.pkl").write_bytes(b"not a pickle at all")
    assert not sniff(tmp_path / "junk.pkl")


def test_without_the_extra_the_install_is_named(tmp_path, monkeypatch):
    import builtins

    truth = write_cistopic_pickle(tmp_path / "obj.pkl")
    real_import = builtins.__import__

    def no_pandas(name, *args, **kwargs):
        if name == "pandas" or name.startswith("pandas."):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pandas)
    result = _convert(truth.path, "-o", tmp_path / "out.h5ad")
    assert result.exit_code == 1
    assert "pip install 'pyadata-cli[pickle]'" in _out(result)


def test_a_mismatched_object_is_refused_before_writing(tmp_path):
    truth = write_cistopic_pickle(tmp_path / "obj.pkl")
    truth.obj.cell_names = truth.obj.cell_names[:-1]
    truth.path.write_bytes(pickle.dumps(truth.obj, protocol=4))
    out = tmp_path / "out.h5ad"
    result = _convert(truth.path, "-o", out)
    assert result.exit_code == 1
    assert "fragment_matrix is 30 x 20, but the object names 30 regions and 19 cells" in _out(result)
    assert not out.exists()

    result = _convert(write_cistopic_pickle(tmp_path / "ok.pkl").path, "-o", out, "--dense")
    assert result.exit_code == 1 and "--dense applies to an imputed-features pickle" in _out(result)


def test_a_models_pickle_is_named_and_refused(tmp_path):
    """pycisTopic also pickles its models alone; they hold no matrix."""
    truth = write_cistopic_pickle(tmp_path / "obj.pkl")
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps(truth.obj.selected_model, protocol=2))  # GLOBAL opcodes
    result = _convert(path, "-o", tmp_path / "out.h5ad")
    assert result.exit_code == 1
    assert "holds a CistopicLDAModel; convert reads pickles of a CistopicObject" in _out(result)


def test_a_csc_fragment_matrix_reads_the_same(tmp_path):
    truth = write_cistopic_pickle(tmp_path / "obj.pkl", model=False, projections=False)
    truth.obj.fragment_matrix = truth.obj.fragment_matrix.tocsc()
    truth.obj.binary_matrix = truth.obj.binary_matrix.tocoo()
    truth.path.write_bytes(pickle.dumps(truth.obj, protocol=4))
    out = tmp_path / "out.h5ad"
    _ok(truth.path, "-o", out, "--compression", "lzf")
    got = _read(out)
    assert np.array_equal(got.X.toarray(), truth.obj.fragment_matrix.T.toarray())
    assert np.array_equal(got.layers["binary"].toarray(), truth.obj.binary_matrix.T.toarray())

    result = _convert(truth.path, "-o", tmp_path / "x.zarr", "--compression", "lzf")
    assert result.exit_code == 1 and "not available for zarr" in _out(result)


@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_a_csc_matrix_is_compressed_as_asked(tmp_path, suffix):
    """A CSC fragment matrix took a shortcut that wrote its arrays without
    the compression asked for."""
    import h5py
    import zarr

    truth = write_cistopic_pickle(tmp_path / "obj.pkl", model=False, projections=False)
    truth.obj.fragment_matrix = truth.obj.fragment_matrix.tocsc()
    truth.path.write_bytes(pickle.dumps(truth.obj, protocol=4))
    out = tmp_path / f"out{suffix}"
    _ok(truth.path, "-o", out, "--compression", "gzip")
    if suffix == ".h5ad":
        with h5py.File(out, "r") as f:
            assert f["X/data"].compression == "gzip"
    else:
        codecs = zarr.open_group(out, mode="r")["X/data"].compressors
        assert any("gzip" in type(c).__name__.lower() for c in codecs)
    assert np.array_equal(_read(out).X.toarray(), truth.obj.fragment_matrix.T.toarray())


def test_repeated_column_labels_keep_the_first_with_a_warning(tmp_path):
    """A frame with a repeated column label made the column lookup return a
    frame, and the conversion failed."""
    truth = write_cistopic_pickle(tmp_path / "obj.pkl", model=False, projections=False)
    cell_data = truth.obj.cell_data
    # As pycisTopic's pandas would: object strings, not pandas 3's Arrow ones.
    with pd.option_context("future.infer_string", False):
        truth.obj.cell_data = pd.concat([cell_data, cell_data[["TSS_enrichment"]] * 2], axis=1)
        truth.path.write_bytes(pickle.dumps(truth.obj, protocol=4))
    out = tmp_path / "out.h5ad"
    result = _ok(truth.path, "-o", out)
    assert "Not written: obs column 'TSS_enrichment', a name a dataframe reserves or repeats" in _out(result)
    got = _read(out)
    expected = cell_data.loc[truth.obj.cell_names, "TSS_enrichment"]
    assert np.array_equal(got.obs["TSS_enrichment"], expected), "the first one is kept"


def _texts(values) -> list:
    return [None if pd.isna(v) else str(v) for v in values]


@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_labels_a_store_cannot_hold_are_renamed_and_the_output_opens(tmp_path, suffix):
    """F175, end to end: a cell_data column "/var" wrote an h5ad anndata
    could not open, "/uns/injected" a stray uns["injected"] at the root,
    and "a/b" a nested group, all with exit 0. They are renamed with a
    warning; anndata, the oracle, opens the output and reads each column's
    values under its new name."""
    truth = write_cistopic_pickle(tmp_path / "obj.pkl", model=False, projections=False)
    renames = {"TSS_enrichment": "/var", "celltype": "/uns/injected", "note": "a/b"}
    with pd.option_context("future.infer_string", False):  # as pycisTopic's pandas writes text
        truth.obj.cell_data = truth.obj.cell_data.rename(columns=renames)
        truth.path.write_bytes(pickle.dumps(truth.obj, protocol=4))
    out = tmp_path / f"out{suffix}"
    result = _ok(truth.path, "-o", out)
    assert "Renamed in obs: '/var' as '_var', '/uns/injected' as '_uns_injected', 'a/b' as 'a_b'" in _out(result)
    got = _read(out)
    assert list(got.uns) == ["pycistopic"]
    cell_data = truth.obj.cell_data.loc[truth.obj.cell_names]
    for label, name in (("/var", "_var"), ("/uns/injected", "_uns_injected"), ("a/b", "a_b")):
        assert _texts(got.obs[name]) == _texts(cell_data[label]), label


@pytest.mark.parametrize("samples, phrase", [
    ({"s/1": "/data/s1.tsv.gz"}, "names the sample 's/1', which an h5ad or Zarr store cannot hold as a key"),
    ({"": "/data/s1.tsv.gz"}, "names the sample '', which an h5ad or Zarr store cannot hold as a key"),
    ({1: "/data/a.tsv.gz", "1": "/data/b.tsv.gz"}, "names the sample '1' twice"),
    ({"s1": ("a",)}, "gives the sample 's1' a tuple, not a path"),
], ids=["slash", "empty", "twice", "not-a-path"])
def test_a_fragments_sample_a_store_cannot_hold_as_a_key_is_refused(tmp_path, samples, phrase):
    """F175: path_to_fragments was written with its samples as the keys of
    a group, and a sample "s/1" read back as {"s": {"1": ...}}, with exit
    0. Renaming it would break its match with cell_data's sample_id and
    the cells' names, which end with it, so it is refused before anything
    is written, as anndata, the oracle, refuses such a key itself."""
    with pytest.raises(ValueError, match="slashes"):
        ad.AnnData(uns={"path_to_fragments": {"s/1": "/data/s1.tsv.gz"}}).write_h5ad(tmp_path / "oracle.h5ad")
    truth = write_cistopic_pickle(tmp_path / "obj.pkl", model=False, projections=False)
    truth.obj.path_to_fragments = samples
    with pd.option_context("future.infer_string", False):
        truth.path.write_bytes(pickle.dumps(truth.obj, protocol=4))
    out = tmp_path / "out.h5ad"
    result = _convert(truth.path, "-o", out)
    assert result.exit_code == 1 and phrase in _out(result), _out(result)
    assert not out.exists()


def test_object_integers_past_int64_keep_their_values(tmp_path):
    """F176, end to end: a cell_data column of Python integers holding
    2**63 converted with exit 0 and read back as -2**63. It is written as
    uint64, as pandas, the oracle, reads it."""
    truth = write_cistopic_pickle(tmp_path / "obj.pkl", model=False, projections=False)
    big = pd.Series([2**63 + i for i in range(len(truth.obj.cell_names))], dtype=object,
                    index=truth.obj.cell_data.index)
    truth.obj.cell_data["big"] = big
    with pd.option_context("future.infer_string", False):
        truth.path.write_bytes(pickle.dumps(truth.obj, protocol=4))
    out = tmp_path / "out.h5ad"
    _ok(truth.path, "-o", out)
    got = _read(out).obs["big"]
    assert got.dtype == pd.to_numeric(big).dtype == np.uint64
    assert [int(v) for v in got] == [int(v) for v in big.loc[truth.obj.cell_names]]


def _pandas_3_object(path: Path):
    """A CistopicObject pickled as pandas 3 pickles its text by default:
    Arrow-backed, in its columns, its index and its categories."""
    classes = _pycistopic_classes()
    cells = [f"AAAC{i}-1___s{i % 2}" for i in range(4)]
    obj = classes["CistopicObject"]()
    obj.fragment_matrix = sparse.csr_matrix(np.arange(12, dtype=np.int32).reshape(3, 4))
    obj.cell_names, obj.region_names = cells, [f"chr1:{i}-{i + 1}" for i in range(3)]
    obj.cell_data = pd.DataFrame({
        "celltype": ["B", "T", None, "NK"],
        "sample_id": pd.Categorical(["s0", "s1", "s0", "s1"]),
        "note": ["é", "", "c", "d"],
        "n": [1, 2, 3, 4],
    }, index=pd.Index(cells))
    obj.region_data = pd.DataFrame({"Chromosome": ["chr1"] * 3}, index=pd.Index(obj.region_names))
    obj.path_to_fragments = {"s0": "/data/s0.tsv.gz", "s1": "/data/s1.tsv.gz"}
    assert type(obj.cell_data["celltype"].array).__name__ == "ArrowStringArray"
    path.write_bytes(pickle.dumps(obj, protocol=4))
    return obj


@pytest.mark.skipif(not _ARROW_TEXT, reason="needs pandas 3 and pyarrow to write the pickle")
def test_a_pickle_saved_by_pandas_3_converts_with_its_text(tmp_path):
    """F179: pandas 3 keeps text in Arrow arrays by default, and a
    CistopicObject re-saved under it was refused: the pickle asks for
    pyarrow's own rebuilding, outside the allowlist. Its text is decoded
    without pyarrow, as the run with pyarrow hidden shows, and obs is what
    pandas, the oracle, reads back from the pickle."""
    path = tmp_path / "obj.pkl"
    _pandas_3_object(path)
    out = tmp_path / "out.h5ad"
    _ok(path, "-o", out)
    hidden = tmp_path / "hidden.h5ad"
    code = "import sys; sys.modules['pyarrow'] = None; from adata.cli import app; app()"
    result = subprocess.run([sys.executable, "-c", code, "convert", str(path), "-o", str(hidden)],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]
    truth = pd.read_pickle(path).cell_data
    for got in (_read(out), _read(hidden)):
        assert list(got.obs_names) == list(truth.index)
        for column in ("celltype", "sample_id", "note"):
            assert _texts(got.obs[column]) == _texts(truth[column]), column
        assert got.obs["n"].tolist() == truth["n"].tolist()
        assert got.uns["pycistopic"]["path_to_fragments"] == {"s0": "/data/s0.tsv.gz", "s1": "/data/s1.tsv.gz"}


@pytest.mark.parametrize("kind", ["object", "imputed"])
@pytest.mark.parametrize("names", ["frame", "two-d"])
def test_names_that_list_otherwise_than_they_count_are_refused(tmp_path, kind, names):
    """Found in review: names were counted with `len` and listed with
    `list`, which differ for a frame (its rows, its column labels): a 3 x 4
    fragment matrix with a 4 x 2 frame for its cell names converted, with
    exit 0, to an X anndata read as 2 x 3, two cells dropped. Names must be
    a list, a 1-d array, an index or a Series of them."""
    classes = _pycistopic_classes()
    with pd.option_context("future.infer_string", False):
        given = (pd.DataFrame(np.zeros((4, 2)), columns=["x", "y"]) if names == "frame"
                 else np.array([[f"c{i}"] for i in range(4)], dtype=object))
    if kind == "object":
        obj = classes["CistopicObject"]()
        obj.fragment_matrix = sparse.csc_matrix(np.arange(1, 13, dtype=np.int32).reshape(3, 4))
        obj.region_names = ["r0", "r1", "r2"]
    else:
        obj = classes["CistopicImputedFeatures"]()
        obj.mtx = np.ones((3, 4), dtype=np.float32)
        obj.feature_names = ["g0", "g1", "g2"]
    obj.cell_names = given
    path = tmp_path / "obj.pkl"
    path.write_bytes(pickle.dumps(obj, protocol=4))
    out = tmp_path / "out.h5ad"
    result = _convert(path, "-o", out)
    assert result.exit_code == 1, _out(result)
    assert f"its cell_names is a {type(given).__name__}, not a list of names" in _out(result)
    assert not out.exists()


def test_a_name_that_shares_its_parts_is_refused_before_it_is_written(tmp_path):
    """Found in review: a cell name made of the same tuple at each level
    costs a pickle a few bytes a level, and was written as its text, which
    doubles with each level: a 529-byte pickle wrote a 67 MB h5ad at depth
    23, and would have needed 86 GB at depth 30. A name must be text or a
    number."""
    classes = _pycistopic_classes()
    shared = (1,)
    for _ in range(30):
        shared = (shared, shared)
    obj = classes["CistopicObject"]()
    obj.fragment_matrix = sparse.csr_matrix(np.ones((1, 1), dtype=np.int32))
    obj.cell_names, obj.region_names = [shared], ["chr1:0-1"]
    path = tmp_path / "obj.pkl"
    path.write_bytes(pickle.dumps(obj, protocol=4))
    assert path.stat().st_size < 1000
    out = tmp_path / "out.h5ad"
    result = _convert(path, "-o", out)
    assert result.exit_code == 1 and "its cell_names holds a tuple, not a name" in _out(result), _out(result)
    assert not out.exists()


def test_names_the_pickle_does_not_hold_are_refused_before_they_are_listed(tmp_path):
    """F180, in the converter: cell names given as a `range` of 10**7 and a
    fragment matrix of 1 x 10**7 with no entries, in a pickle of a few
    hundred bytes, were listed name by name before anything refused them.
    A length the pickle names is held to the bytes it holds."""
    from tests.perf_counters import count_allocations

    classes = _pycistopic_classes()
    obj = classes["CistopicObject"]()
    obj.fragment_matrix = sparse.csr_matrix((1, 10**7), dtype=np.int32)
    obj.cell_names, obj.region_names = range(10**7), ["chr1:0-1"]
    path = tmp_path / "obj.pkl"
    path.write_bytes(pickle.dumps(obj, protocol=4))
    out = tmp_path / "out.h5ad"
    _convert(write_cistopic_pickle(tmp_path / "warm.pkl").path, "-o", tmp_path / "warm.h5ad")
    with count_allocations() as peak:
        result = _convert(path, "-o", out)
    assert result.exit_code == 1 and "bytes it holds" in _out(result), _out(result)
    assert peak[0] < 16 << 20, f"{peak[0]:,} bytes to refuse a {path.stat().st_size}-byte pickle"
    assert not out.exists()


@pytest.mark.parametrize("protocol", [0, 1])
def test_old_protocols_are_recognised_and_read(tmp_path, protocol):
    """Protocols 0 and 1 name copy_reg._reconstructor before the object's
    class, and the sniff stopped at it: such a .pkl was not recognised."""
    truth = write_cistopic_pickle(tmp_path / "obj.pkl", model=False, projections=False)
    truth.path.write_bytes(pickle.dumps(truth.obj, protocol=protocol))
    out = tmp_path / "out.h5ad"
    _ok(truth.path, "-o", out)
    assert np.array_equal(_read(out).X.toarray(), truth.obj.fragment_matrix.T.toarray())
