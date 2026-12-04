"""Every command that reads a store gives the same output through the
direct-I/O reader (`ADATA_IO=direct`) as through h5py (`--io h5py`), and
both are what anndata computes.

The reader serves only HDF5 inputs; on Zarr inputs `--io direct` must
change nothing, which the same test bodies check. Blocks are kept small
(`SPARSE_BLOCK_BYTES`, `ADATA_IO_BUFFER`), so a matrix is read in several
and read-ahead is used.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict

import h5py
import numpy as np
import pytest
from typer.testing import CliRunner

from adata.cli import app
from adata.core import subset as subset_module
from tests.conftest import backend_path, backend_zarr_format

ad = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")
sparse = pytest.importorskip("scipy.sparse")
mmread = pytest.importorskip("scipy.io").mmread

runner = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
MODES = ("direct", "h5py")
STATUS = "direct reader"


def _out(result) -> str:
    text = result.stdout + (result.stderr or "")
    return " ".join(_ANSI.sub("", text).split())


@pytest.fixture(autouse=True)
def _small_blocks(monkeypatch):
    monkeypatch.setattr(subset_module, "SPARSE_BLOCK_BYTES", 1)
    monkeypatch.setenv("ADATA_IO_BUFFER", "1M")


def run(mode: str, *args: Any):
    """`adata *args` with the reader `mode`, which must succeed."""
    result = runner.invoke(app, [str(a) for a in args], env={"ADATA_IO": mode})
    assert result.exit_code == 0, _out(result)
    return result


def _object(n_obs: int = 3000, n_var: int = 400, seed: int = 0, prefix: str = "c") -> Any:
    rng = np.random.default_rng(seed)
    counts = sparse.random(
        n_obs, n_var, density=0.08, format="csr", random_state=seed,
        data_rvs=lambda k: rng.integers(1, 50, k),
    ).astype(np.float32)
    obj = ad.AnnData(
        X=counts,
        obs=pd.DataFrame(
            {
                "cluster": pd.Categorical(rng.choice(["A", "B", "C"], n_obs)),
                "n_counts": np.asarray(counts.sum(axis=1)).ravel(),
                "label": [f"cell {i} [x]" for i in range(n_obs)],
            },
            index=[f"{prefix}{i}" for i in range(n_obs)],
        ),
        var=pd.DataFrame(
            {
                "gene_ids": [f"ENSG{i:05d}" for i in range(n_var)],
                "feature_types": ["Gene Expression"] * n_var,
                "highly_variable": rng.random(n_var) > 0.5,
            },
            index=[f"g{i}" for i in range(n_var)],
        ),
    )
    obj.layers["counts"] = sparse.csr_matrix(counts.astype(np.int32))
    obj.layers["dense"] = counts.toarray()[:, :50].repeat(8, axis=1).astype(">f8")
    obj.obsm["X_pca"] = rng.random((n_obs, 6))
    return obj


def _write(obj: Any, tmp_path: Path, backend: str, stem: str = "src") -> Path:
    path = backend_path(tmp_path, backend, stem)
    if backend == "h5ad":
        obj.write_h5ad(path)
    else:
        with ad.settings.override(zarr_write_format=backend_zarr_format(backend)):
            obj.write_zarr(path)
    return path


def _read(path: Path) -> Any:
    return ad.read_zarr(path) if path.suffix == ".zarr" else ad.read_h5ad(path)


def _same_matrix(got: Any, want: Any) -> None:
    assert got.shape == want.shape
    # Zarr v3 writes big-endian values little-endian; the values are what
    # count here (`test_rawio` holds HDF5 reads to the byte order).
    assert np.dtype(got.dtype).str[1:] == np.dtype(want.dtype).str[1:]
    if sparse.issparse(want):
        assert sparse.issparse(got) and got.format == want.format
        assert (got != want).nnz == 0
    else:
        assert np.array_equal(np.asarray(got), np.asarray(want))


def _same(got: Any, want: Any) -> None:
    assert list(got.obs_names) == list(want.obs_names)
    assert list(got.var_names) == list(want.var_names)
    _same_matrix(got.X, want.X)
    assert set(got.layers) == set(want.layers)
    for key in want.layers:
        _same_matrix(got.layers[key], want.layers[key])
    for key in want.obsm:
        _same_matrix(got.obsm[key], want.obsm[key])
    pd.testing.assert_frame_equal(got.obs, want.obs, check_categorical=False)
    pd.testing.assert_frame_equal(got.var, want.var, check_categorical=False)


def _both(tmp_path: Path, backend: str, name: str, *args: Any) -> Dict[str, Path]:
    """Run `args` once per reader, output `name` in a folder of its own;
    the outputs by reader."""
    outputs = {}
    for mode in MODES:
        folder = tmp_path / mode
        folder.mkdir(exist_ok=True)
        out = folder / name
        result = run(mode, *[out if a == "{out}" else a for a in args])
        hdf5_input = any(str(a).endswith((".h5ad", ".h5")) and Path(str(a)).exists() for a in args)
        assert (STATUS in _out(result)) == (mode == "direct" and hdf5_input)
        outputs[mode] = out
    return outputs


@pytest.fixture
def source(tmp_path, backend):
    obj = _object()
    return obj, _write(obj, tmp_path, backend)


def test_subset_by_obs_is_the_same_through_either_reader(tmp_path, source, backend):
    obj, path = source
    names = tmp_path / "names.txt"
    names.write_text("\n".join(obj.obs_names[::3]))
    want = obj[obj.obs_names.isin(obj.obs_names[::3])].copy()
    ext = path.suffix
    for out in _both(tmp_path, backend, f"out{ext}", "subset", path, "-o", "{out}", "--obs", names).values():
        _same(_read(out), want)


def test_subset_by_var_is_the_same_through_either_reader(tmp_path, source, backend):
    obj, path = source
    names = tmp_path / "names.txt"
    names.write_text("\n".join(obj.var_names[1::2]))
    want = obj[:, obj.var_names.isin(obj.var_names[1::2])].copy()
    for out in _both(tmp_path, backend, f"out{path.suffix}", "subset", path, "-o", "{out}",
                     "--var", names).values():
        _same(_read(out), want)


def test_split_is_the_same_through_either_reader(tmp_path, source, backend):
    obj, path = source
    for folder in _both(tmp_path, backend, "parts", "split", path, "--by", "cluster",
                        "-o", "{out}").values():
        for label in ("A", "B", "C"):
            want = obj[obj.obs["cluster"] == label].copy()
            _same(_read(folder / f"{label}{path.suffix}"), want)


def test_convert_to_zarr_is_the_same_through_either_reader(tmp_path, source, backend):
    obj, path = source
    for out in _both(tmp_path, backend, "out.zarr", "convert", path, "-o", "{out}").values():
        _same(_read(out), obj)


def test_convert_to_a_10x_matrix_is_the_same_through_either_reader(tmp_path, source, backend):
    obj, path = source
    outputs = _both(tmp_path, backend, "out.h5", "convert", path, "-o", "{out}", "--layer", "counts")
    with h5py.File(outputs["direct"], "r") as a, h5py.File(outputs["h5py"], "r") as b:
        for name in ("data", "indices", "indptr", "shape", "barcodes", "features/id"):
            assert np.array_equal(a[f"matrix/{name}"][...], b[f"matrix/{name}"][...]), name
        n_features, n_barcodes = a["matrix/shape"][...]
        x = sparse.csc_matrix(
            (a["matrix/data"][...], a["matrix/indices"][...], a["matrix/indptr"][...]),
            shape=(n_features, n_barcodes),
        )
    assert (x.T.tocsr() != obj.layers["counts"]).nnz == 0


def test_export_sparse_is_the_same_through_either_reader(tmp_path, source, backend):
    obj, path = source
    outputs = _both(tmp_path, backend, "x.mtx", "export", "sparse", path, "X", "-o", "{out}")
    assert outputs["direct"].read_bytes() == outputs["h5py"].read_bytes()
    assert (sparse.csr_matrix(mmread(outputs["direct"])) != obj.X).nnz == 0


def test_export_dataframe_is_the_same_through_either_reader(tmp_path, source, backend):
    obj, path = source
    outputs = _both(tmp_path, backend, "obs.csv", "export", "dataframe", path, "obs", "-o", "{out}")
    assert outputs["direct"].read_bytes() == outputs["h5py"].read_bytes()
    got = pd.read_csv(outputs["direct"], index_col=0)
    assert list(got.index) == list(obj.obs_names)
    assert list(got["label"]) == list(obj.obs["label"])
    assert np.allclose(got["n_counts"], obj.obs["n_counts"])


def test_concat_is_the_same_through_either_reader(tmp_path, source, backend):
    obj, path = source
    other = _object(n_obs=1700, seed=1, prefix="d")
    second = _write(other, tmp_path, backend, "second")
    want = ad.concat([obj, other])
    for out in _both(tmp_path, backend, f"out{path.suffix}", "concat", path, second,
                     "-o", "{out}").values():
        got = _read(out)
        assert list(got.obs_names) == list(want.obs_names)
        _same_matrix(got.X, want.X)
        for key in want.layers:
            _same_matrix(got.layers[key], want.layers[key])
        _same_matrix(got.obsm["X_pca"], want.obsm["X_pca"])


@pytest.mark.parametrize(
    "flags", [("--layout", "csc"), ("--dtype", "float64"), ("--layout", "dense", "--force")]
)
def test_recast_is_the_same_through_either_reader(tmp_path, source, backend, flags):
    obj, path = source
    want = {
        "csc": lambda x: x.tocsc(),
        "float64": lambda x: x.astype(np.float64),
        "dense": lambda x: x.toarray(),
    }[flags[1]](obj.X)
    for out in _both(tmp_path, backend, f"out{path.suffix}", "recast", path, "X", "-o", "{out}",
                     *flags).values():
        _same_matrix(_read(out).X, want)


def test_the_reader_is_named_once_a_run_on_stderr(tmp_path, source, backend):
    obj, path = source
    if backend != "h5ad":
        pytest.skip("the reader serves HDF5 inputs only")
    result = run("direct", "export", "sparse", path, "X")
    assert result.stdout.count(STATUS) == 0
    assert result.stderr.count(STATUS) == 1
    assert "16 in flight, 1 MiB buffer" in _out(result)


def test_auto_leaves_a_local_disk_to_h5py(tmp_path, source, backend, monkeypatch):
    obj, path = source
    monkeypatch.setattr("adata.storage.rawio.filesystem", lambda p: "ext4")
    result = run("auto", "export", "sparse", path, "X", "-o", tmp_path / "x.mtx")
    assert STATUS not in _out(result)
    monkeypatch.setattr("adata.storage.rawio.filesystem", lambda p: "lustre")
    result = run("auto", "export", "sparse", path, "X", "-o", tmp_path / "y.mtx")
    assert (STATUS in _out(result)) == (backend == "h5ad")
    assert (tmp_path / "x.mtx").read_bytes() == (tmp_path / "y.mtx").read_bytes()


def test_the_option_overrides_the_environment(tmp_path, source, backend):
    obj, path = source
    result = runner.invoke(
        app, ["export", "sparse", str(path), "X", "--io", "h5py"], env={"ADATA_IO": "direct"}
    )
    assert result.exit_code == 0, _out(result)
    assert STATUS not in _out(result)


def test_a_misspelt_reader_or_buffer_is_refused_before_anything_is_written(tmp_path, source):
    obj, path = source
    out = tmp_path / "x.mtx"
    result = runner.invoke(app, ["export", "sparse", str(path), "X", "-o", str(out), "--io", "fast"])
    assert result.exit_code == 2 and "fast" in _out(result)
    result = runner.invoke(
        app, ["export", "sparse", str(path), "X", "-o", str(out)],
        env={"ADATA_IO": "direct", "ADATA_IO_BUFFER": "lots"},
    )
    assert result.exit_code == 1
    assert "Error: ADATA_IO_BUFFER must be a size such as 256M or 1G, not 'lots'." in _out(result)
    assert not out.exists()
