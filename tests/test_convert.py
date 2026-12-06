"""Tests for `adata convert`: changing a store's format.

anndata is the oracle. It writes every source and reads every output, so a
conversion is correct only if what anndata reads back equals what it wrote.
(The matrix command that used to be called `convert` is `recast` now, and is
tested in test_recast.py; the forwarding from the old spelling is tested
here.)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from typer.testing import CliRunner

from adata.cli import app

ad = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")
sparse = pytest.importorskip("scipy.sparse")
zarr = pytest.importorskip("zarr")

runner = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")

BACKENDS = ["h5ad", "zarr2", "zarr3"]


def _out(result) -> str:
    text = result.stdout + (result.stderr or "")
    return " ".join(_ANSI.sub("", text).split())


def _path(tmp_path: Path, backend: str, stem: str) -> Path:
    return tmp_path / (f"{stem}.h5ad" if backend == "h5ad" else f"{stem}.zarr")


def _version(backend: str):
    return {"zarr2": 2, "zarr3": 3}.get(backend)


def _object():
    n_obs, n_var = 30, 12
    rng = np.random.default_rng(0)
    X = sparse.random(
        n_obs, n_var, density=0.3, format="csr", dtype="float32", random_state=rng
    )
    obj = ad.AnnData(
        X=X,
        obs=pd.DataFrame(
            {
                "cell_type": pd.Categorical(rng.choice(["a", "b", "c"], n_obs)),
                "n_counts": np.arange(n_obs, dtype="int32"),
            },
            index=[f"cell_{i}" for i in range(n_obs)],
        ),
        var=pd.DataFrame(
            {"gene_ids": [f"ENSG{i}" for i in range(n_var)]},
            index=[f"gene_{i}" for i in range(n_var)],
        ),
    )
    obj.layers["dense"] = X.toarray()
    obj.obsm["X_umap"] = rng.normal(size=(n_obs, 2)).astype("float32")
    obj.uns["params"] = {"layer": None, "k": 5, "names": ["x", "y"]}
    obj.raw = obj
    return obj


def _write(obj, path: Path, backend: str) -> Path:
    if backend == "h5ad":
        obj.write_h5ad(path)
        return path
    previous = ad.settings.zarr_write_format
    ad.settings.zarr_write_format = _version(backend)
    try:
        obj.write_zarr(path)
    finally:
        ad.settings.zarr_write_format = previous
    return path


def _read(path: Path):
    return ad.read_zarr(path) if path.suffix == ".zarr" else ad.read_h5ad(path)


def _zarr_format(path: Path):
    return zarr.open_group(str(path), mode="r").metadata.zarr_format


def _leftovers(tmp_path: Path):
    return sorted(p.name for p in tmp_path.iterdir() if "adata-tmp" in p.name)


@pytest.fixture
def h5ad(tmp_path) -> Path:
    return _write(_object(), tmp_path / "in.h5ad", "h5ad")


# ---------------------------------------------------------------------------
# h5ad <-> zarr


@pytest.mark.parametrize("src", BACKENDS)
@pytest.mark.parametrize("dst", BACKENDS)
def test_every_backend_pair_round_trips_through_anndata(tmp_path, src, dst):
    expected = _object()
    source = _write(expected, _path(tmp_path, src, "in"), src)
    out = _path(tmp_path, dst, "out")

    args = ["convert", str(source), "-o", str(out)]
    if _version(dst):
        args += ["--zarr-format", str(_version(dst))]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, _out(result)

    got = _read(out)
    assert np.array_equal(got.X.toarray(), expected.X.toarray())
    assert got.X.format == "csr"
    pd.testing.assert_frame_equal(got.obs, expected.obs)
    pd.testing.assert_frame_equal(got.var, expected.var)
    assert np.array_equal(got.layers["dense"], expected.layers["dense"])
    assert np.array_equal(got.obsm["X_umap"], expected.obsm["X_umap"])
    assert got.uns["params"]["layer"] is None
    assert got.uns["params"]["k"] == 5
    assert list(got.uns["params"]["names"]) == ["x", "y"]
    assert np.array_equal(got.raw.X.toarray(), expected.raw.X.toarray())
    if _version(dst):
        assert _zarr_format(out) == _version(dst)
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("src,expected", [("zarr2", 2), ("zarr3", 3), ("h5ad", 3)])
def test_zarr_output_keeps_the_source_version_unless_asked(tmp_path, src, expected):
    """A v2 store must not be silently upgraded; an h5ad gets anndata's v3."""
    source = _write(_object(), _path(tmp_path, src, "in"), src)
    out = tmp_path / "out.zarr"

    result = runner.invoke(app, ["convert", str(source), "-o", str(out)])
    assert result.exit_code == 0, _out(result)
    assert _zarr_format(out) == expected


def test_zarr_output_is_consolidated(h5ad, tmp_path):
    """anndata reads through the consolidated index when there is one."""
    out = tmp_path / "out.zarr"
    assert runner.invoke(app, ["convert", str(h5ad), "-o", str(out)]).exit_code == 0
    assert (out / "zarr.json").exists()
    consolidated = zarr.open_consolidated(str(out), mode="r")
    assert "X" in consolidated


def test_compressed_zarr_stays_compressed_in_h5ad(tmp_path):
    source = _write(_object(), tmp_path / "in.zarr", "zarr3")
    out = tmp_path / "out.h5ad"
    assert runner.invoke(app, ["convert", str(source), "-o", str(out)]).exit_code == 0
    with h5py.File(out) as handle:
        assert handle["X"]["data"].compression == "gzip"


@pytest.mark.parametrize("choice", ["gzip", "lzf"])
def test_compression_can_be_chosen_for_h5ad(h5ad, tmp_path, choice):
    out = tmp_path / "out.h5ad"
    result = runner.invoke(
        app, ["convert", str(h5ad), "-o", str(out), "--compression", choice]
    )
    assert result.exit_code == 0, _out(result)
    with h5py.File(out) as handle:
        assert handle["X"]["data"].compression == choice
        assert handle["layers"]["dense"].compression == choice
    assert np.array_equal(_read(out).X.toarray(), _read(h5ad).X.toarray())


@pytest.mark.parametrize("version", [2, 3])
def test_compression_none_writes_uncompressed_zarr(h5ad, tmp_path, version):
    out = tmp_path / "out.zarr"
    result = runner.invoke(
        app,
        ["convert", str(h5ad), "-o", str(out), "--compression", "none",
         "--zarr-format", str(version)],
    )
    assert result.exit_code == 0, _out(result)
    root = zarr.open_group(str(out), mode="r")
    assert root["X"]["data"].compressors == ()
    assert np.array_equal(_read(out).X.toarray(), _read(h5ad).X.toarray())


def test_an_anndata_07_store_is_recognised_by_its_structure(sample_h5ad_file, tmp_path):
    """anndata 0.7 wrote no root attributes, and the name proves nothing."""
    renamed = sample_h5ad_file.rename(tmp_path / "old.h5")
    out = tmp_path / "out.zarr"
    result = runner.invoke(app, ["convert", str(renamed), "-o", str(out)])
    assert result.exit_code == 0, _out(result)
    assert _read(out).shape == (5, 4)


def test_an_unrecognised_input_needs_from(tmp_path):
    plain = tmp_path / "plain.h5"
    with h5py.File(plain, "w") as handle:
        handle["x"] = np.arange(3)

    result = runner.invoke(app, ["convert", str(plain), "-o", str(tmp_path / "o.h5ad")])
    assert result.exit_code == 1
    assert "is HDF5, but no format this reads" in _out(result)
    assert "--from hdf5" in _out(result)

    # Named as a 10x file would be, it is still not one: content decides.
    result = runner.invoke(
        app, ["convert", str(plain), "-o", str(tmp_path / "o.h5ad"), "--from", "10x-h5"]
    )
    assert result.exit_code == 1
    assert "Not a 10x matrix" in _out(result)


def test_to_names_the_format_of_an_unfamiliar_extension(h5ad, tmp_path):
    out = tmp_path / "out.anndata"
    result = runner.invoke(app, ["convert", str(h5ad), "-o", str(out), "--to", "h5ad"])
    assert result.exit_code == 0, _out(result)
    assert _read(out.rename(tmp_path / "out.h5ad")).shape == (30, 12)


# ---------------------------------------------------------------------------
# refusing, and leaving nothing behind


@pytest.mark.parametrize(
    "extra,message",
    [
        (["-o", "{tmp}/o.h5ad", "--zarr-format", "2"], "--zarr-format does not apply"),
        (["-o", "{tmp}/o.zarr", "--zarr-format", "4"], "--zarr-format must be 2 or 3"),
        (["-o", "{tmp}/o.zarr", "--compression", "lzf"], "not available for zarr"),
        (["-o", "{tmp}/o.h5ad", "--compression", "zstd"], "not available for h5ad"),
        (["-o", "{tmp}/o.h5ad", "--to", "zarr"], "contradicts the output's extension"),
        (["-o", "{tmp}/o.data", "--to", "zarr"], "needs a name ending in .zarr"),
        (["-o", "{tmp}/o.data"], "Cannot tell the output format"),
        (["-o", "{tmp}/o.h5ad", "--to", "h5seurat"], "Unknown format 'h5seurat'"),
        (["-o", "{tmp}/o.h5ad", "--from", "h5seurat"], "Unknown format 'h5seurat'"),
        (["-o", "-"], "cannot go to stdout"),
        ([], "Output path is required"),
        (["-o", "{tmp}/o.h5ad", "--in-memory"], "--in-memory applies to `adata recast`"),
        (["-o", "{tmp}/o.h5ad", "-C", "64"], "--chunk applies to `adata recast`"),
        (["{tmp}/o.zarr"], "To write it, pass -o"),
    ],
)
def test_bad_arguments_are_refused_before_anything_is_written(
    h5ad, tmp_path, extra, message
):
    args = [a.replace("{tmp}", str(tmp_path)) for a in extra]
    before = sorted(p.name for p in tmp_path.iterdir())

    result = runner.invoke(app, ["convert", str(h5ad), *args])
    assert result.exit_code == 1, _out(result)
    assert message in _out(result)
    assert sorted(p.name for p in tmp_path.iterdir()) == before


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_existing_output_is_kept_unless_overwrite(h5ad, tmp_path, backend):
    out = _path(tmp_path, backend, "out")
    _write(ad.AnnData(np.zeros((2, 2), dtype="float32")), out, backend)

    result = runner.invoke(app, ["convert", str(h5ad), "-o", str(out)])
    assert result.exit_code == 1
    assert "already exists" in _out(result) and "--overwrite" in _out(result)
    assert _read(out).shape == (2, 2)

    args = ["convert", str(h5ad), "-o", str(out), "--overwrite"]
    if _version(backend):
        args += ["--zarr-format", str(_version(backend))]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, _out(result)
    assert _read(out).shape == (30, 12)
    assert [p.name for p in tmp_path.iterdir() if "adata-" in p.name] == []


@pytest.mark.parametrize("backend", ["h5ad", "zarr3"])
def test_converting_onto_the_input_is_refused(tmp_path, backend):
    """On Zarr this would empty the source before reading a single element."""
    source = _write(_object(), _path(tmp_path, backend, "in"), backend)
    result = runner.invoke(
        app, ["convert", str(source), "-o", str(source), "--overwrite"]
    )
    assert result.exit_code == 1
    assert "Output path is the input" in _out(result)
    assert _read(source).shape == (30, 12)


def _run_beside_a_fifo(fifo: Path, *args) -> str:
    """`adata` run as the command, in a process killed if it hangs on
    `fifo`: its exit code must be 1, and its stderr is returned."""
    import os
    import signal
    import subprocess

    proc = subprocess.Popen(
        [sys.executable, "-c", "from adata.cli import main; main()", *map(str, args)],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, start_new_session=True,
    )
    try:
        _, err = proc.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        try:  # let go of a reader still waiting on the FIFO
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            pass
        proc.wait()
        pytest.fail(f"adata {' '.join(map(str, args))} hung opening {fifo.name}")
    assert proc.returncode == 1, err
    return " ".join(err.split())


def test_an_external_link_is_refused_before_a_sniffer_follows_it(tmp_path):
    """F166: convert told an input's format before the HDF5 guard ran, and
    the loom sniffer opened /matrix through its external link: one to a
    FIFO hung the run for good, where the guard would have refused the
    link. The guard now runs on every input before anything else opens it.
    Run as the command, in a process that can be killed if it hangs."""
    import os

    fifo = tmp_path / "pipe.h5"
    os.mkfifo(fifo)
    src = tmp_path / "in.loom"
    with h5py.File(src, "w") as f:
        f["matrix"] = h5py.ExternalLink(str(fifo), "/m")
        f.create_group("row_attrs")
        f.create_group("col_attrs")
    err = _run_beside_a_fifo(fifo, "convert", src, "-o", tmp_path / "out.h5ad")
    assert "/matrix is an external link into another file" in err
    assert not (tmp_path / "out.h5ad").exists()


@pytest.mark.parametrize("where", ["matrix-of-a-folder", "source"])
def test_a_pipe_where_an_hdf5_file_is_read_is_refused(tmp_path, where):
    """F166: the guard looked at regular files only, so a pipe in a folder
    source where its matrix belongs, or given as the source, went
    unchecked, and the sniffer opening it to tell its format waited for
    ever. A file that is no regular file, where an HDF5 file is read, is
    refused before anything opens it."""
    import os

    from tests.conftest import write_visium_outs

    if where == "source":
        fifo = src = tmp_path / "pipe.h5ad"
    else:
        src = write_visium_outs(tmp_path / "run").outs
        fifo = src / "filtered_feature_bc_matrix.h5"
        fifo.unlink()
    os.mkfifo(fifo)
    err = _run_beside_a_fifo(fifo, "convert", src, "-o", tmp_path / "out.h5ad")
    assert f"'{fifo}' is not a regular file" in err
    assert not (tmp_path / "out.h5ad").exists()


def _folder_source(kind: str, tmp_path: Path):
    """A folder of outputs as the tool that writes it lays it out, and the
    counts its matrix holds."""
    from tests import conftest

    if kind == "visium":
        truth = conftest.write_visium_outs(tmp_path / "run")
        return truth.outs, truth.counts
    if kind == "xenium":
        truth = conftest.write_xenium_bundle(tmp_path / "xenium")
        return truth.bundle, truth.counts
    if kind == "parse":
        run = conftest.write_parse_run(tmp_path / "parse")
        return run.root, run.dge().counts
    counts = np.random.default_rng(0).poisson(1.0, (20, 5))
    folder = conftest.write_10x_mtx(
        tmp_path / "mtx", counts, barcodes=[f"c{i}-1" for i in range(20)],
        ids=[f"g{i}" for i in range(5)], names=[f"G{i}" for i in range(5)],
    )
    return folder, counts


@pytest.mark.parametrize("kind", ["visium", "xenium", "10x-mtx", "parse"])
def test_a_folder_source_is_checked_for_free_space(tmp_path, kind, monkeypatch):
    """F168: the free-space check ran only for a file or a Zarr source, so
    a Space Ranger outs/, a Xenium bundle, an MTX folder or a Parse run
    converted to .h5ad was written however little room the disk had, where
    a full disk can abort the HDF5 library past any cleanup. A folder is
    measured by the files its conversion reads, its matrix and tables:
    a BAM beside them, which no conversion reads, is not counted."""
    from collections import namedtuple

    import adata.util.staging as staging

    folder, counts = _folder_source(kind, tmp_path)
    (folder / "possorted_genome_bam.bam").write_bytes(bytes(8 << 20))
    usage = namedtuple("usage", "total used free")
    out = tmp_path / "out.h5ad"

    monkeypatch.setattr(staging.shutil, "disk_usage", lambda p: usage(10**12, 10**12 - 1, 1))
    result = runner.invoke(app, ["convert", str(folder), "-o", str(out)])
    assert result.exit_code == 1, _out(result)
    assert "Not enough free space" in _out(result) and "--no-space-check" in _out(result)
    assert not out.exists()

    # Room for what is read, not for the BAM.
    monkeypatch.setattr(staging.shutil, "disk_usage", lambda p: usage(10**12, 0, 4 << 20))
    result = runner.invoke(app, ["convert", str(folder), "-o", str(out)])
    assert result.exit_code == 0, _out(result)
    np.testing.assert_array_equal(_read(out).X.toarray(), counts)


def test_a_store_kept_as_links_is_measured_by_what_they_point_at(tmp_path, monkeypatch):
    """F168: a Zarr store whose files are links, as datalad, git-annex and
    DVC keep one, was measured by the size of its links, a few bytes each,
    so converting it to .h5ad was never refused for space. It is measured
    by the files the links point at."""
    import os
    from collections import namedtuple

    import adata.util.staging as staging

    obj = _object()
    src = _write(obj, tmp_path / "in.zarr", "zarr2")
    files = sorted(p for p in src.rglob("*") if p.is_file())
    held = sum(p.stat().st_size for p in files)
    objects = tmp_path / ".git" / "annex" / "objects"
    objects.mkdir(parents=True)
    for i, file in enumerate(files):
        kept = objects / f"key{i}"
        file.rename(kept)
        file.symlink_to(os.path.relpath(kept, file.parent))
    assert sum(p.lstat().st_size for p in files) < held // 4
    usage = namedtuple("usage", "total used free")
    out = tmp_path / "out.h5ad"

    monkeypatch.setattr(staging.shutil, "disk_usage", lambda p: usage(10**12, 0, held // 2))
    result = runner.invoke(app, ["convert", str(src), "-o", str(out)])
    assert result.exit_code == 1, _out(result)
    assert "Not enough free space" in _out(result)

    monkeypatch.setattr(staging.shutil, "disk_usage", lambda p: usage(10**12, 0, held * 2))
    result = runner.invoke(app, ["convert", str(src), "-o", str(out)])
    assert result.exit_code == 0, _out(result)
    back = _read(out)
    np.testing.assert_array_equal(back.X.toarray(), obj.X.toarray())
    assert list(back.obs_names) == list(obj.obs_names)


def test_the_estimate_walks_no_list_of_names(tmp_path):
    """F168: measuring the files a plan reads walked every list in it, an
    item at a time, the text importer's row names included: two million
    took 2.8 s and 75 MB before anything was written. A list whose first
    item is text or a number holds no path, and is not walked."""
    import dataclasses

    from adata.commands.convert import _named_files

    class Untouchable(list):
        def __iter__(self):
            raise AssertionError("a list of names was walked")

    @dataclasses.dataclass
    class Detail:
        matrix: Path
        names: list
        tables: list

    matrix, table = tmp_path / "matrix.h5", tmp_path / "cells.csv"
    matrix.write_bytes(b"m")
    table.write_bytes(b"t")
    detail = Detail(matrix, Untouchable(["cell_0", "cell_1"]), [table])
    assert sorted(_named_files(detail)) == sorted([matrix, table])


def test_a_failure_part_way_leaves_the_old_output_and_no_debris(
    h5ad, tmp_path, monkeypatch
):
    """The point of staging: whatever half got written is thrown away."""
    from adata.conversion import anndata_copy

    out = tmp_path / "out.zarr"
    _write(ad.AnnData(np.zeros((2, 2), dtype="float32")), out, "zarr3")

    real = anndata_copy.copy_tree

    def failing(src, dst, name, **kwargs):
        if name == "var":
            raise RuntimeError("disk full")
        return real(src, dst, name, **kwargs)

    monkeypatch.setattr(anndata_copy, "copy_tree", failing)
    result = runner.invoke(app, ["convert", str(h5ad), "-o", str(out), "--overwrite"])
    assert result.exit_code == 1
    assert "disk full" in _out(result)
    assert _read(out).shape == (2, 2), "the previous output must survive"
    assert _leftovers(tmp_path) == []


def test_a_stale_temporary_from_an_interrupted_run_is_reported(h5ad, tmp_path):
    (tmp_path / "out.adata-tmp.zarr").mkdir()
    result = runner.invoke(app, ["convert", str(h5ad), "-o", str(tmp_path / "out.zarr")])
    assert result.exit_code == 1
    assert "interrupted run" in _out(result)
    assert not (tmp_path / "out.zarr").exists()


# ---------------------------------------------------------------------------
# the old meaning: convert's matrix flags forward to recast until 1.0.0


def test_matrix_flags_forward_to_recast_with_a_warning(h5ad, tmp_path):
    old, new = tmp_path / "old.h5ad", tmp_path / "new.h5ad"

    result = runner.invoke(
        app, ["convert", str(h5ad), "X", "-o", str(old), "--dtype", "float64"]
    )
    assert result.exit_code == 0, _out(result)
    text = _out(result)
    assert "deprecated" in text and "'recast'" in text and "--dtype" in text

    result = runner.invoke(
        app, ["recast", str(h5ad), "X", "-o", str(new), "--dtype", "float64"]
    )
    assert result.exit_code == 0, _out(result)
    assert "deprecated" not in _out(result)

    got_old, got_new = _read(old).X, _read(new).X
    assert got_old.dtype == got_new.dtype == np.dtype("float64")
    assert np.array_equal(got_old.toarray(), got_new.toarray())


def test_forwarding_keeps_every_recast_flag(h5ad, tmp_path):
    """--all, --layout, --in-memory, -C and --zarr-format all still reach recast."""
    out = tmp_path / "out.zarr"
    result = runner.invoke(
        app,
        ["convert", str(h5ad), "--all", "-o", str(out), "--layout", "csc",
         "--in-memory", "-C", "16", "--zarr-format", "2"],
    )
    assert result.exit_code == 0, _out(result)
    got = _read(out)
    assert got.X.format == "csc" and got.raw.X.format == "csc"
    assert _zarr_format(out) == 2


def test_forwarding_works_in_place(h5ad):
    result = runner.invoke(
        app, ["convert", str(h5ad), "X", "--inplace", "--dtype", "float64"]
    )
    assert result.exit_code == 0, _out(result)
    assert _read(h5ad).X.dtype == np.dtype("float64")


@pytest.mark.parametrize(
    "extra", [["--to", "zarr"], ["--compression", "gzip"], ["--overwrite"]]
)
def test_format_flags_and_matrix_flags_do_not_mix(h5ad, tmp_path, extra):
    result = runner.invoke(
        app,
        ["convert", str(h5ad), "X", "-o", str(tmp_path / "o.zarr"),
         "--dtype", "float64", *extra],
    )
    assert result.exit_code == 1
    assert "cannot be combined" in _out(result) and "adata recast" in _out(result)


def test_forwarding_still_validates_like_recast(h5ad, tmp_path):
    result = runner.invoke(app, ["convert", str(h5ad), "X", "--dtype", "float64"])
    assert result.exit_code == 1
    assert "Output file is required" in _out(result)

    result = runner.invoke(
        app, ["convert", str(h5ad), "X", "-o", str(tmp_path / "o.h5ad"), "--layout", "coo"]
    )
    assert result.exit_code == 1
    assert "--layout must be one of" in _out(result)


# ---------------------------------------------------------------------------
# whichever click typer brings


def _foreign_parameter_sources(monkeypatch) -> None:
    """Answer `get_parameter_source` with an enum that is not click's own.

    typer 0.26 and later carry their own copy of click, so on a fresh
    install this is the enum convert sees.
    """
    import enum

    import typer

    foreign = enum.Enum(
        "ParameterSource", "COMMANDLINE ENVIRONMENT DEFAULT DEFAULT_MAP PROMPT"
    )
    owner = next(
        cls for cls in typer.Context.__mro__ if "get_parameter_source" in vars(cls)
    )
    original = owner.get_parameter_source

    def get_parameter_source(self, name):
        source = original(self, name)
        return None if source is None else foreign[source.name]

    monkeypatch.setattr(owner, "get_parameter_source", get_parameter_source)


def test_convert_works_when_click_cannot_be_imported(h5ad, tmp_path, monkeypatch):
    """F004: `_given` imported click, which typer 0.26 and later no longer
    install, so every convert on a fresh install died with a traceback."""
    monkeypatch.setitem(sys.modules, "click", None)
    monkeypatch.setitem(sys.modules, "click.core", None)
    out = tmp_path / "out.zarr"

    result = runner.invoke(app, ["convert", str(h5ad), "-o", str(out)])

    assert result.exit_code == 0, _out(result)
    assert np.array_equal(_read(out).X.toarray(), _read(h5ad).X.toarray())


def test_convert_sees_only_typed_flags_whatever_enum_typer_uses(
    h5ad, tmp_path, monkeypatch
):
    """F005: with typer's own enum, no source equalled click's DEFAULT, so
    every flag looked typed and every convert was refused as mixing format
    flags with matrix flags the user never gave."""
    _foreign_parameter_sources(monkeypatch)
    out = tmp_path / "out.zarr"

    result = runner.invoke(app, ["convert", str(h5ad), "-o", str(out)])
    assert result.exit_code == 0, _out(result)
    assert np.array_equal(_read(out).X.toarray(), _read(h5ad).X.toarray())

    # Typed flags are still seen: the old spelling forwards to recast...
    result = runner.invoke(
        app, ["convert", str(h5ad), "X", "-o", str(tmp_path / "r.h5ad"),
              "--dtype", "float64"],
    )
    assert result.exit_code == 0, _out(result)
    assert "deprecated" in _out(result) and "--dtype" in _out(result)
    assert _read(tmp_path / "r.h5ad").X.dtype == np.dtype("float64")

    # ...and naming both kinds is still refused, listing only what was typed.
    result = runner.invoke(
        app, ["convert", str(h5ad), "X", "-o", str(tmp_path / "o.zarr"),
              "--dtype", "float64", "--to", "zarr"],
    )
    assert result.exit_code == 1
    assert "Error: --to cannot be combined with --dtype:" in _out(result)
