"""Tests for `adata convert` of Xenium output bundles.

Fixtures are written as Xenium Onboard Analysis writes its bundle (see
conftest): XOA 1's numbered cells and later versions' named ones, the cell
table in the matrix's order or shuffled, with cells the matrix lacks, and
analysis/ with gaps. What anndata reads back is checked against what each
fixture was built from.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from adata.cli import app
from tests.conftest import write_xenium_bundle

ad = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")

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


def _refused(*args) -> str:
    result = _convert(*args)
    assert result.exit_code == 1, _out(result)
    return _out(result)


def _check_cells(adata, truth) -> None:
    assert list(adata.obs_names) == truth.cell_ids
    for name, values in truth.columns.items():
        got = adata.obs[name]
        if name == "segmentation_method":
            assert isinstance(got.dtype, pd.CategoricalDtype)
            assert got.astype(str).tolist() == list(values)
        else:
            np.testing.assert_allclose(got.to_numpy(dtype=float), values.astype(float), err_msg=name)
    np.testing.assert_allclose(adata.obsm["spatial"], truth.spatial)
    np.testing.assert_array_equal(adata.X.toarray(), truth.counts)


# ---------------------------------------------------------------------------
# the mapping


@pytest.mark.parametrize("ids", ["int", "string"])
@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_cells_centroids_and_analysis_land_where_spatialdata_io_puts_them(tmp_path, ids, suffix):
    truth = write_xenium_bundle(tmp_path / "xenium", ids=ids)
    out = tmp_path / f"out{suffix}"

    result = _ok(truth.bundle, "-o", out)

    assert "Xenium →" in _out(result)
    assert "analysis: clusters, X_umap" in _out(result)
    adata = _read(out)
    _check_cells(adata, truth)
    assert adata.obs["transcript_counts"].dtype == np.int64
    assert list(adata.obs.columns) == [*truth.columns, "graphclust"]
    assert isinstance(adata.obs["graphclust"].dtype, pd.CategoricalDtype)
    assert adata.obs["graphclust"].astype(str).tolist() == list(truth.clusters)
    np.testing.assert_allclose(adata.obsm["X_umap"], truth.umap)
    assert adata.var["feature_types"].tolist()[-1] == "Negative Control Probe"


def test_a_cell_table_in_another_order_is_written_in_the_matrix_s(tmp_path):
    truth = write_xenium_bundle(tmp_path / "xenium", shuffled=True)
    _ok(truth.bundle, "-o", tmp_path / "out.h5ad")
    _check_cells(_read(tmp_path / "out.h5ad"), truth)


def test_cells_the_matrix_lacks_are_left_out_with_their_categories(tmp_path):
    truth = write_xenium_bundle(tmp_path / "xenium", extra_cells=4, shuffled=True)

    result = _ok(truth.bundle, "-o", tmp_path / "out.h5ad")

    assert "4 cells of cells.csv.gz are not in the matrix; they are left out" in _out(result)
    adata = _read(tmp_path / "out.h5ad")
    _check_cells(adata, truth)
    assert "Imported cell segmentation" not in adata.obs["segmentation_method"].cat.categories


def test_cells_missing_from_the_analysis_are_left_empty(tmp_path):
    truth = write_xenium_bundle(tmp_path / "xenium", missing_in_analysis=3)

    result = _ok(truth.bundle, "-o", tmp_path / "out.h5ad")

    assert "3 cells have no clusters or X_umap in analysis/" in _out(result)
    adata = _read(tmp_path / "out.h5ad")
    assert adata.obs["graphclust"].isna().sum() == 3
    assert adata.obs["graphclust"].astype(object).fillna("").tolist() == list(truth.clusters)
    np.testing.assert_allclose(adata.obsm["X_umap"], truth.umap)


def test_no_analysis_is_a_warning(tmp_path):
    truth = write_xenium_bundle(tmp_path / "xenium", analysis=False)
    result = _ok(truth.bundle, "-o", tmp_path / "out.h5ad")
    assert "No analysis/ or analysis.tar.gz" in _out(result)
    adata = _read(tmp_path / "out.h5ad")
    assert "graphclust" not in adata.obs and "X_umap" not in adata.obsm


def test_the_analysis_is_read_from_the_archive_xenium_ships_it_in(tmp_path):
    """Xenium packs analysis/ as analysis.tar.gz, so a bundle as downloaded
    has no analysis/ folder at all."""
    truth = write_xenium_bundle(tmp_path / "xenium", missing_in_analysis=2)
    shutil.make_archive(str(truth.bundle / "analysis"), "gztar", truth.bundle, "analysis")
    shutil.rmtree(truth.bundle / "analysis")

    result = _ok(truth.bundle, "-o", tmp_path / "out.h5ad")

    assert "analysis: clusters, X_umap" in _out(result)
    adata = _read(tmp_path / "out.h5ad")
    assert adata.obs["graphclust"].astype(object).fillna("").tolist() == list(truth.clusters)
    np.testing.assert_allclose(adata.obsm["X_umap"], truth.umap)


@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_a_packed_analysis_converts_into_a_folder_that_does_not_exist_yet(tmp_path, suffix):
    """F112: the archive was unpacked beside the output while planning,
    before anything had made the output's folder, so the conversion failed
    with '[Errno 2] No such file or directory: .../.adata-xenium-...', a
    path the user never chose. Other conversions make the folder, and this
    one now does too: the archive is unpacked in the nearest folder that
    exists, and nothing is left there."""
    truth = write_xenium_bundle(tmp_path / "xenium")
    shutil.make_archive(str(truth.bundle / "analysis"), "gztar", truth.bundle, "analysis")
    shutil.rmtree(truth.bundle / "analysis")
    out = tmp_path / "new" / "deeper" / f"out{suffix}"

    result = _ok(truth.bundle, "-o", out)

    assert "analysis: clusters, X_umap" in _out(result)
    adata = _read(out)
    assert adata.obs["graphclust"].astype(object).fillna("").tolist() == list(truth.clusters)
    np.testing.assert_allclose(adata.obsm["X_umap"], truth.umap)
    assert not list(tmp_path.rglob(".adata-xenium-*")), "the unpacked tables are left behind"


def test_an_archive_that_cannot_be_unpacked_beside_the_output_is_refused_by_name(tmp_path, monkeypatch):
    """F112: a folder that cannot take the unpacked tables is named, with
    why, rather than as a bare Errno about a temporary path. (F169: it is
    unpacked while writing now, in the folder staging made, which the
    refusal leaves empty.)"""
    import tempfile

    truth = write_xenium_bundle(tmp_path / "xenium")
    shutil.make_archive(str(truth.bundle / "analysis"), "gztar", truth.bundle, "analysis")
    shutil.rmtree(truth.bundle / "analysis")

    def unwritable(*args, **kwargs):
        raise PermissionError(13, "Permission denied", str(kwargs.get("dir")))

    monkeypatch.setattr(tempfile, "mkdtemp", unwritable)
    out = tmp_path / "new" / "out.h5ad"
    message = _refused(truth.bundle, "-o", out)
    assert "Cannot unpack analysis.tar.gz in" in message and "Permission denied" in message
    assert "Errno" not in message
    assert not out.parent.exists() or not list(out.parent.iterdir())


def test_an_archive_cannot_write_outside_its_temporary_folder(tmp_path):
    """Members are copied to paths built from the names this wants, never
    extracted where the archive says."""
    import io
    import tarfile

    truth = write_xenium_bundle(tmp_path / "xenium", analysis=False)
    with tarfile.open(truth.bundle / "analysis.tar.gz", "w:gz") as tar:
        data = b"Barcode,Cluster\n"
        info = tarfile.TarInfo("../../escaped.csv")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    _ok(truth.bundle, "-o", tmp_path / "out.h5ad")
    assert not list(tmp_path.rglob("escaped.csv"))


def _packed(truth) -> Path:
    shutil.make_archive(str(truth.bundle / "analysis"), "gztar", truth.bundle, "analysis")
    shutil.rmtree(truth.bundle / "analysis")
    return truth.bundle / "analysis.tar.gz"


def _run_as_the_command(*args):
    """`adata`, run as the command is: a failed run ends in `os._exit`,
    which runs no finalizer."""
    import subprocess
    import sys

    return subprocess.run(
        [sys.executable, "-c", "from adata.cli import main; main()", *map(str, args)],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300,
    )


def test_a_refused_conversion_unpacks_nothing(tmp_path, monkeypatch):
    """F169: planning unpacked analysis.tar.gz beside the output before
    convert checked the output, into a folder only a finalizer removed; run
    as the command, a refusal ends in `os._exit`, which runs none, so an
    output that existed already (no --overwrite) left .adata-xenium-*
    behind. Planning now only lists the archive."""
    from adata.conversion import xenium

    truth = write_xenium_bundle(tmp_path / "xenium")
    _packed(truth)
    out = tmp_path / "out" / "out.h5ad"
    out.parent.mkdir()
    out.write_bytes(b"")

    done = _run_as_the_command("convert", truth.bundle, "-o", out)
    assert done.returncode == 1, done.stderr
    assert "already exists" in " ".join(done.stderr.split())
    assert sorted(p.name for p in out.parent.iterdir()) == ["out.h5ad"]
    assert not list(tmp_path.rglob(".adata-xenium-*"))

    unpacked = []
    real = xenium._unpacked
    monkeypatch.setattr(xenium, "_unpacked", lambda *a: unpacked.append(a) or real(*a))
    _refused(truth.bundle, "-o", out)
    assert unpacked == [], "a refusal unpacked the archive"


def test_a_conversion_failing_after_the_unpack_leaves_nothing(tmp_path):
    """F169: a failure once the tables were unpacked -- here a clusters
    table with no Cluster column, found when the archive is read while
    writing -- left .adata-xenium-* behind as well. The folder is removed
    as the write ends, however it ends."""
    truth = write_xenium_bundle(tmp_path / "xenium")
    clusters = truth.bundle / "analysis/clustering/gene_expression_graphclust/clusters.csv"
    clusters.write_text(clusters.read_text().replace("Barcode,Cluster", "Barcode,cluster", 1))
    _packed(truth)
    out = tmp_path / "out" / "out.h5ad"

    done = _run_as_the_command("convert", truth.bundle, "-o", out)
    assert done.returncode == 1, done.stderr
    assert "clusters.csv in analysis has no Cluster column" in " ".join(done.stderr.split())
    assert not out.exists()
    assert not out.parent.exists() or list(out.parent.iterdir()) == []
    assert not list(tmp_path.rglob(".adata-xenium-*"))


def test_the_free_space_check_counts_the_tables_an_archive_unpacks(tmp_path, monkeypatch):
    """F169, F168: the unpacked tables take room beside the output while
    it is written, which the free-space check did not count: they are
    measured from the archive's own headers, as tarfile lists them."""
    import tarfile
    from collections import namedtuple

    import adata.util.staging as staging
    from adata.commands.convert import _source_bytes
    from adata.conversion.base import Options
    from adata.conversion.xenium import XeniumImport

    truth = write_xenium_bundle(tmp_path / "xenium")
    archive = _packed(truth)
    out = tmp_path / "out.h5ad"
    with tarfile.open(archive) as tar:
        unpacked = sum(m.size for m in tar if m.isfile() and m.name.endswith(".csv"))
    plan = XeniumImport().plan(truth.bundle, out, "xenium", "h5ad", Options())
    assert plan.detail.unpacked_bytes == unpacked > 0
    needed = _source_bytes(truth.bundle, plan)
    read = sum(
        (truth.bundle / name).stat().st_size
        for name in ("cell_feature_matrix.h5", "cells.csv.gz", "analysis.tar.gz")
    )
    assert needed == read + unpacked

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(staging.shutil, "disk_usage", lambda p: usage(10**12, 0, needed - 1))
    assert "Not enough free space" in _refused(truth.bundle, "-o", out)
    monkeypatch.setattr(staging.shutil, "disk_usage", lambda p: usage(10**12, 0, needed))
    _ok(truth.bundle, "-o", out)
    adata = _read(out)
    assert adata.obs["graphclust"].astype(object).fillna("").tolist() == list(truth.clusters)
    np.testing.assert_allclose(adata.obsm["X_umap"], truth.umap)


def test_a_bundle_named_by_its_matrix_is_measured_as_a_whole(tmp_path):
    """F168, F169: a Xenium bundle named by its cell_feature_matrix.h5, as
    `--from xenium` takes it, was measured as that file alone: its cell
    table, its archive and the tables unpacked from it went uncounted."""
    from adata.commands.convert import _source_bytes
    from adata.conversion.base import Options
    from adata.conversion.xenium import XeniumImport

    truth = write_xenium_bundle(tmp_path / "xenium")
    _packed(truth)
    out = tmp_path / "out.h5ad"
    matrix = truth.bundle / "cell_feature_matrix.h5"
    whole = _source_bytes(truth.bundle, XeniumImport().plan(truth.bundle, out, "xenium", "h5ad", Options()))
    named = _source_bytes(matrix, XeniumImport().plan(matrix, out, "xenium", "h5ad", Options()))
    assert named == whole > matrix.stat().st_size


def test_feature_type_keeps_the_cells_and_their_positions(tmp_path):
    truth = write_xenium_bundle(tmp_path / "xenium")
    _ok(truth.bundle, "-o", tmp_path / "out.h5ad", "--feature-type", "Gene Expression")
    adata = _read(tmp_path / "out.h5ad")
    assert adata.n_vars == 4
    np.testing.assert_allclose(adata.obsm["spatial"], truth.spatial)


def test_a_bundle_is_xenium_not_a_mtx_layout(tmp_path):
    """A Xenium bundle holds cell_feature_matrix/ as a MEX folder too, which
    the 10x-mtx sniffer could take for the folder to read."""
    truth = write_xenium_bundle(tmp_path / "xenium")
    mex = truth.bundle / "cell_feature_matrix"
    mex.mkdir()
    for file in ("matrix.mtx.gz", "barcodes.tsv.gz", "features.tsv.gz"):
        (mex / file).write_bytes(b"")
    assert "Xenium →" in _out(_ok(truth.bundle, "-o", tmp_path / "out.h5ad"))


# ---------------------------------------------------------------------------
# refusals, each before anything is written


def test_a_cell_missing_from_the_table_is_refused(tmp_path):
    truth = write_xenium_bundle(tmp_path / "xenium")
    path = truth.bundle / "cells.csv.gz"
    import gzip

    lines = gzip.decompress(path.read_bytes()).decode().splitlines()
    path.write_bytes(gzip.compress(("\n".join(lines[:-1]) + "\n").encode()))

    message = _refused(truth.bundle, "-o", tmp_path / "out.h5ad")

    assert "1 of the matrix's 15 barcodes have no row in cells.csv.gz" in message
    assert not list(tmp_path.glob("out*"))


def test_a_bundle_with_only_parquet_cells_says_so(tmp_path):
    truth = write_xenium_bundle(tmp_path / "xenium")
    (truth.bundle / "cells.csv.gz").rename(truth.bundle / "cells.parquet")
    assert "has cells.parquet only, which is not read yet" in _refused(truth.bundle, "-o", tmp_path / "out.h5ad")


@pytest.mark.parametrize("flag", [["--unfiltered"], ["--library-id", "x"], ["--no-images"]])
def test_visium_s_flags_do_not_apply(tmp_path, flag):
    truth = write_xenium_bundle(tmp_path / "xenium")
    message = _refused(truth.bundle, "-o", tmp_path / "out.h5ad", *flag)
    assert "does not apply when converting xenium to h5ad" in message


@pytest.mark.parametrize("shuffled", [False, True])
def test_a_table_in_the_matrix_s_order_is_written_straight_through(tmp_path, shuffled):
    """Xenium writes cells.csv.gz in the matrix's order; only a table in
    another order should pay for the scatter's scratch copy."""
    from adata.conversion import Options
    from adata.conversion.xenium import XeniumImport

    truth = write_xenium_bundle(tmp_path / "xenium", shuffled=shuffled)
    plan = XeniumImport().plan(truth.bundle, tmp_path / "out.h5ad", "xenium", "h5ad", Options())
    assert (plan.detail.cells.join.target is None) is not shuffled


def _rewrite(path: Path, edit) -> None:
    path.write_text(edit(path.read_text()))


def test_clusters_matching_no_cell_are_refused_as_another_run_s(tmp_path):
    """Planned as 'every cell left empty', then crashed the h5ad write."""
    truth = write_xenium_bundle(tmp_path / "xenium")
    clusters = truth.bundle / "analysis/clustering/gene_expression_graphclust/clusters.csv"
    _rewrite(clusters, lambda text: text.replace("-1,", "-2,"))
    message = _refused(truth.bundle, "-o", tmp_path / "out.h5ad")
    assert "has a row for none of the matrix's 15 barcodes" in message


def test_a_clusters_table_without_its_column_is_refused_before_writing(tmp_path):
    """It used to fail inside the write, after staging began."""
    truth = write_xenium_bundle(tmp_path / "xenium")
    clusters = truth.bundle / "analysis/clustering/gene_expression_graphclust/clusters.csv"
    _rewrite(clusters, lambda text: text.replace("Barcode,Cluster", "Barcode,cluster", 1))
    assert "clusters.csv in analysis has no Cluster column" in _refused(truth.bundle, "-o", tmp_path / "out.h5ad")
    assert not list(tmp_path.glob("out*"))


def test_a_missing_centroid_is_nan_and_a_word_is_refused(tmp_path):
    import gzip

    truth = write_xenium_bundle(tmp_path / "xenium")
    path = truth.bundle / "cells.csv.gz"
    lines = gzip.decompress(path.read_bytes()).decode().splitlines()
    fields = lines[1].split(",")
    fields[1] = "NA"
    path.write_bytes(gzip.compress(("\n".join([lines[0], ",".join(fields), *lines[2:]]) + "\n").encode()))
    _ok(truth.bundle, "-o", tmp_path / "out.h5ad")
    assert np.isnan(_read(tmp_path / "out.h5ad").obsm["spatial"][0, 0])

    fields[1] = "left"
    path.write_bytes(gzip.compress(("\n".join([lines[0], ",".join(fields), *lines[2:]]) + "\n").encode()))
    assert "x_centroid holds values that are not numbers" in _refused(truth.bundle, "-o", tmp_path / "out2.h5ad")


def test_clusters_of_cells_the_matrix_lacks_leave_no_category(tmp_path):
    truth = write_xenium_bundle(tmp_path / "xenium")
    clusters = truth.bundle / "analysis/clustering/gene_expression_graphclust/clusters.csv"
    _rewrite(clusters, lambda text: text + "zzzzzzzz-1,99\n")
    _ok(truth.bundle, "-o", tmp_path / "out.h5ad")
    assert "99" not in _read(tmp_path / "out.h5ad").obs["graphclust"].cat.categories


def test_an_archive_without_the_tables_says_so(tmp_path):
    """Its empty unpacked folder passed for an analysis folder, and the
    import went ahead without a word."""
    import tarfile

    truth = write_xenium_bundle(tmp_path / "xenium")
    shutil.rmtree(truth.bundle / "analysis")
    with tarfile.open(truth.bundle / "analysis.tar.gz", "w:gz") as tar:
        tar.add(truth.bundle / "experiment.xenium", arcname="outs/other.txt")
    assert "holds none of the clustering, UMAP or PCA tables" in _out(_ok(truth.bundle, "-o", tmp_path / "out.h5ad"))
    assert not list(tmp_path.glob(".adata-xenium-*"))


def test_from_xenium_names_the_matrix_not_another_file(tmp_path):
    """Any file was taken for its folder, and the matrix beside it read."""
    truth = write_xenium_bundle(tmp_path / "xenium")
    message = _refused(truth.bundle / "cells.csv.gz", "-o", tmp_path / "out.h5ad", "--from", "xenium")
    assert "give its folder, or its cell_feature_matrix.h5" in message


@pytest.mark.perf
def test_barcodes_are_read_a_byte_budget_at_a_time(tmp_path, monkeypatch):
    """F219, in the Xenium converter, which reads a 10x matrix's barcodes
    itself for its obs index: it read them 262,144 a block whatever their
    stored width. It reads them through the 10x reader's `barcode_blocks`,
    as many as `TEXT_BYTES` holds, and writes the names h5py reads."""
    import h5py

    from adata.conversion import xenium
    from adata.elements import read as er
    from adata.storage import open_store
    from tests.conftest import write_10x_h5
    from tests.perf_counters import count_io

    n = 300
    barcodes = [f"aaaa{i:06d}-1" for i in range(n)]
    path = write_10x_h5(
        tmp_path / "cell_feature_matrix.h5", np.ones((n, 2), dtype=np.int32),
        barcodes=barcodes, ids=["a", "b"], names=["A", "B"], types=["Gene Expression"] * 2,
    )
    with h5py.File(path, "a") as f:  # in chunks the budget holds, as Cell Ranger's are
        values = f["matrix/barcodes"][...]
        del f["matrix/barcodes"]
        f["matrix"].create_dataset("barcodes", data=values, chunks=(8,), compression="gzip")
    monkeypatch.setattr(er, "TEXT_BYTES", 256)
    with h5py.File(path, "r") as f, open_store(tmp_path / "out.h5ad", "w") as store:
        as_stored = [v.decode() for v in f["matrix/barcodes"][...]]
        with count_io() as io:
            xenium._write_obs_index(store.root, f["matrix"])
    assert 0 < io.largest_by_name["/matrix/barcodes"] <= 256
    with h5py.File(tmp_path / "out.h5ad", "r") as f:
        assert [v.decode() for v in f["obs/_index"][...]] == as_stored


@pytest.mark.perf
@pytest.mark.parametrize("fmt", ["h5ad", "zarr2", "zarr3"])
@pytest.mark.parametrize("shuffled", [False, True], ids=["in-order", "shuffled"])
def test_the_cell_table_is_written_a_whole_chunk_at_a_time(tmp_path, monkeypatch, fmt, shuffled):
    """F228: `write_rows` assigned each block of the cell table straight
    to `obsm/spatial` and the obs columns, so each block decoded and
    encoded the chunk it landed in again: `obsm/spatial` of 120,000 cells
    converted to Zarr v3 was encoded 3.2 times over. A table in another
    order went through `RowScatter`, whose output blocks were written
    the same way. Both are written through `RowWriter` now, each chunk
    once; an h5ad's columns stay contiguous."""
    import functools

    from adata.conversion import spatial
    from adata.storage import open_store
    from tests.perf_counters import arrays_in, count_io, encoded_once

    # A table read about 40 rows at a time, and scattered 500 at a time,
    # into arrays of a chunk or two each.
    blocks = spatial.iter_table_blocks
    monkeypatch.setattr(spatial, "iter_table_blocks", lambda scan: blocks(scan, block_bytes=4 << 10))
    monkeypatch.setattr(spatial, "RowScatter", functools.partial(spatial.RowScatter, row_step=500))
    truth = write_xenium_bundle(
        tmp_path / "xenium", n_cells=2_000, shuffled=shuffled, missing_in_analysis=7
    )
    out = tmp_path / ("out.h5ad" if fmt == "h5ad" else "out.zarr")
    extra = [] if fmt == "h5ad" else ["--zarr-format", fmt[-1]]
    with count_io() as io:
        _ok(truth.bundle, "-o", out, *extra)

    with open_store(out, "r") as store:
        checked = 0
        for group in ("obs", "obsm"):
            for key, array in arrays_in(store.root[group]):
                if key.endswith("categories"):
                    continue  # written whole
                once = encoded_once(array)
                if fmt == "h5ad":
                    assert once is None, f"{group}/{key} is chunked: an h5ad's stays contiguous"
                    continue
                name = next(k for k in io.encoded_by_name if k.strip("/") == f"{group}/{key}")
                assert io.encoded_by_name[name] == once, (
                    f"{group}/{key} encoded {io.encoded_by_name[name] / once:.1f} times its units"
                )
                checked += 1
        assert fmt == "h5ad" or checked >= 8, "spatial, umap, the codes and the columns"
    adata = _read(out)
    _check_cells(adata, truth)
    assert adata.obs["graphclust"].astype(object).fillna("").tolist() == list(truth.clusters)
    np.testing.assert_allclose(adata.obsm["X_umap"], truth.umap)
