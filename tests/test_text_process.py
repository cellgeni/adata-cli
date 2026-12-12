"""Benchmark process prototypes must keep CLI text and staged failure behavior."""

from contextlib import closing
import gzip
import multiprocessing as mp
import os

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from typer.testing import CliRunner

from adata.cli import app
from adata.elements import spec, write as ew
from adata.storage import open_store
from adata.util import workers
from adata.util.staging import Terminated
from benchmarks.lustre import text_process as probe
from benchmarks.lustre import measure_tree

runner = CliRunner()


@pytest.fixture(autouse=True)
def cpus(monkeypatch):
    monkeypatch.setattr(workers, "available_cpus", lambda: 8)


def _csv_source(path):
    obs = pd.DataFrame({
        "decimal": np.array([0.1, np.nan, -0.0, 1e20] * 3, dtype=np.float32),
        "integer": np.array([2**64 - 1, 0, 2**63, 7] * 3, dtype=np.uint64),
        "category": pd.Categorical(["café", 'a,"b', None, "line\nbreak"] * 3),
        "nullable": pd.array([1, None, -3, 7] * 3, dtype="Int64"),
        "bool": pd.array([True, None, False, True] * 3, dtype="boolean"),
    }, index=[f"cell,{i}" for i in range(12)])
    ad.AnnData(sparse.csr_matrix(np.ones((12, 4))), obs=obs).write_h5ad(path)


@pytest.mark.parametrize("processes", [1, 3])
def test_csv_processes_match_the_cli_byte_for_byte(tmp_path, processes):
    source, reference, output = (tmp_path / name for name in ["in.h5ad", "ref.csv", "out.csv"])
    _csv_source(source)
    result = runner.invoke(app, ["export", "dataframe", str(source), "obs", "-o", str(reference), "--threads", "1"])
    assert result.exit_code == 0, result.output
    probe.run(source, "obs", output, processes=processes, chunk=3)
    assert output.read_bytes() == reference.read_bytes()
    assert not list(tmp_path.glob("*adata-*"))


@pytest.mark.parametrize("layout", ["csr", "csc"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("gzipped", [False, True])
def test_fractional_mtx_processes_keep_the_cli_block_format(tmp_path, layout, dtype, gzipped):
    source = tmp_path / "in.h5ad"
    suffix = ".mtx.gz" if gzipped else ".mtx"
    reference, output = tmp_path / ("ref" + suffix), tmp_path / ("out" + suffix)
    values = np.array([1e10] * 12 + [0.1, 0.0, -0.0, 1.5] * 6, dtype=dtype).reshape(9, 4)
    ad.AnnData(getattr(sparse, layout + "_matrix")(values)).write_h5ad(source)
    result = runner.invoke(app, ["export", "sparse", str(source), "X", "-o", str(reference),
                                 "--threads", "1", "--chunk", "3"])
    assert result.exit_code == 0, result.output
    probe.run(source, "X", output, mode="mtx", processes=3, chunk=3)
    read = lambda path: gzip.decompress(path.read_bytes()) if gzipped else path.read_bytes()
    assert read(output) == read(reference)


def test_a_child_refusal_keeps_the_existing_output_and_closes_processes(tmp_path):
    source, output = tmp_path / "in.h5ad", tmp_path / "out.csv"
    with open_store(source, "w") as store:
        obs = ew.write_dataframe_header(store.root, "obs", ["a", "b"], ["invalid"])
        ew.write_dense(obs, "invalid", np.ones((2, 3)))
    output.write_bytes(b"existing output")
    before = {p.pid for p in mp.active_children()}
    with pytest.raises(RuntimeError, match="one-dimensional"):
        probe.run(source, "obs", output, processes=3, chunk=1)
    assert output.read_bytes() == b"existing output"
    assert not list(tmp_path.glob("*adata-*"))
    assert {p.pid for p in mp.active_children()} == before


def test_changed_input_identity_is_refused_across_worker_opens(tmp_path, monkeypatch):
    source, output = tmp_path / "in.h5ad", tmp_path / "out.csv"
    _csv_source(source)
    output.write_bytes(b"existing output")
    original = probe.process_blocks

    def changed(*args, **kwargs):
        info = source.stat()
        os.utime(source, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000))
        yield from original(*args, **kwargs)

    monkeypatch.setattr(probe, "process_blocks", changed)
    with pytest.raises(RuntimeError, match="input changed"):
        probe.run(source, "obs", output, processes=2, chunk=3)
    assert output.read_bytes() == b"existing output"
    assert not list(tmp_path.glob("*adata-*"))


def test_closing_early_terminates_pending_processes_and_restores_environment(tmp_path, monkeypatch):
    source = tmp_path / "in.h5ad"
    _csv_source(source)
    monkeypatch.setenv("ADATA_THREADS", "7")
    before = {p.pid for p in mp.active_children()}
    jobs = (("obs", ["_index", "decimal"], lo, lo + 1) for lo in range(12))
    with closing(probe.process_blocks(jobs, source=source, expected=probe.stamp(source), mode="csv",
                                      processes=3, budget=8 << 20, gzipped=False)) as blocks:
        assert next(blocks)
    assert {p.pid for p in mp.active_children()} == before
    assert os.environ["ADATA_THREADS"] == "7"


@pytest.mark.parametrize("failure", [KeyboardInterrupt, Terminated, BrokenPipeError])
def test_interruptions_during_writing_settle_children_before_staging_exits(tmp_path, monkeypatch, failure):
    source, output = tmp_path / "in.h5ad", tmp_path / "out.csv"
    _csv_source(source)
    output.write_bytes(b"existing output")
    original, before = probe.process_blocks, {p.pid for p in mp.active_children()}

    def interrupted(*args, **kwargs):
        with closing(original(*args, **kwargs)) as blocks:
            yield next(blocks)
            raise failure(143 if failure is Terminated else "stopped")

    monkeypatch.setattr(probe, "process_blocks", interrupted)
    with pytest.raises(failure):
        probe.run(source, "obs", output, processes=3, chunk=1)
    assert output.read_bytes() == b"existing output"
    assert not list(tmp_path.glob("*adata-*"))
    assert {p.pid for p in mp.active_children()} == before


@pytest.mark.perf
def test_category_reads_depend_on_the_row_block_not_the_dictionary(tmp_path, monkeypatch):
    path = tmp_path / "categories.h5"
    with h5py.File(path, "w") as root:
        frame = ew.write_dataframe_header(root, "obs", ["a", "b"], ["label"])
        category = frame.create_group("label")
        spec.set_encoding(category, spec.CATEGORICAL)
        category.create_dataset("codes", data=np.array([0, 999_999], dtype=np.int32))
        labels = category.create_dataset("categories", shape=(1_000_000,), dtype="S16", chunks=(128,), fillvalue=b"unused")
        labels[0], labels[-1] = b"first", b"last"
    original, reads = h5py.Dataset.__getitem__, []

    def get(dataset, selection):
        values = original(dataset, selection)
        if dataset.name.endswith("categories"):
            reads.append(np.asarray(values).size)
        return values

    monkeypatch.setattr(h5py.Dataset, "__getitem__", get)
    with h5py.File(path, "r") as root:
        result = probe.csv_block(root, ("obs", ["label"], 0, 2), 8 << 20)
    assert result == b"first\nlast\n"
    assert reads == [2]


def test_a_block_past_its_budget_is_refused_and_leaves_no_output(tmp_path):
    source, output = tmp_path / "in.h5ad", tmp_path / "out.mtx"
    ad.AnnData(sparse.csr_matrix(np.ones((2, 2000)))).write_h5ad(source)
    with pytest.raises(ValueError, match="matrix block exceeds"):
        probe.run(source, "X", output, mode="mtx", chunk=1, processes=1, budget=1 << 20)
    assert not output.exists()
    assert not list(tmp_path.glob("*adata-*"))


def test_output_aliases_are_refused_before_a_process_can_open_the_input(tmp_path, monkeypatch):
    source = tmp_path / "in.h5ad"
    _csv_source(source)
    monkeypatch.setattr(probe, "open_store", lambda *a, **k: pytest.fail("opened aliased output"))
    with pytest.raises(ValueError):
        probe.run(source, "obs", source)


def test_memory_samples_sum_the_concurrent_tree_and_exclude_unrelated_processes():
    rows = [(10, 1, 100), (11, 10, 200), (12, 10, 300), (13, 11, 400), (14, 1, 10000)]
    assert measure_tree.process_tree(rows, 10) == (1000 * 1024, 4)
    assert measure_tree.process_tree(rows, 99) == (0, 0)


def test_the_tree_measurer_drains_verbose_output_and_records_command_failure(tmp_path):
    import sys

    log = tmp_path / "run.log"
    command = [sys.executable, "-c", "import sys; sys.stderr.write('x' * 1000000); sys.exit(7)"]
    result = measure_tree.measure(command, log=log, scratch=tmp_path, interval=0.01)
    assert result["exit"] == 7
    assert log.stat().st_size == 1_000_000
    assert result["sampled_peak_added_disk_bytes"] >= log.stat().st_size


def test_a_failed_rss_sample_cannot_be_reported_as_a_valid_memory_measurement(tmp_path, monkeypatch):
    import sys

    marker = tmp_path / "sampled"

    def fail(pid):
        marker.touch()
        raise OSError("ps unavailable")

    monkeypatch.setattr(measure_tree, "resident_tree", fail)
    command = [sys.executable, "-c", "import sys,time; from pathlib import Path\nwhile not Path(sys.argv[1]).exists(): time.sleep(0.001)", str(marker)]
    result = measure_tree.measure(command, log=tmp_path / "run.log", interval=0.01)
    assert result["exit"] == 0
    assert not result["rss_complete"]
    assert result["rss_errors"]
