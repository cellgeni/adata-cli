"""Complete gzip chunks against HDF5's own encoder and anndata's reader."""

import re
import threading

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from adata.cli import app
from adata.storage import RowWriter, deflate
from adata.util import workers

runner = CliRunner()


def _out(result):
    return " ".join(re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", result.output).split())


@pytest.fixture(autouse=True)
def available(monkeypatch):
    monkeypatch.setattr(workers, "available_cpus", lambda: 8)


@pytest.mark.parametrize("dtype", ["i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "?", ">i4", ">f8"])
@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("level", [1, 4, 9])
def test_parallel_chunks_match_hdf5_with_every_numeric_type(tmp_path, dtype, shuffle, level):
    values = np.arange(143).reshape(13, 11).astype(dtype)
    path = tmp_path / "gzip.h5"
    with h5py.File(path, "w") as f, workers.configure(4):
        kw = dict(shape=values.shape, dtype=dtype, chunks=(4, 5), compression="gzip",
                  compression_opts=level, shuffle=shuffle, fillvalue=1)
        reference, result = f.create_dataset("reference", **kw), f.create_dataset("result", **kw)
        reference[:] = values
        plan = deflate.plan_for(result)
        assert plan is not None
        assert plan.write(result, (0, 0), values)
        np.testing.assert_array_equal(result[:], reference[:])
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["result"][:], f["reference"][:])
        assert f["result"].dtype == f["reference"].dtype
        assert f["result"].shuffle == shuffle
        assert f["result"].compression_opts == level


@pytest.mark.parametrize("grow", [False, True])
def test_a_flush_followed_by_more_rows_keeps_prior_values(tmp_path, grow):
    """Raw writes must not pad over valid values from an earlier partial flush."""
    values = np.arange(67, dtype="i8")
    with h5py.File(tmp_path / "a.h5", "w") as f, workers.configure(4):
        ds = f.create_dataset("v", shape=(0 if grow else len(values),), maxshape=(None,),
                              chunks=(8,), dtype="i8", compression="gzip", fillvalue=-7)
        writer = RowWriter(ds, grow=grow)
        writer.write(values[:19])
        writer.flush()
        writer.write(values[19:42])
        writer.flush()
        writer.write(values[42:])
        writer.flush()
        np.testing.assert_array_equal(ds[:], values)


def test_a_writer_started_mid_chunk_writes_whole_chunks_after_the_boundary(tmp_path, monkeypatch):
    """A writer started part way into a chunk (a later input of `concat`)
    counted its units from its start, so none lined up with the store's
    chunks and every write fell back to HDF5: a million rows from row
    100,003 wrote no chunk on the workers."""
    written = []
    write = deflate.write_chunk
    monkeypatch.setattr(deflate, "write_chunk", lambda ds, offset, payload: (
        written.append(offset[0]), write(ds, offset, payload))[1])
    start, n, chunk = 100_003, 1_000_000, 1024
    values = np.arange(start + n, dtype="f4")
    with h5py.File(tmp_path / "a.h5", "w") as f, workers.configure(4):
        kw = dict(maxshape=(None,), chunks=(chunk,), dtype="f4", compression="gzip", fillvalue=-1)
        reference = f.create_dataset("reference", data=values, **kw)
        ds = f.create_dataset("v", shape=(0,), **kw)
        first = RowWriter(ds, grow=True)
        first.write(values[:start])
        first.flush()
        del written[:]
        writer = RowWriter(ds, grow=True, start=start)
        writer.write(values[start:])
        writer.flush()
        boundary = -(-start // chunk) * chunk
        assert written == list(range(boundary, (start + n) // chunk * chunk, chunk))
        np.testing.assert_array_equal(ds[:], reference[:])
    with h5py.File(tmp_path / "a.h5") as f:
        np.testing.assert_array_equal(f["v"][:], values)


def test_column_bands_and_ragged_edges_match_hdf5(tmp_path):
    values = np.arange(13 * 17, dtype=">i4").reshape(13, 17)
    with h5py.File(tmp_path / "a.h5", "w") as f, workers.configure(4):
        ds = f.create_dataset("m", shape=values.shape, chunks=(4, 5), dtype=values.dtype,
                              compression="gzip", shuffle=True, fillvalue=-7)
        for lo, hi in [(0, 10), (10, 17)]:
            writer = RowWriter(ds, cols=(lo, hi))
            writer.write(values[:8, lo:hi])
            writer.write(values[8:, lo:hi])
            writer.flush()
        np.testing.assert_array_equal(ds[:], values)
        # A partial overwrite must preserve the other values of its chunks.
        deflate.put_block(ds, (1, 3), np.full((3, 2), -2, dtype=values.dtype))
        values[1:4, 3:5] = -2
        np.testing.assert_array_equal(ds[:], values)


@pytest.mark.parametrize("kwargs", [{}, {"chunks": (8,)}, {"compression": "lzf"},
                                      {"compression": "gzip", "fletcher32": True},
                                      {"compression": "gzip", "scaleoffset": 2}])
def test_unsupported_pipelines_use_hdf5(tmp_path, kwargs):
    with h5py.File(tmp_path / "a.h5", "w") as f, workers.configure(4):
        ds = f.create_dataset("v", shape=(32,), dtype="f4", **kwargs)
        assert deflate.plan_for(ds) is None


def test_chunks_that_exceed_the_worker_budget_use_hdf5(tmp_path):
    with h5py.File(tmp_path / "a.h5", "w") as f, workers.configure(4, byte_budget=1024):
        ds = f.create_dataset("v", shape=(32,), dtype="i4", chunks=(8,), compression="gzip")
        assert deflate.plan_for(ds) is None


@pytest.mark.parametrize("dtype,values", [
    ("i1", np.array([-1e6, -0.5, 0.5, 1e6] * 8)),
    ("u1", np.array([-2, 0, 255, 500] * 8, dtype="i8")),
    ("f4", np.arange(32, dtype="i8")),
])
def test_numeric_conversions_keep_hdf5s_conversion_rules(tmp_path, dtype, values):
    """numpy casts can wrap a value that HDF5 would saturate at the limit."""
    with h5py.File(tmp_path / "cast.h5", "w") as f, workers.configure(4):
        kw = dict(shape=values.shape, chunks=(8,), dtype=dtype, compression="gzip")
        reference, result = f.create_dataset("reference", **kw), f.create_dataset("result", **kw)
        reference[:] = values
        assert not deflate.plan_for(result).write(result, (0,), values)
        deflate.put_block(result, (0,), values)
        np.testing.assert_array_equal(result[:], reference[:])


@pytest.mark.parametrize("dtype,values", [
    (">f8", [0.0, -0.0, np.nan, np.inf, -np.inf, np.finfo("f8").tiny]),
    ("u8", [0, 2**63, 2**64 - 1, 2**53 + 1, 127, 255]),
])
def test_special_values_keep_their_exact_bits(tmp_path, dtype, values):
    values = np.asarray(values * 4, dtype=dtype)
    with h5py.File(tmp_path / "bits.h5", "w") as f, workers.configure(4):
        ds = f.create_dataset("v", shape=values.shape, chunks=(8,), dtype=dtype,
                              compression="gzip", shuffle=True)
        assert deflate.plan_for(ds).write(ds, (0,), values)
        assert ds[:].tobytes() == values.tobytes()


def test_raw_and_cached_writes_remain_consistent_after_reopening(tmp_path):
    values = np.arange(32, dtype="i4")
    path = tmp_path / "cache.h5"
    with h5py.File(path, "w") as f, workers.configure(4):
        ds = f.create_dataset("v", shape=values.shape, chunks=(8,), dtype=values.dtype,
                              compression="gzip")
        ds[:] = -1
        assert (ds[:] == -1).all()  # Populate HDF5's decoded chunk cache.
        assert deflate.plan_for(ds).write(ds, (0,), values)
        ds[1:3] = -2
        values[1:3] = -2
        np.testing.assert_array_equal(ds[:], values)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["v"][:], values)


def test_only_compression_runs_on_workers(tmp_path, monkeypatch):
    caller = threading.get_ident()
    encoders, writers = set(), set()
    encode, write = deflate.Plan.encode, deflate.write_chunk

    def encoded(self, item):
        encoders.add(threading.get_ident())
        return encode(self, item)

    def written(*args):
        writers.add(threading.get_ident())
        return write(*args)

    monkeypatch.setattr(deflate.Plan, "encode", encoded)
    monkeypatch.setattr(deflate, "write_chunk", written)
    with h5py.File(tmp_path / "threads.h5", "w") as f, workers.configure(4):
        ds = f.create_dataset("v", shape=(256,), chunks=(8,), dtype="i4", compression="gzip")
        deflate.put_block(ds, (0,), np.arange(256, dtype="i4"))
    assert encoders and caller not in encoders
    assert writers == {caller}


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("command", ["subset", "concat", "recast", "split", "10x", "loom", "import"])
def test_commands_keep_their_values_with_parallel_gzip(tmp_path, monkeypatch, threads, command):
    from scipy import io, sparse

    # Values alone would pass with the workers never used: count the raw
    # chunk writes too.
    raw = []
    write = deflate.write_chunk
    monkeypatch.setattr(deflate, "write_chunk", lambda *args: (raw.append(1), write(*args))[1])

    values = np.arange(512 * 256, dtype="f4").reshape(512, 256) % 7
    source, output = tmp_path / "source.h5ad", tmp_path / "output.h5ad"
    obj = ad.AnnData(sparse.csr_matrix(values), obs=pd.DataFrame(
        {"batch": ["a"] * 256 + ["b"] * 256}, index=[f"c{i}" for i in range(512)]
    ))
    obj.write_h5ad(source, compression="gzip")
    if command == "subset":
        args = ["subset", source, "--obs-query", "batch == 'a'", "-o", output]
        expected = values[:256]
    elif command == "concat":
        args = ["concat", source, source, "--keys", "a,b", "--index-unique", "-", "-o", output]
        expected = np.concatenate([values, values])
    elif command == "recast":
        # A dense recast writes an unchunked matrix, which no worker encodes.
        args = ["recast", source, "X", "--layout", "csc", "-o", output]
        expected = values
    elif command == "split":
        args = ["split", source, "--by", "batch", "-o", tmp_path / "parts"]
        output = tmp_path / "parts" / "a.h5ad"
        expected = values[:256]
    elif command in ("10x", "loom"):
        intermediate = tmp_path / ("matrix.h5" if command == "10x" else "matrix.loom")
        extra = ["--to", "10x-h5", "--force"] if command == "10x" else []
        result = runner.invoke(app, list(map(str, ["convert", source, "-o", intermediate,
                                                  *extra, "--threads", threads])))
        assert result.exit_code == 0, _out(result)
        args = ["convert", intermediate, "-o", output]
        expected = values
    else:
        # A cells x cells graph: X's 110,000 entries fill one 65,536-entry
        # chunk and part of another, and a lone chunk stays with HDF5.
        table = tmp_path / "graph.mtx"
        expected = np.arange(512 * 512, dtype="f4").reshape(512, 512) % 7 + 1
        io.mmwrite(table, sparse.csr_matrix(expected))
        args = ["import", "sparse", source, "obsp/graph", table, "-o", output]
    result = runner.invoke(app, list(map(str, [*args, "--threads", threads])))
    assert result.exit_code == 0, _out(result)
    read = ad.read_h5ad(output)
    got = read.obsp["graph"] if command == "import" else read.X
    np.testing.assert_array_equal(got.toarray() if sparse.issparse(got) else got, expected)
    assert bool(raw) == (threads > 1)


@pytest.mark.parametrize("threads", [1, 4])
def test_anndata_reads_a_parallel_recompressed_store(tmp_path, threads):
    source, output = tmp_path / "in.h5ad", tmp_path / "out.h5ad"
    obj = ad.AnnData(np.arange(512 * 60, dtype=np.float32).reshape(512, 60))
    obj.write_h5ad(source)
    result = runner.invoke(app, ["convert", str(source), "-o", str(output),
                                 "--compression", "gzip", "--threads", str(threads)])
    assert result.exit_code == 0, _out(result)
    np.testing.assert_array_equal(ad.read_h5ad(output).X, obj.X)


def test_a_failed_encoder_discards_the_staged_output(tmp_path, monkeypatch):
    source, output = tmp_path / "in.h5ad", tmp_path / "out.h5ad"
    ad.AnnData(np.ones((512, 60), dtype=np.float32)).write_h5ad(source)
    ad.AnnData(np.zeros((3, 2))).write_h5ad(output)
    original = output.read_bytes()

    def fail(*_):
        raise ValueError("encoder failed")

    monkeypatch.setattr(deflate.Plan, "encode", fail)
    result = runner.invoke(app, ["convert", str(source), "-o", str(output), "--overwrite",
                                 "--compression", "gzip", "--threads", "4"])
    assert result.exit_code != 0
    assert "encoder failed" in _out(result)
    assert output.read_bytes() == original
    assert not list(tmp_path.glob("*.adata-tmp.*"))


@pytest.mark.perf
def test_each_parallel_chunk_is_encoded_and_counted_once(tmp_path):
    from tests.perf_counters import count_io

    values = np.arange(103, dtype="i8")
    with h5py.File(tmp_path / "a.h5", "w") as f, workers.configure(4):
        ds = f.create_dataset("v", shape=values.shape, chunks=(8,), dtype=values.dtype, compression="gzip")
        with count_io() as counts:
            writer = RowWriter(ds)
            writer.write(values)
            writer.flush()
        assert counts.encoded_by_name["/v"] == 13 * 8 * values.dtype.itemsize
        assert counts.written_by_name["/v"] == values.nbytes
        np.testing.assert_array_equal(ds[:], values)


@pytest.mark.perf
def test_tiny_chunks_do_not_build_a_plan_for_the_whole_array(tmp_path, monkeypatch):
    """The queue must include chunk descriptors and completed compressed bytes.

    Planning a block's chunks used to hold every chunk's offset at once:
    itertools.product makes a tuple of each axis first, and a block of a
    million one-byte chunks took 42 MB to plan, 40 times the block.
    """
    import tracemalloc

    monkeypatch.setattr(deflate, "write_chunk", lambda *args: None)

    def peak(n, budget):
        values = np.zeros(n, dtype="u1")
        with h5py.File(tmp_path / f"tiny-{n}.h5", "w") as f, workers.configure(4, byte_budget=budget):
            ds = f.create_dataset("v", shape=(n,), chunks=(1,), dtype="u1", compression="gzip")
            plan = deflate.plan_for(ds)
            tracemalloc.start()
            try:
                assert plan.write(ds, (0,), values)
                return tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()

    # The queue itself, through the real workers.
    peaks = [peak(n, 2 << 20) for n in (128, 16384)]
    assert max(peaks) < 4 << 20
    assert peaks[1] - peaks[0] < 1 << 20

    # The plan alone, at a million chunks: each tile is taken and let go
    # as the queue would, without a million futures to wait for.
    def lazily(function, items, *, task_bytes):
        for offset, _ in items:
            yield offset, b""

    monkeypatch.setattr(deflate.workers, "ordered_map", lazily)
    assert peak(1 << 20, 2 << 20) < 1 << 20
