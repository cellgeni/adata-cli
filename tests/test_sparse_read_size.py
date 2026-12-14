"""Sparse source reads have a byte floor, separate from sorting workspace."""

import tracemalloc

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from rich.console import Console
from scipy import sparse

import adata.storage as storage
from adata.commands.recast import recast_store
from adata.core import concat, recast
from tests.perf_counters import count_allocations, count_io
from tests.perf_fixtures import counts_matrix, matrix_store, suffix, write_anndata

QUIET = Console(quiet=True)


def _read(path):
    return ad.read_zarr(path) if path.is_dir() else ad.read_h5ad(path)


def _stat(values, name):
    return max((value for key, value in values.items() if key.strip("/") == name), default=0)


def _small_units(path, fmt):
    """The fixture's physical chunks stay below the deliberately tiny floor."""
    backend = "hdf5" if fmt == "h5ad" else "zarr"
    with storage.open_store(path, "r+") as store:
        group = store.root["X"]
        for name in ("data", "indices"):
            source = group[name]
            values, attrs = source[...], dict(source.attrs)
            options = storage.dataset_create_kwargs(source, target_backend=backend, dst_parent=group)
            options["chunks"] = (64,)
            if "shards" in options:
                options["shards"] = (512,)
            del group[name]
            result = storage.create_dataset(group, name, data=values, **options)
            storage.copy_attrs(attrs, result.attrs, target_backend=backend)


@pytest.mark.parametrize("width", [1, 4, 8, 12, 16, 32])
def test_sparse_read_floors_account_for_all_entry_bytes(width, monkeypatch):
    monkeypatch.setattr(storage, "SPARSE_READ_BYTES", 4096)
    assert storage.entry_read_size(1, entry_bytes=width) == max(1, 4096 // width)
    assert storage.entry_read_size(9000, entry_bytes=width) == 9000
    assert storage.entry_read_size(17, entry_bytes=width, minimum_bytes=0) == 17


@pytest.mark.parametrize("fmt", ["h5ad", "zarr2", "zarr3"])
@pytest.mark.parametrize("layout", ["csr", "csc"])
@pytest.mark.parametrize("dtype,target", [("float32", "float64"), ("int8", "int64")])
def test_sparse_cast_reads_use_the_floor_and_preserve_layout(tmp_path, monkeypatch, fmt, layout, dtype, target):
    """Small fixed entry reads left narrow arrays paying for many I/O calls."""
    floor = 4096
    monkeypatch.setattr(storage, "SPARSE_READ_BYTES", floor)
    matrix = counts_matrix(257, 67, layout, density=0.5, dtype=dtype)
    source = matrix_store(tmp_path, n_obs=257, n_var=67, fmt=fmt, layout=layout,
                          matrix=matrix, compression="gzip")
    _small_units(source, fmt)
    output = tmp_path / ("out" + suffix(fmt))
    with count_io() as io:
        recast_store(source, ["X"], output, QUIET, dtype=target, chunk=17)
    got = _read(output).X
    np.testing.assert_array_equal(got.toarray(), matrix.toarray())
    assert got.dtype == np.dtype(target) and got.format == layout
    assert _stat(io.by_name, "X/data") == 2 * matrix.nnz
    # The cast check reads `data` as stored at the floor, and checks it
    # --chunk values at a time; the cast's reads, holding the read and cast
    # copies together, are smaller.
    largest = _stat(io.largest_elements_by_name, "X/data")
    assert largest == floor // np.dtype(dtype).itemsize
    with storage.open_store(source, "r") as src, storage.open_store(output, "r") as dst:
        assert src.zarr_format == dst.zarr_format
        for name in ("data", "indices", "indptr"):
            a, b = src.root["X"][name], dst.root["X"][name]
            assert a.chunks == b.chunks
            if fmt == "h5ad":
                assert (a.compression, a.compression_opts) == (b.compression, b.compression_opts)
            elif fmt == "zarr3":
                assert a.shards == b.shards and a.compressors == b.compressors
            else:
                assert a.compressor == b.compressor


@pytest.mark.parametrize("fmt", ["h5ad", "zarr2", "zarr3"])
@pytest.mark.parametrize("layout", ["csr", "csc"])
def test_larger_transpose_reads_do_not_enlarge_scratch_buckets(tmp_path, monkeypatch, fmt, layout):
    """A read floor must not be passed on as the bucket or bucket-read size."""
    floor, chunk = 16384, 31
    monkeypatch.setattr(storage, "SPARSE_READ_BYTES", floor)
    source = matrix_store(tmp_path, n_obs=1024, n_var=67, fmt=fmt, layout=layout, density=0.3)
    _small_units(source, fmt)
    expected = _read(source).X
    target = "csc" if layout == "csr" else "csr"
    output = tmp_path / ("out" + suffix(fmt))
    bounds, runs, adds, counts = [], [], [], []
    original_bounds, original_runs = recast._transpose_bounds, recast._bucket_runs
    original_add, original_count = recast.BucketSorter.add, recast.count_keys

    def make_bounds(indptr, **kwargs):
        bounds.append(kwargs["chunk"])
        return original_bounds(indptr, **kwargs)

    def read_runs(sorter, requested):
        runs.append(requested)
        yield from original_runs(sorter, requested)

    def add(self, major, minor, values):
        adds.append(len(values))
        original_add(self, major, minor, values)

    def count(target, keys):
        counts.append(len(keys))
        original_count(target, keys)

    monkeypatch.setattr(recast, "_transpose_bounds", make_bounds)
    monkeypatch.setattr(recast, "_bucket_runs", read_runs)
    monkeypatch.setattr(recast.BucketSorter, "add", add)
    monkeypatch.setattr(recast, "count_keys", count)
    with count_io() as io:
        recast_store(source, ["X"], output, QUIET, layout=target, chunk=chunk)
    got = _read(output).X
    np.testing.assert_array_equal(got.toarray(), expected.toarray())
    assert got.format == target and got.has_sorted_indices
    assert bounds == runs == [chunk]
    assert max(adds) == max(counts) == chunk
    assert _stat(io.by_name, "X/data") == expected.nnz
    assert _stat(io.by_name, "X/indices") == 2 * expected.nnz
    # Pass 1 holds the read indices and their int64 copy; pass 2 those, or
    # the int64 indices beside the values, whichever is more.
    widened = storage.widened_bytes(expected.indices.dtype, np.int64)
    assert _stat(io.largest_elements_by_name, "X/indices") == floor // widened
    assert _stat(io.largest_elements_by_name, "X/data") == floor // max(widened, expected.dtype.itemsize + 8)


@pytest.mark.parametrize("fmt", ["h5ad", "zarr2", "zarr3"])
@pytest.mark.parametrize("layout", ["csr", "csc"])
@pytest.mark.parametrize("join", ["inner", "outer"])
def test_concat_coalesces_reads_without_changing_alignment_or_bucket_sizes(tmp_path, monkeypatch, fmt, layout, join):
    floor, chunk = 4096, 3
    monkeypatch.setattr(storage, "SPARSE_READ_BYTES", floor)
    objects, paths = [], []
    for i in range(2):
        matrix = counts_matrix(513, 37, layout, density=0.3, seed=i)
        genes = [f"g{n + i}" for n in range(37)][::1 if i == 0 else -1]
        obj = ad.AnnData(matrix, obs=pd.DataFrame(index=[f"s{i}-{n}" for n in range(513)]),
                         var=pd.DataFrame(index=genes))
        path = tmp_path / (f"in{i}" + suffix(fmt))
        write_anndata(obj, path, fmt, compression="gzip")
        _small_units(path, fmt)
        objects.append(obj)
        paths.append(path)
    expected = ad.concat(objects, join=join)
    output = tmp_path / ("out" + suffix(fmt))
    buckets, runs, adds = [], [], []
    original_init, original_runs = concat._ColumnBuckets.__init__, concat._ColumnBuckets.runs
    original_add = concat._ColumnBuckets.add

    def make_buckets(self, parent, indptr, entries, dtype):
        buckets.append(entries)
        original_init(self, parent, indptr, entries, dtype)

    def read_runs(self, entries):
        runs.append(entries)
        yield from original_runs(self, entries)

    def add(self, columns, rows, values):
        adds.append(len(values))
        original_add(self, columns, rows, values)

    monkeypatch.setattr(concat._ColumnBuckets, "__init__", make_buckets)
    monkeypatch.setattr(concat._ColumnBuckets, "runs", read_runs)
    monkeypatch.setattr(concat._ColumnBuckets, "add", add)
    with count_io() as io:
        concat.concat_on_disk(paths, output, QUIET, join=join, chunk_rows=chunk)
    got = _read(output)
    np.testing.assert_array_equal(got.X.toarray(), expected.X.toarray())
    assert list(got.obs_names) == list(expected.obs_names)
    assert list(got.var_names) == list(expected.var_names)
    assert got.X.format == layout and got.X.has_sorted_indices
    assert _stat(io.by_name, "X/data") == sum(obj.X.nnz for obj in objects)
    largest = _stat(io.largest_elements_by_name, "X/data")
    assert floor // 16 < largest <= floor // 12
    if layout == "csc":
        assert buckets == runs and len(buckets) == 1 and buckets[0] < floor // 12
        assert max(adds) <= buckets[0]
    with storage.open_store(paths[0], "r") as src, storage.open_store(output, "r") as dst:
        assert src.zarr_format == dst.zarr_format
        for name in ("data", "indices"):
            a, b = src.root["X"][name], dst.root["X"][name]
            assert a.chunks == b.chunks
            if fmt == "h5ad":
                assert a.compression == b.compression


def test_csr_coalescing_bounds_empty_row_temporaries_and_keeps_a_wide_row_whole(monkeypatch):
    monkeypatch.setattr(storage, "SPARSE_READ_BYTES", 4096)
    pointers = np.zeros(20001, dtype=np.int64)
    pointers[200:] = 5000
    blocks = list(concat._csr_row_blocks(pointers, 1, 12))
    assert blocks[0][0] == 0 and blocks[-1][1] == 20000
    assert all(b == c for (_, b), (c, _) in zip(blocks, blocks[1:]))
    assert max(hi - lo for lo, hi in blocks) <= 4096 // 32
    large = [(lo, hi) for lo, hi in blocks if pointers[hi] - pointers[lo] > 4096 // 12]
    assert large == [(199, 200)]


@pytest.mark.parametrize("fmt", ["h5ad", "zarr2", "zarr3"])
@pytest.mark.parametrize("layout", ["csr", "csc"])
def test_pairwise_read_coalescing_keeps_remapping_and_sorting_batches_small(tmp_path, monkeypatch, fmt, layout):
    """A larger pairwise source read also enlarged the bucket sort input."""
    monkeypatch.setattr(storage, "SPARSE_READ_BYTES", 4096)
    matrix = counts_matrix(127, 127, layout, density=0.2)
    source = matrix_store(tmp_path, n_obs=127, n_var=127, fmt=fmt, layout=layout, matrix=matrix)
    _small_units(source, fmt)
    mapping = np.arange(127, dtype=np.int64)[::-1]
    mapping[::3] = -1
    with storage.open_store(source, "r") as src, count_io() as io:
        parts = list(concat._entries_on(src.root["X"], mapping, 7))
    assert max(len(part[0]) for part in parts) <= 7
    assert _stat(io.by_name, "X/data") == matrix.nnz
    assert _stat(io.largest_elements_by_name, "X/data") == 4096 // 12
    major, minor, values = (np.concatenate([p[i] for p in parts]) for i in range(3))
    rows, columns = (major, minor) if layout == "csr" else (minor, major)
    got = sparse.coo_matrix((values, (rows, columns)), shape=matrix.shape).toarray()
    expected = np.zeros(matrix.shape, dtype=matrix.dtype)
    coo = matrix.tocoo()
    keep = (mapping[coo.row] >= 0) & (mapping[coo.col] >= 0)
    expected[mapping[coo.row[keep]], mapping[coo.col[keep]]] = coo.data[keep]
    np.testing.assert_array_equal(got, expected)


@pytest.mark.perf
@pytest.mark.parametrize("layout", ["csr", "csc"])
@pytest.mark.parametrize("operation", ["cast", "transpose"])
def test_sparse_read_peaks_stop_growing_above_the_byte_floor(tmp_path, monkeypatch, layout, operation):
    monkeypatch.setattr(storage, "SPARSE_READ_BYTES", 8192)
    peaks = []
    for n in (1024, 4096):
        source = matrix_store(tmp_path, n_obs=n, n_var=127, layout=layout, density=0.2)
        _small_units(source, "h5ad")
        options = {"dtype": "float64"} if operation == "cast" else {"layout": "csc" if layout == "csr" else "csr"}
        with count_io() as io:
            recast_store(source, ["X"], tmp_path / f"out{n}.h5ad", QUIET, chunk=17, **options)
        peaks.append((_stat(io.largest_by_name, "X/data"), _stat(io.largest_by_name, "X/indices")))
    assert peaks[0] == peaks[1] and 0 < max(peaks[0]) <= 8192


def _plain_csr(path, nnz, *, data, indices):
    """A CSR group of `nnz` entries in a plain HDF5 file, in the given dtypes."""
    import h5py

    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        group = f.create_group("X")
        group.attrs["encoding-type"], group.attrs["encoding-version"] = "csr_matrix", "0.1.0"
        group.attrs["shape"] = (1000, 500)
        group.create_dataset("data", data=rng.random(nnz).astype(data), chunks=(65536,))
        group.create_dataset("indices", data=rng.integers(0, 500, nnz).astype(indices), chunks=(65536,))
        group.create_dataset("indptr", data=np.linspace(0, nnz, 1001).astype(np.int64))
    return path


class _PassOneDone(Exception):
    pass


@pytest.mark.perf
def test_a_transpose_counts_its_widened_indices_against_the_read_floor(tmp_path, monkeypatch):
    """Pass 1 sized its reads at 8 bytes an index, but int32 indices read and
    widened to int64 hold both copies at once, 12 bytes: the pass peaked at
    1.5 times SPARSE_READ_BYTES (12.6 MB against an 8 MiB floor)."""
    import h5py

    floor = 4 << 20
    monkeypatch.setattr(storage, "SPARSE_READ_BYTES", floor)
    path = _plain_csr(tmp_path / "in.h5", 2_000_000, data=np.float32, indices=np.int32)
    peaks = []

    def after_pass_one(*args, **kwargs):
        peaks.append(tracemalloc.get_traced_memory()[1])
        raise _PassOneDone

    monkeypatch.setattr(recast, "_transpose_bounds", after_pass_one)
    with h5py.File(path, "r") as src, h5py.File(tmp_path / "out.h5", "w") as dst:
        matrix = recast.describe(src["X"])
        with count_allocations() as peak, pytest.raises(_PassOneDone):
            recast.transpose_sparse_streaming(
                matrix, dst, "X", data_dtype=np.dtype("float32"),
                index_dtype=np.dtype("int32"), chunk=4096,
            )
    assert peak[0] > 0, "tracemalloc recorded no allocation"
    # The counts (8 bytes a column) and a --chunk of count_keys workspace.
    assert peaks[0] <= floor + (256 << 10)


@pytest.mark.perf
def test_a_sparse_cast_check_holds_its_read_not_its_casts_at_the_floor(tmp_path, monkeypatch):
    """The cast check read `data` at the floor and cast it, cast it back and
    masked it whole: a lossy float64 block (--force) peaked at 8.75 times
    SPARSE_READ_BYTES. It now holds the read and checks --chunk values at a
    time."""
    import h5py

    floor = 4 << 20
    monkeypatch.setattr(storage, "SPARSE_READ_BYTES", floor)
    path = _plain_csr(tmp_path / "in.h5", 1_000_000, data=np.float64, indices=np.int32)
    with h5py.File(path, "r") as src:
        with count_allocations() as peak:
            plan = recast.plan_conversion(src["X"], "X", dtype=np.dtype("float32"), chunk=4096, force=True)
    assert plan.report is not None and plan.report.changed > 0
    assert plan.report.total == 1_000_000
    # The floor's read, and a --chunk of casts and masks.
    assert peak[0] <= floor + (512 << 10)
