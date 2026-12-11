"""Tests for `adata.core.csr_build`, the bucket sort behind streaming transposes.

The streaming transpose is tested end to end in test_recast.py; these pin the
pieces directly, because the MTX import builds on them with inputs a
transpose never produces: blocks whose keys cover a narrow span, and entries
in no particular order.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from adata.core.csr_build import (
    BucketSorter,
    bucket_bounds,
    bucket_scratch,
    count_keys,
    radix_order,
    scratch_group,
)


@pytest.mark.parametrize("span", [10, 900_000], ids=["dense span", "sparse span"])
def test_count_keys_matches_bincount(span):
    rng = np.random.default_rng(0)
    counts = np.zeros(1_000_000, dtype=np.int64)
    expected = np.zeros_like(counts)
    for _ in range(5):
        keys = rng.integers(500, 500 + span, size=1000)
        count_keys(counts, keys)
        expected += np.bincount(keys, minlength=counts.size)
    assert np.array_equal(counts, expected)


def test_count_keys_ignores_an_empty_block():
    counts = np.zeros(4, dtype=np.int64)
    count_keys(counts, np.array([], dtype=np.int64))
    assert not counts.any()


def test_bucket_bounds_cover_every_row_and_balance_nonzeros():
    # One heavy row among many light ones: bounds follow the counts.
    counts = np.ones(1000, dtype=np.int64)
    counts[10] = 5000
    indptr = np.concatenate(([0], np.cumsum(counts)))

    bounds = bucket_bounds(indptr, chunk=1000, bucket_entries=1000)

    assert bounds[0] == 0 and bounds[-1] == 1000
    assert np.all(np.diff(bounds) > 0)
    per_bucket = np.diff(indptr[bounds])
    assert per_bucket.max() <= 5000 + 1000


@pytest.mark.parametrize("order", ["sorted", "reversed", "shuffled"])
def test_the_runs_are_the_entries_in_csr_order_whatever_order_they_came_in(
    tmp_path, order
):
    rng = np.random.default_rng(1)
    n_rows, n_cols, nnz = 300, 50, 4000
    flat = rng.choice(n_rows * n_cols, size=nnz, replace=False)
    rows, cols = flat // n_cols, flat % n_cols
    values = rng.integers(1, 100, size=nnz).astype(np.int32)

    arrival = {
        "sorted": np.lexsort((cols, rows)),
        "reversed": np.lexsort((cols, rows))[::-1],
        "shuffled": rng.permutation(nnz),
    }[order]

    counts = np.bincount(rows, minlength=n_rows)
    indptr = np.concatenate(([0], np.cumsum(counts)))
    bounds = bucket_bounds(indptr, chunk=500, bucket_entries=500)

    with h5py.File(tmp_path / "out.h5", "w") as handle:
        with bucket_scratch(handle) as scratch:
            sorter = BucketSorter(scratch, indptr, bounds, np.int32)
            for block in np.array_split(arrival, 7):
                sorter.add(rows[block], cols[block], values[block])
            runs = list(sorter.runs())

    assert len(runs) > 1, "expected several buckets"
    got_rows = np.concatenate([r for r, _, _ in runs])
    got_cols = np.concatenate([c for _, c, _ in runs])
    got_values = np.concatenate([v for _, _, v in runs])

    expected = np.lexsort((cols, rows))
    assert np.array_equal(got_rows, rows[expected])
    assert np.array_equal(got_cols, cols[expected])
    assert np.array_equal(got_values, values[expected])


def test_hdf5_scratch_is_a_separate_file_removed_afterwards(tmp_path):
    with h5py.File(tmp_path / "out.h5", "w") as handle:
        with scratch_group(handle, "scratch") as scratch:
            assert scratch.file.filename != handle.filename
            during = sorted(p.name for p in tmp_path.iterdir())
        after = sorted(p.name for p in tmp_path.iterdir())

    assert any("scratch" in name for name in during)
    assert after == ["out.h5"]


# ---------------------------------------------------------------------------
# The buckets: fixed regions of one plain file (F229)


@pytest.mark.parametrize("spans", [(7,), (70_000,), (3, 5_000_000), (1 << 40, 2)],
                         ids=["one digit", "two digits", "two keys", "three digits"])
def test_radix_order_sorts_as_a_stable_lexsort(spans):
    rng = np.random.default_rng(len(spans))
    keys = [rng.integers(0, span, size=20_000) for span in spans]
    order = radix_order(*zip(keys, spans))
    assert np.array_equal(order, np.lexsort(keys))


def _sorter_run(tmp_path, rows, cols, counts, *, bounds=None):
    """Every run a sorter gives for these entries, in blocks of 100."""
    indptr = np.concatenate(([0], np.cumsum(counts)))
    if bounds is None:
        bounds = bucket_bounds(indptr, chunk=8, bucket_entries=8)
    with h5py.File(tmp_path / "out.h5", "w") as handle:
        with bucket_scratch(handle) as scratch:
            sorter = BucketSorter(scratch, indptr, bounds, np.float32)
            for lo in range(0, len(rows), 100):
                sorter.add(rows[lo:lo + 100], cols[lo:lo + 100],
                           (rows[lo:lo + 100] * 1000 + cols[lo:lo + 100]).astype(np.float32))
            return list(sorter.runs())


def test_counts_above_what_arrives_leave_a_region_part_filled(tmp_path):
    """concat's varp counts a major's entries before dropping those of genes
    the output lacks, so its counts are an upper bound: a region is read
    only as far as it was filled."""
    rng = np.random.default_rng(3)
    rows = rng.integers(0, 40, size=500)
    cols = rng.permutation(500)
    counts = np.bincount(rows, minlength=40) + rng.integers(0, 3, size=40)

    runs = _sorter_run(tmp_path, rows, cols, counts)
    got_rows = np.concatenate([r for r, _, _ in runs])
    got_cols = np.concatenate([c for _, c, _ in runs])
    expected = np.lexsort((cols, rows))
    assert np.array_equal(got_rows, rows[expected])
    assert np.array_equal(got_cols, cols[expected])
    assert np.array_equal(np.concatenate([v for _, _, v in runs]),
                          (got_rows * 1000 + got_cols).astype(np.float32))


def test_more_entries_than_counted_are_refused(tmp_path):
    rows = np.array([0, 1, 1, 2], dtype=np.int64)
    with pytest.raises(ValueError, match="More entries arrived"):
        _sorter_run(tmp_path, rows, np.arange(4), np.array([1, 1, 1]))


@pytest.mark.parametrize("row", [-1, 3])
def test_a_row_outside_those_counted_is_refused(tmp_path, row):
    rows = np.array([0, row], dtype=np.int64)
    with pytest.raises(ValueError, match=f"row, {row}, is outside the 3 rows"):
        _sorter_run(tmp_path, rows, np.arange(2), np.array([1, 1, 1]))


def test_bucket_scratch_is_a_plain_file_beside_the_store_removed_afterwards(new_store):
    """Beside the store on Zarr too, named after it, so the leftover check
    finds a killed run's; on Zarr it was a group of chunked arrays inside
    the store, every write a rewrite of a chunk."""
    from adata.util.staging import SCRATCH_TAG

    path, opener = new_store()
    with opener() as root:
        group = root.create_group("deep").create_group("er")
        with bucket_scratch(group) as scratch:
            scratch.write(b"entries")
            during = [p for p in path.parent.iterdir() if SCRATCH_TAG in p.name]
            assert [p.name.split(SCRATCH_TAG)[0] for p in during] == [path.name]
            assert during[0].read_bytes() == b"entries"
    assert [p for p in path.parent.iterdir() if SCRATCH_TAG in p.name] == []


def test_bucket_scratch_of_a_store_in_memory_is_an_anonymous_file(tmp_path, monkeypatch):
    import zarr
    from zarr.storage import MemoryStore

    monkeypatch.chdir(tmp_path)
    group = zarr.open_group(MemoryStore(), mode="w")
    with bucket_scratch(group) as scratch:
        scratch.write(b"entries")
        scratch.seek(0)
        assert scratch.read() == b"entries"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.perf
@pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
def test_the_transpose_writes_each_entry_once_into_fixed_regions(tmp_path, monkeypatch, fmt):
    """F229: each bucket of the streaming transpose was three HDF5 datasets
    of its own, grown by an append for every block that reached it. A block
    of a transpose reaches every bucket, so at a fixed chunk the appends
    grew as (nnz / chunk)², 30,000 and then 120,000 for twice the nnz, each
    resizing one of three datasets a bucket; and the scratch held a chunk of
    each dataset however few entries it had. Each bucket is now a fixed
    region of one plain file, sized from the counts: nothing is appended, a
    block writes once into each bucket it reaches, each entry is written
    once, and the scratch is the 16 bytes plus the value an entry that the
    free-space check counts, growing with nnz alone."""
    import os

    import adata.core.csr_build as csr_build
    import adata.core.recast as recast_module
    import adata.core.subset as subset
    from rich.console import Console

    from adata.commands.recast import recast_store
    from adata.util.staging import SCRATCH_TAG

    ad = pytest.importorskip("anndata")
    sparse = pytest.importorskip("scipy.sparse")
    pd = pytest.importorskip("pandas")

    chunk = 5_000
    seen = {"appends": 0, "writes": 0, "bytes": 0, "buckets": [], "scratch": []}

    def appending(ds, values):
        seen["appends"] += 1
        return original_append(ds, values)

    def writing(handle, data, offset):
        seen["writes"] += 1
        seen["bytes"] += data.nbytes
        return original_write(handle, data, offset)

    class Watching(recast_module.BucketSorter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            seen["buckets"].append(self.n_buckets)

    def unlink(target, *args, **kwargs):
        if SCRATCH_TAG in os.path.basename(str(target)):
            seen["scratch"].append(os.path.getsize(target))
        return original_unlink(target, *args, **kwargs)

    original_append, original_write = subset._append, csr_build._write_at
    original_unlink = os.unlink
    monkeypatch.setattr(subset, "_append", appending)
    monkeypatch.setattr(csr_build, "_write_at", writing)
    monkeypatch.setattr(recast_module, "BucketSorter", Watching)
    monkeypatch.setattr(os, "unlink", unlink)

    def measure(n_obs: int) -> dict:
        X = sparse.random(n_obs, 500, density=0.05, format="csr", random_state=0,
                          dtype=np.float32)
        source = tmp_path / f"in{n_obs}.{fmt}"
        obj = ad.AnnData(X=X, obs=pd.DataFrame(index=[f"c{i}" for i in range(n_obs)]))
        obj.write_h5ad(source) if fmt == "h5ad" else obj.write_zarr(source)
        seen.update(appends=0, writes=0, bytes=0, buckets=[], scratch=[])
        out = tmp_path / f"out{n_obs}.{fmt}"
        recast_store(source, ["X"], out, Console(quiet=True), layout="csc", chunk=chunk)

        got = (ad.read_h5ad if fmt == "h5ad" else ad.read_zarr)(out).X
        expected = X.tocsc()
        assert sparse.isspmatrix_csc(got) or got.format == "csc"
        assert np.array_equal(got.indptr, expected.indptr)
        assert np.array_equal(got.indices, expected.indices)
        assert np.array_equal(got.data, expected.data)
        return {**seen, "nnz": X.nnz, "blocks": -(-X.nnz // chunk)}

    small, large = measure(20_000), measure(40_000)
    entry = 16 + 4  # an int64 row and column, and a float32 value
    for run in (small, large):
        assert run["appends"] == 0, "a bucket grew by appending"
        assert len(run["scratch"]) == 1, "one scratch file, whatever the buckets"
        assert run["scratch"][0] == run["nnz"] * entry, "the scratch holds its entries, no more"
        assert run["bytes"] == run["nnz"] * entry, "each entry written once"
        (n_buckets,) = run["buckets"]
        assert n_buckets > 50, "enough buckets for the writes to tell"
        # At most one write for each bucket a block reaches, where each
        # reach was three appends.
        assert run["blocks"] <= run["writes"] <= run["blocks"] * n_buckets
    assert large["nnz"] > 1.9 * small["nnz"]
    assert large["scratch"][0] / small["scratch"][0] == large["nnz"] / small["nnz"]
