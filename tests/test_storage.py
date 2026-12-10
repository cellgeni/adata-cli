"""Tests for the storage layer: backend detection, copying, and Zarr versions.

This layer is what lets every other module stay backend-agnostic, so its job
is to make HDF5 and Zarr behave identically. The cases that matter are the
ones where they genuinely differ -- string dtypes, attribute types, codecs,
and Zarr's consolidated metadata index.
"""

from __future__ import annotations

import numpy as np
import pytest

from adata.elements import spec
from adata.elements import write as ew
from adata.storage import (
    Store,
    copy_attrs,
    copy_dataset,
    copy_path,
    copy_store_contents,
    copy_tree,
    dataset_create_kwargs,
    detect_backend,
    fit_chunks,
    has_valid_anndata_root_attrs,
    is_dataset,
    is_group,
    is_zarr_path,
    open_store,
    zarr_format_of,
)

zarr = pytest.importorskip("zarr")


# ---------------------------------------------------------------------------
# detection


def test_detect_backend_from_an_existing_file(temp_dir):
    path = temp_dir / "x.h5ad"
    with open_store(path, "w"):
        pass
    assert detect_backend(path) == "hdf5"


def test_detect_backend_from_an_existing_zarr_directory(temp_dir):
    path = temp_dir / "x.zarr"
    with open_store(path, "w"):
        pass
    assert detect_backend(path) == "zarr"
    assert is_zarr_path(path)


@pytest.mark.parametrize(
    "name,expected", [("new.zarr", "zarr"), ("new.h5ad", "hdf5"), ("new", "hdf5")]
)
def test_detect_backend_of_a_path_that_does_not_exist_yet(temp_dir, name, expected):
    assert detect_backend(temp_dir / name) == expected


def test_detect_backend_rejects_a_plain_directory(temp_dir):
    plain = temp_dir / "plain"
    plain.mkdir()
    with pytest.raises(ValueError, match="does not look like a Zarr store"):
        detect_backend(plain)


def test_is_zarr_path_is_false_for_a_file(temp_dir):
    f = temp_dir / "f.txt"
    f.write_text("x")
    assert not is_zarr_path(f)


# ---------------------------------------------------------------------------
# root attributes


def test_writable_open_stamps_the_anndata_root(new_store):
    path, opener = new_store()
    with opener("r") as root:
        assert has_valid_anndata_root_attrs(root)


def test_reading_a_non_anndata_store_warns(temp_dir):
    import h5py

    path = temp_dir / "plain.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("x", data=[1])

    with pytest.warns(UserWarning, match="missing or invalid AnnData attrs"):
        with open_store(path, "r"):
            pass


def test_the_warning_can_be_suppressed_for_format_agnostic_commands(temp_dir):
    import h5py
    import warnings

    path = temp_dir / "plain.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("x", data=[1])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with open_store(path, "r", require_anndata=False):
            pass


# ---------------------------------------------------------------------------
# zarr versions


@pytest.mark.parametrize("version", [2, 3])
def test_requested_zarr_format_is_what_gets_written(temp_dir, version):
    path = temp_dir / f"v{version}.zarr"
    with open_store(path, "w", zarr_format=version) as store:
        assert store.zarr_format == version
    assert zarr_format_of(zarr.open_group(str(path))) == version


def test_v2_marker_files_are_written_for_v2(temp_dir):
    path = temp_dir / "v2.zarr"
    with open_store(path, "w", zarr_format=2):
        pass
    assert (path / ".zgroup").exists()


def test_hdf5_store_reports_no_zarr_format(temp_dir):
    with open_store(temp_dir / "x.h5ad", "w") as store:
        assert store.zarr_format is None


def test_writes_survive_a_consolidated_index(temp_dir):
    """Members added to a consolidated store must be visible on reopen."""
    path = temp_dir / "c.zarr"
    with open_store(path, "w") as store:
        ew.write_scalar(store.root, "first", 1)
    # Reopen and add another; the index from the first write is now stale.
    with open_store(path, "a") as store:
        ew.write_scalar(store.root, "second", 2)

    reopened = zarr.open_group(str(path))
    assert {"first", "second"} <= set(reopened.keys())


# ---------------------------------------------------------------------------
# copying


@pytest.mark.parametrize("src_backend", ["h5ad", "zarr2", "zarr3"])
@pytest.mark.parametrize("dst_backend", ["h5ad", "zarr2", "zarr3"])
def test_store_contents_copy_between_every_backend_pair(
    temp_dir, src_backend, dst_backend
):
    """Every crossing must carry text, numbers and structure intact.

    HDF5 reports a variable-length string dataset as `object`, which Zarr
    rejects, and Zarr's `<U` dtypes have no HDF5 equivalent -- so a copy that
    reuses the source dtype fails in both directions.
    """
    from tests.conftest import backend_path, backend_zarr_format

    src_path = backend_path(temp_dir, src_backend, "src")
    dst_path = backend_path(temp_dir, dst_backend, "dst")

    with open_store(
        src_path, "w", zarr_format=backend_zarr_format(src_backend)
    ) as store:
        root = store.root
        ew.write_dataframe_header(root, "obs", ["c1", "c2"], ["label"])
        ew.write_categorical(root["obs"], "label", [0, 1], ["x", "y"], ordered=True)
        ew.write_dataframe_header(root, "var", ["g1"], [])
        ew.ensure_anndata_skeleton(root)
        ew.write_string_array(root["uns"], "text", ["alpha", "café"])
        ew.write_dense(root["uns"], "nums", np.arange(6).reshape(2, 3))
        ew.write_sparse(root, "X", [1.0, 2.0], [0, 0], [0, 1, 2], (2, 1))

    with open_store(src_path, "r") as src, open_store(
        dst_path, "w", zarr_format=backend_zarr_format(dst_backend)
    ) as dst:
        copy_store_contents(src.root, dst.root)

    with open_store(dst_path, "r") as dst:
        root = dst.root
        from adata.elements.read import read_str_all

        assert read_str_all(root["uns"]["text"]) == ["alpha", "café"]
        assert np.array_equal(root["uns"]["nums"][...], np.arange(6).reshape(2, 3))
        assert spec.encoding_type(root["obs"]["label"]) == spec.CATEGORICAL
        assert spec.decode_attr(root["obs"]["label"].attrs["ordered"]) is True
        assert spec.encoding_type(root["X"]) == spec.CSR_MATRIX
        assert has_valid_anndata_root_attrs(root)


def _is_null_in(element, backend: str) -> bool:
    """Is `element` a null in the spelling `backend` uses for one?"""
    if spec.encoding_type(element) != spec.NULL:
        return False
    if backend == "h5ad":
        return element.shape is None
    return element.shape == () and element.dtype == bool


@pytest.mark.parametrize("src_backend", ["h5ad", "zarr2", "zarr3"])
@pytest.mark.parametrize("dst_backend", ["h5ad", "zarr2", "zarr3"])
def test_a_null_copies_between_every_backend_pair(temp_dir, src_backend, dst_backend):
    """anndata 0.13 writes a store without `raw` as `raw: null`.

    On HDF5 that is an empty dataspace, which has no value to read, so copying
    one to Zarr raised a TypeError -- and with it every conversion and every
    `subset -o out.zarr` of such a store.
    """
    from tests.conftest import backend_path, backend_zarr_format

    src_path = backend_path(temp_dir, src_backend, "src")
    dst_path = backend_path(temp_dir, dst_backend, "dst")
    with open_store(src_path, "w", zarr_format=backend_zarr_format(src_backend)) as store:
        ew.write_null(store.root, "raw")

    with open_store(src_path, "r") as src, open_store(
        dst_path, "w", zarr_format=backend_zarr_format(dst_backend)
    ) as dst:
        copy_store_contents(src.root, dst.root)

    with open_store(dst_path, "r") as dst:
        assert _is_null_in(dst.root["raw"], dst_backend)


@pytest.mark.parametrize("src_backend", ["h5ad", "zarr2", "zarr3"])
@pytest.mark.parametrize("dst_backend", ["h5ad", "zarr2", "zarr3"])
def test_an_empty_chunked_array_copies_between_every_backend_pair(
    temp_dir, src_backend, dst_backend
):
    """Zarr keeps a chunk larger than its array; h5py refuses to create one."""
    from tests.conftest import backend_path, backend_zarr_format

    src_path = backend_path(temp_dir, src_backend, "src")
    dst_path = backend_path(temp_dir, dst_backend, "dst")
    with open_store(src_path, "w", zarr_format=backend_zarr_format(src_backend)) as store:
        if src_backend == "h5ad":
            store.root.create_dataset(
                "empty", shape=(0,), maxshape=(None,), chunks=(4,), dtype="i4"
            )
        else:
            store.root.create_array("empty", shape=(0,), chunks=(4,), dtype="i4")

    with open_store(src_path, "r") as src, open_store(
        dst_path, "w", zarr_format=backend_zarr_format(dst_backend)
    ) as dst:
        copy_store_contents(src.root, dst.root)

    with open_store(dst_path, "r") as dst:
        assert dst.root["empty"].shape == (0,)


@pytest.mark.parametrize("version", [2, 3])
def test_compressed_zarr_stays_compressed_in_hdf5(temp_dir, version):
    """Zarr codecs cannot cross to HDF5, but leaving the copy uncompressed
    made it several times the size of its source. Text is compressed as
    the rest is (F226), and text that was not stays so."""
    src_path, dst_path = temp_dir / "src.zarr", temp_dir / "dst.h5ad"
    with open_store(src_path, "w", zarr_format=version) as store:
        packed = store.root.create_array("packed", shape=(1000,), chunks=(100,), dtype="f4")
        packed[:] = 1.0
        store.root.create_array(
            "plain", shape=(1000,), chunks=(100,), dtype="f4",
            compressors=None,
        )
        ew.write_string_array(store.root, "text", ["a", "b"])
        plain_text = store.root.create_array(
            "plain_text", shape=(2,), chunks=(2,), dtype=str, compressors=None,
        )
        plain_text[:] = ["c", "d"]
        ew.write_scalar(store.root, "word", "e")

    with open_store(src_path, "r") as src, open_store(dst_path, "w") as dst:
        copy_store_contents(src.root, dst.root)

    with open_store(dst_path, "r") as dst:
        assert dst.root["packed"].compression == "gzip"
        assert dst.root["plain"].compression is None, "an uncompressed source stays so"
        assert dst.root["text"].compression == "gzip", "text is compressed as anndata does"
        assert dst.root["plain_text"].compression is None, "uncompressed text stays so"
        assert dst.root["word"].compression is None, "a scalar cannot be"
        assert np.all(dst.root["packed"][...] == 1.0)
        assert dst.root["text"].asstr()[...].tolist() == ["a", "b"]
        assert dst.root["plain_text"].asstr()[...].tolist() == ["c", "d"]


def _text_values(node):
    """A text element's dataset of values: the element itself, or the
    `values` of a `nullable-string-array`, as anndata 0.13 writes text
    under pandas 3."""
    return node if is_dataset(node) else node["values"]


@pytest.mark.parametrize("fmt", ["zarr2", "zarr3"])
def test_text_from_zarr_is_compressed_in_h5ad_as_anndata_compresses_it(temp_dir, fmt):
    """F226: a Zarr store written to h5ad kept its text uncompressed, the
    one kind of array the gzip given to compressed Zarr arrays skipped,
    and `--compression gzip` skipped it too. HDF5 keeps a 16-byte pointer
    into the file's heap for each value, so the obs index of 200,000
    barcodes took 3.2 MB where anndata's `write_h5ad(compression="gzip")`
    took 0.46, and the whole store was 32 to 44% larger than anndata's.
    Text is now compressed as anndata compresses it, to about its size;
    an h5ad copied without `--compression` keeps its text as it is."""
    import h5py
    from typer.testing import CliRunner

    from adata.cli import app
    from tests.perf_fixtures import write_anndata

    ad = pytest.importorskip("anndata")
    n = 20_000
    obj = ad.AnnData(X=np.zeros((n, 1), dtype="float32"))
    obj.obs_names = [f"AAACCTGAGAAACCAT-{i}" for i in range(n)]
    obj.obs["note"] = [f"cell note {i}" for i in range(n)]  # distinct: stays text
    source = write_anndata(obj, temp_dir / "in.zarr", fmt)
    reference = temp_dir / "anndata.h5ad"
    obj.write_h5ad(reference, compression="gzip")
    plain = temp_dir / "plain.h5ad"
    obj.write_h5ad(plain)

    runner = CliRunner()
    outputs = {
        "zarr": (source, temp_dir / "out.h5ad", []),
        "--compression": (plain, temp_dir / "gzip.h5ad", ["--compression", "gzip"]),
        "h5ad": (plain, temp_dir / "copy.h5ad", []),
    }
    for src, out, extra in outputs.values():
        result = runner.invoke(app, ["convert", str(src), "-o", str(out), *extra])
        assert result.exit_code == 0, _cli_out(result)

    with h5py.File(reference) as theirs:
        for label, (_, out, _) in outputs.items():
            with h5py.File(out) as ours:
                for key in ("obs/_index", "obs/note"):
                    mine, ref = _text_values(ours[key]), _text_values(theirs[key])
                    if label == "h5ad":
                        assert mine.compression is None, "an uncompressed h5ad stays so"
                    else:
                        assert mine.compression == ref.compression == "gzip", (label, key)
            back = ad.read_h5ad(out)
            assert back.obs_names.tolist() == obj.obs_names.tolist()
            assert back.obs["note"].tolist() == obj.obs["note"].tolist()
    # The heap holds the text itself, compressed by neither: the pointers
    # are what differ, and uncompressed they made the store 43% larger.
    expected = reference.stat().st_size
    for label in ("zarr", "--compression"):
        size = outputs[label][1].stat().st_size
        assert size <= 1.05 * expected, (
            f"{label}: {size:,} bytes against anndata's {expected:,} with gzip"
        )


def test_copy_tree_can_exclude_members(new_store):
    path, opener = new_store()
    with opener("a") as root:
        group = ew.write_mapping(root["uns"], "src")
        ew.write_scalar(group, "keep", 1)
        ew.write_scalar(group, "drop", 2)
        copy_tree(group, root["uns"], "dst", exclude={"drop"})
        assert "keep" in root["uns"]["dst"]
        assert "drop" not in root["uns"]["dst"]


def test_copy_tree_rejects_an_unsupported_object(new_store):
    path, opener = new_store()
    with opener("a") as root:
        with pytest.raises(TypeError, match="Unsupported object type"):
            copy_tree(object(), root["uns"], "x")


def test_copy_dataset_preserves_a_scalar(new_store):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_scalar(root["uns"], "s", 5)
        copy_dataset(root["uns"]["s"], root["uns"], "copy")
        assert root["uns"]["copy"][()] == 5


def test_copy_attrs_makes_values_json_safe_for_zarr(temp_dir):
    """Zarr attributes must be JSON; a numpy array there raises."""
    import h5py

    src_path = temp_dir / "src.h5ad"
    with h5py.File(src_path, "w") as f:
        f.attrs["arr"] = np.array([1, 2, 3])
        f.attrs["text"] = b"bytes"

    dst_path = temp_dir / "dst.zarr"
    with h5py.File(src_path, "r") as src, open_store(dst_path, "w") as dst:
        copy_attrs(src.attrs, dst.root.attrs, target_backend="zarr")

    with open_store(dst_path, "r") as dst:
        assert list(dst.root.attrs["arr"]) == [1, 2, 3]
        assert dst.root.attrs["text"] == "bytes"


def test_dataset_create_kwargs_carries_chunking_from_a_chunked_source(new_store):
    path, opener = new_store()
    with opener("a") as root:
        from adata.storage import create_dataset

        create_dataset(
            root["uns"], "a", shape=(10, 10), dtype="int64", chunks=(5, 5)
        )
        kwargs = dataset_create_kwargs(root["uns"]["a"], target_backend="hdf5")
        assert tuple(kwargs["chunks"]) == (5, 5)


def test_dataset_create_kwargs_drops_codecs_across_zarr_versions(temp_dir):
    """v2 numcodecs and v3 codec classes are not interchangeable."""
    src = temp_dir / "v3.zarr"
    with open_store(src, "w", zarr_format=3) as store:
        ew.write_dense(store.root, "a", np.arange(100).reshape(10, 10))

    with open_store(src, "r") as store:
        crossing = dataset_create_kwargs(
            store.root["a"], target_backend="zarr", zarr_format=2
        )
        staying = dataset_create_kwargs(
            store.root["a"], target_backend="zarr", zarr_format=3
        )

    assert "compressors" not in crossing and "compressor" not in crossing
    assert "compressors" in staying


def test_copy_path_duplicates_a_store_on_disk(temp_dir):
    src = temp_dir / "src.zarr"
    with open_store(src, "w") as store:
        ew.write_scalar(store.root, "x", 1)

    dst = temp_dir / "dst.zarr"
    copy_path(src, dst)
    with open_store(dst, "r") as store:
        assert store.root["x"][()] == 1


def test_copy_path_refuses_to_overwrite_a_zarr_store(temp_dir):
    src = temp_dir / "src.zarr"
    dst = temp_dir / "dst.zarr"
    for path in (src, dst):
        with open_store(path, "w"):
            pass
    with pytest.raises(FileExistsError):
        copy_path(src, dst)


# ---------------------------------------------------------------------------
# predicates


def test_group_and_dataset_predicates_agree_across_backends(new_store):
    path, opener = new_store()
    with opener("a") as root:
        ew.write_dense(root["uns"], "d", np.zeros(3))
        assert is_group(root["uns"]) and not is_dataset(root["uns"])
        assert is_dataset(root["uns"]["d"]) and not is_group(root["uns"]["d"])


def test_store_close_is_safe_to_call_twice(temp_dir):
    store = open_store(temp_dir / "x.h5ad", "w")
    store.close()
    store.close()


# ---------------------------------------------------------------------------
# regressions from review of #9


def test_target_format_is_taken_from_the_destination(temp_dir):
    """Callers that forget to pass a format must still get correct kwargs.

    Defaulting an unknown target to v3 meant v3-only options -- sharding
    especially -- were forwarded into v2 arrays, which reject them.
    """
    src_path = temp_dir / "v3.zarr"
    with open_store(src_path, "w", zarr_format=3) as store:
        ew.write_dense(store.root, "a", np.arange(64).reshape(8, 8))

    dst_path = temp_dir / "v2.zarr"
    with open_store(src_path, "r") as src, open_store(
        dst_path, "w", zarr_format=2
    ) as dst:
        kwargs = dataset_create_kwargs(
            src.root["a"], target_backend="zarr", dst_parent=dst.root
        )
        assert "shards" not in kwargs
        assert "compressors" not in kwargs and "compressor" not in kwargs

        # With no destination and no format, nothing version-specific travels.
        blind = dataset_create_kwargs(src.root["a"], target_backend="zarr")
        assert "shards" not in blind


@pytest.mark.parametrize("target", [2, 3])
def test_subsetting_a_sharded_v3_store(temp_dir, target):
    """A shard must survive or be dropped, never break array creation.

    Zarr requires a shard to be a whole number of chunks, so clamping the
    chunk to the subset size invalidates the source's shard geometry.
    """
    src_path = temp_dir / "src.zarr"
    with open_store(src_path, "w", zarr_format=3) as store:
        root = store.root
        ew.write_dataframe_header(root, "obs", [f"c{i}" for i in range(8)], [])
        ew.write_dataframe_header(root, "var", [f"g{i}" for i in range(4)], [])
        ew.ensure_anndata_skeleton(root)
        from adata.storage import create_dataset

        matrix = create_dataset(
            root, "X", shape=(8, 4), dtype="float32",
            chunks=(4, 2), shards=(8, 4),
        )
        matrix[...] = np.arange(32, dtype="float32").reshape(8, 4)
        spec.set_encoding(matrix, spec.ARRAY)

    names = temp_dir / "keep.txt"
    names.write_text("c0\nc2\nc4\n")
    out = temp_dir / f"out{target}.zarr"

    from adata.core.subset import subset_h5ad
    from rich.console import Console

    subset_h5ad(
        file=src_path, output=out, obs_file=names, var_file=None,
        console=Console(stderr=True), zarr_format=target,
    )

    with open_store(out, "r") as store:
        assert store.zarr_format == target
        assert store.root["X"].shape == (3, 4)
        expected = np.arange(32, dtype="float32").reshape(8, 4)[[0, 2, 4]]
        assert np.array_equal(store.root["X"][...], expected)


def test_fitting_a_chunk_keeps_its_shard_in_whole_chunks():
    """F033: a clamped chunk dropped the shard, so an output of anndata
    0.13's sharded layout kept only its 1 KB inner chunks, a file each.
    The shard is clamped with the chunk now, to a whole number of them."""
    kept = fit_chunks({"chunks": (4, 2), "shards": (8, 4)}, (100, 100), backend="zarr")
    assert kept["shards"] == (8, 4), "an unclamped chunk keeps its shard"

    clamped = fit_chunks({"chunks": (4, 2), "shards": (8, 4)}, (3, 4), backend="zarr")
    assert clamped["chunks"] == (3, 2)
    assert clamped["shards"] == (3, 4)

    # A shard larger than the array is clamped to it, in whole chunks.
    fitted = fit_chunks({"chunks": (4, 2), "shards": (64, 4)}, (10, 4), backend="zarr")
    assert fitted["shards"] == (12, 4)


def test_fitting_cuts_a_unit_too_large_to_hold_along_its_rows():
    """A shard whose rows across the array come to more than the write
    budget is cut to fewer whole inner chunks; one inner chunk too many
    for it is cut too, and so is an unsharded chunk."""
    kw = {"chunks": (16, 8), "shards": (4096, 64)}
    cut = fit_chunks(kw, (8192, 64), backend="zarr", itemsize=4, unit_bytes=64 * 4 * 160)
    assert cut["chunks"] == (16, 8)
    assert cut["shards"] == (160, 64)

    tight = fit_chunks(kw, (8192, 64), backend="zarr", itemsize=4, unit_bytes=64 * 4 * 10)
    assert tight["chunks"] == (10, 8) and tight["shards"] == (10, 64)

    plain = fit_chunks({"chunks": (1000, 8)}, (8192, 64), backend="hdf5", itemsize=4,
                       unit_bytes=64 * 4 * 100)
    assert plain["chunks"] == (100, 8)

    within = fit_chunks(kw, (8192, 64), backend="zarr", itemsize=4)
    assert within == kw, "a unit within the budget is kept as it is"


def test_fitting_handles_one_dimensional_chunks():
    assert fit_chunks({"chunks": (100,)}, (5,), backend="hdf5")["chunks"] == (5,)
    assert fit_chunks({}, (5,), backend="hdf5") == {}


def test_fitting_leaves_a_zero_length_hdf5_dataset_to_choose_its_chunks():
    """No chunk fits a zero-length dimension, and h5py rejects any it is given.

    Zarr accepts a chunk larger than its array, so it keeps the source's.
    """
    kw = {"chunks": (1,), "compression": "gzip"}
    assert fit_chunks(kw, (0,), backend="hdf5") == {"compression": "gzip"}
    assert fit_chunks(kw, (0,), backend="zarr") == kw


# ---------------------------------------------------------------------------
# read sizing


def test_read_step_grows_past_a_pathological_source_chunk():
    """A `(1, n_cols)` source must not be copied one row per read.

    Forwarding the source's chunk height meant inheriting whatever the writer
    chose. On a network filesystem each read is a round-trip, so a row-chunked
    million-cell store spent the whole copy waiting on latency.
    """
    from adata.storage import TARGET_READ_BYTES, _chunk_step, _row_bytes

    shape, chunks, dtype = (1_000_000, 30_000), (1, 30_000), np.dtype("float32")
    step = _chunk_step(shape, chunks, dtype)

    assert step > 1, "the source chunk height is no longer used verbatim"
    assert step * _row_bytes(shape, dtype) >= TARGET_READ_BYTES // 2


def test_read_step_stays_a_whole_number_of_source_chunks():
    """Reading part of a chunk still costs decompressing all of it."""
    from adata.storage import _chunk_step

    for chunk_rows in (1, 7, 100, 65_536):
        step = _chunk_step((10_000_000,), (chunk_rows,), np.dtype("int64"))
        assert step % chunk_rows == 0


def test_read_step_never_exceeds_the_dataset():
    from adata.storage import _chunk_step

    assert _chunk_step((10,), (1,), np.dtype("int64")) == 10
    assert _chunk_step((), None, np.dtype("int64")) == 1
    assert _chunk_step((0,), None, np.dtype("int64")) == 1


def test_read_step_bounds_peak_memory():
    """A wide unchunked source used to read 1024 rows however wide they were."""
    from adata.storage import TARGET_READ_BYTES, _chunk_step, _row_bytes

    cases = [
        ((1_000_000, 30_000), None, np.dtype("float32")),
        ((1_000_000, 50), (1, 50), np.dtype("float32")),
        ((200_000_000,), (65_536,), np.dtype("int64")),
    ]
    for shape, chunks, dtype in cases:
        step = _chunk_step(shape, chunks, dtype)
        assert step * _row_bytes(shape, dtype) <= 2 * TARGET_READ_BYTES


def test_row_bytes_does_not_trust_a_vlen_itemsize():
    """h5py reports itemsize 8 for vlen str -- that is the pointer, not the text."""
    import h5py

    from adata.storage import VLEN_ELEMENT_BYTES, _row_bytes

    assert _row_bytes((10,), h5py.string_dtype(encoding="utf-8")) == VLEN_ELEMENT_BYTES
    assert _row_bytes((10,), np.dtype("O")) == VLEN_ELEMENT_BYTES
    assert _row_bytes((10, 4), np.dtype("float32")) == 16


def test_copy_dataset_of_a_row_chunked_source_round_trips(new_store):
    """The larger read step must not change what lands on disk."""
    path, opener = new_store()
    with opener("a") as root:
        from adata.storage import create_dataset

        values = np.arange(400, dtype="float32").reshape(100, 4)
        create_dataset(root["uns"], "src", data=values, chunks=(1, 4))
        copy_dataset(root["uns"]["src"], root["uns"], "dst")
        assert np.array_equal(root["uns"]["dst"][...], values)


# ---------------------------------------------------------------------------
# Data held outside the file


def _anndata_root(f) -> None:
    import h5py

    f.attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
    for key, n in (("obs", 1), ("var", 8)):
        frame = ew.write_dataframe_header(f, key, [f"{key}{i}" for i in range(n)], [])
        assert isinstance(frame, h5py.Group)


def _outside_file(temp_dir, kind: str):
    """An h5ad whose X takes its data from another file."""
    import h5py

    other = temp_dir / "other.bin"
    other.write_bytes(bytes(range(8)))
    path = temp_dir / f"{kind}.h5ad"
    with h5py.File(temp_dir / "other.h5", "w") as f:
        f.create_dataset("data", data=np.arange(8, dtype="u1").reshape(1, 8))
    with h5py.File(path, "w") as f:
        _anndata_root(f)
        if kind == "external":
            ds = f.create_dataset("X", shape=(1, 8), dtype="u1", external=[(str(other), 0, 8)])
        elif kind == "virtual":
            layout = h5py.VirtualLayout(shape=(1, 8), dtype="u1")
            layout[:] = h5py.VirtualSource(str(temp_dir / "other.h5"), "data", shape=(1, 8))
            ds = f.create_virtual_dataset("X", layout)
        else:
            f["X"] = h5py.ExternalLink(str(temp_dir / "other.h5"), "data")
            return path
        spec.set_encoding(ds, spec.ARRAY)
    return path


KINDS = ["external", "virtual", "link"]


def _cli_out(result) -> str:
    import re

    text = result.stdout + (result.stderr or "")
    return " ".join(re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", text).split())


@pytest.mark.parametrize("kind", KINDS)
def test_a_store_reading_another_file_is_refused_on_opening(temp_dir, kind):
    """F041: a dataset or link whose data lives in another file was read
    like any other, and copied into the output."""
    from adata.storage import ExternalDataError

    path = _outside_file(temp_dir, kind)
    with pytest.raises(ExternalDataError, match=r"/X (keeps its data|is a virtual|is an external link)"):
        open_store(path, "r")
    with pytest.raises(ExternalDataError):
        open_store(path, "a")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "command",
    [
        ["convert", "{src}", "-o", "{tmp}/out.zarr"],
        ["convert", "{src}", "-o", "{tmp}/out.h5ad"],
        ["subset", "{src}", "-q", "_index == 'obs0'", "-o", "{tmp}/out.h5ad"],
        ["export", "array", "{src}", "X", "-o", "{tmp}/out.npy"],
        ["view", "{src}"],
    ],
    ids=["convert-zarr", "convert-h5ad", "subset", "export", "view"],
)
def test_every_command_refuses_a_store_reading_another_file(temp_dir, kind, command):
    """F041: commands read, copied and exported such data without a word."""
    from typer.testing import CliRunner

    from adata.cli import app

    src = _outside_file(temp_dir, kind)
    args = [a.format(src=src, tmp=temp_dir) for a in command]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1, _cli_out(result)
    assert "is refused" in _cli_out(result)
    assert not list(temp_dir.glob("out*"))


def test_an_hdf5_matrix_reading_another_file_is_refused_by_convert(temp_dir):
    """F041: the other converters open their HDF5 with h5py directly."""
    import h5py
    from typer.testing import CliRunner

    from adata.cli import app
    from tests.conftest import write_10x_h5

    h5 = write_10x_h5(
        temp_dir / "m.h5", np.eye(3, dtype=np.int32),
        barcodes=["a-1", "b-1", "c-1"], ids=["g1", "g2", "g3"], names=["G1", "G2", "G3"],
    )
    secret = temp_dir / "other.bin"
    secret.write_bytes(np.ones(3, dtype=np.int32).tobytes())
    with h5py.File(h5, "a") as f:
        del f["matrix/data"]
        f.create_dataset("matrix/data", shape=(3,), dtype=np.int32, external=[(str(secret), 0, 12)])
    result = CliRunner().invoke(app, ["convert", str(h5), "-o", str(temp_dir / "out.h5ad")])
    assert result.exit_code == 1
    assert "/matrix/data keeps its data in external files" in _cli_out(result)
    assert not (temp_dir / "out.h5ad").exists()


@pytest.mark.parametrize("kind", ["external", "virtual"])
def test_copy_tree_refuses_data_held_in_another_file(temp_dir, kind):
    """F041: a copy from a file not opened through open_store (MuData's
    modalities are copied from an h5py handle) is checked too."""
    import h5py

    from adata.storage import ExternalDataError

    src = _outside_file(temp_dir, kind)
    with h5py.File(src, "r") as f, open_store(temp_dir / "out.h5ad", "w") as dst:
        for compression in (None, "gzip"):
            with pytest.raises(ExternalDataError):
                copy_tree(f["X"], dst.root, f"X_{compression}", compression=compression)
        group = dst.root.create_group("holder")
        with pytest.raises(ExternalDataError):
            copy_tree(f, group, "everything")


def test_a_store_holding_only_its_own_data_opens(temp_dir):
    import h5py

    path = temp_dir / "plain.h5ad"
    with h5py.File(path, "w") as f:
        _anndata_root(f)
        f["X"] = np.ones((1, 8))
        f["alias"] = h5py.SoftLink("/X")
    with open_store(path, "r") as store:
        assert store.root["alias"].shape == (1, 8)


# ---------------------------------------------------------------------------
# Fill values and attributes


def test_a_fill_value_is_converted_with_the_dtype_or_left_out():
    """F071: a float source's fill went to a bool dataset unconverted, which
    h5py refuses; one the conversion would change is left to the default."""
    from adata.storage import _fill_as

    assert _fill_as(np.float32(1.0), np.bool_) == np.True_
    assert _fill_as(np.float64(7.0), np.int16) == 7
    assert _fill_as(np.float64(0.5), np.int16) is None
    assert _fill_as(np.float64(np.nan), np.int64) is None
    assert np.isnan(_fill_as(np.float32(np.nan), np.float64))
    assert _fill_as(np.int8(3), np.dtype([("a", "i4")])) is None


def test_only_a_numeric_fill_other_than_zero_is_carried(temp_dir):
    """F021: a record's fill, a value for each field, crashed h5py when the
    fields were text; and a zero fill is HDF5's default anyway."""
    import h5py

    path = temp_dir / "src.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("zero", shape=(4,), dtype="f4")
        f.create_dataset("nan", shape=(4,), dtype="f4", fillvalue=np.nan)
        f.create_dataset("records", shape=(4,), dtype=[("a", h5py.string_dtype()), ("b", "f4")])
    with h5py.File(path, "r") as f:
        assert "fillvalue" not in dataset_create_kwargs(f["zero"], target_backend="hdf5")
        assert np.isnan(dataset_create_kwargs(f["nan"], target_backend="hdf5")["fillvalue"])
        assert "fillvalue" not in dataset_create_kwargs(f["records"], target_backend="hdf5")
        with open_store(temp_dir / "dst.h5ad", "w") as dst:
            ds = copy_dataset(f["nan"], dst.root, "nan")
            assert np.isnan(ds.fillvalue)
            from adata.storage import create_dataset

            kw = dataset_create_kwargs(f["nan"], target_backend="hdf5")
            assert create_dataset(dst.root, "as_int", shape=(4,), dtype="i4", **kw).fillvalue == 0


def test_copy_attrs_decodes_nested_bytes_and_empties_for_zarr(temp_dir):
    """F130: bytes were decoded one level deep, and h5py.Empty not at all."""
    import h5py

    src_path = temp_dir / "src.h5ad"
    with h5py.File(src_path, "w") as f:
        f.attrs["grid"] = np.array([[b"a", b"b"], [b"c", b"d"]])
        f.attrs["nothing"] = h5py.Empty("f4")
        f.attrs["words"] = np.array(["x", "y"], dtype=h5py.string_dtype())
    with h5py.File(src_path, "r") as src, open_store(temp_dir / "dst.zarr", "w") as dst:
        copy_attrs(src.attrs, dst.root.attrs, target_backend="zarr")
    with open_store(temp_dir / "dst.zarr", "r") as dst:
        assert dst.root.attrs["grid"] == [["a", "b"], ["c", "d"]]
        assert dst.root.attrs["nothing"] is None
        assert dst.root.attrs["words"] == ["x", "y"]


def test_dataset_create_kwargs_keeps_a_v2_arrays_compression_or_its_absence(temp_dir):
    """F134, F135: a v2 array's codec was read through the deprecated
    `compressor`, and an uncompressed one forwarded nothing, so zarr gave it
    Blosc."""
    import numcodecs

    src = temp_dir / "v2.zarr"
    with open_store(src, "w", zarr_format=2) as store:
        store.root.create_array("zstd", data=np.arange(10), compressors=numcodecs.Zstd(level=5))
        store.root.create_array("none", data=np.arange(10), compressors=None)
    with open_store(src, "r") as store, open_store(temp_dir / "out.zarr", "w", zarr_format=2) as out:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            for key in ("zstd", "none"):
                kw = dataset_create_kwargs(store.root[key], target_backend="zarr", zarr_format=2)
                copy_dataset(store.root[key], out.root, key)
        assert out.root["zstd"].compressors == (numcodecs.Zstd(level=5),)
        assert out.root["none"].compressors == ()
        assert kw["compressors"] is None


def test_a_reference_to_an_object_no_link_names_is_refused(temp_dir):
    """F041: the check walked links, and an object reachable only through a
    reference -- here a legacy categorical's labels, created without a name
    and holding external data -- was never seen, and was read."""
    import h5py

    from adata.storage import ExternalDataError

    other = temp_dir / "other.bin"
    other.write_bytes(b"ABC")
    path = temp_dir / "anon.h5ad"
    with h5py.File(path, "w") as f:
        for key in ("obs", "var"):
            frame = f.create_group(key)
            frame.attrs.update({"_index": "_index", "encoding-type": "dataframe", "encoding-version": "0.1.0"})
            frame.create_dataset("_index", data=np.array([b"a", b"b", b"c"]))
        # A group linked to itself outlives its last name: what it holds is
        # then reachable by reference only.
        hidden = f.create_group("hidden")
        h5py.h5o.link(hidden.id, hidden.id, b"self")
        labels = hidden.create_dataset("labels", shape=(3,), dtype="S1", external=[(str(other), 0, 3)])
        codes = f["obs"].create_dataset("kind", data=np.array([0, 1, 2], dtype="i1"))
        codes.attrs["categories"] = labels.ref
        del f["hidden"]
    with pytest.raises(ExternalDataError, match="/obs/kind refers to an object with no name"):
        open_store(path, "r")
    with h5py.File(path, "r") as f:
        from adata.elements.read import categories_dataset

        with pytest.raises(ValueError, match="no name in the file"):
            categories_dataset(f["obs/kind"], f["obs"])


def _h5ad_with(path, build):
    """An h5ad as anndata writes it, with `build(file)` adding to it."""
    import h5py

    ad = pytest.importorskip("anndata")
    obj = ad.AnnData(X=np.arange(6, dtype="float32").reshape(3, 2))
    obj.obs_names = ["a", "b", "c"]
    obj.var_names = ["g1", "g2"]
    obj.write_h5ad(path)
    with h5py.File(path, "a") as f:
        build(f)
    return path


@pytest.mark.parametrize("form", ["record", "subarray", "sequence", "region"])
def test_references_in_any_form_but_a_plain_one_are_refused_on_opening(temp_dir, form):
    """F170: the guard followed references only where a dataset's own type
    was one. A record with a reference field -- here to a dataset created
    without a name, keeping its data in another file -- passed it, and
    `subset` wrote out.h5ad with exit 0, the reference copied as an address
    that points at nothing there. anndata writes no dataset holding
    references in another form, and a copy cannot repoint them, so one is
    refused before anything is read."""
    import h5py
    from typer.testing import CliRunner

    from adata.cli import app
    from adata.storage import ExternalDataError

    secret = temp_dir / "secret.bin"
    secret.write_bytes(b"SECRET-OUTSIDE-THE-FILE!")

    def build(f):
        hidden = f.create_dataset(None, shape=(24,), dtype="u1", external=[(str(secret), 0, 24)])
        if form == "record":
            dtype = np.dtype([("x", "i4"), ("r", h5py.ref_dtype)])
            value = np.zeros(1, dtype=dtype)
            value["r"][0] = hidden.ref
        elif form == "subarray":
            dtype = np.dtype([("r", h5py.ref_dtype, (2,))])
            value = np.zeros(1, dtype=dtype)
            value["r"][0] = [hidden.ref, h5py.Reference()]
        elif form == "sequence":
            dtype = h5py.vlen_dtype(h5py.ref_dtype)
            value = np.empty(1, dtype=dtype)
            value[0] = np.array([hidden.ref], dtype=h5py.ref_dtype)
        else:
            dtype = h5py.regionref_dtype
            value = np.array([hidden.regionref[0:4]], dtype=dtype)
        rec = f["uns"].create_dataset("rec", data=value, dtype=dtype)
        rec.attrs.update({
            "encoding-type": "rec-array" if form in ("record", "subarray") else "array",
            "encoding-version": "0.2.0",
        })

    src = _h5ad_with(temp_dir / "in.h5ad", build)
    with pytest.raises(ExternalDataError, match=r"/uns/rec holds (object|region) references"):
        open_store(src, "r")
    keep = temp_dir / "keep.txt"
    keep.write_text("a\nb\n")
    out = temp_dir / "out.h5ad"
    result = CliRunner().invoke(app, ["subset", str(src), "--obs", str(keep), "-o", str(out)])
    assert result.exit_code == 1, _cli_out(result)
    assert "is refused" in _cli_out(result) and "a copy cannot repoint them" in _cli_out(result)
    assert not out.exists()


def test_references_in_an_attribute_are_refused_by_a_copy_alone(temp_dir):
    """F170: references inside a compound or variable-length attribute --
    where netCDF-4 and h5py keep a dimension scale's links -- were copied
    by HDF5 as addresses in the source file, pointing at nothing in the
    output, exit 0, and dataset by dataset h5py wrote them out the same
    way. Nothing reads through them, so the input still opens; any copy of
    the element holding them is refused."""
    import re

    import h5py
    from typer.testing import CliRunner

    from adata.cli import app

    def build(f):
        scale = f["uns"].create_dataset("t", data=np.arange(3.0))
        scale.make_scale("t")
        values = f["uns"].create_dataset("v", data=np.arange(3.0))
        values.dims[0].attach_scale(scale)

    src = _h5ad_with(temp_dir / "in.h5ad", build)
    with open_store(src, "r") as store:
        assert store.root["uns/v"].dims[0][0].name == "/uns/t"
    runner = CliRunner()
    assert runner.invoke(app, ["ls", str(src)]).exit_code == 0
    for target, extra in [("out.h5ad", []), ("again.h5ad", ["--compression", "gzip"]), ("out.zarr", [])]:
        result = runner.invoke(app, ["convert", str(src), "-o", str(temp_dir / target), *extra])
        assert result.exit_code == 1, (target, _cli_out(result))
        assert re.search(r"(DIMENSION_LIST|REFERENCE_LIST)", _cli_out(result)), _cli_out(result)
        assert not (temp_dir / target).exists()


def test_the_guard_reads_only_what_a_dataset_of_references_holds(temp_dir):
    """F171: the guard read every dataset of references whole, as Python
    objects: a file of a few kilobytes claiming 30 million unwritten
    references made `adata ls` take 1.7 GB, and every other command as
    much. It reads what the file holds, a chunk at a time, as addresses,
    and follows each distinct address once; one to an object with no name,
    deep in the last chunk, is still found."""
    import tracemalloc

    import h5py

    from adata.storage import ExternalDataError, check_hdf5_contents

    path = temp_dir / "refs.h5"
    with h5py.File(path, "w") as f:
        target = f.create_dataset("target", data=np.arange(3))
        f.create_dataset(
            "unwritten", shape=(30_000_000,), dtype=h5py.ref_dtype,
            chunks=(1 << 16,), compression="gzip",
        )
        written = f.create_dataset(
            "written", shape=(1 << 20,), dtype=h5py.ref_dtype,
            chunks=(1 << 14,), compression="gzip",
        )
        written[...] = np.full(1 << 20, target.ref, dtype=h5py.ref_dtype)
    tracemalloc.start()
    try:
        with h5py.File(path, "r") as f:
            check_hdf5_contents(f, path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 16 << 20, f"the guard held {peak / 1e6:.0f} MB"

    with h5py.File(path, "a") as f:
        # A group linked to itself outlives its last name: what it holds is
        # then reachable by reference only.
        hidden = f.create_group("hidden")
        h5py.h5o.link(hidden.id, hidden.id, b"self")
        f["written"][(1 << 20) - 5] = hidden.create_dataset("labels", data=np.arange(3)).ref
        del f["hidden"]
    with pytest.raises(ExternalDataError, match="/written refers to an object with no name"):
        open_store(path, "r", require_anndata=False)


def test_a_dataset_of_references_in_chunks_too_large_to_read_is_refused(temp_dir):
    """F171: reading any part of a chunk decompresses it whole, so a single
    written chunk of 2**21 null references, a few kilobytes on disk, still
    held 16 MB however little of it the guard read: a dataset of references
    whose chunks hold more than it reads at once is refused."""
    import h5py

    from adata.storage import REFERENCE_BLOCK, ExternalDataError

    path = temp_dir / "huge.h5"
    with h5py.File(path, "w") as f:
        target = f.create_dataset("target", data=np.arange(3))
        huge = f.create_dataset(
            "huge", shape=(2 * REFERENCE_BLOCK,), dtype=h5py.ref_dtype,
            chunks=(2 * REFERENCE_BLOCK,), compression="gzip",
        )
        huge[0] = target.ref
    with pytest.raises(ExternalDataError, match="/huge is a dataset of object references in chunks of 2,097,152"):
        open_store(path, "r", require_anndata=False)


@pytest.mark.parametrize("layout", ["many-chunks", "many-references", "contiguous"])
def test_a_dataset_of_more_references_than_the_guard_follows_is_refused(temp_dir, layout, monkeypatch):
    """F171: what the guard read grew with what a file held: a 16 MB file
    of a million one-reference chunks took it 14 s and 94 MB, on every
    open, `ls` included. A dataset of references in more chunks, or
    holding more references, than it follows is refused from its layout
    and its index alone, before any is read. The limits, 65,536 chunks and
    16,777,216 references, are made small here."""
    import h5py

    import adata.storage as storage

    monkeypatch.setattr(storage, "REFERENCE_CHUNKS" if layout == "many-chunks" else "REFERENCE_LIMIT", 100)
    path = temp_dir / "refs.h5"
    with h5py.File(path, "w") as f:
        target = f.create_dataset("target", data=np.arange(3))
        chunks = {"many-chunks": (1,), "many-references": (500,), "contiguous": None}[layout]
        refs = f.create_dataset("refs", shape=(1000,), dtype=h5py.ref_dtype, chunks=chunks)
        refs[...] = np.full(1000, target.ref, dtype=h5py.ref_dtype)
    message = (
        "/refs is a dataset of object references in 1,000 chunks, more than the 100"
        if layout == "many-chunks"
        else "/refs holds 1,000 object references, more than the 100"
    )
    with pytest.raises(storage.ExternalDataError, match=message):
        open_store(path, "r", require_anndata=False)


def test_a_dataset_of_references_in_more_chunks_than_the_guard_follows_is_refused_at_once(temp_dir):
    """F171, at the real limit: 70,000 written chunks of one reference each
    are refused from the index's count, not read."""
    import h5py

    from adata.storage import ExternalDataError

    path = temp_dir / "refs.h5"
    with h5py.File(path, "w") as f:
        target = f.create_dataset("target", data=np.arange(3))
        refs = f.create_dataset("refs", shape=(70_000,), dtype=h5py.ref_dtype, chunks=(1,))
        refs[...] = np.full(70_000, target.ref, dtype=h5py.ref_dtype)
    with pytest.raises(ExternalDataError, match="in 70,000 chunks, more than the 65,536 adata follows"):
        open_store(path, "r", require_anndata=False)


def test_an_attribute_of_more_references_than_the_guard_follows_is_refused(temp_dir, monkeypatch):
    """F171: an attribute of references was read whole, and then whole
    again as Python objects to follow one of them: one of a million took
    74 MB, ten times its bytes, on every open. anndata 0.7 writes one
    reference an attribute; one holding more than the guard follows is
    refused from its shape before it is read. The limit, 65,536, is made
    small here."""
    import h5py

    import adata.storage as storage

    monkeypatch.setattr(storage, "REFERENCE_ATTRIBUTE_LIMIT", 10)
    path = temp_dir / "refs.h5"
    with h5py.File(path, "w") as f:
        target = f.create_dataset("target", data=np.arange(3))
        holder = f.create_dataset("holder", data=np.arange(3))
        holder.attrs.create("refs", np.full(11, target.ref, dtype=h5py.ref_dtype), dtype=h5py.ref_dtype)
        holder.attrs.create("few", np.full(10, target.ref, dtype=h5py.ref_dtype), dtype=h5py.ref_dtype)
    with pytest.raises(
        storage.ExternalDataError,
        match="/holder has an attribute 'refs' of 11 object references, more than the 10 adata follows in one",
    ):
        open_store(path, "r", require_anndata=False)


@pytest.mark.perf
def test_ls_of_a_file_claiming_millions_of_references_adds_no_memory(temp_dir):
    """F171, as the audit measured it: `adata ls` of a file of a few
    kilobytes, claiming 30 million unwritten references, added 1.7 GB."""
    import h5py

    from tests.perf_counters import peak_rss

    path = temp_dir / "refs.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("small", data=np.arange(10))
        f.create_dataset(
            "refs", shape=(30_000_000,), dtype=h5py.ref_dtype,
            chunks=(1 << 20,), compression="gzip",
        )
    assert path.stat().st_size < 100_000
    rss = peak_rss(["ls", str(path)])
    assert rss.added < 64e6, f"ls added {rss.added / 1e6:.0f} MB"


# ---------------------------------------------------------------------------
# Links in a Zarr store: read through as zarr reads them, never followed out


def _zarr_written_by_anndata(path, version=2):
    ad = pytest.importorskip("anndata")
    obj = ad.AnnData(X=np.arange(12, dtype="float32").reshape(4, 3))
    obj.obs_names = list("abcd")
    obj.var_names = list("xyz")
    obj.uns["k"] = 5
    previous = ad.settings.zarr_write_format
    ad.settings.zarr_write_format = version
    try:
        obj.write_zarr(path)
    finally:
        ad.settings.zarr_write_format = previous
    return obj


def _import_dict(src, out, tmp):
    from typer.testing import CliRunner

    from adata.cli import app

    extra = tmp / "extra.json"
    extra.write_text('{"a": 1}')
    return CliRunner().invoke(app, ["import", "dict", str(src), "uns/extra", str(extra), "-o", str(out)])


@pytest.mark.parametrize("version", [2, 3])
def test_a_store_kept_as_links_is_copied_as_the_store_they_link_to(temp_dir, version):
    """F172, what stays: datalad, git-annex and DVC keep each file of a
    store as a link into an object store outside it, and zarr reads through
    them, as anndata does. import's copy of such a store holds the files the
    links point at, and anndata reads it as it reads the store."""
    import os

    ad = pytest.importorskip("anndata")
    src = temp_dir / "in.zarr"
    obj = _zarr_written_by_anndata(src, version)
    objects = temp_dir / ".git" / "annex" / "objects"
    objects.mkdir(parents=True)
    for i, file in enumerate(sorted(p for p in src.rglob("*") if p.is_file())):
        kept = objects / f"key{i}"
        file.rename(kept)
        file.symlink_to(os.path.relpath(kept, file.parent))
    np.testing.assert_array_equal(ad.read_zarr(src).X, obj.X)

    out = temp_dir / "out.zarr"
    result = _import_dict(src, out, temp_dir)
    assert result.exit_code == 0, _cli_out(result)
    assert not [p for p in out.rglob("*") if p.is_symlink()]
    back = ad.read_zarr(out)
    np.testing.assert_array_equal(back.X, obj.X)
    assert list(back.obs_names) == list("abcd") and back.uns["extra"] == {"a": 1}


def test_a_link_that_is_no_file_of_an_element_stays_a_link_in_a_copy(temp_dir):
    """F172: copy_path copied with shutil.copytree, which follows every
    link, so in.zarr/stolen, a link to a private file outside the store and
    part of no element, came out in import's output as a regular file
    holding that file's bytes. A link zarr does not read is copied as the
    link it is, whether it lies beside the groups or in an array's folder."""
    import os

    ad = pytest.importorskip("anndata")
    src = temp_dir / "in.zarr"
    obj = _zarr_written_by_anndata(src)
    secret = temp_dir / "secret.txt"
    secret.write_text("SECRET-OUTSIDE-THE-STORE")
    (src / "stolen").symlink_to(secret)
    (src / "uns" / "notes.txt").symlink_to(os.path.relpath(secret, src / "uns"))
    (src / "X" / "README").symlink_to(secret)

    out = temp_dir / "out.zarr"
    result = _import_dict(src, out, temp_dir)
    assert result.exit_code == 0, _cli_out(result)
    for name in ("stolen", "uns/notes.txt", "X/README"):
        assert (out / name).is_symlink(), name
        assert os.readlink(out / name) == os.readlink(src / name)
    copied = [p for p in out.rglob("*") if p.is_file() and not p.is_symlink()]
    assert not [p for p in copied if b"SECRET" in p.read_bytes()]
    np.testing.assert_array_equal(ad.read_zarr(out).X, obj.X)


def test_a_link_to_a_folder_is_refused_before_the_copy_walks_it(temp_dir):
    """F172: copytree followed a link to a folder too, so a store holding a
    link to / copied the disk, and the codec check before the copy walked
    the disk as well. A copy does not go through a linked folder, which can
    lead out of the store: the store is refused, naming the link, and
    nothing behind it is read -- not even metadata there that the codec
    check would refuse."""
    import json

    from adata.storage import ZarrLinkError

    src = temp_dir / "in.zarr"
    _zarr_written_by_anndata(src)
    elsewhere = temp_dir / "elsewhere" / "deep"
    elsewhere.mkdir(parents=True)
    (elsewhere / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": [1], "chunks": [1], "dtype": "|O", "order": "C",
        "compressor": {"id": "pickle"}, "fill_value": None, "filters": None,
    }))
    (src / "uns" / "everything").symlink_to(temp_dir / "elsewhere", target_is_directory=True)

    out = temp_dir / "out.zarr"
    with pytest.raises(ZarrLinkError, match="uns/everything is a link to a folder"):
        copy_path(src, out)
    assert not out.exists()
    result = _import_dict(src, out, temp_dir)
    assert result.exit_code == 1
    assert "uns/everything is a link to a folder" in _cli_out(result)
    assert not out.exists()


def test_a_chunk_linked_to_nothing_is_refused_by_a_copy(temp_dir):
    """F172: where zarr reads a file, a link to nothing reads as a missing
    chunk, which zarr fills with the fill value: anndata reads such a store
    as zeros where its data should be (a git-annex file whose content was
    never fetched). A copy refuses it rather than carry the gap."""
    from adata.storage import ZarrLinkError

    ad = pytest.importorskip("anndata")
    src = temp_dir / "in.zarr"
    _zarr_written_by_anndata(src)
    chunk = src / "X" / "0.0"
    chunk.unlink()
    chunk.symlink_to(temp_dir / "not-fetched")
    assert not ad.read_zarr(src).X.any(), "zarr reads the missing chunk as zeros"

    out = temp_dir / "out.zarr"
    with pytest.raises(ZarrLinkError, match=r"X/0\.0 is a link to \S*not-fetched, which does not exist"):
        copy_path(src, out)
    assert not out.exists()


def test_convert_reads_a_chunk_through_its_link_as_anndata_does(temp_dir):
    """F172, the decision: a chunk that is a link to a file outside the
    store is read through, as zarr reads it for anndata, by `convert` as by
    a copy, since that is how datalad, git-annex and DVC keep a store: the
    output holds what anndata reads from the store."""
    from typer.testing import CliRunner

    from adata.cli import app

    ad = pytest.importorskip("anndata")
    src = temp_dir / "in.zarr"
    obj = _zarr_written_by_anndata(src)
    kept = temp_dir / "kept-elsewhere"
    (src / "X" / "0.0").rename(kept)
    (src / "X" / "0.0").symlink_to(kept)

    out = temp_dir / "out.h5ad"
    result = CliRunner().invoke(app, ["convert", str(src), "-o", str(out)])
    assert result.exit_code == 0, _cli_out(result)
    np.testing.assert_array_equal(ad.read_h5ad(out).X, ad.read_zarr(src).X)
    np.testing.assert_array_equal(ad.read_h5ad(out).X, obj.X)


@pytest.mark.parametrize(
    "version,name",
    [
        (2, "X/9.9"),
        (2, "X/0.0.0"),
        (2, "X/0/0"),
        (2, "X/.zmetadata"),
        (2, "uns/junk/.zattrs"),
        (3, "X/c/9/9"),
        (3, "X/0.0"),
        (3, "uns/.zattrs"),
    ],
    ids=[
        "past-the-grid", "another-rank", "another-separator", "an-index-in-an-array",
        "attributes-of-no-node", "v3-past-the-grid", "v3-another-encoding", "v3-v2-attributes",
    ],
)
def test_a_link_named_like_a_file_zarr_reads_elsewhere_stays_a_link(temp_dir, version, name):
    """F172: the copy judged a link by its name alone, so one named like a
    chunk or like a node's metadata where zarr reads no such file -- a key
    past the chunk grid, of another rank or key encoding, an index in an
    array, attributes of a folder that is no node -- still came out as a
    regular file holding a private file's bytes. Only the files zarr reads
    are read through: those an array's chunk key encoding names inside its
    grid, and the metadata its nodes keep."""
    ad = pytest.importorskip("anndata")
    src = temp_dir / "in.zarr"
    obj = _zarr_written_by_anndata(src, version)
    # JSON, as a private file worth taking can be: a metadata file that is
    # not is refused by the codec check, and zarr stops on it when it looks
    # into a folder.
    secret = temp_dir / "credentials.json"
    secret.write_text('{"token": "SECRET-OUTSIDE-THE-STORE"}')
    link = src / name
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(secret)

    out = temp_dir / "out.zarr"
    result = _import_dict(src, out, temp_dir)
    assert result.exit_code == 0, _cli_out(result)
    assert (out / name).is_symlink()
    copied = [p for p in out.rglob("*") if p.is_file() and not p.is_symlink()]
    assert not [p for p in copied if b"SECRET" in p.read_bytes()]
    np.testing.assert_array_equal(ad.read_zarr(out).X, obj.X)


_PLANTED_ARRAY = {
    "zarr_format": 2, "shape": [10], "chunks": [1], "dtype": "<f4", "order": "C",
    "compressor": None, "filters": None, "fill_value": 0,
}


@pytest.mark.parametrize(
    "version,planted,name",
    [
        (2, {"X/fake/.zgroup": {"zarr_format": 2}}, "X/fake/.zattrs"),
        (3, {"X/fake/.zgroup": {"zarr_format": 2}}, "X/fake/.zattrs"),
        (3, {"uns/fake/.zgroup": {"zarr_format": 2}}, "uns/fake/.zattrs"),
        (2, {"X/fake/.zarray": _PLANTED_ARRAY}, "X/fake/3"),
        (3, {"uns/fake/.zarray": _PLANTED_ARRAY}, "uns/fake/3"),
        (2, {"X/fake/.zgroup": {"zarr_format": 2}}, "X/fake/.zmetadata"),
        (2, {"uns/fake/.zgroup": {"zarr_format": 2}}, "uns/fake/.zmetadata"),
        (2, {}, "uns/fake/.zgroup"),
        (2, {}, "zarr.json"),
        (3, {}, "uns/.zgroup"),
        (3, {}, "uns/.zarray"),
    ],
    ids=[
        "group-inside-an-array", "v2-group-inside-a-v3-array", "v2-group-in-a-v3-store",
        "array-inside-an-array", "v2-array-in-a-v3-store", "index-of-a-group-inside-an-array",
        "index-of-a-group-below-the-root", "metadata-zarr-cannot-read",
        "v3-metadata-in-a-v2-store", "v2-group-metadata-in-a-v3-store", "v2-array-metadata-in-a-v3-store",
    ],
)
def test_metadata_planted_where_zarr_reaches_no_node_reads_no_link_through(temp_dir, version, planted, name):
    """F172: the copy took a folder for a node by the metadata sitting in
    it, so a store could plant a `.zgroup` or a `.zarray` where zarr never
    goes -- inside an array, or of the other Zarr version -- and have a link
    beside it, as its attributes, index or chunk, copied as the private
    file it points at; a link named as the other version's metadata, as a
    `.zgroup` zarr could not read, or as a group's index below the root,
    where zarr reads none, was read through too. A node is a folder zarr
    reaches going down the store's groups from its root, in the store's
    version, with metadata zarr could read, and only its files are read
    through."""
    import json

    ad = pytest.importorskip("anndata")
    src = temp_dir / "in.zarr"
    obj = _zarr_written_by_anndata(src, version)
    for path, document in planted.items():
        (src / path).parent.mkdir(parents=True, exist_ok=True)
        (src / path).write_text(json.dumps(document))
    secret = temp_dir / "credentials.json"
    secret.write_text('{"token": "SECRET-OUTSIDE-THE-STORE"}')
    link = src / name
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(secret)

    out = temp_dir / "out.zarr"
    copy_path(src, out)
    assert (out / name).is_symlink()
    copied = [p for p in out.rglob("*") if p.is_file() and not p.is_symlink()]
    assert not [p for p in copied if b"SECRET" in p.read_bytes()]
    if name != "zarr.json":  # which zarr, reading the v2 store, takes for v3
        np.testing.assert_array_equal(ad.read_zarr(out).X, obj.X)


@pytest.mark.parametrize(
    "version,encoding",
    [
        (2, {"name": "v2", "separator": "."}),
        (2, {"name": "v2", "separator": "/"}),
        (3, {"name": "default", "separator": "/"}),
        (3, {"name": "default", "separator": "."}),
        (3, {"name": "v2", "separator": "."}),
    ],
    ids=["v2-dot", "v2-slash", "v3-default", "v3-default-dot", "v3-v2"],
)
def test_chunks_linked_out_are_read_through_in_every_key_encoding(temp_dir, version, encoding):
    """F172, what stays: whichever chunk key encoding an array uses, each
    of its chunks kept as a link -- 0-d arrays' too -- is copied as the
    file it points at, and zarr reads the copy as it reads the store."""
    data = np.arange(12, dtype="f4").reshape(4, 3)
    src = temp_dir / "in.zarr"
    root = zarr.open_group(str(src), mode="w", zarr_format=version)
    root.create_array("a", shape=(4, 3), chunks=(2, 2), dtype="f4", chunk_key_encoding=encoding)[:] = data
    root.create_array("s", shape=(), dtype="f4", chunk_key_encoding=encoding)[...] = 7.0
    objects = temp_dir / "objects"
    objects.mkdir()
    for i, file in enumerate(sorted(p for p in src.rglob("*") if p.is_file())):
        kept = objects / f"key{i}"
        file.rename(kept)
        file.symlink_to(kept)

    out = temp_dir / "out.zarr"
    copy_path(src, out)
    assert not [p for p in out.rglob("*") if p.is_symlink()]
    copy = zarr.open_group(str(out), mode="r")
    np.testing.assert_array_equal(copy["a"][:], data)
    assert copy["s"][...] == 7.0


def test_a_link_among_an_array_s_chunks_is_refused_when_its_keys_cannot_be_told(temp_dir):
    """F172: which files of an array are its chunks comes from its
    metadata. A link among them, in an array whose metadata names a chunk
    key encoding zarr does not have, is refused rather than guessed at:
    kept as a link it could leave the copy reading fill values, and read
    through it could carry a file that is no chunk."""
    import json

    from adata.storage import ZarrLinkError

    src = temp_dir / "in.zarr"
    _zarr_written_by_anndata(src, 3)
    metadata = src / "X" / "zarr.json"
    document = json.loads(metadata.read_text())
    document["chunk_key_encoding"] = {"name": "made-up"}
    metadata.write_text(json.dumps(document))
    chunk = next(p for p in (src / "X").rglob("*") if p.is_file() and p.name != "zarr.json")
    kept = temp_dir / "kept"
    chunk.rename(kept)
    chunk.symlink_to(kept)

    out = temp_dir / "out.zarr"
    with pytest.raises(ZarrLinkError, match="X keeps its chunks, and its metadata does not say which files those are"):
        copy_path(src, out)
    assert not out.exists()


def test_the_hdf5_files_of_a_folder_are_checked_through_linked_folders(temp_dir):
    """F041: the folder walk did not follow a linked subfolder, which the
    converters' own globs do."""
    import h5py

    from adata.storage import ExternalDataError, check_hdf5_inputs

    outs = temp_dir / "outs"
    real = temp_dir / "elsewhere" / "binned"
    real.mkdir(parents=True)
    outs.mkdir()
    (outs / "binned_outputs").symlink_to(real, target_is_directory=True)
    (real / "loop").symlink_to(outs, target_is_directory=True)
    other = temp_dir / "other.bin"
    other.write_bytes(bytes(4))
    with h5py.File(real / "matrix.h5", "w") as f:
        f.create_dataset("data", shape=(4,), dtype="u1", external=[(str(other), 0, 4)])
    with pytest.raises(ExternalDataError, match="matrix.h5' is refused: /data keeps its data"):
        check_hdf5_inputs(outs)
