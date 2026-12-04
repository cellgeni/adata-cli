"""The direct-I/O reader (`storage.rawio`) against h5py, byte for byte.

Every read it serves must be exactly what `ds[a:b]` returns from h5py:
the same dtype (byte order included), shape and bytes. Every dataset it
does not handle must go to h5py untouched. On Linux CI the reads go
through O_DIRECT; on macOS, which has none, through the page cache.
"""

from __future__ import annotations

import errno
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np
import pytest

from adata.storage import open_hdf5, open_store, rawio
from adata.storage.fsinfo import LUSTRE, NFS
from adata.storage.rawio import DirectDataset, DirectFile, DirectGroup

KiB = 1 << 10
MiB = 1 << 20


@contextmanager
def direct(path: Path, **kwargs) -> Iterator[h5py.File]:
    """`path` opened through the reader, forced on."""
    rawio.set_mode("direct")
    handle = rawio.open_file(path, **kwargs)
    try:
        assert isinstance(handle, DirectFile)
        yield handle
    finally:
        handle.close()


def same(got: np.ndarray, want: np.ndarray) -> None:
    got, want = np.asarray(got), np.asarray(want)
    assert got.dtype == want.dtype
    assert got.dtype.byteorder == want.dtype.byteorder
    assert got.shape == want.shape
    if got.dtype.hasobject:
        assert got.tolist() == want.tolist()
    else:
        assert got.tobytes() == want.tobytes()


def check_slices(path: Path, name: str, *, seed: int = 0, count: int = 40) -> None:
    """Random row slices of `name`, read both ways, compared."""
    rng = np.random.default_rng(seed)
    with h5py.File(path, "r") as ref, direct(path) as handle:
        want, got = ref[name], handle[name]
        assert isinstance(got, DirectDataset)
        n = want.shape[0]
        bounds = [(0, n), (0, 0), (n, n), (n - 1, n), (0, 1), (-5, n + 10), (n // 2, n // 2 + 1)]
        for _ in range(count):
            a = int(rng.integers(0, n + 1))
            bounds.append((a, int(rng.integers(a, n + 3))))
        for a, b in bounds:
            same(got[a:b], want[a:b])
        assert handle._adata_engine.chunk_map(got) is not None


DTYPES = ["int64", "float64", "int32", "float32", "int8", "uint16", "float16", "bool", ">f8", ">i4", ">u8"]


def _values(dtype: str, shape, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if dtype == "bool":
        return rng.random(shape) > 0.5
    return (rng.random(shape) * 1000).astype(dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_contiguous_rows_match_h5py_byte_for_byte(tmp_path, dtype):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=_values(dtype, 20011))
        f.create_dataset("m", data=_values(dtype, (3001, 7)))
    check_slices(path, "v")
    check_slices(path, "m")


@pytest.mark.parametrize("dtype", DTYPES)
def test_chunked_rows_match_h5py_byte_for_byte(tmp_path, dtype):
    """Chunks of 1,001 elements: a chunk is never a whole number of pages,
    and the last one is cut short by the end of the array."""
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=_values(dtype, 20011), chunks=(1001,))
    check_slices(path, "v")


@pytest.mark.parametrize("dtype", ["float32", ">f8", "bool", "int16"])
def test_two_dimensional_tiles_with_ragged_edges_match_h5py(tmp_path, dtype):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("tiles", data=_values(dtype, (5003, 77)), chunks=(97, 13))
        f.create_dataset("wide", data=_values(dtype, (5003, 77)), chunks=(97, 77))
        f.create_dataset("wider", data=_values(dtype, (503, 50)), chunks=(64, 64), maxshape=(None, None))
        f.create_dataset("tall", data=_values(dtype, (50, 9)), chunks=(64, 4), maxshape=(None, 9))
    for name in ("tiles", "wide", "wider", "tall"):
        check_slices(path, name)


def test_unwritten_chunks_read_as_the_fill_value(tmp_path):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        v = f.create_dataset("v", shape=(50000,), dtype="i8", chunks=(1000,), fillvalue=-5)
        v[3000:7000] = 3
        v[48500:] = 9
        m = f.create_dataset("m", shape=(500, 300), dtype=">f8", chunks=(64, 64), fillvalue=1.5)
        m[100:200, 64:200] = 2
        f.create_dataset("none", shape=(4000,), dtype="f4", chunks=(100,), fillvalue=7)
    for name in ("v", "m"):
        check_slices(path, name)
    with h5py.File(path, "r") as ref, direct(path) as handle:
        same(handle["none"][10:3900], ref["none"][10:3900])


def test_rows_of_no_columns_match_h5py(tmp_path):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("c", shape=(100, 0), dtype="f4")
        f.create_dataset("k", shape=(100, 0), dtype="f4", chunks=(10, 1), maxshape=(None, None))
    with h5py.File(path, "r") as ref, direct(path) as handle:
        for name in ("c", "k"):
            same(handle[name][5:50], ref[name][5:50])


def test_chunks_stored_out_of_order_are_put_in_place(tmp_path):
    """A dataset written from its end: its chunks lie in the file in the
    reverse of their order, at addresses that are not even aligned."""
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("pad", data=np.zeros(3, "u1"))
        v = f.create_dataset("v", shape=(10000,), dtype="i4", chunks=(1000,))
        for k in range(9, -1, -1):
            v[k * 1000 : (k + 1) * 1000] = np.arange(k * 1000, (k + 1) * 1000)
    check_slices(path, "v")


def test_a_chunk_map_holds_runs_of_the_file_not_every_possible_chunk(tmp_path):
    """The map held an int64 for every chunk a dataset could have, written
    or not: 8 GB for a (10**12,) dataset in chunks of 1,000, to read a
    few rows of it."""
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        huge = f.create_dataset("huge", shape=(10**12,), dtype="f4", chunks=(1000,), fillvalue=2)
        huge[5_000_000_000 : 5_000_002_500] = 7
        f.create_dataset("v", data=np.arange(400_000, dtype="i4"), chunks=(1000,))
    with h5py.File(path, "r") as ref, direct(path) as handle:
        cmap = handle._adata_engine.chunk_map(handle["huge"])
        assert cmap.runs.nbytes <= 2 * rawio.RUN_BYTES
        for a, b in ((0, 10), (4_999_999_000, 5_000_003_000), (10**12 - 5, 10**12)):
            same(handle["huge"][a:b], ref["huge"][a:b])
        # 400 chunks written in order: a handful of runs, not 400.
        cmap = handle._adata_engine.chunk_map(handle["v"])
        assert len(cmap.runs) < 40
        check_slices(path, "v")
    assert rawio._MAPS["bytes"] == 0


def test_a_dataset_whose_chunk_map_would_not_fit_is_left_to_h5py(tmp_path, monkeypatch):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        v = f.create_dataset("v", shape=(10000,), dtype="i4", chunks=(1000,))
        for k in range(9, -1, -1):  # ten runs of one chunk
            v[k * 1000 : (k + 1) * 1000] = np.arange(k * 1000, (k + 1) * 1000)
        f.create_dataset("w", data=np.arange(10000, dtype="i4"), chunks=(1000,))
    monkeypatch.setattr(rawio, "MAP_BYTES", 5 * rawio.RUN_BYTES)
    with h5py.File(path, "r") as ref, direct(path) as handle:
        engine = handle._adata_engine
        assert engine.chunk_map(handle["v"]) is None
        same(handle["v"][3:9000], ref["v"][3:9000])
        assert engine.chunk_map(handle["w"]) is not None
        assert rawio._MAPS["bytes"] == engine.chunk_map(handle["w"]).runs.nbytes
    assert rawio._MAPS["bytes"] == 0


@pytest.mark.parametrize("layout", ["tiles", "reversed"])
def test_a_chunk_larger_than_a_request_is_read_in_parts(tmp_path, monkeypatch, layout):
    """A chunk was read whole into one buffer: with a 1 MiB buffer and 2 MiB
    chunks, each buffer was 2 MiB while the budget counted 512 KiB."""
    path = tmp_path / "a.h5"
    values = np.arange(2000 * 1500, dtype="f8").reshape(2000, 1500)
    with h5py.File(path, "w") as f:
        if layout == "tiles":
            f.create_dataset("m", data=values, chunks=(512, 512))
        else:
            m = f.create_dataset("m", shape=(2000, 1500), dtype="f8", chunks=(200, 1500))
            for k in range(9, -1, -1):
                m[k * 200 : (k + 1) * 200] = values[k * 200 : (k + 1) * 200]
    monkeypatch.setenv("ADATA_IO_BUFFER", "1M")
    sizes, asked = [], []
    real_aligned, real_request = rawio._aligned, rawio._read_request
    monkeypatch.setattr(rawio, "_aligned", lambda n: sizes.append(n) or real_aligned(n))
    monkeypatch.setattr(
        rawio, "_read_request", lambda source, view, *a: asked.append(view.nbytes)
        or real_request(source, view, *a)
    )
    with h5py.File(path, "r") as ref, direct(path) as handle:
        assert handle._adata_engine.profile.request_bytes == 512 * KiB
        same(handle["m"][10:12], ref["m"][10:12])
        # Two rows of three tiles, not three 2 MiB tiles.
        assert sum(asked) <= 3 * 2 * 512 * 8 + 6 * rawio.ALIGN or layout != "tiles"
        for a, b in ((0, 2000), (37, 1203), (1999, 2000), (400, 401)):
            same(handle["m"][a:b], ref["m"][a:b])
    assert sizes and max(sizes) <= 512 * KiB


def test_values_at_an_unaligned_file_offset_come_back_aligned(tmp_path):
    """HDF5 put this dataset at byte 2051; numpy, and what it hands arrays
    to, expects float64 on an 8-byte boundary."""
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("pad", data=np.zeros(3, "u1"))
        f.create_dataset("x", data=np.arange(1000, dtype="f8"))
    with h5py.File(path, "r") as ref, direct(path) as handle:
        assert ref["x"].id.get_offset() % 8
        values = handle["x"][1:999]
        assert values.flags.aligned and values.flags.c_contiguous
        same(values, ref["x"][1:999])


def test_rows_that_are_one_run_of_the_file_are_read_into_the_result(tmp_path, monkeypatch):
    """A contiguous dataset, a 1-D chunked one written in order, and a 2-D
    one chunked across its width need no copy chunk by chunk."""
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("c", data=np.arange(5000, dtype="f4"))
        f.create_dataset("k", data=np.arange(5000, dtype="f4"), chunks=(100,))
        f.create_dataset("w", data=np.ones((500, 8), "i4"), chunks=(64, 8))

    def no_copy(*args, **kwargs):
        raise AssertionError("assembled chunk by chunk")

    monkeypatch.setattr(rawio.ChunkMap, "_assemble", no_copy)
    with h5py.File(path, "r") as ref, direct(path) as handle:
        for name in ("c", "k", "w"):
            same(handle[name][17:433], ref[name][17:433])


@pytest.mark.parametrize(
    "key",
    [
        slice(None), slice(5, 90), slice(-30, None), slice(5, 90, 1), Ellipsis, (),
        (slice(5, 90),), (slice(5, 90), slice(None)), (slice(5, 90), Ellipsis),
        (slice(5, 90), slice(0, 6)), (slice(5, 90), slice(None), Ellipsis),
        slice(np.int64(3), np.int64(50)),
    ],
)
def test_row_slices_read_through_the_reader(tmp_path, monkeypatch, key):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("m", data=np.arange(600, dtype="f8").reshape(100, 6), chunks=(10, 6))
    calls = []
    real = rawio.read_rows
    monkeypatch.setattr(rawio, "read_rows", lambda *a: calls.append(a) or real(*a))
    with h5py.File(path, "r") as ref, direct(path) as handle:
        same(handle["m"][key], ref["m"][key])
    assert len(calls) == 1


@pytest.mark.parametrize(
    "key",
    [
        5, -1, slice(None, None, 2), slice(5, 90, 3), [1, 5, 9], np.array([0, 3]),
        (slice(5, 90), slice(1, 3)), (slice(5, 90), 2), (Ellipsis, slice(1, 3)),
        (slice(None), [0, 2]), np.arange(100) % 3 == 0, (slice(5, 90), slice(None, None, 2)),
    ],
)
def test_other_selections_go_to_h5py(tmp_path, monkeypatch, key):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("m", data=np.arange(600, dtype="f8").reshape(100, 6), chunks=(10, 6))
    monkeypatch.setattr(rawio, "read_rows", lambda *a: pytest.fail("read by the reader"))
    with h5py.File(path, "r") as ref, direct(path) as handle:
        same(handle["m"][key], ref["m"][key])


def test_a_read_with_a_new_dtype_goes_to_h5py(tmp_path, monkeypatch):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=np.arange(100, dtype="i4"))
    monkeypatch.setattr(rawio, "read_rows", lambda *a: pytest.fail("read by the reader"))
    with direct(path) as handle:
        same(handle["v"].astype("f8")[3:9], np.arange(3, 9, dtype="f8"))


def _refused(f: h5py.File) -> None:
    rng = np.random.default_rng(1)
    values = rng.random(5000)
    f.create_dataset("gzip", data=values, chunks=(500,), compression="gzip")
    f.create_dataset("shuffle", data=values, chunks=(500,), shuffle=True)
    f.create_dataset("lzf", data=values, chunks=(500,), compression="lzf")
    f.create_dataset("fletcher32", data=values, chunks=(500,), fletcher32=True)
    f.create_dataset("text", data=np.array([f"cell{i}" for i in range(5000)], dtype=object),
                     dtype=h5py.string_dtype())
    f.create_dataset("bytes", data=np.array([b"ab", b"cd"] * 2500))
    f.create_dataset("compound", data=np.array(
        [(i, i / 2) for i in range(5000)], dtype=[("a", "i4"), ("b", "f8")]))
    f.create_dataset("complex", data=values.astype("c16"))
    f.create_dataset("enum", data=np.arange(5000) % 3,
                     dtype=h5py.enum_dtype({"a": 0, "b": 1, "c": 2}, basetype="i1"))
    f.create_dataset("three_d", data=values[:4992].reshape(16, 312, 1))
    f.create_dataset("compact", data=np.arange(10, dtype="i4"),
                     **({"compact": True} if False else {}))
    f.create_dataset("scalar", data=3.5)
    f.create_dataset("empty", shape=(0,), dtype="f8")
    f.create_dataset("unwritten", shape=(5000,), dtype="f8")


@pytest.mark.parametrize(
    "name",
    ["gzip", "shuffle", "lzf", "fletcher32", "text", "bytes", "compound", "complex",
     "enum", "three_d", "scalar", "empty", "unwritten"],
)
def test_datasets_the_reader_does_not_handle_go_to_h5py(tmp_path, monkeypatch, name):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        _refused(f)
    monkeypatch.setattr(rawio, "read_rows", lambda *a: pytest.fail("read by the reader"))
    with h5py.File(path, "r") as ref, direct(path) as handle:
        got, want = handle[name], ref[name]
        assert handle._adata_engine.chunk_map(got) is None
        if want.shape:
            same(got[: want.shape[0] // 2], want[: want.shape[0] // 2])
            same(got[...], want[...])
        else:
            assert got[()] == want[()]


def test_a_refused_dataset_is_examined_once(tmp_path, monkeypatch):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("g", data=np.arange(1000.0), chunks=(100,), compression="gzip")
    built = []
    real = rawio.ChunkMap.__init__
    monkeypatch.setattr(rawio.ChunkMap, "__init__", lambda self, *a: built.append(1) or real(self, *a))
    with direct(path) as handle:
        for start in range(0, 1000, 100):
            handle["g"][start : start + 100]
    assert len(built) == 1


def test_a_file_opened_for_writing_is_left_to_h5py(tmp_path):
    path = tmp_path / "a.h5ad"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=np.arange(100))
    rawio.set_mode("direct")
    with open_store(path, "r+", require_anndata=False) as store:
        assert type(store.root) is h5py.File
        assert type(store.root["v"]) is h5py.Dataset
    with h5py.File(path, "r+") as handle, pytest.raises(rawio.Unsupported):
        rawio.Engine(handle, str(path), LUSTRE, "lustre")
    with open_store(path, "r", require_anndata=False) as store:
        assert isinstance(store.root, DirectFile)


def test_a_file_with_a_userblock_is_left_to_h5py(tmp_path):
    path = tmp_path / "a.h5mu"
    with h5py.File(path, "w", userblock_size=512) as f:
        f.create_dataset("v", data=np.arange(100))
    rawio.set_mode("direct")
    with rawio.open_file(path) as handle:
        assert type(handle) is h5py.File


def _open_descriptors() -> int:
    return len(os.listdir("/dev/fd"))


def test_the_reader_reads_through_hdf5s_own_descriptor(tmp_path, monkeypatch):
    """`concat` holds up to 64 inputs open, a quarter of macOS's limit: the
    reader adds a descriptor only for O_DIRECT."""
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=np.arange(100.0))
    with h5py.File(path, "r"):
        plain = _open_descriptors()
    monkeypatch.setattr(rawio, "_open_direct", lambda p: None)
    with direct(path) as handle:
        same(handle["v"][3:9], np.arange(3.0, 9.0))
        assert _open_descriptors() == plain
    monkeypatch.setattr(rawio, "_open_direct", lambda p: os.open(p, os.O_RDONLY))
    with direct(path) as handle:
        assert _open_descriptors() == plain + 1
    after = _open_descriptors()
    assert after <= plain - 1  # every descriptor of both closed


def test_a_file_replaced_before_the_reader_opens_it_is_left_to_h5py(tmp_path, monkeypatch):
    path, other = tmp_path / "a.h5", tmp_path / "b.h5"
    for target in (path, other):
        with h5py.File(target, "w") as f:
            f.create_dataset("v", data=np.arange(100.0))
    monkeypatch.setattr(rawio, "_open_direct", lambda p: os.open(other, os.O_RDONLY))
    rawio.set_mode("direct")
    before = _open_descriptors()
    with rawio.open_file(path) as handle:
        assert type(handle) is h5py.File
    assert _open_descriptors() == before


def test_members_keep_their_h5py_types(tmp_path):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_group("X").create_dataset("data", data=np.arange(10.0))
    with direct(path) as handle:
        group = handle["X"]
        assert isinstance(group, DirectGroup) and isinstance(group, h5py.Group)
        assert isinstance(group["data"], DirectDataset) and isinstance(group["data"], h5py.Dataset)
        assert isinstance(handle["X/data"], DirectDataset)
        assert isinstance(handle.get("X"), DirectGroup)
        assert isinstance(dict(group.items())["data"], DirectDataset)
        seen = {}
        handle.visititems(lambda name, obj: seen.update({name: type(obj)}))
        assert seen["X/data"] is DirectDataset and seen["X"] is DirectGroup


def test_open_hdf5_reads_through_the_reader_only_when_asked(tmp_path):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=np.arange(10.0))
    with open_hdf5(path) as handle:
        assert type(handle) is h5py.File
    rawio.set_mode("direct")
    with open_hdf5(path) as handle:
        assert isinstance(handle, DirectFile)
        same(handle["v"][2:5], np.arange(2.0, 5.0))


# ---------------------------------------------------------------------------
# Failure paths


def _big(path: Path, n: int = 600_000, chunks=(30_001,)) -> np.ndarray:
    values = np.arange(n, dtype="f8")
    with h5py.File(path, "w") as f:
        f.create_dataset("c", data=values)
        f.create_dataset("k", data=values, chunks=chunks)
    return values


@pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="no O_DIRECT here (macOS)")
def test_on_linux_requests_go_past_the_page_cache(tmp_path, monkeypatch):
    """What CI's Linux runners check: aligned requests are read with
    O_DIRECT, and give what h5py gives."""
    path = tmp_path / "a.h5"
    values = _big(path)
    probe = rawio._open_direct(str(path))
    if probe is None:
        pytest.skip(f"{tmp_path} refuses O_DIRECT")
    os.close(probe)
    real = os.preadv
    used = []

    def preadv(fd, buffers, offset):
        used.append(fd)
        return real(fd, buffers, offset)

    monkeypatch.setattr(rawio.os, "preadv", preadv)
    with direct(path) as handle:
        source = handle._adata_engine.source
        assert source.direct
        same(handle["c"][5:599_000], values[5:599_000])
        same(handle["k"][5:599_000], values[5:599_000])
        assert source.direct, "the filesystem refused O_DIRECT on read"
        assert used.count(source.direct_fd) >= 2


def test_without_o_direct_the_reader_reads_through_the_page_cache(tmp_path, monkeypatch):
    values = _big(tmp_path / "a.h5")
    monkeypatch.delattr(os, "O_DIRECT", raising=False)
    with direct(tmp_path / "a.h5") as handle:
        assert not handle._adata_engine.source.direct
        same(handle["c"][7:500_001], values[7:500_001])
        same(handle["k"][7:500_001], values[7:500_001])


def test_a_filesystem_that_refuses_o_direct_at_open_is_read_through_the_page_cache(
    tmp_path, monkeypatch
):
    values = _big(tmp_path / "a.h5")
    monkeypatch.setattr(rawio.os, "O_DIRECT", 0o40000, raising=False)
    real_open = os.open

    def refuse(path, flags, *args):
        if flags & 0o40000:
            raise OSError(errno.EINVAL, "Invalid argument")
        return real_open(path, flags, *args)

    monkeypatch.setattr(rawio.os, "open", refuse)
    with direct(tmp_path / "a.h5") as handle:
        assert not handle._adata_engine.source.direct
        same(handle["k"][3:400_000], values[3:400_000])


def test_a_filesystem_that_refuses_o_direct_on_read_is_read_through_the_page_cache(
    tmp_path, monkeypatch
):
    """Some filesystems open with O_DIRECT and then refuse the read."""
    path = tmp_path / "a.h5"
    values = _big(path)
    monkeypatch.setattr(rawio, "_open_direct", lambda p: os.open(p, os.O_RDONLY))
    real = os.preadv
    refused = []

    def preadv(fd, buffers, offset):
        if fd == handle._adata_engine.source.direct_fd:
            refused.append(offset)
            raise OSError(errno.EINVAL, "Invalid argument")
        return real(fd, buffers, offset)

    with direct(path, rdcc_nbytes=0) as handle:
        assert handle._adata_engine.source.direct
        monkeypatch.setattr(rawio.os, "preadv", preadv)
        same(handle["c"][0:600_000], values)
        assert refused and not handle._adata_engine.source.direct


def test_short_reads_are_retried_until_each_request_is_whole(tmp_path, monkeypatch):
    path = tmp_path / "a.h5"
    values = _big(path)
    real = os.preadv
    calls = []

    def short(fd, buffers, offset):
        calls.append(offset)
        view = memoryview(buffers[0])
        return real(fd, [view[: min(len(view), 10_000)]], offset)

    monkeypatch.setattr(rawio.os, "preadv", short)
    with direct(path) as handle:
        same(handle["c"][11:599_990], values[11:599_990])
        same(handle["k"][11:599_990], values[11:599_990])
    assert len(calls) > 2 * 4_800_000 // 10_000


def test_a_read_past_the_end_of_the_file_is_fine_on_its_last_chunk(tmp_path):
    """The last request is rounded up to a whole page, past the end of the
    file: what the file holds is enough."""
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=np.arange(4097, dtype="u1"))
    size = os.path.getsize(path)
    with h5py.File(path, "r") as ref, direct(path) as handle:
        # The data ends the file, part way through a page.
        assert handle["v"].id.get_offset() + 4097 == size and size % rawio.ALIGN
        same(handle["v"][1:4097], ref["v"][1:4097])


def test_a_file_that_ends_before_its_data_is_an_error(tmp_path):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=np.arange(100_000, dtype="f8"))
    with direct(path) as handle:
        ds = handle["v"]
        end = ds.id.get_offset() + 50_000 * 8
        os.truncate(path, end)
        with pytest.raises(OSError, match="ends at byte"):
            ds[0:100_000]
    assert rawio._BUDGET.used == 0


def test_an_error_on_a_reader_thread_reaches_the_caller(tmp_path, monkeypatch):
    path = tmp_path / "a.h5"
    _big(path)
    monkeypatch.setenv("ADATA_IO_BUFFER", "2M")  # requests of 1 MiB
    real = os.preadv

    def fail(fd, buffers, offset):
        if offset > 1 << 20:
            raise OSError(errno.EIO, "Input/output error")
        return real(fd, buffers, offset)

    monkeypatch.setattr(rawio.os, "preadv", fail)
    with direct(path) as handle:
        with pytest.raises(OSError, match="Could not read .* Input/output error") as raised:
            handle["c"][0:600_000]
        assert raised.value.errno == errno.EIO
        with pytest.raises(OSError, match="Input/output error"):
            handle["k"][0:600_000]
    assert rawio._BUDGET.used == 0


def test_an_error_placing_a_chunk_reaches_the_caller(tmp_path, monkeypatch):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("m", data=np.ones((1000, 50)), chunks=(100, 10))
    with direct(path) as handle:
        cmap = handle._adata_engine.chunk_map(handle["m"])

        def broken(*args):
            raise ValueError("could not place it")

        monkeypatch.setattr(cmap, "_put", broken)
        with pytest.raises(ValueError, match="could not place it"):
            handle["m"][0:1000]
    assert rawio._BUDGET.used == 0


# ---------------------------------------------------------------------------
# Read-ahead and the budget


def test_consecutive_reads_are_served_from_read_ahead(tmp_path):
    path = tmp_path / "a.h5"
    values = _big(path)
    with direct(path) as handle:
        ds = handle["k"]
        for start in range(0, 600_000, 50_000):
            same(ds[start : start + 50_000], values[start : start + 50_000])
        stats = handle._adata_engine.stats
        # The first two reads show the pattern; each one after is ready.
        assert stats == {"hits": 10, "misses": 0}
    assert rawio._BUDGET.used == 0


def test_read_ahead_that_is_not_used_is_dropped(tmp_path):
    path = tmp_path / "a.h5"
    values = _big(path)
    with direct(path) as handle:
        ds = handle["c"]
        ds[0:1000]
        ds[1000:2000]  # reads 2000:3000 ahead
        same(ds[500_000:500_100], values[500_000:500_100])
        ds[2000:2500]
        assert handle._adata_engine.stats == {"hits": 0, "misses": 1}
        ds[2500:3000]  # reads 3000:3500 ahead
        same(ds[3000:3200], values[3000:3200])  # within it
        assert handle._adata_engine.stats == {"hits": 1, "misses": 1}
    assert rawio._BUDGET.used == 0 and rawio._BUDGET.ahead == 0


def test_read_ahead_stays_within_half_the_buffer(tmp_path, monkeypatch):
    path = tmp_path / "a.h5"
    values = _big(path)
    monkeypatch.setenv("ADATA_IO_BUFFER", "1M")
    with direct(path) as handle:
        ds = handle["c"]
        # 800 KB blocks: one read ahead would be more than half of 1 MiB.
        for start in range(0, 600_000, 100_000):
            same(ds[start : start + 100_000], values[start : start + 100_000])
        assert handle._adata_engine.stats == {"hits": 0, "misses": 0}
        # 400 KB blocks fit.
        for start in range(0, 600_000, 50_000):
            ds[start : start + 50_000]
        assert handle._adata_engine.stats["hits"] > 0


def test_closing_a_file_waits_for_its_read_ahead(tmp_path):
    path = tmp_path / "a.h5"
    _big(path)
    with direct(path) as handle:
        engine = handle._adata_engine
        handle["c"][0:100_000]
        handle["c"][100_000:200_000]
        handle["c"][300_000:300_001]  # drops what was read ahead
    assert not engine.outstanding and not engine.streams
    assert rawio._BUDGET.used == 0 and rawio._BUDGET.ahead == 0


def test_the_reader_never_holds_more_than_its_buffer(tmp_path, monkeypatch):
    """In flight, awaiting a copy, and read ahead, together."""
    path = tmp_path / "a.h5"
    values = np.arange(2_000_000, dtype="f8")
    with h5py.File(path, "w") as f:
        f.create_dataset("k", data=values, chunks=(5_000,))
        f.create_dataset("m", data=values.reshape(20_000, 100), chunks=(500, 30))
    monkeypatch.setenv("ADATA_IO_BUFFER", "2M")
    peak = [0]
    budget = rawio._BUDGET
    real_acquire, real_ahead = budget.acquire, budget.try_ahead

    def acquire(nbytes):
        held = real_acquire(nbytes)
        peak[0] = max(peak[0], budget.used)
        return held

    def try_ahead(nbytes):
        taken = real_ahead(nbytes)
        peak[0] = max(peak[0], budget.used)
        return taken

    monkeypatch.setattr(budget, "acquire", acquire)
    monkeypatch.setattr(budget, "try_ahead", try_ahead)
    with direct(path) as handle:
        assert handle._adata_engine.profile.request_bytes == 1 * MiB
        for start in range(0, 2_000_000, 100_000):
            same(handle["k"][start : start + 100_000], values[start : start + 100_000])
        for start in range(0, 20_000, 1_000):
            same(handle["m"][start : start + 1_000], values.reshape(20_000, 100)[start : start + 1_000])
        assert handle._adata_engine.stats["hits"] > 0
    assert 0 < peak[0] <= 2 * MiB
    assert budget.used == 0


# ---------------------------------------------------------------------------
# Settings


def test_the_reader_is_off_unless_asked_for(tmp_path, monkeypatch):
    monkeypatch.delenv("ADATA_IO", raising=False)
    assert rawio.io_mode() == "h5py"
    assert rawio.profile_for(tmp_path) == (None, "")
    monkeypatch.setenv("ADATA_IO", " Direct ")
    assert rawio.io_mode() == "direct"
    rawio.set_mode("h5py")
    assert rawio.io_mode() == "h5py"


def test_a_misspelt_reader_is_refused(monkeypatch):
    monkeypatch.setenv("ADATA_IO", "fast")
    with pytest.raises(ValueError, match="ADATA_IO must be one of auto, direct or h5py, not 'fast'"):
        rawio.io_mode()
    with pytest.raises(ValueError, match="--io must be one of"):
        rawio.set_mode("fast")


def test_auto_reads_lustre_and_nfs_directly_and_leaves_the_rest(tmp_path, monkeypatch):
    rawio.set_mode("auto")
    for fstype, expected in (("lustre", LUSTRE), ("nfs4", NFS), ("ext4", None), ("unknown", None)):
        monkeypatch.setattr(rawio, "filesystem", lambda path, f=fstype: f)
        assert rawio.profile_for(tmp_path) == (expected, fstype)


def test_direct_reads_any_filesystem_with_lustres_settings(tmp_path, monkeypatch):
    rawio.set_mode("direct")
    monkeypatch.setattr(rawio, "filesystem", lambda path: "apfs")
    assert rawio.profile_for(tmp_path) == (LUSTRE, "apfs")


@pytest.mark.parametrize(
    "text, expected",
    [("256M", 256 * MiB), ("1G", 1 << 30), ("2048KiB", 2048 * KiB), ("64mb", 64 * MiB),
     ("1048576", MiB), (" 2 G ", 2 << 30), ("1T", 1 << 40)],
)
def test_the_buffer_is_set_in_bytes_or_with_a_unit(monkeypatch, text, expected):
    monkeypatch.setenv("ADATA_IO_BUFFER", text)
    assert rawio.buffer_override() == expected


@pytest.mark.parametrize("text", ["lots", "1.5G", "-1M", "256Q", "512K", "0"])
def test_a_buffer_that_is_not_a_size_or_too_small_is_refused(monkeypatch, text):
    monkeypatch.setenv("ADATA_IO_BUFFER", text)
    with pytest.raises(ValueError, match="ADATA_IO_BUFFER must be"):
        rawio.buffer_override()


def test_a_small_buffer_cuts_the_requests_to_half_of_it(tmp_path, monkeypatch):
    rawio.set_mode("direct")
    monkeypatch.setenv("ADATA_IO_BUFFER", "6M")
    profile, _ = rawio.profile_for(tmp_path)
    assert profile.buffer_bytes == 6 * MiB
    assert profile.request_bytes == 3 * MiB
    monkeypatch.setenv("ADATA_IO_BUFFER", "1G")
    assert rawio.profile_for(tmp_path)[0].request_bytes == 16 * MiB


def test_the_status_line_names_the_reader_and_its_settings(tmp_path, monkeypatch):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=np.arange(10))
    said = []
    rawio.set_reporter(said.append)
    monkeypatch.setattr(rawio, "filesystem", lambda path: "lustre")
    with direct(path) as handle:
        how = "O_DIRECT" if handle._adata_engine.source.direct else "buffered"
    with direct(path):
        pass  # said once a run
    assert said == [
        f"Reading HDF5 with adata's direct reader: {how}, 16 MiB requests, "
        "16 in flight, 256 MiB buffer (filesystem: lustre)"
    ]


@pytest.mark.parametrize(
    "nbytes, text", [(16 * MiB, "16 MiB"), (1 << 30, "1 GiB"), (512 * KiB, "512 KiB"), (1000, "1000 B")]
)
def test_sizes_are_said_in_their_largest_whole_unit(nbytes, text):
    assert rawio.size_text(nbytes) == text
