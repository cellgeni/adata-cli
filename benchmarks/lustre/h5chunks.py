"""A read-only zarr store over one HDF5 dataset's chunks.

The probe's version of the Phase 2 design. libhdf5 is used once, to find
where each chunk lives (`chunk_iter`); after that zarr-python's own engine
fetches the chunks of a read concurrently (`async.concurrency`) and decodes
them on its threads. An HDF5 chunk that is uncompressed, or deflated with or
without shuffle, is a byte range zarr can decode with numcodecs Zlib and
Shuffle, so libhdf5 -- one call at a time, behind h5py's lock -- is off the
data path. A contiguous dataset is cut into virtual chunks, which is
possible because it is uncompressed.

Two ways to fetch a byte range are compared: `os.pread` on a shared file
descriptor, run in zarr's thread pool, and obstore's Rust `get_range_async`.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, AsyncIterator, Iterable, Optional

import h5py
import numpy as np
from zarr.abc.store import ByteRequest, Store
from zarr.core.buffer import Buffer, BufferPrototype, default_buffer_prototype

#: Bytes per virtual chunk of a contiguous dataset.
VIRTUAL_CHUNK_BYTES = 8 << 20


class Unsupported(ValueError):
    """A dataset this store cannot map (the caller falls back to h5py)."""


def _codecs(ds: h5py.Dataset) -> tuple:
    """zarr v2 `(compressor, filters)` equal to the dataset's HDF5 filters."""
    plist = ds.id.get_create_plist()
    pipeline = [plist.get_filter(i)[0] for i in range(plist.get_nfilters())]
    compressor = None
    filters = []
    for code in pipeline:
        if code == h5py.h5z.FILTER_SHUFFLE and compressor is None:
            filters.append({"id": "shuffle", "elementsize": ds.dtype.itemsize})
        elif code == h5py.h5z.FILTER_DEFLATE and compressor is None:
            # Decoding ignores the level; it only has to name zlib.
            compressor = {"id": "zlib", "level": 1}
        else:
            raise Unsupported(f"{ds.name}: HDF5 filter {code} in pipeline {pipeline}")
    return compressor, filters or None


def describe(ds: h5py.Dataset) -> tuple:
    """`(zarray, ranges, pad)`: zarr v2 metadata, chunk key -> `(offset,
    size)`, and the full size a short last chunk is padded to (contiguous
    datasets only)."""
    dtype = ds.dtype
    if dtype.kind not in "biuf" or dtype.fields is not None or not ds.shape:
        raise Unsupported(f"{ds.name}: dtype {dtype} shape {ds.shape}")
    compressor, filters = _codecs(ds)
    meta = {
        "zarr_format": 2,
        "shape": list(ds.shape),
        "dtype": dtype.str,
        "compressor": compressor,
        "filters": filters,
        "fill_value": ds.fillvalue.item() if hasattr(ds.fillvalue, "item") else ds.fillvalue,
        "order": "C",
        "dimension_separator": ".",
    }
    ranges: dict = {}
    pad = 0
    if ds.chunks:
        chunks = tuple(int(c) for c in ds.chunks)
        meta["chunks"] = list(chunks)

        def keep(info: Any) -> None:
            if info.byte_offset is None:
                return  # unallocated: zarr fills it
            key = ".".join(str(o // c) for o, c in zip(info.chunk_offset, chunks))
            ranges[key] = (int(info.byte_offset), int(info.size))

        ds.id.chunk_iter(keep)
    else:
        row = dtype.itemsize * int(np.prod(ds.shape[1:], dtype=np.int64))
        rows = max(1, VIRTUAL_CHUNK_BYTES // max(1, row))
        meta["chunks"] = [rows] + list(ds.shape[1:])
        base = ds.id.get_offset()
        total = row * int(ds.shape[0])
        pad = rows * row
        if base is not None:
            tail = (0,) * (len(ds.shape) - 1)
            for i in range(-(-int(ds.shape[0]) // rows)):
                key = ".".join(str(k) for k in (i,) + tail)
                start = i * pad
                ranges[key] = (int(base) + start, min(pad, total - start))
    return meta, ranges, pad


class H5ChunkStore(Store):
    """Read-only: `.zarray` is made up, chunk keys are byte ranges of the file."""

    supports_writes = False
    supports_deletes = False
    supports_partial_writes = False
    supports_listing = False

    def __init__(self, path: str, dataset: str, *, fetch: str = "pread") -> None:
        super().__init__(read_only=True)
        self.path = os.path.abspath(path)
        self.dataset = dataset
        with h5py.File(self.path, "r") as f:
            self.meta, self.ranges, self.pad = describe(f[dataset])
        self.fetch = fetch
        self.fd = os.open(self.path, os.O_RDONLY)
        self._obstore = None
        if fetch == "obstore":
            from obstore.store import LocalStore

            self._obstore = LocalStore(prefix=os.path.dirname(self.path))
            self._name = os.path.basename(self.path)

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        super().close()

    def __eq__(self, other: object) -> bool:
        return other is self

    def _pread(self, offset: int, size: int) -> bytes:
        parts = []
        while size:
            got = os.pread(self.fd, size, offset)
            if not got:
                raise OSError(f"short read at {offset} of {self.path}")
            parts.append(got)
            offset += len(got)
            size -= len(got)
        return parts[0] if len(parts) == 1 else b"".join(parts)

    async def _fetch(self, offset: int, size: int) -> bytes:
        if self._obstore is not None:
            import obstore

            got = await obstore.get_range_async(
                self._obstore, self._name, start=offset, length=size
            )
            return bytes(got)
        return await asyncio.to_thread(self._pread, offset, size)

    async def get(
        self, key: str, prototype: Optional[BufferPrototype] = None,
        byte_range: Optional[ByteRequest] = None,
    ) -> Optional[Buffer]:
        prototype = prototype or default_buffer_prototype()
        if key == ".zarray":
            return prototype.buffer.from_bytes(json.dumps(self.meta).encode())
        where = self.ranges.get(key)
        if where is None:
            return None
        data = await self._fetch(*where)
        if self.pad and len(data) < self.pad:
            data = data + bytes(self.pad - len(data))
        return prototype.buffer.from_bytes(data)

    async def get_partial_values(
        self, prototype: BufferPrototype, key_ranges: Iterable[tuple]
    ) -> list:
        return [await self.get(k, prototype, r) for k, r in key_ranges]

    async def exists(self, key: str) -> bool:
        return key == ".zarray" or key in self.ranges

    async def set(self, key: str, value: Buffer) -> None:
        raise NotImplementedError

    async def delete(self, key: str) -> None:
        raise NotImplementedError

    async def clear(self) -> None:
        raise NotImplementedError

    async def is_empty(self, prefix: str) -> bool:
        return False

    async def list(self) -> AsyncIterator[str]:
        for key in (".zarray", *self.ranges):
            yield key

    async def list_prefix(self, prefix: str) -> AsyncIterator[str]:
        async for key in self.list():
            if key.startswith(prefix):
                yield key

    async def list_dir(self, prefix: str) -> AsyncIterator[str]:
        if False:  # pragma: no cover - flat store
            yield ""


def open_array(path: str, dataset: str, *, fetch: str = "pread") -> Any:
    """A read-only zarr array over `dataset` of the HDF5 file at `path`."""
    import zarr

    return zarr.open_array(H5ChunkStore(path, dataset, fetch=fetch), mode="r", zarr_format=2)
