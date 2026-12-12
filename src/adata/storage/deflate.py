"""Encode complete HDF5 gzip chunks on CPU workers, write on the caller.

Raw chunk writes bypass HDF5's conversions and filters. Only ordinary
numeric/bool file types and the exact pipelines implemented here qualify.
Selections must own every valid element of each chunk they touch; a partial
overwrite stays with HDF5. No worker receives a dataset or calls HDF5.
"""

from __future__ import annotations

import math
import zlib
from contextlib import closing
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import h5py
import numpy as np

from adata.util import workers


@dataclass(frozen=True)
class Plan:
    chunks: tuple
    dtype: np.dtype
    fill: Any
    level: int
    shuffle: bool
    task_bytes: int

    def encode(self, item: Tuple[tuple, np.ndarray]) -> Tuple[tuple, bytes]:
        offset, values = item
        if values.shape != self.chunks:
            block = np.full(self.chunks, self.fill, dtype=self.dtype)
            block[tuple(slice(0, n) for n in values.shape)] = values
        else:
            block = np.ascontiguousarray(values, dtype=self.dtype)
        data = block.view(np.uint8).reshape(-1)
        if self.shuffle and self.dtype.itemsize > 1:
            data = data.reshape(-1, self.dtype.itemsize).T.copy().reshape(-1)
        return offset, zlib.compress(memoryview(data), self.level)

    def write(self, ds: h5py.Dataset, origin: tuple, values: np.ndarray) -> bool:
        """Write a whole-chunk rectangle, or return False without writing."""
        if workers.count() == 1 or self.task_bytes > workers.byte_budget():
            return False
        # HDF5's narrowing and float-to-integer conversions can saturate
        # where numpy wraps. Only byte-order changes are done here.
        if not np.can_cast(values.dtype, self.dtype, casting="equiv"):
            return False
        if values.ndim != len(self.chunks) or len(origin) != values.ndim:
            return False
        shape = tuple(ds.shape)
        ends = tuple(a + n for a, n in zip(origin, values.shape))
        if any(n == 0 for n in values.shape) or any(
            a < 0 or a % c or b > n or (b % c and b != n)
            for a, b, c, n in zip(origin, ends, self.chunks, shape)
        ):
            return False
        # One chunk offers no parallel work, and small arrays should not
        # pay for starting the executor.
        if math.prod(-(-n // c) for n, c in zip(values.shape, self.chunks)) < 2:
            return False

        def tiles():
            # The chunk grid, one position at a time, in C order. Both
            # itertools.product and np.ndindex (built on it in numpy 2) make
            # a tuple of every chunk along each axis first: for a block of a
            # million one-byte chunks, 40 times the block.
            counts = [-(-n // c) for n, c in zip(values.shape, self.chunks)]
            for flat in range(math.prod(counts)):
                index = []
                for count in reversed(counts):
                    flat, i = divmod(flat, count)
                    index.append(i)
                relative = tuple(i * c for i, c in zip(reversed(index), self.chunks))
                selection = tuple(slice(a, min(a + c, n)) for a, c, n in zip(
                    relative, self.chunks, values.shape
                ))
                yield tuple(a + b for a, b in zip(origin, relative)), values[selection]

        # Drain before returning: the caller may immediately reuse its block.
        with closing(workers.ordered_map(self.encode, tiles(), task_bytes=self.task_bytes)) as encoded:
            for offset, payload in encoded:
                write_chunk(ds, offset, payload)
        return True


def plan_for(ds: Any) -> Optional[Plan]:
    if workers.count() == 1 or not isinstance(ds, h5py.Dataset):
        return None
    if ds.chunks is None or ds.ndim not in (1, 2):
        return None
    dtype = ds.dtype
    if dtype.kind not in "biuf" or dtype.fields is not None or dtype.subdtype is not None:
        return None
    if ds.id.get_type() != h5py.h5t.py_create(dtype):
        return None
    plist = ds.id.get_create_plist()
    filters = [plist.get_filter(i) for i in range(plist.get_nfilters())]
    ids = [f[0] for f in filters]
    if ids not in ([h5py.h5z.FILTER_DEFLATE], [h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_DEFLATE]):
        return None
    settings = filters[-1][2]
    if len(settings) != 1 or not 0 <= settings[0] <= 9:
        return None
    if len(filters) == 2 and filters[0][2] != (dtype.itemsize,):
        return None
    # Input, converted/padded chunk, shuffled bytes, compressed result and
    # zlib workspace/objects. Reserve before the iterator yields a tile.
    task_bytes = 5 * math.prod(ds.chunks) * dtype.itemsize + 512 * 1024
    if task_bytes > workers.byte_budget():
        return None
    return Plan(tuple(ds.chunks), dtype, ds.fillvalue, int(settings[0]), len(filters) == 2, task_bytes)


def write_chunk(ds: h5py.Dataset, offset: tuple, payload: bytes) -> None:
    """The raw-write seam also counted by tests/perf_counters.py."""
    ds.id.write_direct_chunk(offset, payload, filter_mask=0)


def put_block(ds: Any, origin: tuple, values: np.ndarray) -> None:
    """A rectangular block, using the same eligibility as RowWriter."""
    plan = plan_for(ds)
    if plan is None or not plan.write(ds, origin, values):
        ds[tuple(slice(a, a + n) for a, n in zip(origin, values.shape))] = values
