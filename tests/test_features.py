"""Tests for `conversion/features.py`, which every 10x-style converter
writes obs and var through: the obs index a block of barcodes at a time.

anndata is the oracle for what is written; `tests/perf_counters.py` counts
the chunks each write encodes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from adata.conversion.features import write_index_frame, write_obs_index
from adata.elements.write import set_column_order
from adata.storage import open_store

ad = pytest.importorskip("anndata")
from anndata.io import read_elem  # noqa: E402


def _store(path: Path, fmt: str):
    return open_store(path, "w", zarr_format=None if fmt == "h5ad" else int(fmt[-1]))


def _path(tmp_path: Path, fmt: str) -> Path:
    return tmp_path / ("out.h5ad" if fmt == "h5ad" else "out.zarr")


def _barcodes(n: int):
    return [f"AAAC{i:010d}-1" for i in range(n)]


def _blocks(names, size: int):
    return (names[lo : lo + size] for lo in range(0, len(names), size))


@pytest.mark.perf
@pytest.mark.parametrize("fmt", ["h5ad", "zarr2", "zarr3"])
def test_the_obs_index_is_written_a_whole_chunk_at_a_time(tmp_path, monkeypatch, fmt):
    """F227: `write_index_frame` wrote barcodes 262,144 at a time straight
    into an index in zarr's own chunks, which they did not line up with,
    so a chunk two blocks shared was encoded twice: a 1.2M-barcode MTX
    folder converted to Zarr v3 encoded obs/_index four times over. The
    index goes through `RowWriter` now, each chunk encoded once; an h5ad's
    stays contiguous."""
    import adata.storage as storage
    from tests.perf_counters import count_io, encoded_once

    # Units of 64 barcodes, given 37 at a time: blocks straddle every unit.
    monkeypatch.setattr(storage, "WRITE_UNIT_BYTES", 4 << 10)
    names = _barcodes(2_000)
    path = _path(tmp_path, fmt)
    with _store(path, fmt) as store, count_io() as io:
        obs = write_obs_index(store.root, len(names), _blocks(names, 37))
        set_column_order(obs, [])  # as the converters do, once columns are added

    with open_store(path, "r") as store:
        index = store.root["obs"]["_index"]
        once = encoded_once(index)
        if fmt == "h5ad":
            assert once is None, "an h5ad's index stays contiguous"
        else:
            name = next(k for k in io.encoded_by_name if k.strip("/") == "obs/_index")
            assert io.encoded_by_name[name] == once, (
                f"obs/_index encoded {io.encoded_by_name[name] / once:.1f} times its units"
            )
        assert read_elem(store.root["obs"]).index.tolist() == names


@pytest.mark.parametrize("fmt", ["h5ad", "zarr3"])
@pytest.mark.parametrize("given,message", [
    (12, "There are more than 10 cells."),
    (9, "There are 9 cells, not 10."),
])
def test_an_index_given_more_or_fewer_names_is_refused(tmp_path, fmt, given, message):
    """A source whose names run past the count it planned for, or stop
    short of it, is refused, whichever block the difference falls in."""
    with _store(_path(tmp_path, fmt), fmt) as store:
        with pytest.raises(ValueError, match=message):
            write_index_frame(store.root, "obs", 10, _blocks(_barcodes(given), 4), noun="cells")
