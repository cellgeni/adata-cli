"""Zarr stores that name a codec adata does not decode are refused.

zarr decodes a chunk with whatever codecs its array's metadata names, and
numcodecs' `pickle` codec unpickles it, so a Zarr v2 store naming it ran its
author's code on the first read of that array. These stores carry a payload
that only creates a marker file and returns the bytes the next codec
expects: the marker is the oracle. Every store anndata writes must still
open.
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from adata.cli import app
from adata.storage import (
    ZARR_V2_CODECS,
    ZarrCodecError,
    check_zarr_store,
    copy_path,
    open_store,
)

zarr = pytest.importorskip("zarr")
ad = pytest.importorskip("anndata")

runner = CliRunner()

NAMES = ["c0", "c1", "c2", "c3"]


def _out(result) -> str:
    text = result.stdout + (result.stderr or "")
    return " ".join(re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", text).split())


class _Payload:
    """Unpickled by zarr in place of a chunk: creates `marker`, then returns
    the obs names as the vlen-utf8 filter after it expects them."""

    def __init__(self, marker: Path):
        self.marker = str(marker)

    def __reduce__(self):
        code = (
            f"(__import__('pathlib').Path({self.marker!r}).touch(),"
            "__import__('numcodecs').VLenUTF8().encode("
            f"__import__('numpy').array({NAMES!r}, dtype=object)))[1]"
        )
        return (eval, (code,))


def _anndata_v2(path: Path) -> Path:
    a = ad.AnnData(X=np.arange(12, dtype="float32").reshape(4, 3))
    a.obs_names = NAMES
    a.var_names = ["g0", "g1", "g2"]
    a.obs["grp"] = ["a", "a", "b", "b"]
    with ad.settings.override(zarr_write_format=2):
        a.write_zarr(path)
    return path


def _index_array(store: Path) -> Path:
    """obs's index array: `obs/_index`, or its `values` where anndata 0.13
    writes a nullable string array."""
    target = store / "obs" / "_index"
    return target if (target / ".zarray").exists() else target / "values"


def _set_codecs(store: Path, compressor, filters, *, files: str = "both") -> Path:
    """Give obs's index array these codecs, in its .zarray, the consolidated
    index, or both (`files` is "zarray", "zmetadata" or "both")."""
    target = _index_array(store)
    meta = json.loads((target / ".zarray").read_text())
    meta["chunks"] = [len(NAMES)]
    meta["compressor"] = compressor
    meta["filters"] = filters
    if files in ("both", "zarray"):
        (target / ".zarray").write_text(json.dumps(meta))
    if files in ("both", "zmetadata"):
        index = json.loads((store / ".zmetadata").read_text())
        index["metadata"][f"{target.relative_to(store).as_posix()}/.zarray"] = meta
        (store / ".zmetadata").write_text(json.dumps(index))
    return store


def _poison(store: Path, marker: Path, *, where: str = "compressor",
            files: str = "both") -> Path:
    """Make obs's index name the pickle codec and hold the payload, with the
    codec as the compressor or a filter."""
    target = _index_array(store)
    for f in target.iterdir():
        if not f.name.startswith("."):
            f.unlink()
    (target / "0").write_bytes(pickle.dumps(_Payload(marker)))
    pickled = {"id": "pickle", "protocol": 5}
    if where == "compressor":
        return _set_codecs(store, pickled, [{"id": "vlen-utf8"}], files=files)
    return _set_codecs(store, None, [{"id": "vlen-utf8"}, pickled], files=files)


@pytest.fixture
def marker(tmp_path):
    path = tmp_path / "MARKER_code_ran"
    yield path
    assert not path.exists(), "the store's payload ran"


@pytest.mark.parametrize("where", ["compressor", "filter"])
def test_a_store_naming_the_pickle_codec_is_refused_on_opening(tmp_path, marker, where):
    """F165: a Zarr v2 store whose array named numcodecs' pickle codec was
    opened like any other, and its first read ran the payload."""
    store = _poison(_anndata_v2(tmp_path / "evil.zarr"), marker, where=where)
    for mode in ("r", "r+", "a"):
        with pytest.raises(ZarrCodecError, match=r"obs/_index\S* names the 'pickle' codec"):
            open_store(store, mode)


def test_each_handle_is_checked_through_the_metadata_it_reads_with(tmp_path, marker):
    """F165: a read goes through the consolidated index, a write through the
    hierarchy on disk, and a copy carries both: a codec hidden in either is
    refused where it would be used."""
    only_disk = _poison(_anndata_v2(tmp_path / "disk.zarr"), marker, files="zarray")
    with open_store(only_disk, "r") as s:
        # The index names the codecs anndata wrote: they cannot decode a
        # pickle, so the read fails, and nothing runs.
        with pytest.raises(Exception):
            s.root[_index_array(only_disk).relative_to(only_disk).as_posix()][...]
    with pytest.raises(ZarrCodecError):
        open_store(only_disk, "a")
    with pytest.raises(ZarrCodecError):
        check_zarr_store(only_disk)

    only_index = _poison(_anndata_v2(tmp_path / "index.zarr"), marker, files="zmetadata")
    with pytest.raises(ZarrCodecError):
        open_store(only_index, "r")
    with pytest.raises(ZarrCodecError):
        check_zarr_store(only_index)


def test_a_store_without_a_consolidated_index_is_checked_on_disk(tmp_path, marker):
    store = _poison(_anndata_v2(tmp_path / "plain.zarr"), marker, files="zarray")
    (store / ".zmetadata").unlink()
    with pytest.raises(ZarrCodecError):
        open_store(store, "r")


COMMANDS = {
    "ls": ["ls", "{src}"],
    "view": ["view", "{src}"],
    "convert-h5ad": ["convert", "{src}", "-o", "{tmp}/out.h5ad"],
    "convert-zarr": ["convert", "{src}", "-o", "{tmp}/out.zarr"],
    "subset": ["subset", "{src}", "--obs", "{tmp}/keep.txt", "-o", "{tmp}/out.zarr"],
    "split": ["split", "{src}", "--by", "grp", "-o", "{tmp}/out"],
    "concat": ["concat", "{src}", "{src2}", "-o", "{tmp}/out.zarr"],
    "recast": ["recast", "{src}", "X", "--dtype", "float64", "-o", "{tmp}/out.zarr"],
    "export-dataframe": ["export", "dataframe", "{src}", "obs", "-o", "{tmp}/out.csv"],
    "export-array": ["export", "array", "{src}", "X", "-o", "{tmp}/out.npy"],
    "import-dict": ["import", "dict", "{src}", "uns/extra", "{tmp}/extra.json", "-o", "{tmp}/out.zarr"],
    "import-array": ["import", "array", "{src}", "obs/score", "{tmp}/score.npy", "-o", "{tmp}/out.zarr"],
}


@pytest.mark.parametrize("command", list(COMMANDS.values()), ids=list(COMMANDS))
def test_every_command_refuses_a_store_naming_the_pickle_codec(tmp_path, marker, command):
    """F165: convert, subset, split, concat, recast and export dataframe ran
    the payload with exit 0, and subset to Zarr carried the pickle codec
    into its output."""
    src = _poison(_anndata_v2(tmp_path / "evil.zarr"), marker)
    src2 = _anndata_v2(tmp_path / "other.zarr")
    (tmp_path / "keep.txt").write_text("c1\nc2\n")
    (tmp_path / "extra.json").write_text('{"a": 1}')
    np.save(tmp_path / "score.npy", np.arange(4, dtype="float64"))
    result = runner.invoke(app, [a.format(src=src, src2=src2, tmp=tmp_path) for a in command])
    assert result.exit_code == 1, _out(result)
    assert "is refused" in _out(result) and "'pickle' codec" in _out(result)
    assert not list(tmp_path.glob("out*")), "a refused store left an output"


def test_a_refused_store_is_never_copied(tmp_path, marker):
    store = _poison(_anndata_v2(tmp_path / "evil.zarr"), marker)
    with pytest.raises(ZarrCodecError):
        copy_path(store, tmp_path / "copy.zarr")
    assert not (tmp_path / "copy.zarr").exists()


def test_json2_is_named_in_the_refusal(tmp_path):
    """json2 runs no code, but builds Python objects in a shape the chunk
    names, and anndata never writes it."""
    store = _set_codecs(_anndata_v2(tmp_path / "s.zarr"), {"id": "json2"}, [{"id": "vlen-utf8"}])
    with pytest.raises(ZarrCodecError, match=r"obs/_index\S* names the codec 'json2', which adata does not decode"):
        open_store(store, "r")


@pytest.mark.parametrize("codec", ["msgpack2", "a-codec-nobody-registered"])
def test_a_codec_zarr_cannot_resolve_ends_in_one_error_line(tmp_path, codec):
    """zarr refuses an id it cannot resolve while it reads the metadata,
    before the check sees it (msgpack2 is registered only where msgpack is
    installed, and then the check refuses it)."""
    store = _set_codecs(_anndata_v2(tmp_path / "s.zarr"), {"id": codec}, [{"id": "vlen-utf8"}])
    result = runner.invoke(app, ["view", str(store)])
    assert result.exit_code == 1, _out(result)
    assert _out(result).startswith("Error:") and "Traceback" not in _out(result)


@pytest.mark.parametrize("dropped", ["zstd", "crc32c"])
def test_the_v3_walk_reaches_the_codecs_a_shard_nests(tmp_path, monkeypatch, dropped):
    """zarr resolves no v3 codec that runs code; the list keeps a plugin
    from adding one, and the walk reaches a shard's inner and index codecs."""
    import adata.storage as storage

    path = tmp_path / "s.zarr"
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.create_array(
        "X", shape=(8, 8), chunks=(4, 4), shards=(8, 8), dtype="float32",
        compressors=zarr.codecs.ZstdCodec(),
    )
    assert [c["name"] for c in root["X"].metadata.to_dict()["codecs"]] == ["sharding_indexed"]
    open_store(path, "r", require_anndata=False).close()
    monkeypatch.setattr(storage, "ZARR_V3_CODECS", storage.ZARR_V3_CODECS - {dropped})
    with pytest.raises(ZarrCodecError, match=f"X names the codec '{dropped}'"):
        open_store(path, "r", require_anndata=False)


@pytest.mark.parametrize("fmt", ["zarr2", "zarr3"])
def test_every_store_anndata_writes_opens(tmp_path, fmt):
    """The lists hold every codec anndata writes, for every kind of element."""
    import pandas as pd
    from scipy import sparse

    from tests.perf_fixtures import write_anndata

    a = ad.AnnData(
        X=sparse.random(20, 6, density=0.3, format="csr", dtype="float32", random_state=0),
        obs=pd.DataFrame(
            {
                "cat": pd.Categorical(list("ab") * 10),
                "num": np.arange(20.0),
                "text": [f"t{i}" for i in range(20)],
                "flag": [True, False] * 10,
                "nullable": pd.array([1, None] * 10, dtype="Int64"),
            },
            index=[f"c{i}" for i in range(20)],
        ),
        layers={"dense": np.ones((20, 6), dtype="int32")},
        obsm={"pca": np.zeros((20, 2))},
        uns={"names": np.array(["x", "y"], dtype=object), "nested": {"k": 1.5}},
    )
    store = write_anndata(a, tmp_path / f"s.{fmt}.zarr", fmt)
    for mode in ("r", "a"):
        open_store(store, mode).close()
    check_zarr_store(store)


def test_the_check_reads_metadata_only(tmp_path, monkeypatch):
    """The check walks metadata: a chunk read before the store is accepted
    is the very read it exists to prevent."""
    from zarr.storage import LocalStore

    store = _anndata_v2(tmp_path / "s.zarr")
    (store / ".zmetadata").unlink()  # so the walk fetches every .zarray
    fetched = []
    original = LocalStore.get

    async def get(self, key, *args, **kwargs):
        fetched.append(key)
        return await original(self, key, *args, **kwargs)

    monkeypatch.setattr(LocalStore, "get", get)
    open_store(store, "r").close()
    check_zarr_store(store)
    names = {Path(k).name for k in fetched}
    assert names <= {".zarray", ".zattrs", ".zgroup", ".zmetadata", "zarr.json"}, names
    assert ".zarray" in names


def test_the_v2_list_names_no_codec_that_builds_objects():
    """pickle runs code; json2 and msgpack2 build objects in a shape the
    chunk names. Letting one in must be a deliberate change here."""
    assert not {"pickle", "json2", "msgpack2"} & ZARR_V2_CODECS
