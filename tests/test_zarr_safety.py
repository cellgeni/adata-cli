"""Zarr stores that name a codec adata does not decode are refused.

zarr decodes a chunk with whatever codecs its array's metadata names, and
numcodecs' `pickle` codec unpickles it, so a Zarr v2 store naming it ran its
author's code on the first read of that array. Two layers keep it out:
importing `adata.storage` stops zarr from building any codec off the lists,
whatever metadata names it and whenever it is read; and `open_store` and
`copy_path` refuse such a store up front, naming the array. The crafted
stores carry a payload that only creates a marker file and returns the
bytes the next codec expects: the marker is the oracle. Every store anndata
writes must still open.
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
    restrict_zarr_codecs,
)

zarr = pytest.importorskip("zarr")
ad = pytest.importorskip("anndata")

runner = CliRunner()

NAMES = ["c0", "c1", "c2", "c3"]
PICKLE = {"id": "pickle", "protocol": 5}
REFUSED = r"names the 'pickle' codec, which runs code when a chunk is decoded"


def _out(result) -> str:
    text = result.stdout + (result.stderr or "")
    return " ".join(re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", text).split())


def _error_lines(result) -> list:
    """The non-blank lines on stderr: a refusal is one `Error:` line."""
    text = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", result.stderr or "")
    return [line for line in text.splitlines() if line.strip()]


class _Payload:
    """Unpickled by zarr in place of a chunk: creates `marker`, then returns
    `values` as the vlen-utf8 filter after it expects them."""

    def __init__(self, marker: Path, values):
        self.marker = str(marker)
        self.values = list(values)

    def __reduce__(self):
        code = (
            f"(__import__('pathlib').Path({self.marker!r}).touch(),"
            "__import__('numcodecs').VLenUTF8().encode("
            f"__import__('numpy').array({self.values!r}, dtype=object)))[1]"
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


def _text_array(store: Path, element: str) -> Path:
    """A text element's array: the element itself, or its `values` where
    anndata 0.13 writes a nullable string array."""
    target = store / element
    return target if (target / ".zarray").exists() else target / "values"


def _index_array(store: Path) -> Path:
    return _text_array(store, "obs/_index")


def _set_codecs(store: Path, compressor, filters, *, files: str = "both",
                array: Path = None) -> Path:
    """Give a text array (obs's index by default) these codecs, in its
    .zarray, the consolidated index, or both (`files` is "zarray",
    "zmetadata" or "both")."""
    target = array or _index_array(store)
    meta = json.loads((target / ".zarray").read_text())
    meta["chunks"] = list(meta["shape"])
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
            files: str = "both", element: str = "obs/_index", values=NAMES) -> Path:
    """Make a text array name the pickle codec and hold the payload, with
    the codec as the compressor or a filter."""
    target = _text_array(store, element)
    for f in target.iterdir():
        if not f.name.startswith("."):
            f.unlink()
    (target / "0").write_bytes(pickle.dumps(_Payload(marker, values)))
    if where == "compressor":
        return _set_codecs(store, PICKLE, [{"id": "vlen-utf8"}], files=files, array=target)
    return _set_codecs(store, None, [{"id": "vlen-utf8"}, PICKLE], files=files, array=target)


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
        with pytest.raises(ZarrCodecError, match=r"obs/_index\S*(, as \S+ lists it,)? " + REFUSED):
            open_store(store, mode)


def test_each_handle_is_checked_through_the_metadata_it_reads_with(tmp_path, marker):
    """F165: a read goes through the consolidated index, a write through the
    hierarchy on disk, and a copy carries both: a codec hidden in either is
    refused where it would be used."""
    only_disk = _poison(_anndata_v2(tmp_path / "disk.zarr"), marker, files="zarray")
    with open_store(only_disk, "r") as s:
        # The index names the codecs anndata wrote: they cannot decode a
        # pickle, so the read fails, and nothing runs.
        with pytest.raises(RuntimeError, match="blosc"):
            s.root[_index_array(only_disk).relative_to(only_disk).as_posix()][...]
    with pytest.raises(ZarrCodecError):
        open_store(only_disk, "a")
    with pytest.raises(ZarrCodecError, match=r"obs/_index\S* " + REFUSED):
        check_zarr_store(only_disk)

    only_index = _poison(_anndata_v2(tmp_path / "index.zarr"), marker, files="zmetadata")
    with pytest.raises(ZarrCodecError):
        open_store(only_index, "r")
    with pytest.raises(ZarrCodecError, match=r"obs/_index\S*, as \.zmetadata lists it, " + REFUSED):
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
    lines = _error_lines(result)
    assert len(lines) == 1 and lines[0].startswith("Error:"), lines
    assert "is refused" in lines[0] and "'pickle' codec" in lines[0]
    assert not list(tmp_path.glob("out*")), "a refused store left an output"


@pytest.mark.parametrize(
    "command",
    [COMMANDS["convert-h5ad"], COMMANDS["subset"], COMMANDS["export-dataframe"]],
    ids=["convert-h5ad", "subset", "export-dataframe"],
)
def test_the_guard_holds_where_numcodecs_is_told_to_unpickle(tmp_path, marker, monkeypatch, command):
    """F250: numcodecs 0.16.6 and 0.17.1 refuse to unpickle by themselves,
    unless the process opts in, as a pipeline reading its own old stores
    may. The guard must not lean on that: with the opt-in on, which makes
    the marker mean something again, adata still refuses."""
    pickles = pytest.importorskip("numcodecs.pickles")
    monkeypatch.setattr(pickles, "ALLOW_UNSAFE_PICKLE_DECODE", True, raising=False)
    src = _poison(_anndata_v2(tmp_path / "evil.zarr"), marker)
    (tmp_path / "keep.txt").write_text("c1\nc2\n")
    result = runner.invoke(app, [a.format(src=src, tmp=tmp_path) for a in command])
    assert result.exit_code == 1, _out(result)
    assert re.search(REFUSED, _out(result)), _out(result)
    assert not list(tmp_path.glob("out*"))


def test_an_array_no_listing_shows_is_refused_where_numcodecs_is_told_to_unpickle(
    tmp_path, marker, monkeypatch
):
    """F250: the layer under every read holds without numcodecs' own refusal."""
    pickles = pytest.importorskip("numcodecs.pickles")
    monkeypatch.setattr(pickles, "ALLOW_UNSAFE_PICKLE_DECODE", True, raising=False)
    store = _hide_categories(_anndata_v2(tmp_path / "evil.zarr"), marker, "no-group-metadata")
    out = tmp_path / "out.npy"
    result = runner.invoke(app, ["export", "array", str(store), "obs/grp/categories", "-o", str(out)])
    assert result.exit_code == 1, _out(result)
    assert re.search(REFUSED, _out(result)), _out(result)
    assert not out.exists()


def _hide_categories(store: Path, marker: Path, how: str) -> Path:
    """Poison obs/grp's categories where no listing of the store shows it:
    with no consolidated index, and obs/grp either without its group
    metadata (zarr skips the folder when it lists obs) or with group
    metadata that embeds an index naming the codecs anndata wrote."""
    (store / ".zmetadata").unlink()
    group = store / "obs" / "grp"
    benign = {
        child.name: {**json.loads((child / ".zarray").read_text()), "attributes": {}}
        for child in group.iterdir() if (child / ".zarray").exists()
    }
    _poison(store, marker, element="obs/grp/categories", values=["a", "b"], files="zarray")
    if how == "no-group-metadata":
        (group / ".zgroup").unlink()
        (group / ".zattrs").unlink()
    else:
        meta = json.loads((group / ".zgroup").read_text())
        meta["consolidated_metadata"] = {"kind": "inline", "must_understand": False, "metadata": benign}
        (group / ".zgroup").write_text(json.dumps(meta))
    return store


@pytest.mark.parametrize("how", ["no-group-metadata", "embedded-index"])
def test_an_array_no_listing_shows_is_refused_when_it_is_read(tmp_path, marker, how):
    """F165: zarr reads more than it lists. A path looked up in one go
    reached an array the opening walk never saw, and export ran the
    payload with exit 0."""
    store = _hide_categories(_anndata_v2(tmp_path / "evil.zarr"), marker, how)
    out = tmp_path / "out.npy"
    result = runner.invoke(app, ["export", "array", str(store), "obs/grp/categories", "-o", str(out)])
    assert result.exit_code == 1, _out(result)
    assert re.search(REFUSED, _out(result)), _out(result)
    assert not out.exists()


def test_metadata_changed_after_the_check_is_refused_when_it_is_read(tmp_path, marker):
    """F165: without a consolidated index zarr reads an array's metadata
    again on each access, so a file changed after the store was opened
    would have been decoded as it then said."""
    store = _anndata_v2(tmp_path / "s.zarr")
    (store / ".zmetadata").unlink()
    with open_store(store, "r") as s:
        _poison(store, marker, element="obs/grp/categories", values=["a", "b"], files="zarray")
        with pytest.raises(ZarrCodecError, match=REFUSED):
            s.root["obs/grp/categories"][...]


@pytest.mark.parametrize("where", ["array-only", "embedded-index-only", "both"])
def test_a_copy_checks_every_metadata_file_it_would_carry(tmp_path, marker, where):
    """F165: a copy carries every file, and the check before it read only
    what zarr listed. A group's metadata embedding an index of harmless
    codecs hid an array's own .zarray naming pickle, and the reverse, so
    `import -o` wrote a store that would run the payload in any reader."""
    store = _anndata_v2(tmp_path / "evil.zarr")
    (store / ".zmetadata").unlink()
    target = _index_array(store)
    benign = json.loads((target / ".zarray").read_text())
    poisoned = {**benign, "compressor": PICKLE, "filters": [{"id": "vlen-utf8"}]}
    if where in ("array-only", "both"):
        _poison(store, marker, files="zarray")
    key = target.relative_to(store).as_posix()
    embedded = poisoned if where in ("embedded-index-only", "both") else benign
    root = json.loads((store / ".zgroup").read_text())
    root["consolidated_metadata"] = {
        "kind": "inline", "must_understand": False,
        "metadata": {key: {**embedded, "attributes": {}}},
    }
    (store / ".zgroup").write_text(json.dumps(root))
    (tmp_path / "extra.json").write_text('{"a": 1}')
    out = tmp_path / "out.zarr"
    result = runner.invoke(
        app, ["import", "dict", str(store), "uns/extra", str(tmp_path / "extra.json"), "-o", str(out)]
    )
    assert result.exit_code == 1, _out(result)
    assert re.search(r"obs/_index\S*(, as \.zgroup lists it,)? " + REFUSED, _out(result)), _out(result)
    assert not out.exists()


def _case_insensitive(directory: Path) -> bool:
    probe = directory / "CaseProbe"
    probe.write_text("")
    try:
        return (directory / "caseprobe").exists()
    finally:
        probe.unlink()


@pytest.mark.parametrize("trick", ["node-type", "upper-case-name"])
def test_a_copy_reads_metadata_as_zarr_does(tmp_path, marker, trick):
    """F165: the scan before a copy matched file names exactly and took an
    array's word for its version: a `.zarray` saying `"node_type": "array"`
    had its compressor skipped as v3, and on a case-insensitive filesystem
    zarr opens `.ZARRAY` as `.zarray`. With the array where no listing of
    the copy shows it, `import -o` wrote a store that runs the payload in
    any reader."""
    if trick == "upper-case-name" and not _case_insensitive(tmp_path):
        pytest.skip("zarr opens `.ZARRAY` as `.zarray` only on a case-insensitive filesystem")
    store = _anndata_v2(tmp_path / "evil.zarr")
    (store / ".zmetadata").unlink()
    group = store / "obs" / "grp"
    _poison(store, marker, element="obs/grp/categories", values=["a", "b"], files="zarray")
    (group / ".zgroup").unlink()
    (group / ".zattrs").unlink()
    zarray = group / "categories" / ".zarray"
    if trick == "node-type":
        zarray.write_text(json.dumps({**json.loads(zarray.read_text()), "node_type": "array"}))
    else:
        zarray.rename(zarray.with_name(".ZARRAY"))
    (tmp_path / "extra.json").write_text('{"a": 1}')
    out = tmp_path / "out.zarr"
    result = runner.invoke(
        app, ["import", "dict", str(store), "uns/extra", str(tmp_path / "extra.json"), "-o", str(out)]
    )
    assert result.exit_code == 1, _out(result)
    assert re.search(r"obs/grp/categories " + REFUSED, _out(result)), _out(result)
    assert not out.exists()


def test_a_copy_is_checked_again_once_it_is_made(tmp_path, marker, monkeypatch):
    """The source may change between the check and the copy; the copy, which
    no one else writes, is checked too, and removed if it is refused."""
    import shutil

    store = _anndata_v2(tmp_path / "s.zarr")
    copy = tmp_path / "copy.zarr"
    copytree = shutil.copytree

    def copy_then_change(src, dst, *args, **kwargs):
        # shutil recurses through the module's name, so this sees every
        # folder: the store changes once, when the whole copy is made.
        result = copytree(src, dst, *args, **kwargs)
        if Path(dst) == copy:
            _poison(copy, marker)
        return result

    monkeypatch.setattr(shutil, "copytree", copy_then_change)
    with pytest.raises(ZarrCodecError, match=REFUSED):
        copy_path(store, copy)
    assert not copy.exists()


def test_a_codec_s_own_filters_and_attributes_are_not_taken_for_codecs(tmp_path):
    """lzma keeps a filter chain of its own, with numbers for ids, in its
    configuration, and attributes may hold any keys at all: neither is
    metadata zarr builds a codec from."""
    import lzma

    import numcodecs

    path = tmp_path / "s.zarr"
    root = zarr.open_group(str(path), mode="w", zarr_format=2)
    chain = [{"id": lzma.FILTER_DELTA, "dist": 4}, {"id": lzma.FILTER_LZMA2, "preset": 1}]
    root.create_array(
        "X", shape=(4, 3), chunks=(4, 3), dtype="float32",
        compressors=numcodecs.LZMA(format=lzma.FORMAT_RAW, filters=chain),
    )
    root["X"][:] = 1.0
    root.attrs["settings"] = {"compressor": "lzf", "filters": ["x"], "codecs": ["y"]}
    zarr.consolidate_metadata(str(path))
    check_zarr_store(path)
    with open_store(path, "r", require_anndata=False) as s:
        assert float(s.root["X"][...].sum()) == 12.0


def test_a_refused_store_is_never_copied(tmp_path, marker):
    store = _poison(_anndata_v2(tmp_path / "evil.zarr"), marker)
    with pytest.raises(ZarrCodecError):
        copy_path(store, tmp_path / "copy.zarr")
    assert not (tmp_path / "copy.zarr").exists()


def test_a_metadata_file_that_is_not_json_refuses_a_copy(tmp_path):
    store = _anndata_v2(tmp_path / "s.zarr")
    (_index_array(store) / ".zarray").write_text("{not json")
    with pytest.raises(ZarrCodecError, match=r"obs/_index\S*/\.zarray is not valid JSON"):
        check_zarr_store(store)


def test_zarr_cannot_build_a_codec_off_the_lists():
    """The layer under every read: whatever metadata zarr parses, and
    whenever, a codec off the lists is refused as it is built, by each
    function that builds one."""
    import numcodecs
    import numcodecs.registry
    from zarr.core.metadata import v3 as metadata_v3
    from zarr.registry import get_codec_class, get_numcodec

    for build in (get_numcodec, numcodecs.get_codec, numcodecs.registry.get_codec):
        for codec in ("pickle", "json2"):
            with pytest.raises(ZarrCodecError, match=f"names the {'' if codec == 'pickle' else 'codec '}'{codec}'"):
                build({"id": codec})
        assert build({"id": "zlib"}).codec_id == "zlib"
    with pytest.raises(ZarrCodecError):
        numcodecs.registry.codec_registry["pickle"].from_config({})
    for resolve in (get_codec_class, metadata_v3.get_codec_class):
        with pytest.raises(ZarrCodecError, match="names the codec 'numcodecs.pickle'"):
            resolve("numcodecs.pickle")
        assert resolve("zstd").__name__ == "ZstdCodec"
    before = numcodecs.registry.get_codec
    restrict_zarr_codecs()
    assert numcodecs.registry.get_codec is before, "a second run wrapped the wrapper"


def test_json2_is_named_in_the_refusal(tmp_path):
    """json2 runs no code, but builds Python objects in a shape the chunk
    names, and anndata never writes it."""
    store = _set_codecs(_anndata_v2(tmp_path / "s.zarr"), {"id": "json2"}, [{"id": "vlen-utf8"}])
    with pytest.raises(
        ZarrCodecError,
        match=r"obs/_index\S*(, as \S+ lists it,)? names the codec 'json2', which adata does not decode",
    ):
        open_store(store, "r")


@pytest.mark.parametrize("codec", ["msgpack2", "a-codec-nobody-registered"])
def test_a_codec_zarr_cannot_resolve_ends_in_one_error_line(tmp_path, codec):
    """zarr refuses an id that nothing registered while it reads the
    metadata, in its own words. msgpack2 is registered only where msgpack
    is installed, and is then refused as off the list."""
    store = _set_codecs(_anndata_v2(tmp_path / "s.zarr"), {"id": codec}, [{"id": "vlen-utf8"}])
    result = runner.invoke(app, ["view", str(store)])
    assert result.exit_code == 1, _out(result)
    lines = _error_lines(result)
    assert len(lines) == 1 and lines[0].startswith("Error:"), lines


@pytest.mark.parametrize("dropped", ["zstd", "crc32c"])
def test_the_v3_walk_reaches_the_codecs_a_shard_nests(tmp_path, monkeypatch, dropped):
    """The opening walk reaches a shard's inner and index codecs. (zarr
    resolves no v3 codec that runs code; the v3 list keeps a plugin from
    adding one.) The walk reads the list when it runs, so narrowing it here
    tests the walk alone: the layer under it kept the list it started with."""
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
    names = {Path(k).name for k in fetched}
    assert names <= {".zarray", ".zattrs", ".zgroup", ".zmetadata", "zarr.json"}, names
    assert ".zarray" in names


def test_a_stray_file_in_a_store_prints_nothing(tmp_path):
    """Opening a store to write walks the hierarchy on disk, where zarr
    warns about any file that is not part of it (a .DS_Store)."""
    store = _anndata_v2(tmp_path / "s.zarr")
    (store / ".DS_Store").write_bytes(b"\0")
    (tmp_path / "extra.json").write_text('{"a": 1}')
    result = runner.invoke(
        app, ["import", "dict", str(store), "uns/extra", str(tmp_path / "extra.json"), "--inplace"]
    )
    assert result.exit_code == 0, _out(result)
    assert "DS_Store" not in _out(result)


def test_the_v2_list_names_no_codec_that_builds_objects():
    """pickle runs code; json2 and msgpack2 build objects in a shape the
    chunk names. Letting one in must be a deliberate change here."""
    assert not {"pickle", "json2", "msgpack2"} & ZARR_V2_CODECS
