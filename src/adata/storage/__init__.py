from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence
import re
import shutil
import warnings

import h5py

try:
    import zarr
except Exception:  # pragma: no cover - optional dependency
    zarr = None

import numpy as np

from adata.elements import spec
from adata.storage import deflate
from adata.util.path import is_zarr_path  # noqa: F401 - re-exported


ROOT_ENCODING_TYPE = spec.ANNDATA
ROOT_ENCODING_VERSION = spec.CURRENT_VERSION[spec.ANNDATA]


@dataclass
class Store:
    backend: str
    root: Any
    path: Path
    zarr_format: Optional[int] = None
    #: Whether to rewrite the Zarr consolidated metadata index on close.
    consolidate: bool = False

    def close(self, suppress: bool = False) -> None:
        """Finish the store: HDF5 flushes and closes, Zarr rewrites its index.

        Either can fail -- a full disk, a quota, a lost mount -- and then the
        store on disk is incomplete. That is raised, so a staged write is
        thrown away rather than renamed into place as if it were whole.
        `suppress` is for a close made while another exception is already
        propagating: that one says what went wrong first, and is kept.
        """
        writing = self.consolidate
        try:
            if self.backend == "hdf5":
                writing = bool(self.root) and self.root.mode != "r"
                self.root.close()
            elif self.consolidate and zarr is not None:
                # anndata writes a consolidated metadata index at the root.
                # New members land on disk regardless, but every reader that
                # honours the index -- anndata included -- keeps using the
                # stale copy and cannot see them, so the write looks like a
                # silent no-op.
                with warnings.catch_warnings():
                    # zarr notes that consolidated metadata is not part of
                    # the v3 spec. We write it deliberately, because anndata
                    # does and because without it our writes are invisible
                    # to readers that trust the index.
                    warnings.simplefilter("ignore")
                    zarr.consolidate_metadata(self.root.store, path=self.root.path)
                self.consolidate = False
        except Exception as error:
            if suppress:
                return
            what = "finish writing" if writing else "close"
            raise OSError(f"Could not {what} '{self.path}': {error}") from error

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(suppress=exc_type is not None)


def _require_zarr() -> None:
    if zarr is None:  # pragma: no cover - optional dependency
        raise ImportError(
            "zarr is required for .zarr support, and is a dependency of "
            "pyadata-cli; reinstall it, or install zarr: pip install 'zarr>=3'"
        )


def is_hdf5_group(obj: Any) -> bool:
    return isinstance(obj, (h5py.File, h5py.Group))


def is_hdf5_dataset(obj: Any) -> bool:
    return isinstance(obj, h5py.Dataset)


def is_zarr_group(obj: Any) -> bool:
    return zarr is not None and isinstance(obj, zarr.Group)


def is_zarr_array(obj: Any) -> bool:
    return zarr is not None and isinstance(obj, zarr.Array)


def is_group(obj: Any) -> bool:
    return is_hdf5_group(obj) or is_zarr_group(obj)


def is_dataset(obj: Any) -> bool:
    return is_hdf5_dataset(obj) or is_zarr_array(obj)


def detect_backend(path: Path) -> str:
    if path.exists():
        if path.is_dir():
            if is_zarr_path(path):
                return "zarr"
            raise ValueError(
                f"Path '{path}' is a directory but does not look like a Zarr store."
            )
        return "hdf5"
    if path.suffix == ".zarr":
        return "zarr"
    return "hdf5"


#: Bytes of chunk cache HDF5 keeps for each dataset of a store. HDF5 2.0
#: (h5py 3.16) raised its default from 1 MiB to 8 MiB, and a writer holds one
#: per dataset it fills: `split` holds many outputs open at once, so memory
#: followed the number of outputs, eight times faster. 1 MiB, as before.
HDF5_CHUNK_CACHE = 1 << 20

#: Bytes of Zarr shard indexes kept, across every store opened for reading
#: (see `_shard_index_cache`): 16 bytes an inner chunk, so the index of a
#: 1 GB shard of 1 KB chunks, as anndata 0.13 wrote with zarr 3.1, is 16 MB.
#: One budget for the process: concat holds up to 64 inputs open.
SHARD_INDEX_CACHE_BYTES = 64 * 1024 * 1024

#: The shard indexes kept, least recently used first: `(store, key,
#: length)` to bytes, `store` a number each wrapped store takes once.
_SHARD_INDEXES: "dict" = {}
_SHARD_INDEX_STATE = {"bytes": 0, "next": 0}


def _drop_shard_index(slot: tuple) -> None:
    value = _SHARD_INDEXES.pop(slot, None)
    if value is not None:
        _SHARD_INDEX_STATE["bytes"] -= len(value)


def _forget_shard_indexes(store_id: int) -> None:
    """Drop what a store kept, once nothing can read through it again.

    A finalizer, so it can run in the middle of anything, zarr's own thread
    included: it walks a copy of the keys, and pops what is still there.
    """
    for slot in [slot for slot in list(_SHARD_INDEXES) if slot[0] == store_id]:
        _drop_shard_index(slot)


def _shard_index_cache(store: Any) -> Any:
    """`store`, keeping the shard indexes read through it (F062).

    zarr-python reads a shard's index again for every read of part of the
    shard: 16 bytes an inner chunk, about 1 MB for a 64 MB shard of anndata
    0.13's 1 KB chunks. A command streaming such an array a block at a
    time read the whole index once a block, so the bytes read grew with
    the square of the array: subset of an anndata-default store read 4.2
    times the store, concat 27.7 times. A store opened for reading cannot
    change underneath, so each index is read once and kept, least recently
    used first out, up to `SHARD_INDEX_CACHE_BYTES` across every store
    (not each: concat holds up to 64 open). Each wrapped store keys its own
    entries, which go when it does, so a store written again at the same
    path is never read through an older one's indexes.

    The index is the one read zarr makes by suffix (its default
    `index_location`, and anndata's). Inner chunks are read by range, and
    passed through.
    """
    import weakref

    try:
        from zarr.abc.store import SuffixByteRequest
        from zarr.storage import WrapperStore
    except ImportError:  # pragma: no cover - a zarr without either
        return store

    class ShardIndexCache(WrapperStore):
        def __init__(self, inner: Any) -> None:
            super().__init__(inner)
            self._id = _SHARD_INDEX_STATE["next"]
            _SHARD_INDEX_STATE["next"] += 1
            weakref.finalize(self, _forget_shard_indexes, self._id)

        def _with_store(self, inner: Any) -> Any:
            return type(self)(inner)

        def _lookup(self, key: str, byte_range: Any) -> tuple:
            if not isinstance(byte_range, SuffixByteRequest):
                return None, None
            slot = (self._id, key, int(byte_range.suffix))
            value = _SHARD_INDEXES.pop(slot, None)
            if value is not None:
                _SHARD_INDEXES[slot] = value  # now the most recently used
            return slot, value

        def _keep(self, slot: tuple, value: Any) -> None:
            size = len(value)
            if size > SHARD_INDEX_CACHE_BYTES or slot in _SHARD_INDEXES:
                return
            _SHARD_INDEXES[slot] = value
            _SHARD_INDEX_STATE["bytes"] += size
            while _SHARD_INDEX_STATE["bytes"] > SHARD_INDEX_CACHE_BYTES and _SHARD_INDEXES:
                _drop_shard_index(next(iter(list(_SHARD_INDEXES))))

        async def get(self, key: str, prototype: Any, byte_range: Any = None) -> Any:
            slot, value = self._lookup(key, byte_range)
            if value is not None:
                return value
            value = await self._store.get(key, prototype, byte_range)
            if slot is not None and value is not None:
                self._keep(slot, value)
            return value

        def get_sync(self, key: str, *, prototype: Any = None, byte_range: Any = None) -> Any:
            slot, value = self._lookup(key, byte_range)
            if value is not None:
                return value
            value = super().get_sync(key, prototype=prototype, byte_range=byte_range)
            if slot is not None and value is not None:
                self._keep(slot, value)
            return value

    return ShardIndexCache(store)


def open_store(
    path: Path,
    mode: str,
    zarr_format: Optional[int] = None,
    require_anndata: bool = True,
    chunk_cache: int = HDF5_CHUNK_CACHE,
) -> Store:
    """Open a store, auto-detecting the backend from `path`.

    `zarr_format` selects the Zarr spec version for a store being created;
    without it zarr-python uses its own default, which is v3. Callers writing a
    derived store should pass the source store's format so a v2 input is not
    silently upgraded.

    Set `require_anndata=False` for format-agnostic commands such as `ls`,
    which are expected to open plain HDF5 and Zarr stores and should not warn
    about a missing AnnData root.

    `chunk_cache` is the bytes of chunk cache an HDF5 store keeps for each
    dataset; a writer holding many outputs at once, which writes whole
    chunks through `RowWriter`, needs none.
    """
    path = Path(path)
    backend = detect_backend(path)
    if backend == "zarr":
        _require_zarr()
        kwargs: dict = {}
        if zarr_format is not None:
            kwargs["zarr_format"] = zarr_format

        writable = _is_writable_mode(mode)
        if writable:
            # Work against the real hierarchy: a consolidated index is a
            # snapshot, so members added through it are invisible even to the
            # handle that created them.
            kwargs["use_consolidated"] = False
            target: Any = str(path)
        elif path.is_dir():
            from zarr.storage import LocalStore

            target = _shard_index_cache(LocalStore(str(path), read_only=True))
        else:
            target = str(path)

        try:
            root = zarr.open_group(target, mode=mode, **kwargs)
            if mode not in ("w", "w-", "x"):
                # Anything opened for its contents, read or appended to:
                # every array zarr lists, through the metadata this handle
                # reads chunks with, before any chunk is read.
                check_zarr_contents(root, path)
        except ZarrCodecError as error:
            # zarr refuses a codec off the lists while it parses metadata
            # (restrict_zarr_codecs), before the walk can name the array:
            # the store's metadata files say which one it is.
            name_refused_codec(path, error)
            raise  # not reached: a codec error is always refused above
        if writable:
            ensure_anndata_root_attrs(root)
        elif require_anndata:
            warn_if_missing_anndata_root_attrs(root, path=path)
        return Store(
            backend="zarr",
            root=root,
            path=path,
            zarr_format=zarr_format_of(root),
            consolidate=writable,
        )
    root = h5py.File(path, mode, rdcc_nbytes=chunk_cache)
    if mode not in ("w", "w-", "x"):
        # Anything opened for its contents, read or appended to (--inplace).
        try:
            check_hdf5_contents(root, path)
        except BaseException:
            root.close()
            raise
    if _is_writable_mode(mode):
        ensure_anndata_root_attrs(root)
    elif require_anndata:
        warn_if_missing_anndata_root_attrs(root, path=path)
    return Store(backend="hdf5", root=root, path=path)


class ExternalDataError(ValueError):
    """An HDF5 file holds a dataset or link whose data lives in another
    file, or a reference that a copy cannot carry."""


def _outside_data(obj: Any) -> Optional[str]:
    """Why reading `obj` would read another file, or None if it would not.

    A dataset with external storage reads its bytes from files named in its
    creation properties, and a virtual dataset maps datasets of other files.
    h5py follows both on any read, silently, so a copy carries that file's
    contents into the output.
    """
    if not is_hdf5_dataset(obj):
        return None
    return _dataset_id_outside(obj.id)


def refuse_outside_data(obj: Any) -> None:
    reason = _outside_data(obj)
    if reason:
        raise ExternalDataError(
            f"{obj.name} {reason}. adata reads only data held in the file itself."
        )


def _dataset_id_outside(dsid: Any) -> Optional[str]:
    plist = dsid.get_create_plist()
    if plist.get_layout() == h5py.h5d.VIRTUAL:
        return "is a virtual dataset, which maps data held in other files"
    if plist.get_external_count() > 0:
        return "keeps its data in external files"
    return None


#: Object references the guard reads at a time from a dataset of them, as
#: raw 8-byte addresses: 8 MiB. A dataset whose chunks hold more is refused,
#: since reading any part of a chunk decompresses all of it.
REFERENCE_BLOCK = 1 << 20

#: The most object references, and chunks of them, the guard follows in one
#: dataset: what it reads stays within seconds whatever a file claims.
#: anndata writes no dataset of references at all.
REFERENCE_LIMIT = 1 << 24
REFERENCE_CHUNKS = 1 << 16

#: The most object references the guard follows in one attribute, which
#: HDF5 reads whole: anndata 0.7 writes one.
REFERENCE_ATTRIBUTE_LIMIT = 1 << 16

#: Why an input reading data from another file is refused.
_OUTSIDE = "adata reads only data held in the file itself"

#: References in a form other than plain object references, by
#: `_reference_kind`.
_REFERENCE_WORDS = {
    "nested": "object references inside a compound, array or variable-length type",
    "other": "region references, or references of a kind anndata never writes",
}


def _reference_kind(tid: Any) -> Optional[str]:
    """How values of the HDF5 type `tid` hold references, or None if they
    hold none.

    "object" is a plain object reference, as anndata 0.7 wrote for a
    categorical's categories: HDF5's copy of a whole element repoints one
    at the copy of its target. "nested" is a reference inside a compound,
    array or variable-length type, which that copy leaves pointing at an
    address in the source file. "other" is a region reference, or one of
    the kinds HDF5 1.12 added, which anndata never writes either. Judged
    from the HDF5 type itself: h5py has no numpy type for the newer kinds.
    """
    cls = tid.get_class()
    if cls == h5py.h5t.REFERENCE:
        return "object" if tid.equal(h5py.h5t.STD_REF_OBJ) else "other"
    if cls == h5py.h5t.COMPOUND:
        inner = [tid.get_member_type(i) for i in range(tid.get_nmembers())]
    elif cls in (h5py.h5t.ARRAY, h5py.h5t.VLEN):
        inner = [tid.get_super()]
    else:
        return None
    return "nested" if any(_reference_kind(t) is not None for t in inner) else None


def _object_problem(oid: Any, within: Optional[str]) -> tuple:
    """Why `oid` cannot be read, or copied as part of `within`, as far as
    its metadata shows (or None); and whether it holds object references,
    which `_references_problem` follows once the walk has met every object.

    A dataset holding references in any form but plain object references
    is refused: anndata writes none, following them would mean reading
    the dataset, and a copy leaves them pointing into the source file.
    An attribute holding them is refused only by a copy (`within`):
    netCDF-4 and h5py's dimension scales keep such references in
    attributes, and nothing reads through them, but a copy would carry
    them as pointers to nothing.
    """
    follow = False
    if isinstance(oid, h5py.h5d.DatasetID):
        reason = _dataset_id_outside(oid)
        if reason:
            return f"{reason}. {_OUTSIDE}", False
        kind = _reference_kind(oid.get_type())
        if kind == "object":
            reason = _too_many_references(oid)
            if reason:
                return reason, False
            follow = True
        elif kind is not None:
            return (
                f"holds {_REFERENCE_WORDS[kind]}: anndata never writes them, and a "
                "copy cannot repoint them at their targets' copies",
                False,
            )
    for index in range(h5py.h5a.get_num_attrs(oid)):
        attr = h5py.h5a.open(oid, index=index)
        kind = _reference_kind(attr.get_type())
        if kind == "object":
            held = _prod(attr.shape) if attr.shape is not None else 0
            if held > REFERENCE_ATTRIBUTE_LIMIT:
                name = attr.name.decode("utf-8", "replace")
                return (
                    f"has an attribute {name!r} of {held:,} object references, more "
                    f"than the {REFERENCE_ATTRIBUTE_LIMIT:,} adata follows in one",
                    False,
                )
            follow = True
        elif kind is not None and within is not None:
            name = attr.name.decode("utf-8", "replace")
            return (
                f"has an attribute {name!r} holding {_REFERENCE_WORDS[kind]}, "
                "which a copy cannot repoint at their targets' copies",
                False,
            )
    return None, follow


def _too_many_references(dsid: Any) -> Optional[str]:
    """Why a dataset of object references holds more than the guard follows,
    or None: judged from its layout and its index alone, before anything of
    it is read."""
    plist = dsid.get_create_plist()
    if plist.get_layout() == h5py.h5d.CHUNKED:
        chunk = _prod(plist.get_chunk())
        if chunk > REFERENCE_BLOCK:
            return (
                f"is a dataset of object references in chunks of {chunk:,}, more "
                f"than the {REFERENCE_BLOCK:,} adata reads at once to follow them"
            )
        written = dsid.get_num_chunks()
        if written > REFERENCE_CHUNKS:
            return (
                f"is a dataset of object references in {written:,} chunks, more "
                f"than the {REFERENCE_CHUNKS:,} adata follows"
            )
        stored = written * chunk
    else:
        stored = _prod(dsid.shape) if dsid.get_storage_size() else 0
    if stored > REFERENCE_LIMIT:
        return (
            f"holds {stored:,} object references, more than the "
            f"{REFERENCE_LIMIT:,} adata follows"
        )
    return None


def _tiles(shape: Sequence[int], budget: int) -> Iterator[tuple]:
    """Boxes covering an array of `shape`, of at most `budget` elements each."""
    import itertools

    steps: list = []
    room = budget
    for extent in reversed(shape):
        step = max(1, min(extent, room))
        steps.append(step)
        room = max(1, room // step)
    steps.reverse()
    for corner in itertools.product(*(range(0, e, s) for e, s in zip(shape, steps))):
        yield tuple(slice(c, min(c + s, e)) for c, s, e in zip(corner, steps, shape))


def _stored_boxes(dsid: Any) -> Iterator[tuple]:
    """The parts of a dataset its file holds values for, as boxes of at
    most `REFERENCE_BLOCK` elements: each chunk written, or the whole once
    it has storage. Nothing else is read: the rest reads as the fill value,
    and a dataset of a few bytes on disk can claim billions of elements."""
    shape = tuple(dsid.shape)
    if not shape:
        if dsid.get_storage_size():
            yield ()
        return
    if 0 in shape:
        return
    plist = dsid.get_create_plist()
    if plist.get_layout() == h5py.h5d.CHUNKED:
        chunk = plist.get_chunk()
        offsets: list = []
        if hasattr(dsid, "chunk_iter"):
            dsid.chunk_iter(lambda info: offsets.append(info.chunk_offset))
        else:  # pragma: no cover - h5py built against an HDF5 before 1.14
            offsets = [dsid.get_chunk_info(i).chunk_offset for i in range(dsid.get_num_chunks())]
        for offset in offsets:
            yield tuple(slice(o, min(o + c, s)) for o, c, s in zip(offset, chunk, shape))
    elif dsid.get_storage_size():
        yield from _tiles(shape, REFERENCE_BLOCK)


def _stored_references(oid: Any) -> Iterator[tuple]:
    """The object references `oid` holds, as raw addresses (0 for a null
    one), a block at a time, each block with a way to read one of them as
    a reference: those in its attributes, read whole, as HDF5 reads an
    attribute; and its values, when it is a dataset of them, from what
    the file holds of it (`_stored_boxes`)."""
    for index in range(h5py.h5a.get_num_attrs(oid)):
        attr = h5py.h5a.open(oid, index=index)
        if attr.shape is None or _reference_kind(attr.get_type()) != "object":
            continue
        raw = np.empty(attr.shape, dtype=np.uint64)
        attr.read(raw, mtype=h5py.h5t.STD_REF_OBJ)

        def fetch(i: int, attr: Any = attr) -> Any:
            values = np.empty(attr.shape, dtype=h5py.ref_dtype)
            attr.read(values)
            return values.reshape(-1)[i]

        yield raw.reshape(-1), fetch
    if not isinstance(oid, h5py.h5d.DatasetID) or _reference_kind(oid.get_type()) != "object":
        return
    dataset = h5py.Dataset(oid)
    for box in _stored_boxes(oid):
        shape = tuple(s.stop - s.start for s in box)
        raw = np.empty(shape, dtype=np.uint64)
        if box:
            fspace = oid.get_space()
            fspace.select_hyperslab(tuple(s.start for s in box), shape)
            mspace = h5py.h5s.create_simple(shape)
        else:
            fspace = mspace = h5py.h5s.ALL
        oid.read(mspace, fspace, raw, mtype=h5py.h5t.STD_REF_OBJ)

        def fetch(i: int, box: tuple = box, shape: tuple = shape) -> Any:
            where = np.unravel_index(i, shape) if shape else ()
            return dataset[tuple(int(s.start + w) for s, w in zip(box, where))]

        yield raw.reshape(-1), fetch


def _target(ref: Any, oid: Any, within: Optional[str]) -> Optional[str]:
    """Why the object a reference held by `oid` points to cannot be read,
    or copied as part of `within`, or None."""
    try:
        target = h5py.h5r.dereference(ref, oid)
    except Exception:  # an address that is no object of this file
        return f"refers to something that is not an object in the file. {_OUTSIDE}"
    name = h5py.h5i.get_name(target) if target is not None else None
    if name is None:
        return f"refers to an object with no name in the file. {_OUTSIDE}"
    name = name.decode("utf-8", "replace")
    if within is not None and not (name == within or name.startswith(within.rstrip("/") + "/")):
        return (
            f"refers to {name}, outside {within}, which a copy of {within} "
            f"cannot take along. {_OUTSIDE}"
        )
    return None


def _references_problem(
    oid: Any, within: Optional[str], inside: set, cleared: set
) -> Optional[str]:
    """Why the object references `oid` holds cannot be read, or copied as
    part of `within`, or None.

    A reference reaches an object no link does -- one created without a
    name, which a walk of the links never meets -- so its target is refused
    unless it has a name of its own (and then the walk checks it). Copied
    as part of `within`, a reference must stay inside it: HDF5 takes what
    it points to along, so a target elsewhere would be duplicated into the
    output as a stray copy, or, if it read another file, carry that.

    References are read as raw addresses, and each distinct one is judged
    once. One the walk met (`inside`, the objects below the group checked)
    needs nothing more; any other is read as a reference and dereferenced,
    which says what it points to. `cleared` holds the addresses judged
    fine so far.
    """
    if isinstance(oid, h5py.h5d.DatasetID) and _reference_kind(oid.get_type()) == "object":
        # What the file holds no values for reads as the fill value.
        fill = h5py.Dataset(oid).fillvalue
        if fill:
            reason = _target(fill, oid, within)
            if reason:
                return reason
    for addresses, fetch in _stored_references(oid):
        held = np.flatnonzero(addresses)
        if not held.size:
            continue
        unique, first = np.unique(addresses[held], return_index=True)
        for address, index in zip(unique.tolist(), held[first].tolist()):
            if address in inside or address in cleared:
                continue
            reason = _target(fetch(index), oid, within)
            if reason:
                return reason
            cleared.add(address)
    return None


def check_hdf5_contents(group: Any, path: Any = None, *, within: Optional[str] = None) -> None:
    """Refuse an HDF5 file, or a group of one, that reads data from
    elsewhere, or holds references a copy cannot carry.

    Every link below `group` is looked at once, without reading any data:
    an external link opens another file, and a dataset stored externally or
    virtually reads one. None of these is something anndata writes, and
    any of them would quietly copy another file's contents into an output,
    so the input is refused before anything is read from it. References in
    a form a copy cannot carry are refused too (`_object_problem`). Then
    the plain object references each object holds are followed
    (`_references_problem`), reading only what the file holds of them, a
    block at a time; `within` names the element being copied, which they
    must stay inside.
    """
    found: list = []
    inside: set = set()
    holders: list = []

    def examine(where: str, address: int, oid: Any) -> None:
        if address in inside:
            return  # another link to an object already looked at
        inside.add(address)
        reason, follow = _object_problem(oid, within)
        if reason:
            found.append((where, reason))
        elif follow:
            holders.append((where, oid))

    def visit(name: bytes, info: Any) -> None:
        if found:
            return
        where = name.decode("utf-8", "replace")
        if info.type == h5py.h5l.TYPE_EXTERNAL:
            found.append((where, f"is an external link into another file. {_OUTSIDE}"))
        elif info.type == h5py.h5l.TYPE_HARD:
            # A hard link's own record holds its object's address: asking
            # the object would also measure a chunked dataset's index.
            examine(where, info.u, h5py.h5o.open(group.id, name))
        elif info.type != h5py.h5l.TYPE_SOFT:
            found.append((where, f"is a user-defined link. {_OUTSIDE}"))

    examine("", h5py.h5o.get_info(group.id).addr, group.id)
    if not found and is_hdf5_group(group):
        group.id.links.visit(visit, info=True)
    cleared: set = set()
    for where, oid in holders:
        if found:
            break
        reason = _references_problem(oid, within, inside, cleared)
        if reason:
            found.append((where, reason))
    if found:
        where, reason = found[0]
        base = getattr(group, "name", "/") or "/"
        element = f"{base.rstrip('/')}/{where}".rstrip("/") or "/"
        source = f"'{path}'" if path is not None else "The input"
        raise ExternalDataError(f"{source} is refused: {element} {reason}.")


def check_hdf5_file(path: Path) -> None:
    """`check_hdf5_contents` for a file on disk that is not open yet."""
    with h5py.File(path, "r") as handle:
        check_hdf5_contents(handle, path)


#: Suffixes of the HDF5 files a folder source can hold (Space Ranger's
#: matrices, Xenium's), checked before a converter reads them.
HDF5_SUFFIXES = (".h5", ".hdf5", ".h5ad", ".h5mu", ".loom")


def check_hdf5_inputs(path: Path) -> None:
    """`check_hdf5_file` for a source that is not opened through
    `open_store`: an HDF5 file, or the HDF5 files in a folder of outputs.

    Run before anything opens the source to tell its format. A source, or
    a file of a folder where an HDF5 file is looked for, that is no regular
    file (a pipe, a socket, a device, or a link to one) is refused: opening
    it to look inside can wait for ever.
    """
    import os

    path = Path(path)
    if path.is_file():
        files = [path]
    elif path.is_dir() and not is_zarr_path(path):
        # Into linked folders too, as the converters' own globs go; each
        # real folder once, so a link loop ends.
        files, seen = [], set()
        for folder, subfolders, names in os.walk(path, followlinks=True):
            real = os.path.realpath(folder)
            if real in seen:
                subfolders[:] = []
                continue
            seen.add(real)
            for name in sorted(names):
                file = Path(folder, name)
                if Path(name).suffix not in HDF5_SUFFIXES:
                    continue
                if file.is_file():
                    files.append(file)
                elif file.exists():
                    _refuse_special(file)
    elif path.exists() and not path.is_dir():
        _refuse_special(path)
    else:
        return
    for file in files:
        if h5py.is_hdf5(file):
            check_hdf5_file(file)


def _refuse_special(path: Path) -> None:
    raise ValueError(
        f"'{path}' is not a regular file (a pipe, a socket or a device): adata "
        "reads stores from files, and opening this one to look inside could "
        "wait for ever."
    )


class ZarrCodecError(ValueError):
    """A Zarr store names a codec this tool does not decode."""


#: The Zarr v2 codec ids a store may name, as its compressor or a filter.
#: Each only transforms bytes or numbers, or reads length-prefixed text.
#: numcodecs registers three more: `pickle` unpickles every chunk it decodes,
#: which runs whatever the store's author put in it, and `json2` and
#: `msgpack2` build Python objects in a shape the chunk itself names.
#: anndata writes none of them, so a store naming one is refused.
ZARR_V2_CODECS = frozenset({
    "adler32", "astype", "base64", "bitround", "blosc", "bz2", "categorize",
    "crc32", "crc32c", "delta", "fixedscaleoffset", "fletcher32", "gzip",
    "jenkins_lookup3", "lz4", "lzma", "packbits", "pcodec", "quantize",
    "shuffle", "vlen-array", "vlen-bytes", "vlen-utf8", "zfpy", "zlib", "zstd",
})

#: The Zarr v3 codec names a store may name: zarr's own, and numcodecs'
#: wrappers of the codecs above. zarr resolves no codec for v3 that runs code;
#: the list keeps a plugin from adding one.
ZARR_V3_CODECS = frozenset({
    "blosc", "bytes", "cast_value", "crc32c", "endian", "gzip", "scale_offset",
    "sharding_indexed", "transpose", "vlen-bytes", "vlen-utf8", "zstd",
    "numcodecs.adler32", "numcodecs.astype", "numcodecs.bitround",
    "numcodecs.blosc", "numcodecs.bz2", "numcodecs.crc32", "numcodecs.crc32c",
    "numcodecs.delta", "numcodecs.fixedscaleoffset", "numcodecs.fletcher32",
    "numcodecs.gzip", "numcodecs.jenkins_lookup3", "numcodecs.lz4",
    "numcodecs.lzma", "numcodecs.packbits", "numcodecs.pcodec",
    "numcodecs.quantize", "numcodecs.shuffle", "numcodecs.zfpy",
    "numcodecs.zlib", "numcodecs.zstd",
})


#: The files a Zarr store keeps metadata in: an array's own, the
#: consolidated index, a group's own (which can embed an index of the
#: members below it), and v3's for every node.
ZARR_METADATA_FILES = frozenset({".zarray", ".zgroup", ".zmetadata", "zarr.json"})


def _codec_error(source: str, where: str, codec: str) -> ZarrCodecError:
    if codec == "pickle":
        reason = "names the 'pickle' codec, which runs code when a chunk is decoded"
    else:
        reason = f"names the codec {codec!r}, which adata does not decode"
    error = ZarrCodecError(
        f"{source} is refused: {where} {reason}. adata reads only Zarr codecs "
        "that compress or transform bytes, numbers and text."
    )
    error.codec = codec  # type: ignore[attr-defined]
    return error


def _codec_name(codec: Any, key: str) -> str:
    """A codec's name as its metadata spells it: `id` in v2, `name` in v3.

    Anything else, such as a codec with no name, comes back as its repr,
    which no list holds, so it is refused.
    """
    if isinstance(codec, str):
        return codec
    name = codec.get(key) if isinstance(codec, dict) else None
    return name if isinstance(name, str) else repr(codec)


def _v3_codec_names(codecs: Any) -> Iterator[str]:
    """Every codec a v3 array names, with the codecs a shard nests."""
    for codec in codecs or ():
        yield _codec_name(codec, "name")
        config = codec.get("configuration") if isinstance(codec, dict) else None
        if isinstance(config, dict):
            yield from _v3_codec_names(config.get("codecs"))
            yield from _v3_codec_names(config.get("index_codecs"))


def _off_the_list(meta: dict, zarr_format: int) -> Optional[str]:
    """The first codec one array's metadata names that is not on its list."""
    if zarr_format == 2:
        codecs = [meta["compressor"]] if meta.get("compressor") is not None else []
        codecs.extend(meta.get("filters") or ())
        names, allowed = [_codec_name(c, "id") for c in codecs], ZARR_V2_CODECS
    else:
        names, allowed = list(_v3_codec_names(meta.get("codecs"))), ZARR_V3_CODECS
    return next((name for name in names if name not in allowed), None)


#: Keys whose values hold no metadata zarr reads codecs from: codecs' own
#: configurations (handled where they are named) and attributes.
_NO_CODECS_BELOW = frozenset({"codecs", "index_codecs", "compressor", "filters", "attributes"})


def _codecs_in(document: Any, key: str = "") -> Iterator[tuple]:
    """Every codec a metadata file names, with the list it must be on and the
    key an index in the file lists its array under ("" for the file's own).

    Every mapping holding a v2 compressor or filters, or v3 codecs, counts,
    whatever else it says it is: zarr reads a `.zarray` as v2 and a
    `zarr.json` as v3 whatever keys they hold. A codec's own configuration
    (a mapping with an `id` or a `name`) and attributes are not looked into.
    """
    if isinstance(document, dict):
        if "id" not in document and ("compressor" in document or "filters" in document):
            compressor = document.get("compressor")
            codecs = [compressor] if compressor is not None else []
            codecs.extend(document.get("filters") or ())
            for codec in codecs:
                yield _codec_name(codec, "id"), ZARR_V2_CODECS, key
        if "name" not in document and "codecs" in document:
            for name in _v3_codec_names(document.get("codecs")):
                yield name, ZARR_V3_CODECS, key
        for name, value in document.items():
            if name in _NO_CODECS_BELOW or str(name).endswith(".zattrs"):
                continue
            yield from _codecs_in(value, name if isinstance(value, dict) else key)
    elif isinstance(document, list):
        for value in document:
            yield from _codecs_in(value, key)


def check_zarr_contents(group: Any, path: Any = None) -> None:
    """Refuse a Zarr store that names a codec this tool does not decode,
    naming the array.

    zarr decodes a chunk with whatever codecs its array's metadata names,
    and numcodecs' `pickle` codec unpickles it: a store naming it runs its
    author's code on the first read of that array, in any reader. Every
    array zarr lists below `group` is looked at once, through the metadata
    this handle reads chunks with (the consolidated index when it reads
    through one), and nothing is read from a chunk.

    zarr reads more than it lists, so this is for the message:
    `restrict_zarr_codecs` is what refuses a codec on an array this walk
    cannot see.
    """
    with warnings.catch_warnings():
        # Listing warns about a file that is not part of the hierarchy (a
        # .DS_Store), which says nothing about the codecs.
        warnings.simplefilter("ignore")
        members = tuple(group.members(max_depth=None))
    for name, node in members:
        if not is_zarr_array(node):
            continue
        meta = node.metadata.to_dict()
        codec = _off_the_list(meta, 2 if meta.get("zarr_format") == 2 else 3)
        if codec is not None:
            source = f"'{path}'" if path is not None else "The input"
            raise _codec_error(source, name, codec)


def check_zarr_store(path: Path) -> None:
    """Refuse a store copied as files if any of its metadata names a codec
    this tool does not decode.

    A copy carries every file, and a reader of the copy may use any of
    them: an array's own metadata, the consolidated index, an index a
    group's metadata embeds. So in every folder each metadata file zarr
    would open is read as JSON, through a link as zarr reads it, and every
    codec in it checked. A linked folder is not gone into: a copy refuses
    one (`copy_path`), and one can lead anywhere, the whole disk for a link
    to /. The files are opened by their names through the filesystem, as
    zarr opens them, so a case-insensitive one finds `.ZARRAY` for
    `.zarray` here as it does there. A metadata file that is not JSON is
    refused too: no reader could use it either.
    """
    import json
    import os
    import posixpath

    path = Path(path)
    for folder, _, _ in os.walk(path):
        here = Path(folder).relative_to(path).as_posix()
        for name in sorted(ZARR_METADATA_FILES):
            source = Path(folder, name)
            if not source.is_file():
                continue
            file = posixpath.normpath(posixpath.join(here, name))
            try:
                document = json.loads(source.read_bytes())
            except (ValueError, RecursionError) as error:
                raise ZarrCodecError(
                    f"'{path}' is refused: {file} is not valid JSON ({error})."
                ) from error
            for codec, allowed, key in _codecs_in(document):
                if codec in allowed:
                    continue
                if key:
                    for suffix in ("/.zarray", "/zarr.json"):
                        key = key.removesuffix(suffix)
                    member = posixpath.normpath(posixpath.join(here, key))
                    where = f"{member}, as {file} lists it,"
                else:
                    where = here if here != "." else "the root array"
                raise _codec_error(f"'{path}'", where, codec)


def name_refused_codec(path: Path, error: BaseException) -> None:
    """Refuse a Zarr store that zarr failed to open, naming the array when
    its metadata names a codec off the lists.

    zarr refuses such a codec while it parses metadata
    (`restrict_zarr_codecs`, the layer that holds), before a walk of what
    it lists (`check_zarr_contents`) can name the array. So `error` is
    zarr's, and for a folder, the store's metadata files say which array
    it is: `check_zarr_store` reads them, and no chunk. Failing that, a
    codec error is refused with the store's path. Any other error returns,
    for the caller to raise as it is. What the walk itself refuses (a
    metadata file that is not JSON, or cannot be read) is raised instead,
    as a copy's walk of the store would raise it.

    `open_store` passes it zarr's codec errors. The import's pre-check opens
    the source with zarr itself, and passes it any failure to open, since
    metadata altered to hide a codec can also keep zarr from finding the
    group at all.
    """
    path = Path(path)
    if path.is_dir():
        check_zarr_store(path)
    if isinstance(error, ZarrCodecError):
        raise _codec_error(
            f"'{path}'", "one of its arrays", getattr(error, "codec", "?")
        ) from error


def _refused_codec(codec: str) -> type:
    """What a codec off the lists resolves to once `restrict_zarr_codecs`
    has run: a class that refuses to be built, by numcodecs or by zarr."""

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise _codec_error("A Zarr store", "one of its arrays", codec)

    return type(
        f"Refused[{codec}]",
        (),
        {
            "codec_id": codec,
            "__init__": refuse,
            "from_config": staticmethod(refuse),
            "from_dict": staticmethod(refuse),
        },
    )


def restrict_zarr_codecs() -> None:
    """Keep zarr from building a codec off the lists, in this process.

    `check_zarr_contents` sees only the arrays zarr lists, and zarr reads
    more than it lists: a path looked up in one go reaches an array below a
    folder with no group metadata, a group's metadata can embed an index
    that stands in for the files below it, and metadata read again later
    may have changed in the meantime. Every chunk is decoded by codecs
    built from metadata through numcodecs' registry (v2) or zarr's (v3), so
    each id off the lists is replaced there by a class that refuses to be
    built, and the functions that build them refuse an id off the lists
    even if it is registered later. Run once, when this module is imported,
    so anything that imports `adata.storage` (a notebook, a test harness)
    loses those codecs for its own use of zarr too; running it again
    changes nothing.
    """
    try:
        import numcodecs
        import numcodecs.registry as v2
    except Exception:  # pragma: no cover - zarr installs numcodecs
        return
    allowed_v2, allowed_v3 = ZARR_V2_CODECS, ZARR_V3_CODECS
    entries = getattr(v2, "entries", {})  # the codecs other packages declare
    for codec in set(v2.codec_registry) | set(entries):
        if codec not in allowed_v2:
            entries.pop(codec, None)
            v2.codec_registry[codec] = _refused_codec(codec)
    build = v2.get_codec
    if not getattr(build, "adata_restricted", False):

        def get_codec(config: Any) -> Any:
            codec = config.get("id") if isinstance(config, Mapping) else None
            if codec not in allowed_v2:
                raise _codec_error("A Zarr store", "one of its arrays", str(codec))
            return build(config)

        get_codec.adata_restricted = True  # type: ignore[attr-defined]
        v2.get_codec = numcodecs.get_codec = get_codec
    if zarr is None:  # pragma: no cover - zarr is a dependency
        return
    from zarr import registry as v3

    for name, codecs in list(getattr(v3, "_codec_registries", {}).items()):
        if name not in allowed_v3:
            codecs.clear()
            getattr(codecs, "lazy_load_list", []).clear()
            codecs[f"adata.refused.{name}"] = _refused_codec(name)
    resolve = getattr(v3, "get_codec_class", None)
    if resolve is not None and not getattr(resolve, "adata_restricted", False):

        def get_codec_class(key: str, *args: Any, **kwargs: Any) -> Any:
            if key not in allowed_v3:
                raise _codec_error("A Zarr store", "one of its arrays", str(key))
            return resolve(key, *args, **kwargs)

        get_codec_class.adata_restricted = True  # type: ignore[attr-defined]
        v3.get_codec_class = get_codec_class
        try:
            from zarr.core.metadata import v3 as metadata_v3
        except Exception:  # pragma: no cover - a zarr laid out otherwise
            metadata_v3 = None
        if getattr(metadata_v3, "get_codec_class", None) is resolve:
            metadata_v3.get_codec_class = get_codec_class


restrict_zarr_codecs()


def zarr_format_of(obj: Any) -> Optional[int]:
    """The Zarr spec version (2 or 3) backing `obj`, or None for HDF5."""
    return getattr(getattr(obj, "metadata", None), "zarr_format", None)


def _is_writable_mode(mode: str) -> bool:
    return any(flag in mode for flag in ("w", "a", "+", "x"))


def has_valid_anndata_root_attrs(root: Any) -> bool:
    enc_type = spec.decode_attr(root.attrs.get("encoding-type", None))
    enc_ver = spec.decode_attr(root.attrs.get("encoding-version", None))
    return enc_type == ROOT_ENCODING_TYPE and enc_ver == ROOT_ENCODING_VERSION


def ensure_anndata_root_attrs(root: Any) -> None:
    root.attrs["encoding-type"] = ROOT_ENCODING_TYPE
    root.attrs["encoding-version"] = ROOT_ENCODING_VERSION


def is_legacy_root(root: Any) -> bool:
    """A root as anndata 0.7 wrote it: no attributes of its own, and `obs`
    and `var` tagged as that release's dataframes."""
    if spec.encoding_type(root) is not None:
        return False
    for key in ("obs", "var"):
        frame = root[key] if key in root else None
        if not is_group(frame) or spec.encoding_of(frame) != (
            spec.DATAFRAME, spec.LEGACY_DATAFRAME_VERSION
        ):
            return False
    return True


def warn_if_missing_anndata_root_attrs(root: Any, *, path: Path) -> None:
    # anndata 0.7 never stamped the root, so its stores are valid without.
    if has_valid_anndata_root_attrs(root) or is_legacy_root(root):
        return

    enc_type = spec.decode_attr(root.attrs.get("encoding-type", None))
    enc_ver = spec.decode_attr(root.attrs.get("encoding-version", None))
    warnings.warn(
        (
            f"Store '{path}' root has missing or invalid AnnData attrs "
            f"(encoding-type={ROOT_ENCODING_TYPE!r}, encoding-version={ROOT_ENCODING_VERSION!r}). "
            f"Found encoding-type={enc_type!r}, encoding-version={enc_ver!r}."
        ),
        UserWarning,
        stacklevel=2,
    )


def _decoded(value: Any) -> Any:
    """Bytes as text and numpy values as Python's, at any depth of nesting."""
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    if isinstance(value, (list, tuple)):
        return [_decoded(v) for v in value]
    if isinstance(value, np.ndarray):
        return _decoded(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def holds_references(dtype: Any) -> bool:
    """Does a value of this dtype, as h5py reads an HDF5 type, hold an HDF5
    reference: as itself, in a field, in a subarray, or in a
    variable-length sequence?"""
    if dtype is None:
        return False
    dtype = np.dtype(dtype)
    if h5py.check_ref_dtype(dtype) is not None:
        return True
    if dtype.names:
        return any(holds_references(dtype.fields[name][0]) for name in dtype.names)
    if dtype.subdtype is not None:
        return holds_references(dtype.subdtype[0])
    base = h5py.check_vlen_dtype(dtype)
    return isinstance(base, np.dtype) and holds_references(base)


def _is_reference(value: Any) -> bool:
    """Does an attribute's value hold an HDF5 reference, at any depth?

    h5py does not always say so in the dtype: a record's reference field
    and a variable-length sequence of references come back as `object`,
    so their values are looked at too.
    """
    if isinstance(value, (h5py.Reference, h5py.RegionReference)):
        return True
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        return False
    if holds_references(dtype):
        return True
    if dtype.names:
        return any(_is_reference(value[name]) for name in dtype.names)
    if dtype.kind == "O":
        return any(_is_reference(item) for item in np.asarray(value).flat)
    return False


def _attrs_owner(attrs: Any) -> str:
    """The name of the element `attrs` belong to, for a message."""
    oid = getattr(attrs, "_id", None)
    try:
        return h5py.h5i.get_name(oid).decode("utf-8", "replace")
    except Exception:  # not an h5py AttributeManager
        return "an element"


def _normalize_attr_value(value: Any, target_backend: str) -> Any:
    if isinstance(value, h5py.Empty):
        # An attribute with a null dataspace: present, but holding nothing.
        return None if target_backend == "zarr" else value
    if target_backend == "zarr":
        return _decoded(value)
    if value is None:
        # JSON's null, from a Zarr attribute; HDF5 spells it as nothing.
        return h5py.Empty("f4")
    return value


def copy_attrs(src_attrs: Any, dst_attrs: Any, *, target_backend: str) -> None:
    """Copy attributes across, normalising values for the target backend.

    Written in one go on Zarr. Each `attrs[k] = v` there persists the whole
    metadata document through zarr's sync-over-async bridge, so setting them
    one at a time means a separate round trip per attribute -- slow, and the
    place a `split` over many groups was observed to wedge in CI.
    """
    normalized = {}
    for k, v in src_attrs.items():
        if _is_reference(v):
            # It names an object by its address in the source file, which
            # means nothing in another: h5py would write a dangling pointer,
            # and Zarr has no way to hold one.
            raise ValueError(
                f"Attribute {k!r} of {_attrs_owner(src_attrs)} is an HDF5 "
                "object reference, which cannot be copied out of its file."
            )
        normalized[str(k)] = _normalize_attr_value(v, target_backend)
    if not normalized:
        return

    put = getattr(dst_attrs, "put", None)
    if target_backend == "zarr" and callable(put):
        put({**dict(dst_attrs), **normalized})
        return

    for k, v in normalized.items():
        dst_attrs[k] = v


def dataset_create_kwargs(
    src: Any,
    *,
    target_backend: str,
    zarr_format: Optional[int] = None,
    dst_parent: Any = None,
) -> dict:
    """Derive creation kwargs that carry a source's layout onto a new dataset.

    Chunking, compression and sharding are preserved where the target backend
    can express them; codecs that do not survive the crossing are dropped
    rather than forwarded into an error.
    """
    # Prefer the destination's own version over anything the caller guessed,
    # so a call site that forgets to pass one still behaves correctly.
    kw_target = zarr_format
    if dst_parent is not None:
        kw_target = zarr_format_of(dst_parent)
    kw: dict = {}
    chunks = getattr(src, "chunks", None)
    shards = getattr(src, "shards", None) if is_zarr_array(src) else None
    if chunks is not None and not (shards and target_backend == "hdf5"):
        # A shard's inner chunk is a unit of compression inside a file, a
        # kilobyte under anndata 0.13 on zarr 3.1: as the chunk of an HDF5
        # dataset it made 16,327 chunks where anndata's own h5ad has 512,
        # and a file twice the size (F033). HDF5 picks its own instead.
        kw["chunks"] = chunks
    if target_backend == "hdf5" and is_hdf5_dataset(src):
        if src.compression is not None:
            kw["compression"] = src.compression
            kw["compression_opts"] = src.compression_opts
        kw["shuffle"] = bool(src.shuffle)
        kw["fletcher32"] = bool(src.fletcher32)
        if src.scaleoffset is not None:
            kw["scaleoffset"] = src.scaleoffset
        fill = _carried_fill(src)
        if fill is not None:
            kw["fillvalue"] = fill
    if (
        target_backend == "hdf5"
        and is_zarr_array(src)
        and chunks is not None
        and tuple(getattr(src, "shape", ())) != ()
        and _zarr_is_compressed(src)
    ):
        # Zarr codecs have no HDF5 equivalent, but compression itself does.
        # Without this a compressed Zarr store came out of every command
        # uncompressed, several times its size. Text too, as anndata's
        # `write_h5ad(compression="gzip")` compresses it: HDF5 keeps each
        # value's 16-byte pointer into the file's heap in the chunks, and
        # left out, the pointers of 200,000 barcodes took 3.2 MB where
        # anndata's took 0.46 (F226).
        kw["compression"] = "gzip"
        kw["compression_opts"] = GZIP_LEVEL
    if target_backend == "zarr" and is_zarr_array(src):
        src_zarr_format = getattr(getattr(src, "metadata", None), "zarr_format", None)
        # Unknown means "carry nothing version-specific": guessing 3 once
        # forwarded sharding into v2 arrays, which reject it outright.
        target_format = kw_target
        # Only when both versions are known and equal can codecs travel.
        same_version = (
            target_format is not None and src_zarr_format == target_format
        )

        # Codecs only travel between stores of the same Zarr version: v2 holds
        # numcodecs objects, v3 holds its own codec classes, and neither
        # accepts the other's. Across versions the target's default is used
        # rather than a translation that fails at creation time.
        if same_version:
            # `compressors` on both versions: v2's own `compressor` is
            # deprecated, and an error reading it once meant zarr's default
            # Blosc. None, or an empty tuple, is "uncompressed", and is
            # passed on as such -- left out, it too would mean Blosc.
            compressors = tuple(src.compressors or ())
            if src_zarr_format == 3:
                kw["compressors"] = compressors
            else:
                kw["compressors"] = compressors[0] if compressors else None

            filters = src.filters
            # A v2 string array carries VLenUTF8 in `filters`; the v3 string
            # dtype encodes variable length itself and rejects it.
            if filters and not _is_string_src(src):
                kw["filters"] = filters

        if shards is not None and target_format == 3:
            kw["shards"] = shards
        elif shards is not None and target_format == 2:
            # v2 has no shards: the shard itself is the chunk, as F033 asks,
            # rather than thousands of inner-chunk files. Cut along rows to
            # a write unit, as a shard would be (`fit_chunks`).
            kw["chunks"] = cut_unit(
                {"chunks": tuple(shards)}, tuple(shards),
                int(src.dtype.itemsize) or VLEN_ELEMENT_BYTES, WRITE_UNIT_BYTES,
            )["chunks"]

        fill_value = src.fill_value
        # A record's fill is a value of its fields, which change type when
        # text is respelt for the target.
        if (
            fill_value is not None
            and not _is_string_src(src)
            and src.dtype.names is None
        ):
            kw["fill_value"] = fill_value
    return kw


def _carried_fill(src: Any) -> Any:
    """An HDF5 dataset's fill value, when a copy should keep it.

    Only a number other than zero, HDF5's own default, is worth carrying:
    every copy writes every value, so the fill is only what the dataset
    reports. A record's fill holds a value for each field, and when a field
    is text h5py crashes the process creating a dataset with it.
    """
    dtype = src.dtype
    if dtype.names is not None or dtype.kind not in "biufc":
        return None
    fill = src.fillvalue
    if fill is None or not np.any(np.asarray(fill) != 0):
        return None
    return fill


def _fill_as(fill: Any, dtype: Any) -> Any:
    """`fill` converted to `dtype`, or None when it does not survive that.

    A fill carried over from a source of another dtype -- recast to bool of
    a float matrix -- is refused by h5py unless converted, and one that the
    conversion would change (NaN for an integer) is better left to HDF5's
    default than replaced by an arbitrary value.
    """
    if dtype is None:
        return fill
    try:
        target = np.dtype(dtype)
    except TypeError:
        return None
    value = np.asarray(fill)
    if value.dtype == target:
        return fill
    if target.names is not None or target.kind not in "biufc":
        return None
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        converted = value.astype(target)
        if not np.array_equal(converted.astype(value.dtype), value, equal_nan=True):
            return None
    return converted[()]


def fit_fill(kw: dict, dtype: Any) -> dict:
    """Creation kwargs `kw` with the fill value made fit for `dtype`
    (`_fill_as`), for a caller creating the HDF5 dataset itself."""
    if "fillvalue" not in kw:
        return kw
    kw = dict(kw)
    fill = _fill_as(kw.pop("fillvalue"), dtype)
    if fill is not None:
        kw["fillvalue"] = fill
    return kw


def _create_string_dataset(
    parent: Any,
    name: str,
    data: Any,
    **kwargs: Any,
) -> Any:
    """Create a spec-compliant variable-length UTF-8 array from `data`.

    Text needs a different spelling on each backend and neither accepts the
    other's: Zarr rejects the `object` dtype an h5py vlen dataset reports, and
    h5py rejects Zarr's `<U` dtype. Both are routed to variable-length UTF-8
    here, which is what `string-array` requires.
    """
    from adata.elements.strings import as_str_array, string_dtype_for

    values = as_str_array(data)

    if is_zarr_group(parent):
        kwargs.pop("compressor", None)
        kwargs.pop("filters", None)
        arr = parent.create_array(
            name,
            shape=values.shape,
            dtype=string_dtype_for("zarr"),
            **kwargs,
        )
        if values.shape == ():
            arr[()] = values.item()
        else:
            arr[...] = values
        return arr

    return parent.create_dataset(
        name, data=values, dtype=string_dtype_for("hdf5"), **kwargs
    )


def create_dataset(
    parent: Any,
    name: str,
    *,
    data: Any = None,
    shape: Optional[Sequence[int]] = None,
    dtype: Any = None,
    **kwargs: Any,
) -> Any:
    """Create an array under `parent`, backend-agnostically.

    String data is always written as variable-length UTF-8 regardless of how
    it arrived, so callers can hand over bytes, `<U`, `object` or StringDType
    without knowing what the destination backend needs.
    """
    from adata.elements.strings import is_string_dtype

    if data is not None and dtype is None:
        probe = data if hasattr(data, "dtype") else np.asarray(data)
        if is_string_dtype(getattr(probe, "dtype", None)):
            return _create_string_dataset(parent, name, probe, **kwargs)
    elif data is None and dtype is not None and is_string_dtype(dtype):
        from adata.elements.strings import string_dtype_for

        backend = "zarr" if is_zarr_group(parent) else "hdf5"
        dtype = string_dtype_for(backend)
        if is_zarr_group(parent):
            kwargs.pop("compressor", None)
            kwargs.pop("filters", None)

    if "fillvalue" in kwargs and not is_zarr_group(parent):
        target = dtype if dtype is not None else getattr(data, "dtype", None)
        if target is None and data is not None:
            target = np.asarray(data).dtype
        kwargs = fit_fill(kwargs, target)

    if is_zarr_group(parent):
        zarr_format = getattr(getattr(parent, "metadata", None), "zarr_format", None)
        if zarr_format == 3:
            kwargs = dict(kwargs)
            kwargs.pop("compressor", None)
        elif (
            zarr_format == 2 and "compressors" in kwargs and "compressor" not in kwargs
        ):
            kwargs = dict(kwargs)
            compressors = kwargs.pop("compressors")
            if isinstance(compressors, (list, tuple)) and len(compressors) == 1:
                kwargs["compressor"] = compressors[0]
            elif not isinstance(compressors, (list, tuple)):
                # A single codec, or None for no compression at all. Dropping
                # None, as a list of several is, would bring back the default.
                kwargs["compressors"] = compressors
        if data is not None:
            return parent.create_array(name, data=data, **kwargs)
        return parent.create_array(name, shape=shape, dtype=dtype, **kwargs)
    if data is not None:
        return parent.create_dataset(name, data=data, **kwargs)
    return parent.create_dataset(name, shape=shape, dtype=dtype, **kwargs)


#: gzip level for an HDF5 copy of a compressed Zarr array: h5py's default,
#: and what Cell Ranger and most other HDF5 writers use.
GZIP_LEVEL = 4


def _zarr_is_compressed(src: Any) -> bool:
    """Does this Zarr array carry a compressor? (`compressors` covers v2 too.)"""
    return bool(src.compressors)


#: The most one output holds to write a whole unit -- a shard, or a chunk
#: that a write of part of would decode and encode again -- at once
#: (`RowWriter`), a sparse matrix's `data` and `indices` together. A unit
#: whose rows across the array's width come to more is cut along its rows
#: when the output is created (`fit_chunks`): anndata 0.13 aims at 1 GB
#: shards, which a writer filling them from blocks of --chunk rows would
#: otherwise hold, or rewrite once a block. While zarr encodes a unit it
#: holds about four times as much again, so 8 MiB costs about 40 MB at most
#: (64 MiB cost about 300 MB).
WRITE_UNIT_BYTES = 8 * 1024 * 1024

#: The most one pass writing several outputs at once (`split`) holds to
#: write whole units, across all of them: each output's units are cut to a
#: share of it (`write_share`).
WRITE_BUFFER_BYTES = 128 * 1024 * 1024


def write_share(outputs: int) -> int:
    """Bytes each of `outputs` written in one pass may hold for a unit."""
    return max(1, min(WRITE_UNIT_BYTES, WRITE_BUFFER_BYTES // max(1, outputs)))


def _prod(values: Sequence[int]) -> int:
    total = 1
    for v in values:
        total *= max(1, int(v))
    return total


def cut_unit(kw: dict, shape: Sequence[int], itemsize: int, budget: int) -> dict:
    """`kw` with its write unit -- the shard, or else the chunk -- cut along
    its rows so that the unit's rows across `shape`'s width fit `budget`.

    A shard keeps a whole number of its inner chunks, and its inner chunk is
    cut too only when one inner chunk's rows are already over the budget.
    """
    chunks = kw.get("chunks")
    if not isinstance(chunks, (tuple, list)) or not chunks:
        return kw
    shards = kw.get("shards")
    shards = list(shards) if isinstance(shards, (tuple, list)) and shards else None
    chunks = list(chunks)
    row = max(1, int(itemsize)) * _prod(shape[1:])
    unit = shards[0] if shards else chunks[0]
    if unit * row <= budget:
        return kw
    limit = max(1, budget // row)
    if shards and chunks[0] <= limit:
        shards[0] = (limit // chunks[0]) * chunks[0]
    elif shards:
        chunks[0] = shards[0] = limit
    else:
        chunks[0] = limit
    kw = dict(kw)
    kw["chunks"] = tuple(chunks)
    if shards:
        kw["shards"] = tuple(shards)
    return kw


def backend_chunks(parent: Any, kw: dict, shape: Sequence[int], dtype: Any) -> dict:
    """`kw` with the chunks a Zarr array would take by default made explicit,
    where nothing gave it any (a contiguous h5ad source), so `fit_chunks`
    can cut them. zarr's own choice for a wide matrix can span thousands of
    rows across every column, more than a writer may hold to write it whole.
    zarr is asked on an array of the same shape in memory."""
    if not is_zarr_group(parent) or kw.get("chunks") or not shape or 0 in tuple(shape):
        return kw
    try:
        from zarr.storage import MemoryStore

        probe = zarr.create_array(
            store=MemoryStore(), shape=tuple(int(n) for n in shape), dtype=np.dtype(dtype),
            zarr_format=zarr_format_of(parent) or 3,
        )
        return {**kw, "chunks": tuple(int(c) for c in probe.chunks)}
    except Exception:  # pragma: no cover - a dtype zarr cannot probe
        return kw


def fit_chunks(
    kw: dict,
    shape: Sequence[int],
    *,
    backend: str,
    itemsize: Optional[int] = None,
    unit_bytes: Optional[int] = None,
) -> dict:
    """Make a forwarded chunk shape legal for a dataset of `shape`.

    h5py rejects a chunk larger than the dataset, so a chunked source copied
    or subset below its own chunk size would otherwise fail outright. A
    zero-length dimension cannot be fitted at all; HDF5 is then left to pick
    its own chunking, which it does whenever compression asks for one. Zarr
    accepts a chunk larger than its array, so there it only has to shrink.

    A Zarr shard is kept, clamped to the array as its chunk is, in whole
    chunks. Dropping it once a chunk was clamped left anndata 0.13's 1 KB
    inner chunks as the output's chunks, a file each: 4,083 files for one
    array of 4M nonzeros, where the source has 3 (F033). A shard larger
    than the whole output is no use either: a writer has to hold all of it.

    Given the dtype's `itemsize`, a write unit (the shard, or the chunk)
    whose rows across the array come to more than `unit_bytes` -- by default
    `WRITE_UNIT_BYTES` -- is cut along its rows (`_cut_rows`), for an output
    written a block at a time through `RowWriter`.
    """
    chunks = kw.get("chunks")
    if not isinstance(chunks, (tuple, list)) or not chunks:
        return kw

    original = tuple(int(c) for c in chunks)
    dims = [int(n) for n in shape]
    if backend == "hdf5" and any(n == 0 for n in dims[: len(original)]):
        kw = dict(kw)
        kw.pop("chunks")
        kw.pop("shards", None)
        return kw

    clamped = tuple(
        min(c, dims[i]) if i < len(dims) and dims[i] > 0 else c
        for i, c in enumerate(original)
    )
    shards = kw.get("shards")
    fitted_shards = None
    if isinstance(shards, (tuple, list)) and shards:
        fitted = []
        for i, (s, c) in enumerate(zip(shards, clamped)):
            s = int(s)
            if i < len(dims) and dims[i] > 0:
                s = min(s, -(-dims[i] // c) * c)
            fitted.append(max(c, (s // c) * c))
        fitted_shards = tuple(fitted)

    if clamped != original or (fitted_shards is not None and fitted_shards != tuple(shards)):
        kw = dict(kw)
        kw["chunks"] = clamped
        if fitted_shards is not None:
            kw["shards"] = fitted_shards
    if itemsize is not None:
        kw = cut_unit(
            kw, shape, itemsize, WRITE_UNIT_BYTES if unit_bytes is None else unit_bytes
        )
    return kw


#: What `--compression` accepts, per target backend. lzf is HDF5-only (and
#: unreadable outside h5py); zstd and blosc have no HDF5 filter in h5py.
COMPRESSIONS = {
    "hdf5": ("none", "gzip", "lzf"),
    "zarr": ("none", "gzip", "zstd", "blosc"),
}


def _zarr_compressors(choice: str, zarr_format: Optional[int]) -> Any:
    """The `compressors` argument that gives a Zarr array `choice`."""
    if choice == "none":
        return None
    if zarr_format == 2:
        import numcodecs

        return {
            "gzip": lambda: numcodecs.GZip(level=GZIP_LEVEL),
            "zstd": lambda: numcodecs.Zstd(level=3),
            "blosc": lambda: numcodecs.Blosc(cname="lz4", clevel=5),
        }[choice]()
    from zarr.codecs import BloscCodec, GzipCodec, ZstdCodec

    return [
        {
            "gzip": lambda: GzipCodec(level=GZIP_LEVEL),
            "zstd": lambda: ZstdCodec(level=3),
            "blosc": lambda: BloscCodec(cname="lz4", clevel=5, shuffle="shuffle"),
        }[choice]()
    ]


def with_compression(
    kw: dict,
    choice: str,
    *,
    shape: Sequence[int],
    dtype: Any,
    backend: str,
    zarr_format: Optional[int] = None,
) -> dict:
    """Replace the compression in creation kwargs `kw` with `choice`.

    An HDF5 scalar is left uncompressed whatever is asked: it cannot be
    chunked at all. Text is compressed as anndata's `write_h5ad` compresses
    it: HDF5 compresses the pointer each variable-length value keeps into
    the file's heap, 16 bytes a value, and not the heap itself. Left out,
    `--compression gzip` kept the pointers of 200,000 barcodes at 3.2 MB,
    where anndata's gzip takes 0.46 (F226). `dtype` is the dataset's, which
    no choice now depends on.
    """
    if choice not in COMPRESSIONS[backend]:
        raise ValueError(
            f"Compression {choice!r} is not available for "
            f"{'h5ad' if backend == 'hdf5' else 'zarr'}; use one of: "
            f"{', '.join(COMPRESSIONS[backend])}."
        )
    kw = dict(kw)
    for key in ("compression", "compression_opts", "compressor", "compressors"):
        kw.pop(key, None)
    if backend == "zarr":
        kw["compressors"] = _zarr_compressors(choice, zarr_format)
        return kw

    if choice == "none" or tuple(shape) == ():
        return kw
    kw["compression"] = choice
    if choice == "gzip":
        kw["compression_opts"] = GZIP_LEVEL
    return kw


def _is_null(src: Any) -> bool:
    """Is `src` anndata's null: tagged `null`, an empty dataspace on HDF5 and
    a 0-d bool on Zarr? An empty dataspace without the tag is not one."""
    return spec.encoding_type(src) == spec.NULL


def _is_string_src(src: Any) -> bool:
    from adata.elements.strings import is_string_dtype

    return is_string_dtype(getattr(src, "dtype", None))


#: Byte budget for a single read when streaming a dataset.
#:
#: Using a source's chunk height as the read size means inheriting whatever
#: the writer chose, and a store chunked `(1, n_cols)` is then copied one row
#: per read. On a local disk that is merely wasteful; on a network filesystem
#: (Lustre, NFS) every read is a round-trip costing milliseconds, so a
#: million-row copy spends nearly all of its time waiting. 32 MiB sits
#: comfortably above a typical 1 MiB Lustre stripe while bounding peak memory.
TARGET_READ_BYTES = 32 * 1024 * 1024
SPARSE_READ_BYTES = TARGET_READ_BYTES


def entry_read_size(entries: int, *, entry_bytes: int, minimum_bytes: Optional[int] = None) -> int:
    """A sparse input read's entry count, with a byte-aware filesystem floor.

    `entries` is the command's requested block, never reduced here.
    `entry_bytes` is what an entry holds at the peak of the reads: every
    array still held, plus both copies of one being converted
    (`widened_bytes`). This sizes source reads only: sorting buckets and
    their workspace retain their own limits, even when reads are made larger.
    """
    floor = SPARSE_READ_BYTES if minimum_bytes is None else minimum_bytes
    return max(1, int(entries), int(floor) // max(1, int(entry_bytes)))


def widened_bytes(source: Any, target: Any) -> int:
    """Bytes an element holds while an array read as `source` becomes `target`.

    Both copies are live until the conversion ends: int32 indices read and
    widened to int64 hold 12 bytes an entry, not 8, which made a read sized
    for 8 peak at 1.5 times its floor. One copy when the dtypes match, since
    `np.asarray(..., dtype=)` and `astype(copy=False)` then make none.
    """
    source, target = np.dtype(source), np.dtype(target)
    return target.itemsize if source == target else source.itemsize + target.itemsize


#: Fallback width of a variable-length string element, used only when the
#: real width cannot be sampled. h5py reports `itemsize` 8 for vlen strings
#: because the value is a pointer, which would overestimate the row count by
#: an order of magnitude. Real cell and gene names sit well under this.
VLEN_ELEMENT_BYTES = 64

#: Elements read when sampling a variable-length array's real element width.
#: One small read, against a copy that is about to stream the whole array.
VLEN_SAMPLE_ROWS = 256


def _is_vlen(dtype: Any) -> bool:
    """Does this dtype hide its real element width behind a pointer?

    'O' is how h5py spells vlen str, 'T' is numpy StringDType as reported by
    zarr-python 3. Neither `itemsize` reflects the bytes actually stored.
    """
    itemsize = int(getattr(dtype, "itemsize", 0) or 0)
    return itemsize <= 0 or getattr(dtype, "kind", None) in ("O", "T")


def _sample_element_bytes(src: Any, n_rows: int) -> int:
    """Mean stored width of a variable-length element, by reading a few.

    An assumed width is not a bound. Estimating 64 bytes and reading
    `TARGET_READ_BYTES // 64` elements means the read is 32 MiB only if the
    guess holds: at 4 KiB elements it is 2 GiB, and for an array shorter than
    the computed step the whole thing is read at once. Measured before this:
    copying 200,000 strings of 4 KiB peaked at 827 MB against a stated 32 MiB
    budget.

    One small read fixes that, and it is negligible beside the copy it is
    about to size -- `uns` can hold arbitrary text, so the width is not
    something this layer can assume.
    """
    try:
        sample = np.asarray(src[: min(VLEN_SAMPLE_ROWS, max(1, n_rows))])
    except Exception:  # pragma: no cover - unreadable source
        return VLEN_ELEMENT_BYTES

    total = 0
    count = 0
    for value in sample.reshape(-1)[:VLEN_SAMPLE_ROWS]:
        try:
            total += len(value)
        except TypeError:  # pragma: no cover - non-sized element
            total += VLEN_ELEMENT_BYTES
        count += 1

    if not count:
        return VLEN_ELEMENT_BYTES
    # The floor keeps a column of empty strings from producing an unbounded
    # step; the object header dominates at that size anyway.
    return max(VLEN_ELEMENT_BYTES, total // count)


def _row_bytes(
    shape: Sequence[int], dtype: Any, element_bytes: int = VLEN_ELEMENT_BYTES
) -> int:
    """In-memory size of one row along the first axis.

    `element_bytes` is the measured width for a variable-length dtype; the
    default is the fallback for callers that have no sample to offer.
    """
    width = 1
    for dim in shape[1:]:
        width *= max(1, int(dim))

    itemsize = int(getattr(dtype, "itemsize", 0) or 0)
    if _is_vlen(dtype):
        itemsize = element_bytes

    return max(1, width * itemsize)


def _chunk_step(
    shape: Sequence[int],
    chunks: Optional[Sequence[int]],
    dtype: Any,
    element_bytes: int = VLEN_ELEMENT_BYTES,
) -> int:
    """Rows to copy per read, sized for the filesystem rather than the source.

    The step is grown to `TARGET_READ_BYTES`, then rounded down to a whole
    number of source chunks: reading part of a chunk still costs decompressing
    all of it, so a step that splits one wastes the remainder.
    """
    if not shape:
        return 1

    n_rows = int(shape[0])
    if n_rows <= 0:
        return 1

    chunk_rows = 0
    if chunks is not None and len(chunks) > 0 and chunks[0]:
        chunk_rows = max(1, int(chunks[0]))

    step = max(1, TARGET_READ_BYTES // _row_bytes(shape, dtype, element_bytes))
    if chunk_rows:
        # Never go below a single chunk: a partial read still decompresses the
        # whole thing, so a smaller step costs the same I/O for less data. That
        # makes TARGET_READ_BYTES a target rather than a cap -- a source whose
        # own chunk already exceeds the budget (say 1000 x 1e6 float32, chunked
        # whole) reads that chunk regardless. This matches the previous
        # behaviour, which used the chunk height verbatim.
        step = max(chunk_rows, (step // chunk_rows) * chunk_rows)

    return min(step, n_rows)


def decode_chunks(array: Any) -> Optional[tuple]:
    """The unit a read of `array` decodes whole: its chunk, the inner chunk
    of a sharded Zarr array, or None for a contiguous one."""
    chunks = getattr(array, "chunks", None)
    return tuple(int(c) for c in chunks) if chunks else None


def read_blocks(
    shape: Sequence[int],
    chunks: Optional[Sequence[int]],
    itemsize: int,
    *,
    rows: int,
    budget: int,
) -> tuple:
    """How to read an array in whole chunks: `(band, width)`.

    `band` is the rows per read, `rows` rounded to whole chunk heights, and
    as many of them as `budget` bytes allow when `rows` is more. A read of
    part of a chunk decodes all of it, so blocks of --chunk rows decoded a
    chunk 50,000 rows tall fifty times at --chunk 1024 (F061). `width` is
    None to read whole rows; when one chunk height across every column is
    over `budget` -- chunks of (n_obs, 8), or zarr's own guess for a wide
    matrix -- it is the columns per read, a whole number of chunks, and a
    band is one chunk height (F081). A single chunk over `budget` is read
    whole: reading it in parts would decode it once a part.
    """
    if not shape:
        return 1, None
    n_rows = max(1, int(shape[0]))
    height = int(chunks[0]) if chunks else 1
    row = max(1, int(itemsize)) * _prod(shape[1:])
    band = -(-max(1, int(rows)) // height) * height
    if band * row > budget:
        band = max(height, (budget // row) // height * height)
    band = min(band, -(-n_rows // height) * height)
    if height * row <= budget or len(shape) < 2 or not chunks or len(chunks) < 2:
        return band, None
    across = int(chunks[1])
    column = height * max(1, int(itemsize)) * _prod(shape[2:])
    width = max(across, (budget // column) // across * across)
    return height, (None if width >= int(shape[1]) else width)


def tile_shards(
    chunks: Sequence[int], shards: Sequence[int], width: int, *, rows: bool = True
) -> tuple:
    """A shard written whole by tiles of one chunk height and `width`
    columns (`read_blocks`): one chunk tall (unless `rows` is False, for a
    writer that buffers its rows), and a whole number of chunks that divides
    the tile's width. A taller or wider shard was rewritten once for each
    tile that wrote part of it."""
    shards = [int(s) for s in shards]
    if rows:
        shards[0] = int(chunks[0])
    across = min(shards[1], width)
    if width % across:
        across = int(chunks[1])
    shards[1] = across
    return tuple(shards)


def row_bands(array: Any, rows: int) -> Iterator[tuple]:
    """`[start, end)` row ranges for reading `array` whole rows at a time:
    `rows` rounded to whole chunk heights of it, within the larger of `rows`
    rows and `TARGET_READ_BYTES` (`read_blocks`). Where a chunk height
    across the array is over that, `rows` as they are, as before: a reader
    of whole rows cannot take tiles.

    Blocks of --chunk rows split a chunk taller than --chunk across reads,
    each decoding all of it: concat and recast decoded a gzip matrix in
    chunks of (n_obs, 8) 15 times over, `export array` 11 (F061)."""
    shape = tuple(array.shape)
    if not shape:
        return
    rows = max(1, int(rows))
    dtype = getattr(array, "dtype", None)
    itemsize = VLEN_ELEMENT_BYTES if _is_vlen(dtype) else int(dtype.itemsize)
    band, width = read_blocks(
        shape, decode_chunks(array), itemsize, rows=rows,
        budget=max(rows * itemsize * _prod(shape[1:]), TARGET_READ_BYTES),
    )
    step = rows if width is not None else band
    for start in range(0, int(shape[0]), step):
        yield start, min(start + step, int(shape[0]))


def write_unit_rows(ds: Any) -> int:
    """Rows a write to `ds` should cover, in multiples of, for each unit it
    stores -- a Zarr shard, or a chunk -- to be encoded once.

    A sharded Zarr array rewrites a whole shard for a write of any part of
    it, and Zarr keeps no cache, so a write of part of a chunk decodes and
    encodes the chunk again. HDF5's chunk cache can hold a part-written chunk
    for the next write, but only while every chunk across the array fits
    in it, and not at all in a store opened without one. A contiguous
    dataset, or a scalar, has no unit.
    """
    shape = getattr(ds, "shape", None)
    if not shape:
        return 1
    if is_zarr_array(ds):
        shards = getattr(ds, "shards", None)
        if shards:
            return int(shards[0])
    chunks = getattr(ds, "chunks", None)
    return int(chunks[0]) if chunks else 1


class RowWriter:
    """Write the rows of `ds` in order, each unit of it once.

    Rows are buffered until they reach the end of a unit (`write_unit_rows`)
    and written in whole units, so a writer filling an output a block of
    --chunk rows at a time no longer rewrites a shard -- 1 GB, by anndata
    0.13's default -- once a block (F031, F036), nor decodes and encodes a
    chunk once a block of `split`'s many outputs (F060).

    It holds one unit's rows, in a buffer filled in place, plus the block it
    is given; whole units within a block are written from the block itself.
    `fit_chunks` cuts a unit to fit its budget when the output is created.
    Gathering a list of blocks and joining them, as it first did, held the
    unit twice over at each write, and zarr holds the shard it encodes on
    top of that: a 64 MiB unit cost about 300 MB.

    `grow` extends a 1-D array of unknown length (a sparse matrix's `data`
    or `indices`) as it goes. `cols`, a `(start, stop)`, writes only those
    columns, for a writer given a band of columns at a time. A unit whose
    rows (in those columns) come to more than `budget` -- one the backend
    chose, where `fit_chunks` cut none -- is not held: rows are written as
    they come, as they were before. Call `flush` after the last rows: what
    is still buffered is written then, and nothing before. A writer that
    starts part way into a unit (`start`) writes up to the next boundary
    first, so its later units are the store's own.
    """

    def __init__(
        self, ds: Any, *, grow: bool = False, start: int = 0,
        cols: Optional[tuple] = None, budget: Optional[int] = None,
    ) -> None:
        self.ds = ds
        self.grow = grow
        self._deflate = deflate.plan_for(ds)
        self.cols = None if cols is None else slice(int(cols[0]), int(cols[1]))
        self.unit = max(1, write_unit_rows(ds))
        shape = tuple(ds.shape)
        width = (int(cols[1]) - int(cols[0])) if cols is not None else (
            shape[1] if len(shape) > 1 else 1
        )
        row = (int(getattr(ds.dtype, "itemsize", 0) or VLEN_ELEMENT_BYTES)
               * max(1, width) * _prod(shape[2:]))
        if self.unit * row > (WRITE_UNIT_BYTES if budget is None else budget):
            self.unit = 1
        self.written = int(start)
        self.buffer: Optional[np.ndarray] = None
        self.filled = 0

    @property
    def dtype(self) -> Any:
        return self.ds.dtype

    @property
    def rows(self) -> int:
        """Rows given so far, written or not."""
        return self.written + self.filled

    def write(self, values: Any) -> None:
        values = np.asarray(values)
        if not values.shape or values.shape[0] == 0:
            return
        if self.unit == 1:
            self._put(values)
            return
        at = 0
        lead = self.written % self.unit
        if self.filled or lead:
            # Complete the unit already begun, up to the store's next unit
            # boundary: a writer started part way into a unit (a later
            # input of `concat`) writes a short first unit, so that every
            # later one is whole. Counted from its start instead, none
            # was, and every write fell back to rewriting parts of two.
            room = self.unit - lead
            at = self._buffer(values[: room - self.filled])
            if self.filled == room:
                self._put(self.buffer[: room])
                self.filled = 0
        whole = (values.shape[0] - at) // self.unit * self.unit
        if whole:
            # Whole units in the block go from the block itself.
            self._put(values[at : at + whole])
            at += whole
        if at < values.shape[0]:
            self._buffer(values[at:])

    def flush(self) -> None:
        if self.filled:
            self._put(self.buffer[: self.filled])
            self.filled = 0
        self.buffer = None

    def _buffer(self, values: np.ndarray) -> int:
        """Copy `values` into the unit's buffer; how many rows that took."""
        buffer = self.buffer
        if buffer is None or buffer.shape[1:] != values.shape[1:]:
            buffer = np.empty((self.unit,) + values.shape[1:], dtype=values.dtype)
        elif buffer.dtype != values.dtype:
            # Text read a block at a time can come wider in a later block.
            buffer = buffer.astype(np.result_type(buffer.dtype, values.dtype))
        self.buffer = buffer
        n = values.shape[0]
        buffer[self.filled : self.filled + n] = values
        self.filled += n
        return n

    def _put(self, values: np.ndarray) -> None:
        end = self.written + values.shape[0]
        if self.grow and self.ds.shape[0] < end:
            self.ds.resize((end,) + tuple(self.ds.shape[1:]))
        origin = (self.written,) + ((self.cols.start if self.cols is not None else 0,) if values.ndim == 2 else ())
        if self._deflate is not None and self._deflate.write(self.ds, origin, values):
            self.written = end
            return
        if values.ndim == 1:
            self.ds[self.written:end] = values
        elif self.cols is not None:
            self.ds[self.written:end, self.cols, ...] = values
        else:
            self.ds[self.written:end, ...] = values
        self.written = end


def copy_dataset(
    src: Any, dst_group: Any, name: str, *, compression: Optional[str] = None,
    skip_attrs: Sequence[str] = (),
) -> Any:
    """Copy a dataset into `dst_group`, streaming it in chunks.

    The destination dtype is resolved for the target backend rather than
    reused: an h5py variable-length string dataset reports `object`, which Zarr
    refuses to create, so copying one verbatim fails on every real store.

    `compression` replaces whatever compression the copy would otherwise
    carry (one of `COMPRESSIONS` for the target backend).
    """
    from adata.elements.strings import target_dtype

    target_backend = "zarr" if is_zarr_group(dst_group) else "hdf5"
    refuse_outside_data(src)
    if _is_null(src):
        # anndata writes an absent element, `raw` most often, as a null: an
        # empty dataspace on HDF5 and a 0-d bool on Zarr. Neither can be read
        # and written back as a value -- `h5py.Empty` has none -- so it is
        # written afresh in the target's own spelling.
        from adata.elements.write import write_null

        ds = write_null(dst_group, name)
        copy_attrs(src.attrs, ds.attrs, target_backend=target_backend)
        return ds
    if is_hdf5_dataset(src) and src.shape is None:
        return _copy_empty(src, dst_group, name, target_backend)
    if is_hdf5_dataset(src):
        _refuse_unportable(src, target_backend)
    if src.dtype.names is not None:
        return _copy_records(
            src, dst_group, name, compression=compression, skip_attrs=skip_attrs
        )

    shape = tuple(src.shape)
    zformat = zarr_format_of(dst_group)
    element_bytes = (
        _sample_element_bytes(src, shape[0]) if shape and _is_vlen(src.dtype)
        else VLEN_ELEMENT_BYTES
    )
    itemsize = element_bytes if _is_vlen(src.dtype) else int(src.dtype.itemsize)
    chunks = decode_chunks(src)
    band, width = (
        read_blocks(
            shape, chunks, itemsize,
            rows=_chunk_step(shape, chunks, src.dtype, element_bytes),
            budget=TARGET_READ_BYTES,
        )
        if shape else (1, None)
    )
    kw = dataset_create_kwargs(src, target_backend=target_backend, zarr_format=zformat)
    if compression is not None:
        kw = with_compression(
            kw, compression, shape=shape, dtype=src.dtype,
            backend=target_backend, zarr_format=zformat,
        )
    if not _is_vlen(src.dtype):
        kw = backend_chunks(dst_group, kw, shape, src.dtype)
    # Tiles are written where they belong, whole chunks at a time, so only
    # whole rows need a unit cut to what `RowWriter` may hold.
    kw = fit_chunks(
        kw, shape, backend=target_backend, itemsize=None if width is not None else itemsize
    )
    if width is not None and kw.get("shards"):
        kw["shards"] = tile_shards(kw["chunks"], kw["shards"], width)
    ds = create_dataset(
        dst_group,
        name,
        shape=shape,
        dtype=target_dtype(src.dtype, target_backend, zformat),
        **kw,
    )
    attrs = src.attrs if not skip_attrs else {
        k: v for k, v in src.attrs.items() if k not in skip_attrs
    }
    copy_attrs(attrs, ds.attrs, target_backend=target_backend)

    if shape == ():
        ds[()] = src[()]
        return ds

    if width is not None:
        # One chunk height across every column is over the budget: whole
        # chunks a band of columns at a time, written where they belong.
        # Read whole rows, a column-chunked (n_obs, 8) array was read in
        # one piece, the whole matrix (F081).
        for start in range(0, shape[0], band):
            end = min(start + band, shape[0])
            for left in range(0, shape[1], width):
                right = min(left + width, shape[1])
                ds[start:end, left:right, ...] = src[start:end, left:right, ...]
        return ds

    writer = RowWriter(ds)
    for start in range(0, shape[0], band):
        end = min(start + band, shape[0])
        writer.write(src[start:end] if len(shape) == 1 else src[start:end, ...])
    writer.flush()
    return ds


def _copy_empty(src: Any, dst_group: Any, name: str, target_backend: str) -> Any:
    """An HDF5 empty dataspace that is not tagged `null`.

    anndata never writes one; other HDF5 writers leave them. Tagging it
    `null` on the way, as once happened, made a store anndata 0.8 to 0.11
    read into one they refuse. HDF5 copies it as it is; Zarr has no empty
    dataspace, and any value written in its place would be invented, so it
    is left out, and said so.
    """
    if target_backend == "hdf5":
        ds = dst_group.create_dataset(name, data=h5py.Empty(src.dtype))
        copy_attrs(src.attrs, ds.attrs, target_backend=target_backend)
        return ds
    warnings.warn(
        f"Not copied: {src.name}, an HDF5 empty dataspace with no encoding, "
        "which Zarr cannot hold.",
        UserWarning,
        stacklevel=3,
    )
    return None


def _refuse_unportable(src: Any, target_backend: str) -> None:
    """Refuse an HDF5 dataset a copy element by element cannot take, before
    anything is written.

    Its dtype is an `object` to numpy, which this layer once took for text:
    variable-length numbers came out as the strings '[1 2 3]'. References
    name objects by their address in this file, which means nothing in
    another; HDF5's own copy of a whole element (`copy_tree`) repoints those
    that stay inside it, and that is the only way one is copied. Zarr holds
    neither; a record's fields are checked one by one.
    """
    dtype = src.dtype
    fields = [dtype.fields[f][0] for f in dtype.names] if dtype.names else [dtype]
    for sub in fields:
        # In a subarray or a variable-length sequence as much as bare.
        if holds_references(sub):
            raise ValueError(
                f"{src.name} holds HDF5 object references, which cannot be "
                "copied out of its file on their own."
            )
        base = h5py.check_vlen_dtype(sub)
        if target_backend == "zarr" and base is not None and base not in (str, bytes):
            raise ValueError(
                f"{src.name} holds variable-length sequences of {np.dtype(base)}, "
                "which Zarr cannot store."
            )


def _copy_records(
    src: Any, dst_group: Any, name: str, *, compression: Optional[str] = None,
    skip_attrs: Sequence[str] = (),
) -> Any:
    """A record array (`rec-array`, scanpy's `rank_genes_groups`), field by
    field.

    Each backend spells a text field its own way and refuses the other's:
    h5py variable-length str (an `object` to numpy, which Zarr calls
    ambiguous), Zarr fixed-width `<U` (which h5py has no conversion for).
    Text fields are respelt as anndata writes them, and the rest kept.
    """
    from adata.elements.strings import as_records, record_dtype

    target_backend = "zarr" if is_zarr_group(dst_group) else "hdf5"
    zformat = zarr_format_of(dst_group)
    shape = tuple(src.shape)
    # Rows per read: a text field's real width hides behind a pointer.
    row = sum(
        VLEN_ELEMENT_BYTES if sub.hasobject else sub.itemsize
        for sub, *_ in src.dtype.fields.values()
    )
    step = _chunk_step(shape, getattr(src, "chunks", None), np.dtype(f"V{max(1, row)}"))
    blocks = [(0, 0)] if shape == () else [
        (start, min(start + step, shape[0])) for start in range(0, shape[0], step)
    ]

    def read(block: tuple) -> np.ndarray:
        return np.asarray(src[()] if shape == () else src[block[0]:block[1]])

    widths: dict = {}
    if target_backend == "zarr":
        # A fixed width has to be known before the array exists: one pass
        # to measure the variable-length fields, a second to copy.
        from adata.elements.strings import text_field_widths

        for block in blocks:
            for field, width in text_field_widths(read(block)).items():
                widths[field] = max(width, widths.get(field, 1))
    dtype = record_dtype(src.dtype, target_backend, widths)

    kw = dataset_create_kwargs(src, target_backend=target_backend, zarr_format=zformat)
    if compression is not None:
        kw = with_compression(
            kw, compression, shape=shape, dtype=dtype,
            backend=target_backend, zarr_format=zformat,
        )
    with warnings.catch_warnings():
        # zarr notes, on every write, that Zarr v3 has no specification for a
        # record dtype yet. anndata writes rec-arrays to v3 just the same.
        warnings.filterwarnings("ignore", message=".*does not have a Zarr V3 specification")
        ds = create_dataset(
            dst_group, name, shape=shape, dtype=dtype,
            **fit_chunks(kw, shape, backend=target_backend),
        )
        attrs = src.attrs if not skip_attrs else {
            k: v for k, v in src.attrs.items() if k not in skip_attrs
        }
        copy_attrs(attrs, ds.attrs, target_backend=target_backend)
        if shape == ():
            ds[()] = as_records(read(blocks[0]), dtype)
            return ds
        writer = RowWriter(ds)
        for block in blocks:
            writer.write(as_records(read(block), dtype))
        writer.flush()
    return ds


def is_legacy_dataframe(obj: Any) -> bool:
    """A dataframe as anndata 0.7 wrote it: each categorical a dataset of
    codes whose `categories` attribute is an object reference into
    `__categories`."""
    return is_group(obj) and spec.encoding_of(obj) == (
        spec.DATAFRAME, spec.LEGACY_DATAFRAME_VERSION
    )


def is_legacy_categorical(obj: Any) -> bool:
    return is_dataset(obj) and "categories" in obj.attrs


def write_legacy_categorical(
    frame: Any, name: str, codes_src: Any, dst_group: Any, codes: Optional[np.ndarray] = None,
    *, compression: Optional[str] = None, kept: Optional[np.ndarray] = None,
) -> Any:
    """A legacy categorical column of `frame` as a current `categorical`
    group: its codes (all of them, or `codes`, already taken) and the labels
    its reference points to, copied beside them (only those at `kept`,
    when given, `codes` being renumbered onto them).

    An object reference cannot leave its file -- h5py's copy into another
    file nulls it, and Zarr cannot hold one -- so the column is rewritten in
    the layout anndata has written since 0.8, which needs none.
    """
    from adata.elements.read import categories_dataset, is_ordered

    target_backend = "zarr" if is_zarr_group(dst_group) else "hdf5"
    group = dst_group.create_group(name)
    copy_attrs({
        "encoding-type": spec.CATEGORICAL,
        "encoding-version": spec.CURRENT_VERSION[spec.CATEGORICAL],
        "ordered": is_ordered(codes_src, frame),
    }, group.attrs, target_backend=target_backend)
    categories = categories_dataset(codes_src, frame)
    if kept is None:
        copy_dataset(categories, group, "categories", compression=compression)
    else:
        values = np.asarray(categories[...])[kept]
        kw = dataset_create_kwargs(categories, target_backend=target_backend, dst_parent=group)
        create_dataset(group, "categories", data=values, **fit_chunks(kw, values.shape, backend=target_backend))
    if codes is None:
        copy_dataset(codes_src, group, "codes", compression=compression, skip_attrs=("categories", "ordered"))
    else:
        codes = np.asarray(codes)
        kw = dataset_create_kwargs(codes_src, target_backend=target_backend, dst_parent=group)
        if compression is not None:
            kw = with_compression(kw, compression, shape=codes.shape, dtype=codes.dtype,
                                  backend=target_backend, zarr_format=zarr_format_of(group))
        create_dataset(group, "codes", data=codes, **fit_chunks(kw, codes.shape, backend=target_backend))
    return group


def copy_legacy_dataframe(
    src: Any, dst_group: Any, name: str, *, compression: Optional[str] = None
) -> Any:
    """A 0.1.0 dataframe copied as a current (0.2.0) one: its categoricals
    rewritten as `categorical` groups (`write_legacy_categorical`), the
    `__categories` they pointed into dropped, every other column as it is."""
    target_backend = "zarr" if is_zarr_group(dst_group) else "hdf5"
    grp = dst_group.create_group(name)
    copy_attrs(src.attrs, grp.attrs, target_backend=target_backend)
    grp.attrs["encoding-version"] = spec.CURRENT_VERSION[spec.DATAFRAME]
    for key in src.keys():
        child = src[key]
        if key == "__categories":
            continue
        if is_legacy_categorical(child):
            write_legacy_categorical(src, key, child, grp, compression=compression)
        else:
            copy_tree(child, grp, key, compression=compression)
    return grp


def copy_tree(
    src_obj: Any,
    dst_group: Any,
    name: str,
    *,
    exclude: Iterable[str] = (),
    compression: Optional[str] = None,
) -> Any:
    if is_legacy_dataframe(src_obj) and not exclude:
        return copy_legacy_dataframe(src_obj, dst_group, name, compression=compression)
    if is_hdf5_group(dst_group) and (
        is_hdf5_group(src_obj) or is_hdf5_dataset(src_obj)
    ):
        # HDF5's own copy keeps every dataset exactly as it was, which is
        # what is wanted unless the caller asked for something else.
        if not exclude and compression is None:
            check_hdf5_contents(src_obj, within=src_obj.name)
            # References below it -- anndata 0.7's categoricals, in a frame
            # nested in raw, obsm or uns -- would otherwise come out null:
            # with expand_refs HDF5 repoints them at their copies. A target
            # copied before its place in the tree is reached also gets a
            # second link, `~obj_pointed_by_<n>` at the root; every target is
            # inside what was copied, so that link is only a duplicate name.
            root = dst_group.file
            before = set(root.keys())
            dst_group.copy(src_obj, dst_group, name, expand_refs=True)
            for key in set(root.keys()) - before:
                if key.startswith("~obj_pointed_by_") and h5py.h5o.get_info(root[key].id).rc > 1:
                    del root[key]
            return dst_group[name]
    if is_dataset(src_obj):
        return copy_dataset(src_obj, dst_group, name, compression=compression)
    if not is_group(src_obj):
        raise TypeError(f"Unsupported object type for copy: {type(src_obj)}")

    target_backend = "zarr" if is_zarr_group(dst_group) else "hdf5"
    grp = dst_group.create_group(name)
    copy_attrs(src_obj.attrs, grp.attrs, target_backend=target_backend)
    for key in src_obj.keys():
        if key in exclude:
            continue
        child = src_obj[key]
        copy_tree(child, grp, key, exclude=exclude, compression=compression)
    return grp


def copy_store_contents(
    src_root: Any, dst_root: Any, *, compression: Optional[str] = None
) -> None:
    target_backend = "zarr" if is_zarr_group(dst_root) else "hdf5"
    copy_attrs(src_root.attrs, dst_root.attrs, target_backend=target_backend)
    ensure_anndata_root_attrs(dst_root)
    for key in src_root.keys():
        copy_tree(src_root[key], dst_root, key, compression=compression)


class ZarrLinkError(ValueError):
    """A Zarr store holds a link, or a file, that a copy will not take."""


#: The files zarr reads from a node's folder besides an array's chunks.
_ZARR_NODE_FILES = ZARR_METADATA_FILES | {".zattrs"}

#: An index in a chunk key, as zarr writes one: no sign, no leading zero.
_KEY_INDEX = re.compile(r"0|[1-9][0-9]*")

#: The metadata files zarr reads in a node's folder, by Zarr version and
#: kind of node; and, in v2, the consolidated index at the root, where
#: zarr opens a store.
_NODE_FILES = {
    (2, "array"): frozenset({".zarray", ".zattrs"}),
    (2, "group"): frozenset({".zgroup", ".zattrs"}),
    (3, "array"): frozenset({"zarr.json"}),
    (3, "group"): frozenset({"zarr.json"}),
}


def _metadata_document(path: Path) -> Any:
    """A metadata file's JSON, read as zarr reads it (through a link), or
    None when there is none to read."""
    import json

    if not path.is_file():
        return None
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        return None


def _store_version(root: Path) -> int:
    """The Zarr version zarr opens a store as: 3 when its root's zarr.json,
    which zarr looks for first, describes a node; else 2."""
    document = _metadata_document(root / "zarr.json")
    return 3 if (
        isinstance(document, dict) and document.get("zarr_format") == 3
        and document.get("node_type") in ("array", "group")
    ) else 2


def _node_kind(folder: Path, version: int) -> Optional[str]:
    """What `folder`'s own metadata makes it in a store of `version`:
    "array", "group", or None. Asked of the filesystem, as zarr asks it,
    and only metadata zarr could read counts: a JSON object of the
    store's version, saying what node it is."""

    def document(name: str) -> dict:
        found = _metadata_document(folder / name)
        return found if isinstance(found, dict) and found.get("zarr_format") == version else {}

    if version == 3:
        kind = document("zarr.json").get("node_type")
        return kind if kind in ("array", "group") else None
    array, group = bool(document(".zarray")), bool(document(".zgroup"))
    if array == group:
        return None  # neither, or both, which zarr refuses
    return "array" if array else "group"


def _chunk_keys(folder: Path, version: int) -> Any:
    """Which paths below an array's folder zarr reads as its chunks: a
    test of a path relative to the folder, true for the key the array's
    chunk key encoding gives each chunk of its grid, and nothing else.

    A v2 array joins a chunk's indices with its `dimension_separator` (`.`
    unless it says `/`), `0` for a 0-d array; a v3 array's `default`
    encoding writes `c` and each index after its separator (`/` unless it
    says `.`), and its `v2` encoding writes v2's keys. Metadata this cannot
    read for that raises ValueError, saying what.
    """
    import json

    if version == 2:
        document = json.loads((folder / ".zarray").read_bytes())
        shape, chunks = document["shape"], document["chunks"]
        separator, prefix = document.get("dimension_separator") or ".", None
    else:
        document = json.loads((folder / "zarr.json").read_bytes())
        grid = document["chunk_grid"]
        if grid.get("name") != "regular":
            raise ValueError(f"a {grid.get('name')!r} chunk grid")
        shape, chunks = document["shape"], grid["configuration"]["chunk_shape"]
        encoding = document.get("chunk_key_encoding") or {"name": "default"}
        configuration = encoding.get("configuration") or {}
        if encoding.get("name") == "default":
            separator, prefix = configuration.get("separator", "/"), "c"
        elif encoding.get("name") == "v2":
            separator, prefix = configuration.get("separator", "."), None
        else:
            raise ValueError(f"the chunk key encoding {encoding.get('name')!r}")
    if (
        separator not in (".", "/")
        or not isinstance(shape, list) or not isinstance(chunks, list)
        or len(shape) != len(chunks)
        or not all(type(n) is int and n >= 0 for n in shape)
        or not all(type(n) is int and n > 0 for n in chunks)
    ):
        raise ValueError(f"shape {shape!r} in chunks {chunks!r}")
    counts = [-(-n // c) for n, c in zip(shape, chunks)]

    def is_chunk(key: str) -> bool:
        if prefix is not None:
            if key == prefix:
                return not counts
            if not key.startswith(prefix + separator):
                return False
            key = key[len(prefix) + 1:]
        elif not counts:
            return key == "0"
        parts = key.split(separator)
        return len(parts) == len(counts) and all(
            _KEY_INDEX.fullmatch(part) is not None and int(part) < count
            for part, count in zip(parts, counts)
        )

    return is_chunk


def _same_entry(left: Path, right: Path) -> bool:
    import os

    try:
        a, b = os.lstat(left), os.lstat(right)
    except OSError:
        return False
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def _keep_link(source: str, target: Path) -> None:
    """Make `target` the link `source` is, in a folder the copy may have
    made read-only already, as the source's was."""
    import os
    import stat

    pointing = os.readlink(source)
    try:
        os.symlink(pointing, target)
    except PermissionError:
        mode = target.parent.stat().st_mode
        os.chmod(target.parent, mode | stat.S_IWUSR)
        try:
            os.symlink(pointing, target)
        finally:
            os.chmod(target.parent, stat.S_IMODE(mode))


def _copy_zarr_files(src: Path, dst: Path) -> None:
    """Copy a Zarr store as files into `dst`, a folder made for it, as
    `shutil.copytree` does, except for links.

    zarr reads a store's files through links, and datalad, git-annex and
    DVC keep every file of a store as one, so a link that is a file zarr
    reads is copied as the file it points at, as anndata would read it.
    Those are the files of the nodes zarr reaches, going down the store's
    groups from its root, in the store's own Zarr version, each with
    metadata zarr could read: each node's metadata (`zarr.json`; a v2
    node's `.zarray` or `.zgroup` and `.zattrs`, and the root's `.zmetadata`
    in v2), and an array's chunks, each by the key the array's chunk key
    encoding gives a chunk of its grid. Any other
    link is copied as the link it is, whatever it is named and whatever
    metadata sits beside it: it is part of no element, and what it points
    at, anywhere on the disk, never becomes a file of the copy. A link
    where an array keeps its chunks, in an array whose metadata does not
    say which files those are, is refused. So is a link to a folder, since
    following one can lead out of the store (a link to / would copy the
    disk), and, where zarr reads a file, a link to nothing, since the copy
    would read as a missing chunk's fill values, or to anything but a
    regular file, which could be a pipe that never ends. A file that is
    neither regular nor a folder is refused for the same reason. Each is
    refused before anything in its folder is copied. Only links are looked
    through: the rest is copied as copytree copies it, from what each
    folder's listing says.
    """
    import os
    import stat

    version = _store_version(src)
    nodes: Dict[Path, Optional[str]] = {}
    keys: Dict[Path, Any] = {}
    #: Links to copy as links, once copytree has made their folders.
    kept: List[tuple] = []

    def where(path: Path) -> str:
        return path.relative_to(src).as_posix()

    def refuse(path: Path, what: str) -> ZarrLinkError:
        return ZarrLinkError(f"'{src}' is refused: {where(path)} {what}.")

    def node(folder: Path) -> Optional[str]:
        """What zarr reaches `folder` as, going down the store's groups
        from its root: "array", "group", or None. Metadata planted in a
        folder zarr does not reach that way -- inside an array, below a
        folder that is no group, or of the other Zarr version -- makes it
        no node."""
        if folder not in nodes:
            if folder == src:
                nodes[folder] = _node_kind(folder, version)
            elif src not in folder.parents or node(folder.parent) != "group":
                nodes[folder] = None
            else:
                nodes[folder] = _node_kind(folder, version)
        return nodes[folder]

    def array_of(folder: Path) -> Optional[Path]:
        """The folder of the array whose chunks `folder` would hold."""
        while True:
            kind = node(folder)
            if kind is not None or folder == src or src not in folder.parents:
                return folder if kind == "array" else None
            folder = folder.parent

    def zarr_reads(path: Path) -> bool:
        name, folder = path.name, path.parent
        if name not in _ZARR_NODE_FILES and name.lower() in _ZARR_NODE_FILES and _same_entry(
            folder / name.lower(), path
        ):
            name = name.lower()  # as a case-insensitive filesystem finds it
        kind = node(folder)
        if kind is not None and name in _NODE_FILES[version, kind]:
            return True
        if name == ".zmetadata" and folder == src and (version, kind) == (2, "group"):
            return True
        array = array_of(folder)
        if array is None:
            return False
        if array not in keys:
            try:
                keys[array] = _chunk_keys(array, version)
            except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
                raise refuse(
                    path,
                    f"is a link where the array {where(array) if array != src else '(the root)'} "
                    f"keeps its chunks, and its metadata does not say which files those are "
                    f"({type(error).__name__}: {error})",
                ) from None
        return keys[array](path.relative_to(array).as_posix())

    def check(folder: str, names: List[str]) -> set:
        skip = set()
        with os.scandir(folder) as entries:
            for entry in entries:
                path = Path(entry.path)
                if not entry.is_symlink():
                    if not (entry.is_file(follow_symlinks=False) or entry.is_dir(follow_symlinks=False)):
                        raise refuse(path, "is neither a file nor a folder")
                    continue
                try:
                    mode: Optional[int] = os.stat(path).st_mode
                except OSError:  # a link to nothing, or a loop of links
                    mode = None
                if mode is not None and stat.S_ISDIR(mode):
                    raise refuse(
                        path,
                        "is a link to a folder, which a copy does not follow, as "
                        "it can lead out of the store. Replace the link with the "
                        "folder it points at",
                    )
                if not zarr_reads(path):
                    skip.add(entry.name)
                    kept.append((entry.path, dst / where(path)))
                elif mode is None or not stat.S_ISREG(mode):
                    raise refuse(
                        path,
                        f"is a link to {os.readlink(path)}, which "
                        + ("does not exist" if mode is None else "is not a regular file")
                        + ", where zarr reads a file of the store",
                    )
        return skip

    shutil.copytree(src, dst, ignore=check, dirs_exist_ok=True)
    for source, target in kept:
        _keep_link(source, target)


def copy_path(src: Path, dst: Path) -> None:
    """Copy a store to `dst`, which must not exist: an HDF5 file as it is,
    a Zarr store as its files (`_copy_zarr_files`), checked for codecs
    before and after."""
    import os

    src = Path(src)
    dst = Path(dst)
    if is_zarr_path(src):
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(f"Destination '{dst}' already exists.")
        check_zarr_store(src)
        os.mkdir(dst)
        try:
            _copy_zarr_files(src, dst)
            # What was copied, which no one else writes: the source may
            # have changed between the check and the copy.
            check_zarr_store(dst)
        except BaseException:
            shutil.rmtree(dst, ignore_errors=True)
            raise
        return
    shutil.copy2(src, dst)
