"""Subset operations for .h5ad and .zarr stores."""

from __future__ import annotations

import heapq
import os
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Set, Tuple, List, Dict, Any, Iterator, Sequence

import numpy as np
from rich.console import Console
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeElapsedColumn,
)

from adata.elements import spec
from adata.elements.strings import is_string_dtype
from adata.elements.write import set_shape_attr, write_mapping
from adata.core.select import read_names, select_indices
from adata.elements.read import (
    decode_str_array,
    element_len,
    read_str_chunk,
    resolve_index,
)
from adata.storage import (
    TARGET_READ_BYTES,
    WRITE_UNIT_BYTES,
    RowWriter,
    create_dataset,
    copy_attrs,
    backend_chunks,
    copy_tree,
    cut_unit,
    dataset_create_kwargs,
    decode_chunks,
    entry_read_size,
    detect_backend,
    fit_chunks,
    fit_fill,
    read_blocks,
    tile_shards,
    write_share,
    is_dataset,
    is_group,
    is_hdf5_group,
    is_legacy_categorical,
    is_legacy_dataframe,
    is_zarr_group,
    is_zarr_array,
    open_store,
    with_compression,
    write_legacy_categorical,
    zarr_format_of,
)
from adata.util.markup import literal
from adata.util.path import output_target
from adata.util.staging import check_free_space, disk_size, staged_outputs


def _target_backend(dst_group: Any) -> str:
    return "zarr" if is_zarr_group(dst_group) else "hdf5"


def _ensure_group(parent: Any, name: str) -> Any:
    """Get or create an AnnData mapping group, tagged `encoding-type: dict`.

    Every container here (layers, obsm, obsp, varm, varp) is a mapping in the
    spec; leaving one untagged makes anndata fall back to its legacy reader
    and emit an OldFormatWarning.
    """
    return write_mapping(parent, name)


def _group_get(parent: Any, key: str) -> Any | None:
    return parent[key] if key in parent else None


def _ensure_optional_anndata_groups(dst: Any) -> None:
    """Create the optional mapping groups an AnnData store is expected to have."""
    for key in ("layers", "obsm", "obsp", "varm", "varp"):
        _ensure_group(dst, key)


def _decode_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def _read_name_file(path: Path) -> Set[str]:
    """The names in a names file, one a line, blank lines skipped.

    Read as `utf-8-sig`, which drops the byte-order mark Excel and Windows
    Notepad put before "UTF-8" text. Read as plain UTF-8, the mark stayed on
    the first name, which then matched nothing, and that row was left out
    with only a count in a warning.
    """
    names: Set[str] = set()
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                names.add(line)
    return names


#: How many of the names that match nothing a warning shows.
SHOWN_UNMATCHED = 10


def _unmatched_warning(missing: Set[str], given: int, axis: str, name_file: Path) -> str:
    """The warning naming the names of a names file that match no row:
    the first few in sorted order, and how many more there are. Only those
    few are sorted, since a list of a million barcodes without the `-1`
    the index carries matches none of them."""
    shown = heapq.nsmallest(SHOWN_UNMATCHED, missing)
    listed = ", ".join(literal(repr(name)) for name in shown)
    if len(missing) > SHOWN_UNMATCHED:
        listed += f" and {len(missing) - SHOWN_UNMATCHED:,} more"
    verb = "matches" if len(missing) == 1 else "match"
    return (
        f"[yellow]Warning: {len(missing):,} of the {given:,} {axis} names in "
        f"{literal(repr(str(name_file)))} {verb} no {axis} row: {listed}[/]"
    )


def indices_from_name_set(
    names_ds: Any,
    keep: Set[str],
    *,
    chunk_size: int = 200_000,
) -> Tuple[np.ndarray, Set[str], int]:
    """Resolve a set of names to sorted row indices, streaming the index.

    Every row whose name is in `keep` is selected, as anndata's
    `obs_names.isin(keep)` selects them: an index can repeat a name (a
    concat without --index-unique repeats each barcode once per sample),
    and keeping only its first row dropped the rest without a word.

    `names_ds` may be a dataset or -- as anndata >= 0.11 writes indices -- a
    `nullable-string-array` group, so it is read through
    :func:`adata.elements.read.read_str_chunk` rather than sliced directly.
    Returns the indices found, the names that were not, and how many of
    the names found name more than one row.
    """
    flat_len = element_len(names_ds)

    found_indices: List[int] = []
    rows_per_name: Counter = Counter()
    cache: Dict[str, np.ndarray] = {}

    for start in range(0, flat_len, chunk_size):
        end = min(start + chunk_size, flat_len)
        for i, name in enumerate(read_str_chunk(names_ds, start, end, cache)):
            if name in keep:
                found_indices.append(start + i)
                rows_per_name[name] += 1

    repeated = sum(1 for n in rows_per_name.values() if n > 1)
    return (
        np.asarray(found_indices, dtype=np.int64),
        set(keep) - set(rows_per_name),
        repeated,
    )


#: Rows `_take_rows` reads from HDF5 in one contiguous slice.
TAKE_BLOCK_ROWS = 1 << 20


def _take_rows(obj: Any, indices: Optional[np.ndarray]) -> Any:
    """Read the selected rows of a dataset, handling both backends' indexing.

    On HDF5 the rows are read as contiguous blocks and picked out in memory,
    not by passing `indices` to h5py. h5py turns a fancy index into one
    hyperslab per row, which made reading 6,250 rows of a 50,000-row column
    take 0.38 s against 5 ms for the whole column. `split` does that for every
    column of every group, so it came to most of split's run time.
    """
    if indices is None:
        return obj[...]
    if is_zarr_array(obj):
        if obj.ndim == 1:
            return obj.oindex[indices]
        return obj.oindex[(indices,) + (slice(None),) * (obj.ndim - 1)]
    _check_sorted(indices, "row")
    if indices.size == 0:
        return obj[0:0, ...]

    parts = []
    first, last = int(indices[0]), int(indices[-1]) + 1
    for start in range(first, last, TAKE_BLOCK_ROWS):
        end = min(start + TAKE_BLOCK_ROWS, last)
        lo, hi = np.searchsorted(indices, [start, end], side="left")
        if hi > lo:
            parts.append(np.asarray(obj[start:end, ...])[indices[lo:hi] - start])
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def aligned_rows(obj: Any, rows: np.ndarray) -> np.ndarray:
    """`obj[rows]`, for rows in any order: one block of an output's rows.

    Rows in order are read as the one slab they span; rows out of order, or
    scattered, by index, which both backends take only sorted, then put back
    in the output's order. The caller bounds memory by the block it asks for.
    """
    order = np.argsort(rows, kind="stable")
    wanted = rows[order]
    lo, hi = int(wanted[0]), int(wanted[-1]) + 1
    if hi - lo <= 2 * len(rows):
        block = np.asarray(obj[lo:hi, ...])[wanted - lo]
    elif is_zarr_array(obj):
        block = np.asarray(obj.oindex[(wanted,) + (slice(None),) * (obj.ndim - 1)])
    else:
        block = np.asarray(obj[wanted, ...])
    out = np.empty_like(block)
    out[order] = block
    # h5py writes text only from str objects, not numpy's `<U`.
    return decode_str_array(out).astype(object) if is_string_dtype(out.dtype) else out


def _copy_rows(
    src_ds: Any,
    dst_parent: Any,
    name: str,
    indices: Optional[np.ndarray],
) -> Any:
    """Write the selected rows of `src_ds` into `dst_parent` as `name`."""
    if indices is None:
        return copy_tree(src_ds, dst_parent, name)
    return _write_like(src_ds, dst_parent, name, _take_rows(src_ds, indices))


def _write_like(src_ds: Any, dst_parent: Any, name: str, values: Any) -> Any:
    """`values` as `dst_parent[name]`, laid out and attributed as `src_ds`."""
    target_backend = _target_backend(dst_parent)
    kw = dataset_create_kwargs(
        src_ds, target_backend=target_backend, dst_parent=dst_parent
    )
    kw = fit_chunks(kw, np.shape(values), backend=target_backend)
    ds = create_dataset(dst_parent, name, data=values, **kw)
    copy_attrs(src_ds.attrs, ds.attrs, target_backend=target_backend)
    return ds


#: Per categorical column written: the categories kept (positions in the
#: source's; None for all of them), and how many the source had.
Pruned = Dict[str, Tuple[Optional[np.ndarray], int]]


def prune_categories(codes: np.ndarray, n_categories: int) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """The categories `codes` use, and the codes renumbered onto them, as
    anndata's subsetting does (`remove_unused_categories`); None and the
    codes themselves when every category is used."""
    used = np.zeros(n_categories, dtype=bool)
    present = codes[codes >= 0]
    used[present] = True
    if used.all():
        return None, codes
    kept = np.flatnonzero(used)
    remap = np.full(n_categories, -1, dtype=np.int64)
    remap[kept] = np.arange(kept.size)
    renumbered = np.where(codes >= 0, remap[np.maximum(codes, 0)], codes)
    return kept, renumbered.astype(codes.dtype, copy=False)


def prune_colors(uns: Any, pruned: Pruned) -> None:
    """`uns["<col>_colors"]` for the categories kept, by anndata's rule
    (`_remove_unused_categories`), applied to every categorical written:

    * a single colour (0-d) becomes a list of one;
    * a list of a length other than the source's categories is dropped,
      since it matches none of them;
    * otherwise the colours of the categories kept, along the first axis
      (RGBA rows too).

    Called once per axis, obs then var, on the output's `uns` as the
    previous call left it, as anndata applies them.
    """
    for column, (kept, n) in pruned.items():
        key = f"{column}_colors"
        if key not in uns or not is_dataset(uns[key]):
            continue
        current = uns[key]
        scalar = current.ndim == 0
        if scalar:
            values = np.asarray(current[()])[None]
        elif current.shape[0] != n:
            del uns[key]
            continue
        elif kept is None:
            continue
        else:
            values = np.asarray(current[...])[kept]
        attrs = dict(current.attrs)
        backend = _target_backend(uns)
        kw = dataset_create_kwargs(current, target_backend=backend, dst_parent=uns)
        if scalar:
            # A 0-d Zarr array's chunks (and a v3 one's shards) are `()`,
            # which zarr refuses for the one-element array: the subset
            # failed with "chunks has 0 dimensions but shape has 1".
            kw.pop("chunks", None)
            kw.pop("shards", None)
        del uns[key]
        ds = create_dataset(uns, key, data=values, **fit_chunks(kw, values.shape, backend=backend))
        copy_attrs(attrs, ds.attrs, target_backend=backend)
        if scalar:
            # A scalar's encoding (`string`) does not fit the one-element
            # array: anndata read it back from Zarr as the text "['red']".
            spec.set_encoding(ds, spec.STRING_ARRAY if is_string_dtype(values.dtype) else spec.ARRAY)


def subset_axis_group(
    src: Any,
    dst: Any,
    indices: Optional[np.ndarray],
    *,
    prune: bool = False,
) -> Pruned:
    """Copy a dataframe group, taking only `indices` along its rows.

    Every column layout the spec allows has to be narrowed here, not just plain
    datasets: `categorical` keeps its categories and subsets only `codes`,
    while the masked layouts (`nullable-*`, which anndata >= 0.11 uses for the
    index and every string column) subset both `values` and `mask`. Copying a
    masked column whole would leave it longer than the rest of the frame.

    With `prune`, as for obs and var, a categorical keeps only the
    categories its rows use, as anndata's subsetting keeps them (on an axis
    kept whole too); returns which, per column, for `prune_colors`.
    """
    pruned: Pruned = {}
    target_backend = _target_backend(dst)
    copy_attrs(src.attrs, dst.attrs, target_backend=target_backend)
    # anndata 0.7's categoricals point into `__categories` by object
    # reference, which cannot leave the file: they are written as current
    # `categorical` groups, and the frame as the current version.
    legacy = is_legacy_dataframe(src)
    if legacy:
        dst.attrs["encoding-version"] = "0.2.0"

    for key in src.keys():
        obj = src[key]

        if legacy and key == "__categories":
            continue
        if legacy and is_legacy_categorical(obj):
            codes = kept = None
            if indices is not None or prune:
                codes = np.asarray(obj[...] if indices is None else _take_rows(obj, indices))
            if prune:
                from adata.elements.read import categories_dataset

                n = element_len(categories_dataset(obj, src))
                kept, codes = prune_categories(codes, n)
                pruned[key] = (kept, n)
            write_legacy_categorical(src, key, obj, dst, codes, kept=kept)
            continue

        if is_dataset(obj):
            _copy_rows(obj, dst, key, indices)
            continue

        if not is_group(obj):
            continue

        # None when untagged, as the reader takes it: '' would never match.
        enc = spec.encoding_type(obj)

        if enc == spec.CATEGORICAL or (enc is None and "codes" in obj):
            gdst = dst.create_group(key)
            copy_attrs(obj.attrs, gdst.attrs, target_backend=target_backend)
            if not prune:
                copy_tree(obj["categories"], gdst, "categories")
                _copy_rows(obj["codes"], gdst, "codes", indices)
                continue
            # Even an axis kept whole: anndata drops a category no row uses
            # whenever it subsets, on either axis.
            n = element_len(obj["categories"])
            codes = np.asarray(obj["codes"][...] if indices is None else _take_rows(obj["codes"], indices))
            kept, codes = prune_categories(codes, n)
            pruned[key] = (kept, n)
            if kept is None:
                copy_tree(obj["categories"], gdst, "categories")
            else:
                _write_like(obj["categories"], gdst, "categories", np.asarray(obj["categories"][...])[kept])
            # The codes are in memory already, read to find the kept ones.
            _write_like(obj["codes"], gdst, "codes", codes)
            continue

        if enc in spec.MASKED_TYPES or ("values" in obj and "mask" in obj):
            gdst = dst.create_group(key)
            copy_attrs(obj.attrs, gdst.attrs, target_backend=target_backend)
            _copy_rows(obj["values"], gdst, "values", indices)
            _copy_rows(obj["mask"], gdst, "mask", indices)
            continue

        # Not row-aligned (e.g. __categories) -- copy verbatim.
        copy_tree(obj, dst, key)
    return pruned


def _minor_remap(keep: Optional[np.ndarray], size: int) -> Optional[np.ndarray]:
    """Build a lookup from old minor index to new, with -1 for dropped entries.

    A dense lookup table costs one int64 per column of the source, which is
    negligible beside the matrix itself and turns the remap into a single
    vectorised gather rather than a per-entry dict lookup.
    """
    if keep is None:
        return None
    remap = np.full(size, -1, dtype=np.int64)
    remap[keep] = np.arange(len(keep), dtype=np.int64)
    return remap


#: One output of a matrix write: the parent to create it in, and the obs and
#: var indices it keeps (None for all). Several of these share one read of
#: the source, which is what lets `split` make a single pass.
MatrixTarget = Tuple[Any, Optional[np.ndarray], Optional[np.ndarray]]


def _check_sorted(indices: Optional[np.ndarray], what: str) -> None:
    """Refuse a selection the streaming writers cannot honour.

    The writers walk the source once, in order, so the rows they emit come
    out in source order. A selection that is not strictly increasing would
    be silently reordered or deduplicated, so it is refused instead.
    h5py's fancy indexing has the same requirement, so every selection the
    commands produce already meets it.
    """
    if indices is not None:
        # Inner-join selections may be mapped from disk. Checking them must
        # not allocate another whole-axis difference array.
        for start in range(0, len(indices), 65536):
            block = indices[max(0, start - 1):start + 65536]
            if np.any(np.diff(block) <= 0):
                raise ValueError(f"{what} indices must be sorted and unique.")


def _selected(selection: Optional[np.ndarray], lo: int, hi: int) -> Tuple[int, np.ndarray]:
    """The rows of a sorted selection in `[lo, hi)`, and where the first of
    them lands in the output: two `searchsorted`s, not a scan."""
    if selection is None:
        return lo, np.arange(lo, hi, dtype=np.int64)
    a, b = np.searchsorted(selection, [lo, hi], side="left")
    return int(a), selection[int(a) : int(b)]


def subset_dense_matrix(
    src: Any,
    dst_parent: Any,
    name: str,
    obs_idx: Optional[np.ndarray],
    var_idx: Optional[np.ndarray],
    *,
    chunk_rows: int = 1024,
) -> None:
    fan_out_dense_matrix(src, name, [(dst_parent, obs_idx, var_idx)], chunk_rows=chunk_rows)


def _itemsize(dtype: Any) -> int:
    """Bytes an element holds in memory, a guess for text."""
    from adata.storage import VLEN_ELEMENT_BYTES

    size = int(getattr(dtype, "itemsize", 0) or 0)
    return size if size and getattr(dtype, "kind", "") not in ("O", "T") else VLEN_ELEMENT_BYTES


def fan_out_dense_matrix(
    src: Any,
    name: str,
    targets: List[MatrixTarget],
    *,
    chunk_rows: int = 1024,
    share: Optional[int] = None,
) -> None:
    """Write one row/column subset of a dense array per target, in one pass.

    Rows are the first axis and columns the second; an array of any other
    rank (an obsm entry of shape (n_obs, 2, 3), say) keeps its trailing
    axes whole, as anndata's subsetting keeps them. Only a 0-d value has no
    rows, and is copied as it is.

    The source is read in bands of `chunk_rows` rows rounded to whole
    chunks of it (`read_blocks`), each once whatever the number of targets,
    and only the span between the first and last row any target keeps in
    it. A band of --chunk rows split a chunk 50,000 rows tall across fifty
    reads, each decoding all of it (F061). Where one chunk height across
    the array is over the read budget -- a chunk of (n_obs, 8) -- a band is
    read a tile of whole chunks at a time.

    Each output keeps the source's chunks and shards, and is written a
    whole unit at a time (`RowWriter`): a block of rows wrote part of a
    shard, which zarr rewrites whole, once a block (F031), and `split`'s
    outputs, given a few rows each a block, decoded and encoded each chunk
    tens of times (F060). A unit's rows are cut to `share` bytes (by
    default `WRITE_UNIT_BYTES`), the most each output may hold.
    """
    if src.ndim == 0:
        for dst_parent, _, _ in targets:
            copy_tree(src, dst_parent, name)
        return

    n_obs = src.shape[0]
    itemsize = _itemsize(src.dtype)
    row_bytes = itemsize * int(np.prod(src.shape[1:], dtype=np.int64))
    band, width = read_blocks(
        src.shape, decode_chunks(src), itemsize, rows=chunk_rows,
        budget=max(chunk_rows * row_bytes, TARGET_READ_BYTES),
    )
    tiles = (
        [(0, src.shape[1] if src.ndim > 1 else 0)] if width is None
        else [(left, min(left + width, src.shape[1])) for left in range(0, src.shape[1], width)]
    )

    outputs = []
    for dst_parent, obs_idx, var_idx in targets:
        _check_sorted(obs_idx, "obs")
        if var_idx is not None and src.ndim < 2:
            raise ValueError(f"{name!r} is 1-D, so it has no columns to select.")
        shape = list(src.shape)
        if obs_idx is not None:
            shape[0] = len(obs_idx)
        if var_idx is not None:
            shape[1] = len(var_idx)

        target_backend = _target_backend(dst_parent)
        kw = dataset_create_kwargs(
            src, target_backend=target_backend, dst_parent=dst_parent
        )
        budget = share if share is not None else WRITE_UNIT_BYTES
        if src.dtype.kind not in ("O", "T"):
            kw = backend_chunks(dst_parent, kw, shape, src.dtype)
        # One band of tiles covering every row (chunks of (n_obs, 8)) gives
        # each tile writer whole columns of chunks at once: nothing is held,
        # and the chunks need no cut. Otherwise a unit's rows across the
        # output are what its writers hold together.
        kw = fit_chunks(
            kw, shape, backend=target_backend,
            itemsize=None if width is not None and band >= n_obs else itemsize,
            unit_bytes=budget,
        )
        if width is not None and kw.get("shards"):
            kw["shards"] = tile_shards(kw["chunks"], kw["shards"], width, rows=False)
        dst = create_dataset(
            dst_parent, name, shape=tuple(shape), dtype=src.dtype, **kw
        )
        copy_attrs(src.attrs, dst.attrs, target_backend=target_backend)
        # A writer per tile of columns, each buffering its columns' rows to
        # whole units: together they hold one unit of rows across the output.
        writers = []
        for left, right in tiles:
            if width is None:
                writers.append(((None, var_idx), RowWriter(dst, budget=budget)))
                continue
            p0, p1 = (
                (left, right) if var_idx is None
                else np.searchsorted(var_idx, [left, right], side="left")
            )
            if p1 > p0:
                picked = None if var_idx is None else var_idx[int(p0):int(p1)] - left
                writers.append(((left, picked), RowWriter(dst, cols=(p0, p1), budget=budget)))
            else:
                writers.append(None)
        outputs.append((obs_idx, writers))

    for start in range(0, n_obs, band):
        end = min(start + band, n_obs)
        wanted = [_selected(obs_idx, start, end)[1] for obs_idx, _ in outputs]
        nonempty = [rows for rows in wanted if rows.size]
        if not nonempty:
            continue
        first = min(int(rows[0]) for rows in nonempty)
        last = max(int(rows[-1]) for rows in nonempty)

        for t, (left, right) in enumerate(tiles):
            block = np.asarray(
                src[first : last + 1, ...] if width is None
                else src[first : last + 1, left:right, ...]
            )
            for (_, writers), rows in zip(outputs, wanted):
                if not rows.size or writers[t] is None:
                    continue
                (_, picked), writer = writers[t]
                part = block[rows - first]
                if picked is not None:
                    part = part[:, picked]
                writer.write(part)

    for _, writers in outputs:
        for entry in writers:
            if entry is not None:
                entry[1].flush()


class _SparseOutput:
    """One target's share of a streamed sparse subset."""

    def __init__(
        self,
        src: Any,
        dst_parent: Any,
        name: str,
        enc: str,
        out_shape: Tuple[int, int],
        major_idx: Optional[np.ndarray],
        remap: Optional[np.ndarray],
        n_major: int,
        share: Optional[int] = None,
        size: Optional[int] = None,
    ) -> None:
        self.group = dst_parent.create_group(name)
        copy_attrs(src.attrs, self.group.attrs, target_backend=_target_backend(dst_parent))
        spec.set_encoding(self.group, enc)
        set_shape_attr(self.group, out_shape)

        # The source's own dtypes, not int64: a subset has no more nonzeros
        # than its source and no coordinate beyond the source's dimensions,
        # so whatever held the source holds the subset. Widening them made
        # every output about half as large again as it needed to be.
        self.indptr_template = src["indptr"]
        data_dtype, index_dtype = np.dtype(src["data"].dtype), np.dtype(src["indices"].dtype)
        share = WRITE_UNIT_BYTES if share is None else share
        # The two arrays share the output's budget in proportion to their
        # widths: whole units of both, at once, are what it holds.
        width = data_dtype.itemsize + index_dtype.itemsize
        self.data = _growable_like(
            self.group, "data", data_dtype, src["data"],
            share=max(1, share * data_dtype.itemsize // width), size=size,
        )
        self.indices = _growable_like(
            self.group, "indices", index_dtype, src["indices"],
            share=max(1, share * index_dtype.itemsize // width), size=size,
        )
        self.selection = major_idx
        self.remap = remap

        # `indptr` is written as the blocks arrive, a unit at a time. Each
        # output kept a count for every one of its majors until the end: of
        # a `split --axis var` of a CSR X, n_obs int64 for every group, 1 GB
        # at a million cells and a pass's 128 groups (F230), where every
        # other thing an output holds is set by --chunk and its share. A
        # major read in parts stays open until a later major's block, or the
        # end, closes it. Its unit is cut to half the share, as each of `data`
        # and `indices` is about: a lone output keeps the 4 MiB unit
        # `_sparse_dataset` gives by default, and up to 16 outputs the
        # source's unit as before. A pass then holds at most one and a half
        # times `WRITE_BUFFER_BYTES` across its outputs, whatever the groups.
        self.n_out = len(major_idx) if major_idx is not None else n_major
        pointers = np.dtype(self.indptr_template.dtype)
        budget = max(1, share // 2)
        self.indptr = RowWriter(
            _sparse_dataset(
                self.group, "indptr", pointers, self.n_out + 1, self.indptr_template,
                unit_bytes=budget,
            ),
            budget=budget,
        )
        self.indptr.write(np.zeros(1, dtype=pointers))
        #: Output majors whose pointers are written, the entries they hold,
        #: and the entries so far of the next, which a later block may add to.
        self.closed, self.total, self.open = 0, 0, 0

    def _count(self, at: int, counts: np.ndarray) -> None:
        """Add `counts`, the entries of output majors `at` on, and write the
        pointers of those now complete: all but the last, which a block of
        the rest of its entries may follow. `at` is the open major or the
        one after it, since blocks come in order."""
        self._close(at)
        if counts.size > 1:
            ends = np.cumsum(counts[:-1], dtype=np.int64)
            ends += self.total + self.open
            self.indptr.write(ends.astype(self.indptr.dtype, copy=False))
            self.total = int(ends[-1])
            self.closed = at + counts.size - 1
            self.open = 0
        self.open += int(counts[-1])

    def _close(self, until: int) -> None:
        """Write the pointers of output majors `[closed, until)`: the open
        one, with its entries, and any after it, which hold none."""
        if until <= self.closed:
            return
        self.total += self.open
        self.open = 0
        for lo in range(self.closed, until, 1 << 16):
            self.indptr.write(
                np.full(min(1 << 16, until - lo), self.total, dtype=self.indptr.dtype)
            )
        self.closed = until

    def take(
        self,
        at: int,
        rows: np.ndarray,
        indptr: np.ndarray,
        lo: int,
        hi: int,
        block_indices: np.ndarray,
        block_data: np.ndarray,
    ) -> None:
        """Append the entries of `rows` in `[lo, hi)`, the span the block
        holds from `lo`; `at` is the first row's position in the output.

        A piece of `TAKE_PIECE_ENTRIES` at a time (`_take_pieces`): a row cut
        across pieces stays open between them, as one read in parts does.
        """
        for i, j, piece_lo, piece_hi in _take_pieces(rows, indptr, lo, hi, TAKE_PIECE_ENTRIES):
            self._take(
                at + i, rows[i:j], indptr, piece_lo, piece_hi,
                block_indices[piece_lo - lo : piece_hi - lo],
                block_data[piece_lo - lo : piece_hi - lo],
            )

    def _take(
        self,
        at: int,
        rows: np.ndarray,
        indptr: np.ndarray,
        lo: int,
        hi: int,
        block_indices: np.ndarray,
        block_data: np.ndarray,
    ) -> None:
        """`take`, for a piece."""
        starts = np.maximum(indptr[rows], lo) - lo
        lengths = np.minimum(indptr[rows + 1], hi) - lo - starts
        total = int(lengths.sum())

        if total and (self.selection is None or len(rows) == 1):
            # Every row of the block, or one: its entries are one run.
            begin = int(starts[0])
            positions = slice(begin, begin + total)
        else:
            # Each row's run, laid end to end: the offset of an entry within
            # its row plus the start of that row in the block.
            ends = np.cumsum(lengths)
            positions = np.repeat(starts - (ends - lengths), lengths) + np.arange(
                total, dtype=np.int64
            )

        minor = block_indices[positions]
        values = block_data[positions]
        counts = lengths
        if self.remap is not None:
            mapped = self.remap[minor]
            keep = mapped >= 0
            owner = np.repeat(np.arange(len(rows), dtype=np.int64), lengths)
            counts = np.bincount(owner[keep], minlength=len(rows))
            minor, values = mapped[keep], values[keep]

        self._count(at, counts)
        _append(self.indices, minor.astype(self.indices.dtype, copy=False))
        _append(self.data, values)

    def finish(self) -> None:
        self.data.flush()
        self.indices.flush()
        self._close(self.n_out)
        self.indptr.flush()


#: Entries of a block `_SparseOutput.take` handles at once. A block is read
#: whole, at least `SPARSE_BLOCK_BYTES` of it; what `take` makes of the
#: entries is several times their bytes: int64 positions, the minor indices
#: widened to int64 through the remap, the row each entry belongs to, and
#: the entries kept. Made of a whole block, they took a subset's peak to
#: about twice the block's bytes with an obs selection, and four times with
#: a var selection. Made a piece at a time, they hold about 2.5 MB.
TAKE_PIECE_ENTRIES = 1 << 16


def _take_pieces(
    rows: np.ndarray, indptr: np.ndarray, lo: int, hi: int, piece: int
) -> Iterator[Tuple[int, int, int, int]]:
    """`(i, j, piece_lo, piece_hi)` for each piece of a block: `rows[i:j]`,
    whose entries lie in `[piece_lo, piece_hi)` of the block's `[lo, hi)`,
    no more than `piece` of them. A row holding more is cut into parts of
    `piece` entries (then `j` is `i + 1`). One piece, the block's own span,
    when the block holds no more than `piece`.
    """
    starts = np.maximum(indptr[rows], lo)
    stops = np.minimum(indptr[rows + 1], hi)
    ends = np.cumsum(stops - starts)
    if not ends.size or int(ends[-1]) <= piece:
        yield 0, len(rows), lo, hi
        return
    i, n = 0, len(rows)
    while i < n:
        before = int(ends[i - 1]) if i else 0
        j = int(np.searchsorted(ends, before + piece, side="right"))
        if j > i:
            yield i, j, int(starts[i]), int(stops[j - 1])
            i = j
            continue
        first, last = int(starts[i]), int(stops[i])
        for part in range(first, last, piece):
            yield i, i + 1, part, min(part + piece, last)
        i += 1


def subset_sparse_matrix_group(
    src: Any,
    dst_parent: Any,
    name: str,
    obs_idx: Optional[np.ndarray],
    var_idx: Optional[np.ndarray],
    *,
    chunk_rows: int = 1024,
) -> None:
    """Subset a CSR/CSC matrix, streaming it a block of entries at a time."""
    fan_out_sparse_matrix(
        src, name, [(dst_parent, obs_idx, var_idx)], chunk_rows=chunk_rows
    )


#: The least a block of a sparse matrix reads, `data` and `indices` together:
#: the read budget (`sparse_block_entries`).
SPARSE_BLOCK_BYTES = TARGET_READ_BYTES


def sparse_block_entries(n_rows: int, nnz: int, chunk_rows: int, *, entry_bytes: int) -> int:
    """Entries a block of a sparse matrix holds: as many as `chunk_rows`
    rows hold on average, in either layout, and never fewer than fill
    `SPARSE_BLOCK_BYTES` of `data` and `indices` together, `entry_bytes`
    an entry.

    Blocks were 4,096 majors, whatever --chunk said. Of a CSC matrix that is
    4,096 genes across every cell, a block growing with n_obs: 270M entries,
    several GB, at a million cells (F032).

    Without the floor, a block of a narrow matrix was a small read: 1,024
    rows of 480 genes, about 800 KB of `data` and `indices`. On Lustre each
    read waits for the network, so a subset of a 6.7 GB store took 6.4 to
    6.9 minutes on one node, most of it waiting; with the floor it took 1.5
    to 2.1 minutes on the same node, at the same peak memory. A dense array
    is copied in reads of the same size (`_chunk_step`).
    """
    per_row = -(-int(nnz) // max(1, int(n_rows))) if nnz else 1
    return entry_read_size(int(chunk_rows) * max(1, per_row), entry_bytes=entry_bytes,
                           minimum_bytes=SPARSE_BLOCK_BYTES)


def _sparse_blocks(
    indptr: np.ndarray,
    budget: int,
    selections: List[Optional[np.ndarray]],
) -> Iterator[Tuple[int, int, int, int]]:
    """`(first, stop, lo, hi)` for each block: majors `[first, stop)`, of
    which entries `[lo, hi)` are read.

    A block takes whole majors while they fit `budget` entries; a major
    holding more is read in parts of `budget`, a block each (then `stop`
    is `first + 1`). Majors no selection keeps are skipped, and a block is
    read only from the first to the last major some selection keeps in it.
    """
    n_major = indptr.size - 1
    whole = any(sel is None for sel in selections)
    # Every major some selection keeps, once: one search a block, not one
    # for each of `split`'s outputs.
    kept = None if whole else np.unique(np.concatenate(
        [np.asarray(sel, dtype=np.int64) for sel in selections] or [np.empty(0, np.int64)]
    ))

    def next_kept(m: int) -> Optional[int]:
        if whole:
            return m if m < n_major else None
        i = int(np.searchsorted(kept, m, side="left"))
        return int(kept[i]) if i < kept.size else None

    def last_kept(stop: int) -> int:
        if whole:
            return stop - 1
        return int(kept[int(np.searchsorted(kept, stop, side="left")) - 1])

    m = next_kept(0)
    at = None  # within major m, when it is being read in parts
    while m is not None and m < n_major:
        start = int(indptr[m]) if at is None else at
        if at is None:
            stop = int(np.searchsorted(indptr, start + budget, side="right")) - 1
            stop = min(stop, n_major)
            if stop > m:
                hi = int(indptr[last_kept(stop) + 1])
                yield m, stop, start, hi
                m = next_kept(stop)
                continue
        # Major m holds more than a block: a part of it.
        end = min(start + budget, int(indptr[m + 1]))
        yield m, m + 1, start, end
        if end >= int(indptr[m + 1]):
            m, at = next_kept(m + 1), None
        else:
            at = end


def fan_out_sparse_matrix(
    src: Any,
    name: str,
    targets: List[MatrixTarget],
    *,
    chunk_rows: int = 1024,
    share: Optional[int] = None,
) -> None:
    """Write one subset of a CSR/CSC matrix per target, reading it once.

    The source is read a block of entries at a time -- about as many as
    `chunk_rows` rows hold, and at least `SPARSE_BLOCK_BYTES` of them
    (`sparse_block_entries`), whole majors where
    they fit and a major too large for one block in parts -- and each block
    is read once, only from the first to the last major any target keeps,
    then shared out among the targets. Peak memory is set by the block,
    not the matrix, in either layout and along either axis.

    This is what makes `split` one pass. An earlier version subset once per
    target, reading the span of each target's own selected rows; when the
    groups were interleaved that span was nearly the whole matrix, so a split
    into k groups read and decompressed X k times.

    Each output's `data` and `indices` keep the source's chunks and shards,
    and are written a whole unit at a time (`RowWriter`), cut to `share`.
    """
    enc = _decode_attr(src.attrs.get("encoding-type", b""))
    if enc not in spec.SPARSE_TYPES:
        raise ValueError(f"Unsupported sparse encoding type: {enc}")

    shape = src.attrs.get("shape", None)
    if shape is None:
        raise ValueError("Sparse matrix group missing 'shape' attribute.")
    n_rows, n_cols = int(shape[0]), int(shape[1])

    data_ds, indices_ds = src["data"], src["indices"]
    indptr = np.asarray(src["indptr"][...], dtype=np.int64)
    csr = enc == spec.CSR_MATRIX
    n_major, n_minor = (n_rows, n_cols) if csr else (n_cols, n_rows)

    outputs: List[_SparseOutput] = []
    lengths = np.diff(indptr)
    for target in targets:
        # A fourth element names this target's matrix, where it differs
        # from `name`: one read can then fill X and a layer alike.
        dst_parent, obs_idx, var_idx = target[:3]
        out_name = target[3] if len(target) > 3 else name
        major_idx, minor_keep = (obs_idx, var_idx) if csr else (var_idx, obs_idx)
        _check_sorted(major_idx, "obs" if csr else "var")
        out_shape = (
            len(obs_idx) if obs_idx is not None else n_rows,
            len(var_idx) if var_idx is not None else n_cols,
        )
        outputs.append(
            _SparseOutput(
                src,
                dst_parent,
                out_name,
                enc,
                out_shape,
                major_idx,
                _minor_remap(minor_keep, n_minor),
                n_major,
                share,
                # The most entries it can hold: its majors' entries.
                int(lengths.sum()) if major_idx is None else int(lengths[major_idx].sum()),
            )
        )

    del lengths
    budget = sparse_block_entries(
        n_rows, int(indptr[-1]) if indptr.size else 0, chunk_rows,
        entry_bytes=np.dtype(data_ds.dtype).itemsize + np.dtype(indices_ds.dtype).itemsize,
    )
    for first, stop, lo, hi in _sparse_blocks(
        indptr, budget, [out.selection for out in outputs]
    ):
        if hi > lo:
            block_indices = np.asarray(indices_ds[lo:hi])
            block_data = np.asarray(data_ds[lo:hi])
        else:
            block_indices = np.empty(0, dtype=indices_ds.dtype)
            block_data = np.empty(0, dtype=data_ds.dtype)

        for out in outputs:
            at, rows = _selected(out.selection, first, stop)
            if rows.size:
                out.take(at, rows, indptr, lo, hi, block_indices, block_data)
        # Let go of the block before the next is read: still held, it sat
        # beside the next one's reads, half a block more at the peak.
        del block_indices, block_data

    for out in outputs:
        out.finish()


def _growable(group: Any, name: str, dtype: Any) -> Any:
    """Create an empty 1-D scratch dataset that can be extended as blocks arrive.

    For intermediate buffers only: it forwards no storage settings. Output
    arrays go through `_growable_like`, which lays them out like the source.
    """
    if is_zarr_group(group):
        return group.create_array(name, shape=(0,), dtype=dtype, chunks=(65536,))
    return group.create_dataset(
        name, shape=(0,), maxshape=(None,), dtype=dtype, chunks=(65536,)
    )


def _sparse_dataset(
    group: Any,
    name: str,
    dtype: np.dtype,
    n: int,
    template: Any,
    *,
    compression: Optional[str] = None,
    unit_bytes: Optional[int] = None,
) -> Any:
    """A 1-D dataset of `n` elements laid out like `template`.

    Forwarding compression and chunking matters more here than anywhere
    else: the point of a dtype change is usually to make the file smaller,
    and creating the output with a fixed 65,536-element chunk made a
    2,400-nonzero matrix allocate 786 KB of mostly empty chunk -- eight
    times the source, from a conversion asked for to halve it.

    Its unit (shard, or chunk) holds at most `unit_bytes`, what a writer
    filling it through `RowWriter` holds: by default half of
    `WRITE_UNIT_BYTES`.
    """
    if unit_bytes is None:
        unit_bytes = WRITE_UNIT_BYTES // 2
    backend = _target_backend(group)
    kw = dataset_create_kwargs(template, target_backend=backend, dst_parent=group)
    itemsize = np.dtype(dtype).itemsize
    # A unit cut to what `RowWriter` holds: writers fill these a block at
    # a time, and anndata's shard of a whole array may be a gigabyte.
    kw = fit_chunks(kw, (n,), backend=backend, itemsize=itemsize, unit_bytes=unit_bytes)
    if compression is not None:
        kw = with_compression(
            kw, compression, shape=(n,), dtype=dtype, backend=backend,
            zarr_format=zarr_format_of(group),
        )
    if "chunks" not in kw and n:
        kw["chunks"] = (min(n, 1 << 16, max(1, unit_bytes // itemsize)),)
    return create_dataset(group, name, shape=(n,), dtype=dtype, **kw)


def _growable_like(
    group: Any,
    name: str,
    dtype: np.dtype,
    template: Any,
    *,
    compression: Optional[str] = None,
    share: Optional[int] = None,
    size: Optional[int] = None,
) -> RowWriter:
    """Like `_sparse_dataset`, but extensible for a size not yet known: a
    `RowWriter` that grows it, appended to with `_append`. Flush it once the
    last entries are in.

    The sparse writers of subset and concat once used a bare growable
    dataset here, which dropped the source's compression: their `data` and
    `indices` were written uncompressed whatever the input. They dropped its
    shard too, and kept the inner chunk: 245 elements, a file each, under
    anndata 0.13 (F033). The shard is kept now, cut to `share` bytes (by
    default half of `WRITE_UNIT_BYTES`: `data` and `indices` come as a
    pair), and written whole. `size`, an upper bound on the entries it will
    hold, clamps the shard (and the chunk) to it: an output of a few
    thousand entries carried the source's shard of millions, and its index.
    """
    backend = _target_backend(group)
    kw = dataset_create_kwargs(template, target_backend=backend, dst_parent=group)
    if compression is not None:
        kw = with_compression(
            kw, compression, shape=(0,), dtype=dtype, backend=backend,
            zarr_format=zarr_format_of(group),
        )
    chunks = kw.pop("chunks", None)
    kw["chunks"] = (int(chunks[0]),) if chunks else (1 << 16,)
    if kw.get("shards"):
        kw["shards"] = (int(kw["shards"][0]),)
    if size is not None and size > 0:
        step = min(kw["chunks"][0], int(size))
        kw["chunks"] = (step,)
        if kw.get("shards"):
            kw["shards"] = (max(step, min(kw["shards"][0], -(-int(size) // step) * step)),)
            kw["shards"] = ((kw["shards"][0] // step) * step,)
    budget = WRITE_UNIT_BYTES // 2 if share is None else share
    kw = cut_unit(kw, (0,), np.dtype(dtype).itemsize, budget)
    if is_zarr_group(group):
        ds = group.create_array(name, shape=(0,), dtype=dtype, **kw)
    else:
        ds = group.create_dataset(
            name, shape=(0,), maxshape=(None,), dtype=dtype, **fit_fill(kw, dtype)
        )
    return RowWriter(ds, grow=True, budget=budget)


def _append(ds: Any, values: np.ndarray) -> None:
    """Append a block to a growable 1-D dataset, or to its `RowWriter`."""
    if values.size == 0:
        return
    if isinstance(ds, RowWriter):
        ds.write(values)
        return
    start = ds.shape[0]
    ds.resize((start + values.size,))
    ds[start:] = values


def subset_matrix_entry(
    obj: Any,
    dst_parent: Any,
    name: str,
    obs_idx: Optional[np.ndarray],
    var_idx: Optional[np.ndarray],
    *,
    chunk_rows: int,
    entry_label: str,
) -> None:
    fan_out_matrix_entry(
        obj,
        name,
        [(dst_parent, obs_idx, var_idx)],
        chunk_rows=chunk_rows,
        entry_label=entry_label,
    )


def fan_out_matrix_entry(
    obj: Any,
    name: str,
    targets: List[MatrixTarget],
    *,
    chunk_rows: int,
    entry_label: str,
    share: Optional[int] = None,
) -> None:
    if is_dataset(obj):
        fan_out_dense_matrix(obj, name, targets, chunk_rows=chunk_rows, share=share)
        return

    if is_group(obj):
        enc = spec.encoding_type(obj)
        if enc in spec.SPARSE_TYPES:
            fan_out_sparse_matrix(obj, name, targets, chunk_rows=chunk_rows, share=share)
            return
        if enc == spec.DATAFRAME:
            # obsm/varm may hold a dataframe; it is row-aligned like obs/var.
            for dst_parent, row_idx, _ in targets:
                subset_axis_group(obj, dst_parent.create_group(name), row_idx)
            return
        raise ValueError(f"Unsupported {entry_label} encoding type: {enc}")

    raise ValueError(f"Unsupported {entry_label} object type")


HANDLED_KEYS = frozenset(
    {"obs", "var", "X", "layers", "obsm", "varm", "obsp", "varp", "uns", "raw"}
)


@dataclass
class Target:
    """One output store of a subset, with the rows it keeps on each axis.

    `var_keep` is the names behind `var_idx`, for matching `raw/var`, which
    has its own var axis.
    """

    root: Any
    obs_idx: Optional[np.ndarray]
    var_idx: Optional[np.ndarray]
    var_keep: Optional[Set[str]] = None
    raw_var_idx: Optional[np.ndarray] = None


@dataclass(frozen=True)
class SubsetPlan:
    """Validated selections for one already-open source and destination."""

    obs_idx: Optional[np.ndarray]
    var_idx: Optional[np.ndarray]
    var_keep: Optional[Set[str]] = None
    raw_var_idx: Optional[np.ndarray] = None


def plan_subset(src: Any, obs_idx=None, var_idx=None, *, var_keep=None, raw_var_idx=None) -> SubsetPlan:
    check_subsettable(src)
    for axis, selected in (("obs", obs_idx), ("var", var_idx), ("raw/var", raw_var_idx)):
        if selected is None:
            continue
        _check_sorted(selected, axis)
        if len(selected) == 0 and axis != "raw/var":
            raise ValueError(f"No {axis} selected. Nothing was written.")
        index, _ = resolve_index(src[axis])
        if len(selected) and (selected[0] < 0 or selected[-1] >= element_len(index)):
            raise ValueError(f"{axis} selection is outside its axis.")
    return SubsetPlan(obs_idx, var_idx, var_keep, raw_var_idx)


def write_subset(src: Any, dst: Any, plan: SubsetPlan, *, chunk_rows: int, console: Console,
                 frame_writer=None, color_writer=None) -> None:
    """Write a validated subset within the caller's single staged transaction.

    The store's own attributes are the caller's: `subset` writes none of
    the source's, as `split` does not, and a merge keeps them all.
    """
    _write_targets(src, [Target(dst, plan.obs_idx, plan.var_idx, plan.var_keep, plan.raw_var_idx)],
                   chunk_rows=chunk_rows, console=console, frame_writer=frame_writer, color_writer=color_writer)


def subset_raw_group(
    src_raw: Any,
    dst: Any,
    obs_idx: Optional[np.ndarray],
    var_keep: Optional[Set[str]],
    *,
    chunk_rows: int,
    console: Console,
) -> None:
    _fan_out_raw(
        src_raw,
        [Target(dst, obs_idx, None, var_keep)],
        chunk_rows=chunk_rows,
        console=console,
    )


def _fan_out_raw(
    src_raw: Any,
    targets: List[Target],
    *,
    chunk_rows: int,
    console: Console,
    share: Optional[int] = None,
    frame_writer=None,
) -> None:
    """Subset a `raw/` group into every target, reading its matrices once.

    `raw` typically holds more genes than the main object, so its var names are
    matched independently rather than reusing the outer var indices -- using
    those would select the wrong columns entirely.
    """
    raw_dsts: List[Any] = []
    raw_var_idxs: List[Optional[np.ndarray]] = []
    for target in targets:
        raw_dst = target.root.create_group("raw")
        copy_attrs(
            src_raw.attrs, raw_dst.attrs, target_backend=_target_backend(target.root)
        )
        spec.set_encoding(raw_dst, spec.RAW)
        raw_dsts.append(raw_dst)

        raw_var_idx: Optional[np.ndarray] = target.raw_var_idx
        if target.var_keep is not None and "var" in src_raw:
            raw_var_names, _ = resolve_index(src_raw["var"], "var")
            raw_var_idx, missing, _ = indices_from_name_set(
                raw_var_names, target.var_keep
            )
            console.print(
                f"[green]Selected {len(raw_var_idx)} raw/var "
                f"(of {element_len(raw_var_names)})[/]"
            )
            if missing:
                console.print(
                    f"[yellow]Warning: {len(missing)} var names not found in raw/var[/]"
                )
        raw_var_idxs.append(raw_var_idx)

    if "var" in src_raw:
        for raw_dst, raw_var_idx in zip(raw_dsts, raw_var_idxs):
            (frame_writer or subset_axis_group)(src_raw["var"], raw_dst.create_group("var"), raw_var_idx)

    if "X" in src_raw:
        fan_out_matrix_entry(
            src_raw["X"],
            "X",
            [
                (raw_dst, target.obs_idx, raw_var_idx)
                for raw_dst, target, raw_var_idx in zip(raw_dsts, targets, raw_var_idxs)
            ],
            chunk_rows=chunk_rows,
            entry_label="raw/X",
            share=share,
        )

    if "varm" in src_raw:
        varm_dsts = [_ensure_group(raw_dst, "varm") for raw_dst in raw_dsts]
        for key in src_raw["varm"].keys():
            entry = src_raw["varm"][key]
            if frame_writer is not None and is_group(entry) and spec.encoding_type(entry) == spec.DATAFRAME:
                for parent, selected in zip(varm_dsts, raw_var_idxs):
                    frame_writer(entry, parent.create_group(key), selected)
                continue
            fan_out_matrix_entry(
                entry,
                key,
                [
                    (varm_dst, raw_var_idx, None)
                    for varm_dst, raw_var_idx in zip(varm_dsts, raw_var_idxs)
                ],
                chunk_rows=chunk_rows,
                entry_label=f"raw/varm:{key}",
                share=share,
            )

    for key in src_raw.keys():
        if key not in ("X", "var", "varm"):
            for raw_dst in raw_dsts:
                copy_tree(src_raw[key], raw_dst, key)


#: Mapping groups whose entries are matrices, and the axes each entry is
#: aligned to, as the (rows, columns) a target keeps.
_MATRIX_MAPPINGS = {
    "layers": ("obs", "var"),
    "obsm": ("obs", None),
    "varm": ("var", None),
    "obsp": ("obs", "obs"),
    "varp": ("var", "var"),
}

_TASK_LABELS = {"layers": "layer"}


def _axis_idx(target: Target, axis: Optional[str]) -> Optional[np.ndarray]:
    if axis is None:
        return None
    return target.obs_idx if axis == "obs" else target.var_idx


def _write_targets(
    src: Any,
    targets: List[Target],
    *,
    chunk_rows: int,
    console: Console,
    skip: Set[str] = frozenset(),
    verb: str = "Subsetting",
    prune_whole_axes: bool = True,
    frame_writer=None,
    color_writer=None,
) -> None:
    """Write every element of `src`, narrowed, into each target's store.

    Matrices are read once and shared out among the targets; the rest -- the
    dataframes, `uns`, anything unrecognised -- is small or row-proportional,
    and is written target by target with the single-output helpers.
    `skip` names top-level elements the caller writes itself (a MuData
    export keeps obs, obsm, obsp and uns once, for all modalities).

    obs and var, and dataframes in obsm and varm, drop unused categories
    as anndata's subsetting does, on an axis kept whole too;
    `prune_whole_axes=False` leaves such an axis as stored, for a
    conversion that subsets nothing there.
    """
    tasks: List[str] = []
    if "obs" in src:
        tasks.append("obs")
    if "var" in src:
        tasks.append("var")
    if "X" in src:
        tasks.append("X")
    for mapping in _MATRIX_MAPPINGS:
        if mapping in src:
            label = _TASK_LABELS.get(mapping, mapping)
            tasks.extend(f"{label}:{k}" for k in src[mapping].keys())
    if "uns" in src:
        tasks.append("uns")
    # anndata writes a placeholder `raw` even when there is none, and
    # on Zarr that placeholder is an array rather than a group.
    if "raw" in src and is_group(src["raw"]):
        tasks.append("raw")
    elif "raw" in src:
        tasks.append("copy:raw")

    passthrough = [k for k in src.keys() if k not in HANDLED_KEYS]
    if passthrough:
        console.print(
            "[yellow]Copying unrecognised top-level "
            f"{'keys' if len(passthrough) > 1 else 'key'} verbatim: "
            f"{literal(', '.join(sorted(passthrough)))}[/]"
        )
        tasks.extend(f"copy:{k}" for k in passthrough)

    labels = {v: k for k, v in _TASK_LABELS.items()}
    pruned: List[Dict[str, Pruned]] = [{} for _ in targets]
    # What each output may hold to write whole units, its part of what
    # one pass holds across them all (F079).
    share = write_share(len(targets))
    tasks = [t for t in tasks if labels.get(t.split(":", 1)[0], t.split(":", 1)[0]) not in skip
             and not (t.startswith("copy:") and t.split(":", 1)[1] in skip)]

    with Progress(
        SpinnerColumn(finished_text="[green]✓[/]"),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=False,
    ) as progress:
        for task in tasks:
            task_id = progress.add_task(f"[cyan]{verb} {literal(task)}...[/]", total=None)
            if task in ("obs", "var"):
                for target, narrowed in zip(targets, pruned):
                    indices = _axis_idx(target, task)
                    narrowed[task] = (frame_writer or subset_axis_group)(
                        src[task],
                        target.root.create_group(task),
                        indices,
                        prune=prune_whole_axes or indices is not None,
                    )
            elif task == "X":
                X = src["X"]
                pairs = [(t.root, t.obs_idx, t.var_idx) for t in targets]
                if is_dataset(X):
                    fan_out_dense_matrix(X, "X", pairs, chunk_rows=chunk_rows, share=share)
                elif is_group(X):
                    fan_out_sparse_matrix(X, "X", pairs, chunk_rows=chunk_rows, share=share)
                else:
                    for target in targets:
                        copy_tree(X, target.root, "X")
            elif task == "uns":
                for target, narrowed in zip(targets, pruned):
                    copy_tree(src["uns"], target.root, "uns")
                    for axis in ("obs", "var"):  # in anndata's order
                        (color_writer or prune_colors)(target.root["uns"], narrowed.get(axis, {}))
            elif task == "raw":
                _fan_out_raw(
                    src["raw"], targets, chunk_rows=chunk_rows, console=console,
                    share=share, frame_writer=frame_writer,
                )
            elif task.startswith("copy:"):
                key = task.split(":", 1)[1]
                for target in targets:
                    copy_tree(src[key], target.root, key)
            else:
                label, key = task.split(":", 1)
                mapping = labels.get(label, label)
                rows, cols = _MATRIX_MAPPINGS[mapping]
                entry = src[mapping][key]
                if is_group(entry) and spec.encoding_type(entry) == spec.DATAFRAME:
                    # obsm/varm may hold a dataframe, row-aligned like obs
                    # and var, and anndata's subsetting drops its unused
                    # categories as it drops theirs (`as_view` of a frame).
                    for target in targets:
                        indices = _axis_idx(target, rows)
                        (frame_writer or subset_axis_group)(
                            entry,
                            _ensure_group(target.root, mapping).create_group(key),
                            indices,
                            prune=prune_whole_axes or indices is not None,
                        )
                else:
                    fan_out_matrix_entry(
                        entry,
                        key,
                        [
                            (
                                _ensure_group(t.root, mapping),
                                _axis_idx(t, rows),
                                _axis_idx(t, cols),
                            )
                            for t in targets
                        ],
                        chunk_rows=chunk_rows,
                        entry_label=task,
                        share=share,
                    )
            progress.update(
                task_id,
                description=f"[green]{verb} {literal(task)}[/]",
                completed=1,
                total=1,
            )

    for target in targets:
        _ensure_optional_anndata_groups(target.root)


#: Mapping groups whose entries pair one axis with itself: their first two
#: axes are rows, and anndata allows trailing ones, as obsm does.
_PAIRWISE = ("obsp", "varp")


def check_subsettable(src: Any) -> None:
    """Refuse a store holding an element subset cannot narrow.

    Called before the output exists, so a refusal writes nothing: an awkward
    array in obsm used to fail part way through the write. X, the layers
    and raw/X must be 2-D arrays or CSR/CSC groups; an obsp or varp entry an
    array of at least 2-D, or CSR/CSC; an obsm or varm entry an array of any
    rank, CSR/CSC, or a dataframe.
    """
    def check(path: str, obj: Any, ranks: Any, *, frames: bool = False) -> None:
        if is_dataset(obj):
            if ranks(obj.ndim):
                return
            why = f"a {obj.ndim}-D array where a matrix belongs"
        elif is_group(obj):
            enc = spec.encoding_type(obj)
            if enc in spec.SPARSE_TYPES or (frames and enc == spec.DATAFRAME):
                return
            why = f"a group encoded as {enc or 'nothing'}"
        else:
            why = "neither an array nor a group"
        raise ValueError(
            f"Cannot subset {path}: it is {why}, which subset cannot narrow. "
            "Nothing was written."
        )

    def matrix(ndim: int) -> bool:
        return ndim == 2

    def entries(parent: Any, prefix: str, mapping: str, ranks: Any, frames: bool = False) -> None:
        if mapping in parent and is_group(parent[mapping]):
            for key in parent[mapping].keys():
                check(f"{prefix}{mapping}/{key}", parent[mapping][key], ranks, frames=frames)

    if "X" in src:
        check("X", src["X"], matrix)
    entries(src, "", "layers", matrix)
    for mapping in _PAIRWISE:
        entries(src, "", mapping, lambda ndim: ndim >= 2)
    for mapping in ("obsm", "varm"):
        entries(src, "", mapping, lambda ndim: True, frames=True)
    if "raw" in src and is_group(src["raw"]):
        if "X" in src["raw"]:
            check("raw/X", src["raw"]["X"], matrix)
        entries(src["raw"], "raw/", "varm", lambda ndim: True, frames=True)


def _select_axis(
    src: Any,
    axis: str,
    name_file: Optional[Path],
    query: Optional[str],
    console: Console,
) -> Optional[np.ndarray]:
    """Resolve an axis selection from a name list or a query, or None for all."""
    if name_file is None and query is None:
        return None

    if name_file is not None and query is not None:
        raise ValueError(f"Give either --{axis} or --{axis}-query, not both.")

    if query is not None:
        console.print(f"[cyan]Evaluating {axis} query...[/]")
        indices = select_indices(src, axis, query)
        console.print(f"[green]Selected {len(indices)} {axis}[/]")
        if len(indices) == 0:
            raise ValueError(f"The {axis} query matched no rows.")
        return indices

    keep = _read_name_file(name_file)
    console.print(f"[cyan]Found {len(keep)} {axis} names to keep[/]")
    names_ds, _ = resolve_index(src[axis], axis)
    indices, missing, repeated = indices_from_name_set(names_ds, keep)
    if missing:
        # Named, not only counted: a count alone hid a first name that a
        # byte-order mark kept from matching. With nothing matched at all,
        # the refusal follows.
        console.print(_unmatched_warning(missing, len(keep), axis, name_file))
    if repeated:
        # The index repeats names, so a name can stand for several rows;
        # all of them are kept, as anndata's `isin` keeps them.
        console.print(
            f"[yellow]{repeated} of the names match more than one {axis} row "
            f"(the {axis} index repeats names); every matching row is kept[/]"
        )
    console.print(
        f"[green]Selected {len(indices)} {axis} (of {element_len(names_ds)})[/]"
    )
    return indices


def subset_h5ad(
    file: Path,
    output: Optional[Path],
    obs_file: Optional[Path],
    var_file: Optional[Path],
    *,
    chunk_rows: int = 1024,
    console: Console,
    inplace: bool = False,
    obs_query: Optional[str] = None,
    var_query: Optional[str] = None,
    obs_indices: Optional[np.ndarray] = None,
    var_indices: Optional[np.ndarray] = None,
    zarr_format: Optional[int] = None,
    space_check: bool = True,
) -> None:
    """Write a copy of `file` narrowed to the selected obs and/or var.

    Selection comes from a name file, a query, or indices computed by a caller
    such as `split`. Exactly one source per axis.
    """
    has_selection = any(
        x is not None
        for x in (obs_file, var_file, obs_query, var_query, obs_indices, var_indices)
    )
    if not has_selection:
        raise ValueError("At least one of --obs or --var must be provided.")
    if chunk_rows < 1:
        raise ValueError("--chunk must be at least 1.")

    # Refuses -o naming the input (opening it "w" would empty a Zarr source
    # before a single element had been read from it), or a folder.
    dst_path = output_target(file, output, inplace)

    if zarr_format is None and detect_backend(file) == "zarr":
        with open_store(file, "r") as probe:
            zarr_format = probe.zarr_format

    # Rich allows only one live display per console, and the progress bar
    # below is a second one. The spinner is therefore stopped explicitly once
    # the selection is known, rather than left running around it.
    status = console.status("[magenta]Opening files...[/]")
    status.start()
    try:
        # The output is written beside its destination and renamed into place
        # only once complete, so a failure leaves any existing output (or,
        # with --inplace, the source) as it was. The source is opened inside
        # the staging block, so it is closed before it is renamed aside.
        with staged_outputs([dst_path]) as (temp,), open_store(
            file, "r"
        ) as src_store:
            src = src_store.root

            # The selection is resolved before the output exists: a query
            # that fails must not leave an empty store behind.
            obs_idx = (
                obs_indices
                if obs_indices is not None
                else _select_axis(src, "obs", obs_file, obs_query, console)
            )
            var_idx = (
                var_indices
                if var_indices is not None
                else _select_axis(src, "var", var_file, var_query, console)
            )
            for axis, idx, name_file in (
                ("obs", obs_idx, obs_file),
                ("var", var_idx, var_file),
            ):
                if idx is not None and len(idx) == 0:
                    # An empty store is never what was meant -- typically
                    # barcodes without the "-1" the index carries -- and
                    # with --inplace it replaced the user's data.
                    source = f"the names in '{name_file}'" if name_file else "the selection"
                    raise ValueError(
                        f"No {axis} selected: none of {source} is in the "
                        f"store's {axis} index. Nothing was written."
                    )

            # A store subset cannot narrow is refused before the space check,
            # as it was before planning moved here.
            plan = plan_subset(src, obs_idx, var_idx)
            check_free_space(
                dst_path,
                lambda: estimated_size(file, src, [(obs_idx, var_idx)]),
                check=space_check,
            )

            # raw/ has its own var axis, so it is matched by name rather than
            # by reusing these indices.
            if var_idx is not None and "var" in src:
                plan = replace(plan, var_keep=set(read_names(src, "var", var_idx)))

            status.stop()

            with open_store(temp, "w", zarr_format=zarr_format) as dst_store:
                write_subset(src, dst_store.root, plan, chunk_rows=chunk_rows, console=console)
    finally:
        status.stop()


def _kept(src: Any, axis: str, indices: Optional[np.ndarray]) -> float:
    """The fraction of `axis` a selection keeps, for sizing the output."""
    if indices is None or axis not in src:
        return 1.0
    try:
        total = element_len(resolve_index(src[axis], axis)[0])
    except Exception:  # pragma: no cover - an axis without an index
        return 1.0
    return min(1.0, len(indices) / total) if total else 1.0


#: The axes each top-level element other than a matrix is aligned to, for
#: sizing a subset: it keeps about the product of the shares of these that
#: the selection keeps. obsp and varp by their rows alone, not their
#: square: a selection that is one cluster keeps most of each kept cell's
#: neighbours.
_SIZED_BY = {
    "obs": ("obs",),
    "obsm": ("obs",),
    "obsp": ("obs",),
    "var": ("var",),
    "varm": ("var",),
    "varp": ("var",),
}


#: What one output keeps: its obs and var indices, None for a whole axis.
Selection = Tuple[Optional[np.ndarray], Optional[np.ndarray]]


def estimated_size(file: Path, src: Any, selections: Sequence[Selection]) -> float:
    """Bytes on disk the subsets of `file` take, about: one output for each
    `(obs_idx, var_idx)` in `selections`.

    In each output, each element is scaled by the share it keeps of the axes
    it is aligned to: X and the layers by obs and var, but a sparse one's
    offsets by its major axis alone; raw's matrix by obs and raw's own var;
    the rest as `_SIZED_BY` says. An element aligned to neither, such as
    uns, is copied whole into every output. What the elements leave of the
    store's size, its own structure, is counted once. The whole store
    scaled by both shares assumed everything shrank with var: keeping 1 of
    100 genes of a store whose obsm was most of it asked for 1% of an
    output nearly its size (F189). A split scaled it by the rows its groups
    keep, though every group's store holds the whole of uns and of the
    other axis.
    """
    shares = [
        {"obs": _kept(src, "obs", obs_idx), "var": _kept(src, "var", var_idx)}
        for obs_idx, var_idx in selections
    ]
    if len(shares) == 1 and shares[0]["obs"] == shares[0]["var"] == 1.0:
        return float(disk_size(file))
    raw = src["raw"] if "raw" in src and is_group(src["raw"]) else None
    for share, kept in zip(shares, _raw_var_shares(raw, selections)):
        share["raw_var"] = kept
    total, size_of = _sizer(file)
    measured = 0
    needed = 0.0
    for key in src.keys():
        for size, axes in _pieces(key, src[key], size_of):
            measured += size
            for share in shares:
                needed += size * float(np.prod([share[axis] for axis in axes]))
    return needed + max(0.0, total - measured)


def _pieces(key: str, obj: Any, size_of: Any) -> Iterator[Tuple[int, Tuple[str, ...]]]:
    """The bytes of a top-level element, with the axes they scale by."""
    if key == "X":
        yield from _matrix_pieces(obj, ("obs", "var"), size_of)
    elif key == "layers" and is_group(obj):
        for name in obj.keys():
            yield from _matrix_pieces(obj[name], ("obs", "var"), size_of)
    elif key == "raw" and is_group(obj):
        for part in obj.keys():
            if part == "X":
                yield from _matrix_pieces(obj[part], ("obs", "raw_var"), size_of)
            else:
                yield size_of(obj[part]), ("raw_var",) if part in ("var", "varm") else ()
    else:
        yield size_of(obj), _SIZED_BY.get(key, ())


def _matrix_pieces(
    obj: Any, axes: Tuple[str, str], size_of: Any
) -> Iterator[Tuple[int, Tuple[str, ...]]]:
    """A matrix's bytes, with the axes they scale by: a sparse matrix's
    `indptr`, an offset for each row of CSR or column of CSC, keeps its
    length through a subset of the other axis."""
    kind = spec.encoding_type(obj) if is_group(obj) else None
    if kind in (spec.CSR_MATRIX, spec.CSC_MATRIX) and "indptr" in obj:
        offsets = size_of(obj["indptr"])
        yield size_of(obj) - offsets, axes
        yield offsets, (axes[0] if kind == spec.CSR_MATRIX else axes[1],)
    else:
        yield size_of(obj), axes


def _sizer(file: Path) -> Tuple[float, Any]:
    """The store's size on disk, and a function giving an element's.

    A Zarr store is walked once for both, as `disk_size` walks it; asking
    zarr each array's stored bytes walked it again. HDF5 says what each
    dataset holds without a walk.
    """
    path = Path(file)
    if not path.is_dir():
        return float(disk_size(path)), _stored_size
    total = 0
    folders: Dict[str, int] = {}
    for folder, _, files in os.walk(path):
        here = 0
        for name in files:
            try:
                here += os.lstat(os.path.join(folder, name)).st_size
            except OSError:  # pragma: no cover - removed while walking
                pass
        total += here
        relative = os.path.relpath(folder, path)
        if relative != os.curdir:
            parts = relative.split(os.sep)
            for depth in range(1, len(parts) + 1):
                key = "/".join(parts[:depth])
                folders[key] = folders.get(key, 0) + here
    return float(total), lambda obj: folders.get(str(obj.path).strip("/"), 0)


def _raw_var_shares(raw: Any, selections: Sequence[Selection]) -> List[float]:
    """The most of raw's own var each selection keeps.

    raw keeps the selected var by name, so no more of its own than were
    selected; reading its names to say exactly is the write's to do.
    """
    total = 0
    if raw is not None and "var" in raw:
        try:
            total = element_len(resolve_index(raw["var"], "var")[0])
        except Exception:  # pragma: no cover - a raw/var without an index
            total = 0
    return [
        min(1.0, len(var_idx) / total) if var_idx is not None and total else 1.0
        for _, var_idx in selections
    ]


def _stored_size(obj: Any) -> int:
    """Bytes the datasets in `obj` take on disk, compressed.

    Asked of the backend (an HDF5 dataset's storage size, a Zarr array's
    stored bytes), which counts only what was written: no data is read.
    """
    if is_group(obj):
        return sum(_stored_size(obj[key]) for key in obj.keys())
    if not is_dataset(obj):  # pragma: no cover - neither, as a link can be
        return 0
    try:
        if hasattr(obj, "id"):
            return int(obj.id.get_storage_size())
        # A Zarr store in a folder is walked instead (`_sizer`).
        return int(obj.nbytes_stored())  # pragma: no cover - one that is not
    except Exception:  # pragma: no cover - a backend that cannot say
        return int(getattr(obj, "nbytes", 0))


def _open_output_limit() -> int:
    """How many output stores `split_h5ad` may hold open at once.

    Each open HDF5 file costs a descriptor, and the soft limit is 256 on
    macOS and 1024 on most Linux systems by default. A quarter of it leaves
    room for everything else the process has open.
    """
    try:
        import resource

        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (ImportError, OSError, ValueError):  # pragma: no cover - Windows
        return 64
    if soft == resource.RLIM_INFINITY:
        return 1024
    return max(8, min(1024, soft // 4))


#: A split into more groups than this makes one pass per batch of this many,
#: rather than running out of file descriptors.
MAX_OPEN_OUTPUTS = _open_output_limit()

#: The metadata cache of each HDF5 output `split_h5ad` holds open. HDF5's
#: own starts at 2 MB and grows to 32 MB, and keeps the text a file is given
#: (variable-length strings live in its global heap) until the file closes:
#: obs's 300,000 names, copied into each of 120 outputs of a `split --axis
#: var`, held 8 MB in each, 960 MB in all, where the matrix's fan-out held 30
#: MB (F230). At 64 KB those 120 copies held 5 MB, and split by 100 groups
#: of 20,000 genes' names took 4.2 s and 219 MB where it took 5.4 s and 567.
SPLIT_METADATA_CACHE = 1 << 16


def _bound_metadata_cache(root: Any) -> None:
    """Hold an HDF5 store's metadata cache to `SPLIT_METADATA_CACHE`."""
    if not is_hdf5_group(root):
        return
    file_id = root.file.id
    config = file_id.get_mdc_config()
    config.set_initial_size = True
    config.initial_size = config.max_size = SPLIT_METADATA_CACHE
    config.min_size = min(config.min_size, SPLIT_METADATA_CACHE)
    file_id.set_mdc_config(config)


#: How many outputs a pass writes, whatever the descriptor limit allows. An
#: open HDF5 file costs about 0.6 MB however it is opened -- the library's
#: own per-file structures; a chunk cache changes nothing, and a smaller
#: metadata cache only what text it is given (`SPLIT_METADATA_CACHE`) -- so
#: with a container's high limit, 1,024 outputs a pass took RSS to about 1
#: GB, following the number of groups rather than --chunk (F079). And every
#: output's units are cut to its share of `WRITE_BUFFER_BYTES`, a row or two
#: each at 1,024 of them. 128 holds the files near 80 MB and a share at 1
#: MiB, for a pass more per 128 groups.
MAX_OUTPUTS_PER_PASS = 128


def split_h5ad(
    file: Path,
    outputs: List[Tuple[Path, Optional[np.ndarray], Optional[np.ndarray]]],
    *,
    chunk_rows: int = 1024,
    console: Console,
    zarr_format: Optional[int] = None,
) -> None:
    """Write one subset of `file` per ``(path, obs_idx, var_idx)`` in `outputs`.

    Equivalent to calling :func:`subset_h5ad` once per output, but every
    matrix is read once for all of them (per batch of `MAX_OPEN_OUTPUTS`)
    rather than once per output.
    """
    if zarr_format is None and detect_backend(file) == "zarr":
        with open_store(file, "r") as probe:
            zarr_format = probe.zarr_format

    per_pass = min(MAX_OPEN_OUTPUTS, MAX_OUTPUTS_PER_PASS)
    for start in range(0, len(outputs), per_pass):
        batch = outputs[start : start + per_pass]
        with ExitStack() as stack:
            src = stack.enter_context(open_store(file, "r")).root
            targets = []
            for path, obs_idx, var_idx in batch:
                # No chunk cache: every chunked array is written whole units
                # at a time (`RowWriter`), and an HDF5 cache for each dataset
                # of each of up to 1,024 open outputs, holding the chunks it
                # was given until closed, took RSS to about 1 GB (F079).
                dst = stack.enter_context(
                    open_store(path, "w", zarr_format=zarr_format, chunk_cache=0)
                ).root
                _bound_metadata_cache(dst)
                var_keep = (
                    set(read_names(src, "var", var_idx))
                    if var_idx is not None and "var" in src
                    else None
                )
                targets.append(Target(dst, obs_idx, var_idx, var_keep))
            _write_targets(src, targets, chunk_rows=chunk_rows, console=console)
