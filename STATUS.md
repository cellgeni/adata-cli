# Status

Working notes on what is in progress and what comes next. Updated as work
moves; the plan of record for the current item is in the section below.

## Released

| Version | What | Issues |
|---|---|---|
| 0.17.10 | numcodecs 0.16.6 or later, which refuses to unpickle unless asked; the image no longer ships 0.16.5 | #134 |
| 0.17.9 | A Zarr store naming a codec adata does not decode is refused when opened: numcodecs' `pickle`, which a v2 store could name for any text array, ran its author's code on the first read | #132 |
| 0.17.8 | Sparse matrices read at least 32 MiB at a time (`subset` of a narrow matrix on Lustre in a quarter of the time); no numpy huge pages, which stalled writes on nodes with fragmented memory; Performance on cluster storage page and the `benchmarks/lustre/` probe | #129, #130 |
| 0.17.7 | `import dataframe --categorical` keeps numeric-looking labels (leiden's 0, 1, 10) as categoricals of their text; `convert --feature-type` / `--split-feature-types` take a 10x input with no feature types (Cell Ranger 2) as gene expression; every tag gets its GitHub release from the changelog | #124, #127, #114 |
| 0.17.6 | Audit fixes, waves 3 and 4 (streaming): reads and writes follow the source's chunks and Zarr v3 shards, each shard written once; `recast` checks and converts in `--chunk` blocks; `split`'s memory no longer grows with its groups; pickle arrays checked before use; 16-bit images export as they are; plain-line logs and names printed as stored; h5py >= 3.16 | #96, #97, #101, #103 |
| 0.17.5 | Audit fixes, wave 2 (fidelity): scanpy's marker genes and anndata 0.7 files survive every copy, data held outside an h5ad refused; subset/split keep every named row and subset every element as anndata; concat takes any number of inputs in anndata's order; 10x, MTX, Parse, CellBender, loom, SCope and MuData fixes; release pipeline hardened, image non-root; zarr >= 3.2 | #93, #94, #95, #99, #100, #102 |
| 0.17.4 | Audit fixes, wave 1 (data safety): every writer staged and checked, close errors fail the command, `--chunk` at least 1, a free-space check; text/MTX/dense imports refuse what they cannot read; concat refuses repeated var names and keeps missing values and dtypes; import/export type values as pandas does; Pillow 13 | #89, #90, #91, #92, #98 |
| 0.17.3 | Space Ranger's analysis (clusters, UMAP, PCA) for Visium spots and HD bins; `convert` works on fresh installs (broken since 0.7.0) | #85, #88 |
| 0.17.2 | Visium HD segmented cells (Space Ranger 4): centroids, areas and Space Ranger's analysis | #83 |
| 0.17.1 | Visium HD, one bin size at a time, with the new `spatial` extra (pyarrow) | #81 |
| 0.17.0 | `convert` reads Visium (Space Ranger 1–4) and Xenium (XOA 1–4) with positions, images and Xenium's analysis | #79 |
| 0.16.2 | Documentation site (guides, troubleshooting, a page per format); `export image` writes PNG to stdout without `-o` | #76, #77 |
| 0.16.1 | `subset`, `split` and the MuData export narrow categoricals (and their colours) as anndata's subsetting does | #74 |
| 0.16.0 | MuData `.h5mu` read (each modality, global parts on its cells) and written (split by feature type); copies of anndata 0.7 dataframes readable | #31, #72 |
| 0.15.0 | `convert --scope` writes SCope looms; `concat` stacks obsm dataframes and merges varm; loom attribute-name clashes resolved before writing | #61, #69, #70 |
| 0.14.0 | pycisTopic pickles (optional `pickle` extra) | #28 |
| 0.13.0 | Delimited text tables and plain HDF5 matrices | #25 |
| 0.12.0 | SCope loom import | #27 |

The conversion epic's sub-issues (#21–#30) are all done and ticked in #20.

## In progress

The fixes from the December 2026 audit of 0.17.8: epic #149, 86 findings
(F165-F250) in 16 batches, #133-#148. Wave 0 is done: B0 (#133), Zarr
codecs that ran code, in 0.17.9 with advisory GHSA-q5v7-469m-2xj2; and B0b
(#134), a patched numcodecs, in 0.17.10. Next is wave 1 (B1-B6, #135-#140)
for 0.17.11, once the epic's proposed decisions for it are confirmed.
Repository settings steps 1 to 3 are applied (2026-12-04); the rest are in
S (#148).

The fixes from the October 2026 audit (epic #87, 164 findings in 16
batches) finished with 0.17.6. The batch names B1 to B10 in the follow-ups
below are October's.

### Direct-I/O reader for HDF5 inputs (branch `feat/direct-io`)

The Lustre probe (0.17.8) found every library held to 260-500 MB/s on an
uncompressed h5ad, fetching one chunk at a time through the page cache,
where plain O_DIRECT reads of the same file in 16 MiB requests, 16-32 in
flight, reached 4-5 GB/s. Decisions:

- Our own reader (`storage/rawio.py`), not another library's; h5py stays
  for everything it does not handle (filters, text, compound, fancy
  indexing), so outputs are the same either way.
- Opt-in: `--io auto|direct|h5py` and `ADATA_IO`, default `h5py`.
  `auto` (Lustre and NFS by `/proc/self/mountinfo`, `storage/fsinfo.py`)
  becomes the default only after farm measurements of this build; the NFS
  settings are provisional until then.
- Memory is one fixed budget, `ADATA_IO_BUFFER` (256M), read-ahead
  included; the sparse block floor rises to half of it while the reader is
  on.

Steps:

- [x] `fsinfo.py`, `rawio.py` (chunk map, coalesced requests on a thread
      pool, O_DIRECT with a buffered fallback, read-ahead, budget)
- [x] Wired through `open_store("r")` and `open_hdf5` (converters); `--io`
      on every command that reads a store; status line
- [x] Tests against h5py byte for byte, CLI outputs both ways against
      anndata, cost guards (maps built once, whole requests, no h5py read
      of X)
- [x] Docs: commands reference, pipelines guide, developers/AGENTS
- [x] PR #150, into its own branch `direct-io` (cut from `main` at
      0.17.10), kept apart from `dev` while the audit work lands there
- [x] Review fixes (chunk maps and assembly buffers bounded), green CI
- [ ] Farm measurements of this build against h5py (another session);
      nothing has timed it yet
- [ ] Then decide where it lands (`dev` after the audit, or a release of
      its own) and whether `auto` becomes the default on Lustre and NFS

## Follow-ups noticed

- From the Lustre probe (0.17.8; docs/reference/cluster-storage.md), what
  could make `adata` faster, in order:
  - compress gzip HDF5 outputs on several cores (gzip h5ad, 10x `.h5` and
    back spend 62 to 74% compressing on one), with `write_direct_chunk`;
  - threaded gzip and faster number formatting for Matrix Market and the 10x
    MTX folder;
  - a faster Matrix Market parser: DuckDB parsed and sorted the same file 5.8
    times as fast;
  - a direct-I/O reader of HDF5 chunks, many in flight (Lustre reads 4 to 5
    GB/s that way, against h5py's 450); on NFS, zarr's parallel reads were
    already 3.8 times h5py's;
  - concat's sparse blocks (`_entries_per_block`, which also sizes its CSC
    buckets) and recast's have no 32 MiB floor yet.

  zarrs' direct I/O was measured and dropped: it wrote uncompressed data
  more slowly than without it.
- From #127: `convert` from h5ad refuses `--feature-type` and
  `--split-feature-types`; they could filter on var's `feature_types`
  column, so one h5ad converted from a multiome `.h5` splits as the `.h5`
  would.
- From #124 (`--categorical` now reads numeric-looking labels as text):
  - `import dataframe --keep-dtypes`, to keep the encodings the existing
    frame has for columns of the same name (category order, `ordered`,
    numeric dtypes), so a pipeline need not list every categorical.
  - An import that adds or replaces only the CSV's columns, joined on the
    index, and leaves the frame's other columns as they are ("attach
    metadata" without a round trip of the whole frame).
- From waves 3 and 4 of the October audit fixes (those the December audit
  filed are in #149):
  - The transpose's scratch lives inside a Zarr output and is appended to
    unbuffered, about 135 times its writes; an HDF5 scratch beside the
    output, as concat has, would fix it (B3b, B6a, B6b).
  - recast's sparse reads are a fixed million entries, not `--chunk`; and
    `concat`, `recast` and `export` read `--chunk` rows where one chunk
    height is over the read budget, with column tiles only in `subset`,
    `split` and `convert` (B6a, B6b).
  - `convert` has no `--chunk`: the cisTopic and MuData converters use a
    fixed byte budget (B8b, B8c).
  - `test_write_safety.py::test_export_writes_to_devices_and_pipes_as_they_are`
    failed once in a dozen local runs on macOS, and again under load in the
    December audit's review: its FIFO reader stayed blocked with no writer
    left. The reader thread is not a daemon, so it
    also kept pytest from exiting; a daemon thread would at least let the
    run end (B10).
- From wave 2 of the October audit fixes:
  - The container's base image to Debian trixie (B9; the rest of that
    item, the 3.14 leg, Dependabot and Codecov, is in #139 and #146).
  - Under an outer join, an input lacking some genes counts as lacking varm
    and varp entirely; anndata pads them (B3b; the var columns are F205 in
    #141).
- From wave 1 of the October audit fixes:
  - The dense tile path's temporaries run to about 10-17x the budget, a
    constant factor rather than growth with the input (B2a).
  - The free-space estimate runs low for a dense loom output: no false
    refusals, a weaker check (B1; the var-only subset and the transpose's
    scratch are F189 and F188 in #138).
- `cell_id` (with `in_cell`, `in_nucleus`) on 2 µm bins, from Space Ranger
  4's `barcode_mappings.parquet` (a 0.17.x after the audit fixes).
- Dropped: spatial bundles whose matrix is a MEX folder only. 10x always
  writes the `.h5` beside it, and the refusal points to `--from 10x-mtx`.

## Next candidates (#31)

- alevin-fry USA mode, kallisto | bustools
- Seurat `.h5Seurat`
