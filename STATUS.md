# Status

Working notes on what is in progress and what comes next. Updated as work
moves; the plan of record for the current item is in the section below.

## Released

| Version | What | Issues |
|---|---|---|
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

Faster on Lustre, from the storage and engine probe (`benchmarks/lustre/`,
branch `perf/lustre-probe`, run on the farm in December 2026). The two
cheapest wins first, on `perf/block-bytes-thp`:

- [x] Sparse blocks read at least 32 MiB (`TARGET_READ_BYTES`) of `data` and
  `indices`, whatever `--chunk` says (`sparse_block_entries`). At `--chunk`
  1024 a narrow matrix (4.3M × 480) was read 800 KB at a time. On one
  node `subset --obs` of half its cells took 6.4 to 6.9 minutes on main and
  1.5 to 2.1 with the floor, at the same peak memory (820 MB). Covers
  `subset`, `split` and the 10x-style conversions, all through
  `fan_out_sparse_matrix`.
- [x] `main` turns off numpy's requests for huge pages for the run, unless
  `NUMPY_MADVISE_HUGEPAGE` is set. On a node with fragmented memory each
  page fault of an array of 4 MiB or more waited on a failed compaction:
  a 2 GB write had written nothing after 55 minutes, and took 11 seconds
  with them off.
- [x] Measure `subset` on the probe's spatial store on the farm, at the
  default `--chunk` (above; node-13-16, two rounds of each build).

Next from the probe, in order: compress gzip HDF5 outputs on several
threads; threaded gzip for MTX and 10x-mtx; a faster MTX import parser; a
direct-I/O chunk reader. zarrs' direct I/O was measured and dropped: it
wrote uncompressed data more slowly than without it.

The fixes from the October 2026 audit (epic #87, 164 findings in 16
batches) finished with 0.17.6; the sub-issues (#88–#103) are all done and
ticked in #87. The batch names in the follow-ups below (B1 to B10) are
theirs.

## Follow-ups noticed

- From the Lustre probe: concat's sparse blocks (`_entries_per_block`, which
  also sizes its CSC buckets) and recast's have no 32 MiB floor yet, so a
  narrow matrix is read in small pieces there too.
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
- GitHub releases stopped at 0.11.1: they were cut by hand, and the release
  checklist never said so. PyPI, quay and the benchmark page were unaffected.
  `publish.yml` now creates the release from the changelog section (#114).
  0.12.0 to 0.17.6 were backfilled by hand from the changelog plus each
  tag's benchmark artifact; the next tag is the first end-to-end check.
  GitHub renders each newline in a release body as a line break, so the
  changelog's wrapped lines show ragged there; unwrapping paragraphs when
  the notes are extracted would fix it (review of #114).
- From waves 3 and 4 of the audit fixes:
  - The streaming transpose and other users of `csr_build.BucketSorter`
    append every input block to every bucket, (nnz/chunk)² appends, and
    each bucket holds three growable datasets (1.8 GB at 30,000 buckets).
    The transpose knows its row sizes, so fixed regions as in concat's
    `_ColumnBuckets` would do; concat's `_csc_runs` and recast's
    `_bucket_runs` could then move into `csr_build` (B3b, B6a).
  - The transpose's scratch lives inside a Zarr output and is appended to
    unbuffered, about 135 times its writes; an HDF5 scratch beside the
    output, as concat has, would fix it. It is also missing from recast's
    free-space estimate (B3b, B6a, B6b).
  - recast's sparse reads are a fixed million entries, not `--chunk`; and
    `concat`, `recast` and `export` read `--chunk` rows where one chunk
    height is over the read budget, with column tiles only in `subset`,
    `split` and `convert` (B6a, B6b).
  - `copy_dataset` writes HDF5 text uncompressed: a Zarr to h5ad
    conversion's obs index is about nine times anndata's (B6b).
  - `convert` has no `--chunk`: the cisTopic and MuData converters use a
    fixed byte budget (B8b, B8c).
  - A pickle holding pandas 3's Arrow strings is refused; pycisTopic's
    pandas 1.5 never writes one (B8c).
  - Python warnings reach stderr with their source line; printing them as
    `Warning: ...` lines would match the rest of the output (B5).
  - CI's `external-readers` job is named "10x h5 against scanpy and
    PyTables" and its `compatibility` job "anndata 0.8-0.13", though the
    first checks every converter's reader and the second reads 0.7.8 too.
    Renaming a job changes its required-check name, so it waits for the
    repository settings (B10). `test_concat_versions.py` is an
    `integration` test no CI job runs (B10).
  - `test_write_safety.py::test_export_writes_to_devices_and_pipes_as_they_are`
    failed once in a dozen local runs on macOS: its FIFO reader stayed
    blocked with no writer left. The reader thread is not a daemon, so it
    also kept pytest from exiting; a daemon thread would at least let the
    run end (B10).
- From wave 2 of the audit fixes:
  - CI: a Python 3.14 leg; Dependabot for the pinned actions, uv and base
    image (the pinned actions run on Node 20, which GitHub is retiring); the
    base image to Debian trixie; a Codecov token (B9).
  - Repository settings: the default workflow token can write, and the
    `pypi` environment has no protection rules (B9).
  - Zarr stores need a counterpart to the HDF5 hardening in 0.17.5, outside
    that fix's scope (B5).
  - Flex's `target_sets` group is not carried, and `--make-unique` names
    export with their suffixes (B8a).
  - `formats/textio.py` does not unquote a field that starts with `"`, as
    pandas does; if it did, MTX export could quote such names rather than
    refuse them (B8a).
  - A fixed-width text dataset that HDF5 compressed can inflate far beyond
    its stored size when read whole, as the loom import reads var columns;
    only loom's global attributes are bounded (B8b).
  - Under an outer join, an input lacking some genes counts as lacking var
    columns, varm and varp entirely; anndata pads them (B3b).
  - A numeric `in` list with thousands of values is slow (B4).
- From wave 1 of the audit fixes:
  - `core/csr_build.py`'s on-disk sort makes many small appends, slow for
    a Zarr scratch at small budgets; buffer bucket writes in
    `BucketSorter` (B2a).
  - The dense tile path's temporaries run to about 10-17x the budget, a
    constant factor rather than growth with the input (B2a).
  - `import array obs/<new>` doesn't add the column to `column-order`, so
    anndata doesn't show it (pre-existing, B2b).
  - The free-space estimate runs low for a var-only subset, a dense loom
    output and the transpose's scratch: no false refusals, a weaker check
    (B1).
  - The floors job lets indirect dependencies float, so a new upstream
    release can turn it red, and publish.yml reuses tests.yml (B7).
- `cell_id` (with `in_cell`, `in_nucleus`) on 2 µm bins, from Space Ranger
  4's `barcode_mappings.parquet` (a 0.17.x after the audit fixes).
- Dropped: spatial bundles whose matrix is a MEX folder only. 10x always
  writes the `.h5` beside it, and the refusal points to `--from 10x-mtx`.

## Next candidates (#31)

- alevin-fry USA mode, kallisto | bustools
- Seurat `.h5Seurat`
