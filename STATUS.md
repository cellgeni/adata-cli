# Status

Working notes on what is in progress and what comes next. Updated as work
moves; the plan of record for the current item is in the section below.

## Released

| Version | What | Issues |
|---|---|---|
| 0.17.13 | December audit fixes, wave 3 (streaming): reads bounded by bytes, not by what a file claims (text decoded value by value; fixed-width text, MTX lines and the names a converter holds whole within set limits, crafted claims refused); converters write each Zarr chunk once, MuData reads sparse blocks bounded in bytes, text copied from Zarr to h5ad compressed; the streaming transpose no longer slows with the square of its nonzeros, `split` into many groups no longer holds every cell per group, a numeric `in` list in one pass | #143, #144, #145 |
| 0.17.12 | December audit fixes, wave 2 (fidelity): `concat` pads an outer join as anndata does (NaN in dense matrices, var columns before `--merge`, a text column's missing value); queries of thousands of terms; names files with a byte-order mark; `split` names in every script, long labels cut; float16 sparse matrices widened, `--make-unique` names kept for export, Flex target sets, quoted MTX names, loom graphs checked first; the image on typer 0.29, rich 15 and numpy 2.5 | #141, #142, #159 |
| 0.17.11 | December audit fixes, wave 1 (safety): HDF5, Zarr, pickle and image inputs checked more closely; a failed swap of several outputs undone whole, a dead run's lock taken over by one run at a time, a killed run's scratch named (Xenium's unpack folder aside); every `import` checks before it copies, and an imported `obs` column is one anndata reads; a reader that stops early ends any command with exit 0; only a reviewed tag on `main` publishes | #135, #136, #137, #138, #139, #140 |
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



### 0.18 dataframe inner merge (#169)

Work is isolated on `codex/0.18-inner`, above the B11-integrated left merge
(`82975f9`). `--how inner` supports root AnnData obs/var and subsets aligned
matrices, frames, pairwise axes and raw inside the merge's staged write.
Var selections match raw's independent names. Empty matches, nested frames
and MuData inner axes are refused before opening the destination.

- [x] Extract a validated subset plan/open-root writer and stream existing
  frame values, categorical narrowing and colors. Selections and category
  positions use named scratch; sort runs and mappings close between columns.
  Sparse matrix writers retain their existing axis-pointer/remap metadata.
- [x] 795 inner/subset/docs checks and 12 pinned AnnData reader checks passed
  (two read-only-version skips); all 309 cost guards passed (one skipped).
- [x] Final 859 merge/docs checks, including bounded categorical mappings
  and oversized-chunk preflight, passed. The final cost run passed 311
  guards and skipped one; an existing
  split RSS guard exceeded its 32 MB allowance once (135 versus 93 MB),
  then passed unchanged in isolation and on the B11 base. Its threshold
  is unchanged; current-head CI remains required.
- [x] Combined unit run: 5,713 passed, 9 skipped; the 90% coverage gate
  passed before the final resource/preflight refinements, which the 859
  checks above verify. CI will repeat the full gates on the final commit.
- [ ] Review and CI on the complete draft; no release action.

### 0.18 dataframe left merge (#169)

Work is isolated on `codex/0.18-merge`, combining set-index's frame helpers
and the column writer. `import dataframe --merge` attaches CSV columns by
one or more lexical keys, retaining source rows, order and indexes. Table
keys must be unique, including unused rows; repeated source keys are valid.
Name clashes require `--suffix` or `--replace`. The ordinary whole-frame
replacement mode is unchanged. The B11-based inner extension is above.

- [x] Integrate B9's bounded CSV scanner with key spooling in its first
  pass and typed column spools in its second, under one staging transaction.
- [x] Check pandas/anndata results across HDF5 and both Zarr formats,
  nested/aligned/MuData frames, clash policies, gaps and interrupted writes.
  All five merge cost guards passed, including source and unused-table
  growth and the two-pass contract.
- [x] Full combined unit run: 5,626 passed, 9 skipped, 96.40% coverage.
  All 163 feature tests passed after the final unsigned-category-code
  check, which prevents an invalid code wrapping to a missing key.
- [x] Full combined cost suite: 299 passed, 1 skipped, after the final
  categorical-code check. CI on the complete draft remains the next gate.
- [x] Review fixes on the merged writer (7019a88) and keys (a7a6c8e): one
  `join_order` for every column; each column's `check` before the output
  is opened, with the output's own Zarr format; a free-space estimate of
  the spools, the largest column's reorder and one source copy (1.5-1.7x a
  measured merge, from about 13x); categories only unused table rows have
  are dropped; text gaps are categoricals (`--no-auto-categorical` keeps a
  nullable-string-array); long source keys narrow the key block; duplicate
  keys are named; whole-name key columns (`cell,id`, `id `); `--chunk`
  refused without `--merge`.

### 0.18 set-index

Work is isolated on `codex/0.18-set-index`, combining the sample frame
transforms and bounded keys. The command retains original names by default,
refuses missing/duplicate labels before copying, and updates aligned
dataframe indexes with their axis. A plain string column is promoted by
metadata alone after the staged copy. MuData waits for explicit map support.

- [x] Implement staged planning, name promotion and aligned index updates.
- [x] Full unit run: 5,138 passed, 9 skipped, 96.45% coverage on Python
  3.12.13; all 261 combined cost guards passed. After the final Zarr-copy
  alias preflight, all 166 set-index feature checks passed.
- [x] Integrate B9 and the common frame reader's row/chunk preflight,
  preserving set-index's explicit row limit and missing-label validation.

### 0.18 sample identity (#168)

Implemented on `codex/0.18-sample`, based on the worker foundation. The API
uses `--key` for samples and `--dataset-key` for a plain HDF5 matrix.
Legacy HDF5 `--key` commands without sample operations retain their meaning
with a deprecation warning until 1.0.0. All AnnData importers declare their output obs namespaces so name
clashes are refused before conversion. The staged transform preserves original
names, writes the sample categorical and updates aligned dataframe indexes
without another matrix copy.

- [x] Implement options, converter preflight and streamed frame transforms.
- [x] Revise the interface to `--key` / `--dataset-key` with legacy HDF5
  compatibility; 774 conversion, docs and relevant cost checks passed.
- [x] Before the key-option revision, full unit suite: 4,925 passed, 9 skipped; coverage 96.50% on
  Python 3.12.13. All 253 cost guards passed, including the sample-name
  matrix-read and bounded categorical lookup guards.
- [x] Integrate merged B9 readers. Name blocks check the underlying values
  or categorical labels before reading, including physical chunk limits and
  fixed-width nullable values; the output allowance includes decoded text.

### 0.18 dataframe merge writer (#169)

Work is isolated on `codex/0.18-merge-writer`, above the bounded-key
foundation. Typed blocks spool once to raw values and disk row references;
byte-bounded external sorts restore source row order without a whole column
or row map in memory. Values are read in table order, avoiding random scratch
reads on shuffled tables. Idle column spools keep no files or buffers, so a
table reader can feed several columns in its existing second pass. The sort
fan-in accounts for long values. One column writes at a time through `RowWriter`.

- [x] Preserve numeric precision, categorical order, source layout and masks;
  introduce typed missing values for unmatched left rows. Nullable strings
  require anndata 0.11 or newer; nullable integers/bools read from 0.8.
- [x] Verify pandas/anndata oracles, cross-backend writes and failure cleanup:
  283 focused checks passed. All 280 cost guards passed (1 skipped), including
  bounded memory, sequential scratch reads and one write per output unit.
  Twelve pinned-reader checks passed; anndata 0.7 was skipped as read-only.
- [x] Full unit suite after B9 integration: 5,179 passed, 9 skipped;
  96.45% coverage on Python 3.12.13.
- [x] Integrate B9's completed audit merge (`52c2edd`).
- [ ] Wire frame/clash planning and the CSV reader; extract the
  inner-join subset writer after B11. No merge CLI is exposed by this change.

### 0.18 bounded keys (#169 and set-index)

Work is isolated on `codex/0.18-keys`. Keys are sorted in byte-bounded runs,
with their boundaries on disk and fixed fan-in merges. Source/table row
mappings and name uniqueness remain on disk too. Composite identifiers use
length-prefixed UTF-8 fields; missing source keys remain distinct from empty
strings. Repeated source keys support many-to-one matching, while duplicate
table keys are refused even if unused.

- [x] Implement sorting, membership, uniqueness and source-ordered mappings.
- [x] 34 key tests passed, including pandas/anndata oracles, failure
  cleanup and memory/file-count guards; 576 docs checks passed.
- [ ] Integrate audited CSV readers after B9; inner joins follow B11.

### 0.18 Matrix Market workers

Work is isolated on `codex/0.18-mtx`, based on the gzip branch with B9
and B10 integrated. The caller reads and writes; workers parse bounded
text pieces or format/compress entry pieces. The shared worker allowance
includes temporary arrays, text expansion and completed results. Long
lines retain B9's cap and run inline if they cannot fit. Gzip exports write
ordered complete members; one worker keeps the ordinary gzip stream.

- [x] Wire the common import/export codec and both MTX export callers.
- [x] Validate 1,581 affected-path tests with MTX codecs at one and four
  workers; 283 full-suite cost guards passed (1 skipped). Six pinned scanpy
  readbacks passed. The R Matrix reader check is added but awaits Rscript.
- [x] Review fix: each input block's parse spans are gathered back into one
  triple, so an unsorted import writes each scratch bucket once per block
  again at any `--threads` (a 20 MB by-gene file: 157 writes back to 4).
- [x] Changed from 0.17: MTX entry errors are chosen 256 KiB of lines at a
  time in file order (fields, then numbers, then ranges), the same at any
  `--threads`, where 0.17 counted a 16 MiB block's fields first. Documented
  under Worker threads and pinned in `test_mtx_workers.py`.
- [ ] Measure end-to-end Lustre/local benefit in Job S before inclusion.
  Fractional-MTX and CSV process prototypes remain a separate Job T gate.

### 0.18 sparse read sizing

Work is isolated on `codex/0.18-read-sizing`, above the gzip writer and the
merged B11 audit (`b470486`). Source reads in concat/recast use the common
32 MiB byte floor; scratch buckets keep their existing limits. CSR concat
coalesces whole small rows and bounds temporaries for long empty runs.

- [x] Account for data/index widths and widened casts, while preserving
  output layout and separating reads from bucket planning and bucket reads.
- [x] scipy/anndata and physical-I/O checks; full unit coverage: 5,047
  passed, 9 skipped, 96.38%; cost guards: 287 passed, 1 skipped, Python
  3.12.13. Scatter/count/sort batches retain their original sizes; source
  buffers are released before the next block is read.
- [x] Review fix: reads count both copies of an array being widened
  (`storage.widened_bytes`; int32 indices held 12 bytes an entry, so the
  transpose's first pass peaked at 1.5x the floor), and the sparse cast
  check holds its floor-sized read but casts a `--chunk` at a time (a lossy
  float64 check had peaked at 8.75x). Both guarded by peak allocations.
- [ ] Record end-to-end local/Lustre evidence with the final baseline.

### 0.18 worker foundation

Work is isolated on `codex/0.18-workers`, based on `214c623` (B10 merged).
The 0.17 audit work continues independently.

- [x] Command-scoped worker configuration, affinity/scheduler limits,
  ordered task queues and a shared byte allowance.
- [x] Shared `--threads` / `ADATA_THREADS` options and documentation.
- [x] Worker/CLI and docs checks (598 passed), unit coverage (4,842 passed,
  9 skipped; 96.51%) and cost guards (249 passed), Python 3.12.13.
- [x] Parallel eligible HDF5 gzip writer implemented on `codex/0.18-gzip`,
  stacked on the worker foundation, including the 10x and loom exporters.
  The dense importers write through `RowWriter` too, but gain nothing.
- [ ] Possible follow-up: sub-slab tiling for dense imports. `convert --dense`
  from loom or HDF5 chunks its matrix a whole slab at a time, so no write
  covers two chunks and none is compressed on the workers; `recast --layout
  dense` writes an HDF5 matrix unchunked and uncompressed.
- [x] Gzip value/filter/cache/failure and command oracles: 119 passed; full
  unit suite: 4,960 passed, 9 skipped; cost guards: 250 passed, plus the new tiny-chunk memory guard.
- [ ] Run the planned cluster comparisons; the local 32 MiB chunk-write
  probe at four workers measured 3.81x for sparse values, 3.11x for loom
  tiles and 1.34x for empty loom tiles. These are kernel timings, not
  end-to-end release claims. The full probe data is in
  `benchmarks/lustre/results/2026-12-gzip-local.json`.
- [ ] Remaining 0.18 workstreams in the approved plan; no version bump or
  release yet.


The fixes from the December 2026 audit of 0.17.8: epic #149, 86 findings
(F165-F250) in 16 batches, #133-#148. Wave 0 is done: B0 (#133), Zarr
codecs that ran code, in 0.17.9 with advisory GHSA-q5v7-469m-2xj2; and B0b
(#134), a patched numcodecs, in 0.17.10. Wave 1 (B1-B6, #135-#140), on
safety, is done in 0.17.11, with advisory GHSA-44m4-cx93-4p4p for B3's
image formats. Wave 2 (B7 and B8, #141 and #142), on fidelity, is done in
0.17.12, and wave 3 (B9, B10 and B11, #143-#145), on streaming, in
0.17.13. Next is wave 4 (B12 and B13, #146 and #147). F251, which B3's
review found, and an outer join's dropped layers, which B7's found, have
no batch yet (below).

Repository settings: the workflow token, the publishing environments and
the tag ruleset were applied on 2026-12-04, and the `quay` environment,
secret scanning with push protection, Dependabot security updates, private
vulnerability reporting and CodeQL on 2026-12-06. The ruleset on `main`
waits for B12 (#146) to rename two jobs; it, deleting merged branches and
the housekeeping are in S (#148).

Dependabot's first pull requests were merged on 2026-12-09, after
0.17.11:
- #158 (the actions, most across a major version) made F232's bumps, for
  B12 (#146), and left no action on Node 20. Each action's breaking
  changes were read against the workflows first: none touches an input or
  output they use.
- #159 (the lock: typer 0.29, rich 15, numpy 2.5 and six more) passed once
  #163 changed the two `--chunk` tests in `test_write_safety.py` to accept
  typer 0.29's wording, and to run each command rather than read the
  option's `.type`.

A TestPyPI dispatch from `main` at 716c37c then ran the publish workflow's
tests, build and upload with the new actions, end to end. Quay's metadata
and login steps and the benchmark's push job first run at the 0.17.12 tag.

The fixes from the October 2026 audit (epic #87, 164 findings in 16
batches) finished with 0.17.6. The batch names B1 to B10 in the follow-ups
below are October's.

## Follow-ups noticed

- From wave 3 of the December audit fixes (0.17.13):
  - Beside a Zarr output the transpose's buckets are now an uncompressed
    file, 16 bytes and the value an entry: about 50 GB for the audit's
    115,000 × 2.34M matrix, several times what its compressed group in
    the store took, and a Zarr output gets no free-space check. Narrower
    records (int32 offsets and columns where they fit: 12 bytes for
    float32, not 20) would cut that by 40% (#172).
  - The transpose's writes are still blocks × buckets; a second
    distribution pass would make them sub-quadratic for nnz / chunk well
    beyond 10⁴ (#172).
  - `split --axis var`: `_SparseOutput.remap` holds an int64 lookup of
    every minor for each output, and each output gathers every block's
    entries: 19 MB a group for a CSR of 2.34M peaks (2.4 GB at 128), and
    128 passes over each block. A shared owner-and-position lookup for
    disjoint selections would fix both. `CsrAppender.counts` keeps an
    int64 count a row for each destination of `write_runs`, as
    `_SparseOutput` did (#172).
  - concat's `_ColumnBuckets` writes small slices into contiguous HDF5
    datasets and pays HDF5's sieve buffer on each; it could use
    `bucket_scratch`. The writers that hold many HDF5 outputs open
    (`convert --split-feature-types`, the MuData export, `parse
    --all-samples`) could bound each output's metadata cache as `split`
    now does (#172).
  - Stale text: `concat.py`'s `_ColumnBuckets` docstring, `mudata.py`'s
    note that the buckets go under `scratch`, and `test_mudata.py`'s two
    `__csr_scratch__` name tests, which pass without testing a collision
    now that no such group is made. `count_io` does not see the plain
    scratch file's I/O; `test_csr_build.py` and `test_recast.py` count it
    by hooking the sorter (#172).
  - Blocks still written straight into chunks they do not line up with:
    the loom import's attribute columns and obsm/varm, `tenx._copy_cast`,
    and SCope's clusterings and embeddings. On Zarr, `RowScatter`'s
    scratch inside the output is encoded once a run: 29 MB of scratch for
    1.6 MB of output, for a shuffled 20,000-cell Xenium table (#170).
  - `convert text --transpose --dense` writes X uncompressed and
    contiguous to h5ad, and ignores `--compression` on Zarr too, since
    `core/recast.densify` takes no compression (#170).
  - The MuData export sizes its row blocks by the mean entries a row, so
    a skewed matrix's block can read more than 32 MiB, by up to the skew.
    The import's `_take_sparse` reads a row or column longer than a block
    in parts, but `csr_build`'s in-order path then holds all of it (#170).
  - `elements/write.create_categorical` makes its codes in zarr's own
    chunks, uncut. `create_rows` and `as_stored` belong in `storage/`,
    which would let `features.py` and `spatial.py` stop importing
    `formats/table.py` (#170).
  - Reads still sized by a count or a claim rather than by bytes:
    `subset`'s `aligned_rows` / `_take_rows` read fixed-width text
    `--chunk` rows at a time whatever the width (`read_block` would bound
    them); `write_text_column` keeps up to 65,536 distinct values whatever
    their length; `export dict` reads each array whole, up to
    `--max-elements`; `spatial.BarcodeJoin` reads barcodes in the table's
    blocks; numeric arrays are not checked against their chunks; and a
    loom's or 10x matrix's declared shape still sizes what is held whole.
    Zarr's variable-length text is compressed inside its chunks, so a
    block can inflate past its stored size, and can only be bounded as it
    is read (#171).
  - `query.Column.labels()` could return object (kind `O`) and
    `StringDType` (kind `T`) text as it is, rather than render it to
    `<U`; `select.py` setting `Column.text` makes that unnecessary for now
    (#172).
  - 0.17.12's Linux benchmark showed the transpose peaking 17 MB higher.
    numpy 2.4.1 and 2.5.5 peak alike on macOS, so it is not reproduced
    there; 0.17.13's benchmark will show whether it persists (#172).

- From the #180 review: `import dataframe` reads every table as
  comma-separated, so a TSV is one column. Without `--merge` its whole
  header becomes the index's name and the frame gets no columns; with
  `--merge` it is refused as having no value columns. This predates the
  merge; a delimiter from the extension (`.tsv`, `.tab`) or a `--delimiter`
  option would fix both modes.
- From wave 2 of the December audit fixes (0.17.12):
  - `concat --join outer` leaves out a layer, or an obsm entry, that only
    some inputs have; `anndata.concat` keeps it, padded as it pads X. This
    predates 0.17.12 and needs a ref and a batch (#165).
  - `--make-unique` in the loom, HDF5, text and cisTopic imports keeps no
    unsuffixed names, so an export of what they wrote writes the suffixed
    ones: F212, fixed for the 10x-style imports, through other importers.
    For loom, the import could keep the naming attribute as a column when
    `--make-unique` changes a name (#164).
  - `recast` refuses float16 for a sparse layout by comparing with
    `np.dtype("float16")`, so `recast --layout csr` on a float16 X stored
    big-endian writes a `>f2` CSR that anndata cannot read; it should use
    `conversion/dense.sparse_dtype`'s test (#164).
  - `create` reads `--obs-names` and `--var-names` lists as plain UTF-8,
    so a byte-order mark stays on the first name there: F207's cause,
    fixed in `subset` (#165).
  - `convert --split-feature-types`, `--all-samples` and the MuData export
    put the output's own stem before a label's (`out.<label>.h5ad`), which
    the 200-byte cut of a label does not allow for, so a long output name
    with a long label can still pass 255 bytes. A budget passed to
    `unique_names` by those callers would close it. The MuData export
    also claims its stems with `claim()`, which compares exactly, so `RNA`
    and `rna` are one file on macOS and Windows (#165).
  - `formats/validate.check_element_name` keeps its own, case-sensitive
    copy of the rule now in `util/names.column_name_problem`, so `import
    dataframe` of a column named `.ZATTRS` into a Zarr v2 store fails part
    way on macOS. Calling the shared rule would fix it, and would also
    refuse `_index` and names over 255 bytes (#165).
  - For B12 (#146): `test_concat_versions.py`, which checks concat against
    anndata 0.8 to 0.13, runs in no CI job (#165).
- From wave 1 of the December audit fixes (0.17.11):
  - F251, from B3's review (#155): in a MuData store, an import replaces
    `mod`, `obsmap`, `varmap` or a whole modality (`mod/rna`) as it would
    any other target. `import dict m.h5mu mod x.json` or `import array
    m.h5mu mod x.npy` replaces every modality and exits 0, `mod/rna`
    replaces that one, and with `--inplace` they are gone once the run
    succeeds. An import at those paths should be refused, as `check_target`
    refuses a whole mapping group (`obsm`, `layers`). It needs a batch.
  - Other MuData gaps (#153, #156): inside an `.h5mu`, a modality's own
    layout is not checked, so an array as `mod/rna/obs` or `mod/rna/obsm`
    breaks the modality; and an import restamps an `.h5mu`'s root as
    `encoding-type: anndata`, because `open_store` stamps the AnnData root
    attributes on any store it opens to write.
  - Paths inside an element fail or misjudge (#153, #155):
    `obs/<categorical>/categories` is measured against obs as if it were a
    column; `obs/<col>/codes` into a dataset fails with an
    `AttributeError`; `X/sub` on a dense X fails with numpy's "truth value
    … is ambiguous"; and `import dict in.h5ad uns/k/sub x.json`, where
    `uns/k` is an array, fails only after the copy, with the library's
    message. One refusal before the copy, "the parent is not a group",
    would cover them.
  - `import dict uns/table/score …` and `import dataframe uns/table/sub …`
    (into a frame in `uns` or `obsm`) exit 0, but anndata never shows the
    member: F199's symptom for other kinds. The fix belongs in
    `formats/json_data.py` and `formats/dataframe.py` (#153).
  - `import array` accepts a 3-D array into `X` or `layers`, which anndata
    0.13 reads but refuses to write back; writes into a sparse X's group
    (`X/data`) unchecked; and fails only after the copy on a `.npy` it
    cannot read at all, such as Python objects or a file cut short (#153,
    #155).
  - `util/names.storable` renames `/`, `""`, `.` and `..`, but not Zarr
    v2's metadata names (`.zarray`, `.zattrs`, `.zgroup`, `.zmetadata`). A
    column or field with one of those labels writes a Zarr v2 store anndata
    cannot open, with exit 0, from a pickle, a loom or a SCope loom alike
    (#154).
  - Links: `staging.disk_size`, behind the estimates of `import`, `recast`
    and `concat`, and `core/subset._sizer`, behind those of `subset` and
    `split`, measure a Zarr store kept as links (datalad, git-annex, DVC)
    by the links themselves; `convert` follows them since 0.17.11 (#156,
    #157). And `storage.check_hdf5_inputs` follows linked folders in a
    folder source, as it has since F041 for the converters' globs, so it
    can walk far outside the source, and an unrelated HDF5 file reached
    that way can refuse the conversion (#156).
  - Xenium: planning decompresses `analysis.tar.gz` to list its members,
    and writing decompresses it again to unpack them (#156). A SIGKILL
    leaves the unpack folder, hidden beside the output under a name not
    tied to it, so no later run names it (#157).
  - Free-space estimates still run low in places (#157): each of a split's
    stores has its own HDF5 structure, which is counted once (a 30-group
    split of a small store came out about 12% low); and a Zarr source
    compresses what an HDF5 output may not (about 9% low in one check).
    The transpose's buckets, which took whole 65,536-entry chunks, are
    counted exactly since F229 made them fixed regions of one file (#145,
    0.17.13).
  - Staging: a suffix-less Zarr output `out` and `out.zarr` in one folder
    share the temporary name `out.adata-tmp.zarr` (#157).
  - `view` and `export` on a Zarr store whose tampered metadata keeps zarr
    from finding the group still say "No group found": `open_store` passes
    `storage.name_refused_codec` only zarr's codec errors, where the
    import's pre-check passes it any failure to open (#155).
  - `formats/common.stdout_reader_may_stop`, which every export but
    `export image` still uses, duplicates what `cli._fail` now does on a
    closed pipe; the two could be one (#155). `--help` on a closed pipe
    still exits 1, through typer's own Rich console, but the help fits in a
    pipe's buffer, so `--help | head` exits 0.
  - `ls -1` escapes control characters but not backslashes, so a name
    holding a newline and one holding `\` then `n` print alike, and the
    docs don't say so (#155).
  - An export to stdout started with stdout closed (`>&-`) still fails
    with `Error: 'NoneType' object has no attribute 'buffer'`, as in
    0.17.10; a refusal saying stdout is closed would be clearer (found in
    #160's review).
  - For B12 (#146), from #152 and #154: the `workflow lint` job runs
    `zizmor .github/workflows`, which skips `.github/dependabot.yml`
    (`zizmor .github` would lint it); `publish.yml` could queue release
    tags with `concurrency.queue: max` once actionlint accepts the key,
    which would retire "push one tag at a time"; and the unit suite never
    runs at pandas 2.2.3, the `pickle` extra's floor, since the floors job
    resolves the dev extra's pandas 3.
- Guards that hold code to tracemalloc's peak can fail with nothing
  wrong: the peak is the whole process's, and when CPython rebuilds its
  table of interned strings (3,844,800 bytes in a large process) inside
  the window, the rebuild counts as the code's. On Zarr, pathlib interns
  each part of every chunk path, so reading or writing chunks can set
  the rebuild off. The npy export's test counts its reads and writes
  instead now, and how far the reads run ahead of the writes (#162).
  Not fixed yet:
  - `test_import.py::test_an_array_import_holds_a_block_not_the_array`
    holds `import_npy` to the peak. Run 300 times a backend in one
    process, it failed once, on zarr2, at 4,042,483 bytes against the
    1 MiB allowed. Bounding the largest write `count_io` sees, and how
    far the reads of the .npy run ahead of those writes, would make it
    exact.
  - `test_performance.py::test_writing_whole_units_holds_a_few_units_not_the_shard`
    subsets sharded Zarr v3, and peaks at about 2.4 MB (dense) and 2.9 MB
    (CSR) against its 10 units of 512 KiB (5,242,880 bytes), so a
    3,844,800-byte rebuild inside it would fail it.
  - `test_performance.py::test_csc_densify_and_sparsify_read_blocks_set_by_the_chunk`
    already measures twice and keeps the smaller, since "a one-time growth
    of the process's own structures" of 4 MB once landed in one
    measurement. That was very likely the same rebuild, but the test runs
    on h5ad only, so it is not proven.

  The other tracemalloc guards weren't swept.
- From Dependabot's lock update (#159): typer 0.29 imports Pydantic to
  check parameters, which adds about 0.1 s to a command's start (80-110
  ms over typer 0.21.1 for `concat --chunk 5` and `subset --help`), while
  `--version` is unchanged. A fresh pip install has had it since typer
  0.29.0 (2026-11-09), and the image gets it with #159. The benchmark's
  startup case runs `--version`, so it cannot see this; a case that
  parses an option would.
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
  - The container's base image to Debian trixie (B9; of the rest of that
    item, Dependabot came with #139 in 0.17.11, and the 3.14 leg and
    Codecov are in #146).
  - Under an outer join, an input lacking some genes counts as lacking varm
    and varp entirely; anndata pads them (B3b; var's columns are padded
    since 0.17.12, #141).
- From wave 1 of the October audit fixes:
  - The dense tile path's temporaries run to about 10-17x the budget, a
    constant factor rather than growth with the input (B2a).
  - The free-space estimate runs low for a dense loom output: no false
    refusals, a weaker check (B1; the var-only subset and the dense-to-CSC
    scratch, F189 and F188, were fixed by #138 in 0.17.11).
- `cell_id` (with `in_cell`, `in_nucleus`) on 2 µm bins, from Space Ranger
  4's `barcode_mappings.parquet` (a 0.17.x after the audit fixes).
- Dropped: spatial bundles whose matrix is a MEX folder only. 10x always
  writes the `.h5` beside it, and the refusal points to `--from 10x-mtx`.

## Next candidates (#31)

- alevin-fry USA mode, kallisto | bustools
- Seurat `.h5Seurat`
