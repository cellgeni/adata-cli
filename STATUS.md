# Status

Working notes on what is in progress and what comes next. Updated as work
moves; the plan of record for the current item is in the section below.

## Released

| Version | What | Issues |
|---|---|---|
| 0.18.0 | Sample names at `convert` (`--key`, `--index-unique`, `--label`, `--keep-obs-names`); `import dataframe --merge` attaches a CSV's columns by key, left or inner; `set-index`; `--threads` workers: gzip HDF5 outputs compressed on several cores (`convert --compression gzip` 1.8-3.1x at 4-8 workers), Matrix Market exports formatted and gzipped on them; `concat` and `recast` read sparse matrices 32 MiB at a time; `--dataset-key` names a plain HDF5 dataset | #168, #169, #173, #174, #175, #176, #177, #178, #179, #180, #184, #185 |
| 0.17.15 | Fixes found in the 0.18 review: `export dataframe` gzips a `.gz` output, refuses a column that is not one value a row, and reads a categorical with millions of categories a window at a time (4.27M cell ids had taken 0.74 GB); `import dataframe` reads a `.tsv` as tab-separated; `subset` keeps a one-colour palette in Zarr; a sparse `subset` block no longer peaks at up to four times its bytes | #187, #194, #196 |
| 0.17.14 | December audit fixes, wave 4 (CI and packaging): the image for linux/arm64 as well as amd64, with an SBOM, provenance and pinned Debian packages, and Quay given the image that ran; CI on Python 3.14 and macOS, every integration test run, a skip it does not allow fails it, coverage to Codecov by OIDC; the package claims only what is tested (Linux and macOS, 3.12-3.14, no `py.typed`) and builds with its own uv_build | #146, #147 |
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

### Readable release notes for 0.17.0 to 0.18.0 (`docs/changelog-0.17-tidy`)

The changelog sections from 0.17.0 to 0.18.0 had grown to over 15,000 words
and were hard to read; they are now under 7,000. Each is now a short summary, a Needs attention list, and
entries of a lead and one or two sentences, with the audit releases' small
fixes grouped by area.

- [x] State the shape in AGENTS.md and the developers' page, and cap each
  part's words in `test_release_pipeline.py` (from 0.17.0 on).
- [x] Rewrite the 17 sections, keeping every issue and PR link. Two reviews
  compared old and new for lost or wrong facts.
- [ ] Merge, then rebuild the 17 GitHub release pages from the new sections
  with publish.yml's notes step, each benchmark block kept as it is.

### 0.18 (`codex/0.18`, released as 0.18.0 from `release/0.18.0`)

The plan of record is `plans/0.18-release.md`. The ten feature PRs are merged
into `codex/0.18` in dependency order, on the 0.17.13 baseline (`0d8c736`):
#173, #175, #176, #177, #178, #174, #179, #184, #180 and #185 (`06078e7`).
Each had an independent review against pandas/anndata oracles and the AGENTS
rules. Its fixes landed on the lowest branch that owned the code and were
merged upward, with CI green on every head. The merged tree passed 6,269 unit
tests and all 342 cost guards locally. Nothing is released and there is no
version bump.

- [x] Worker foundation (#173): `--threads` / `ADATA_THREADS`, command-scoped
  workers with affinity and scheduler caps. Review fixes: a run no longer leaks
  after a failed parse; blank `ADATA_THREADS` means unset, with one parser.
- [x] Parallel HDF5 gzip (#174): complete eligible chunks are compressed on
  workers and written on the caller, byte for byte as HDF5 does. Review fixes:
  chunk offsets are planned lazily; `RowWriter` realigns after a mid-chunk
  start (concat's later inputs). `commands.md` lists the commands that can
  benefit. Dense imports write one chunk per slab and gain nothing.
- [x] Matrix Market workers (#179): ordered multi-member gzip and span
  parsing. Review fixes: one triple per input block again (a by-gene import
  had made 40–64× more scratch writes). Errors are reported per 256 KiB span,
  the same at any `--threads`, and this is documented. Job S then measured
  span parsing on workers 4–7× slower than one thread for `import sparse` on
  a busy farm node, mostly in the kernel, so the reader parses on the caller
  again; formatting an export keeps its workers.
- [x] Sparse read sizing (#184): source reads coalesce toward 32 MiB, with
  sort and bucket batches unchanged. Review fixes: widened copies count
  against the budget, and the cast check holds its read, not its casts
  (8.75× → 1.02× the floor).
- [x] Sample identity (#168, #176): `convert --key`, `--index-unique`,
  `--label`, `--keep-obs-names` and `--dataset-key`. Legacy HDF5 `--key
  DATASET` warns until 1.0.0. Review fixes: Zarr index renames encode each
  unit once (25 s → 2.1 s at 1.6M cells); a categorical index stays
  categorical (linear decode); ASCII indexes are rebuilt; layout and
  `--compression` are kept.
- [x] Bounded keys (#175) and set-index (#177). Review fixes: unbuffered key
  probes (Lustre); a Zarr case alias between an aligned frame's index and the
  new column is refused (it had dropped the index and exited 0); shards are
  encoded once; float names match anndata's setter; plan first, then a
  free-space check sized to the work.
- [x] Dataframe merge (#169): column writer (#178), left (#180) and inner
  (#185) joins. Review fixes:
  - text gaps are a categorical with code -1, which anndata 0.8–0.10 read;
  - long values keep the template's chunks;
  - the join is sorted once for all columns (200k rows × 16 columns:
    93 s → 18 s), and the space estimate is 1.5–1.7× use (was ~13×);
  - categories only unused table rows had are dropped;
  - text blocks are cut by width;
  - refusals come before the output exists, and `subset`'s behaviour is
    unchanged.
- [x] The agreed CLI checked end to end on a trial build of all ten:
  sample conversion → concat → left and inner joins against anndata/pandas.
  Rechecked on the final candidate (`91538a2`), with gzip outputs at 4
  workers, a composite key, `set-index --keep-old` and a Matrix Market
  round trip.
- [x] Job R (736301) done: the direct reader is deferred from 0.18. Its
  Lustre O_DIRECT default matched h5py on raw reads of anndata-written stores,
  so `subset` gained nothing and `subset_var` used 2.8× the memory. Reads are
  about a quarter of `subset`'s time, so even instant reads can't reach 1.5×.
  Details: `plans/0.18-storage-review.md`.
- [x] Job T competitors written (#181): DuckDB CSV and fractional-MTX
  exporters, byte-identical to adata, plus `job_t.sh`. #182's DuckDB join is
  updated for the reviewed merge. Both stay open as benchmark-only probes.
- [x] Job S script written (#193, benchmark-only): 0.17.14 against the
  candidate at 1/4/8 workers, Lustre and `/tmp`, three rounds, outputs
  checked against the baseline.
- [x] Full CI on the combined candidate (`45245e3`), then Jobs S and T on
  the farm (13 December). The bar: ≥1.5× speed or ≤½ peak memory on both
  tiers with equal output. The measurements are on the Performance on
  cluster storage page (Worker threads). DuckDB's CSV memory advantage was
  adata's own category cache, fixed for 0.17 in #196.
  - Parallel HDF5 gzip (#174) ships: `convert --compression gzip` 1.8–3.1×
    at 4–8 workers on both stores and tiers, `concat` of gzip inputs
    1.7–2.1× on the larger store.
  - Matrix Market (#179): the reader's workers are dropped (above). Export
    workers stay at the maintainer's decision, below the bar: 1.2–1.7×,
    identical output, memory unchanged.
  - Sparse read sizing (#184) stays: no regression, lower memory.
  - Not adopted: the process formatter (#181) and DuckDB (#181, #182). The
    DuckDB join was not measured and stays a follow-on, with no new
    dependency.
- [x] Release gates in the plan: unit coverage, cost guards, Python
  3.12-3.14, floors, fresh install, pinned readers, docs, workflow lint and
  container, green on #192 (`f569b7a`); 0.17.15's fixes merged in; then
  `release/0.18.0`.
- [ ] Possible follow-up: sub-slab tiling for dense imports, so `convert
  --dense` can compress on workers.
- [ ] Possible follow-up: Matrix Market parsing on workers, only once the
  kernel time is explained (most likely each span's arrays allocated and
  freed on several threads at once). Job S `spatial_mtx` (110898) has the
  runs: 3,100–7,600 s of system time at 4–8 workers, 22–40 s at one.
- [ ] With `--no-auto-categorical`, a merged text column with gaps stays a
  `nullable-string-array`, which needs anndata 0.11 or later. This is
  documented; confirm the choice before release.

The fixes from the December 2026 audit of 0.17.8: epic #149, 86 findings
(F165-F250) in 16 batches, #133-#148. Wave 0 is done: B0 (#133), Zarr
codecs that ran code, in 0.17.9 with advisory GHSA-q5v7-469m-2xj2; and B0b
(#134), a patched numcodecs, in 0.17.10. Wave 1 (B1-B6, #135-#140), on
safety, is done in 0.17.11, with advisory GHSA-44m4-cx93-4p4p for B3's
image formats. Wave 2 (B7 and B8, #141 and #142), on fidelity, is done in
0.17.12, wave 3 (B9, B10 and B11, #143-#145), on streaming, in 0.17.13,
and wave 4 (B12 and B13, #146 and #147), on CI and packaging, in 0.17.14.
What remains is S (#148), the repository's settings and housekeeping.
F251, which B3's review found, and an outer join's dropped layers, which
B7's found, have no batch yet (below).

Repository settings: the workflow token, the publishing environments and
the tag ruleset were applied on 2026-12-04, and the `quay` environment,
secret scanning with push protection, Dependabot security updates, private
vulnerability reporting and CodeQL on 2026-12-06, and the ruleset on
`main` on 2026-12-12, once B12 (#146) had renamed two jobs: every change
goes through a pull request, which needs 14 checks (all but `coverage
upload`, so that a Codecov outage holds no merge) and CodeQL's results.
GitHub turned on its extra approval for unattributed changes by default,
and it is left on. Deleting merged branches and the housekeeping are in S
(#148).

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

- From the 0.18 integration review's defects, fixed in 0.17.15 (#194):
  - `export dataframe -o x.tsv` still writes commas, CSV whatever the
    name. `import dataframe` now reads such a file by its header, so the
    round trip holds; writing tabs to a `.tsv` or `.tab` output is a change
    of behaviour, for 0.18.
  - `import dataframe` decides a table's delimiter by its header line, and
    by its name when the header holds tabs and commas both: so a
    tab-separated `.txt` whose column names hold commas (`age, years`) is
    read as CSV. Comparing the fields the header and the first row give
    under each delimiter would settle it.
  - `_SparseOutput.take` now works 65,536 entries at a time, and the block
    is let go before the next is read: a subset's peak is its block and
    about 2.5 MB, where it was up to four blocks. Within a piece the int64
    copies remain (positions, the remap's widened indices, each entry's
    row); the remap in the indices' own dtype and row counts by
    `np.add.reduceat` would take most of them away.
  - 0.18's #184 counts widened indices against recast's and concat's read
    floor. On 0.17 those read `--chunk` entries with no byte floor, so
    there is nothing for the widening to undercount against.
- From 0.18's text-export comparison (Job T, run 12130108), fixed in
  0.17.15 (#196):
  - Measured with 2,000,000 rows, each with its own label, at `--chunk
    10000` (macOS, wall time and peak RSS). Codes shuffled over the labels,
    as a concat leaves ids that end in their sample's name, cost time: each
    window reads its labels by index.

    | store, codes | before | after |
    |---|---|---|
    | h5ad, in order | 3.4 s, 520 MB | 3.3 s, 126 MB |
    | h5ad, shuffled | 3.8 s, 520 MB | 5.1 s, 131 MB |
    | Zarr v2, in order | 5.9 s, 505 MB | 6.3 s, 191 MB |
    | Zarr v2, shuffled | 6.4 s, 503 MB | 10.6 s, 152 MB |
    | Zarr v3, in order | 6.3 s, 618 MB | 6.7 s, 163 MB |
    | Zarr v3, shuffled | 6.8 s, 628 MB | 11.3 s, 155 MB |

    The same column as plain text exports in 3.0 s and 103 MB from h5ad,
    and in 8.9 s and 133 MB from Zarr v2. Read a block of 10,000 rows at a
    time, without the window, shuffled codes took 34 s on Zarr: each block
    decoded every chunk of the dictionary.
  - The per-block re-read of the dictionary that callers without a cache
    were suspected of does not happen on 0.17: every caller that streams a
    categorical through `read_str_chunk` keeps a cache across its blocks,
    and concat's calls without one see only numbers, masked columns and
    plain text.
  - `core/select.py`'s `_categories`, behind `--obs-query` and `split --by`,
    holds each categorical's labels whole too, as stored and as text: the
    same defect by another path, not fixed here. A query naming a column
    of millions of ids holds them all.
  - concat's obs categoricals build the union of every input's
    categories, which the output's dictionary needs, and concat holds obs
    columns whole on 0.17 in any case.
  - In 0.18, `core/frame.py`'s `_strings` gathers a categorical's
    labels itself, a block at a time (`labels[valid]`): by index on HDF5,
    and on Zarr decoding every chunk the block touches at once. Calling
    `read_categorical_column` with a cache would give it the window.
- From wave 4 of the December audit fixes (0.17.14):
  - The image's Debian packages come from snapshot.debian.org as it stood
    at `DEBIAN_SNAPSHOT`, and take Debian's fixes only when the snapshot
    and the five pinned versions move together, by hand. Nothing reminds
    anyone; moving them with each release is the habit to keep (#188).
  - The image's uv cannot pass 0.9.30, the last uv with a bookworm image,
    until the base moves to trixie (below). `uv_build`'s range in
    `pyproject.toml` moves with CI's uv and the image's, and
    `test_packaging.py` checks both (#188).
  - The 0.17.14 tag is the first to try Quay's login with the `quay`
    environment's secrets on stdin, the copy of the checked index to Quay,
    and Quay taking attestation manifests. An old Singularity on the farm
    may not pick a platform from the index; one `singularity pull` of
    0.17.14 there settles it (#188).
  - A Python 3.15 leg once h5py, numcodecs and the four other locked
    packages with no cp315 wheel have one. The floors job stays on 3.12
    and 3.13 while scipy 1.15, pyarrow 18 and shapely 2.0.6 are floors,
    since they have no 3.14 wheels (#189).
  - `export dataframe` writes a float NaN as `nan`, where pandas writes an
    empty field, and heads an unnamed index `_index`. Both are documented
    and pinned by tests; changing either is a change to `src/` (#189).
  - A Dependabot `uv` pull request whose lock needs a newer direct
    dependency than its floor turns the floors job red; the job's comment
    says to raise the floor or hold the package back (#189).
  - The audit's property-based harness could become an opt-in suite; it
    needs `hypothesis` in the lock (#189).
  - 0.17.13's benchmark: `export-sparse` peaked at 270.5 MB (256.0-261.3
    before), `rss-vs-size` at 274.3 MB (240.6-265.0), and `recast-narrow`
    took 2.875 s (1.60-2.52). 0.17.14's will show whether they persist
    (#186).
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
  - From #152 and #154: `publish.yml` could queue release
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
    run end (B10). Since 0.17.14 it also runs in CI's macOS job; #189 ran
    it 40 times under load locally without a failure.
- From wave 2 of the October audit fixes:
  - The container's base image to Debian trixie (B9; of the rest of that
    item, Dependabot came with #139 in 0.17.11, and the 3.14 leg and
    Codecov with #146 in 0.17.14). It would also let the image's uv move
    past 0.9.30.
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
