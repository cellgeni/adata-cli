---
title: Changelog
nav_order: 7
---

# Changelog

Notable changes to `adata-cli`. Versions are `MAJOR.MINOR.PATCH`; tags carry no
`v` prefix.

## 0.18.1

One fix to 0.18.0's Matrix Market exports. A plain `.mtx` export is
formatted on one thread again: 0.18.0 formatted it on its workers, where
formatting gains little, and on a 4-vCPU machine `export sparse` to plain
text took 23% longer than 0.17.15's. A gzip export keeps its workers, which
run it 1.2 to 1.8 times as fast.

### Fixed

- **A plain Matrix Market export is no longer slowed by its workers**
  ([#203](https://github.com/cellgeni/adata-cli/pull/203)). `export
  sparse -o out.mtx`, and `convert --to 10x-mtx --compression none`,
  formatted pieces of each block on the `--threads` workers. Formatting
  gains at most 1.1 times on threads: with 8 workers on 11 cores it fell
  behind one thread, and the release benchmark's 4-vCPU runner took 15.9 s
  for `export-sparse` against 0.17.15's 13.0 s. Plain text is now
  formatted on the calling thread at any `--threads`, with the same
  output. `.mtx.gz`, and an MTX folder's files, which are gzipped by
  default, still format and compress on the workers.

## 0.18.0

Sample ingest and metadata without a round trip through CSV, and several
cores for compression. `convert` names each sample's cells as it reads
them, as `concat --keys --index-unique --label` would name them later.
`import dataframe --merge` attaches a CSV's columns to `obs` or `var` by
one key column or several, as a left join or an inner one, and a new
command, `set-index`, makes a column the index and keeps the old names.
`subset`, `split`, `concat`, `recast`, `convert`, `import` and `export`
take `--threads` (or `ADATA_THREADS`): gzip HDF5 outputs are compressed on
several cores, and Matrix Market exports are formatted and gzipped on
them. On a cluster's Lustre and on node-local
disk, `convert --compression gzip` ran 1.8 to 3.1 times as fast with 4 or
8 workers, with the same output. Two changes may need attention: a command
now uses up to eight worker threads, never more than the job's CPUs, and
the work they queue may hold up to 128 MiB more than before (`--threads 1`
runs as 0.17 did); and a plain HDF5 input's dataset is named with
`--dataset-key`, since `--key` now names a sample (`--key` alone still
selects the dataset, with a warning, until 1.0.0).

### Added

- **`convert` names each sample's cells**
  ([#168](https://github.com/cellgeni/adata-cli/issues/168)). `--key s1
  --index-unique _` appends `_s1` to every cell name, `--label sample` adds
  a categorical column holding `s1`, and `--keep-obs-names barcode` keeps
  the original names as a column, for fragments or metadata that still use
  them. They apply to every AnnData output, a same-format copy included,
  so each sample can be analysed alone under the names it will have once
  pooled; `concat` of the named samples gives the cells, names and values
  that `concat --keys --index-unique --label` gives of the raw ones, with
  the label's categories in natural order (`s1`, `s2`, `s10`).
- **`import dataframe --merge` attaches a CSV's columns by key**
  ([#169](https://github.com/cellgeni/adata-cli/issues/169)). The table's
  key columns (`-i`, several comma separated) are matched to the frame's
  index or to its own columns (`--on`), and every row of the frame keeps
  its place. A left join (`--how left`, the default) leaves unmatched rows
  missing; an inner one, for the root `obs` or `var`, keeps only matched
  rows, through the whole store (matrices, `obsm`, layers) in one staged
  write. A clashing column is refused unless `--suffix` renames the new
  one or `--replace` replaces the old. Keys are sorted on disk, so memory
  is set by `--chunk` and fixed allowances, not by the table or the
  store.
- **`set-index` makes a column the index**
  ([#177](https://github.com/cellgeni/adata-cli/pull/177)). `adata
  set-index data.h5ad var gene_symbols -o named.h5ad` keeps the old names
  as a column (`--keep-old` names it) or discards them (`--drop-old`). A
  missing name is refused; duplicate names are refused unless
  `--make-unique` suffixes them as anndata does. The aligned dataframes in
  `obsm`, `varm` and `raw/varm` are renamed to match. Duplicates are
  found with bounded scratch on disk, and even `--inplace` writes a
  complete staged copy first.
- **`--threads` gives a command compute workers**
  ([#173](https://github.com/cellgeni/adata-cli/pull/173)). `subset`,
  `split`, `concat`, `recast`, `convert`, and `import` and `export` of
  `dataframe` and `sparse` take `--threads N`, or `ADATA_THREADS`. Without
  either, a command uses up to eight, never more than the CPUs its process
  may use, LSF's `LSB_DJOB_NUMPROC` or SLURM's `SLURM_CPUS_PER_TASK`.
  Queued work shares one allowance of 128 MiB; reads and writes stay on
  the calling thread.
- **gzip HDF5 outputs are compressed on several cores**
  ([#174](https://github.com/cellgeni/adata-cli/pull/174)). Every chunk a
  write covers whole is compressed on the workers and written by the
  caller, byte for byte as HDF5 writes it: the matrices `subset`, `split`,
  `concat` and `recast` write, `convert`'s gzip h5ad, its 10x `.h5` and
  loom exports and the matrix it imports from either, and `import
  sparse`'s matrix. Measured on a cluster against 0.17.14 (the
  Performance on cluster storage page), `convert --compression gzip` ran
  1.8 to 3.1 times
  as fast with 4 or 8 workers on Lustre and on `/tmp`, and `concat` of
  gzip stores 1.7 to 2.1 times as fast on the larger store measured.
- **Matrix Market exports are formatted and gzipped on the workers**
  ([#179](https://github.com/cellgeni/adata-cli/pull/179)), for `export
  sparse` and `convert --to 10x-mtx`; `export sparse` ran 1.2 to 1.7 times
  as fast with 4 or 8 workers. A gzip output is a series of complete gzip
  members, in order, whose text is the same as with one worker; every gzip
  reader reads it as one stream.

### Changed

- **A plain HDF5 input's dataset is named with `--dataset-key`**
  ([#168](https://github.com/cellgeni/adata-cli/issues/168)), since
  `--key` now names a sample. `--key DATASET` alone, without
  `--dataset-key`, `--index-unique` or `--label`, still selects the
  dataset, with a deprecation warning, until 1.0.0.
- **`concat` and `recast` read a sparse matrix at least 32 MiB at a time**
  ([#184](https://github.com/cellgeni/adata-cli/pull/184)), as `subset`
  has since 0.17.8, counting each entry's index and a value widened by a
  cast; sorting and bucket batches are unchanged. On the stores measured
  it made no difference to speed.

### Fixed

- **A Matrix Market import reports the first line with a problem**
  ([#179](https://github.com/cellgeni/adata-cli/pull/179)). 0.17 checked a
  whole 16 MiB block's field counts before any of its numbers or ranges,
  so a row out of range near the top of a file was reported as a short
  line far below it, or a word as somewhere "from line 3 on". Lines are
  now checked 256 KiB at a time, in file order, at any `--threads`.

## 0.17.15

Six fixes to code already released, found while 0.18 was reviewed and
measured. `export dataframe` gzips an output named `.gz`, refuses a column
that does not hold one value a row instead of writing a short CSV, and
reads a categorical with millions of categories in memory set by
`--chunk`, not by the categories. `import dataframe` reads a `.tsv` as
tab-separated. `subset` no longer fails on a Zarr store whose colours list
holds one colour, and a sparse block no longer peaks at up to four times
its bytes.

### Fixed

- **`export dataframe -o out.csv.gz` writes gzipped CSV**
  ([#194](https://github.com/cellgeni/adata-cli/pull/194)). An output
  ending in `.gz` was written as plain CSV under the gzip name; it is now
  gzipped, as `export sparse` gzips one.
- **`export dataframe` refuses a column that is not one value a row**
  ([#194](https://github.com/cellgeni/adata-cli/pull/194)). A column
  shorter than the index cut the CSV short, with exit 0, and a 2-D one was
  flattened. Every column (a categorical's codes, a nullable column's
  values and mask) must now be 1-D and as long as the index, or the export
  is refused before the output exists, naming the column. anndata refuses
  to read such a store too.
- **A categorical with many categories is read a window at a time**
  ([#196](https://github.com/cellgeni/adata-cli/pull/196)). Reading a
  categorical as text kept its whole dictionary of labels for the run, so
  exporting a column of 4.27 million cell ids peaked at 0.74 GB with
  `--chunk 10000`. A dictionary over 8 MiB is now read for a window of
  rows at a time, and only the labels the window uses: 2 million unique
  labels export in 126 to 191 MB, where they took 503 to 628 MB, with the
  same CSV. `export dataframe`, `subset`'s name lookup and the 10x, MTX,
  loom and SCope exporters all read categoricals this way.
- **`import dataframe` reads a `.tsv` as tab-separated**
  ([#194](https://github.com/cellgeni/adata-cli/pull/194)). It was read as
  CSV, giving an index of whole lines and no columns. The header line picks
  a tab or a comma when it holds one and not the other; otherwise the name
  does (`.tsv` and `.tab`, gzipped or not, mean tabs). A file is still read
  in two passes.
- **`subset` keeps a one-colour `uns["<column>_colors"]` in a Zarr store**
  ([#194](https://github.com/cellgeni/adata-cli/pull/194)). It failed with
  "chunks has 0 dimensions but shape has 1 dimensions"; the colours are now
  written as a list anndata reads, in h5ad and in Zarr v2 and v3.
- **A sparse `subset` or `split` block holds its bytes, not four times
  them** ([#194](https://github.com/cellgeni/adata-cli/pull/194)). Taking a
  block's rows and columns made int64 copies of the whole block at once:
  1.65 times the block with no selection, 2.15 with an obs selection and
  4.28 with a var selection. They are now taken 65,536 entries at a
  time, and the peak is the block plus 0.6 to 3 MiB, with no change in
  time.

## 0.17.14

The fourth and last wave of fixes from the December 2026 audit
([#149](https://github.com/cellgeni/adata-cli/issues/149)), on CI and
packaging; `adata` itself does not change. The container image is built
for linux/arm64 as well as linux/amd64, with an SBOM and provenance, and
its Debian packages are pinned: every pull request builds and runs both,
and a release copies to Quay the image that ran. CI runs the unit suite on
Python 3.14 and the filesystem tests on macOS, runs every integration
test, and fails when a case it does not allow by name skips. The package
claims only what is tested: Python 3.12 to 3.14 on Linux and macOS, with
no `py.typed`. Two changes may need attention: the image on Quay is now
an index of two platforms with attestation manifests, which current
Docker, Podman, Apptainer and SingularityCE pull by platform but an old
Singularity may not; and a build from the sdist now uses uv_build 0.9.30
to 0.13, where it used 0.8.

### Added

- **The container image is published for linux/arm64 as well as
  linux/amd64, with an SBOM and provenance**
  ([#147](https://github.com/cellgeni/adata-cli/issues/147)). Docker pulls
  the one for your machine (Graviton, Ampere, Apple silicon), and the SBOM
  that `docker buildx imagetools inspect` shows lists every Python and
  Debian package in each (the Pipelines and containers guide shows how to
  read it). Both platforms are built and run on every pull request, with
  each extra converting real inputs, and a release copies to Quay exactly
  the image that ran. Its Debian packages are pinned, as its base is.

### Changed

- **The package claims only what is tested**
  ([#147](https://github.com/cellgeni/adata-cli/issues/147)). The wheel no
  longer ships `py.typed` or the `Typing :: Typed` classifier, since
  nothing type-checks the code, and its classifiers name Linux and macOS
  in place of "OS Independent": staging's locks, signals and renames are
  POSIX, and untested on Windows. They name Python 3.14 too, which CI now
  tests.
- **CI runs every test somewhere, and a test that skips can fail it**
  ([#146](https://github.com/cellgeni/adata-cli/issues/146)). The unit
  suite and the cost guards also run on Python 3.14, and the tests that
  depend on the filesystem on macOS, where the tests of an output that is
  its input in another case had never run in CI. `test_concat_versions.py`
  and `test_loom.py`'s check with loompy's validator, which no job ran, run
  with the integration jobs, and those jobs and the macOS one fail when a
  case skips that they do not allow by name: the external-readers job used
  to pass once 8 of its cases had run. Coverage reaches Codecov again,
  with the run's OIDC token, where every upload had failed unnoticed; the
  floors job holds every package but the direct dependencies at the
  version `uv.lock` pins; and the lint job fails on an action that runs on
  a retired Node.js. Two jobs are renamed to say what they run, `anndata
  0.7.8-0.13 compatibility` and `converters against external readers`. The
  tests of `subset`, `export` and Zarr stores check their outputs against
  anndata, pandas and scipy, and the tiny-block tests read in parts again.

### Fixed

- **Building the package no longer fetches an old build backend**
  ([#147](https://github.com/cellgeni/adata-cli/issues/147)).
  `pyproject.toml` allowed only uv_build 0.8, so every build, the
  release's and the image's included, fetched it from PyPI, outside the
  lock. Each uv that builds the package now builds it with its own
  backend.
- **The developers' page covers what AGENTS.md does**
  ([#147](https://github.com/cellgeni/adata-cli/issues/147)), and a test
  keeps the two naming the same code.

## 0.17.13

The third wave of fixes from the December 2026 audit
([#149](https://github.com/cellgeni/adata-cli/issues/149)), on streaming.
Reads are bounded by bytes, not by what a file claims: text is decoded
value by value, so one long value no longer widens every row of its block,
and text stored at a fixed width, Matrix Market lines and the names a
converter holds whole are read within set limits. Converters write each
chunk of a Zarr output once, a MuData conversion reads sparse matrices in
blocks bounded in bytes, and text copied from Zarr to h5ad is compressed
as anndata compresses it. The streaming transpose no longer slows with the
square of its nonzeros, `split` into many groups no longer holds every
cell for each group, and a numeric `in` list is matched in one pass. Three
changes may need attention: a file whose text or headers claim more than
those limits allow is refused, although the files anndata, loompy and Cell
Ranger write are well inside them; text in an h5ad written from a
compressed Zarr store is gzip-compressed, and `--compression` now applies
to HDF5 text; and beside a Zarr output the transpose's scratch is now an
uncompressed file, 16 bytes and the value an entry, where it was a
compressed group inside the store. A Zarr output still gets no free-space
check.

### Changed

- **Inputs that claim more than they hold are refused before anything is
  written** ([#143](https://github.com/cellgeni/adata-cli/issues/143)). A
  10x matrix's features, a `features.tsv` and a loom's gene attributes are
  refused when they would take more than 64 MiB once read and also more
  than 64 times what the file stores of them, which only a crafted file
  does: 40 feature names stored 2,000,000 bytes wide, in a 90 KB file,
  made `convert` take 491 MB. Text stored at a fixed width is refused when
  one row of it, or one chunk, holds more than 64 MiB, and so is a loom
  attribute in larger chunks. A Matrix Market line longer than 16 MiB is
  refused by its number, as is a size line giving a negative size or more
  entries than the file's bytes can hold, and `import sparse` refuses a
  matrix with more rows than both its entries and every axis of the
  store. Cell Ranger's `%metadata_json` comment is kept up to 64 KiB; a
  longer one is left out, with a warning. anndata writes its text at a
  variable width, which the fixed-width limits do not apply to, and the
  fixed-width chunks Cell Ranger and loompy write hold under 1 MiB.

### Fixed

- **Text is read at the cost of its values, not of its longest one**
  ([#143](https://github.com/cellgeni/adata-cli/issues/143)). Text was
  decoded into a fixed-width array as wide as its block's longest value,
  so one value of 100,000 characters made `export dataframe --chunk 2000`
  take 802 MB. `export dataframe`, `subset`, `split` and `concat` now
  decode text value by value, which takes 13 MB there, and text stored at
  a fixed width is read as many rows at a time as 64 MiB holds. A query's
  `in` list keeps its speed: text that fits that budget at its longest
  value is still matched at a fixed width. A trailing NUL in Zarr text is
  now kept, as anndata reads it.
- **Converters write each chunk of a Zarr output once**
  ([#144](https://github.com/cellgeni/adata-cli/issues/144)). Five
  converters wrote blocks straight into chunks they did not line up with,
  so each chunk was decoded and encoded again for every block that touched
  it: `import dataframe` of 400,000 rows into Zarr v3 encoded the index 17
  times over, `convert --dense` of a text matrix five times X (to h5ad too,
  whose gzip chunks were larger than HDF5's chunk cache), a 1.2M-barcode MTX
  folder's index four times, and Xenium's `obsm/spatial` 3.2 times. The obs
  index of every format, the columns of `import dataframe`, Parse, Visium
  and Xenium, MuData's arrays and `--dense` X are now written through
  `RowWriter`, each chunk once. A new Zarr array keeps zarr's own chunks
  unless they are larger than `RowWriter` holds, a table's columns share
  128 MiB among them, as `split`'s outputs do, and a text matrix's dense X
  takes chunks of 8 MiB of whole rows, where they held 64 MiB.
- **A MuData conversion reads sparse matrices in blocks bounded in bytes**
  ([#144](https://github.com/cellgeni/adata-cli/issues/144)). The export
  read a sparse X 16,384 rows at a time whatever their entries: 1.3 GB at
  once for a multiome X of 10,000 ATAC entries a cell, where `subset` reads
  32 MiB. It reads 32 MiB of `data` and `indices` a block now, as `subset`
  reads at least, and so does the import, which read a global sparse
  matrix 16,384 rows or columns at a time.
- **Text copied from Zarr to h5ad is compressed, as anndata compresses it**
  ([#144](https://github.com/cellgeni/adata-cli/issues/144)). A compressed
  Zarr array became gzip in an h5ad, except text, and `--compression` left
  HDF5 text uncompressed whatever was asked. HDF5 keeps a 16-byte pointer
  into the file's heap for each value, so the obs index of 200,000 barcodes
  took 3.2 MB where anndata's `write_h5ad(compression="gzip")` takes 0.46,
  and the store came out 32 to 44% larger than anndata's. Text now takes gzip
  as the rest does, and `--compression` applies to it; text that was not
  compressed stays so.
- **The streaming transpose no longer slows with the square of its nonzeros**
  ([#145](https://github.com/cellgeni/adata-cli/issues/145)). Each of its
  buckets was three HDF5 datasets, grown by an append for every block of
  the input that reached it, so at a fixed block size the appends grew as
  the square of the nonzeros; the audit's 115,000 × 2.34M transpose took
  46 minutes on the farm. Each bucket is now a fixed region of one scratch
  file, written once a block, and the sorts behind it run in linear time.
  At 20 million nonzeros the transpose takes 1.2 to 1.5 s at any block
  size, where it took 2.4 s at a million entries a block and 27 s at
  32,768. Imports that sort entries arriving out of order (an MTX file in
  another order, loom, text, CellBender's raw counts, a MuData modality)
  go through the same buckets. Beside a Zarr output the buckets are now a
  file, `out.zarr.adata-scratch-*.h5`, as beside an HDF5 output,
  uncompressed: 16 bytes and the value an entry.
- **`split` into many groups no longer holds every cell for each group**
  ([#145](https://github.com/cellgeni/adata-cli/issues/145)). Each output
  of a sparse matrix kept a count for every row it would write until the
  end, so `split --axis var` of a CSR X held 8 bytes a cell for each group,
  and HDF5 kept the text each open output was given (obs's names) in a
  metadata cache of up to 32 MB a file. Pointers are now written as the
  blocks arrive, and each output's metadata cache is held to 64 KB. A split
  of 300,000 cells into 120 groups by var added 50 to 110 MB to one into 2,
  where it added 743 MB, and a split of the benchmark's ci tier into 100
  groups took 4.2 s and 219 MB where it took 5.4 s and 567 MB.
- **A numeric `in` list is matched in one pass**
  ([#145](https://github.com/cellgeni/adata-cli/issues/145)). `x in (...)`
  compared the whole column with each value of the list in turn: 10,000
  values over 2 million rows took 3.2 s. The list is now parsed once and
  matched with `np.isin` in 0.01 s, each value at the column's dtype as
  before.

## 0.17.12

The second wave of fixes from the December 2026 audit
([#149](https://github.com/cellgeni/adata-cli/issues/149)), on fidelity.
`concat` now pads an outer join as `anndata.concat` does: a dense matrix's
missing cells are NaN, var's columns are padded before `--merge` decides,
and a text column keeps its kind of missing value. A query of thousands of
terms runs, a names file saved with a byte-order mark keeps its first name,
and `split` names its stores in every script, cutting a label too long for
a file name. Converted stores read as Cell Ranger, scanpy and anndata
expect: float16 becomes a float32 sparse matrix, the names `--make-unique`
changes are kept for export, Flex's target sets survive a round trip,
quoted names in an MTX folder are unquoted, and a malformed loom graph is
refused before anything is written. Four changes may need attention:
`concat --join outer` pads dense matrices with NaN where it padded 0
(`--fill-value 0` keeps the old fill); `concat --merge same` and `unique`
compare var columns by dtype as well as by value, on an inner join too;
the stores `split` and `convert` name after labels keep non-ASCII letters;
and the MTX export refuses a double quote anywhere in a feature's id, name
or type.

### Changed

- **`concat --join outer` pads dense matrices with NaN, as anndata does**
  ([#141](https://github.com/cellgeni/adata-cli/issues/141)). The cells of a
  dense X or layer that an input has no value for, the genes it lacks, were
  0, so a gene an input never measured read as one measured at zero.
  `anndata.concat` pads them with NaN, and now so does `concat`. An integer
  matrix becomes float64 when cells are filled, and stays integer when none
  is. `--fill-value 0` keeps the old fill. Sparse matrices leave those cells
  out, as zeros, as before and as in anndata. The free-space check counts
  what the fill adds.
- **The container image moves to typer 0.29, rich 15 and numpy 2.5**
  ([#159](https://github.com/cellgeni/adata-cli/pull/159)). Dependabot
  updated the lock the image installs. typer 0.29 no longer installs click,
  and checks options with Pydantic, which adds about 0.1 s to a command's
  start. A pip install has resolved typer 0.29 since its release on
  2026-11-09.

### Fixed

- **`concat --merge` keeps var columns under an outer join**
  ([#141](https://github.com/cellgeni/adata-cli/issues/141)). An input
  lacking some of the output's genes counted as lacking every var column, so
  `--merge first` dropped a column every input had. Each input's columns are
  now padded to the output's genes, missing where it lacks one, before the
  strategy decides, as anndata reindexes them. `same` and `unique` compare
  the columns as anndata does, by dtype as well as by value, so float32 no
  longer equals float64, nor a categorical plain text. A boolean column
  padded this way is nullable, as anndata 0.13.3 makes it; 0.13.0 to 0.13.2
  left it as objects. varm and varp are not padded yet.
- **`concat` keeps a text column's kind of missing value**
  ([#141](https://github.com/cellgeni/adata-cli/issues/141)). anndata 0.13's
  pandas `str` columns, whose missing value is NaN, came back as `string`,
  whose missing value is pd.NA, because the concatenated column lost its
  `na-value`. It is kept now, and `str` meeting `string` gives `string`, as
  pandas gives it.
- **`concat --label ''` is refused**
  ([#141](https://github.com/cellgeni/adata-cli/issues/141)). An empty label,
  as `--label "$SAMPLE"` gives when the variable is unset, was taken for no
  label: exit 0 and no column. It is refused before anything is written. So
  are the other names a column cannot have: `.`, `..`, a name holding `/`,
  `_index`, Zarr's metadata names, and names longer than 255 bytes. Some of
  these failed part way through the write.
- **A query of thousands of terms selects rows**
  ([#141](https://github.com/cellgeni/adata-cli/issues/141)). A generated
  `--obs-query` of about 1,000 `or` terms failed with "maximum recursion
  depth exceeded". Chains of `and` and `or` are now evaluated in a loop.
  Parentheses nested more than 100 deep are refused, with the reason.
- **A names file saved by Excel or Notepad keeps its first name**
  ([#141](https://github.com/cellgeni/adata-cli/issues/141)). Those editors
  write a byte-order mark, which stayed on the first name. That name then
  matched nothing, and `subset --obs`/`--var` left its row out with only a
  count in a warning. The mark is dropped now, and the warning names the
  names that match nothing.
- **`split` names its outputs in every script, and fits long labels**
  ([#141](https://github.com/cellgeni/adata-cli/issues/141)). Only ASCII
  letters and digits were kept. `Zürich` became `Zrich.h5ad`, and `日本語`
  became `NA.h5ad`, the store of the rows with no value. A label over the
  255 bytes a file name holds failed the run after its plan. Letters and
  digits of every script are kept now, and a label is cut to 200 bytes.
  Labels that differ only in case, or in how a letter is composed, get
  their own stores. `convert --split-feature-types` and `--all-samples` name
  their outputs the same way.
- **A float16 dataset converts to a float32 sparse matrix that anndata reads**
  ([#142](https://github.com/cellgeni/adata-cli/issues/142)). `adata convert
  m.hdf5 --key m` on a float16 dataset exited 0 having written a float16 CSR
  X. scipy has no float16 sparse matrix, so anndata could not read the
  store. It is now widened to float32, with a warning, as the 10x and loom
  imports already did; so are a loom graph's float16 weights, and float16
  stored big-endian, which those imports missed. `--dense` keeps float16,
  which anndata reads. `--dense` also takes a dataset with no rows or no
  columns, which it refused with h5py's "Chunk shape must not be greater
  than data shape", though the same dataset converted without `--dense`.
- **`--make-unique` no longer changes the names an export writes**
  ([#142](https://github.com/cellgeni/adata-cli/issues/142)). With
  `--var-names gene_symbols --make-unique`, a 10x `.h5` or MTX folder whose
  names repeat was exported with the suffixed names (`TBCE-1`) as Cell
  Ranger's feature names. The names as they were are now kept in
  `var["gene_symbols"]`, after `gene_ids`. The 10x and MTX exports write
  them, so a round trip gives back the source's `features/name`, and the
  loom export writes them as `Gene`. var gains that column only when
  `--make-unique` changes a name; otherwise it is laid out as scanpy lays it
  out.
- **Flex and targeted runs keep their target sets through a round trip**
  ([#142](https://github.com/cellgeni/adata-cli/issues/142)).
  `features/target_sets` was dropped on import. It is now kept in
  `uns["cellranger"]["target_sets"]`, each set as the ids of its features,
  so it stays right after var is subset. An export writes each set back as
  Cell Ranger does, as sorted uint32 indices.
- **Quoted names in an MTX folder are unquoted**
  ([#142](https://github.com/cellgeni/adata-cli/issues/142)). A folder
  written by R's `write.table`, which quotes every name by default,
  converted with the quotes in obs and var names (`"AAAC-1"`). A field that
  opens with a double quote is now unquoted, as pandas reads it, and a
  quoted field that does not close on its line is refused before anything is
  written, naming the file and line. scanpy 1.12.5 and later read these
  files with quoting off
  ([scverse/scanpy#4329](https://github.com/scverse/scanpy/pull/4329)) and
  keep the quotes, as Seurat does for barcodes; earlier scanpy versions
  unquote, as `convert` does. Since readers disagree, the MTX export still
  refuses names that would need quoting, and now says why. It also refuses a
  double quote anywhere in a feature's id, name or type: R's `read.delim`,
  which Seurat may read `features.tsv` with, would start a quoted field
  there and read on.
- **A loom graph is checked before anything is written**
  ([#142](https://github.com/cellgeni/adata-cli/issues/142)). A graph whose
  `a`, `b` and `w` differ in length was refused only after the output store
  had been created and obs, var and the attributes written. The plan now
  refuses it, naming the lengths. It also refuses an `a`, `b` or `w` that is
  not a 1-D array of numbers.
- **The MTX export docs give the order entries are written in**
  ([#142](https://github.com/cellgeni/adata-cli/issues/142)). They said
  barcode order, but a CSC matrix is written gene by gene, the order it is
  stored in. Every Matrix Market reader accepts either.

## 0.17.11

The first wave of fixes from the December 2026 audit
([#149](https://github.com/cellgeni/adata-cli/issues/149)), on safety.
Input is checked more closely: HDF5 references that escaped 0.17.5's
checks; Zarr links that belong to no element, which `import` copied in as
the files they point at; pickles that could crash `convert` or ask for
gigabytes; and images in formats the docs never named. When one of several
outputs fails to move into place, every one is put back; a dead run's lock
is taken over by one run at a time; the next run names the scratch a killed
run left, Xenium's unpack folder aside; and the free-space check covers
folder sources and `recast`'s scratch. Every `import` checks its target and
its input before it copies the store, and an array imported into `obs` or
`var` is now a column anndata reads. A command whose reader stops early
ends quietly, and only a reviewed release tag on `main` publishes. Three
changes may need attention: `split` refuses a `--min-size` that skips every
group, where it exited 0 having written no store; `import` refuses a name
at an AnnData store's top level that is not part of its layout, and
suggests `uns/`; and `import image` reads only PNG, JPEG and TIFF, as the
docs said.

### Fixed

- **An array imported into `obs`, `var` or `raw/var` is a column anndata reads**
  ([#140](https://github.com/cellgeni/adata-cli/issues/140)). `adata import
  array data.h5ad obs/score score.npy` exited 0 and wrote the column, but left
  it out of obs's `column-order`, the list anndata reads a frame's columns
  from, so anndata never showed it and a round trip through anndata dropped
  it. The column is now listed, in a frame in `obsm` or `uns` too, and a
  column it replaces keeps its place. A column of `raw/var` is measured
  against raw's variables, where one of any length was written, and one of a
  frame in `uns` against the frame. A column named as the frame's index, which
  it used to replace (`obs/_index` turned obs_names into `0.0`, `1.0`, …), or
  `_index` or `__categories`, is refused, and so is a column of a frame the
  store does not hold as a dataframe.
- **Every `import` refuses before it copies the store**
  ([#137](https://github.com/cellgeni/adata-cli/issues/137)). `import
  dataframe`, `import dict` and `import image` refused a target the layout
  forbids, a CSV of the wrong length, a JSON file that cannot be written
  there or an image of the wrong height only after copying the whole store,
  which takes as long, and as much room, as the store is large. Now every
  subcommand checks its target and its input first, as `array` and `sparse`
  already did; a CSV's first pass and a JSON file's parse simply come before
  the copy, so neither is read more than before. `Copied in.h5ad → out.h5ad`
  is printed only once the import has succeeded. A Zarr source whose
  metadata hides a codec that runs code is refused naming the array, and a
  named pipe given as the source is refused at once, where `import` waited
  on it for ever.
- **`import` names the shape a path needs, where an input lacks a dimension**
  ([#140](https://github.com/cellgeni/adata-cli/issues/140)). A scalar `.npy`
  into `obsm`, `varm`, `obsp`, `varp` or `raw/varm` failed with `Error: tuple
  index out of range`, and a 1-D array into `obsp` or `varp` was written,
  though anndata cannot read a store holding one.
- **A top-level name outside the AnnData layout is refused for what it is**
  ([#140](https://github.com/cellgeni/adata-cli/issues/140)). `var` was
  matched as a bare prefix, so `adata import array data.h5ad
  variance_explained v.npy` was measured against var and refused because
  "var has 2 features". anndata cannot read a store with an element it does
  not know at its top level, so every `import` now refuses one, naming the
  layout, and suggests `uns/`. A MuData `.h5mu`'s own `mod`, `obsmap` and
  `varmap` are still written to in a store laid out as a MuData, and refused
  in an AnnData store.
- **`import dict` refuses MuData's groups in an AnnData store too**
  ([#140](https://github.com/cellgeni/adata-cli/issues/140)). Like every
  other import, it now refuses `mod`, `obsmap` and `varmap` in a store that
  is no MuData, before the copy and with the same message. Written there,
  they left a store anndata could not read. In a MuData store, such as an
  `.h5mu`, they are written as before.
- **A swap that fails part way puts every output back**
  ([#138](https://github.com/cellgeni/adata-cli/issues/138)). Several
  outputs are moved into place together (`split`'s groups, a store and its
  manifest). When one move failed, the outputs already moved were deleted
  before their old copies were renamed back. If that delete failed part way
  (a read-only folder in a Zarr store, NFS's `.nfs` files), the output was
  left half deleted, its old copy stranded as `out.adata-old.*`, and the
  error was the delete's rather than the one that failed the run. A new
  output is now renamed back aside, which cannot fail half way. Every step
  is tried whatever happens to the others, anything left is named in a
  warning, and the error that failed the run is the one reported. The same
  holds for cleaning up after a failed write.
- **Two runs can no longer both take over a dead run's lock**
  ([#138](https://github.com/cellgeni/adata-cli/issues/138)). With a lock
  left by a killed run and three runs starting on one output at once, one
  run could move another's fresh lock aside and delete it, so two runs
  wrote the same output. A dead run's lock is now taken over by one run at
  a time, under `out.h5ad.adata-lock.takeover`, and only while it still
  names that run. The runs that give way are told the lock is taken, not
  to delete it.
- **The next run names the scratch a killed run left**
  ([#138](https://github.com/cellgeni/adata-cli/issues/138)). `concat`'s
  CSC buckets, `recast`'s transposes and imports that sort entries wrote a
  hidden scratch file beside the output (`.adata-*.concat-scratch.h5`,
  `.adata-*.transpose-scratch.h5`), deleted only on the way out. A run
  killed outright left it there unnamed. The next run's refusal listed only
  the temporary output, so the scratch, 16 bytes or more an entry, stayed
  after the clean-up. Scratch is now `out.h5ad.adata-scratch-*.h5`, and the
  next run names it with the other leftovers.
- **`recast` to CSC checks free space before writing its scratch**
  ([#138](https://github.com/cellgeni/adata-cli/issues/138)). A dense
  matrix written as CSC wrote its whole CSR scratch beside the output,
  uncompressed with int64 coordinates, and only then checked whether the
  disk could hold it. On a disk with 1.2 MB free, a 0.8 MB matrix wrote
  11 MB of scratch, and a full disk can stop HDF5 with nothing cleaned up.
  It now counts the nonzeros first and refuses before writing anything.
  Counting costs a read of the matrix, which `--no-space-check` skips.
- **`subset` and `split` size their outputs by what each element keeps**
  ([#138](https://github.com/cellgeni/adata-cli/issues/138)). The
  free-space estimate scaled the whole store by the shares of obs and var
  kept, as if obs, obsm and obsp shrank with var. Keeping 1 of 100 genes of
  a store whose obsm was most of it asked for 1% of an output nearly its
  size, so the check passed on a disk far too small. `split` scaled it by
  the rows its groups keep, though each group's store holds the whole of
  uns and of the other axis. Each element is now scaled by the axes it is
  aligned to, and a sparse matrix's offsets by its rows.
- **`split` refuses a `--min-size` that skips every group**
  ([#138](https://github.com/cellgeni/adata-cli/issues/138)). It exited 0
  having written no store, created the output folder, and replaced any
  manifest with one listing nothing. It is now refused before anything is
  written, naming the largest group.
- **`convert` checks every input before it reads one, and refuses an output
  that is any of them**
  ([#135](https://github.com/cellgeni/adata-cli/issues/135)). It used to open
  a file to tell its format before checking it for data held in another
  file, so an external link to a FIFO hung the run; a pipe given as the
  source, or where a folder source keeps its matrix, is now refused too. It
  also checked the output against the source alone, so `-o` naming
  CellBender's `--raw` file replaced the raw matrix it was reading, exit 0.
  A `--to 10x-mtx` folder inside a Zarr input was written among its chunks,
  and any output reaching into a Zarr input through a link among its folders
  was written there, one replacing an array of the input with a whole store;
  both are refused, as every other output inside an input is.
- **Folder sources are checked for free space**
  ([#135](https://github.com/cellgeni/adata-cli/issues/135)). A Space Ranger
  `outs/`, a Xenium bundle, an MTX folder or a Parse run converted to
  `.h5ad` was written however full the disk was, and a full disk can stop an
  HDF5 write inside the library, where nothing cleans up. The estimate is
  the files the conversion reads, its matrix and tables, not the images and
  BAMs beside them, for a Visium or Xenium matrix named on its own too. A
  Zarr store kept as links (datalad, git-annex, DVC) was measured by the
  links' own few bytes; `convert` now measures it by the files they point
  at.
- **Xenium's `analysis.tar.gz` is unpacked only while writing, and removed
  after** ([#135](https://github.com/cellgeni/adata-cli/issues/135)). It was
  unpacked while planning, before the output was checked, and a refused or
  failed run left `.adata-xenium-*` beside the output.
- **The HDF5 guard's remaining gaps are closed**
  ([#135](https://github.com/cellgeni/adata-cli/issues/135)). Some HDF5
  references escaped the checks added in 0.17.5, and a crafted file could
  make the check itself take gigabytes of memory, in `ls` and `view` too.
- **`import` copies a Zarr store's links as zarr reads them**
  ([#135](https://github.com/cellgeni/adata-cli/issues/135)). It copied with
  every link followed, so a link to a file outside the store, part of no
  element, came out in the output as a copy of that file, and a link to `/`
  copied the disk. A link zarr reads through, such as a chunk of a datalad,
  git-annex or DVC store, is still copied as the file it points at; any
  other link stays a link, whatever it is named; a link to a folder is
  refused.
- **Images are read only as the formats the docs name**
  ([#137](https://github.com/cellgeni/adata-cli/issues/137)). Pillow picked
  a decoder for an image from among all of its plugins, whatever the file's
  name. `import image` now reads PNG, JPEG and TIFF, and Visium's tissue
  images are read as PNG; a file of any other format is refused, before
  anything is written.
- **A crafted pycisTopic pickle is refused rather than crash `convert`**
  ([#136](https://github.com/cellgeni/adata-cli/issues/136)). Pickles are
  trusted input, but the reader promises to check what numpy, scipy and
  pandas are given before they act on it, and a crafted pickle could get
  past that: `convert` crashed, with no `Error:` line. Every object is now
  checked before they act on it.
- **A pickle cannot ask for memory out of proportion to its size**
  ([#136](https://github.com/cellgeni/adata-cli/issues/136)). A length it
  names without holding the data for it, or a value it builds from one part
  shared many times over, is held to the bytes it holds, and counted before
  anything is made for it: a pickle of a few hundred bytes made the reader
  take hundreds of MiB, or gigabytes, before refusing it. Names must be text
  or numbers, and only text, numbers and flat lists of them are written as
  text.
- **Detecting a large text table no longer reads it**
  ([#136](https://github.com/cellgeni/adata-cli/issues/136)). The pickle
  sniffer reads 64 KiB at most. A table whose header began with "B" was read
  as a pickle's 1.87 GB of bytes, and a gzipped one inflated.
- **Column labels holding `/`, or empty, are renamed with a warning**
  ([#136](https://github.com/cellgeni/adata-cli/issues/136)), as a loom's
  fields are: `/var` wrote an h5ad anndata could not open, and `/uns/x` a
  stray `uns["x"]`, both with exit 0. A sample in `path_to_fragments` like
  that is refused instead, since a renamed key would no longer match
  `sample_id` and the cell names.
- **Integers held as `object` keep their values past int64**
  ([#136](https://github.com/cellgeni/adata-cli/issues/136)): `2**63` was
  written as `-2**63`. They are written as uint64, as pandas reads them, and
  as floats, with a warning, only where no integer dtype holds them.
- **A pickle saved by pandas 3 converts**
  ([#136](https://github.com/cellgeni/adata-cli/issues/136)). pandas 3 keeps
  text in Arrow arrays, whose pickles were refused. Their text is now decoded
  without pyarrow, every offset checked first.
- **Control characters in names print as escapes**
  ([#137](https://github.com/cellgeni/adata-cli/issues/137)). A store's
  member names, labels and attribute values reached the terminal as they
  were. A control character in one now prints as an escape such as `\x1b`
  or `\n`, in every message and in `ls`. `ls -1` writes such a name on one
  line, where a newline used to make it two paths.
- **A reader that stops early ends any command quietly**
  ([#137](https://github.com/cellgeni/adata-cli/issues/137)). `adata ls
  data.h5ad -1 | head -1` and `adata export image ... | head` printed
  `Error: Broken pipe` and exited 1, which fails a `pipefail` script. `ls`
  without `-1`, `view` and `--version` exited 1 as well, without a word.
  Only the other exports ended quietly
  ([#91](https://github.com/cellgeni/adata-cli/issues/91)). Every command
  now ends quietly, with exit code 0. When stderr's reader goes
  (`2>&1 | head`), the messages it misses are dropped and the command
  finishes, its exit code saying whether it wrote its output; the first of
  them used to end the run with exit 1, whether or not the output was in
  place. A run started with stdout closed (`>&-`) works, where
  `export … -o` failed and threw away the file it had written.
- **Python warnings print as `Warning:` lines**
  ([#137](https://github.com/cellgeni/adata-cli/issues/137)). A warning
  from the storage layer or a library printed in Python's own format, with
  the tool's source file, line number and line of code. Each is now one
  `Warning:` line on stderr, like the CLI's own.
- **Only a reviewed release tag on `main` publishes, one release at a time**
  ([#139](https://github.com/cellgeni/adata-cli/issues/139)). Release tags
  and the publishing environments are now restricted in the repository's
  settings, and `publish.yml` checks that the tagged commit is on `main`
  before anything is published. Releases run one at a time, none is
  cancelled once started, and every job has a timeout. The release notes
  show the changelog's paragraphs as paragraphs, where every wrapped line
  had been a line break since 0.17.7. A release is marked Latest on GitHub
  only when it is the newest `X.Y.Z`, as the image's `:latest` already
  was. The benchmark runs once a release is out, rather than for every tag
  pushed, and its results arrive as a branch for a pull request rather
  than a commit to `main`. Quay's credentials are used from the `quay`
  environment. Dependabot proposes updates to the pinned actions, the lock
  and the image's base, and `SECURITY.md` says how to report a
  vulnerability privately.

## 0.17.10

numcodecs 0.16.6 or later is now required. numcodecs fixed the root of
0.17.9's security issue in its own releases in October: its `pickle` codec
no longer decodes unless the process opts in. `adata` already refused the
codec whatever numcodecs was installed; the new floor means every
environment `adata` installs, and its container image, carries numcodecs'
fix for other readers too.

### Fixed

- **numcodecs 0.16.6 or later is required**
  ([#134](https://github.com/cellgeni/adata-cli/issues/134)). numcodecs
  0.15.2, 0.16.6 and 0.17.1 refuse to decode the `pickle` codec unless
  `NUMCODECS_ALLOW_UNSAFE_PICKLE_DECODE` is set
  ([GHSA-jqc8-qjfv-5m6r](https://github.com/zarr-developers/numcodecs/security/advisories/GHSA-jqc8-qjfv-5m6r)).
  The floor was 0.14, so a resolution could keep a numcodecs that runs a
  crafted store's code in any reader, and the image shipped 0.16.5. The
  floor is now 0.16.6, skipping 0.17.0, and the image ships 0.17.1. adata's
  own refusal (0.17.9) holds either way: a test now runs it with numcodecs
  told to unpickle. numcodecs' advisory has not reached GitHub's advisory
  database, so Dependabot never flagged the old pin.

## 0.17.9

A security fix: upgrade if you open Zarr stores that someone else wrote. A
Zarr v2 store can tell zarr to decode any text array with numcodecs'
`pickle` codec, which unpickles each chunk and so runs whatever code the
store's author put there. `subset`, `split`, `concat`, `recast`, `convert`
and `export` read such a store as asked and ran that code, and `subset` to
Zarr carried the codec into its output. Every release that reads Zarr did.
A store is now checked when it is opened, and one naming a codec `adata`
does not decode is refused before any chunk is read.

### Fixed

- **A Zarr store naming the `pickle` codec, or any codec adata does not
  decode, is refused** ([#132](https://github.com/cellgeni/adata-cli/pull/132)).
  zarr decodes a chunk with whatever codecs its array's metadata names, and
  zarr-python and anndata run a pickled chunk the same way. `adata` now
  keeps numcodecs and zarr from building any codec outside a list of those
  that compress or transform bytes, numbers and text, whatever metadata
  names it and whenever it is read. A store is also checked when it is
  opened, through the metadata each read uses, and every metadata file in it
  before it is copied, and one naming such a codec is refused before
  anything is read or copied, naming the array and the codec. `json2` and
  `msgpack2`, which build Python objects in a shape the chunk names, are
  refused too; anndata writes none of them. The
  [Zarr specification](https://cellgeni.github.io/adata-cli/reference/spec-zarr/#codecs-read)
  lists the codecs read, and
  [troubleshooting](https://cellgeni.github.io/adata-cli/troubleshooting/)
  what to do with a store that is refused.

## 0.17.8

Faster on a cluster's shared filesystem. A sparse matrix is read at least
32 MiB at a time, so `subset`, `split` and the 10x-style conversions no
longer read a narrow matrix a few hundred KB at a time: on Lustre, a subset
of a 4.3M × 480 store took a quarter of the time. `adata` no longer asks
numpy for huge pages, which on a node with fragmented memory stalled every
large allocation in the kernel. A new page, Performance on cluster storage,
sets out what a probe of Lustre, node-local `/tmp` and NFS measured, with the
probe itself in `benchmarks/lustre/`.

### Added

- **Performance on cluster storage**
  ([#130](https://github.com/cellgeni/adata-cli/pull/130)). A reference page on
  what each command costs on Lustre, where its time goes, how h5py, zarr,
  DuckDB and obstore read and write against the filesystem's own speed, how
  Lustre, node-local `/tmp` and NFS compare, what `--chunk` does, and what
  could make `adata` faster. The probe that measured it, for LSF clusters, is
  in `benchmarks/lustre/`, with a cleaned summary of its results and the
  script that draws the page's charts from it.

### Changed

- **A sparse matrix is read at least 32 MiB at a time**
  ([#129](https://github.com/cellgeni/adata-cli/pull/129)). A block was
  `--chunk` rows' worth of entries, so a narrow matrix was read in small
  pieces: 800 KB a read for 1,024 rows of 480 genes, each one a round trip
  on a network filesystem. A block now holds at least 32 MiB of values and
  indices, the size a dense array is already copied in. `subset --obs` of
  half the cells of a 4.3M × 480 store on Lustre took 1.5 to 2.1 minutes,
  against 6.4 to 6.9, at the same peak memory. This covers `subset`, `split`
  and the 10x, Visium, Xenium and CellBender conversions; `concat` and
  `recast` are not changed yet.

### Fixed

- **`adata` no longer asks numpy for huge pages**
  ([#129](https://github.com/cellgeni/adata-cli/pull/129)). numpy asks Linux
  for transparent huge pages for every array of 4 MiB or more. On a node
  whose memory is fragmented, the kernel's default makes each such page
  fault wait on a compaction that fails: a 2 GB write had written nothing
  after 55 minutes, all of it in the kernel, and took 11 seconds without the
  request. Each run turns it off; a `NUMPY_MADVISE_HUGEPAGE` you set is
  kept.

## 0.17.7

`adata import dataframe --categorical` keeps numeric-looking labels such as
leiden clusters as categoricals of their text, so an `export dataframe` →
edit → `import dataframe` round trip keeps them. `adata convert
--feature-type` and `--split-feature-types` now work on any 10x input,
Cell Ranger 2's included, so a pipeline can pass the same flags whatever it
is given. Every tag now gets its GitHub release, with its changelog section
as the notes.

### Changed

- **`--feature-type` and `--split-feature-types` take a 10x input with no
  feature types as gene expression**
  ([#127](https://github.com/cellgeni/adata-cli/issues/127)). They were
  refused on a Cell Ranger 2 `.h5` (CellBender 0.2's on Cell Ranger 2
  input too) and on an MTX folder whose features file has no type column,
  though both convert without them. Such an input holds gene expression
  alone: `--feature-type "Gene Expression"` keeps every feature, with a
  warning saying so, any other type is refused, and `--split-feature-types`
  writes one `OUT.Gene_Expression` output. A `genes.tsv` with a third
  column still refuses them, since that column is not read (as in scanpy);
  naming the file `features.tsv` makes its types count.

### Fixed

- **`--categorical` keeps numeric-looking labels**
  ([#124](https://github.com/cellgeni/adata-cli/issues/124)). `adata import
  dataframe … --categorical leiden` left leiden clusters `0`, `1`, `10` as
  int64. A column named in `--categorical` is now read as text and stored as
  a categorical whatever its values look like, so `007` also keeps its
  zeros; what pandas reads as missing stays a gap. A forced column with more
  than 65,536 distinct values is written as strings, numbers included (it
  used to stay numeric).
- **Every tag gets a GitHub release**
  ([#114](https://github.com/cellgeni/adata-cli/pull/114)). Releases were
  cut by hand and stopped at 0.11.1; 0.12.0 to 0.17.6 have been backfilled.
  `publish.yml` now creates the release once PyPI has the version, with the
  tag's section of this changelog as its notes and the benchmark summary
  appended, and refuses a tag with no section before anything is published.

## 0.17.6

The last wave of fixes from the October 2026 audit
([#87](https://github.com/cellgeni/adata-cli/issues/87)), on streaming, which
closes it. Reads and writes follow the source's chunks and shards, so
anndata 0.13's sharded Zarr v3 stores stream at the cost `--chunk` implies
and each shard is written once; `recast` checks and converts in `--chunk`
blocks; `split`'s memory no longer grows with its groups. Pickle reading is
hardened, 16-bit images export as they are, and the CLI's output is plain
lines in logs and pipes, with names printed as the store spells them.
h5py 3.16 or later is now required; its Linux wheels need glibc 2.28.

### Changed

- **h5py 3.16.0 or later is required**
  ([#96](https://github.com/cellgeni/adata-cli/issues/96)). h5py 3.15 kept 32
  to 160 bytes of memory for good on every dataset read and write, so long
  streaming runs grew with their number of blocks. h5py 3.16's HDF5 2.0 gives
  each dataset an 8 MiB chunk cache; stores are opened with 1 MiB, as before.
  Its Linux wheels need glibc 2.28 or later.

### Fixed

- **Subset, split, concat, recast and convert write each Zarr v3 shard once**
  ([#97](https://github.com/cellgeni/adata-cli/issues/97)). anndata 0.13 writes
  Zarr v3 sharded, a whole array in one shard. Commands wrote outputs a
  `--chunk` block at a time, and zarr rewrites a whole shard for a write of any
  part of it: subset and concat wrote 15 times the bytes they meant to, split
  121 times, and a dense subset held 1.7 GB. Outputs are written a whole shard
  (or chunk) at a time now. A shard is cut along its rows to at most 8 MiB, 128
  MiB shared across the outputs `split` writes at once, and about four times
  that is held while zarr encodes it.
- **Outputs keep a sharded source's shards and inner chunks**
  ([#97](https://github.com/cellgeni/adata-cli/issues/97)). A sparse matrix's
  `data` and `indices` dropped the shard and kept the inner chunk, 245 elements
  a file under anndata 0.13 with zarr 3.1: thousands of files per array. An
  h5ad output took the inner chunk as its HDF5 chunk, making a file twice
  anndata's own. Zarr v3 outputs keep the shard. HDF5 outputs let HDF5 choose
  their chunks, and `--zarr-format 2` takes the shard as the chunk.
- **Sparse `subset` and `split` follow `--chunk`**
  ([#97](https://github.com/cellgeni/adata-cli/issues/97)). Blocks were 4,096
  rows or columns whatever `--chunk` said, so a CSC block (4,096 genes across
  every cell) grew with the number of cells. A block holds about as many
  entries as `--chunk` rows do now, and a gene expressed in every cell is read
  in parts.
- **Reads follow the source's chunks**
  ([#97](https://github.com/cellgeni/adata-cli/issues/97)). `subset`, `split`,
  `concat`, `recast`, `convert` and `export` read a dense matrix in whole
  chunks of the source, so a chunk taller than `--chunk` is no longer decoded
  once for every block: 7 to 60 times the matrix for zarr's own chunks or
  chunks of (n_obs, 8). Past 32 MiB, `subset`, `split` and `convert` read a
  band of columns, so `convert` no longer reads a column-chunked matrix whole.
  A Zarr v3 shard's index is read once per command, not once per block.
- **`split` memory no longer grows with the number of groups**
  ([#97](https://github.com/cellgeni/adata-cli/issues/97)). An open HDF5 file
  costs about 0.6 MB whatever is in it, and split held up to 1,024 open at
  once: 581 MB of RSS at 512 groups, against 143 MB now. It writes at most 128
  outputs per pass over the matrices, so past 128 groups the matrices are read
  once per 128. Each output is written a whole chunk at a time, so a chunk 512
  rows tall is no longer decoded and encoded once for every block.
- **`recast --dtype` checks a dense matrix a block at a time**
  ([#96](https://github.com/cellgeni/adata-cli/issues/96)). The round-trip
  check read the whole matrix at once, and two more copies of it, whatever
  `--chunk` said. It reads `--chunk` rows now, as the conversion does.
- **Densifying a CSC matrix, and writing a dense one as CSC, hold `--chunk`
  rows** ([#96](https://github.com/cellgeni/adata-cli/issues/96)). Each block
  was `--chunk` columns of every row, so memory followed the number of cells: 8
  GB a block at 2M cells. Both now go through a CSR in scratch and the
  streaming transpose.
- **The streaming transpose reads about a chunk at a time on skewed matrices**
  ([#96](https://github.com/cellgeni/adata-cli/issues/96)). It stepped by the
  average row, so a run of genes expressed in every cell was read many chunks
  at once, and a gene expressed in every cell was sorted whole. It steps by
  entries now, and streams such a gene from a bucket of its own.
- **A sparse matrix made from a dense one keeps element-sized chunks**
  ([#96](https://github.com/cellgeni/adata-cli/issues/96)). `recast --layout
  csr`/`csc` and the 10x-h5 export gave `data` and `indices` the dense source's
  chunk height as their chunk, down to 16 elements: hundreds of thousands of
  chunks and a file three times the size.
- **`--force` no longer skips the index range check**
  ([#96](https://github.com/cellgeni/adata-cli/issues/96)). Given to accept a
  lossy cast, it also let `indptr` overflow `--indices-dtype` and wrap
  negative, a corrupt matrix with exit 0. A dense matrix made sparse is
  range-checked too.
- **float16 is refused for a sparse matrix**
  ([#96](https://github.com/cellgeni/adata-cli/issues/96)). scipy has no
  float16 sparse matrix, so the store `recast` wrote could not be read by
  anndata or scanpy. Use `--dtype float32`, or `--layout dense`.
- **A dense matrix made sparse by a lossy cast drops the zeros the cast makes**
  ([#96](https://github.com/cellgeni/adata-cli/issues/96)). Values that became
  0 were stored as explicit zeros, three times scipy's nnz in one case, which
  misleads nnz-based QC.
- **Matrices nested two or more groups deep are converted**
  ([#96](https://github.com/cellgeni/adata-cli/issues/96)). `recast` of
  `uns/neighbors/connectivities` reported converting it and copied it
  unchanged.
- **Pickle arrays are checked before use**
  ([#101](https://github.com/cellgeni/adata-cli/issues/101)). Reading a
  pycisTopic pickle checks each array it rebuilds (dtype, shape, and a sparse
  matrix's indices) before numpy, scipy or pandas uses it, and refuses a pickle
  that fails before anything is written, so a crafted pickle can no longer make
  scipy write out of bounds or have numpy read memory as another type. Dates
  and times are no longer read from pickles, which also stops a crafted
  timezone from opening a local file; pycisTopic's objects hold none. Pickles
  are still trusted input: read them only from a source you would trust with
  the data. Pickles that pandas 1.5 writes with missing values in a nullable
  text column now read.
- **Imputed pycisTopic matrices convert whatever their width**
  ([#101](https://github.com/cellgeni/adata-cli/issues/101)). `--dense`
  chunked X as 4096 cells by every feature, which HDF5 refused past 262,144
  float32 features, and CSR output held 4096 cells' coordinates at once,
  about 50 GB at 500,000 regions. Both now work about a million entries at
  a time, and a dense X is chunked the same way.
- **`--dense` is honoured for gene activity**
  ([#101](https://github.com/cellgeni/adata-cli/issues/101)). An imputed
  object holding a sparse matrix was written as CSR although `--dense` was
  given and the summary said dense.
- **A Xenium bundle converts into a new folder**
  ([#101](https://github.com/cellgeni/adata-cli/issues/101)). With only
  `analysis.tar.gz`, converting to an output whose folder did not exist yet
  failed with a bare "No such file or directory" naming a temporary path.
- **`export image` keeps 16-bit images**
  ([#101](https://github.com/cellgeni/adata-cli/issues/101)). Every value
  from 255 up was clipped to 255, silently. One channel of 16 bits is now
  written as a 16-bit PNG or TIFF, and values an image cannot keep are
  refused, naming their range; the new `--scale` stretches them onto 0-255.
- **Names with square brackets print as the store spells them**
  ([#103](https://github.com/cellgeni/adata-cli/issues/103)). Rich read the
  `[mt]` of scanpy's `pct_counts[mt]` as a style tag. `view`, `ls`, `split` and
  messages showed `pct_counts`, a name the next command could not find, and a
  name, label or attribute holding `[/x]` stopped the command. Every name,
  label, path and value from a store or the command line is escaped now.
- **`view FILE ENTRY` on a missing entry fails**
  ([#103](https://github.com/cellgeni/adata-cli/issues/103)). It printed its
  `Error:` line on stdout and exited 0, so a script took the message for the
  entry's description. It goes to stderr with exit code 1 now, as `ls` does.
- **Logs hold plain lines**
  ([#103](https://github.com/cellgeni/adata-cli/issues/103)). Written to a file
  or a pipe, stderr held colour and cursor codes and wrapped messages at 80
  columns, so `grep '^Error:' adata.log` found nothing. Off a terminal there
  are no codes now and an error is one line. On a terminal nothing changes.
- **`convert --help` names the extras to install**
  ([#103](https://github.com/cellgeni/adata-cli/issues/103)):
  `pyadata-cli[spatial]` and `pyadata-cli[pickle]` showed as `pyadata-cli`.
- **Help says what the commands do**
  ([#103](https://github.com/cellgeni/adata-cli/issues/103)):
  - `--to` lists only the formats `convert` can write;
  - `--inplace` says the source is replaced by a store written beside it, not
    modified directly;
  - `convert --help` says which formats are only read.
- **`adata.cli.main(argv)` runs `argv`**
  ([#103](https://github.com/cellgeni/adata-cli/issues/103)). It parsed the
  process's own command line instead.
- **The documentation matches the code**
  ([#103](https://github.com/cellgeni/adata-cli/issues/103)):
  - the command reference has every option;
  - troubleshooting and the pipelines guide list everything held whole in
    memory, images among them;
  - the testing page maps every test file and CI job;
  - the 0.17.1 entry below no longer says images are not loaded whole.

## 0.17.5

The second wave of fixes from the October 2026 audit
([#87](https://github.com/cellgeni/adata-cli/issues/87)), on fidelity. What
anndata and scanpy write survives every copy path, scanpy's marker genes and
anndata 0.7 files included; `subset` and `split` keep exactly the rows named
and subset every element as anndata does; `concat` takes any number of
inputs and orders an outer join as anndata does; the 10x, MTX, Parse,
CellBender, loom, SCope and MuData converters round-trip or refuse clearly;
and a release publishes only what passed. Two changes need attention: zarr
3.2 or later is required, and the container image runs as an unprivileged
user, so a Docker run that writes to a mounted folder needs `--user`.

### Changed

- **The container image runs as an unprivileged user**
  ([#102](https://github.com/cellgeni/adata-cli/issues/102)). It runs as uid
  10001 rather than root, and its base is pinned by digest. duckdb's download
  is checked against a pinned SHA-256. Singularity, Apptainer and Docker with
  `-u` still run it as the caller. A plain `docker run` on a bind mount needs
  `--user "$(id -u):$(id -g)"`.
- **zarr 3.2 or later is required**
  ([#95](https://github.com/cellgeni/adata-cli/issues/95)). zarr 3.1 cannot
  open a v3 store that newer zarr wrote with a record array, as anndata 0.13
  does for `rank_genes_groups`.
- **An outer join's var and merged categories are in anndata's order**
  ([#93](https://github.com/cellgeni/adata-cli/issues/93)).
  `concat --join outer` keeps the inputs' var order when they all share it
  and sorts the union otherwise, as `anndata.concat` does; it used to be the
  order of first appearance. Merged categories keep the first input's order
  when it already holds every category, and are natsorted otherwise
  (accented letters as natsort orders them, "Müller" after "Muscle"). An
  ordered categorical whose inputs disagree on the order is written
  unordered, with a warning, where it used to keep the first input's order.
- **A quoted value in an `in` list is one label**
  ([#94](https://github.com/cellgeni/adata-cli/issues/94)). `cluster in
  "1,2,3"` used to be split at the commas. A quoted value is now taken as
  written, so write `cluster in 1,2,3` or `cluster in ("1", "2", "3")` for
  three labels.
- **split names a label that is a filename already after itself**
  ([#94](https://github.com/cellgeni/adata-cli/issues/94)). `CD4`, `CD4_1` and
  `CD4+` now give `CD4.h5ad`, `CD4_1.h5ad` and `CD4_2.h5ad`; the label that
  needed sanitising takes the suffix. Missing values, NaN included, claim `NA`
  first, so a literal `NA` label moves to `NA_1` when the column also has
  missing values, and NaN in a float column goes to `NA` rather than `nan`.
- **Removed the `adata.info` and `adata.read` modules**
  ([#94](https://github.com/cellgeni/adata-cli/issues/94)). They only
  re-exported `adata.core.info` and `adata.core.read`. `subset_h5ad` lost its
  unused `quiet` argument, and `indices_from_name_set` now also returns how
  many names matched more than one row.
- **10x export takes feature names from `var["gene_symbols"]` when there is
  one** ([#99](https://github.com/cellgeni/adata-cli/issues/99)). The ids come
  from `var["gene_ids"]`, and the var names stand in for the ids when var is
  laid out as `--var-names gene_ids` leaves it, as the loom export already
  does. A store with both columns used to export its var names as the names.
- **A probe-level (Flex) matrix exports its probe ids as the feature ids**
  ([#99](https://github.com/cellgeni/adata-cli/issues/99)). This holds in 10x
  HDF5, with the gene ids in `features/gene_id`, and in 10x MTX `features.tsv`.
- **10x HDF5 imports read Cell Ranger's XML character references as characters,
  and record which feature datasets they read**
  ([#99](https://github.com/cellgeni/adata-cli/issues/99)). The record is in
  `uns["cellranger"]["feature_keys"]`, so an export writes the datasets back.
  `--var-names gene_ids --make-unique` keeps the ids it had to suffix in
  `var["gene_ids"]`.

### Fixed

- **Datasets held outside the file are refused**
  ([#95](https://github.com/cellgeni/adata-cli/issues/95)). An .h5ad whose
  datasets keep their data in other files (HDF5 external storage or virtual
  datasets) is refused when it is opened or copied, so a crafted file can no
  longer pull other local files into an output.
- **scanpy's marker genes cross backends**
  ([#95](https://github.com/cellgeni/adata-cli/issues/95)). `rank_genes_groups`
  (record arrays in `uns`) failed every conversion and subset between h5ad and
  Zarr, and `convert --compression` of an h5ad holding them crashed the
  process. They are now copied field by field, as anndata writes them, `concat
  --uns-merge same` keeps them (it dropped every text one read from an h5ad),
  and `export dict` writes them as JSON.
- **anndata 0.7 files copy whole**
  ([#95](https://github.com/cellgeni/adata-cli/issues/95)). An h5ad copy nulled
  the references of 0.7 dataframes nested in `raw`, `obsm` or `uns` (anndata
  could not open the output), every copy made an ordered categorical unordered,
  and every command warned that such a file's root attributes were invalid. CI
  now reads stores written by anndata 0.7.8.
- **Elements other writers leave behind**
  ([#95](https://github.com/cellgeni/adata-cli/issues/95)). Variable-length
  numbers and object references were turned into text on their way to Zarr;
  they are now refused there by name, and copied between h5ad files. An
  attribute holding nothing, or a 2-D array of bytes, no longer fails a
  conversion to Zarr, and an untagged empty dataspace is no longer tagged
  `null` (which anndata 0.8 to 0.11 refuse).
- **Zarr v2 keeps its compression**
  ([#95](https://github.com/cellgeni/adata-cli/issues/95)). An uncompressed v2
  array came out Blosc-compressed, and so could a compressed one when zarr's
  deprecated API failed.
- **recast to bool on h5ad**
  ([#95](https://github.com/cellgeni/adata-cli/issues/95)). It failed on every
  float matrix with "no appropriate function for conversion path".
- **float32 exports as written**
  ([#95](https://github.com/cellgeni/adata-cli/issues/95)). `export dataframe`
  printed 0.1 in a float32 column as 0.10000000149011612; it now writes what
  pandas writes.
- **pycisTopic tables open in older anndata**
  ([#95](https://github.com/cellgeni/adata-cli/issues/95)). A model table's
  text with a missing value is a categorical, which anndata 0.8 to 0.10 read,
  not a `nullable-string-array`, which they refuse.
- **Name lists keep every row with a listed name**
  ([#94](https://github.com/cellgeni/adata-cli/issues/94)). `subset
  --obs`/`--var` kept only the first row with each name, so after a `concat`
  without `--index-unique`, a barcode list kept only the first sample's cells.
  It now keeps what anndata's `obs_names.isin(names)` keeps, raw included, and
  says how many names matched more than one row.
- **Quoted labels with commas work in `in` lists**
  ([#94](https://github.com/cellgeni/adata-cli/issues/94)). `cell_type in
  ("CD4-positive, alpha-beta T cell", "B cell")` split the first label at its
  comma, missing the CD4 cells and matching others. A quoted value is now one
  label; bare words are still separated by commas.
- **Queries compare numbers and booleans by value**
  ([#94](https://github.com/cellgeni/adata-cli/issues/94)). Equality compared
  each value's text, so `total_counts != 0` kept the zeros of a float32 column,
  `is_doublet == true` matched nothing, and float32 values of 0.1 missed
  `pct_mt <= 0.1`. Values now compare at the column's dtype, as pandas compares
  them. A missing number equals no value, and `nan` selects it. A value of the
  wrong type is refused.
- **Queries need no spaces around operators**
  ([#94](https://github.com/cellgeni/adata-cli/issues/94)). `n_counts>1000`
  failed with "Unexpected end of query."; it now parses. A lone `=` or `!` says
  which operators there are.
- **obsm and varm arrays of any rank are subset**
  ([#94](https://github.com/cellgeni/adata-cli/issues/94)). An obsm or varm
  array that was not 2-D was copied whole, so anndata could not read the
  output, and with `--inplace` the source became unreadable. They are now
  subset on their first axis. An element subset cannot narrow, such as an
  awkward array, is refused before anything is written.
- **obsm and varm dataframes drop unused categories, as anndata does**
  ([#94](https://github.com/cellgeni/adata-cli/issues/94)). `subset` and
  `split` now narrow their categorical columns as they narrow obs and var. A
  categorical column stored without encoding attributes is now narrowed with
  the rest of its frame instead of being copied whole.
- **split keeps missing labels apart from empty ones**
  ([#94](https://github.com/cellgeni/adata-cli/issues/94)). Rows with no value
  and rows labelled `""` went into one `NA` store. Missing values, NaN
  included, now get their own `NA` store, and the manifest lists their value as
  empty.
- **Output names never share a file**
  ([#94](https://github.com/cellgeni/adata-cli/issues/94)). Names for `split`,
  `convert --split-feature-types` and `--all-samples` could collide: labels
  `A+`, `A` and `A_1` gave `A`, `A_1` and `A_1`, and labels differing only in
  case shared a file on macOS and Windows. The conversion then failed with a
  false "another adata run is writing" message. Each name is now distinct,
  case-insensitively.
- **`concat` reads CSC inputs once, not once per column**
  ([#93](https://github.com/cellgeni/adata-cli/issues/93)).
  Each column of each input was a separate read that decompressed a whole
  chunk: 37 times the inputs' size was read on h5ad and 572 times on Zarr,
  so atlas-sized CSC inputs never finished. Inputs are now read in blocks
  and the columns put together in a scratch file beside the output, which
  the free-space check counts.
- **`concat` takes any number of inputs**
  ([#93](https://github.com/cellgeni/adata-cli/issues/93)).
  Every input was held open, so concat failed with "Too many open files" at
  about 253 h5ad inputs on macOS (1,020 on Linux), and memory grew with the
  number of inputs. Inputs are now opened as they are needed, at most 64 at
  once.
- **Dense matrices keep their compression in `concat`**
  ([#93](https://github.com/cellgeni/adata-cli/issues/93)).
  Dense X, layers and obsm arrays were written uncompressed and unchunked,
  whatever the inputs were: 34 times larger for a matrix of zeros.
- **`concat --merge` keeps varp**
  ([#93](https://github.com/cellgeni/adata-cli/issues/93)).
  varp was always dropped, with a reason that holds only for obsp. It now
  follows `--merge` as varm does, sparse entries compared by value as
  anndata compares them.
- **`--fill-value` no longer makes integer matrices float64 for nothing**
  ([#93](https://github.com/cellgeni/adata-cli/issues/93)).
  An integer X became float64 even on an inner join, where nothing is
  filled. It now widens only when an outer join fills cells with a value
  the dtype cannot hold.
- **Less memory per row in `concat` and `recast --layout csr`**
  ([#93](https://github.com/cellgeni/adata-cli/issues/93)).
  Row pointers and per-row counts were Python lists, about 36 bytes a row
  against 8: 400 MB more at 10M cells.
- **A probe-level (Flex) matrix exports as Cell Ranger writes one**
  ([#99](https://github.com/cellgeni/adata-cli/issues/99)). The export used to
  write gene ids (suffixed ones after `--make-unique`) as `features/id` and
  drop the probe ids. Now:
  - boolean fields such as `filtered_probes` stay boolean, where they were
    written as `'True'`/`'False'` strings that read back as always true;
  - untagged fields, Cell Ranger's tag keys and `filtered_barcodes` are written
    back, from scanpy-made stores too.
- **Naming one column on 10x export keeps var names that are ids**
  ([#99](https://github.com/cellgeni/adata-cli/issues/99)).
  `--gene-names-column` no longer gives a false "no gene ids" refusal on a
  store named by id, and `--gene-ids-column` no longer writes ids as names.
- **float16 counts are written to and read from 10x HDF5 as float32**
  ([#99](https://github.com/cellgeni/adata-cli/issues/99)). scipy has no
  float16 sparse matrix, so anndata could not read such an import.
- **Text outside ASCII is written to 10x HDF5 as Cell Ranger writes it, as XML
  character references, with a warning**
  ([#99](https://github.com/cellgeni/adata-cli/issues/99)). UTF-8 bytes in
  ASCII-typed strings made `scanpy.read_10x_h5` fail.
- **A malformed 10x matrix is refused wherever it is malformed**
  ([#99](https://github.com/cellgeni/adata-cli/issues/99)). Every feature
  array, `filtered_barcodes`, the start, end and order of `indptr`, and each
  entry's feature index are now checked. Only the ids, names, barcodes and the
  length of `indptr` were before.
- **`--genome` with `--feature-type` is refused when that genome has no feature
  of the type** ([#99](https://github.com/cellgeni/adata-cli/issues/99)). It
  used to write an output with no features.
- **CellBender: a `--min-cell-probability` that keeps no droplet is refused**
  ([#99](https://github.com/cellgeni/adata-cli/issues/99)). It crashed an h5ad
  output part-way and wrote a Zarr store of no cells.
- **CellBender: `--from cellbender` refuses a file without latents, and a
  `--raw` that is not a 10x matrix is refused clearly**
  ([#99](https://github.com/cellgeni/adata-cli/issues/99)). A plain 10x file
  used to give a fake "CellBender 0.2" result, and a non-HDF5 `--raw` gave
  h5py's "file signature not found".
- **CellBender 0.2: global arrays stay in `uns["cellbender"]` whatever their
  length** ([#99](https://github.com/cellgeni/adata-cli/issues/99)). The loss
  per epoch went into var whenever it happened to be as long as the features.
- **CellBender: `layers["cellranger"]` is laid out as `X`**
  ([#99](https://github.com/cellgeni/adata-cli/issues/99)). It has the same
  index dtypes, chunks and compression, where it used to get int32 indices and
  the defaults.
- **MTX: matrix folders that are not Cell Ranger 2 genomes are no longer taken
  for genomes** ([#99](https://github.com/cellgeni/adata-cli/issues/99)). A
  run's `filtered/` and `raw/` (STARsolo's `Gene/`, Cell Ranger's `outs/`) and
  Cell Ranger multi's `sample_filtered_feature_bc_matrix/` are refused, and the
  message names the folder to give.
- **MTX export refuses names pandas, R or scanpy would misread**
  ([#99](https://github.com/cellgeni/adata-cli/issues/99)). The checks run
  before the folder exists. Refused are:
  - a field starting with a double quote;
  - an empty id, type or barcode;
  - a barcode containing a comma.
- **Parse: gzipped `all_genes.csv` and `cell_metadata.csv` are read**
  ([#99](https://github.com/cellgeni/adata-cli/issues/99)). A gzipped matrix
  already was.
- **Docs no longer claim more than holds**
  ([#99](https://github.com/cellgeni/adata-cli/issues/99)). The 10x imports
  match scanpy's columns with `--var-names gene_symbols`, and the differences
  are listed. The Parse page no longer claims split-pipe's older `all-well`
  layout.
- **Loom export keeps anndata 0.7 categoricals' labels**
  ([#100](https://github.com/cellgeni/adata-cli/issues/100)).
  A categorical stored as anndata 0.7 wrote it (integer codes pointing at
  `__categories`) was written to the loom as its codes; it is now written
  as its labels, as a current categorical is, and left out of a SCope
  table, which holds numbers only.
- **`--scope` exports from Zarr stores**
  ([#100](https://github.com/cellgeni/adata-cli/issues/100)).
  A SCope loom export from any Zarr store, v2 or v3, failed before writing
  with `object of type 'Array' has no len()`; it now writes the same loom
  as from an h5ad.
- **MuData export reads wide dense matrices in bounded blocks**
  ([#100](https://github.com/cellgeni/adata-cli/issues/100)).
  Dense X, layers and raw were read 16,384 rows at a time however wide,
  so a wide matrix was held whole or nearly; each block now holds at most
  64 MiB.
- **Loom import never drops the main matrix**
  ([#100](https://github.com/cellgeni/adata-cli/issues/100)).
  When X was a layer (`spliced`) and the loom also had a layer named
  `matrix`, the main matrix was not written. Such a loom was written from
  an AnnData, whose X the main matrix holds, so X is now that matrix and
  every layer keeps its name; a loom round trip gives back the same
  matrices. With `--layer spliced` the main matrix is `layers["matrix_1"]`.
- **A float16 loom imports as anndata can read it**
  ([#100](https://github.com/cellgeni/adata-cli/issues/100)).
  A float16 loom matrix, or one exported from a float16 X, became a
  float16 sparse matrix, which anndata cannot read; matrices that go
  sparse are now float32, with a warning, and `--dense` keeps float16.
- **Loom export from a store without X**
  ([#100](https://github.com/cellgeni/adata-cli/issues/100)).
  `--layer` on a store without X failed half way with an HDF5 error; the
  layer is now written and X left out. Without `--layer` such a store is
  refused before anything is written, naming the layers there are. A layer
  named `X` is written from itself, not from X, which goes beside it as
  `X_1`.
- **Loom export warns about every name it leaves out**
  ([#100](https://github.com/cellgeni/adata-cli/issues/100)).
  An obs column named `CellID`, or var columns named `Gene` or `Accession`
  beside the columns those come from, were dropped without a word; they
  are left out with a warning, as the docs say. An obs column and an obsm
  entry both named `ClusterID` no longer fail mid-write: the column is
  kept and the entry left out with a warning.
- **Loom metadata reading is bounded in size**
  ([#100](https://github.com/cellgeni/adata-cli/issues/100)). A SCope loom's
  compressed `MetaData` is decompressed only up to a limit, and a larger one is
  refused as malformed, so a crafted loom cannot exhaust memory.
- **The loom page matches the code**
  ([#100](https://github.com/cellgeni/adata-cli/issues/100)).
  The flag table gives every default, and the page counts four differences
  from `anndata.read_loom`, as the code does.
- **The `py3.13` CI leg runs Python 3.13**
  ([#102](https://github.com/cellgeni/adata-cli/issues/102)). uv took its
  interpreter from `.python-version` before the one on `PATH`, so the leg ran
  the suite on 3.12. Each leg now sets `UV_PYTHON` and checks what it got.
- **The image is pushed only when the release passed**
  ([#102](https://github.com/cellgeni/adata-cli/issues/102)). It was built and
  pushed on any tag, moving `:latest` even when tests failed or the tag named
  the wrong version. It is now built and smoke-tested with the tests, before
  PyPI, and pushed after PyPI has the release. `:latest` moves only to the
  newest final version.
- **A TestPyPI dispatch no longer publishes to PyPI**
  ([#102](https://github.com/cellgeni/adata-cli/issues/102)). Run from a tag,
  it published to both. A PyPI dispatch now has to be run from a tag, and each
  Publish job asks only for the permissions it uses.
- **The benchmark's "vs previous" is the release before**
  ([#102](https://github.com/cellgeni/adata-cli/issues/102)). It compared with
  an arbitrary earlier run (0.17.0 with 0.8.0); it now takes the previous
  version at the same tier, and the page names it.
- **Least privilege in the release workflows**
  ([#102](https://github.com/cellgeni/adata-cli/issues/102)). The benchmark no
  longer runs unpinned packages with a token that can push to main. Actions and
  uv are pinned, and tags reach scripts through `env:`.

## 0.17.4

The first wave of fixes from the October 2026 audit
([#87](https://github.com/cellgeni/adata-cli/issues/87)), on data safety. No
command can now lose your data and still exit 0: every writer stages its
output and checks it first, and a write that fails as the store is closed
fails the command. Text, MTX and dense imports refuse what they cannot read
rather than shift values; `concat` refuses repeated var names and keeps
missing values and column dtypes, as anndata does; `import` and `export` type
values as pandas does. Pillow moves to 13.0.0 for its decoder advisories.

### Changed

- **Dependencies are declared, capped and tested at their floors**
  ([#98](https://github.com/cellgeni/adata-cli/issues/98)).
  numcodecs, which the Zarr v2 compressors import, is declared. h5py,
  numpy and zarr are capped below their next major, and typer below 1.0.
  A CI job installs each direct dependency at its floor, on Python 3.12
  and 3.13, and runs the suite on them. Floors that could not install or
  work were raised: the `pickle` extra now needs pandas 2.2.3 and scipy
  1.15, and the `spatial` extra pyarrow 18.

### Fixed

- **A failed final write no longer replaces your data with an unreadable
  store** ([#89](https://github.com/cellgeni/adata-cli/issues/89)). When the
  last flush to disk failed as a store was closed (a full disk or quota), the
  error was swallowed, the unreadable store was moved into place with exit code
  0, and `--inplace` deleted the source. A Zarr v2 store whose index failed to
  rewrite hid what had just been imported. Both now fail the command and leave
  the source and any existing output as they were.
- **`export`, `import` and `create` write as safely as the other commands**
  ([#89](https://github.com/cellgeni/adata-cli/issues/89)). `export … -o`
  naming the input store truncated it; a failed export or import left a partial
  file or store in place of an existing one, or destroyed elements of the
  source with `--inplace`; `create --force` deleted the old store before
  writing. All three now write beside the destination and move the result in
  only once complete. `import --inplace` therefore copies the store first, and
  needs the time and the room for that copy.
- **An output that is not a store is never replaced**
  ([#89](https://github.com/cellgeni/adata-cli/issues/89)). `subset data.h5ad
  -o results/` deleted the folder and everything in it; so did recast, `create
  --force` and `convert --overwrite`. A folder that is not a Zarr store, or a
  file that is not HDF5, is now refused, and so is an output that is the input
  under a case-only alias or a hard link.
- **An empty selection is refused**
  ([#89](https://github.com/cellgeni/adata-cli/issues/89)). A name list that
  matched nothing (barcodes without their `-1`, say) wrote an empty store, and
  with `--inplace` replaced the source with it.
- **`--chunk` must be at least 1**
  ([#89](https://github.com/cellgeni/adata-cli/issues/89)). A zero or negative
  value wrote an all-zero dense matrix with exit code 0; it is now a usage
  error on every command.
- **`--inplace` with `-o` is refused**
  ([#89](https://github.com/cellgeni/adata-cli/issues/89)). `-o` was silently
  ignored and the source rewritten.
- **`--inplace` keeps symlinks and permissions**
  ([#89](https://github.com/cellgeni/adata-cli/issues/89)). A symlinked store
  had its link replaced by a private copy, leaving the real store unchanged,
  and a `0640` store came back world-readable.
- **Two runs writing one output can no longer mix their data**
  ([#89](https://github.com/cellgeni/adata-cli/issues/89)). Each run now claims
  its output with a lock file (`out.h5ad.adata-lock`); a second run is refused
  while the first writes.
- **A scheduler's SIGTERM cleans up**
  ([#89](https://github.com/cellgeni/adata-cli/issues/89)). A time limit,
  `scancel` or `bkill` left a partial `*.adata-tmp.*` that blocked the next
  run; the run now removes it and exits with code 143. When leftovers do remain
  (after SIGKILL), the refusal names all of them at once.
- **Free space is checked before writing**
  ([#89](https://github.com/cellgeni/adata-cli/issues/89)). A disk that fills
  during an HDF5 write can stop the process inside the HDF5 library, past any
  cleanup. Commands that write a store now refuse to start when the output's
  filesystem has less free space than the estimated output; `--no-space-check`
  skips the check. A replaced output is also synced to disk before the old one
  is deleted.
- **`concat` refuses inputs whose var names repeat**
  ([#92](https://github.com/cellgeni/adata-cli/issues/92)). Two columns with
  one name were merged into one target column: CSR summed them into the second,
  dense kept the last, an outer join lost a variable, and the command exited 0.
  The error names the repeated names; make them unique first, as anndata.concat
  also requires.
- **`concat` reads anndata 0.7 categoricals by label**
  ([#92](https://github.com/cellgeni/adata-cli/issues/92)). They were
  concatenated as their integer codes, so code 0 could mean a different label
  in each input.
- **A text column with missing values opens in anndata 0.8, 0.9 and 0.10**
  ([#92](https://github.com/cellgeni/adata-cli/issues/92)). An outer join wrote
  a text column that an input lacked as a nullable-string-array, which those
  releases cannot read at all. It is now a categorical with the missing rows
  coded -1, as anndata writes it, unless an input already used a
  nullable-string-array.
- **`concat` keeps missing values, and the dtypes of mixed columns**
  ([#92](https://github.com/cellgeni/adata-cli/issues/92)). Missing values in a
  column that is categorical or nullable in one input and plain text in another
  became empty strings. A column plain in one input and nullable in another
  (int64 and Int64, bool and boolean) was dropped; it is now nullable. A
  nullable integer with a nullable boolean is a nullable integer, not text. A
  boolean column an input lacks is nullable-boolean, not float. Integer
  categories stay integers.
- **`concat` stacks sparse obsm entries**
  ([#92](https://github.com/cellgeni/adata-cli/issues/92)). They were dropped.
  An entry stored differently across inputs is refused before writing, as X is.
- **`--uns-merge` merges nested mappings as anndata does**
  ([#92](https://github.com/cellgeni/adata-cli/issues/92)). `first` and `only`
  now decide key by key inside nested mappings, `same` and `unique` no longer
  leave empty mappings behind, and text matches across an h5ad and a Zarr input
  under `--merge`/`--uns-merge same` and `unique`.
- **CSR output stays sorted, and inputs without variables concatenate**
  ([#92](https://github.com/cellgeni/adata-cli/issues/92)). An input whose var
  order differed from the output's left column indices unsorted within rows.
  Inputs with no variables were refused with "Use --join outer" even under
  `--join outer`.
- **Text import refuses an empty field instead of shifting the values after
  it**
  ([#90](https://github.com/cellgeni/adata-cli/issues/90)). pandas writes NaN
  as an
  empty field, and GEO tables often end every line with a tab. Such a file was
  read with every later value of its block one column to the left, and the
  block's last values taken from uninitialised memory, and the command exited
  0.
  It is now refused with the field's line and column, as anndata refuses it.
- **Text import keeps a fraction that ends a block**
  ([#90](https://github.com/cellgeni/adata-cli/issues/90)). When a block's only
  non-integer was its last value, the block was read as integers, so 4.5
  became 4.
- **Text import drops a UTF-8 byte order mark**
  ([#90](https://github.com/cellgeni/adata-cli/issues/90)). It stayed in the
  first name, and before a number it made the first column read as row names.
- **MTX import checks each line's field count**
  ([#90](https://github.com/cellgeni/adata-cli/issues/90)). A line a field
  short
  and a later one a field long were paired up silently, putting values at the
  wrong coordinates. The first wrong line is now refused by number, counted
  past any blank lines in the header. Blank lines among the entries are
  skipped, as scipy skips them; before, one was refused unless a block
  happened to end on it.
- **HDF5 and loom import keep memory bounded whatever the chunking**
  ([#90](https://github.com/cellgeni/adata-cli/issues/90)). A dataset chunked
  one
  gene to a chunk, or with every cell in one chunk, was read whole in one slab.
  It is now read a few chunks at a time and its entries sorted into cells on
  disk. Chunks a little wider than a slab are cut into slabs. The on-disk
  buckets that sort entries (also used by shuffled MTX files and
  `--transpose` text) no longer hold a chunk cache each, which made their
  memory grow with the number of buckets.
- **`import dataframe` typed columns unlike pandas, and held the whole CSV**
  ([#91](https://github.com/cellgeni/adata-cli/issues/91)). A number column
  with a gap was stored as strings, True/False as a categorical of strings, and
  a row with too few fields was taken with NaN in its missing cells. The CSV is
  now read in two streaming passes and typed as `pandas.read_csv` types it, so
  a gap makes a number column float64. A short row, a repeated or missing
  column name, and a `--categorical` name the file does not have are refused
  before the store is touched.
- **CSV labels such as `1_1` were read as numbers**
  ([#91](https://github.com/cellgeni/adata-cli/issues/91)). `1_1`, `1_10` and
  `11_0` became 11, 110 and 110, in `import dataframe` and in the obs `convert`
  writes from Parse, Visium and Xenium tables. A value is now a number only
  when pandas reads it as one. Whole numbers past int64 are uint64 instead of
  rounded floats, and a column of True/False followed by integers is text
  instead of crashing the import.
- **`import array`, `sparse` and `dict` could replace `obs`, `obsm` or `layers`
  with an array** ([#91](https://github.com/cellgeni/adata-cli/issues/91)). The
  command exited 0 and anndata could then not read the store; with `--inplace`,
  that store was the source. An element of the wrong kind for its path is now
  refused before anything is written. Name an entry inside the group, such as
  `obsm/X_pca`.
- **A JSON `null` made a store unreadable to anndata 0.8 to 0.11**
  ([#91](https://github.com/cellgeni/adata-cli/issues/91)). `import dict`, and
  `convert` of a Space Ranger scale factors file that holds one, wrote
  `encoding-type: null`. A key holding null is now left out with a warning, as
  those releases leave out `None`.
- **`import dict` turned mixed arrays into strings value by value**
  ([#91](https://github.com/cellgeni/adata-cli/issues/91)). `[1, null]` became
  `['1', 'None']`, and an integer past 64 bits made the store unreadable. An
  array whose values share a type is now typed, with NaN for a null among
  numbers; any other array is kept as its JSON text. Integers past 64 bits, and
  keys that are empty, hold `/` or are named like Zarr's metadata files, are
  refused.
- **`import array` held the whole `.npy` in memory**
  ([#91](https://github.com/cellgeni/adata-cli/issues/91)). The file is now
  mapped and copied a block of rows at a time.
- **`export array` dropped missing values, could not export text, and held its
  output in memory** ([#91](https://github.com/cellgeni/adata-cli/issues/91)).
  A nullable integer or boolean array with gaps is now float64 with NaN in
  them, and text is written as fixed-width unicode. The output streams to a
  file or to stdout, instead of going through a memory map or a copy of the
  whole array.
- **An export piped into `head` reported an error**
  ([#91](https://github.com/cellgeni/adata-cli/issues/91)). `adata export ... |
  head` now ends quietly with exit code 0. `export dataframe` also checks
  `--columns` before creating its output and ends lines in `\n`, not `\r\n`.
  `--head 0` there and in `export sparse` writes only the header.
- **`export dict` wrote `NaN` and `Infinity`, which are not JSON**
  ([#91](https://github.com/cellgeni/adata-cli/issues/91)). They are now
  written as `null`, with a note that says how many.
- **Pillow 13.0.0, for the image decoder advisories**
  ([#98](https://github.com/cellgeni/adata-cli/issues/98)).
  `adata import image` and the Visium and Xenium tissue images open
  user-supplied files with Pillow. 12.1.0, which the lock and the container
  image pinned, has published heap-overflow and out-of-bounds-write
  advisories in its decoders. The floor is now `pillow>=13.0.0`, and the
  lock also takes pygments 2.20.0 and pytest 9.0.3 (dev) for theirs.

## 0.17.3

Standard Visium spots and Visium HD's 8 and 16 µm bins now bring in Space
Ranger's own clusters, UMAP and PCA, as the segmented cells and Xenium
already did, from today's `analysis/` layout and Space Ranger 1's. `adata
convert` now works on a fresh install, which it did not from 0.7.0 to 0.17.2.

### Added

- **Space Ranger's analysis for spots and bins** ([#85](https://github.com/cellgeni/adata-cli/pull/85)).
  `adata convert outs -o section.h5ad` reads `analysis/` beside the matrix
  when it is there:
  - `obs["graphclust"]`, a categorical;
  - `obsm["X_umap"]` and `obsm["X_pca"]`.

  Space Ranger 1's folder names (`graphclust/`, `2_components/`,
  `10_components/`) are read too. The 2 µm bins have no `analysis/`.
  - Space Ranger leaves bins with no counts out of its analysis (half the
    8 µm bins of 10x's tiny sample) and analyses only the filtered spots
    and bins, so with `--unfiltered` the rest have none. Those rows are
    left empty, with one warning for tables that lack the same rows.
  - A table from another run, with a barcode twice, or with a projection
    that is not all numbers is refused before anything is written.
  - Checked in CI against squidpy and scanpy with pandas reading the
    tables. On 10x's tiny HD sample and SR 1.1 Adult Mouse Brain, the
    values equal pandas' exact parse; the 8 µm import peaks 13 MB higher
    than in 0.17.2.

### Changed

- **Analysis projections are scanned without keeping their values.** The
  scan that types a table's columns kept each column's distinct values for
  categories, up to 65,536 strings a column: some 60 MB for a PCA's ten
  columns, which can never be categories. Xenium and the segmented cells
  gain this too.
- **CellBender's embeddings go through the shared row scatter**
  (`core/scatter.py`) rather than a copy of it; the output is unchanged.

### Fixed

- **`adata convert` works on a fresh install** ([#88](https://github.com/cellgeni/adata-cli/issues/88)).
  typer 0.26 and later carry their own copy of click and no longer install
  it, so the click import that told typed flags from defaults crashed every
  convert on a new install of any release from 0.7.0 to 0.17.2. Where click
  was installed anyway, its enum never matched typer's, and every convert
  was refused for mixing format and matrix flags nobody had typed. Flags are
  now told apart by name, whichever click typer brings. The container image
  installs from the lock, which has click, so it was not affected.
  - A new CI job installs the package from a fresh resolution rather than
    the lock, imports every module on the base dependencies alone, and runs
    `convert` with and without click.

## 0.17.2

Space Ranger 4's segmented cells join Visium HD's bins: `convert --cells`
reads the cell matrix with each cell's centroid, its area and its nucleus's,
and Space Ranger's clusters, UMAP and PCA, reading the cells' GeoJSON
outlines a feature at a time.

### Added

- **Visium HD segmented cells** ([#83](https://github.com/cellgeni/adata-cli/pull/83)).
  `adata convert outs -o cells.h5ad --cells`, or the `segmented_outputs/`
  folder given itself, reads `filtered_feature_cell_matrix.h5` (`raw_` with
  `--unfiltered`) with:
  - `obsm["spatial"]`: each outline's area-weighted centroid in
    full-resolution pixels, as shapely computes it, so scanpy and squidpy
    plot the cells over the images;
  - `obs["cell_area"]` and `obs["nucleus_area"]`, in µm², as Xenium names
    them;
  - `obs["graphclust"]`, `obsm["X_umap"]` and `obsm["X_pca"]` from the
    cells' `analysis/`;
  - the images, scale factors and metadata in `uns["spatial"]`.

  Without `--cells` an HD output is still read as 8 µm bins, and the
  summary says the cells are there. Checked in CI against 10x's scanpy and
  geopandas recipe, and on 10x's SR 4.0.1 tiny sample against shapely.
  - The GeoJSON, one line of a few hundred MB on a full slide, is read a
    feature at a time; about 50 bytes a cell are kept, so that a cell with
    no outline is refused before anything is written. At 50,000 cells the
    import peaks at 190 MB, against 771 MB for the recipe.
- **An `import-visium-cells` benchmark case**, against that recipe.

### Changed

- **Xenium's `analysis/` reading is shared** with the segmented cells,
  which lay theirs out the same way; Xenium's output is unchanged.

## 0.17.1

Visium HD joins standard Visium and Xenium: `convert` reads a Space Ranger
3 or 4 HD output at one bin size, with its bins' positions, images and
scale factors, through a new optional `spatial` extra (pyarrow) for the
Parquet positions.

### Added

- **Visium HD** ([#81](https://github.com/cellgeni/adata-cli/pull/81)).
  `adata convert outs -o bins.h5ad` reads the 8 µm bins, as 10x recommends
  for analysis; `--bin-size 2` or `16` picks another size, and a bin folder
  given directly reads as it is. The layout is standard Visium's: obs
  `in_tissue`, `array_row`, `array_col`; `obsm["spatial"]` in
  full-resolution pixels; the bin folder's images and scale factors in
  `uns["spatial"]`. Checked in CI against scanpy with pandas reading the
  positions, and on 10x's SR 4.0.1 tiny sample at every bin size.
  - The positions are read as a buffered stream, the barcodes and the
    numbers in separate passes. On that sample the 2 µm bins (11.2 million
    positions, 330,035 in the matrix) convert in 3.5 s with a 470 MB peak
    without images, where pandas alone takes about 1 GB to read them.
- **The `spatial` extra**: `pip install 'pyadata-cli[spatial]'` adds
  pyarrow, which only Visium HD needs; the container image has it.

### Changed

- **Images are copied into the store a strip of rows at a time**, rather
  than as a second whole copy: Visium HD's hires image is 6,000 pixels, some
  100 MB. The image itself is still decoded whole, as a PNG can only be.
- **Barcodes are matched as bytes**, a quarter of the memory of numpy's
  unicode, for Visium, Visium HD and Xenium alike.

## 0.17.0

`convert` reads 10x's spatial outputs with their coordinates: a Space
Ranger folder for standard Visium, with its spot positions, tissue images
and scale factors where squidpy puts them, and a Xenium bundle, with its
cell table, centroids and Xenium's own clusters, UMAP and PCA. No new
dependency; Visium HD, whose positions are Parquet only, comes later.

### Added

- **Visium (Space Ranger 1–4)**
  ([#79](https://github.com/cellgeni/adata-cli/pull/79)). `adata convert
  outs -o section.h5ad` gives what `squidpy.read.visium` gives, checked
  against it in CI: obs `in_tissue`, `array_row`, `array_col`;
  `obsm["spatial"]` in full-resolution pixels; `uns["spatial"][library]`
  with the images (uint8, as the PNGs hold them), the scale factors and the
  metadata.
  - New flags `--library-id` and `--no-images`; `--unfiltered` reads
    `raw_feature_bc_matrix.h5`, as it reads Parse's unfiltered matrix.
  - Space Ranger 1's headerless `tissue_positions_list.csv`, decimal
    positions, and 10x's downloads named with their sample are read.
  - Refused before anything is written: a barcode with no position, aggr
    output, Visium HD, and a folder whose matrix is Matrix Market only.
- **Xenium (XOA 1–4)**
  ([#79](https://github.com/cellgeni/adata-cli/pull/79)). `adata convert
  bundle -o cells.h5ad` puts `cells.csv.gz`'s columns in obs and the
  centroids in `obsm["spatial"]` (µm), and Xenium's graph-based clusters,
  UMAP and PCA in `obs["graphclust"]`, `obsm["X_umap"]` and `obsm["X_pca"]`,
  read from `analysis.tar.gz` as Xenium ships it. Checked against 10x's
  scanpy recipe in CI.
  - The cell table is matched to the matrix while it is scanned and
    written straight through, as Xenium writes both in one order; a table
    in another order goes through scratch buckets (`core/scatter.py`), so
    memory stays at a block either way.
- **An `import-xenium` benchmark case**, against 10x's scanpy recipe.

### Fixed

- **A Space Ranger `outs/` folder was refused**
  ([#79](https://github.com/cellgeni/adata-cli/pull/79)) as a Cell Ranger 2
  MTX layout ("pick one with --genome"): its two MEX folders were taken for
  genomes. A Xenium bundle likewise.
- **A CSV saved with a byte order mark**, as Excel saves one, kept the
  mark in its first column's name, so a table looked up by that name was
  refused as lacking it, or a Visium positions file taken for one with no
  header.

## 0.16.2

`export image` writes to stdout without `--output`, as every other export
does, and the documentation is a site with a sidebar and search, guides
and a troubleshooting page.

### Changed

- **The documentation is a Just the Docs site**
  ([#76](https://github.com/cellgeni/adata-cli/pull/76)), laid out as
  cellgeni's pipeline docs: Home, Getting started, six guides (inspect and
  export, subset and split, concatenate, recast, convert formats,
  pipelines and containers), Reference, Troubleshooting, Developers and
  this changelog, at <https://cellgeni.github.io/adata-cli/>.
  - The command reference keeps one section per command; each format
    `convert` reads or writes has a page of its own.
  - Troubleshooting quotes the tool's own error messages, each with its fix.
  - Old URLs (`/COMMANDS.html` and five more) redirect, `#anchor` included.
  - The changelog moved to `docs/changelog.md`, and the README is half
    its length.

### Fixed

- **`export image` without `--output` writes PNG to stdout**
  ([#77](https://github.com/cellgeni/adata-cli/pull/77)). It crashed with
  `'NoneType' object has no attribute 'parent'`, where every other export
  writes to stdout. With `-o`, the format still follows the extension.

## 0.16.1

`subset`, `split` and the MuData export now narrow categorical columns as
anndata's own subsetting does, so their obs and var equal what anndata
gives, and outputs that kept every label of a large categorical are smaller.

### Fixed

- **A subset keeps only the categories its rows use**
  ([#74](https://github.com/cellgeni/adata-cli/pull/74)). anndata drops a
  category no kept row uses, on obs and var (the axis kept whole too), and
  narrows `uns["<col>_colors"]` with it; `subset`, `split` and the MuData
  export kept every category. A peaks subset of a 10x Multiome matrix held
  all 134,905 interval labels for 98,319 peaks, and its `.h5mu` was 84.7 MB
  where it is now 74.2 MB.
  - Colours follow anndata's rule: those of the categories kept, along the
    first axis (RGBA rows too); a list of the wrong length is dropped, a
    single colour becomes a list of one; obs before var.
  - Order and `ordered` are kept. A whole AnnData written to `.h5mu` with
    `--mod` keeps its categories, as nothing is subset.

## 0.16.0

Reads and writes MuData, the container muon, mudata and SCENIC+ keep
multimodal data in: an `.h5mu` (or a MuData Zarr store) converts to one
AnnData per modality, with the joint results on its cells, and an AnnData
converts back to an `.h5mu`, split by feature type. Copies of anndata 0.7's
dataframes, which every copy broke, now come out readable.

### Added

- **`adata convert x.h5mu -o x.h5ad` writes each modality as an AnnData**
  ([#31](https://github.com/cellgeni/adata-cli/issues/31)), to
  `x.<mod>.h5ad`, or the one `--mod` names:
  - the modality as it is stored;
  - the global obs columns, obsm and obsp (a joint clustering, a WNN
    embedding, the joint graph) taken onto its cells through `obsmap`, in
    its order, a block at a time; graphs keep CSR or CSC;
  - a global name the modality already has keeps the modality's own, with
    a warning; a column pulled from a modality (`<mod>:col`) goes back
    only to that modality.

  Without maps, cells are matched by name; a map that does not place each
  cell once is refused before anything is written. A global sparse element
  keeps its index dtypes, compression and duplicate entries. An `.h5mu` is no longer
  taken for an h5ad, nor a MuData Zarr store for a Zarr AnnData. On muon's
  `minipbcite.h5mu`, both modalities equal what mudata reads.
- **`adata convert x.h5ad -o x.h5mu` writes a MuData**
  ([#31](https://github.com/cellgeni/adata-cli/issues/31)). var is split
  by feature type as muon does (Gene Expression → `rna`, Peaks → `atac`,
  Antibody Capture → `prot`), or the whole AnnData is written under
  `--mod`:
  - each modality keeps X, layers, var, varm, varp and raw for its
    features, every matrix read once for all of them; raw's features are
    shared out by raw/var's own feature types, so genes and peaks var was
    filtered of still land in their modality (with `--mod`, raw is kept
    whole);
  - obs, obsm, obsp and uns are written once, globally;
  - the maps, masks and userblock mudata expects are written too.

  mudata reads the result without a warning; a 10x Multiome matrix goes to
  `.h5mu` in two steps.

### Fixed

- **Copies of anndata 0.7's dataframes are readable**
  ([#72](https://github.com/cellgeni/adata-cli/pull/72)). Their categoricals
  point into `__categories` by an HDF5 object reference, which cannot
  leave the file: `subset` wrote an h5ad that anndata could not read, and
  `subset` or `convert` to Zarr stopped with "Object of type Reference is
  not JSON serializable". Every copy now writes them as current
  `categorical` groups, in a dataframe of the current version.

## 0.15.0

Writes SCope looms, so results from pySCENIC, SCENIC+ or pycistopic can go
back to the SCope viewer after editing as AnnData. A SCope loom now
converts to h5ad and back with its regulons, embeddings and clusterings.
`concat` keeps what those imports leave in obsm and varm.

### Added

- **`adata convert ... -o x.loom --scope` writes a SCope loom** ([#61](https://github.com/cellgeni/adata-cli/issues/61)):
  - obsm and varm dataframes (`RegulonsAUC`, `Regulons`,
    `ClusterMarkers_<id>`) become compound attributes;
  - two-column embeddings become `Embeddings_X`/`_Y`, the default also as
    `Embedding`;
  - the clusterings a SCope import recorded, plus those `--clusterings`
    names, become `Clusterings`;
  - `MetaData` describes the embeddings, clusterings, regulon thresholds,
    metrics and annotations. Ids and names recorded on import are kept.

  The rules SCope's server reads by are kept:
  - clustering and cluster ids are 0..n-1 in order;
  - regulon names have no spaces, in both the AUC and the Regulons
    attributes;
  - cluster markers are written only with their metrics, since SCope
    crashes on them otherwise.

  A loom round trip keeps what was edited in between: `ClusterID` comes
  from the first clustering, the thresholds from the `regulon_thresholds`
  table, the marker metrics from the marker tables written. A
  non-categorical clustering, or embeddings, clusterings or a table too
  many for one HDF5 compound attribute, are refused before writing. On the public pySCENIC loom
  (Zenodo 10944066), loom → h5ad → SCope loom gives back the same AUC,
  regulons, embeddings, clusterings and thresholds through the pySCENIC
  tutorial's recipe.

### Fixed

- **`concat` stacks dataframes in obsm and merges varm**
  ([#61](https://github.com/cellgeni/adata-cli/issues/61)). It skipped
  obsm dataframes (a SCope import's `RegulonsAUC`) as "not a dense array",
  and never wrote varm, though `--merge` was meant to cover it, as in
  anndata.
  - obsm dataframes are now stacked as obs is, their columns following
    `--join`.
  - varm is merged as var's columns are, on the output's genes, compared
    and copied a `--chunk` of genes at a time, its chunking and
    compression kept.

  Both match `anndata.concat` for each join and merge strategy.
- **A loom export no longer stops half written when two elements ask for
  one attribute name.** An obs column and an obsm entry of one name (or a
  var column named like an attribute loom writes itself) were both written
  to the same `col_attrs`/`row_attrs` name, and the second write failed.
  The first now keeps the name, and the others are left out with a
  warning, decided before anything is written.

## 0.14.0

Reads pycisTopic's pickles, the only way pycisTopic saves its objects,
without pycisTopic and without running anything from the file. pandas and
scipy, which rebuild the pickle's tables and matrices, come with a new
optional extra: `pip install 'pyadata-cli[pickle]'`. The Docker image
includes the extra.

### Added

- **`adata convert` reads pycisTopic pickles** ([#28](https://github.com/cellgeni/adata-cli/issues/28)),
  for pycisTopic's `CistopicObject` and its `CistopicImputedFeatures`.
  - **CistopicObject:**
    - `fragment_matrix` becomes X, CSR cells x regions with its dtype kept,
      and `binary_matrix` becomes a layer;
    - `cell_data` and `region_data` become obs and var, column dtypes kept
      (categoricals, nullable integers and booleans);
    - the selected model's topics become `obsm["X_topic"]` and
      `varm["topic_region"]`;
    - projections become `obsm["X_<name>"]`;
    - the project, fragment files and the model's tables go into
      `uns["pycistopic"]`.
  - **CistopicImputedFeatures** (imputed accessibility, gene activity)
    becomes its own AnnData, CSR or `--dense`.

  The file is read by an unpickler that resolves only the names such an
  object holds: numpy, scipy.sparse, pandas and a few builtins. Any other
  name is refused, so a pickle that names `os.system` is not run.
  pycisTopic pins pandas 1.5, and its pickles read with pandas 2 and 3, as
  CI checks.

  A public GEO pickle (GSE292438, 5,027 cells x 124,083 regions, 15
  topics; 76 MB gzipped, 328 MB unpacked) converted in 8.8 s at a 842 MB
  peak, the pickle being held whole. Every matrix, column and topic table
  equalled what `pickle.load` gives under pycisTopic's pandas 1.5.

### Fixed

- **Error messages keep their square brackets**
  ([#28](https://github.com/cellgeni/adata-cli/issues/28)). Errors and
  warnings were printed as Rich markup, so a bracketed word that read as a
  tag vanished: the install hint `'pyadata-cli[pickle]'` printed as
  `'pyadata-cli'`.

## 0.13.0

Adds the last of scanpy's core readers to `adata convert`: dense matrices
in delimited text, as `read_csv` and `read_text` read them, and one dataset
of a plain HDF5 file, as `read_hdf` does. Both are streamed, so memory is
set by a block of the file rather than by the matrix, and X is CSR by
default where anndata gives a dense float32 array.

### Added

- **`adata convert` reads text matrices** ([#25](https://github.com/cellgeni/adata-cli/issues/25)):
  `.csv`, `.tsv`, `.tab`, `.txt` and `.data`, gzipped or not.
  - The layout is found as anndata finds it: a header with a corner cell
    (pandas) or one field short (R's `write.table`), column names in the
    last `#` comment line, or no header; row names or none.
    `--delimiter` and `--first-column-names` / `--no-first-column-names`
    override the detection.
  - `--transpose` reads genes as rows, as count tables often store them.
  - Integers stay integers (int32 or int64, exact past 2**53); other
    values are float64.
  - A ragged line, or a value that is not a number, is refused by line and
    column before any output exists.

  A 400 MB CSV of 100,000 cells x 2,000 genes took 14 s at a 159 MB peak.
  `anndata.read_csv` plus `write_h5ad` took 12.6 s at 1.3 GB. A public GEO
  table (GSE75748, 1,018 cells x 19,097 genes, gzipped, genes as rows)
  matched `read_csv(...).T`. It took 7.5 s at 222 MB, against 2.9 s at
  315 MB: small tables are slower read twice.

- **`adata convert` reads one dataset of a plain HDF5 file** ([#25](https://github.com/cellgeni/adata-cli/issues/25)):
  - `--key` names it. Without it, the refusal lists the 2-D numeric
    datasets and the 1-D ones that could name their rows and columns.
  - Names come from `read_hdf`'s `row_names` and `col_names`, or from
    `--obs-names-key` and `--var-names-key`.
  - `--transpose` reads genes as rows.
  - The dataset is read a slab of whole chunks at a time, and keeps its
    dtype, complex included.
  - `.hdf5`, `.he5` and `.hdf` files are recognised by name. A plain `.h5`
    that is not a 10x matrix needs `--from hdf5`, and `convert` now says
    so.

## 0.12.0

Reads SCope looms: what pySCENIC, SCENIC+ and pycistopic write for the
SCope viewer. Their regulons, embeddings, clusterings and metadata, which
`anndata.read_loom` refuses and 0.11 left out, now convert with the rest
of the loom.

### Added

- **`adata convert` reads SCope looms** ([#27](https://github.com/cellgeni/adata-cli/issues/27)):
  - each regulon's AUC per cell and its target genes (or regions) as
    dataframes with the regulons' names as columns, `obsm["RegulonsAUC"]`
    and `varm["Regulons"]`; any other compound attribute, such as VSN's
    cluster markers, becomes a dataframe the same way;
  - the embeddings as `obsm["X_<name>"]` and the clusterings as categorical
    obs columns, named and labelled from the loom's `MetaData`;
  - `MetaData`, plain or compressed, decoded into `uns["scope"]`, with the
    regulon thresholds as a dataframe and each embedding's and clustering's
    SCope id and name.

  Region-based looms (SCENIC+, pycistopic) are named by region. On a public
  pySCENIC loom (Zenodo 10944066: 500 cells, 298 regulons, 5 embeddings)
  this took 0.5 s at a 143 MB peak and matched the pySCENIC tutorial's
  loompy recipe value for value, as CI checks on a fixture. The tables are
  read a block of cells at a time: a 2.8 GB loom of 600,000 cells and 600
  regulons took 6.4 s at a 294 MB peak. Writing a loom still writes a plain
  one; SCope export is [#61](https://github.com/cellgeni/adata-cli/issues/61).

### Fixed

- **R's factors and logicals in looms read as R meant them**
  ([#27](https://github.com/cellgeni/adata-cli/issues/27)). R's writers
  store a factor as an HDF5 enum, which came out as its codes: the
  `CellType` of SCENIC's example loom as 1 to 5. A factor is now a
  categorical of its levels, in R's order, and a logical (FALSE, TRUE, NA)
  a nullable boolean.

## 0.11.1

Reads the looms other tools write, as found converting 29 real looms from
Baysor, R's LoomExperiment and anndata/loompy: all now convert, and match
`anndata.read_loom` where it can read them.

### Fixed

- **A `.loom` holding the matrix alone is read**
  ([#59](https://github.com/cellgeni/adata-cli/pull/59)). Baysor writes some
  looms as `/matrix` with no attribute groups, which were not recognised.
  In a file named `.loom` that is now a loom, its cells and genes numbered;
  a 7,979,604 x 8,729 one converted in 10.5 minutes at a 211 MB peak.

- **Baysor's gene names are used** ([#59](https://github.com/cellgeni/adata-cli/pull/59)).
  Baysor names genes in a `Name` attribute; its looms came out with
  numbered genes.

- **R's LoomExperiment looms read cleanly** ([#59](https://github.com/cellgeni/adata-cli/pull/59)).
  The spec version, stored as a one-element array, showed as `['2.0.1']`,
  and graph vertices stored as floats were truncated without a check; they
  must now be whole numbers. loompy, and so `anndata.read_loom`, refuses
  these files.

## 0.11.0

Adds loom to `adata convert`, both ways. A velocyto, loompy or
kallisto|bustools loom converts a slab of cells at a time, with the
matrices sparse, their dtypes kept, and the graphs and global attributes
that `anndata.read_loom` drops; an AnnData exports to a loom that loompy
validates.

### Added

- **`adata convert` reads looms** ([#26](https://github.com/cellgeni/adata-cli/issues/26)),
  spec 2.0.1 and 3.0.0, as `anndata.read_loom` reads them:
  - X is the `spliced` layer when there is one, with the main matrix kept as
    `layers["matrix"]`; `--layer` picks another;
  - attributes become obs and var columns, or obsm and varm when they have
    several columns; graphs become obsp and varp, and global attributes
    `uns["loom"]`;
  - genes are named by id (`Accession`, or kallisto|bustools' `gene_id`),
    the symbols kept as a column, unless `--var-names gene_symbols`;
    `--obs-names-attr` and `--var-names-attr` name any other attribute;
  - X and the layers are CSR, or dense with `--dense`, and keep their dtype:
    velocyto's integer counts stay integers.

  On a public 10k-cell velocyto loom this took 26 s at a 159 MB peak, where
  `anndata.read_loom` took 29 s and 9.9 GB, and gave the same matrices,
  names and columns. SCope's compound attributes are left out with a
  warning, for #27.

- **`adata convert` writes looms** ([#26](https://github.com/cellgeni/adata-cli/issues/26)):
  spec 3.0.0 as loompy 3 writes it, which loompy's validator accepts. X (or
  `--layer`) is the main matrix, with every layer, obs and var as attributes
  (`CellID`, `Gene`, `Accession`), 2-D obsm and varm, obsp and varp as
  graphs, and uns scalars as global attributes. A loom's matrices are dense:
  the summary gives their size before compression and warns above 10 GB.

## 0.10.0

Adds Parse Biosciences split-pipe output to `adata convert`, read in two
streaming passes like the MTX folders of 0.8.0. Features are now named by
gene id by default, for every format: ids are unique where symbols repeat,
so a gene-level matrix no longer needs `--make-unique` (a probe-level Flex
matrix still does).

### Added

- **`adata convert` reads Parse Biosciences split-pipe output**
  ([#30](https://github.com/cellgeni/adata-cli/issues/30)). A run folder, a
  sample folder or a `DGE_filtered`/`DGE_unfiltered` folder is recognised
  whatever its name:
  - `count_matrix.mtx` (cells x genes) becomes X through the streaming MTX
    reader; integer counts stay integers;
  - `cell_metadata.csv` becomes obs, indexed by `bc_wells`, each column
    typed as pandas reads it and stored as anndata writes it;
  - `all_genes.csv` becomes var, with `gene_symbols` and `genome`;
  - `--sample NAME` reads one sample, `--all-samples` writes one output per
    sample, and `--unfiltered` reads every barcode;
  - `--genome G` keeps G's genes and the cells split-pipe called as G.

  Checked against Parse's own scanpy recipe in CI, and on a real split-pipe
  v1.6.1 run: X, obs and var all match, for 29,588 cells and for the
  431,061 barcodes of the unfiltered folder, at a peak of about 200 MB.

- **A streaming CSV table reader** ([#55](https://github.com/cellgeni/adata-cli/pull/55)),
  `formats/table.py`: two passes over the file, columns typed as
  `pd.read_csv` types them, the `obs` dataframe written a block of rows at
  a time. It reads Parse's cell metadata, and is there for #25's delimited
  tables.

### Changed

- **Features are named by gene id by default**
  ([#54](https://github.com/cellgeni/adata-cli/pull/54)). This changes what
  `adata convert` writes from 10x HDF5, MTX folders, CellBender and Parse:
  var names are the gene ids, and the symbols are in `var["gene_symbols"]`,
  the layout `scanpy.read_10x_mtx(var_names="gene_ids")` gives. Symbols
  repeat (Cell Ranger's GRCh38-2020-A reference repeats 10), so naming by
  them needed `--make-unique`. `--var-names gene_symbols` gives the old
  names, as scanpy and CellBender's loaders give them. A probe-level (Flex)
  matrix still repeats gene ids, and still warns.

### Fixed

- **Categories are ordered as anndata orders them**
  ([#55](https://github.com/cellgeni/adata-cli/pull/55)). anndata sorts the
  categories it makes from strings naturally (`A2` before `A10`); `convert`
  sorted them plainly, so a categorical var column holding numbers in its
  values came out in a different order from scanpy's.

## 0.9.0

Adds CellBender's `remove-background` output to `adata convert`. The
denoised counts become X, and CellBender's latent variables are kept under
the names its own loaders use, so notebooks written against those keep
working. `--raw` adds the Cell Ranger counts CellBender started from.

### Added

- **`adata convert` reads CellBender `remove-background` output**
  ([#29](https://github.com/cellgeni/adata-cli/issues/29)). An `output.h5`
  or `output_filtered.h5` from CellBender 0.2, 0.3 or 0.4 is recognised by
  its latents, whatever it is called:
  - per-droplet latents (`cell_probability`, `cell_size`,
    `background_fraction`, `droplet_efficiency`; `latent_*` in 0.2) become
    obs columns, NaN for droplets CellBender did not analyse, with
    `obs["cellbender_analyzed"]` marking the ones it did;
  - the embedding becomes `obsm["gene_expression_encoding"]`
    (`latent_gene_encoding` in 0.2), the ambient profile
    `var["ambient_expression"]`, and the analysed features
    `var["cellbender_analyzed"]`;
  - everything else (fitted constants, learning curve, settings) goes to
    `uns["cellbender"]`.

  The 10x HDF5 flags apply. `--from 10x-h5` still reads such a file as a
  plain 10x matrix. Checked against real CellBender 0.2.2 and 0.3.2 output,
  full and filtered, and CellBender's own `load_anndata_from_input_and_output`:
  X, both layers, every latent at its barcode, var and `uns` all match
  ([#52](https://github.com/cellgeni/adata-cli/pull/52)).

- **`--min-cell-probability P`** ([#29](https://github.com/cellgeni/adata-cli/issues/29))
  keeps the droplets CellBender gives a cell probability of at least `P`,
  in file order. At 0.5 it picks the same cells as CellBender's own
  `output_filtered.h5`.

- **`--raw raw_feature_bc_matrix.h5`** ([#29](https://github.com/cellgeni/adata-cli/issues/29))
  adds the Cell Ranger counts of the same barcodes as `layers["cellranger"]`,
  and the denoised counts as `layers["cellbender"]`, as CellBender's loader
  does. A filtered file lists cells by count rather than in the raw file's
  order, so its raw counts go through the on-disk bucket sort the MTX
  import uses, now shared in `core/csr_build.py`
  ([#51](https://github.com/cellgeni/adata-cli/pull/51)).

### Changed

- **An output extension picks a format that can be written**
  ([#51](https://github.com/cellgeni/adata-cli/pull/51)). `.h5` stays a 10x
  HDF5 matrix, and `--to cellbender` is refused, since CellBender files can
  be read but not written.

## 0.8.0

Adds 10x Genomics and STARsolo Matrix Market folders to `adata convert`, in
both directions, velocyto's included. They are read in two streaming passes,
so a folder's size is not a limit. `import sparse` and `export sparse` move
onto the same reader and writer, which changes what `import sparse` writes
and fixes a symmetric file being read as half its matrix.

### Added

- **`adata convert` reads 10x and STARsolo MTX folders**
  ([#24](https://github.com/cellgeni/adata-cli/issues/24)). A folder
  holding `matrix.mtx`, `barcodes.tsv` and `features.tsv` (or Cell Ranger
  2's `genes.tsv`), each plain or gzipped, is recognised whatever its name:
  - Cell Ranger 3 and later;
  - Cell Ranger 2, with one subfolder per genome, picked with `--genome`;
  - STARsolo `Gene/`, `GeneFull/` and the like;
  - STARsolo `Velocyto/raw/`, whose `spliced`, `unspliced` and `ambiguous`
    matrices become layers of those names, with X a copy of `spliced`;
  - any of these with every file under one GEO-style prefix
    (`GSM123_matrix.mtx.gz`).

  The result matches `scanpy.read_10x_mtx(gex_only=False)` column for
  column, checked against scanpy in CI, except that integer counts stay
  integers. The 10x HDF5 flags apply (`--genome`, `--var-names`,
  `--make-unique`, `--feature-type`, `--split-feature-types`), as does
  `--compression`. The first pass checks the whole folder before any output
  exists; the second writes X, straight through when entries are in barcode
  order, as Cell Ranger and STARsolo write them, and through on-disk buckets
  when they are not. On 50 million entries this took the time scanpy did, at
  under a fifth of its peak memory, and the peak did not grow with the input.

- **`adata convert --to 10x-mtx` writes a Cell Ranger 3 folder**
  ([#24](https://github.com/cellgeni/adata-cli/issues/24)): gzipped (or not,
  with `--compression none`), three feature columns, entries in barcode
  order, from X or the matrix `--layer` names. Feature ids and types come
  from var as for the 10x HDF5 export. A folder imported by `convert`
  exports with Cell Ranger's `%metadata_json` intact.

- **A benchmark case for MTX import** ([#49](https://github.com/cellgeni/adata-cli/pull/49)), against scanpy's
  `read_10x_mtx`.

### Changed

- **`import sparse` keeps integer values as integers**
  ([#24](https://github.com/cellgeni/adata-cli/issues/24)). An `integer`
  Matrix Market file becomes int32, or int64 when a value needs it; a `real`
  one becomes float64; a `pattern` one becomes int32 ones. All three were
  float32, which cannot hold counts above 2^24 exactly. `adata recast
  --dtype float32` narrows on request. Duplicate entries are now summed, as
  scipy does, and reported. The data is gzipped in an h5ad, and a parent
  group made on the way (`layers`) is a proper dict.

- **`import sparse` and `export sparse` stream** ([#48](https://github.com/cellgeni/adata-cli/pull/48)), and read or
  write gzipped files (`.mtx.gz`). Import makes two passes and checks the whole file
  before the store is touched; it used to build a Python object per entry.
  Export reads `indices` and `data` once per block, where it read both once
  per row, and writes floats with the digits to read back exactly and whole
  numbers as integers.

### Fixed

- **A `symmetric` Matrix Market file was read as half its matrix**
  ([#48](https://github.com/cellgeni/adata-cli/pull/48)). It
  stores one triangle and means both, and `import sparse` read it as
  `general`. `symmetric`, `skew-symmetric`, `hermitian`, `complex` and dense
  `array` files are now refused by name.

- **`import sparse` overflowed `indptr` past 2^31 entries** ([#48](https://github.com/cellgeni/adata-cli/pull/48)); it
  widens to int64 when needed.

- **`recast --layout` spent time in proportion to the matrix on every
  block** of a streaming transpose ([#47](https://github.com/cellgeni/adata-cli/pull/47)): pass 1 counted over every output row per
  block, and pass 2 compared each block against every bucket. Both now cost
  what the block costs.

## 0.7.1

Fixes ways that `subset`, `recast`, `split` and `concat` could lose or
corrupt data while reporting success. The worst was that `subset` emptied a
Zarr store given as both its input and its output. All four commands now
write beside their output and rename it into place only once it is complete,
as `convert` already did. Also: `concat` no longer upgrades Zarr v2 inputs to
v3, and two help examples that did not run now do.

### Fixed

- **`subset x.zarr -o x.zarr` emptied the store**
  ([#35](https://github.com/cellgeni/adata-cli/issues/35)). The output was
  opened for writing, which clears a Zarr store, before the selection was
  read from the source. An output that names the input is now refused; use
  `--inplace`. The selection is now resolved before the output exists, so a
  query that fails no longer leaves an empty store behind, or truncates an
  existing one.

- **`--inplace` deleted the source before moving the new store in**
  ([#35](https://github.com/cellgeni/adata-cli/issues/35)). This affected
  `subset` and `recast`: an interrupt between the two steps lost the data.
  The source is now renamed aside and deleted only once its replacement is
  in place.

- **A failure part way through could leave a partial store that read as a
  finished one** ([#35](https://github.com/cellgeni/adata-cli/issues/35)).
  This affected `subset`, `recast`, `split` and `concat`. Each now writes to
  a temporary path beside its output (`out.adata-tmp.zarr`) and moves it into
  place only on success. A failure leaves an existing output as it was.
  `split` moves all its outputs together, writes its manifest last, and
  refuses an output that would land on its input.

  The helper that does this, shared with `convert`, has three fixes of its
  own:
  - It no longer deletes a leftover `*.adata-old.*` backup, which after an
    interrupted run may be the only copy of the data; it now refuses to start.
  - It puts back the outputs already replaced if a rename fails part way.
  - It keeps a Zarr store named without the `.zarr` suffix as Zarr.

- **`concat` wrote Zarr v3 whatever its inputs' version**
  ([#36](https://github.com/cellgeni/adata-cli/issues/36)), contrary to the
  documentation. It now follows the version its Zarr inputs share, and writes
  v3 when they differ. h5ad inputs do not count. `--zarr-format` still
  overrides it.

- **`subset` and `concat` now check `--zarr-format` themselves**
  ([#37](https://github.com/cellgeni/adata-cli/issues/37)), as every other
  command does, and say that it must be 2 or 3. Contributed by
  @iamcipherdev.

- **Six `--help` examples still said `h5ad`, and two of them did not run**
  ([#38](https://github.com/cellgeni/adata-cli/issues/38)). A new test checks
  every help example against the real commands and options. Contributed by
  @iamcipherdev.

## 0.7.0

Adds format conversion. `adata convert` now changes a store's format --
between h5ad and Zarr v2/v3, and to and from 10x Genomics HDF5 matrices --
and the matrix command that used to be `convert` is `recast`; its old
spelling keeps working, with a warning, until 1.0.0. Also fixes four ways a
store could fail or bloat on its way between backends, one of which left
`recast --layout` outputs three times the size they should be.

### Added

- **`adata convert` changes a store's format**
  ([#20](https://github.com/cellgeni/adata-cli/issues/20),
  [#22](https://github.com/cellgeni/adata-cli/issues/22)). This release
  converts between h5ad and Zarr v2/v3 in any direction; the output's
  extension picks the format. Every element is copied as it is, streamed,
  keeping chunking and, where the target can express it, compression;
  `--compression` chooses instead. A Zarr output keeps the source's version
  unless `--zarr-format` says otherwise.

  Everything is checked before anything is written, and the output is
  written beside its destination and moved into place only once complete,
  so a failed conversion leaves nothing behind. An existing output is
  refused unless `--overwrite` is given. A flag that does not apply to the
  conversion asked for is refused rather than ignored.

  Formats are registered in `adata.conversion`, each with the converters
  that read and write it; MTX folders, loom and others follow as separate
  issues under #20.

- **`convert` reads and writes 10x Genomics HDF5 matrices**
  ([#23](https://github.com/cellgeni/adata-cli/issues/23)): Cell Ranger's
  `*_feature_bc_matrix.h5`, v2 and v3+, and the same layout from Space
  Ranger, Xenium and CellBender. Reading gives what
  `scanpy.read_10x_h5(gex_only=False)` gives, column for column -- checked
  against scanpy itself in CI -- except that `X` keeps the integer counts
  and the run's metadata is kept in `uns["cellranger"]`. `--feature-type`
  keeps one type, `--split-feature-types` writes one output per type from a
  single pass over the matrix, `--genome` picks a genome, and `--var-names`
  and `--make-unique` do what scanpy's options of the same name do.

  Writing produces the Cell Ranger 3+ layout from X, `raw/X` or any layer
  (`--layer`), for CellBender, SoupX, DropletUtils and Seurat: gzip and
  fixed-width strings, which PyTables -- and so CellBender -- needs. A file
  imported by `convert` exports with its metadata intact, and the round
  trip reproduces Cell Ranger's file dataset for dataset.

### Changed

- **The matrix command `convert` is now `recast`**
  ([#21](https://github.com/cellgeni/adata-cli/issues/21)). It changes a
  matrix's dtype, layout or density exactly as `convert` did in 0.6; the
  name `convert` now means format conversion. The hint `concat` prints for
  mismatched encodings names `recast`.

### Deprecated

- **`convert` with `recast`'s flags.** Given any of `--dtype`,
  `--indices-dtype`, `--layout`, `--all` or `--inplace`, `convert` still
  runs `recast` as before, with a warning. **This is removed in 1.0.0**,
  with the `h5ad` command name and the `info` alias.

### Fixed

- **`recast --layout` left its h5ad output up to three times too large.**
  The streaming transpose kept its intermediate buckets in the output and
  deleted them when done, but HDF5 never returns a deleted dataset's space
  to the file. On a 20,000 x 2,000 matrix at 5% the output was 55 MB where
  the in-memory transpose wrote 17 MB. The buckets now go in a separate
  file beside the output, removed afterwards; Zarr outputs were unaffected.

- **Writing an h5ad with a `None` in it to Zarr failed.** anndata stores
  `None` as a null, which on HDF5 is an empty dataspace with no value to
  read, and copying one raised `TypeError: float() argument must be a string
  or a real number, not 'Empty'`. Any `None` in `uns` was enough, so
  `subset in.h5ad -o out.zarr` failed on such stores, and so did `split`,
  `import` and `recast` writing Zarr from them. Nulls are now written in the
  target's own spelling: an empty dataspace on HDF5, a 0-d bool on Zarr, as
  anndata does. The 0-d bool that a Zarr store uses for a missing `raw` now
  becomes an empty dataspace in an h5ad too, rather than a stray `False`.

- **Zarr written to h5ad came out uncompressed.** Zarr codecs have no HDF5
  equivalent, so they were dropped and nothing replaced them; a compressed
  Zarr store became an h5ad several times its size. A compressed array now
  becomes a gzip-compressed dataset (level 4, h5py's default). Strings and
  arrays that were not compressed are left as they were.

- **An empty array chunked larger than itself could not be written to
  h5ad.** Zarr allows a chunk bigger than its array and h5py does not, so a
  zero-length array copied from Zarr failed, and so did `recast --dtype` or
  `--layout` on an all-zero sparse matrix from a compressed h5ad. A
  zero-length dataset now lets HDF5 choose its own chunks.

## 0.6.1

Makes the outputs of `subset`, `split` and `concat` the size anndata writes
(they were about twice that), and makes `split` read each matrix once rather
than once per group. In 0.6.0 a hand-written anndata loop split the ci-tier
benchmark 7x faster than `split` did; `split` is now the faster of the two.

### Fixed

- **`subset`, `split` and `concat` wrote sparse matrices about twice as large
  as they needed to be.** Every sparse output widened `indices` and `indptr`
  to int64, whatever the source used, and was written without the source's
  compression, so with an lzf input the `data` and `indices` came out
  uncompressed. Outputs now keep the source's index dtypes and storage
  settings. `concat` widens only when the combined matrix could not
  be addressed otherwise. `convert` already did this; the code next to it
  did not.

- **`split` read the whole matrix once per group.** It ran a separate subset
  for each group. When groups were interleaved through the file, as samples
  usually are, each subset read nearly all of X, so a split into k groups
  read and decompressed X k times: 56.7 s against 7.8 s for a hand-written
  anndata loop in the 0.6.0 benchmark. `split` now reads each matrix once
  and shares every block out among all the outputs. It holds up to a quarter
  of the file-descriptor limit open at once, and makes one pass per batch
  beyond that. `subset` shares the same writer, which now gathers rows in
  one vectorised step instead of a Python loop over rows, and skips blocks
  that hold none of the selected rows. A new guard in
  `tests/test_performance.py` checks that split's reads of X do not grow
  with the number of groups.

  Dataframe columns are no longer read through an h5py fancy index, which
  cost 0.38 s per column per group on 50,000 cells. They are now read as
  contiguous blocks and selected in memory. With both changes, the ci-tier
  benchmark on a laptop splits in 1.6 s against anndata's 2.3 s.

## 0.6.0

Adds `adata convert`, and fixes four quadratic paths that made `concat` and
`split` appear to hang on real data. Three of the four were found by a new
suite of complexity guards, which now run on every pull request; the first
was reported from a pipeline that had to kill twelve tasks after 98 minutes.

### Added

- **`adata convert` changes a matrix's dtype, layout or density on disk**
  ([#13](https://github.com/cellgeni/adata-cli/issues/13)). Counts stored as
  float64 halve with `--dtype float32`; `--indices-dtype int32` halves the
  index arrays of a matrix small enough to address that way; `--layout
  csr|csc` transposes between the sparse encodings; `--layout dense|sparse`
  changes the density. Works on `X`, any layer, `raw/X` or any 2-D array by
  path, and on all of them at once with `--all`.

  A cast that would not round-trip is refused before anything is written --
  every value is cast and cast back, because whether float64 counts survive
  float32 depends on the counts, not on the dtypes. So is a densification
  that would inflate the store beyond four times its size. `--force`
  overrides either, and both messages say what they measured.

  Transposing streams by default, holding one bucket of nonzeros rather than
  the matrix, so it works on files too large to load; `--in-memory` is
  faster when the matrix fits. Buckets are balanced by nonzero count rather
  than by coordinate range, because a single-cell matrix is skewed -- a few
  genes carry most of the counts -- and equal-width bounds put most of one
  in a single bucket.

  `--indices-dtype` is checked against both what `indices` must address and
  what `indptr` must reach, which differ: a narrow matrix with more than
  2^31 nonzeros needs int64 offsets over int32 coordinates. Both are
  preserved from the source when not specified.

- **`concat` now names the command to run** when inputs disagree about a
  matrix encoding. The check itself is not new, but nothing tested it and it
  could not suggest a fix, because there was none.

- **Complexity guards in the test suite** (`tests/test_performance.py`).
  Cost regressions now fail at merge time. They count operations rather than
  seconds -- h5py and zarr reads, Zarr store traffic, Python allocation and
  executed lines -- and assert that successive increments grow no faster than
  linearly, so nothing here can fail because a CI runner was busy. See
  [docs/TESTING.md](reference/testing.md#performance). Every subcommand is covered:
  `ls`, `view`, `create`, all five `export` and all five `import` variants,
  `split` on both axes, and the `concat` options nothing else reached.
  Two claims are now enforced rather than described -- `view` and `ls` read
  **zero** data elements at any store size, and streaming stays far below the
  input curve at a fixed `--chunk`.

- **A comparative benchmark** (`benchmarks/`), run on every tag against
  anndata and against scanpy where scanpy has a real equivalent. Reports peak
  RSS, wall time and output size; publishes to
  [docs/BENCHMARKS.md](reference/benchmarks.md) and the release notes. Report-only
  -- it never fails a build. Fifteen cases, covering every command with a real
  baseline, including `h5ls -r` for `ls` and the rows where adata-cli is the
  slower of the two.

- **`--merge drop` and `--uns-merge drop` are accepted.** `drop` was already
  the documented default behaviour but was rejected as a value, so a config
  could not state it explicitly.

### Fixed

- **`concat --merge` never finished on a real store.** Aligning a var column
  onto the target index re-read the whole column from disk once per target
  variable, so the cost was quadratic: at 36,601 variables a merge that should
  take a fraction of a second ran for hours at 100% CPU with the output file
  never growing past its header. Reported against 0.5.1 (REQ-71798), where 12
  of 13 pipeline tasks had to be killed after 98 minutes. The column is now
  read once per input, and `--merge first` / `--merge only`, which decide on
  presence alone, read no column values at all.

- **`concat` was quadratic in the number of categories** in an obs column.
  Category merging probed a list rather than a dict: 2,096,128 string
  comparisons to union 1,024 categories, and around 5e9 for a 100k-category
  column. Found by the new guards.

- **`split --by` was quadratic**, O(n_rows x n_groups). `group_indices` grouped
  rows with `np.nonzero(values == label)` inside a loop over distinct labels,
  rescanning each chunk once per label: at 4,096 rows, 16,384 elements scanned
  for 4 groups and 1,048,576 for 256. A million cells split by a thousand
  samples is ~10^9 comparisons. One `np.unique` pass per chunk makes it flat
  in the group count. Found by the new guards; order of first appearance,
  which names the output files, is unchanged.

- **`concat` built a Python object per row** for nullable and string obs
  columns, then walked the list twice more. Filling a typed buffer by slice
  removes three full passes over every such column.

- **Copying variable-length strings ignored its own read budget.** The width
  of a vlen element was assumed to be 64 bytes, because h5py reports the
  itemsize of a pointer, so the step was the same 524,288 elements whatever
  the data held: 2 GiB per read at 4 KiB elements against a stated 32 MiB
  budget, and for any array shorter than that step, the whole array in one
  go. Copying 200,000 strings of 4 KiB peaked at 827 MB. The width is now
  sampled from the first 256 elements. Reported by an automated review on
  PR #14 and confirmed by measurement; `uns` can hold arbitrary text, so this
  was not a width the layer could assume.

- **Peak RSS in the benchmark was floored by the runner's own memory on Linux.**
  A forked child inherits its parent's resident pages and `execve` folds that
  into the `maxrss` the kernel reports, so every contender would have measured
  at least what `benchmarks/run.py` used to build the fixtures — around
  200 MB — and the tables would have read "everything costs about the same".
  Commands are now forked from a small shim: with a 330 MB parent, a no-op
  child goes from 326 MB to 8 MB. Caught by `test_benchmark_harness.py`, which
  exists for exactly this. The published figures were measured on macOS, which
  resets the high-water mark at exec, and are unchanged.

## 0.5.1

Makes the container image usable from Nextflow, and stops `copy_dataset`
reading one row at a time from row-chunked stores.

### Fixed

- **Copying a row-chunked store was dominated by read latency.** The read step
  was the source's chunk height verbatim, so a store chunked `(1, n_cols)` was
  copied one row per read. On a network filesystem (Lustre, NFS) each read is a
  round-trip, so a million-row copy spent nearly all of its time waiting. Reads
  are now sized to a 32 MiB budget, rounded down to a whole number of source
  chunks. A `(1_000_000, 30_000)` float32 store chunked `(1, 30_000)` goes from
  1 row per read to 279.
- Read sizing no longer trusts `itemsize` for variable-length strings. h5py
  reports 8 there because the value is a pointer, which overestimated the row
  count by an order of magnitude and broke the memory bound.

### Container

- **The image could not be used from a Nextflow process.** Nextflow requires
  `/bin/bash` to be the container entrypoint, so `ENTRYPOINT ["adata"]` made
  every Docker- and Podman-backed task fail with `No such command
  '/bin/bash'`. Apptainer was unaffected, as `singularity exec` ignores the
  entrypoint.
- **Task metrics were silently lost.** `procps` is absent from the base image,
  so Nextflow could not run `ps` to collect them. The required tool set
  (`bash`, `ps`, `awk`, `date`, `grep`, `sed`, `tail`, `tee`) is now installed
  and asserted at build time.
- `PYTHONNOUSERSITE` is set, so a bind-mounted `$HOME` under Apptainer can no
  longer shadow the image's virtualenv with the user's `~/.local` packages.
- `XDG_CACHE_HOME` points at `/tmp`, so the image tolerates being run under an
  arbitrary UID with no writable `$HOME`.
- Added a `.dockerignore`. Local builds were copying the host's `.venv`,
  `.git` and `.pytest_cache` into the image.

### Changed

- **The image no longer sets an entrypoint, so the command must be named
  explicitly:** `docker run IMAGE adata view file.h5ad`, where `docker run
  IMAGE view file.h5ad` previously worked.

## 0.5.0

Renamed from `h5ad` to `adata-cli`, restored compatibility with current
AnnData files, and added four commands.

### Renamed

- Distribution `pyadata-cli` on PyPI (the short name was already taken by
  an unrelated project), import package `adata`, command `adata`.
- `info` is now `view`.
- The `h5ad` command and the `info` subcommand remain as aliases that warn and
  then run normally. **Both are removed in 1.0.0.**

### Fixed

- **The CLI could not read any file written by anndata >= 0.11.** Since pandas'
  `future.infer_string` became the default, anndata writes `obs/_index` as a
  `nullable-string-array` group rather than a dataset, and `axis_len` required
  a dataset — so `info`, `export dataframe` and `subset` all failed outright.
- **HDF5 -> Zarr conversion failed on any store with string columns**, i.e. all
  of them: an h5py variable-length string dataset reports `dtype == object`,
  which Zarr rejects. All four backend pairings now convert.
- **`subset` silently dropped `raw/`.** It is now carried over and matched
  against its own var axis. Unrecognised top-level keys are copied with a
  warning rather than dropped.
- **`subset` corrupted group-valued columns**, copying them whole while
  narrowing everything else. This was invisible before, because files
  containing such columns could not be read at all.
- Categoricals no longer degrade to plain strings on a CSV round-trip.
- `None` round-trips via anndata's `null` encoding instead of an invented
  `_is_none` marker attribute.
- `column-order` is honoured on export; previously columns came out in
  whatever order the backend enumerated (alphabetical on HDF5).
- Type detection dispatches on `encoding-type` before falling back to
  structure. A group merely *containing* a member named `obs_names` is no
  longer misreported as a dataframe.
- `subset` prefers the declared `_index` over the `obs_names`/`var_names`
  convention, which had been backwards.
- A Zarr v2 store is no longer silently upgraded to v3.
- Chunk shapes are clamped on the axis-column path, which could raise from
  h5py when subsetting below a column's chunk size.

### Added

- `adata ls` — tree listing for any HDF5 or Zarr store, with no AnnData
  assumptions, so `.loom` and plain `.h5` work. `--long`, `--depth`, and `-1`
  for bare paths that pipe into other tools.
- `adata create` — write a new, empty store for `import` to fill in.
- `adata split --by <column>` — one store per distinct value, with a CSV
  manifest. (#2)
- `adata concat` — concatenate along obs with `--join inner|outer`,
  `--label`/`--keys`/`--index-unique` and merge strategies for var and uns.
  Verified to agree with `anndata.concat`.
- `adata subset --obs-query` / `--var-query` — a small predicate language
  (`==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in`, `and`, `or`, `not`,
  parentheses) evaluated while streaming. No new dependency.
- `adata import image`, and `import` at any path rather than only `obs`/`var`.
- `--categorical` / `--no-auto-categorical` on `import dataframe`.
- `export dataframe` from any dataframe path, not only `obs`/`var`. (#4)
- `export array` can write to stdout. (#4)
- `adata --version`.
- `--zarr-format` on the commands that create stores.

### Changed

- Results go to stdout and status to stderr throughout. `view --tree`
  previously wrote its tree to stderr and only the header to stdout. (#4)
- Everything written is tagged with its `encoding-type` and
  `encoding-version`; text is always variable-length UTF-8, as the spec
  requires, rather than fixed-width bytes.
- Sparse subsetting streams in blocks instead of loading `data`/`indices`/
  `indptr` whole.
- The Docker image ships `duckdb` in place of `csvkit`.
- CI runs the whole suite on Python 3.12 and 3.13 rather than naming test
  files individually — which is why `test_storage_root_attrs.py` had never
  run.

## 0.3.2 and earlier

See the git history. These releases were published to Quay only.
