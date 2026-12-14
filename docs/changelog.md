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

Samples can be named and given metadata without a round trip through CSV,
the new `set-index` command makes a column the index, and compression runs
on several cores. With 4 or 8 workers, gzip conversions ran 1.8 to 3.1
times as fast on a cluster's Lustre and on node-local disk, with the same
output.

**Needs attention:**

- Commands now use up to eight worker threads, never more than the job's
  CPUs, and their queued work may hold up to 128 MiB more. `--threads 1`
  runs as 0.17 did.
- A plain HDF5 input's dataset is now named with `--dataset-key`, since
  `--key` names a sample. `--key` without `--index-unique` or `--label`
  still selects the dataset, with a warning, until 1.0.0.

### Added

- **`convert` names each sample's cells**
  ([#168](https://github.com/cellgeni/adata-cli/issues/168)). `--key s1
  --index-unique _` appends `_s1` to every cell name, `--label sample` adds
  a column holding `s1`, and `--keep-obs-names barcode` keeps the original
  names. `concat` of samples named this way gives what `concat --keys
  --index-unique --label` gives of the raw ones.
- **`import dataframe --merge` attaches a CSV's columns by key**
  ([#169](https://github.com/cellgeni/adata-cli/issues/169)). Key columns
  (`-i`, comma separated) match the frame's index or its columns (`--on`);
  `--how left`, the default, keeps every row; `--how inner`, on the root
  `obs` or `var`, keeps only matched rows, through the whole store. A
  clashing column needs `--suffix` or `--replace`.
- **`set-index` makes a column the index**
  ([#177](https://github.com/cellgeni/adata-cli/pull/177)). `adata
  set-index data.h5ad var gene_symbols -o named.h5ad` keeps the old names
  as a column (`--keep-old`) or drops them (`--drop-old`). Missing names
  are refused, and duplicates unless `--make-unique` is given; dataframes
  in `obsm` and `varm` are renamed to match.
- **`--threads` gives a command compute workers**
  ([#173](https://github.com/cellgeni/adata-cli/pull/173)). `subset`,
  `split`, `concat`, `recast`, `convert`, and `import` and `export` of
  `dataframe` and `sparse` take `--threads N` or `ADATA_THREADS`. The
  default is up to eight, never more than the CPUs the job may use
  (`LSB_DJOB_NUMPROC`, `SLURM_CPUS_PER_TASK`).
- **gzip HDF5 outputs are compressed on several cores**
  ([#174](https://github.com/cellgeni/adata-cli/pull/174)), byte for byte
  as HDF5 writes them, in `subset`, `split`, `concat`, `recast`, `convert`
  and `import sparse`. `concat` of gzip stores ran 1.7 to 2.1 times as fast
  with 4 or 8 workers.
- **Matrix Market exports are formatted and gzipped on several cores**
  ([#179](https://github.com/cellgeni/adata-cli/pull/179)), for `export
  sparse` and `convert --to 10x-mtx`: 1.2 to 1.7 times as fast with 4 or 8
  workers. Every gzip reader reads the output as one stream.

### Changed

- **A plain HDF5 input's dataset is named with `--dataset-key`**
  ([#168](https://github.com/cellgeni/adata-cli/issues/168)), since `--key`
  now names a sample. `--key` without `--dataset-key`, `--index-unique` or
  `--label` still selects the dataset, with a deprecation warning, until
  1.0.0.
- **`concat` and `recast` read a sparse matrix at least 32 MiB at a time**
  ([#184](https://github.com/cellgeni/adata-cli/pull/184)), as `subset`
  does. Speed was unchanged on the stores measured.

### Fixed

- **A Matrix Market import reports the first line with a problem**
  ([#179](https://github.com/cellgeni/adata-cli/pull/179)). An error near
  the top of a file could be reported as a short line far below it.

## 0.17.15

Six fixes to `export dataframe`, `import dataframe`, `subset` and `split`,
found while 0.18 was reviewed and measured.

### Fixed

- **`export dataframe -o out.csv.gz` writes gzipped CSV**
  ([#194](https://github.com/cellgeni/adata-cli/pull/194)). It wrote plain
  CSV under the gzip name.
- **`export dataframe` refuses a column that is not one value a row**
  ([#194](https://github.com/cellgeni/adata-cli/pull/194)). A short column
  cut the CSV short, with exit 0, and a 2-D one was flattened. The export
  is now refused before the output exists, naming the column.
- **A categorical with millions of categories is read in memory set by
  `--chunk`** ([#196](https://github.com/cellgeni/adata-cli/pull/196)).
  Exporting 2 million unique labels took up to 628 MB and now takes under
  200 MB. `subset` and the 10x, MTX, loom and SCope exports read
  categoricals the same way.
- **`import dataframe` reads a `.tsv` as tab-separated**
  ([#194](https://github.com/cellgeni/adata-cli/pull/194)). It read it as
  CSV. A header holding only tabs or only commas decides; otherwise `.tsv`
  and `.tab` mean tabs.
- **`subset` keeps a one-colour `uns["<column>_colors"]` in a Zarr store**
  ([#194](https://github.com/cellgeni/adata-cli/pull/194)). It failed with
  "chunks has 0 dimensions but shape has 1 dimensions".
- **A sparse `subset` or `split` block no longer peaks at up to four times
  its size** ([#194](https://github.com/cellgeni/adata-cli/pull/194)). The
  peak is now the block plus a few MiB, in the same time.

## 0.17.14

The last wave of fixes from the December 2026 audit
([#149](https://github.com/cellgeni/adata-cli/issues/149)), on CI and
packaging; `adata` itself does not change. The container image is built
for linux/arm64 as well as linux/amd64, and every test now runs in CI.

**Needs attention:**

- The image on Quay is now an index of two platforms with attestations.
  Current Docker, Podman, Apptainer and SingularityCE pull by platform; an
  old Singularity may not.
- A build from the sdist uses uv_build 0.9.30 to 0.13, where it used 0.8.

### Added

- **The container image is published for linux/arm64 as well as
  linux/amd64, with an SBOM and provenance**
  ([#147](https://github.com/cellgeni/adata-cli/issues/147)). Docker pulls
  the one for your machine (Graviton, Ampere, Apple silicon). A release
  copies to Quay exactly the image that was built and run on both
  platforms, with its Debian packages pinned.

### Changed

- **The package claims only what is tested**
  ([#147](https://github.com/cellgeni/adata-cli/issues/147)). The wheel no
  longer ships `py.typed`, and its classifiers name Linux, macOS and
  Python 3.14 in place of "OS Independent".
- **CI runs every test somewhere, and fails when one skips unexpectedly**
  ([#146](https://github.com/cellgeni/adata-cli/issues/146)). The unit
  suite also runs on Python 3.14, the filesystem tests on macOS, and
  coverage reaches Codecov again.

### Fixed

- **Building the package no longer fetches an old build backend**
  ([#147](https://github.com/cellgeni/adata-cli/issues/147)). Each uv
  builds it with its own backend, inside the lock.
- **The developers' page covers what AGENTS.md does**
  ([#147](https://github.com/cellgeni/adata-cli/issues/147)), and a test
  keeps the two in step.

## 0.17.13

The third wave of fixes from the December 2026 audit
([#149](https://github.com/cellgeni/adata-cli/issues/149)), on streaming:
memory and time now follow the block size where they did not. Long text
values, converters writing Zarr, MuData conversions, the transpose, `split` into
many groups and numeric `in` lists all cost less.

**Needs attention:**

- A file whose text or headers claim more than set limits is refused.
  Files that anndata, loompy and Cell Ranger write are well inside them.
- Text in an h5ad written from a compressed Zarr store is now gzipped, and
  `--compression` applies to HDF5 text.
- Beside a Zarr output, the transpose's scratch is now an uncompressed file
  (`out.zarr.adata-scratch-*.h5`) rather than a group inside the store. Zarr
  outputs still get no free-space check.

### Changed

- **Inputs that claim more than they hold are refused before anything is
  written** ([#143](https://github.com/cellgeni/adata-cli/issues/143)). A
  crafted 90 KB 10x file made `convert` take 491 MB. Feature names,
  fixed-width text, Matrix Market lines and sizes now have limits far above
  what real files hold, and Cell Ranger's `%metadata_json` is kept up to
  64 KiB.

### Fixed

- **Text is read at the cost of its values, not of its longest one**
  ([#143](https://github.com/cellgeni/adata-cli/issues/143)). One value of
  100,000 characters made `export dataframe --chunk 2000` take 802 MB; it
  now takes 13 MB, as do `subset`, `split` and `concat`. A trailing NUL in
  Zarr text is kept, as anndata reads it.
- **Converters write each chunk of a Zarr output once**
  ([#144](https://github.com/cellgeni/adata-cli/issues/144)). `import
  dataframe` of 400,000 rows into Zarr v3 encoded the index 17 times over.
  Every format's obs index, imported tables, MuData arrays and `--dense` X
  are now written a chunk at a time (a text matrix's dense X in 8 MiB
  chunks).
- **A MuData conversion reads sparse matrices in blocks of 32 MiB**
  ([#144](https://github.com/cellgeni/adata-cli/issues/144)). A multiome X
  of 10,000 ATAC entries a cell was read 1.3 GB at once.
- **Text copied from Zarr to h5ad is compressed, as anndata compresses it**
  ([#144](https://github.com/cellgeni/adata-cli/issues/144)). Such stores
  came out 32 to 44% larger than anndata's, and `--compression` left HDF5
  text uncompressed.
- **The streaming transpose no longer slows with the square of its
  nonzeros** ([#145](https://github.com/cellgeni/adata-cli/issues/145)). 20
  million nonzeros take 1.2 to 1.5 s at any block size, where small blocks
  took 27 s. Imports that sort entries (MTX, loom, CellBender, MuData)
  share the fix.
- **`split` into many groups no longer holds every cell for each group**
  ([#145](https://github.com/cellgeni/adata-cli/issues/145)). Splitting
  300,000 cells into 120 groups by var added 743 MB; it now adds 50 to
  110 MB.
- **A numeric `in` list is matched in one pass**
  ([#145](https://github.com/cellgeni/adata-cli/issues/145)). 10,000 values
  over 2 million rows took 3.2 s and now take 0.01 s.

## 0.17.12

The second wave of fixes from the December 2026 audit
([#149](https://github.com/cellgeni/adata-cli/issues/149)), on fidelity.
`concat` pads an outer join as `anndata.concat` does, and converted stores
read as Cell Ranger, scanpy and anndata expect. Long queries, names files
from Excel and non-ASCII labels now work.

**Needs attention:**

- `concat --join outer` pads dense matrices with NaN where it padded 0.
  `--fill-value 0` keeps the old fill.
- `concat --merge same` and `unique` compare var columns by dtype as well as
  by value, on an inner join too.
- Stores that `split` and `convert` name after labels keep non-ASCII
  letters.
- The MTX export refuses a double quote anywhere in a feature's id, name or
  type.

### Changed

- **`concat --join outer` pads dense matrices with NaN, as anndata does**
  ([#141](https://github.com/cellgeni/adata-cli/issues/141)). A gene an
  input never measured read as measured at zero. An integer matrix becomes
  float64 when cells are filled; sparse matrices still leave them out.
- **The container image moves to typer 0.29, rich 15 and numpy 2.5**
  ([#159](https://github.com/cellgeni/adata-cli/pull/159)). typer 0.29
  no longer installs click and adds about 0.1 s to a command's start;
  pip has installed it since 2026-11-09.

### Fixed

- **`concat` merges var columns as anndata does**
  ([#141](https://github.com/cellgeni/adata-cli/issues/141)):
  - Under an outer join, `--merge first` no longer drops a column every
    input had; each input's columns are padded to the output's genes first
    (varm and varp not yet).
  - `same` and `unique` compare dtypes too, so float32 no longer equals
    float64, nor a categorical plain text.
  - A text column keeps its kind of missing value: `str` stays `str`, and
    `str` meeting `string` gives `string`.
- **Queries, names files and labels that used to fail**
  ([#141](https://github.com/cellgeni/adata-cli/issues/141)):
  - A query of about 1,000 `or` terms no longer exceeds Python's recursion
    depth. Parentheses nested over 100 deep are refused.
  - A names file saved by Excel or Notepad keeps its first name, and
    the warning names the names that match nothing.
  - `split` keeps letters of every script (`Zürich.h5ad`, not `Zrich.h5ad`)
    and cuts labels to 200 bytes; so do `convert --split-feature-types` and
    `--all-samples`.
  - Labels that differ only in case, or in how a letter is composed, get
    their own stores.
  - `concat --label ''`, as an unset `$SAMPLE` gives, is refused rather
    than writing no column, as are names a column cannot have.
- **Converted stores read as Cell Ranger, scanpy and anndata expect**
  ([#142](https://github.com/cellgeni/adata-cli/issues/142)):
  - A float16 dataset, or loom graph weights, become float32, with a
    warning, so anndata can read the sparse X. `--dense` keeps float16 and
    now takes an empty dataset.
  - `--make-unique` no longer changes the feature names a 10x, MTX or loom
    export writes. The originals are kept in `var["gene_symbols"]` when a
    name changed.
  - Flex and targeted runs keep `features/target_sets` through a round
    trip, in `uns["cellranger"]["target_sets"]`.
  - Quoted names in an MTX folder, as R's `write.table` writes them, are
    unquoted; a quote left open is refused.
  - The MTX export refuses names that would need quoting, since readers
    disagree on quotes
    ([scverse/scanpy#4329](https://github.com/scverse/scanpy/pull/4329)).
  - A loom graph whose `a`, `b` and `w` differ in length is refused before
    anything is written.
  - The MTX export docs give the order entries are written in.

## 0.17.11

The first wave of fixes from the December 2026 audit
([#149](https://github.com/cellgeni/adata-cli/issues/149)), on safety.
Untrusted input is checked more closely, `import` checks everything before
it copies a store, interrupted and concurrent runs clean up after
themselves, and a reader that stops early no longer fails a command.

**Needs attention:**

- `split` refuses a `--min-size` that skips every group, where it exited 0
  having written no store.
- `import` refuses a name at an AnnData store's top level that is not part
  of its layout, and suggests `uns/`.
- `import image` reads only PNG, JPEG and TIFF, as the docs said.

### Fixed

- **`import` checks its target and its input before it copies the store**
  ([#137](https://github.com/cellgeni/adata-cli/issues/137),
  [#140](https://github.com/cellgeni/adata-cli/issues/140)):
  - `import dataframe`, `dict` and `image` refused a bad target or input
    only after copying the whole store. Every subcommand now checks first.
  - An array imported into `obs`, `var` or `raw/var` is listed in
    `column-order`, so anndata shows it, and is measured against the right
    axis.
  - A column named as the frame's index, `_index` or `__categories` is
    refused; `obs/_index` replaced the obs names.
  - A scalar or 1-D array where a path needs two dimensions is refused,
    naming the shape, where it failed or wrote what anndata cannot read.
  - A top-level name outside the layout is refused (`variance_explained`
    was taken for `var`), as are `mod`, `obsmap` and `varmap` outside a
    MuData store.
  - A named pipe as the source is refused at once, where `import` waited for
    ever. `Copied in.h5ad → out.h5ad` prints only once the import succeeded.
  - Zarr links are copied as zarr reads them: one outside any element stays
    a link, and one to a folder is refused. A link to `/` copied the disk.
- **Interrupted and concurrent runs clean up after themselves**
  ([#135](https://github.com/cellgeni/adata-cli/issues/135),
  [#138](https://github.com/cellgeni/adata-cli/issues/138)):
  - When one of several outputs fails to move into place, every output is
    put back, and the error reported is the one that failed the run.
  - Two runs can no longer both take over a dead run's lock and write the
    same output.
  - Scratch is named after its output (`out.h5ad.adata-scratch-*.h5`), so
    the next run names a killed run's scratch with its other leftovers.
  - Xenium's `analysis.tar.gz` is unpacked only while writing, and removed
    after.
- **Free-space checks cover what they missed**
  ([#135](https://github.com/cellgeni/adata-cli/issues/135),
  [#138](https://github.com/cellgeni/adata-cli/issues/138)):
  - `recast` to CSC counts nonzeros and refuses before writing its scratch,
    where a 0.8 MB matrix wrote 11 MB. `--no-space-check` skips the count.
  - `subset` and `split` scale each element by the axes it is aligned to,
    so the check no longer passes on a disk far too small.
  - Folder sources (Space Ranger, Xenium, MTX, Parse) are checked, and a
    Zarr store kept as links (datalad, git-annex, DVC) by the files linked.
- **`convert` checks every input before it reads one**
  ([#135](https://github.com/cellgeni/adata-cli/issues/135)):
  - An output that is any of the inputs is refused. `-o` naming
    CellBender's `--raw` file replaced it, with exit 0.
  - A pipe as a source, or an external link to one, is refused rather than
    hanging the run.
  - An output inside a Zarr input, directly or through a link, is refused.
- **Untrusted files are refused before they can do harm**
  ([#135](https://github.com/cellgeni/adata-cli/issues/135),
  [#136](https://github.com/cellgeni/adata-cli/issues/136),
  [#137](https://github.com/cellgeni/adata-cli/issues/137)):
  - HDF5 references that escaped 0.17.5's checks are caught, and a crafted
    file can no longer make the check take gigabytes, in `ls` and `view` too.
  - A Zarr source whose metadata hides a codec that runs code is refused by
    `import`, naming the array.
  - Images are read only as the formats the docs name: PNG, JPEG and TIFF
    for `import image`, PNG for Visium's tissue images.
  - A crafted pycisTopic pickle is refused rather than crashing `convert`,
    and cannot make the reader take memory out of proportion to its size.
  - Detecting a large text table reads 64 KiB at most. A header starting
    with "B" made it read 1.87 GB as a pickle.
- **pycisTopic pickles convert more faithfully**
  ([#136](https://github.com/cellgeni/adata-cli/issues/136)):
  - Column labels holding `/`, or empty, are renamed with a warning, where
    `/var` wrote an h5ad anndata could not open. Such a fragments sample is
    refused.
  - Names must be text or numbers, and only text, numbers and flat lists of
    them are written as text.
  - Integers held as `object` keep their values past int64 (`2**63` became
    `-2**63`), as uint64 or, with a warning, floats.
  - A pickle saved by pandas 3, which keeps text in Arrow arrays, converts
    without pyarrow.
- **Output reads right in terminals, logs and pipes**
  ([#137](https://github.com/cellgeni/adata-cli/issues/137),
  [#91](https://github.com/cellgeni/adata-cli/issues/91)):
  - Control characters in names print as escapes such as `\x1b`, and `ls
    -1` keeps such a name on one line.
  - A reader that stops early (`| head`) ends any command quietly, exit 0.
    If stderr's reader goes, the exit code says whether the output was
    written.
  - A run with stdout closed (`>&-`) works, where `export … -o` failed and
    threw away its file.
  - Python's warnings print as one `Warning:` line on stderr.
- **Only a reviewed release tag on `main` publishes, one release at a
  time** ([#139](https://github.com/cellgeni/adata-cli/issues/139)). The
  release notes show paragraphs as paragraphs, Latest moves only to the
  newest release, and `SECURITY.md` says how to report a vulnerability
  privately.

## 0.17.10

numcodecs 0.16.6 or later is now required, so every environment `adata`
installs, and its container image, carries numcodecs' own fix for 0.17.9's
security issue.

### Fixed

- **numcodecs 0.16.6 or later is required**
  ([#134](https://github.com/cellgeni/adata-cli/issues/134)). Its releases
  from then on decode the `pickle` codec only if
  `NUMCODECS_ALLOW_UNSAFE_PICKLE_DECODE` is set
  ([GHSA-jqc8-qjfv-5m6r](https://github.com/zarr-developers/numcodecs/security/advisories/GHSA-jqc8-qjfv-5m6r)),
  and the image ships 0.17.1. The floor skips 0.17.0, and adata's own
  refusal from 0.17.9 holds either way.

## 0.17.9

A security fix: upgrade if you open Zarr stores that someone else wrote. A
Zarr v2 store can name numcodecs' `pickle` codec, which runs whatever code
the store's author put in it. Every release that reads Zarr ran that code,
and `subset` to Zarr carried the codec into its output.

### Fixed

- **A Zarr store naming the `pickle` codec, or any codec adata does not
  decode, is refused** ([#132](https://github.com/cellgeni/adata-cli/pull/132)).
  It is refused when opened or copied, before any chunk is read, naming
  the array and the codec; so are `json2` and `msgpack2`. The
  [Zarr specification](https://cellgeni.github.io/adata-cli/reference/spec-zarr/#codecs-read)
  lists the codecs read, and
  [troubleshooting](https://cellgeni.github.io/adata-cli/troubleshooting/)
  what to do with a store that is refused.

## 0.17.8

Faster on a cluster's shared filesystem: sparse matrices are read in larger
blocks, and `adata` no longer asks numpy for huge pages. A new page,
Performance on cluster storage, sets out what Lustre, node-local `/tmp` and
NFS cost.

### Added

- **Performance on cluster storage**
  ([#130](https://github.com/cellgeni/adata-cli/pull/130)). A reference page
  on what each command costs on Lustre, `/tmp` and NFS, where its time goes,
  and what `--chunk` does. The probe that measured it, for LSF clusters, is
  in `benchmarks/lustre/`.

### Changed

- **A sparse matrix is read at least 32 MiB at a time**
  ([#129](https://github.com/cellgeni/adata-cli/pull/129)), in `subset`,
  `split` and the 10x, Visium, Xenium and CellBender conversions. On
  Lustre, `subset --obs` of half of a 4.3M × 480 store took 1.5 to 2.1
  minutes, against 6.4 to 6.9, at the same peak memory. `concat` and
  `recast` followed in 0.18.0.

### Fixed

- **`adata` no longer asks numpy for huge pages**
  ([#129](https://github.com/cellgeni/adata-cli/pull/129)). On a node with
  fragmented memory, a 2 GB write had written nothing after 55 minutes; it
  takes 11 seconds without them. A `NUMPY_MADVISE_HUGEPAGE` you set is kept.

## 0.17.7

`import dataframe` keeps numeric-looking labels such as leiden clusters as
categoricals, and `convert` selects and splits feature types on any 10x
input. Every tag now gets its GitHub release.

### Changed

- **`--feature-type` and `--split-feature-types` take a 10x input with no
  feature types as gene expression**
  ([#127](https://github.com/cellgeni/adata-cli/issues/127)). Cell Ranger 2
  `.h5` files and MTX folders with no type column were refused:
  - `--feature-type "Gene Expression"` now keeps every feature, with a
    warning, and any other type is refused.
  - `--split-feature-types` writes one `OUT.Gene_Expression` output.
  - A `genes.tsv` with a type column still refuses them, as its types are
    not read; name it `features.tsv` to have them count.
- **Every tag gets a GitHub release**
  ([#114](https://github.com/cellgeni/adata-cli/pull/114)), with its
  changelog section as the notes and the benchmark summary appended. 0.12.0
  to 0.17.6 have been backfilled.

### Fixed

- **`--categorical` keeps numeric-looking labels**
  ([#124](https://github.com/cellgeni/adata-cli/issues/124)). Leiden
  clusters `0`, `1`, `10` stayed int64. A column named in `--categorical`
  is now a categorical of its text, so `007` keeps its zeros; one with more
  than 65,536 distinct values is written as strings.

## 0.17.6

The last wave of fixes from the October 2026 audit
([#87](https://github.com/cellgeni/adata-cli/issues/87)), on streaming.
anndata 0.13's sharded Zarr v3 stores now stream at the cost the block
size implies, `recast` and `split` hold their memory, and logs and pipes get
plain lines.

**Needs attention:**

- h5py 3.16 or later is required, and its Linux wheels need glibc 2.28.

### Changed

- **h5py 3.16.0 or later is required**
  ([#96](https://github.com/cellgeni/adata-cli/issues/96)). h5py 3.15 kept
  memory for good on every dataset read and write, so long streaming runs
  grew with their number of blocks.

### Fixed

- **Sharded and chunked stores stream at the cost `--chunk` implies**
  ([#97](https://github.com/cellgeni/adata-cli/issues/97)):
  - `subset`, `split`, `concat`, `recast` and `convert` write each Zarr v3
    shard once. `split` wrote 121 times the bytes it meant to.
  - Outputs keep a sharded source's shards and inner chunks. HDF5 outputs
    let HDF5 choose their chunks, and `--zarr-format 2` takes the shard as
    the chunk.
  - Dense matrices are read in the source's whole chunks, rather than
    decoded again for every block.
  - Sparse `subset` and `split` blocks follow `--chunk`, where they were
    4,096 rows or columns whatever it said.
  - `split` memory no longer grows with its groups: 143 MB at 512 groups,
    where it took 581 MB. Past 128 groups, matrices are read once per 128.
- **`recast` holds memory to `--chunk`, and refuses what it would corrupt**
  ([#96](https://github.com/cellgeni/adata-cli/issues/96)):
  - `--dtype` checks a dense matrix a block at a time, not whole.
  - Densifying a CSC matrix, or writing a dense one as CSC, holds `--chunk`
    rows. It took 8 GB a block at 2M cells.
  - The streaming transpose reads about a chunk at a time on skewed
    matrices.
  - A sparse matrix made from a dense one, by `recast --layout` or the 10x
    export, no longer gets hundreds of thousands of tiny chunks.
  - `--force` no longer skips the index range check, which let `indptr`
    wrap negative with exit 0. A dense matrix made sparse is checked too.
  - float16 is refused for a sparse matrix, which anndata cannot read; use
    `--dtype float32` or `--layout dense`.
  - Zeros a lossy cast makes are dropped, not stored.
  - Matrices nested two or more groups deep, such as
    `uns/neighbors/connectivities`, are converted rather than copied.
- **pycisTopic pickles and Xenium bundles convert more safely**
  ([#101](https://github.com/cellgeni/adata-cli/issues/101)):
  - Each array a pickle rebuilds is checked before numpy, scipy or pandas
    uses it, and dates and times are no longer read. Pickles are still
    trusted input.
  - Pickles that pandas 1.5 writes with missing values in a nullable text
    column read.
  - Imputed matrices convert whatever their width, where 500,000 regions
    took about 50 GB, and `--dense` is honoured for gene activity.
  - A Xenium bundle with only `analysis.tar.gz` converts into a folder
    that does not exist yet.
- **`export image` keeps 16-bit images**
  ([#101](https://github.com/cellgeni/adata-cli/issues/101)). Values from
  255 up were clipped, silently. One 16-bit channel is now written as a
  16-bit PNG or TIFF, other values out of range are refused, and the new
  `--scale` stretches them onto 0–255.
- **Output and help read right in terminals, logs and scripts**
  ([#103](https://github.com/cellgeni/adata-cli/issues/103)):
  - Names with square brackets, such as `pct_counts[mt]`, print as the
    store spells them, and a name holding `[/x]` no longer stops a command.
  - `view FILE ENTRY` on a missing entry exits 1 with its error on stderr,
    where it printed to stdout and exited 0.
  - Off a terminal, stderr holds plain lines with no colour codes, and an
    error is one line.
  - `convert --help` names the extras `pyadata-cli[spatial]` and
    `pyadata-cli[pickle]`, and which formats are only read.
  - `--to` lists only the formats `convert` writes, and `--inplace` says
    the source is replaced by a store written beside it.
  - `adata.cli.main(argv)` runs `argv`, not the process's command line.
  - The command reference has every option, and troubleshooting lists what
    is held whole in memory.

## 0.17.5

The second wave of fixes from the October 2026 audit
([#87](https://github.com/cellgeni/adata-cli/issues/87)), on fidelity. What
anndata and scanpy write survives every copy, `subset` and `split` keep
exactly the rows named, `concat` takes any number of inputs, and the
converters round-trip or refuse clearly.

**Needs attention:**

- zarr 3.2 or later is required.
- The container image runs as an unprivileged user, so a `docker run` that
  writes to a mounted folder needs `--user "$(id -u):$(id -g)"`.

### Changed

- **The container image runs as an unprivileged user**
  ([#102](https://github.com/cellgeni/adata-cli/issues/102)), uid 10001,
  with its base pinned by digest and duckdb's download checked against a
  pinned SHA-256. Singularity, Apptainer and `docker run -u` still run it as
  the caller.
- **zarr 3.2 or later is required**
  ([#95](https://github.com/cellgeni/adata-cli/issues/95)). zarr 3.1 cannot
  open a v3 store that newer zarr wrote with a record array, as anndata 0.13
  writes `rank_genes_groups`.
- **An outer join's var and merged categories are in anndata's order**
  ([#93](https://github.com/cellgeni/adata-cli/issues/93)). `concat --join
  outer` keeps a var order every input shares and sorts the union otherwise;
  merged categories are natsorted unless the first input holds them all.
  Ordered categoricals whose inputs disagree are written unordered, with a
  warning.
- **A quoted value in an `in` list is one label**
  ([#94](https://github.com/cellgeni/adata-cli/issues/94)). `cluster in
  "1,2,3"` was split at the commas; write `cluster in 1,2,3` or `cluster in
  ("1", "2", "3")` for three labels.
- **`split` names a label that is already a valid filename after itself**
  ([#94](https://github.com/cellgeni/adata-cli/issues/94)). `CD4`, `CD4_1`
  and `CD4+` give `CD4.h5ad`, `CD4_1.h5ad` and `CD4_2.h5ad`. Missing values,
  NaN included, claim `NA` first, so a literal `NA` label may become
  `NA_1`.
- **Removed the `adata.info` and `adata.read` modules**
  ([#94](https://github.com/cellgeni/adata-cli/issues/94)), which only
  re-exported `adata.core.info` and `adata.core.read`; `subset_h5ad` lost
  its unused `quiet` argument.
- **10x exports and imports follow Cell Ranger**
  ([#99](https://github.com/cellgeni/adata-cli/issues/99)):
  - Export takes feature names from `var["gene_symbols"]` when there is one,
    and ids from `var["gene_ids"]`.
  - A probe-level (Flex) matrix exports its probe ids as the feature ids,
    in 10x HDF5 (gene ids in `features/gene_id`) and MTX.
  - Import reads Cell Ranger's XML character references as characters, and
    records the feature datasets it read for export.
  - `--var-names gene_ids --make-unique` keeps the original ids in
    `var["gene_ids"]`.

### Fixed

- **What anndata and scanpy write survives every copy**
  ([#95](https://github.com/cellgeni/adata-cli/issues/95)):
  - An h5ad whose datasets keep their data in other files is refused, so a
    crafted file cannot pull local files into an output.
  - scanpy's `rank_genes_groups` crosses between h5ad and Zarr, survives
    `convert --compression` and `concat --uns-merge same`, and exports as
    JSON.
  - anndata 0.7 files copy whole: nested dataframes stay readable and
    ordered categoricals stay ordered.
  - Variable-length numbers and object references are refused by name on
    the way to Zarr, and copied between h5ad files.
  - An empty attribute or a 2-D bytes array converts to Zarr, and an empty
    dataspace is no longer tagged `null`.
  - Zarr v2 keeps its compression, where an uncompressed array came out
    Blosc-compressed.
  - `recast` to bool works on an h5ad's float matrices.
  - `export dataframe` writes a float32 0.1 as `0.1`, as pandas does.
  - pycisTopic tables with missing text open in anndata 0.8 to 0.10.
- **`subset` and `split` keep exactly the rows named, and subset every
  element** ([#94](https://github.com/cellgeni/adata-cli/issues/94)):
  - A names list keeps every row with a listed name, as anndata's `isin`
    does, and says how many matched several rows. After `concat`, it kept
    only the first sample's cells.
  - Quoted labels with commas, such as `"CD4-positive, alpha-beta T cell"`,
    work in `in` lists.
  - Queries compare numbers and booleans at the column's dtype:
    `is_doublet == true` matched nothing. `nan` selects missing numbers; a
    value of the wrong type is refused.
  - Queries need no spaces around operators (`n_counts>1000`).
  - obsm and varm arrays of any rank are subset; one that cannot be, such as
    an awkward array, is refused.
  - obsm and varm dataframes drop unused categories, as anndata does.
  - `split` puts missing labels in their own `NA` store, apart from empty
    ones.
  - Output names of `split`, `convert --split-feature-types` and
    `--all-samples` never share a file, even case-insensitively.
- **`concat` handles atlas-sized inputs, and many of them**
  ([#93](https://github.com/cellgeni/adata-cli/issues/93)):
  - CSC inputs are read once, in blocks, not once per column, which read 572
    times the inputs on Zarr.
  - It takes any number of inputs, at most 64 open at once; it failed at
    about 253 on macOS.
  - Dense X, layers and obsm keep their compression, where they were written
    uncompressed.
  - `--merge` keeps varp, as it keeps varm.
  - `--fill-value` widens an integer matrix only when an outer join fills
    cells with a value its dtype cannot hold.
  - `concat` and `recast --layout csr` take 8 bytes a row for row pointers,
    not about 36.
- **10x, CellBender, MTX and Parse conversions round-trip or refuse
  clearly** ([#99](https://github.com/cellgeni/adata-cli/issues/99)):
  - A Flex matrix exports as Cell Ranger writes one: probe ids kept, boolean
    fields boolean, `filtered_barcodes` and untagged fields written back.
  - On 10x export, `--gene-names-column` and `--gene-ids-column` no longer
    refuse, or mix up, a store named by id.
  - float16 counts go to and from 10x HDF5 as float32.
  - Text outside ASCII is written to 10x HDF5 as XML character references,
    with a warning, as Cell Ranger writes it.
  - A malformed 10x matrix is refused wherever it is malformed, `indptr` and
    each entry's feature index included.
  - `--genome` with `--feature-type` is refused when that genome has no
    feature of the type.
  - CellBender: a `--min-cell-probability` that keeps no droplet, `--from
    cellbender` on a file without latents, and a `--raw` that is not 10x
    are refused clearly.
  - CellBender 0.2's global arrays stay in `uns["cellbender"]`, and
    `layers["cellranger"]` is laid out as X.
  - Run folders such as `filtered/`, `raw/` and Cell Ranger multi's
    `sample_filtered_feature_bc_matrix/` are no longer taken for MTX genomes.
  - MTX export refuses a field starting with a double quote, an empty id,
    type or barcode, and a barcode with a comma.
  - Parse's gzipped `all_genes.csv` and `cell_metadata.csv` are read.
  - The 10x and Parse pages no longer claim more than holds.
- **Loom, SCope and MuData conversions keep what they are given**
  ([#100](https://github.com/cellgeni/adata-cli/issues/100)):
  - Loom export writes anndata 0.7 categoricals as their labels, not their
    codes.
  - `--scope` exports from Zarr stores, where it failed.
  - MuData export reads wide dense matrices at most 64 MiB a block.
  - Loom import keeps the main matrix as X when a layer is named `matrix`;
    with `--layer spliced` it is `layers["matrix_1"]`.
  - A float16 loom imports as a float32 sparse matrix, with a warning;
    `--dense` keeps float16.
  - Loom export from a store without X writes the `--layer` given, or is
    refused naming the layers there are.
  - Loom export warns about every name it leaves out (`CellID`, `Gene`,
    `Accession`, `ClusterID`).
  - A SCope loom's `MetaData` is decompressed only up to a limit, and the
    loom page gives every default.
- **Releases publish only what passed**
  ([#102](https://github.com/cellgeni/adata-cli/issues/102)):
  - The image is built and smoke-tested with the tests, pushed after PyPI
    has the release, and `:latest` moves only to the newest final version.
  - A TestPyPI dispatch no longer publishes to PyPI.
  - The benchmark's "vs previous" is the release before.
  - The `py3.13` CI leg runs Python 3.13, and the release workflows hold no
    more privilege than they need.

## 0.17.4

The first wave of fixes from the October 2026 audit
([#87](https://github.com/cellgeni/adata-cli/issues/87)), on data safety: no
command can now lose your data and still exit 0. Every writer stages its
output, imports refuse what they cannot read rather than shift values, and
`concat` keeps missing values and column dtypes, as anndata does.

**Needs attention:**

- `import --inplace` now copies the store first, and needs the time and the
  room for that copy.
- Pillow 13.0.0 or later is required. The `pickle` extra needs pandas 2.2.3
  and scipy 1.15, and the `spatial` extra pyarrow 18.

### Changed

- **Dependencies are declared, capped and tested at their floors**
  ([#98](https://github.com/cellgeni/adata-cli/issues/98)). numcodecs is
  declared, h5py, numpy and zarr are capped below their next major, and
  typer below 1.0. Floors that could not install or work were raised.

### Fixed

- **No command loses your data and still exits 0**
  ([#89](https://github.com/cellgeni/adata-cli/issues/89)):
  - A write that fails as the store is closed (a full disk or quota) fails
    the command, leaving the source and any existing output as they were.
  - `export`, `import` and `create` stage their outputs as other commands
    do. `export -o` naming the input truncated it.
  - An output that is not a store is refused: `subset data.h5ad -o results/`
    deleted the folder. So is the input under a case-only alias or hard link.
  - An empty selection is refused, where it wrote an empty store, and with
    `--inplace` replaced the source.
  - `--chunk` must be at least 1; zero wrote an all-zero matrix with exit 0.
  - `--inplace` with `-o` is refused, and `--inplace` keeps symlinks and
    permissions.
  - A lock file (`out.h5ad.adata-lock`) keeps two runs from writing one
    output.
  - A scheduler's SIGTERM removes the partial output and exits 143; after a
    SIGKILL, the next run names every leftover at once.
  - Free space is checked before a store is written; `--no-space-check`
    skips the check.
- **`concat` matches anndata**
  ([#92](https://github.com/cellgeni/adata-cli/issues/92)):
  - Inputs whose var names repeat are refused, where their columns were
    merged into one with exit 0.
  - anndata 0.7 categoricals are read by label, not by code.
  - Missing values survive, a column plain in one input and nullable in
    another becomes nullable rather than dropped, and integer categories stay
    integers.
  - A text column an input lacks is a categorical, as anndata writes it, so
    anndata 0.8 to 0.10 open it.
  - Sparse obsm entries are stacked, where they were dropped.
  - `--uns-merge` merges nested mappings key by key, as anndata does, and
    text matches across h5ad and Zarr inputs under `same` and `unique`.
  - CSR output stays sorted, and inputs without variables concatenate under
    `--join outer`.
- **Text, MTX and HDF5 imports refuse what they cannot read**
  ([#90](https://github.com/cellgeni/adata-cli/issues/90)):
  - An empty field in a text matrix is refused with its line and column,
    where the values after it shifted left, with exit 0.
  - A fraction that ends a block stays a fraction (4.5 became 4), and a UTF-8
    byte order mark is dropped.
  - MTX import refuses the first line with the wrong field count, by number,
    and skips blank lines among the entries as scipy does.
  - HDF5 and loom imports keep memory bounded whatever the source's chunking.
- **`import` and `export` type values as pandas does**
  ([#91](https://github.com/cellgeni/adata-cli/issues/91)):
  - `import dataframe` streams the CSV and types it as `pandas.read_csv`
    does. Short rows, repeated or missing column names and a `--categorical`
    the file lacks are refused.
  - Whole numbers past int64 are uint64, not rounded floats, and True/False
    followed by integers is text rather than a crash.
  - Labels such as `1_1` stay text, in `import dataframe` and in the obs of
    Parse, Visium and Xenium, where they became 11.
  - `import array`, `sparse` and `dict` refuse an element of the wrong kind
    for its path; name an entry such as `obsm/X_pca`.
  - A JSON `null` is left out with a warning, where it made a store anndata
    0.8 to 0.11 could not read.
  - `import dict` types an array whose values share a type and keeps others
    as JSON text. Integers past 64 bits and unsafe keys are refused.
  - `import array` copies a `.npy` a block at a time, and `export array`
    keeps missing values as NaN, exports text and streams.
  - `export … | head` ends quietly with exit 0, and `export dataframe` checks
    `--columns` first and ends lines in `\n`.
  - `--head 0` writes only the header, and `export dict` writes `NaN` and
    `Infinity` as `null`.
- **Pillow 13.0.0 or later is required**
  ([#98](https://github.com/cellgeni/adata-cli/issues/98)). 12.1.0, which
  the lock and the image pinned, has heap-overflow and out-of-bounds-write
  advisories in the decoders that `import image` and tissue images use.

## 0.17.3

Standard Visium spots and Visium HD's 8 and 16 µm bins now bring in Space
Ranger's own clusters, UMAP and PCA, as the segmented cells and Xenium
already did. `adata convert` now works on a fresh install, which it did not
from 0.7.0 to 0.17.2.

### Added

- **Space Ranger's analysis for spots and bins**
  ([#85](https://github.com/cellgeni/adata-cli/pull/85)). `adata convert
  outs -o section.h5ad` reads `analysis/` beside the matrix, in today's
  layout or Space Ranger 1's, into `obs["graphclust"]`, `obsm["X_umap"]`
  and `obsm["X_pca"]`. The 2 µm bins have no `analysis/`.
  - Rows Space Ranger did not analyse (bins with no counts, and the rest
    with `--unfiltered`) are left empty, with a warning.
  - A table from another run, with a barcode twice, or with a projection
    that is not all numbers is refused before anything is written.
  - Checked in CI against squidpy and scanpy with pandas reading the
    tables.

### Changed

- **Analysis projections are scanned without keeping their values**, which
  took some 60 MB for a PCA's ten columns. Xenium and the segmented cells
  gain this too.

### Fixed

- **`adata convert` works on a fresh install**
  ([#88](https://github.com/cellgeni/adata-cli/issues/88)). typer 0.26 and
  later no longer install click, so `convert` crashed on a fresh install of
  any release from 0.7.0 to 0.17.2, and was refused where click was
  installed anyway. The container image was not affected. A new CI job
  installs from a fresh resolution and runs `convert` with and without
  click.

## 0.17.2

Space Ranger 4's segmented cells join Visium HD's bins: `convert --cells`
reads the cell matrix with each cell's centroid, its area and its nucleus's,
and Space Ranger's clusters, UMAP and PCA.

### Added

- **Visium HD segmented cells**
  ([#83](https://github.com/cellgeni/adata-cli/pull/83)). `adata convert
  outs -o cells.h5ad --cells`, or the `segmented_outputs/` folder itself,
  reads `filtered_feature_cell_matrix.h5` (`raw_` with `--unfiltered`) with:
  - `obsm["spatial"]`: each outline's area-weighted centroid in
    full-resolution pixels, as shapely computes it;
  - `obs["cell_area"]` and `obs["nucleus_area"]`, in µm², as Xenium names
    them;
  - `obs["graphclust"]`, `obsm["X_umap"]` and `obsm["X_pca"]` from the
    cells' `analysis/`;
  - the images, scale factors and metadata in `uns["spatial"]`.

  Without `--cells` an HD output is still read as 8 µm bins. Checked in CI
  against 10x's scanpy and geopandas recipe.
  - The GeoJSON outlines are read a feature at a time: at 50,000 cells the
    import peaks at 190 MB, against 771 MB for the recipe.
  - A cell with no outline is refused before anything is written.
- **An `import-visium-cells` benchmark case**, against that recipe.

## 0.17.1

Visium HD joins standard Visium and Xenium: `convert` reads a Space Ranger
3 or 4 HD output at one bin size, with its bins' positions, images and
scale factors, through a new optional `spatial` extra (pyarrow) for the
Parquet positions.

### Added

- **Visium HD** ([#81](https://github.com/cellgeni/adata-cli/pull/81)).
  `adata convert outs -o bins.h5ad` reads the 8 µm bins, as 10x recommends;
  `--bin-size 2` or `16` picks another size, and a bin folder given directly
  reads as it is. The layout is standard Visium's, checked in CI against
  scanpy and on 10x's SR 4.0.1 tiny sample at every bin size.
  - The 2 µm bins (11.2 million positions) convert in 3.5 s with a 470 MB
    peak without images, where pandas alone takes about 1 GB to read them.
- **The `spatial` extra**: `pip install 'pyadata-cli[spatial]'` adds
  pyarrow, which only Visium HD needs; the container image has it.

### Changed

- **Images are copied into the store a strip of rows at a time**, rather
  than as a second whole copy, some 100 MB for Visium HD's hires image. The
  image itself is still decoded whole, as a PNG can only be.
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
  - The cell table is matched to the matrix as it is read, in Xenium's
    order or any other, so memory stays at a block either way.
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
