---
title: Developers
nav_order: 6
---

# Developers
{: .no_toc }

1. TOC
{:toc}

## Setting up

```bash
git clone https://github.com/cellgeni/adata-cli.git
cd adata-cli
uv sync --extra dev
uv run adata --help
uv run pytest -m "not integration"     # the unit suite CI gates on, a few minutes
```

The tool itself depends on h5py, zarr, numcodecs, numpy, Pillow, Typer and
Rich; the `pickle` extra adds pandas and scipy, and the `spatial` extra
pyarrow. A module `src/adata` imports gets a line in `pyproject.toml`, with a
floor: CI's floors job installs each direct dependency at its floor and runs
the unit suite on them.
anndata, pandas, scipy and pyarrow come with the `dev` extra, as the
reference the tests check against; scanpy, loompy, mudata and older anndata releases are
installed by the `integration` tests in environments of their own, each
pinned exactly in `tests/reference_stores.py`.

## Repository layout

| Path | Contents |
|---|---|
| `src/adata/cli.py` | The Typer app: every command's options and help, and errors turned into `Error:` and exit code 1 |
| `src/adata/commands/` | One module per command: planning, refusals, progress, staging the outputs |
| `src/adata/core/` | The streaming algorithms: the subset fan-out writer, on-disk concat, recast and its out-of-core transpose, the CSR bucket builder, the query language |
| `src/adata/elements/` | The AnnData on-disk spec: encodings, readers for every layout since anndata 0.7, writers of the current one |
| `src/adata/storage/` | One interface over h5py and zarr |
| `src/adata/conversion/` | `adata convert`: one module per format, through AnnData |
| `src/adata/formats/` | The file types of `export` and `import`: npy, Matrix Market, CSV, JSON, images, and the check of an element's kind and dimensions before an import writes it; what the converters read: Parquet, GeoJSON polygons, pycisTopic's pickles; and pandas frames written as anndata writes them |
| `src/adata/util/` | Output staging, path checks, names, and `literal` for putting a value into Rich markup |
| `tests/` | The test suite; [Testing](reference/testing.md) describes it |
| `benchmarks/` | The comparative benchmark against anndata and scanpy |
| `docs/` | This site |
| `Dockerfile` | The image published to `quay.io/cellgeni/adata-cli` |
| `.github/workflows/` | Tests, PyPI publishing, the image, the benchmark |
| `AGENTS.md` | The same ground as this page, written for coding agents |
| `STATUS.md` | What is released, in progress and next |

## The layers

Each layer calls only those below it:

```
cli.py ──► commands/ ──► core/, conversion/, formats/ ──► elements/ ──► storage/
```

The one exception: `storage/` uses `elements/` (the spec, `strings`, and the
readers and writers that `copy_tree` and `create_dataset` need to copy an
element faithfully).

- **`cli.py`** parses options and checks cheap things such as `--zarr-format`.
  Its `console` writes to stderr; only data and `out_console` go to stdout,
  which is what lets output pipe cleanly. Off a terminal, in a log file or a
  pipe, neither writes colour, cursor or spinner codes, and a message on
  stderr stays on one line. `raise _fail(e)` turns an exception into that
  line, `Error: ...`, and exit code 1, but a BrokenPipeError, a reader that
  stopped early (`| head`), into a quiet exit 0 (`_reader_stopped`);
  `out_console` hands one on to
  it, where Rich's console would exit 1, and `console` drops a message whose
  reader has gone and lets the command finish, so its exit code still says
  whether a store was written. `main(argv)` runs the arguments it is given and
  raises `SystemExit` for the caller; run as the command, a failed run ends
  the process at once (`_leave`), past h5py's teardown, which can crash after
  a failed write. For the run it turns off numpy's requests for huge
  pages (`_small_pages`), which stall on a node with fragmented memory, unless
  `NUMPY_MADVISE_HUGEPAGE` is set, and prints Python's warnings as one
  `Warning:` line (`_show_warning`). `--chunk` and `--no-space-check` are defined once, as
  `_chunk_option` and `_space_check_option`; a new command reuses them.
  Compare the enums typer hands back, such as `ParameterSource`, by `.name`:
  where click is installed too, its enum never equals typer's.
- **`commands/`** orchestrates one command: what to read, what to refuse, what
  to write where, and which Zarr version.
- **`core/`** holds the algorithms that stream. `frame.py` and `set_index.py`
  change indexes within a staged store, updating aligned dataframe indexes
  with their axis. `keys.py` checks duplicates and makes names unique through
  bounded disk sorting, never a set of the whole index. `subset.py`'s writer serves
  `subset` and `split`, and reads each matrix once for every output.
  `csr_build.py` builds CSR from entries in any order through row-range buckets
  on disk; the transpose and every out-of-order reader use it. `scatter.py`
  does the same for the rows of a table that comes in another order than the
  matrix beside it. `concat.py` concatenates on disk, `recast.py` changes
  dtype, layout and density, with an out-of-core transpose, and `query.py`
  and `select.py` hold the expression language behind `--obs-query`.
  `keys.py` sorts keys and row mappings on disk; `merge.py`
  spools typed column blocks and writes them in source row order with typed
  join gaps. Idle column spools keep their scratch files but hold no open
  files or buffers. A merge sorts its mapping once for every column
  (`join_order`) and runs each column's `check` before it opens the output.
  `join.py` plans dataframe left merges and reads lexical source keys;
  `formats/merge.py` spools table keys in the common CSV scanner's first
  pass and feeds typed column spools in its second. `commands/merge.py`
  owns the staging lock, scratch space checks and copy. Integer/bool gaps
  use nullable masks; text gaps make a categorical with code -1, as concat
  writes text with missing values, which every anndata from 0.8 reads (a
  nullable-string-array column stays one, and `--no-auto-categorical` asks
  for one). A merged categorical drops the categories only unused table
  rows have, as `drop_unused` does for a subset.
- **`elements/spec.py`** is the single source of truth for `encoding-type` and
  `encoding-version`. `read.py` accepts every layout from anndata 0.7 on;
  `write.py` always writes the current one; `strings.py` reconciles how HDF5
  and Zarr spell text.
- **`storage/`** hides the backend. `open_store(path, mode, zarr_format=...)`
  returns a `Store`, refusing an HDF5 file that reads data from elsewhere and
  a Zarr store that names a codec off the lists; use its `is_group`,
  `is_dataset`, `create_dataset` and `copy_tree` rather than branching on
  h5py or zarr.
- **`formats/`** holds the file types of `export` and `import`, with
  `validate.py` checking an element's kind and dimensions before an import
  writes it, and what the converters read: `parquet.py` (Visium HD's
  positions), `pickled.py` (pycisTopic's pickles, through an allowlist),
  `pandas_frame.py` (pandas frames as anndata writes them) and `geojson.py`
  (Space Ranger 4's cell outlines, a feature at a time, with each polygon's
  centroid and area). pandas and scipy, the `pickle` extra's, are imported
  only by `pickled.py`, `pandas_frame.py` and `conversion/cistopic.py`, and
  pyarrow, the `spatial` extra's, only by `parquet.py`. `mtx.py` streams
  Matrix Market (two passes in, block writes out) for `import sparse`,
  `export sparse` and the `10x-mtx` and `parse` converters, through
  `textio.py`'s gzip-aware block I/O. `table.py` reads CSV as a stream, typing columns as
  pandas does, and its `write_text_column` writes any text column as
  anndata would (categorical when values repeat).
- **`util/`** holds `staging.py` and `path.py` (see the rules below),
  `names.py`, which makes labels into file names and names unique, and
  `markup.py` (`literal` and `visible`).

### Adding a format to `convert`

AnnData is the hub, so a format needs an importer, an exporter or both, never
a converter to another format.

1. Add a `Format` to `FORMATS` in `conversion/__init__.py`, with a content
   sniffer. The first sniffer to match wins, so a specific format
   (`cellbender`, which is also a 10x matrix) goes before a general one, and
   the folder formats (`visium`, `xenium`) go before `10x-mtx`, which would
   otherwise claim their MEX subfolders. Sniffing runs before extensions,
   which lie (`.h5`); a format with none, such as an MTX folder, is an
   output only with `--to`, and an output's extension picks the first
   format that can write it.
2. Write the converter module; `tenx.py` is the model, and `features.py` holds
   the feature table every 10x-style format shares. A format that pairs a 10x
   matrix with a table (`visium.py`, `xenium.py`) uses `spatial.py` to match
   the table to the matrix's barcodes while `scan_table` reads it, and write
   it in their order, and to
   read the `analysis/` folder Xenium and Space Ranger (spots, bins and
   cells) share.
3. Add fixtures shaped like the real tool's output to `tests/conftest.py`, and
   a comparison against the reader people use in
   `tests/test_external_readers.py`.
4. An importer writing AnnData declares `obs_schemas(plan)`: one schema per
   output, the obs columns it will write. The sample options (`--key`,
   `--index-unique`, `--label`, `--keep-obs-names`, in
   `conversion/sample.py`) check their columns against it before any output
   exists, then change obs, and the indexes of obsm's dataframes, inside the
   staged write without visiting a matrix.
5. Give it a page under `docs/reference/formats/` and a row in the tables on
   the formats index and the `convert` section of
   [Commands](reference/commands.md#convert).

## Rules the code relies on

None of these fails a test at once when broken, so they are worth knowing
before changing anything that writes:

- **Never write a store in place.** Every write goes through
  `util/staging.staged_outputs`: write to `out.adata-tmp.<ext>`, move an
  existing output aside to `out.adata-old.<ext>`, rename into place, then
  delete the old one once every new output is in place. It refuses to start
  over leftovers (naming them all),
  claims each output for the whole write with a lock file created `O_EXCL`
  (`out.h5ad.adata-lock`, holding host and pid) so two runs cannot write one
  output, and takes over a lock whose process is dead on this host, one run
  at a time (the one holding the `O_EXCL` guard `*.adata-lock.takeover`). It
  undoes a swap that fails part way by renaming; a cleanup step that fails
  is a warning, never in place of the original error. It
  follows an output that is a symlink, turns SIGTERM and SIGHUP into
  `Terminated` (a `SystemExit`), so a scheduler's kill gets the same cleanup
  as a failure, and syncs a replacement and gives it the old output's mode and
  group before the old one goes. With `--inplace` the source is the output, so open it
  *inside* the staging block, where it is closed before being renamed aside.
  Scratch beside an output comes from `staging.scratch_file`, which names it
  after the output (`out.h5ad.adata-scratch-*.h5`), so that the scratch of a
  run killed outright is among the leftovers the next run names; never give
  it a name of its own (`mkstemp`, a `TemporaryDirectory`).
- **`Store.close` raises.** A failed HDF5 flush or Zarr consolidation leaves
  an incomplete store; raising it is what lets staging discard it. It stays
  quiet only while another exception propagates (`__exit__`). Never catch
  and drop an error from closing a store you wrote.
- **zarr builds only the codecs on the lists.** Importing `adata.storage`
  keeps numcodecs and zarr from building any codec outside `ZARR_V2_CODECS`
  or `ZARR_V3_CODECS` in the process (`restrict_zarr_codecs`): numcodecs'
  `pickle` codec runs whatever code a store's author put in a chunk.
  `open_store` and `copy_path` refuse such a store up front too, naming the
  array. Code that opens a store with zarr itself, as the import's
  pre-check does, names it by passing any failure to open through
  `name_refused_codec`, the helper `open_store` passes zarr's codec errors
  to. Widen a list only after reading the codec's `decode()`, and never for
  one that builds Python objects.
- **Check the output before opening anything**, with
  `util/path.output_target` (for commands with `--inplace`) or
  `check_output`. One check for every writer: the output may not be the
  input under any alias (`same_path` asks the filesystem, so hard links and
  case-only aliases count), lie
  inside a Zarr input, or be a folder or non-HDF5 file that a store would
  replace; and `--inplace` with `-o` is refused. A symlinked `--inplace`
  source is followed, so the link survives. Opening a Zarr output for writing
  empties the directory being read.
- **Check free space before writing a large HDF5 store**, with
  `util/staging.check_free_space`, giving the estimate (`disk_size` of the
  source) as a function so a Zarr output, which is not checked, never
  measures the source; a full disk there is an ordinary error. A full disk
  part way through an HDF5 write can abort inside the library, past any
  cleanup. `--no-space-check` skips it.
- **Validate before the output exists.** Resolve selections, check casts and
  plan, so that a refusal writes nothing. An empty selection is a refusal,
  not an empty store. What only the data can show, such as an index out of
  range, refuses during the write, and staging keeps the output from
  appearing.
- **Escape what the store or the user wrote before Rich prints it.** Rich
  reads `[word]` as a style tag: printed as it is, `pct_counts[mt]` shows as
  `pct_counts`, and `[/x]` crashes the command. Names, labels, paths and
  attribute values go through `util/markup.literal` in every message, status
  line, progress description and tree label; it escapes as
  `rich.markup.escape` does, but a trailing backslash prints once whatever
  follows. Never write brackets around a value in a template: a value with
  an unclosed `[` closes into a tag there, so escape the whole
  `obs[column]` instead. Help text is markup too, so a
  literal `[` in a docstring is written `\\[`. `literal` also shows control
  characters (C0, DEL, C1) as escapes such as `\x1b`, since in a name a
  store's author chose they would steer the terminal; text written without
  Rich (`ls --plain`) goes through `util/markup.visible`, which does only
  that.
- **Open an untrusted image through `formats/image.open_image`**, naming the
  formats the docs list: PNG, JPEG and TIFF for `import image`
  (`IMPORT_FORMATS`), PNG for Space Ranger's tissue images
  (`conversion/spatial.open_tissue_image`). Left to itself, Pillow picks a decoder from
  the file's first bytes among all of its plugins, and some of them hand the
  file to another program.
- **Zarr outputs keep the source's version.** Pass `zarr_format=` to
  `open_store`; without it zarr-python writes v3, upgrading a v2 input.
  Commands read the source's version from `Store.zarr_format`; `concat`
  uses the version its Zarr inputs share.
- **Outputs keep the source's index dtypes, chunking and compression.**
  Changing them is `recast`'s job, or an explicit flag's. Zarr v3 shards are
  kept too: `fit_chunks` clamps them with the chunk, and given `itemsize`
  cuts a unit too large to hold along its rows.
- **A streamed output is written through `storage.RowWriter`**, flushed after
  the last block. A write to part of a Zarr shard rewrites the whole shard,
  and Zarr keeps no chunk cache, so a `--chunk` block written straight into
  the array costs a whole unit a block. `_growable_like` returns one for a
  sparse matrix's `data` and `indices`. A converter creates an array it
  fills a block at a time with `formats/table.create_rows` (zarr's own
  chunks, cut to what `RowWriter` holds), and gives it text in the array's
  own dtype (`as_stored`).
- **Keep an inner merge inside one staged transaction.** `core/subset`
  exposes `plan_subset` and `write_subset` for already-open roots. Inner
  joins supply `core/inner.FrameSubset` to stream frame values and keep
  selected positions in named scratch; never call the staged subset command
  inside another writer or gather a selected dataframe column whole.
  `check_frames` measures every frame's widest text value before the output
  exists, refusing one over `TEXT_BYTES`; text blocks are cut to that width.
- **Memory is set by `--chunk`.** Loading a whole matrix or column is a
  regression unless it is behind an explicit `--in-memory`. `--chunk` is
  defined once in `cli.py` (`_chunk_option`, with `min=1`); reuse it.
- **Keep sparse read size separate from sorting workspace.**
  `storage.entry_read_size` gives source reads a 32 MiB floor. Its
  `entry_bytes` is an entry's peak across the reads: every array still
  held, plus both copies of one being converted (`storage.widened_bytes`:
  int32 indices widened to int64 hold 12 bytes, not 8). Do not pass that
  larger size to transpose/CSC scatters, sorts, bucket planning, bucket
  reads or the cast check's casts and masks, which work a `--chunk` at a
  time. CSR concat keeps whole rows for canonical sorting and separately
  bounds empty-row counts.
- **A writable Zarr store rewrites its consolidated metadata on close.**
  anndata trusts that index, and new members are invisible without it.

## Tests

- **Every backend in one test body.** `tests/conftest.py::new_store` is
  parametrised over `h5ad`, `zarr2` and `zarr3`.
- **CLI tests read messages as plain words.** They run the app through a
  module-level `CliRunner`, and strip ANSI codes and collapse whitespace
  before matching a message, most through an `_out(result)` helper:
  `FORCE_COLOR` brings the codes back, and help text and stdout's trees
  wrap at Rich's width.
- **An oracle, not self-consistency.** anndata reads back what is written,
  scipy checks `recast`, scanpy, loompy and mudata check the conversions.
  `test_anndata_versions.py` builds environments with anndata 0.7.8 to 0.13,
  pinned exactly, and checks both directions: each release's store is read,
  and from 0.8 the release reads back `subset`, `convert`, `split` and
  `concat` outputs.
- **Complexity guards that count, not time.** `tests/test_performance.py`
  counts the elements and bytes read through hooks on h5py and zarr. A change
  that adds reads per row or per group fails it on any machine. The same
  hooks (`tests/perf_counters.py`) count the largest read, which is the block
  a loop holds, and the whole chunks and shards each read decodes and each
  write encodes.
- **Memory measured as a share of the input.** `perf_counters.peak_rss` runs
  `adata` in a fresh interpreter and returns the peak memory it added; the
  memory guards grow a store along n_obs and n_var, built by
  `tests/perf_fixtures.py` as anndata writes it (h5ad, Zarr v2 and anndata
  0.13's sharded Zarr v3), and assert the peak stays a small share of it.
- **The docs are tested.** `tests/test_docs_are_accurate.py` checks every
  `adata …` line in the README, these pages and the `--help` examples against
  the real Click tree; that each command has a section and a contents entry
  in [Commands](reference/commands.md) and a mention in the app help; that
  every relative link names a page and an anchor that exist; that every
  page has the front matter the sidebar needs; and that every test file has
  a row in [Testing](reference/testing.md)'s map.

```bash
uv run pytest -m "not integration and not perf" --cov=adata --cov-fail-under=90  # CI's coverage job
uv run pytest -m perf                                                # the cost guards, CI's own job
ADATA_REQUIRE_VERSION_FIXTURES=1 uv run pytest tests/test_anndata_versions.py -m integration
```

`integration` tests need the network on their first run, to build their
environments, but for `test_image.py`'s, which need Docker and an image,
named in `ADATA_IMAGE`. CI runs the unit suite and the cost guards on
Python 3.12, 3.13 and 3.14, and the unit suite again at each dependency's
floor (with every other package at the version `uv.lock` pins), and sends
the unit suite's coverage to Codecov. It runs the tests that depend on the
filesystem (`test_write_safety.py`, `test_staging.py`,
`test_zarr_safety.py`, `test_split_names.py`) on macOS, where it folds
case. The `integration` tests run in three jobs of their own: the
anndata releases (`test_anndata_versions.py`, `test_concat_versions.py`),
the external readers (`test_external_readers.py`, `test_loom.py`) and the
image (`test_image.py`, below). Those jobs and the macOS one fail if a
case skips that they do not allow by name (`.github/scripts/check_ran.py`),
and every file with `integration` tests belongs to one of them. CI lints
the workflows, and reads the Node.js each pinned action runs on. It builds
the image with every step `quay-on-tag.yml` runs before Quay's login, word
for word (`test_packaging.py` checks): linux/amd64 and linux/arm64 in one
build, with an SBOM and provenance, into a registry of the job's own, the
build context and each platform's SBOM checked, and
`.github/scripts/smoke-image.sh` on each platform. Then it rehearses the
release's copy to Quay with `--dry-run`, and converts with each extra on
each platform (`test_image.py`). It also installs the package alone from
a fresh resolution, without the lock, imports every module and runs
`convert`, so a module-level import of something undeclared fails there.
Don't import click, which typer 0.26 and later no longer install. House
style: test names read as sentences, a regression test's docstring says
what used to go wrong, and comments say why. No linter or formatter runs
on the code (CI lints only the workflows); match the code around you.

[Testing](reference/testing.md) has the detail: what each file covers, what the
guards count and why, and the anndata releases checked.

## The documentation site

The site is [Just the Docs](https://just-the-docs.com), built by GitHub Pages
from `docs/` on `main`. Each page needs `title` and `nav_order` front matter,
and `parent` (and `grand_parent` under Formats) to sit in the sidebar. Link
between pages as `page.md`, relative to the page; anything else needs an
absolute URL, since pages are served at `/page/`. A page that moves keeps its
old URL with `redirect_from`. [Commands](reference/commands.md) keeps one
section per command; what a format maps to, and its own flags, go on its
page under `reference/formats/`.

To preview it, with Ruby and Bundler:

```bash
cd docs
bundle install
bundle exec jekyll serve      # http://localhost:4000/adata-cli/
```

The benchmark page, `reference/benchmarks.md`, is generated: edit
`benchmarks/page_template.md` instead.

## Benchmarks

```bash
uv run python -m benchmarks.run --tier smoke --case concat-inner --out results.json
uv run python -m benchmarks.report results.json
```

`publish.yml` starts the `Benchmark` workflow once a release is out. It runs
the `ci` tier and pushes the results, [Benchmarks](reference/benchmarks.md)
and `docs/benchmarks/<tag>.json`, to a branch `benchmark/<tag>` for a pull
request into `main`. It reports and never gates; the complexity guards gate.

## Releases

`main` is what is released, and most pull requests go to it. `dev` gathers
larger work ahead of a release (0.17.8's reached `main` through
`release/0.17.8`), and is brought up to date by merging `main` into it.

1. Branch `release/X.Y.Z`.
2. Set the version in `pyproject.toml` and in the `pyadata-cli` entry of
   `uv.lock`.
3. Add a `## X.Y.Z` section at the top of `docs/changelog.md`, written for
   someone deciding whether to upgrade.
   - Start with a summary of at most three sentences: what the release is
     for and what a user will notice. It names no flags and lists no fixes;
     those belong in the entries.
   - If a change can break someone's command, script or output, follow the
     summary with a `**Needs attention:**` list, one item for each such
     change.
   - Then add whichever of `### Added`, `### Changed` and `### Fixed` apply.
   - Each entry is a bold lead and an issue link, then one or two sentences:
     what the user saw before, and what happens now. Give a number only when
     the number is the point (a speedup, a memory peak).
   - Leave internals (module and class names, scratch layouts, HDF5 or Zarr
     mechanics) to the issue or pull request.
   - Many small fixes in one area become one entry: a lead naming the
     outcome and every link, then one-line sub-bullets, grouped by what a
     user touches (a command, a format), not by module.
   - `test_release_pipeline.py` caps the words in each part: 70 for the
     summary, 35 for a Needs attention item, 60 for an entry and 30 for a
     sub-bullet.
4. Merge, then tag the merge with no `v` prefix. The tag runs
   `publish.yml`, which checks that the tag is on `main` and agrees with
   `pyproject.toml` and `docs/changelog.md`, tests (`tests.yml`, including
   a build and smoke test of the image), and publishes to PyPI once you
   approve the `pypi` deployment. Then, side by side, it calls
   `quay-on-tag.yml`, and creates the GitHub release from the changelog
   section, each wrapped paragraph joined into one line (a failed image
   does not hold the release back). Every step `quay-on-tag.yml` runs
   before Quay's login is one of `tests.yml`'s `container image` job's,
   word for word, so every pull request has run it: one build of
   linux/amd64 and linux/arm64, with an SBOM and
   provenance, into a registry of the job's own, then
   `.github/scripts/smoke-image.sh` on each platform. Only then does it log
   in to Quay, with the `quay` environment's secrets on stdin, and copy
   that index, by the digest that ran. If the tests fail or a check
   does not pass, nothing is published. `:latest` and GitHub's Latest move
   only to the highest `X.Y.Z` tag. Don't create the release by hand.
5. Last, `publish.yml` starts `benchmark.yml`, which pushes the benchmark
   page to a branch `benchmark/<tag>` and appends a summary to the release
   notes. Open the pull request its run's summary links, and merge it
   before the next release: that release's "vs previous" and history read
   `docs/benchmarks/` on `main`. Its measuring job has a read-only token;
   the job that pushes the results installs nothing.

One `Publish` run goes at a time, and a run that has started is never
cancelled. GitHub keeps one more run waiting and cancels it when another
arrives, so push one tag at a time. The gate is in the repository's
settings, since a workflow runs as the tagged commit has it: only an admin
can push a tag, and the `pypi` and `quay` environments take only `X.Y.Z`
tags, `pypi` after your approval. Quay's secrets belong to the `quay`
environment.

A manual `Publish` dispatch to TestPyPI publishes there alone, from `main`,
a `release/*` branch or a tag (the `testpypi` environment's rule); one to
PyPI publishes, pushes the image and creates the release, only when run
from a tag, and fails from a branch.
Workflows pin third-party actions by commit SHA, with the version in a
comment, and pass tags and inputs to scripts through `env:`.
`tests/test_release_pipeline.py` and the `workflow lint` job check both.
Dependabot proposes new pins monthly, for the actions, `uv.lock` and the
image's base. Vulnerabilities are reported privately, as
[SECURITY.md](https://github.com/cellgeni/adata-cli/blob/main/SECURITY.md)
says. Two pins move by hand. The image's Debian packages come from a
dated snapshot of Debian's archive (`DEBIAN_SNAPSHOT`), pinned to their
versions there, so a release's image can always be built again, but
Debian's fixes arrive only when the snapshot and the versions move
together, as the Dockerfile says. And the `uv_build` range in
`pyproject.toml`, which must hold the uv the workflows install and the
image's base's uv, so each builds the package with its own backend
(`tests/test_packaging.py` says when it does not).

`h5ad` as a command name (`main_deprecated`), `info` and `convert` with
`recast`'s flags are deprecated and stay until 1.0.0.

## CPU workers

`util/workers.configure` owns a command's lazy pool, restored and closed
when the command ends. In the CLI, `_threads_option()` only parses the
count; `@_with_workers`, under the command's decorator, enters the run
around the command body, so an option that fails to parse leaves no run
behind. CPU transforms use `ordered_map` with a conservative
byte allowance per task (input, workspace and result); every active map
shares the command's budget. Keep HDF5 reads and writes on the caller,
consume each block before the next, and close the iterator on early exit.

Matrix Market parsing stays on the caller at any thread count. On
workers, each span's arrays were allocated and freed on several threads at
once, and on a busy farm node `import sparse` ran 4 to 7 times slower than
on one thread, most of it in the kernel. A block's spans are gathered into
one triple, since the bucket scatter writes once per bucket a triple
reaches. Only a gzip export formats on the workers: on plain text they
gained at most 1.1 times, and 0.18.0's made a 4-vCPU runner's export 23%
slower, so plain text is formatted on the caller. Formatters
preserve the containing block's float format when splitting tasks. Gzip
text workers return complete deterministic members; the caller writes them
in order. One worker keeps the ordinary gzip stream. Input inflation and
the two-pass scan/write state stay on the caller.

Raw HDF5 compression is confined to `storage/deflate.py`. Streaming writes
use `RowWriter`, or `deflate.put_block` for an aligned rectangular block.
Only complete eligible chunks use raw writes; preserve the h5py fallback
for partial writes and unsupported filters or datatypes. Keep raw writes
visible to `tests/perf_counters.py` through `deflate.write_chunk`.
