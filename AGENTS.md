# AGENTS.md

Guidance for coding agents working in this repository. `CLAUDE.md` imports this
file. Edit this one, not that.

`adata` is a streaming CLI for AnnData stores (`.h5ad` and `.zarr`). It reads
and writes the on-disk format with h5py and zarr directly. It does not depend on
anndata: anndata appears only in tests and benchmarks, as the reference. The
point of the tool is that memory is set by `--chunk`, not by the size of the
input, so code that loads a whole matrix or column is a regression unless it is
behind an explicit `--in-memory`. pandas and scipy are not dependencies either:
they come only with the `pickle` extra, for pycisTopic pickles, and are
imported only on that path (`conversion/cistopic.py`, `formats/pickled.py`,
`formats/pandas_frame.py`). pyarrow likewise
comes only with the `spatial` extra, for Visium HD's Parquet positions, and
is imported only in `formats/parquet.py`. Every module `src/adata` imports is
declared in `pyproject.toml` with a floor, rather than left to arrive with
another package. CI's floors job installs each direct dependency at its
floor, checks it with `.github/scripts/check_floors.py`, and runs the unit
suite on them.

Naming:
- The PyPI distribution is `pyadata-cli`.
- The import package and the command are `adata`.
- The repo directory is still called `h5ad-cli`.
- `h5ad` is a deprecated alias of the command (`main_deprecated` in `cli.py`).
- `info` is a hidden, deprecated alias of `view`.
- `convert` given recast's old flags forwards to `recast` with a warning.

These deprecated paths stay until 1.0.0.

## Commands

```bash
uv sync --extra dev                                   # set up
uv run adata --help                                   # run the CLI from source
uv run pytest -m "not integration"                    # unit suite, ~2.5 min; what CI gates on
uv run pytest tests/test_recast.py::test_inplace_replaces_the_source   # one test
uv run pytest -m "not integration and not perf" --cov=adata --cov-fail-under=90  # CI's coverage job
uv run pytest -m perf                                 # the cost guards, CI's own job
ADATA_REQUIRE_VERSION_FIXTURES=1 uv run pytest tests/test_anndata_versions.py -m integration
uv run python -m benchmarks.run --tier smoke --case concat-inner --out results.json
uv run python -m benchmarks.report results.json
```

Test markers:
- `integration` tests need what the unit suite does not. Most build uv
  environments with real anndata releases (0.7.8 to 0.13) and the oracles
  (scanpy, PyTables and others), all pinned exactly in
  `tests/reference_stores.py`, so they need the network on the first run;
  `tests/test_image.py` needs Docker and an image, named in `ADATA_IMAGE`.
  Every file that has them is run by one of CI's integration jobs, and a
  new one must be added to one (`test_release_pipeline.py` checks).
- `perf` marks the cost guards (all of `tests/test_performance.py`, and a
  few beside the code they guard). CI runs them as a job of their own,
  beside the unit suite's coverage job, and a release needs both.

CI (`.github/workflows/tests.yml`) runs on every pull request:
- the unit suite on Python 3.12, 3.13 and 3.14, with the coverage floor,
  and `coverage upload`, which sends the coverage to Codecov with the run's
  OIDC token (no secret) and fails if the upload does;
- the cost guards (`-m perf`) on the same interpreters, at the same time;
- `write safety on macOS`: the tests that depend on the filesystem
  (`test_write_safety.py`, `test_staging.py`, `test_zarr_safety.py`,
  `test_split_names.py`) where it folds case, failing if any case skips;
- a fresh install: the package from a fresh resolution, without the lock,
  every module imported on the base dependencies alone, `convert` run with
  and without click beside typer, and the docs-accuracy suite run with no
  click. That catches a module-level import of something undeclared; one
  inside a function is caught only on the paths it runs;
- the unit suite at each direct dependency's floor, on 3.12 and 3.13, with
  every other package held at the version `uv.lock` pins;
- the `integration` tests, in three jobs:
  `anndata 0.7.8-0.13 compatibility` (`test_anndata_versions.py`,
  `test_concat_versions.py`), `converters against external readers`
  (`test_external_readers.py`, `test_loom.py`) and `container image`
  (`test_image.py`, below). `.github/scripts/check_ran.py` fails each if a
  case skips that it does not allow by name;
- `workflow lint` (actionlint and zizmor, and a check of the Node.js each
  pinned action runs on);
- `container image`: every step `quay-on-tag.yml` runs before Quay's login,
  word for word (`test_packaging.py` checks). One build of linux/amd64 and
  linux/arm64, with an SBOM and provenance, into a registry of the job's
  own; the build context and each platform's SBOM checked; and
  `.github/scripts/smoke-image.sh` on each platform. Then the release's
  copy to Quay as a `--dry-run`, and `test_image.py` converting with each
  extra on each platform.

Don't import click: typer 0.26 and later no longer install it. Compare the
enums typer hands back (such as `ParameterSource`) by `.name`.

No linter or formatter runs on the code; CI lints only the workflows. Match
the style of the surrounding code.

## Architecture

Each layer calls only the layers below it, with one exception: `storage/`
uses `elements/` (the spec, `strings`, and the readers and writers that
`copy_tree` and `create_dataset` need to copy an element faithfully).

- **`cli.py`**: the whole Typer app, including the `export` and `import` sub-apps.
  - Commands parse options, validate cheap things such as `--zarr-format`, call
    into `commands/`, and turn exceptions into `Error:` plus exit code 1.
  - Shared options are defined once and reused: `_chunk_option` gives every
    `--chunk` its `min=1`, and `_space_check_option` is `--no-space-check`.
    A new command that takes either uses these, not its own `typer.Option`.
  - `console` writes to **stderr**. Only `out_console` and data go to stdout,
    so output pipes cleanly. Rich asks each stream whether it is a terminal:
    off one, as in a log file or a pipe, it writes no colour, cursor or
    spinner codes, and `console` keeps each message on one line.
  - `raise _fail(e)` prints an exception as the one `Error:` line on stderr
    and exits 1. `main(argv)` runs the arguments it is given and raises
    `SystemExit` for its caller; run as the command (`argv` None), a failed
    run ends the process at once (`_leave`), past h5py's teardown. For the
    run it turns off numpy's requests for huge pages (`_small_pages`), which
    stall every page fault on a node with fragmented memory, unless
    `NUMPY_MADVISE_HUGEPAGE` is set.
  - A BrokenPipeError is a reader that stopped early (`| head`), not a
    failure: `_fail` ends the run quietly with exit 0 (`_reader_stopped`).
    `out_console` hands one on to it, where Rich's own console would exit 1.
    `console` drops a message whose reader has gone and lets the command
    finish, so a command that writes a store, which writes only messages,
    still exits 0 only if the store was written.
  - `main` prints Python's warnings as one `Warning:` line through
    `console` (`_show_warning`), not with Python's file and line.
- **`commands/`**: one module per command. Each orchestrates its command:
  - planning and refusals;
  - progress output;
  - choosing the output Zarr version;
  - staging outputs.
- **`core/`**: the streaming algorithms:
  - `frame.py` and `set_index.py` change dataframe indexes within a staged
    store. An axis rename also updates its aligned dataframe indexes;
    `keys.py` checks duplicates and makes names unique through bounded disk
    sorting, never a set of the whole index;
  - `subset.py` holds a fan-out writer shared by `subset` and `split`, which
    reads each matrix once for every output;
  - `concat.py` concatenates on disk;
  - `recast.py` handles dtype, layout and density changes, including an
    out-of-core transpose;
  - `csr_build.py` builds a CSR matrix from entries in any order, through
    row-range buckets on disk. The transpose uses it, and so does anything
    that reads entries out of order;
  - `scatter.py` writes rows read in one order (a table beside a matrix) in
    another, through the same kind of scratch buckets;
  - `keys.py` sorts keys and row mappings on disk; `merge.py` spools typed
    column blocks and writes them in source row order with typed join gaps.
    Idle column spools keep their scratch files but hold no open files or
    buffers. A merge sorts its mapping once for every column
    (`join_order`) and runs each column's `check` before it opens the
    output. `join.py` plans dataframe left merges and reads lexical source
    keys; `formats/merge.py` spools table keys during the common CSV
    scanner's first pass, then feeds typed column spools in its second.
    `commands/merge.py` owns the staging lock, scratch space checks and
    copy. Text gaps make a categorical with code -1 (anndata 0.8 on reads
    it), and a merged categorical drops categories only unused table rows
    have, as `drop_unused` does for a subset. An inner join writes the
    matched rows through subset's writer (see the staged-transaction rule);
  - `query.py` and `select.py` hold the expression language behind
    `--obs-query`.
- **`elements/`**: the AnnData on-disk spec.
  - `spec.py` is the single source of truth for `encoding-type` and
    `encoding-version`.
  - `read.py` accepts every layout from anndata 0.7 to the current one.
  - `write.py` always writes the current one.
  - `strings.py` reconciles how HDF5 and Zarr spell text.
  - The full spec is in `docs/reference/spec-h5ad.md` and
    `docs/reference/spec-zarr.md`.
- **`storage/`**: hides whether a store is h5py or zarr.
  - `open_store(path, mode, zarr_format=...)` detects the backend from the
    path and returns a `Store`. It refuses an HDF5 file reading data from
    elsewhere and a Zarr store naming a codec off the lists, before reading.
  - On close, a writable Zarr `Store` rewrites the consolidated metadata.
    Without that, anndata reads a stale index and new members look missing.
  - Use the `is_group`/`is_dataset`/`create_dataset`/`copy_tree` helpers here
    rather than branching on the backend yourself.
- **`conversion/`**: `adata convert`. AnnData is the hub, so each format has an
  importer, an exporter, or both, and there are no converters between pairs of
  other formats. To add a format:
  - add one `Format` entry in `conversion/__init__.py::FORMATS` with a content
    sniffer;
  - write a converter module (`tenx.py` is the model). The feature table that
    every 10x-style format shares (var names, feature-type splits, var to
    id/name/type on export) is in `features.py`; reuse it;
  - add Cell Ranger-style h5py fixtures in `tests/conftest.py`;
  - add a scanpy comparison in `tests/test_external_readers.py`;
  - give it a page under `docs/reference/formats/` and a row in the tables
    of the formats index and of `convert` in `docs/reference/commands.md`.
  - declare `obs_schemas(plan)` on an importer writing AnnData: one schema
    per output, the obs columns it will write. `--key`, `--index-unique`,
    `--label` and `--keep-obs-names` (`conversion/sample.py`) check their
    columns against it before any output exists, then `core/frame.py`
    changes obs, and the indexes of obsm's dataframes, inside the staged
    write, never visiting a matrix. An index keeps its encoding, chunks and
    codecs (`--compression` applies), and is written a unit at a time.

  Content sniffing runs before extensions, because extensions lie (`.h5`).
  A format with no extension, such as an MTX folder (`10x-mtx`), is chosen as
  an output only with `--to`. Order in `FORMATS` matters: the first sniffer
  that matches wins, so a more specific format (`cellbender`, which is also a
  10x matrix) goes before the general one, and an output extension picks the
  first format that can be written. The folder formats `visium` and `xenium`
  go before `10x-mtx`, which would take a Space Ranger `outs/` for a Cell
  Ranger 2 genome layout. For a format that pairs a 10x matrix with a table
  (`visium.py`, `xenium.py`), `conversion/spatial.py` matches the table to
  the matrix's barcodes while `scan_table` reads it (`on_index`), and writes
  it in the matrix's order; it also reads the `analysis/` (clusters, UMAP,
  PCA) that Xenium and Space Ranger (spots, bins and cells) share.
- **`formats/`**: the per-file-type halves of `export` and `import`: npy, mtx,
  csv, json and images, with `validate.py` checking an element's kind and
  dimensions before an import writes it. Beside them are what converters
  read: `parquet.py` (Visium HD's positions, the only pyarrow import),
  `pickled.py` (pycisTopic's pickles, through an allowlist) and
  `pandas_frame.py` (pandas frames written as anndata writes them). `mtx.py` is a streaming Matrix Market codec (two
  passes in, block writes out) shared by `import`/`export sparse` and the
  `10x-mtx` and `parse` converters; `textio.py` holds its gzip-aware block
  I/O, and `table.py` a streaming CSV reader that types columns as pandas
  does (Parse's cell metadata; meant for #25's delimited tables too), plus
  `write_text_column`, which writes any text column as anndata would
  (categorical when values repeat); the loom import uses it. `geojson.py`
  walks a GeoJSON FeatureCollection a feature at a time and measures each
  polygon's centroid and area (Space Ranger 4's cell outlines).
- **`util/`**: `staging.py` and `path.py` (below), plus `names.py` and
  `markup.py` (`literal`, below).
  - `path.check_output(output, inputs)` is the one output check, and
    `path.output_target(source, output, inplace)` wraps it for commands with
    `--inplace`.
  - `staging.check_free_space` and `staging.disk_size` are the free-space
    preflight.

## Rules the code depends on

These are easy to break without any test noticing straight away:

- **Never write a store in place.** Every command that writes a store wraps the
  write in `util/staging.staged_outputs([...])`.
  - It writes to `out.adata-tmp.<ext>` and renames into place only when the
    write succeeds.
  - It moves an existing output aside to `*.adata-old.*` and deletes it only
    once every new output is in place.
  - It refuses to start if leftovers from an interrupted run exist, naming
    them all, the scratch named after an output among them.
  - It claims each output with an `O_EXCL` lock file (`out.h5ad.adata-lock`,
    holding host and pid) for the whole write, so two runs cannot write one
    output. A lock whose process is dead on this host is taken over, by one
    run at a time: the one holding the `O_EXCL` guard `*.adata-lock.takeover`.
  - A swap that fails part way is undone by renaming. A cleanup step that
    fails is reported in a warning and never replaces the original error.
  - Scratch beside an output comes from `staging.scratch_file`, which names
    it after the output (`out.h5ad.adata-scratch-*.h5`) so that a killed
    run's is found with the other leftovers. Never give scratch beside an
    output a name of its own (`mkstemp`, a `TemporaryDirectory`).
  - It follows an output that is a symlink, so the link survives.
  - SIGTERM and SIGHUP raise `Terminated` (a `SystemExit`) inside it, so a
    scheduler's kill gets the same cleanup as a failure.
  - Before replacing an existing output it fsyncs the new one and gives it
    the old one's mode and group.
  - `--inplace` passes the source itself as the output. Open the source
    *inside* the staging block, so it is closed before it is renamed aside.
- **`Store.close` raises.** A failed HDF5 flush or Zarr consolidation means an
  incomplete store, so it must reach staging, which then discards it. Only a
  close made while another exception propagates (`__exit__`) stays quiet.
  Never catch and drop an error from closing a store you wrote.
- **zarr builds only the codecs on the lists.** Importing `adata.storage`
  runs `restrict_zarr_codecs`, which keeps numcodecs and zarr, in this
  process, from building a codec outside `ZARR_V2_CODECS` or
  `ZARR_V3_CODECS`: numcodecs' `pickle` codec unpickles each chunk, which
  runs whatever code the store's author put there. That is the layer that
  holds; `open_store` and `copy_path` also refuse such a store up front, so
  the message can name the array. Code that opens a store with zarr itself,
  as the import's pre-check does, passes any failure to open through
  `name_refused_codec`, the helper `open_store` passes zarr's codec errors
  to. Widen a list only after reading the codec's `decode()`, and never
  for one that builds Python objects.
- **Check the output before opening anything**, with
  `util/path.output_target` (commands with `--inplace`) or `check_output`.
  They refuse an output that is the input under any alias (`same_path` asks
  the filesystem, so hard links and case-only aliases count), lies inside a
  Zarr input, or is a folder or non-HDF5 file a store would replace; and
  `--inplace` with `-o`. `output_target` follows a symlinked `--inplace`
  source, so the link survives. With Zarr, opening the output `"w"` clears
  the directory that is still being read.
- **Check free space before writing a large store**, with
  `util/staging.check_free_space`, against an estimate from `disk_size` of
  the source, passed as a function so a Zarr output (which is not checked:
  a full disk there is an ordinary error) never walks the source. A full
  disk part way through an HDF5 write can abort inside the library, where
  no cleanup runs. Honour `--no-space-check`.
- **Validate before the output exists.** Resolve selections, check casts and
  build plans first, so that a refusal writes nothing. An empty selection is
  a refusal, never an empty store. What only the data can show (an index out
  of range) refuses during the write; staging keeps the output from
  appearing.
- **Escape what the store or the user wrote before Rich prints it.** Rich
  reads `[word]` as a style tag, so `pct_counts[mt]` printed as it is shows
  `pct_counts`, and `[/x]` crashes the command. Member names, labels, paths
  and attribute values go through `util/markup.literal`, in messages, status
  lines, progress descriptions and tree labels alike. It escapes as
  `rich.markup.escape` does, but a trailing backslash prints once whatever
  follows. Never write brackets around a value in a template
  (`obs\\[{literal(column)}]`): a value with an unclosed `[` closes into a
  tag there; escape the whole `obs[column]` instead. Help text is markup
  too: a literal `[` there is `\\[` in the source, which the docstring holds
  as `\[`. `literal` also shows control characters (C0, DEL, C1) as
  escapes such as `\x1b` and `\n`, since in a name a store's author chose
  they would steer the terminal. Text written without Rich (`ls --plain`)
  goes through `util/markup.visible`, which does only that.
- **Open an untrusted image through `formats/image.open_image`**, naming
  the formats the docs list: `IMPORT_FORMATS` for `import image`, PNG for
  Space Ranger's tissue images (`conversion/spatial.open_tissue_image`).
  Left to itself, Pillow picks a decoder from the file's first bytes among
  all of its plugins, whatever the file is called, and some of them hand
  the file to another program.
- **Zarr outputs keep the source's version.**
  - Pass `zarr_format=` to `open_store`. Without it zarr-python writes v3, and a
    v2 input gets silently upgraded.
  - Commands read the source's version from `Store.zarr_format`.
  - `concat` uses the version its Zarr inputs share.
- **Outputs keep the source's index dtypes, chunking and compression.**
  Changing them is `recast`'s job, or that of an explicit flag. Zarr v3
  shards are kept too: `fit_chunks` clamps them with the chunk, and given
  `itemsize` cuts a unit too large to hold along its rows.
- **Write a streamed output through `storage.RowWriter`**, and `flush()` it
  after the last block. A write to part of a Zarr shard rewrites the whole
  shard, and to part of a chunk Zarr keeps no cache, so writing a `--chunk`
  block at a time straight into the array costs a unit per block.
  `_growable_like` returns one for a sparse matrix's `data` and `indices`.
  A converter creates an array it fills a block at a time with
  `formats/table.create_rows` (zarr's own chunks, cut to what `RowWriter`
  holds), and gives it text in the array's own dtype (`as_stored`).
- **Keep an inner merge inside one staged transaction.** `core/subset`
  exposes `plan_subset` and `write_subset` for already-open roots. Inner
  joins supply `core/inner.FrameSubset` to stream frame values and keep
  selected positions in named scratch; never call the staged subset command
  inside another writer or gather a selected dataframe column whole.
  `check_frames` measures every frame's widest text value before the output
  exists, refusing one over `TEXT_BYTES`; text blocks are cut to that width.

- **CPU work goes through `util/workers`.** Configure one run per command
  (`@_with_workers` with `_threads_option()`, never in an option callback);
  workers never read or write HDF5. `ordered_map` requires a conservative
  `task_bytes` bound for input, workspace and result. Reservations share one
  command budget and remain held while results wait or are being consumed.
  Close the iterator on early exit, and do not retain yielded blocks.
  Matrix Market parsing stays on the caller: on workers, each span's
  arrays allocated and freed on several threads at once made `import
  sparse` 4 to 7 times slower on a busy farm node. A block's spans are
  gathered into one triple, since the bucket scatter writes once per
  bucket a triple reaches. Only a gzip export formats on the workers:
  plain text gains little there and is formatted on the caller. Formatters
  preserve the containing block's float format when splitting tasks. A
  gzip text worker returns a complete member; only the caller writes it.

- **Keep sparse read size separate from sorting workspace.**
  `storage.entry_read_size` gives source reads a 32 MiB floor. Its
  `entry_bytes` is an entry's peak across the reads: every array still
  held, plus both copies of one being converted (`storage.widened_bytes`:
  int32 indices widened to int64 hold 12 bytes, not 8). Do not pass that
  larger size to transpose/CSC scatters, sorts, bucket planning, bucket
  reads or the cast check's casts and masks, which work a `--chunk` at a
  time. CSR concat keeps whole rows for canonical sorting and separately
  bounds empty-row counts.

## Tests

- `tests/conftest.py::new_store` is parametrised over `h5ad`, `zarr2` and
  `zarr3`. Write element-level tests against it, so one test body covers all
  three backends.
- CLI tests use a module-level `CliRunner`. Strip ANSI codes and collapse
  whitespace before matching messages: `FORCE_COLOR` brings the codes back,
  and help text and stdout's trees wrap at Rich's width. The CLI test files
  define an `_out(result)` helper for this.
- Correctness is checked against an oracle: anndata reads back what we write,
  and scipy checks `recast`. Self-consistency alone is not accepted.
- `tests/test_performance.py` guards complexity by **counting** elements and
  bytes read through hooks on h5py and zarr (`tests/perf_counters.py`). It never
  uses a clock. A change that adds reads per row or per group will fail it.
  - The same hooks count bytes: the largest single read (the block a loop
    holds), and the whole chunks and shards each read decodes and each write
    encodes.
  - `perf_counters.peak_rss(argv)` runs `adata` in a fresh interpreter and
    returns the peak memory it added. The memory guards grow the input
    along n_obs and n_var and assert the peak is a small share of it.
  - `tests/perf_fixtures.py` builds stores as anndata writes them: every
    layout, h5ad, Zarr v2 and anndata 0.13's sharded Zarr v3.
- `tests/test_docs_are_accurate.py` parses every `adata …` line in the README,
  `docs/` and the `--help` examples, and checks it against the real Click tree.
  A new or renamed option has to be documented correctly in
  `docs/reference/commands.md`. A new command also needs a section there, an
  entry in the table of contents and a mention in the app help. The same file
  checks that relative links name a page and an anchor that exist, that
  every page has `title` front matter and a `parent` that exists, and that
  every test file has a row in `docs/reference/testing.md`'s map.
- House style:
  - test names read as sentences
    (`test_a_failed_selection_keeps_an_existing_output`);
  - a regression test's docstring says what used to go wrong;
  - comments explain *why*.

## Documentation

The site (<https://cellgeni.github.io/adata-cli/>) is Just the Docs, built by
GitHub Pages from `docs/` on `main`. `docs/developers.md` covers the same
ground as this file, for people; keep the two in step.

- Every page needs `title` and `nav_order` front matter, and `parent` (plus
  `grand_parent` under `reference/formats/`) to appear in the sidebar.
- Link between pages as relative `page.md`. Pages are served at `/page/`, so
  any other relative link breaks: use an absolute URL.
- A page that moves keeps its old URL with `redirect_from`.
- `reference/commands.md` keeps one `## \`cmd\`` section per command. What a
  format maps to and its own flags go on its page in `reference/formats/`.
- To preview: `cd docs && bundle install && bundle exec jekyll serve`.

## Status

`STATUS.md` records what has been released, what is in progress (with its
decisions and steps), follow-ups noticed along the way, and the next
candidates. Update it as work moves: tick steps when they are done, and move
an item to Released when its tag is out.

## Releases

- `main` is what is released, and most pull requests go to it. `dev`
  gathers larger work ahead of a release (0.17.8's reached `main` through
  `release/0.17.8`), and is brought up to date by merging `main` into it.
- Use a branch `release/X.Y.Z`.
- Set the version in `pyproject.toml` and in the `pyadata-cli` entry of `uv.lock`.
- Add a `## X.Y.Z` section to `docs/changelog.md` (the root `CHANGELOG.md`
  only points there), in its style, written for someone deciding whether to
  upgrade. Each section has these parts:
  - A summary paragraph: what the release is for and what a user will
    notice, in at most three sentences. It names no flags and lists no
    fixes; those belong in the entries.
  - If a change can break someone's command, script or output, a
    `**Needs attention:**` line follows the summary, then a list with one
    item for each such change.
  - Whichever of `### Added`, `### Changed` and `### Fixed` apply (0.7.1 has
    only `Fixed`; an empty section is left out).
  - Under those headings, entries that start with a bold one-line lead (the
    change a user sees) and an issue link. One or two sentences follow: what
    the user saw before, and what happens now. Give a number only when the
    number is the point (a speedup, a memory peak).
  - No internals: no module or class names, no scratch layouts, no HDF5 or
    Zarr mechanics. The issue or pull request holds those.
  - Many small fixes in one area become one entry: a lead naming the outcome
    and every link, then one-line sub-bullets. Group them by what a user
    touches (a command, a format), not by module.

  `test_release_pipeline.py` caps the words in each part, from 0.17.0 on:
  70 for the summary, 35 for each Needs attention item, 60 for an entry's
  own text and 30 for a sub-bullet.
- Merge the release branch, then tag the merge with no `v` prefix. The tag
  triggers `publish.yml`, which:
  - checks that the tag is on `main`, matches pyproject and has a changelog
    section, tests (`tests.yml`, including a build and smoke test of the
    Docker image), builds and publishes to PyPI once the maintainer
    approves. If the tests fail or a check does not pass, nothing is
    published;
  - then, side by side, calls `quay-on-tag.yml` and creates the GitHub
    release with the changelog section as its notes, each wrapped paragraph
    joined into one line (a failed image does not hold the release back).
    Every step `quay-on-tag.yml` runs before Quay's login is one of
    `tests.yml`'s `container image` job's, word for word, so every pull
    request has run it: one build of
    linux/amd64 and linux/arm64, with an SBOM and provenance, into a
    registry of the job's own, then `.github/scripts/smoke-image.sh` on each
    platform. Only then does it log in to Quay, with the `quay`
    environment's secrets on stdin, and copy that index, by the digest that
    ran, to `quay.io/cellgeni/adata-cli`. `:latest` and GitHub's Latest move
    only to the highest `X.Y.Z` tag. Don't create the release by hand: that
    step was missed from 0.12.0 on, and releases had to be backfilled;
  - last, starts `benchmark.yml`, which reruns `benchmarks/`, pushes the
    results (`docs/reference/benchmarks.md` and
    `docs/benchmarks/<tag>.json`) to a branch `benchmark/<tag>`, and appends
    a summary to the release notes. Open the pull request that its run's
    summary links, and merge it before the next release, whose "vs
    previous" and history read `docs/benchmarks/` on `main`. The job that
    measures has a read-only token; the one that pushes installs nothing.

  One `Publish` run goes at a time, and a run that has started is never
  cancelled. GitHub keeps one more run waiting and cancels it when another
  arrives, so push one tag at a time. Every job has a timeout.
- The gate is in the repository's settings, since a workflow runs as the
  tagged commit has it: a ruleset lets only an admin push a tag, and the
  `pypi` and `quay` environments take only `X.Y.Z` tags, `pypi` after the
  maintainer's approval. Quay's secrets belong to the `quay` environment.
  The tag-on-`main` check catches mistakes.
- A manual `Publish` dispatch to `testpypi` publishes there alone, from
  `main`, a `release/*` branch or a tag (the `testpypi` environment's rule).
  One to `pypi` publishes, pushes the image and creates the release, only
  when run from a tag; from a branch it fails.
- Workflows pin third-party actions by commit SHA, with the version in a
  comment, and pass tags and inputs to scripts through `env:`.
  `tests/test_release_pipeline.py` and the `workflow lint` job check both.
  Dependabot (`.github/dependabot.yml`) proposes new pins monthly, for the
  actions, `uv.lock` and the image's base. Vulnerabilities are reported
  privately (`SECURITY.md`).
- Two pins move by hand. The image's Debian packages come from a dated
  snapshot of Debian's archive (`DEBIAN_SNAPSHOT`), pinned to their
  versions there, so a release's image can always be built again, but
  Debian's fixes arrive only when the snapshot and the versions move
  together, as the Dockerfile says. And the `uv_build` range in
  `pyproject.toml`, which must hold the uv the workflows install and the
  image's base's uv, so each builds the package with its own backend
  (`tests/test_packaging.py` says when it does not).
- `docs/reference/benchmarks.md` is generated. To change its wording, edit
  `benchmarks/page_template.md`.

Raw HDF5 compression is confined to `storage/deflate.py`. Streaming writes
use `RowWriter`, or `deflate.put_block` for an aligned rectangular block.
Only complete eligible chunks use raw writes; preserve the h5py fallback
for partial writes and unsupported filters or datatypes. Keep raw writes
visible to `tests/perf_counters.py` through `deflate.write_chunk`.
