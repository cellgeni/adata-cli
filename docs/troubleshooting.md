---
title: Troubleshooting
nav_order: 5
---

# Troubleshooting
{: .no_toc }

Find the message you got, then the fix. A refusal or failure is one line on
stderr starting `Error:`, and ends the command with exit code 1; a usage
error (an unknown option, a missing argument, an input that does not exist)
is the argument parser's own message, in a box, with exit code 2. Messages are shown
here with real paths replaced by short ones.

1. TOC
{:toc}

## Before anything is written

Every command resolves its selection, checks its casts and plans its outputs
before it creates anything, so after one of these errors there is nothing to
clean up, and an existing output is untouched.

### `Cannot tell what format 'x' is. Pass --from, one of: ...`

`convert` recognises its input by content, and this file matched no format it
reads. Check that the path is the file or folder you meant: a 10x MTX input is
the folder holding `matrix.mtx`, not the file, and a Parse input is the run,
sample or `DGE_*` folder. If it is one of the formats listed, `--from` names it.

Two variants say more:

| Message | Fix |
|---|---|
| `'x.h5' is HDF5, but no format this reads: pass --from hdf5 with --dataset-key to read one of its datasets as X.` | A plain HDF5 file, not a 10x matrix: see [HDF5 matrices](reference/formats/hdf5.md) |
| `'matrix.mtx.gz' is a single Matrix Market file, which convert does not read on its own` | Give the folder holding it with its barcodes and features, or use `adata import sparse` to put the matrix into a store |

### `Cannot tell the output format from 'x'. Use a known extension or pass --to`

The output's extension picks its format. Use `.h5ad`, `.zarr`, `.h5`, `.loom`
or `.h5mu`, or `--to 10x-mtx` for an MTX folder, which has no extension.

### `--to loom contradicts the output's extension, which means h5ad`

`--to` and the extension disagree, and the extension is what picks the
backend. Rename the output, or drop `--to`.

### `cellbender can be read but not written.`

Some formats are import-only: CellBender, Parse, text tables, HDF5 matrices
and pycisTopic pickles. [Formats](reference/formats/index.md) has the full
read and write table.

### `Cannot convert loom to 10x-h5 directly`

AnnData is the hub: convert to `.h5ad` first, then from that to the other
format.

### `--layer does not apply when converting 10x-h5 to h5ad.`

A flag that the conversion would ignore is refused rather than ignored. Each
format's own flags are on its page under [Formats](reference/formats/index.md);
here, `--layer` picks the matrix to *export*, so it applies from `.h5ad` to
`.h5`, not the other way.

### `X: float64 -> int32 is lossy: 2 of 2 values (100.00%) do not round-trip, largest change 0.7. Pass --force to convert anyway.`

`recast` cast every value and cast it back, and some changed: fractions cast
to an integer, or values beyond the new type's range. Pick a wider dtype, or
pass `--force` if the loss is what you want. See
[Change dtype, layout or density](guides/recast.md).

### `X would grow from 800 MB to 6,400 MB (8.0x). That is above the 4x limit; pass --force if it is what you want.`

Densifying a sparse matrix would more than quadruple it. `--force` writes it
anyway; check the size first.

### `int32 cannot hold this matrix's offsets: indptr must reach ...`

The matrix has more nonzeros than int32 can count. Keep `--indices-dtype
int64`.

### `Output path is the input: data.h5ad. Use --inplace to replace it`

Reading a store and writing it at once would destroy it: a Zarr store opened
for writing is emptied before a single element has been read. Use `--inplace`,
which writes beside the source and swaps the result in at the end, or give
another output path. `split` says `Choose another --output-dir`, and `export`
says it of a file named after the input or inside a Zarr input.

The output can be the input under another name: a symlink, a hard link, or,
on macOS and Windows, the same name in another case (`Data.h5ad` and
`data.h5ad` are one file there).

### `Give --output/-o or --inplace, not both: --inplace replaces the input.`

`--inplace` rewrites the source and `-o` names a new store; pick one. Before
0.17.4 `-o` was silently ignored and the source rewritten.

### `'results' is a directory, not a Zarr store: refusing to replace it.`

A store output replaces an existing store, never a folder of other files.
`subset -o` names the store to write, not a folder to write it into (that is
`split -o`). Name a file such as `results/subset.h5ad`. A file that is not
HDF5 is refused the same way (`... exists and is not an HDF5 file or a Zarr
store`), and `export` refuses a folder or a store as its output file. An
empty folder may be replaced.

### `No obs selected: none of the names in 'barcodes.txt' is in the store's obs index. Nothing was written.`

The name list matched no row. The usual cause is a suffix: Cell Ranger's
barcodes end in `-1`, and a list without it matches nothing. Compare a few
names with `adata export dataframe data.h5ad obs --columns _index --head 5`.

### `Not enough free space for 'out.h5ad': it needs about 12.3 GB and /scratch has 4.1 GB free.`

Checked before writing an HDF5 output, because a disk that fills part way
through an HDF5 write can stop the process inside the HDF5 library
(`Aborted`, or a segmentation fault after the `Error:` line), with no chance
to clean up. Free some space, or write to another filesystem. A Zarr output
is not checked: running out of space there is an ordinary error.

The size is an estimate from the source's size on disk (see
[Writing outputs](reference/commands.md#writing-outputs)). If it is wrong,
for instance because the output compresses better than the source, pass
`--no-space-check`. The check sees the filesystem's free space, not your
quota: on a cluster's scratch space the quota can run out first, and `lfs
quota` or `quota` shows how much of it is left.

### `'out.zarr' already exists. Pass --overwrite to replace it.`

`convert` does not replace an existing output unless asked; `create` takes
`--force` for the same. The old output is replaced only once the new one is
complete.

### `var has no feature ids ... which a 10x matrix records for every feature. Pass --force to write placeholders`

A 10x export needs an id and a type per feature, read from `var["gene_ids"]`
and `var["feature_types"]` or the columns `--gene-ids-column` and
`--feature-types-column` name. Point the flags at the right columns, or pass
`--force` to write the var names as ids and `Gene Expression` as the type.

### `Cannot concatenate 'X': inputs use csc_matrix, csr_matrix.`

Every input's `X` (and each layer) must have the same encoding. The message
gives the `recast` command that converts an input to match; run it on the odd
ones out.

### `Column(s) clster not found in 'obs'. Available: ...`

A query named a column the axis does not have; `split --by` says the same as
`Column 'clster' not found in 'obs'`. The message lists the columns there are;
names are case-sensitive.

### `The obs query matched no rows.`

Nothing to write, so nothing is written. Check the values with `adata export
dataframe data.h5ad obs --columns cluster`. Text compares exactly, case
included; numbers and booleans compare by value (`n == 1` matches `1.0`,
`flag == true` matches `True`). See [Query expressions](reference/query.md).

### `Column 'total_counts' holds numbers, so it compares with a number, not 'zero'.`

A number column is compared by value, so the value has to be a number; a
boolean column likewise takes `true` or `false`. A typo used to make `!=`
keep every row. To select missing values, compare with `nan`.

### `Unknown operator at '= A': use ==, !=, <, <=, > or >=.`

Equality is `==`. A value that holds `=`, `!`, `<`, `>`, a comma, a space or
a parenthesis is quoted: `label == "a=b"`.

### `Operator '>' needs a number, but got 'high'.`

The ordering operators compare numbers. For text, use `==`, `!=` or `in`. See
[Query expressions](reference/query.md).

### `First dimension mismatch: input has 2000 rows, but obs has 2688 cells.`

`import` checks an array's length against the axis its path implies:
`obsm/...`, `obsp/...` and obs's columns against obs; `varm/...`, `varp/...`
and var's columns against var; `X`, layers and `raw/X` against obs (and
their columns against var, or raw's variables); `raw/varm/...` against raw's
own variables. The input belongs to another store, or is transposed.

### `Row count mismatch: input has 2 rows, but raw has 4 variables.`

A table imported as a whole frame has a row for each of the frame's: obs's
cells, var's features, or for `raw/var` raw's own variables, which are
usually more than var's. So has an array imported as a column of `raw/var`,
or of a frame elsewhere, such as one in `uns` (`... but 'uns/table' has 4
rows.`). A column of obs or var is measured as their other entries are
(above).

### `'obs' must hold a dataframe; writing an array there would leave a store anndata cannot read.`

`import` writes one element, and some paths fix what kind it must be: `obs`
and `var` are dataframes, and `obsm`, `layers` or `uns` hold one element per
key. Name the entry instead, such as `obsm/X_pca` or `uns/params`, or use
`import dataframe` for a table. See [Commands](reference/commands.md#import).

### `'variance_explained' is outside the AnnData layout, whose top level holds only X, obs, var, obsm, varm, obsp, varp, layers, uns and raw`

anndata hands every element at a store's top level to `AnnData()`, so it
cannot read a store holding one it does not know. Put the element in `uns`,
such as `uns/variance_explained`, which holds anything.

MuData's own groups, `mod`, `obsmap` and `varmap`, are refused the same way
in a store that is no MuData, by every import, `import dict` included. The
message then adds `'mod' belongs to a MuData store, and this is none.` In a
MuData store, such as an `.h5mu`, they are written as before, such as
`mod/rna/uns/params`.

### `tissue.png is not a PNG, JPEG or TIFF image.`

`import image` reads those three formats, by what the file holds rather
than by its name. Convert the image to one of them first, or keep it
outside the store.

### `Cannot subset obsm/ragged: it is a group encoded as awkward-array, which subset cannot narrow.`

`subset` and `split` narrow every element to the rows kept, and this one
they cannot (an awkward array, or a matrix that is not 2-D). Nothing is
written. Drop the element from a copy first, or subset it with anndata.

### `Provide at least one of --obs, --var, --obs-query or --var-query.`

`subset` with no selection would copy the store. Use `convert` to copy, or add
a selection.

### `obj.pkl: the pickle ..., which a pycisTopic object's never does, so it is not read.`

The pickle names, calls or holds something a pycisTopic object's pickle
never does: a function outside what such an object holds, an array, matrix
or table that is not well formed, or a length (of a `range`, an index, an
empty array) longer than the file itself. Nothing in it was run, and
nothing was written. A pickle that pycisTopic saved is not refused; if
yours was, please
[report it](https://github.com/cellgeni/adata-cli/issues) with the message.

### `obj.pkl: path_to_fragments names the sample 's/1', which an h5ad or Zarr store cannot hold as a key: ...`

Each sample's fragment file is written under the sample's name, and HDF5
and Zarr read `/` in a name as a path. A column label like that is renamed
with a warning, but a sample is not: cell_data's `sample_id` and the cell
names would no longer match the renamed key. Rename the sample in pycisTopic
(in `path_to_fragments`, and in `sample_id` and the cell names to keep them
matching), save the object again, and convert that.

## Visium and Xenium

These are refused before anything is written too.

### `12 of the matrix's 2,702 barcodes have no row in spatial/tissue_positions.csv (the first is 'AAAC...-1')`

The positions and the matrix come from different runs, or the positions
were edited. Every spot of the matrix needs a position; spots in the
positions but not the matrix are fine. A Xenium cell missing from
`cells.csv.gz` is refused the same way, as is a Visium HD cell with no
outline in `cell_segmentations.geojson` (named there by its integer
`cell_id`), and so is a table (positions, cells, outlines or an analysis
table) with a row for none of the matrix's barcodes. An `analysis/` folder
copied in from another run is refused this way; move it out of the folder
to convert without it.

### `tissue_positions.csv: pxl_col_in_fullres holds values that are not numbers.`

A coordinate, centroid or projection column holds text. Missing values are
fine (they become NaN); a word is not. The file has been edited, or is not
what its name says.

### `This Visium HD output has no 2 µm bins; it has 8 µm, 16 µm. Pick one with --bin-size.`

`--bin-size` names a folder under `binned_outputs/` (`square_002um` for 2).
Space Ranger writes 2, 8 and 16 µm bins, but a copied or trimmed output may
hold fewer; the message lists those there are.

### `outs has no segmented cells: --cells reads the segmented_outputs/ folder Space Ranger 4 writes for Visium HD.`

Space Ranger segments cells from version 4, for Visium HD only, and only
when the run had the image it segments from. Standard Visium and Space
Ranger 3 output have bins or spots only; leave `--cells` out.

### `cell_segmentations.geojson: feature 1234 is not valid JSON (Expecting ',' delimiter).`

The GeoJSON was cut short, usually by a copy that did not finish. Copy it
again from the Space Ranger output.

### `spatial/tissue_hires_image.png is not a PNG image, as Space Ranger writes them; --no-images converts the folder without the images.`

The tissue images are read only as PNG. The file was replaced, or saved in
another format under the PNG's name. Put Space Ranger's own image back, or
convert with `--no-images`.

### `This matrix holds 2 libraries (A1, B1), as spaceranger aggr writes`

An aggregated matrix's spots come from several slides, with no one image to
place them on. Convert each library's own `outs/`, and `adata concat` the
results if you need them together.

### `... has filtered_feature_bc_matrix/ as a Matrix Market folder but no filtered_feature_bc_matrix.h5`

The positions are read only beside the `.h5` matrix. Convert the folder with
`--from 10x-mtx` for the counts alone. A Xenium bundle with only
`cell_feature_matrix/` says the same.

### `... has no cells.csv.gz. It has cells.parquet only, which is not read yet.`

Xenium writes `cells.csv.gz` beside `cells.parquet` in every version so far;
a bundle trimmed to Parquet cannot be read yet.

### `--unfiltered does not apply when converting xenium to h5ad.`

Xenium has one matrix. `--unfiltered`, `--library-id` and `--no-images` are
Visium's.

### `10,225 bins have no clusters, X_umap or X_pca in analysis/; they are left empty.`

A warning, not a refusal. Space Ranger's own analysis leaves out Visium HD
bins with no counts, and analyses only the filtered spots or bins, so with
`--unfiltered` the rest have none either. Those rows get no cluster and NaN
in `obsm["X_umap"]` and `obsm["X_pca"]`; filter on
`adata.obs["graphclust"].notna()` to keep the analysed ones. Tables that
lack different rows warn apart.

## Leftovers from an interrupted run

### `'out.adata-tmp.h5ad' already exists, probably left by an interrupted run. Check what it holds, remove it, and try again.`

A run was killed outright, by the out-of-memory killer (SIGKILL), before it
could clean up, or the HDF5 library stopped it when the disk filled. A
scheduler's time limit or `scancel` sends SIGTERM first, which cleans up and
leaves nothing. Commands write to `out.adata-tmp.<ext>` and rename it into
place at the end, moving an existing output aside to `out.adata-old.<ext>`
first, and sort entries that arrive out of order through scratch beside it.
When there are several, as after a `split`, the message lists them all:

- **`*.adata-tmp.*`** is always incomplete. Delete it.
- **`*.adata-old.*`** is the previous output, left because the run died
  between the two renames. If the output itself is missing, rename the
  `adata-old` store back to it; otherwise delete it.
- **`out.h5ad.adata-scratch-*.h5`** is the run's scratch, entries on their
  way into a matrix and never part of any output. Delete it. Before 0.17.11
  it was hidden, as `.adata-*.concat-scratch.h5` or
  `.adata-*.transpose-scratch.h5`, and no message named it: look for those
  beside outputs of runs killed outright.

{: .important }
The command refuses rather than deleting any of them itself, since an `adata-old`
store may be the only copy of your data. See
[Pipelines and containers](guides/pipelines.md#outputs-appear-whole-or-not-at-all).

### `'out.h5ad.adata-lock' exists: another adata run (process 4242 on node7) is writing 'out.h5ad', or was killed before it could clean up.`

Each run claims its outputs with a lock file while it writes, so two runs
cannot write the same output at once. If another run is writing it (a
pipeline's retry while the first attempt still runs, a duplicated array
task), wait for it or write elsewhere. A lock left by a run killed on the
same host is taken over without asking; this message means the run is alive,
or ran on another host, where it cannot be checked. If it is no longer
running, delete the lock and run again: any `adata-tmp`, `adata-old` or
`adata-scratch` file it left is then reported, as above.

### `'out.h5ad.adata-lock' was left by a run that is no longer alive (process 4242 on node7), and another adata run is taking it over or has done so: ...`

Several runs started on an output whose last run was killed, as a
pipeline's retries do. One run at a time takes the dead run's lock over,
holding `out.h5ad.adata-lock.takeover` for the few steps that takes, and
the others give way: the lock is that run's now, and it is writing the
output. Do not delete the lock; wait for that run, or write elsewhere.

A run killed in those few steps can leave `out.h5ad.adata-lock.takeover`
behind. The next run that has to take that lock over is then refused, and
the message names that file as well. Once no adata run is writing the
output, delete both and run again.

### `Could not finish writing 'out.adata-tmp.h5ad': ...`

The last write, made as the store is closed, failed: usually a full disk or
quota, sometimes a network filesystem dropping out. The incomplete store was
removed and the existing output, or with `--inplace` the source, is
untouched. Before 0.17.4 this error was swallowed and the unreadable store
renamed into place with exit code 0.

## Zarr

### `'data.zarr' is refused: obs/_index names the 'pickle' codec, which runs code when a chunk is decoded.`

The store tells zarr to decode one of its arrays with numcodecs' `pickle`
codec, and unpickling a chunk runs whatever code its author put there.
anndata never writes it. Do not open the store with zarr-python or anndata
either: they decode it as asked. A codec named `json2`, `msgpack2` or one
adata does not know is refused the same way, as `... names the codec
'json2', which adata does not decode`. An array zarr reaches without
listing it is refused only when it is read, and the message cannot name it:
`A Zarr store is refused: one of its arrays names ...`. The codecs adata
reads are listed in the [Zarr specification](reference/spec-zarr.md#codecs-read).

If the store is your own, from a pipeline that once wrote text with that
codec, rewrite the array with `numcodecs.VLenUTF8()` in Python, where you
trust what runs, and adata reads it.

### `'data.zarr' is refused: uns/extra is a link to a folder, which a copy does not follow, as it can lead out of the store.`

`import` copies a Zarr store as its files, reading a link through where it
is one of the files zarr reads, and keeping any other link as it is; a link
to a folder could lead anywhere, the whole disk for a link to `/`, so it is
not followed. Replace the link with the folder it points at (`cp -RL`), or
convert the store, which reads its elements rather than its files:
`adata convert data.zarr -o copy.zarr`.

### `'data.zarr' is refused: X/0.0 is a link to ..., which does not exist, where zarr reads a file of the store.`

A chunk or a metadata file of the store is a link to nothing: in a datalad
or git-annex dataset, content that was never fetched. zarr reads a missing
chunk as fill values, so a copy would carry zeros where the data should be.
Fetch it first (`datalad get data.zarr`, `git annex get data.zarr`, `dvc
pull`).

### `'data.zarr' is refused: X/c/0/0 is a link where the array X keeps its chunks, and its metadata does not say which files those are`

The array's metadata names a chunk grid or a chunk key encoding zarr does
not have, so which of its files are chunks, to be copied as the files they
point at, cannot be told. zarr cannot read that array either; fix its
`zarr.json` (or `.zarray`) where it came from.

### anndata cannot open a Zarr store `adata` wrote

A Zarr store written from an input that is not Zarr is v3, which anndata
reads from 0.12 with zarr-python 3. For an older anndata, write v2:

```bash
adata convert data.h5ad -o data.zarr --zarr-format 2
```

A Zarr source keeps its own version, so this arises from any input that is
not Zarr (an `.h5ad`, a 10x matrix, a loom, ...), and from `concat` of Zarr
inputs of different versions.

### A member added by another tool does not show in anndata

anndata reads a Zarr store's consolidated metadata, an index of every member
written at the root, and a tool that adds a member without rewriting it
leaves the member invisible. `adata` rewrites the index whenever it closes a
store it wrote; for a store another tool changed, run
`zarr.consolidate_metadata("data.zarr")` in Python.

## Memory and speed

### The command was killed for running out of memory

Lower `--chunk`: a dense block holds `--chunk` × n_var values, 1,024 rows by
default. Some things are held whole by design: obs and var columns, an
image (`export image`, `import image`, and the tissue images of a Visium
conversion, which `--no-images` leaves out), a JSON document (`import dict`,
`export dict`), a pycisTopic pickle, which cannot be read in part, and the
matrix `--in-memory` asks for. Writing an output a whole shard or chunk at a
time holds at most 8 MiB more (128 MiB across `split`'s outputs), and about
four times a shard while it is encoded. See
[Pipelines and containers](guides/pipelines.md#memory-and---chunk).

### It is slow on a Zarr store anndata 0.13 wrote

anndata 0.13 writes Zarr v3 sharded: a whole array in one shard file,
inner chunks of a kilobyte (with zarr 3.1) inside. Until 0.17.6, `subset`,
`split`, `concat`, `recast` and `convert` rewrote a whole shard for every
block they wrote and read its index again for every block they read,
hundreds of times slower than the same data as `.h5ad`. They write each
shard once now, keep each index once read, and keep the source's shards on
output. To cap what writing a shard whole holds, a shard whose rows come to
more than 8 MiB is cut along its rows. See
[Writing outputs](reference/commands.md#writing-outputs).

### `A loom holds its matrices dense: 54.0 GB to compress and write. It is written, but may take a while`

A loom has no sparse matrices, so a sparse store's zeros are all written.
Chunks of zeros compress to almost nothing, but writing them takes time. If
the reader can take `.h5ad`, `.zarr` or a 10x `.h5`, use that instead.

### It is slower than loading the file with anndata

For data that fits in memory, it often is: streaming trades time for memory.
[Benchmarks](reference/benchmarks.md) publishes the rows where the baseline
wins alongside those where it loses.

## Installing

### `ModuleNotFoundError: No module named 'click'` from `adata convert`

0.7.0 to 0.17.2 imported click, which typer stopped installing in 0.26, so
`convert` crashed on any new install of them. Where click was installed
anyway, they refused every convert with `... cannot be combined with
--inplace, --all, --dtype, --indices-dtype, --layout` instead. 0.17.3 fixes
both: `pip install -U pyadata-cli`. To stay on an older release, install
`'typer<0.26'` beside it, which brings the click it expects.

## Optional extras

### `Reading a pycisTopic pickle needs pandas and scipy, which rebuild its tables and matrices: pip install 'pyadata-cli[pickle]'.`

pandas and scipy are not dependencies of `adata`; the `pickle` extra adds
them, and only pycisTopic pickles need them. The container image has them.

### `Reading Visium HD positions needs pyarrow, which reads its Parquet tables: pip install 'pyadata-cli[spatial]'.`

Visium HD records where each bin sits only as Parquet. The `spatial` extra
adds pyarrow, which only Visium HD needs; the container image has it.

## Reading the output elsewhere

### anndata warns `OldFormatWarning`

An element has no encoding metadata, which is how anndata 0.7 wrote stores,
and anndata read it with its legacy reader. The data is read correctly. If
`adata` wrote the store from a current source and anndata still warns, that
is a bug: please [report it](https://github.com/cellgeni/adata-cli/issues).

### anndata 0.8 to 0.11 fail with `No read method registered for ... nullable-string-array` (or `null`)

anndata reads a `nullable-string-array` from 0.11 and a `null` from 0.12.
`adata` writes either only where its input held one: anndata 0.13 under
pandas 3 writes every text column as a `nullable-string-array`, and anndata
0.12 and later write a `None` in `uns` as a `null`. A store derived from such
a file keeps them. To give it to an older anndata, write it again from
anndata 0.13 with `anndata.settings.allow_write_nullable_strings = False`,
and without the `None` values in `uns`.

### Genes are named by id, not by symbol

10x, MTX, Parse and loom imports name features by gene id, which is unique,
with the symbols in a var column. `--var-names gene_symbols` names them as
scanpy does, and `--make-unique` suffixes the symbols that repeat.

### A tool wants floats, and `X` holds integers

Imports keep Cell Ranger's integer counts, where scanpy makes them float32.
`adata recast out.h5ad X --inplace --dtype float32` converts them.

## Warnings worth reading

Warnings go to stderr, one line each starting `Warning:`, and do not change
the exit code. That holds for a warning from Python or a library too, which
is printed without the source file and line Python adds.

| Warning | Meaning |
|---|---|
| `N of the M obs names in 'keep.txt' match no obs row: 'c9', ...` | Names in a `--obs` list the store does not have were skipped; the first ten are shown |
| `2 null values were left out, as anndata leaves out None: uns/params/x, ...` | `import dict` wrote every key but those holding `null`, which anndata 0.8 to 0.11 cannot read |
| `'uns/m' has 3 missing values, written as NaN, so the array is float64.` | `export array` of a nullable array: a `.npy` has no mask |
| `5 NaN or infinite values are written as null, since JSON has no number for them.` | `export dict`: JSON has no `NaN` or `Infinity` |
| `obs names are not unique across inputs. Pass --index-unique to disambiguate them.` | `concat` inputs share barcodes; `--index-unique -` appends each input's key |
| `'convert' with --dtype is deprecated and will be removed in 1.0.0; use 'recast' instead.` | The command ran as `recast`; change the script before 1.0.0 |
| `the 'h5ad' command is deprecated and will be removed in 1.0.0; use 'adata' instead.` | The command was renamed in 0.5.0 |
| `'info' is deprecated and will be removed in 1.0.0; use 'view' instead.` | `info` is now `view` |
