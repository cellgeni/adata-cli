---
title: Commands
parent: Reference
nav_order: 1
redirect_from:
  - /COMMANDS.html
---

# Command reference

Every command takes a `.h5ad` file or a `.zarr` directory; the backend is
detected from the path. Results go to **stdout** and status to **stderr**, so
output pipes cleanly:

```bash
adata export dataframe data.h5ad obs 2>/dev/null | head
adata ls data.h5ad -1 | grep spatial
```

When what reads a command's results stops early (`| head`), the command ends
quietly, with exit code 0. Names from a store print as the store spells
them, but for control characters (a newline, a tab, an escape), which print
as escapes such as `\n` and `\x1b`: a name cannot break a line, or reach the
terminal as a command. A warning is one line on stderr starting `Warning:`,
Python's own warnings included.

Text is read a block at a time, as everything else is, and each value costs
its own length, not that of the longest value in its block. Text a file
stores at a fixed width (bytes of one declared length, as Cell Ranger writes
it) costs that width for every value read, however short the value or well
the file compressed it. `export dataframe`, `export array`, `concat`, the
queries and labels of `subset` and `split`, and `convert` read such text as
many rows at a time as 64 MiB (67,108,864 bytes) holds at that width, and
refuse a dataset stored wider than that a row, or in chunks holding more (a
read unpacks a whole chunk, whose shape the file chooses), naming it and its
file. Two reads still go by rows alone: `subset` and `split` copying such a
column into their outputs read `--chunk` rows of it at a time, and `export
dict` reads each array whole, up to `--max-elements`. anndata writes text
at variable length, which none of this concerns.

Run `adata <command> --help` for the authoritative flag list. Each format
`convert` reads or writes has its own page under [Formats](formats/index.md).

## Table of contents

- [view](#view)
- [ls](#ls)
- [subset](#subset)
- [split](#split)
- [concat](#concat)
- [convert](#convert)
- [recast](#recast)
- [set-index](#set-index)
- [create](#create)
- [export](#export)
- [import](#import)
- [Query expressions](query.md), on their own page
- [Writing outputs](#writing-outputs): what every command that writes checks
- [Zarr format selection](#zarr-format-selection)

---

## `view`

AnnData-aware inspection.

```bash
adata view data.h5ad                  # n_obs x n_var and the top-level keys
adata view data.h5ad --tree           # a tree with each element's type
adata view data.h5ad --tree --depth 3
adata view data.h5ad obsm/X_pca       # detail for one entry
```

| Flag | Meaning |
|---|---|
| `--tree`, `-t` | Show a tree of all entries |
| `--depth N`, `-d` | Maximum recursion depth (with `--tree`) |

`info` is a deprecated alias, removed in 1.0.0.

## `ls`

Format-agnostic listing. Makes no AnnData assumptions, so it also works on
`.loom` and plain `.h5` files.

```bash
adata ls data.h5ad
adata ls data.h5ad --long             # type, shape, dtype, encoding
adata ls data.h5ad uns --depth 2      # only below a path
adata ls data.h5ad -1 | grep spatial  # bare paths, for piping
```

| Flag | Meaning |
|---|---|
| `--depth N`, `-d` | Maximum depth to descend |
| `--long`, `-l` | Show each entry's type, shape, dtype and encoding |
| `-1`, `--plain` | One bare path per line, with no tree, for piping; a control character in a name is written as an escape (`\n`, `\x1b`), so every line is one path |

## `subset`

`--threads N` selects compute workers; `ADATA_THREADS` sets the default.
See [Worker threads](#worker-threads) for CPU and memory limits.

Write a filtered copy. Select by name list, by expression, or both axes at
once.

```bash
adata subset data.h5ad -o out.h5ad --obs barcodes.txt
adata subset data.h5ad -o out.h5ad --obs-query "cluster == Cortex_2"
adata subset data.h5ad -o out.h5ad -q "n_counts > 1000 and cluster in A,B"
adata subset data.h5ad -o out.h5ad --var-query "highly_variable == True"
adata subset data.h5ad --inplace --obs barcodes.txt
```

| Flag | Meaning |
|---|---|
| `--output`, `-o` | Output path. Required unless `--inplace` |
| `--inplace` | Replace the source; the new store is written beside it first |
| `--obs` / `--var` | File of names to keep, one per line |
| `--obs-query`, `-q` / `--var-query` | Keep rows matching an [expression](query.md) |
| `--chunk`, `-C` | Rows per block, of a dense or a sparse matrix (at least 1) |
| `--zarr-format` | Zarr version to write; defaults to the source's |
| `--no-space-check` | Write even if the disk looks too small; see [Writing outputs](#writing-outputs) |

`raw/` is carried over and matched against its **own** var axis, which usually
holds more genes than the main object.

A name list keeps every row with a listed name, as anndata's
`obs_names.isin(names)` does: after a `concat` without `--index-unique` a
barcode names one cell per sample, and all of them are kept. `subset` says
how many of the names matched more than one row.

A name list is read as UTF-8, one name a line, with blank lines and the
spaces around a name ignored. A byte-order mark at its start, which Excel
and Windows Notepad write before "UTF-8" text, is dropped, as pandas drops
it. Names that match no row are named in a warning, the first ten in
sorted order and how many more there are, and the rest of the list is
kept:

```text
Warning: 2 of the 1,200 obs names in 'barcodes.txt' match no obs row: 'AAACCTG', 'AAAGATG'
```

Every element is narrowed as anndata's subsetting narrows it: layers, `obsp`
and `varp` on both their axes, `obsm` and `varm` arrays of any rank on their
first, and `obsm` and `varm` dataframes as `obs` and `var` are. A store
holding something `subset` cannot narrow, such as an awkward array in
`obsm`, is refused before anything is written.

A categorical obs or var column keeps only the categories its rows use, as
anndata's own subsetting keeps them (on an axis kept whole too), and
`uns["<column>_colors"]` keeps the colours of those categories. `split`
does the same for each output.

The selection is resolved before anything is written, and the output is
written beside its destination (`out.adata-tmp.h5ad`) and moved into place
only once complete. A query that fails therefore leaves nothing behind, and an
existing output (or, with `--inplace`, the source) is replaced only once its
successor is finished. The output path may not name the input; use
`--inplace`.

A selection that keeps no rows is refused, whether a query or a name list
that matches nothing (barcodes without the `-1` the index carries, say).
Nothing is written, and `--inplace` leaves the source as it was.

## `split`

`--threads N` selects compute workers; `ADATA_THREADS` sets the default.
See [Worker threads](#worker-threads) for CPU and memory limits.

One store per distinct value of a column.

```bash
adata split data.h5ad --by sample -o per_sample/
adata split data.h5ad --by cell_type -o clusters/ --dry-run
adata split data.h5ad --by cluster -o out/ --min-size 50
```

| Flag | Meaning |
|---|---|
| `--by`, `-b` | Column to split on |
| `--output-dir`, `-o` | Where to write the stores |
| `--axis` | `obs` (default) or `var` |
| `--min-size` | Skip groups smaller than this; one that skips every group is refused, before anything is written |
| `--suffix` | Output extension, which picks the backend (`.zarr` for Zarr); defaults to the source's, `.h5ad` or `.zarr` |
| `--dry-run` | Print the plan without writing |
| `--manifest / --no-manifest` | Write a CSV listing the outputs (default on) |
| `--chunk`, `-C` | Rows per block, of a dense or a sparse matrix (at least 1) |
| `--zarr-format` | Zarr version to write; defaults to the source's |
| `--no-space-check` | Write even if the disk looks too small; see [Writing outputs](#writing-outputs) |

Labels are sanitised for use as filenames, and a label that is a safe
filename already keeps it. Letters and digits of every script are kept, as
written in NFC (`Zürich`, `日本語`), with `_`, `.` and `-`; whitespace and
slashes become `_`, the rest of the punctuation is dropped, and a label
left with nothing becomes `NA`. A label is cut to 200 bytes (of UTF-8),
between characters, so that a file name made from it fits the 255 bytes
most filesystems allow, with room for the extension and the files written
beside an output while it is staged. Collisions get a numeric suffix: labels
that sanitise alike, labels the cut makes alike, and labels that differ only
in case (`B`, `b_1`) or in how a letter is composed (`ü` as one character
or as `u` and a combining mark), which would be one file on macOS and
Windows: `CD4`, `CD4_1` and `CD4+` give `CD4`, `CD4_1` and `CD4_2`.
`convert --split-feature-types` and `--all-samples` make their stems the
same way, and put the output's own name before them (`out.Gene_Expression.h5ad`),
which the 200 bytes do not allow for: a long output name and a label near
200 bytes can still make a name too long.
Rows whose value is missing (NaN too) go to a store of their own, `NA`, apart
from rows labelled `NA` or with an empty string (`NA_1`, ...). The manifest
lists a missing value as empty, as it lists an empty label; their stores
tell them apart.
Every store is written beside its destination and moved into place only once
all of them are complete, and the manifest is written last, so a split that
fails leaves no partial stores. An output that would land on the input is
refused, on a case-insensitive filesystem too (a label `A` beside `a.h5ad`).

Each matrix is read once for up to 128 outputs: an open HDF5 file costs
about 0.6 MB however little it holds, and each output holds rows to write
its shards and chunks whole. With more groups than that, the matrices are
read once per 128.

## `concat`

`--threads N` selects compute workers; `ADATA_THREADS` sets the default.
See [Worker threads](#worker-threads) for CPU and memory limits.

Concatenate along the obs axis, streaming each input in turn.

```bash
adata concat a.h5ad b.h5ad -o merged.h5ad
adata concat *.h5ad -o merged.h5ad --join outer --label sample
adata concat a.h5ad b.h5ad -o m.h5ad --keys a,b --index-unique - --uns-merge same
```

| Flag | Meaning |
|---|---|
| `--output`, `-o` | Output path (required) |
| `--join`, `-j` | `inner` (shared vars only) or `outer` (their union) |
| `--label` | Add an obs column recording each cell's source; a name no column can have is refused: empty, `.`, `..`, holding `/`, `_index`, `__categories`, one of Zarr's metadata files in any case, or longer than 255 bytes. So is an existing obs column's name, and, for a Zarr output, one that differs from it only in case |
| `--keys` | Names for the inputs; defaults to their filenames |
| `--index-unique` | Delimiter for suffixing obs names with their key |
| `--merge` / `--uns-merge` | `drop` (default), `same`, `unique`, `first`, `only` |
| `--fill-value` | Value for the cells of a dense matrix that an input lacks under an outer join: NaN by default, as anndata pads them; `0` gives the old fill. An integer matrix that cannot hold it becomes float64 |
| `--chunk`, `-C` | Row chunk size while streaming (at least 1) |
| `--zarr-format` | Zarr version to write; defaults to the inputs' when they agree, otherwise v3 |
| `--no-space-check` | Write even if the disk looks too small; see [Writing outputs](#writing-outputs) |

Inputs are matched by var name, so each input's var names must be unique.
Repeated names are refused before anything is written, and the error names
them; make them unique first (anndata's `var_names_make_unique()`).
`anndata.concat` refuses them too. Inputs that have variables but share none
are refused under `--join inner`; inputs with no variables at all
concatenate to n_obs × 0.

var is in the order `anndata.concat` gives it. Under `--join inner` that is
the first input's order. Under `--join outer` it is the inputs' own order
when every input has the same variables in the same order, and the union
sorted otherwise; an input with no variables has no say.

obs columns keep their dtypes: categoricals union their category sets
(numeric categories stay numeric, and anndata 0.7's categoricals are read by
label), and nullable columns keep their masks. Under `--join outer` a column
missing from one input is padded rather than dropped. Merged categories are
ordered as anndata orders them: the first input's order, if its categories
already include every input's; otherwise the union in natural order (`t2`
before `t10`, numbers by value). An ordered categorical stays ordered only
if every input has the same categories in the same order; otherwise it is
written unordered, with a warning, as anndata keeps no order either.
Missing values stay missing:

- Text with missing values (from a categorical, a nullable column, or an
  input without the column) is written as a categorical whose missing rows
  have code -1, as anndata writes it, which every anndata release reads. If
  an input already used a `nullable-string-array`, the output does too, with
  the inputs' `na-value`: pandas' `str` (NaN for a missing value) stays
  `str`, and `str` meeting `string` (pd.NA) gives `string`, as pandas
  gives it.
- Integers padded for an input without the column become float with NaN, as
  pandas pads them; booleans become `nullable-boolean`.
- A column plain in one input and nullable in another is nullable in the
  output (int64 with Int64 is Int64, bool with boolean is boolean), and a
  nullable integer with a nullable boolean promotes to a nullable integer.
  A float column stays float, with NaN where a value is missing, since
  there is no nullable float.
- A column that is text in one input and numbers in another is written as
  text if the numbers are nullable, and dropped with a warning if they are
  plain.

obsm entries present in every input are stacked: arrays as they are, sparse
matrices as X is, and dataframes (a SCope import's `RegulonsAUC`) as obs is,
their columns following `--join`. Like X, an entry must be stored the same
way in every input (CSR, CSC or dense); concat refuses a mix before writing,
and `adata recast` can convert one to match. var's columns, varm (a SCope
import's `Regulons`, pycisTopic's `topic_region`) and varp follow `--merge`,
compared on the output's genes. `same` and `unique` compare var's columns
as anndata does, by dtype as well as values: float32 never equals float64,
nor a categorical plain text. Plain text counts as text whatever the
backend, where anndata reads it from Zarr as `object`, which equals no other
kind of text column there. Under an outer join, an input lacking some
of those genes still has its var columns, missing for the genes it lacks,
as anndata reindexes them, so `first` keeps the first input's column: a
categorical's code is -1 there, a nullable column's mask is set, and a float
column holds NaN; an integer column becomes float64 with NaN, a boolean one
`nullable-boolean` and plain text a categorical, as pandas pads them and
anndata writes them. varm and varp entries are not padded yet: an input
lacking some of the genes counts as not having the entry. Sparse varp entries are compared
by value, whatever their format (CSR or CSC) and dtype, and stored zeros
count as absent, as in anndata; a sparse entry never equals a dense one,
where anndata's answer depends on which input comes first. Without
`--merge`, varm and varp are dropped with a note.

`obsp` and `raw` are **not** carried over — a value between two cells has no
meaning when they come from different inputs. anndata's own
`concat_on_disk` refuses these too.

Dense matrices and obsm arrays keep the first input's chunking and
compression, as sparse ones do.

Under `--join outer`, the cells of a dense X or layer that an input has no
value for, the genes it lacks, are NaN, as `anndata.concat` pads them: a
gene an input never measured is missing, not measured at zero. Before
0.17.12 they were 0; `--fill-value 0` gives that fill again. Sparse matrices
leave those cells out, so they read as zeros, as in anndata. A dense integer
matrix stays integer when no cell is filled, as under `--join inner`; when
cells are filled with a value it cannot hold, NaN by default or 0.5, it
becomes float64, as anndata's does. A float matrix keeps its dtype when
cells are filled (float32 stays float32), where anndata's becomes float64,
and so does an integer matrix that holds the fill, as int32 holds
`--fill-value 0`, where anndata's becomes int64.

concat opens its inputs as it needs them, at most 64 at once (or a quarter
of the process's file descriptor limit, `ulimit -n`, if that is fewer), so
it takes any number of inputs. CSC matrices are read once each, a block of entries at a
time, and their columns put together through a scratch file beside the
output, of about 16 bytes plus the value per stored entry of the largest
one. The free-space check counts it, for a Zarr output too.

### Merge strategies

| Strategy | Keeps a value when |
|---|---|
| *(unset)* | never — the element is dropped |
| `same` | every input has it and they all agree |
| `unique` | exactly one distinct value among the inputs that have it |
| `first` | always; takes the earliest input that has it |
| `only` | exactly one input has it at all |

As in anndata, `--uns-merge` merges nested mappings key by key under every
strategy, and drops a mapping that ends up with nothing in it. Text is
compared by value, so the same string matches across an h5ad and a Zarr
input.

## `convert`

`--threads N` selects compute workers; `ADATA_THREADS` sets the default.
See [Worker threads](#worker-threads) for CPU and memory limits.

Change a store's format. The output's extension picks the format; `--to`
names it when the extension does not say, and `--from` names the input's
when it cannot be detected from its content.

```bash
adata convert data.h5ad -o data.zarr
adata convert data.zarr -o data.h5ad --compression gzip
adata convert old.zarr -o new.zarr --zarr-format 3
adata convert data.h5ad -o data.zarr --overwrite
adata convert filtered_feature_bc_matrix.h5 -o counts.h5ad
adata convert counts.h5ad -o for_cellbender.h5 --layer counts
adata convert Solo.out/Gene/filtered -o counts.h5ad
adata convert counts.h5ad -o counts_mtx --to 10x-mtx
adata convert spaceranger_run/outs -o section.h5ad
adata convert visium_hd_run/outs -o bins.h5ad --bin-size 8
adata convert visium_hd_run/outs -o cells.h5ad --cells
adata convert xenium_bundle -o cells.h5ad
adata convert splitpipe_out -o parse.h5ad
adata convert velocyto.loom -o velocyto.h5ad
adata convert counts.h5ad -o counts.loom
adata convert GSE123_counts.txt.gz -o counts.h5ad --transpose
adata convert matrix.hdf5 -o matrix.h5ad --dataset-key data/counts
adata convert cistopic_obj.pkl -o atac.h5ad
adata convert multiome.h5mu -o multiome.h5ad
adata convert multiome.h5ad -o multiome.h5mu
```

| Flag | Meaning |
|---|---|
| `--output`, `-o` | Output path (required) |
| `--from` | Input format, if it cannot be detected |
| `--to` | Output format, if the extension does not say: one the Write column below allows |
| `--zarr-format` | Zarr version to write; defaults to the source's, else 3 |
| `--compression` | `none`, `gzip` or `lzf` for h5ad; `none`, `gzip`, `zstd` or `blosc` for Zarr; `gzip` (default) or `none` for an MTX folder |
| `--key` | Sample name for `--index-unique` and `--label` |
| `--dataset-key` | Plain HDF5 input: the 2-D dataset that becomes X |
| `--index-unique` | Append this delimiter and `--key` to obs names; an empty delimiter is allowed |
| `--label` | Add an unordered categorical obs column holding `--key` |
| `--keep-obs-names` | Preserve the original index as this obs column; may be used alone |
| `--overwrite` | Replace an existing output |
| `--force` | Convert despite a lossy, inflating or placeholder result |
| `--no-space-check` | Write even if the disk looks too small; see [Writing outputs](#writing-outputs) |

| Format | Extension | Read | Write |
|---|---|---|---|
| `h5ad` | `.h5ad` | yes | yes |
| `zarr` | `.zarr` (v2 or v3) | yes | yes |
| [`10x-h5`](formats/10x-h5.md) | `.h5` | Cell Ranger 2 and 3+; the matrix alone of Space Ranger and Xenium | Cell Ranger 3+ layout |
| [`visium`](formats/visium.md) | a folder | Space Ranger `outs/`: counts, spot or bin positions or segmented cells, images, Space Ranger's clusters, UMAP and PCA (standard Visium; Visium HD bins with `pyadata-cli[spatial]`; Space Ranger 4's cells with `--cells`) | no |
| [`xenium`](formats/xenium.md) | a folder | a Xenium bundle: counts, cells and centroids, Xenium's analysis | no |
| [`cellbender`](formats/cellbender.md) | `.h5` | CellBender `remove-background` 0.2 and later | no |
| [`10x-mtx`](formats/10x-mtx.md) | a folder (`--to 10x-mtx`) | Cell Ranger 2 and 3+, STARsolo (velocyto too) | Cell Ranger 3+ layout, gzipped |
| [`parse`](formats/parse.md) | a folder | Parse Biosciences split-pipe: a run, a sample or a `DGE_*` folder | no |
| [`loom`](formats/loom.md) | `.loom` | loompy, velocyto, kallisto\|bustools, SCope (pySCENIC, SCENIC+, pycistopic); spec 2 and 3 | spec 3.0.0, as loompy 3 writes it; a SCope loom with `--scope` |
| [`text`](formats/text.md) | `.csv`, `.tsv`, `.tab`, `.txt`, `.data`, each also `.gz` | a dense matrix, as anndata's `read_csv` and `read_text` read it | no |
| [`hdf5`](formats/hdf5.md) | `.hdf5`, `.he5`, `.hdf`; a plain `.h5` with `--from hdf5` | one 2-D dataset, as anndata's `read_hdf` reads it | no |
| [`cistopic`](formats/cistopic.md) | `.pkl`, `.pickle`, gzipped too | a pycisTopic `CistopicObject` or `CistopicImputedFeatures`, without pycisTopic (needs `pyadata-cli[pickle]`) | no |
| [`mudata`](formats/mudata.md) | `.h5mu`; a MuData Zarr store is read by its content | each modality (or the one `--mod` names), with the global parts on its cells | `.h5mu`, var split by feature type |

Formats other than h5ad and Zarr convert to and from AnnData only: to turn a
10x file into another format, convert it to `.h5ad` first. Each format's
page gives what maps to what, its own flags, and how it streams.

Between h5ad and Zarr every element is copied as it is, streamed, so the
store's size is not a limit. Chunking carries over, and so does compression
where the target can express it: Zarr codecs travel between stores of the same
Zarr version, a compressed Zarr array becomes gzip in an h5ad, and an h5ad
written to Zarr gets zarr-python's default codec. `--compression` replaces all
of that with one choice. Elements are not re-encoded, so a store written by
anndata 0.7 keeps its legacy layout.

Give every sample its final cell names before analysis or pooling:

```bash
adata convert filtered_feature_bc_matrix.h5 -o s1.h5ad --key s1 --index-unique _ --label sample --keep-obs-names barcode
adata convert received.h5ad -o named.h5ad --key s1 --index-unique _ --label sample
```

These options apply to every AnnData output, including same-format copies
and conversions producing several outputs. `--index-unique` and `--label`
require `--key`; a sample key without either operation is refused. Plain
HDF5 inputs use `--dataset-key` to select the matrix. For compatibility until
1.0.0, a plain HDF5 conversion with `--key` but no `--dataset-key`,
`--index-unique` or `--label` treats that key as the dataset, with a warning.
To name a sample from HDF5, pass both `--dataset-key counts` and `--key s1`.
Parse's `--sample` continues to select a sample folder. No sample name is
inferred from a path.

The resulting names are the original name, delimiter and sample key joined
in that order. Distinct sample keys separate samples; repeated barcodes
within one sample remain repeated. Existing columns and clashes between the
new columns are refused before conversion, including names that would
share a Zarr folder on a filesystem ignoring case. Original names are saved
before renaming. Dataframe indexes in `obsm` change with obs; matrices and
names embedded in arbitrary `uns` payloads are unchanged. The transform runs
inside the conversion's staged transaction without another matrix copy.
The index keeps its chunks and compression, and its encoding: a
categorical's labels are suffixed and its codes kept, a nullable array keeps
its mask, and only numbers or fixed-width text become variable-length text.
`--compression` applies to the new names and the label's codes as to the
rest of the output.

Concatenating samples labelled this way gives the cells, names and values
that `concat --keys ... --index-unique ... --label ...` gives the raw
samples, with one difference: the label's categories come out in natural
order (`s1`, `s2`, `s10`), as anndata unifies categoricals, where
`concat --keys` keeps the order the keys were given in.

The input and the options are checked before anything is written; what only
the data can show, such as an index out of range, stops the copy. Every
input, CellBender's `--raw` as much as the source, is checked for data held
in another file (see [Data held outside the
file](spec-h5ad.md#data-held-outside-the-file)) before anything opens it to
tell its format, and none may be the output. A pycisTopic pickle is refused
if it holds anything a pycisTopic object's pickle never does, or names a
length its bytes do not hold (see
[pycisTopic pickles](formats/cistopic.md#pickles-are-trusted-input)), or if
a sample in its `path_to_fragments` holds `/` or is empty, which a store
cannot hold as a key. A loom graph whose `a`, `b` and `w` are not 1-D
arrays of numbers of one length is refused while the conversion is
planned (see [loom](formats/loom.md)), and so is an MTX folder whose
`barcodes.tsv` or `features.tsv` holds a quoted field that does not close
on its line (see [MTX folders](formats/10x-mtx.md)). Either way
the output is written beside its destination (`out.adata-tmp.zarr`) and
moved into place only once complete, so a failed conversion leaves nothing
behind. An existing output is
refused unless `--overwrite` is given, and is replaced only once its
successor is finished. `--overwrite` replaces a store, or a Matrix Market
folder holding only its own files, never a folder holding anything else.

To change a matrix's dtype, layout or density instead, use
[`recast`](#recast).

## `recast`

`--threads N` selects compute workers; `ADATA_THREADS` sets the default.
See [Worker threads](#worker-threads) for CPU and memory limits.

Change a matrix's dtype, layout or density. Counts held as float64 cost twice
the disk and twice the read for no information; a tool that wants CSC cannot
use a CSR store; and `concat` refuses inputs whose encodings disagree.

```bash
adata recast data.h5ad X -o out.h5ad --dtype float32
adata recast data.h5ad X -o out.h5ad --layout csc
adata recast data.h5ad X --inplace --dtype float32 --indices-dtype int32
adata recast data.h5ad --all -o out.h5ad --dtype float32
adata recast data.h5ad layers/counts -o out.h5ad --layout dense --force
```

| Flag | Meaning |
|---|---|
| `--output`, `-o` | Output path. Required unless `--inplace` |
| `--inplace` | Replace the source; the new store is written beside it first |
| `--all` | Recast `X`, every layer and `raw/X` |
| `--dtype` | New dtype for the values, e.g. `float32` |
| `--indices-dtype` | New dtype for sparse indices: `int32` or `int64` |
| `--layout` | `csr`, `csc`, `dense` or `sparse` |
| `--force` | Recast despite a lossy cast or a large size increase |
| `--in-memory` | Transpose in memory rather than streaming |
| `--chunk`, `-C` | Row chunk size for dense matrices (at least 1) |
| `--zarr-format` | Zarr version to write; defaults to the source's |
| `--no-space-check` | Write even if the disk looks too small; see [Writing outputs](#writing-outputs) |

Two things are refused before anything is written. A cast that would not
round-trip -- checked by casting every value and casting it back, not by
comparing dtypes -- and a densification that would inflate the store beyond
four times its size. `--force` overrides either, and the message says how
many values would change or how large the result would be. A dense matrix made
sparse by a cast that loses values drops the entries the cast turns to zero,
as scipy would, rather than storing them as explicit zeros; a sparse matrix
keeps the entries it has, as scipy's `astype` does.

A sparse matrix of **float16 is refused**, whatever `--force` says: scipy has
no float16 sparse matrix, so neither anndata nor scanpy could read the result.
Use `--dtype float32`, or `--layout dense`.

The index dtype is **preserved** unless `--indices-dtype` asks otherwise, so
narrowing the values does not silently widen the indices and leave the file
bigger than it started. `indices` and `indptr` keep their own widths, which
can differ: a narrow matrix with more than 2^31 nonzeros needs int64 offsets
over int32 coordinates, and both are range-checked before writing. The check
always runs: `--force` does not waive it, since an offset that overflows is a
corrupt matrix, not a lossy value. A dense matrix made sparse has its
coordinates checked before writing and its nonzero count as it is counted.

`--chunk` counts rows of a dense matrix, in every layout: densifying a CSC
matrix or writing a dense one as CSC goes through a CSR in scratch, so no block
spans every row. Sparse matrices are read about a million entries at a time.
The free-space check counts that scratch. A dense matrix written as CSC does
not store its nonzero count, so before writing any scratch it counts them, in
a read of the matrix that only the check pays for (`--no-space-check` skips
both), and checks again before its transpose.

The output path may not name the input; use `--inplace`. Either way the new
store is written beside its destination and moved into place only once the
conversion has finished, so a failure leaves the original untouched.

Transposing streams by default and works on matrices too large to load, at
the cost of two extra passes over the nonzeros. `--in-memory` is faster when
the matrix fits.

Until 0.7.0 this command was called `convert`. Until 1.0.0, `convert` given
any of `--dtype`, `--indices-dtype`, `--layout`, `--all` or `--inplace` still
runs `recast`, with a warning.

## `set-index`

Promote an existing column to a dataframe's index. Supply an output with
`--output` / `-o`, or use `--inplace` to replace the source after writing a
complete staged copy.

```bash
adata set-index data.h5ad var gene_symbols -o named.h5ad
adata set-index data.h5ad obs barcode --inplace --keep-old original
adata set-index data.h5ad var gene_symbols -o named.h5ad --make-unique --drop-old
```

| Option | Meaning |
|---|---|
| `--keep-old NAME` | Retain old names as this column; by default use the old index name, or `index` for an unnamed index |
| `--drop-old` | Discard old names; conflicts with `--keep-old` |
| `--make-unique` | Suffix duplicate new names with `-1`, `-2`, … as anndata does, skipping names already present |
| `--chunk`, `-C` | Labels read per block (default 4,096, at least 1), raised to whole chunks of the column where those fit the text budget |
| `--no-space-check` | Skip the free-space estimate: the output's copy and the new names |

The promoted column disappears from the data columns, and retained old names
are the first column. Missing new labels are refused. Duplicate labels require
`--make-unique`; an empty string is a valid label. Name clashes and a column
that is already the index are refused before copying. On a Zarr output that
includes names alike to one another, or to `_index`, in another case or
Unicode composition, which macOS and Windows store as one file: the old
index of the frame or of an aligned frame among them. Numbers become the
names anndata gives them (`Index.astype(str)`): a float32 or float16 is
widened to a float first, so a float32 0.1 is named `0.10000000149011612`.
Duplicate checks and name suffixes use bounded scratch on disk.

Changing `obs`, `var` or `raw/var` also changes the indexes of dataframe
entries in `obsm`, `varm` or `raw/varm`. Independent dataframes under `uns`
can be edited too. An aligned dataframe can be edited directly only when
its new names still equal its owning axis. MuData stores are not yet supported.
Matrices keep their positional order; names embedded elsewhere in `uns`
are not rewritten. A suitable string column needs only a metadata change
after the staged copy; other column encodings are converted to UTF-8.

## `create`

Write a new, empty store for `import` to fill in.

```bash
adata create out.h5ad --n-obs 5000 --n-var 2000
adata create out.zarr --obs-names cells.txt --var-names genes.txt
```

| Flag | Meaning |
|---|---|
| `--n-obs`, `--n-var` | Number of observations, of variables |
| `--obs-names`, `--var-names` | A file of names, one per line, which sets the number |
| `--zarr-format` | Zarr version to write, 2 or 3; 3 by default |
| `--force`, `-f` | Overwrite an existing store |

Give each axis either a size or a file of names. Generated names are
zero-padded to the axis length: `--n-obs 5000` gives `cell_0000` to
`cell_4999`, `--n-obs 3` gives `cell_0` to `cell_2`. `--force` overwrites an existing store, and only a store:
a folder that is not a Zarr store, or a file that is not HDF5, is refused.
The new store is written beside the old one and swapped in once complete, so
a failed `create --force` leaves the old store as it was.

## `export`

`dataframe` and `sparse` accept `--threads N` (or `ADATA_THREADS`); see
[Worker threads](#worker-threads).

| Subcommand | Produces | Accepts |
|---|---|---|
| `dataframe` | CSV, or `.csv.gz` | any dataframe path (`obs`, `var`, `raw/var`, …) |
| `array` | `.npy` | any dense array |
| `sparse` | `.mtx`, or `.mtx.gz` | CSR/CSC groups |
| `dict` | JSON | any group or scalar |
| `image` | PNG/JPEG/TIFF | 2D or 3D arrays |

```bash
adata export dataframe data.h5ad obs -o obs.csv
adata export dataframe data.h5ad obs -o obs.csv.gz
adata export dataframe data.h5ad obs --columns cluster,n_counts --head 100
adata export sparse data.h5ad X -o matrix.mtx
adata export array data.h5ad obsm/X_umap > umap.npy
adata export dict data.h5ad uns -o metadata.json
```

| Flag | Subcommands | Meaning |
|---|---|---|
| `--output`, `-o` | all | Output file; stdout when omitted (`export dict` also takes it as a third argument) |
| `--columns`, `-c` | `dataframe` | Comma separated columns to include |
| `--head N`, `-n` | `dataframe`, `sparse` | Only the first N rows, or entries |
| `--chunk`, `-C` | `dataframe`, `array`, `sparse` | Rows a block (`dataframe`, 10,000; also `--chunk-rows`, `-r`), elements (`array`, 100,000), or rows or columns of the matrix's layout (`sparse`, 1,000); at least 1 |
| `--in-memory`, `-m` | `sparse` | Load the whole matrix first, which can be faster for a small one |
| `--max-elements` | `dict` | Refuse an array larger than this (100,000 elements) |
| `--include-attrs` | `dict` | Write the elements' attributes too |
| `--scale` | `image` | Stretch the values onto 0-255 (below) |

Omit `--output` to write to stdout; `export image` writes PNG there, and
otherwise takes its format from the output's extension. `export dataframe`,
`export array` and `export sparse` stream in chunks, to a file or to stdout
alike. An export whose reader stops early (`| head`) ends quietly, with exit
code 0, as every command does.

`export dataframe` checks `--columns` before it writes anything, and
refuses, naming it, a column that is not one value a row of the index: one
shorter or longer than the index, or 2-D, which anndata would not read
either. It ends each line in `\n` alone, and gzips an output whose name
ends in `.gz`, as `export sparse` does. It writes what pandas' `to_csv`
writes for the frame anndata reads, with two differences: the index column
is headed with the name the store gives the index (`_index` where anndata
recorded none, for which pandas leaves the cell empty), and a float NaN is
written `nan`, where pandas writes an empty field. pandas reads both as it
reads its own.
On `export dataframe` and `export sparse`, `--head 0` writes the header and
nothing else; a negative `--head` is refused.

`export array` writes a nullable integer or boolean array that has missing
values as float64, with NaN where they are missing, since a `.npy` has no
mask; one with none keeps its dtype. Text is written as fixed-width unicode,
as wide as its longest value. Text with missing values is refused: export it
with `export dataframe`, which writes them as empty fields.

`export dict` writes NaN and infinite values as `null`, since JSON has no
number for them, and says how many it wrote.

`export image` keeps the values as they are. Whole numbers from 0 to 255
are an 8-bit image, whatever their dtype. One channel of `uint16`, or of
whole numbers up to 65,535, is a 16-bit image as `.png` or `.tiff`, the
formats that keep 16 bits; a colour image keeps 8 bits a channel. Floats
from 0 to 1 are a normalised image, scaled up to 0-255; booleans become 0
and 255. Values an image cannot keep (negative, too large for the format,
not finite) are refused, naming their range, rather than clipped.
`--scale` stretches them onto 0-255 instead, the smallest to 0 and the
largest to 255, with anything not finite at 0:

```bash
adata export image data.h5ad uns/spatial/morphology -o morphology.png --scale
```

A file output is written beside its destination and renamed into place once
complete, so an export that fails or is refused leaves an existing file as it
was. An output that names the input store, lies inside a Zarr input, or names
a folder is refused before anything is read.

`export sparse` gzips its output when the name ends in `.gz`. Whole-number
values are written as integers, and other floats with enough digits to read
back exactly.

## `import`

`dataframe` and `sparse` accept `--threads N` (or `ADATA_THREADS`); see
[Worker threads](#worker-threads).

Write data into a store at any path of the AnnData layout: in `X`, `obs`,
`var`, `obsm`, `varm`, `obsp`, `varp`, `layers`, `uns` or `raw` (and, in a
MuData `.h5mu`, its own `mod`, `obsmap` and `varmap`). All subcommands need
`--output`/`-o` or `--inplace`, and refuse both at once.

An import never edits a store in place. The source is copied beside the
destination (beside itself with `--inplace`), the element is written into
the copy, and the copy is moved into place once that has worked, so an
import that is refused or fails part way leaves the source and any existing
output as they were. The copy needs room for the whole store: each
subcommand checks the free space first and takes `--no-space-check` to skip
that (see [Writing outputs](#writing-outputs)).

A Zarr store is copied as its files, and a file that is a link is copied as
zarr reads it. datalad, git-annex and DVC keep every file of a store as a
link into an object store outside it, so a link that is one of the files
zarr reads, a node's metadata or a chunk of an array, by the key the
array's metadata gives a chunk of its grid, is copied as the file it points
at. Any other link is copied as the link it is, whatever it is named: what
it points at, anywhere on the disk, never becomes a file of the copy. A
store holding a link to a folder, which a copy does not follow since it can
lead out of the store, is refused, and so is one holding a link to nothing
where zarr reads a file (a git-annex file whose content was never fetched),
which zarr would read as a chunk of fill values. See [Links in a
store](spec-zarr.md#links-in-a-store).

```bash
adata import dataframe data.h5ad obs cells.csv --inplace -i cell_id
adata import array     data.h5ad obsm/X_umap umap.npy --inplace
adata import sparse    data.h5ad X counts.mtx --inplace
adata import dict      data.h5ad uns/params params.json --inplace
adata import image     data.h5ad uns/spatial/hires tissue.png --inplace
```

| Flag | Subcommands | Meaning |
|---|---|---|
| `--output`, `-o` | all | Output path; required unless `--inplace` |
| `--inplace` | all | Replace the source; the new store is written beside it first |
| `--no-space-check` | all | Write even if the disk looks too small |
| `--index-column`, `-i` | `dataframe` | Column that becomes the index; with `--merge`, the table's key columns, comma separated unless the text names one column whole; the first by default |
| `--categorical` | `dataframe` | Comma separated columns to read as text and make categoricals |
| `--auto-categorical / --no-auto-categorical` | `dataframe` | Make text columns that repeat a value categoricals (default on) |
| `--merge` | `dataframe` | Attach columns to an existing frame by key, preserving its rows and index |
| `--on` | `dataframe --merge` | Source key columns, comma separated unless the text names one column whole; defaults to the frame's index |
| `--how` | `dataframe --merge` | `left` (default), or `inner` for root AnnData `obs`/`var` |
| `--suffix` | `dataframe --merge` | Suffix only clashing incoming column names |
| `--replace` | `dataframe --merge` | Replace clashing data columns, including missing values for unmatched rows; exclusive with `--suffix` |
| `--chunk` | `dataframe --merge` | Rows per key/output block (default 4096), also capped by byte allowances; refused without `--merge` |
| `--chunk`, `-C` | `array` | Elements a block (below) |

Dimensions are validated against the existing obs/var where the path implies
an axis, and under `raw/` against raw's own variables (a column of
`raw/var` included). A path needs the dimensions it is aligned on: a scalar
is refused in `obsm`, `varm` or `raw/varm`, and anything less than a matrix
in `obsp` or `varp`, with the shape it needs. Every subcommand checks its
target against the layout, and the input's shape, before the store is
copied, so a target the layout forbids or an input of the wrong shape is
refused at once rather than after a copy of a large store. The shape is
read from the header of a `.npy`, an MTX file or an image, and from a CSV's
rows, counted in the first of its two passes, which comes before the copy.
A JSON file is read and checked whole before the copy too. A CSV that
changes between its two passes is refused.

An element of a kind the AnnData layout does not allow where it would go is
refused before anything is written, since anndata could not then read the
store: anything outside the layout's top level, such as `variance_explained`
(put it in `uns`), and MuData's `mod`, `obsmap` and `varmap` in a store
that is no MuData, whatever the subcommand (`dict` included); an array, a
matrix, an image or JSON in place of
`obs`, `var` or `raw/var`; anything in place of the whole of `obsm`, `varm`,
`obsp`, `varp` or `layers`, or of `uns` but a JSON object; JSON or a
dataframe as `X`; an array that is not 1-D as a column of a dataframe. Name
the entry to write, such as `obsm/X_pca` or `uns/params`: an entry is
replaced whatever it held.

An array written into a dataframe, such as `obs/score` (or a column of
`var`, of `raw/var`, or of a frame in `obsm` or `uns`), is a column of it:
it is added to the frame's `column-order`, from which anndata reads a
frame's columns, and a column it replaces keeps its place. It is refused if
it is not as long as the frame, if the store holds no such dataframe, or if
it is named as the frame's index, which it would replace, or `_index` or
`__categories`, which anndata keeps for a frame's index and, in older
stores, its categories.

For `array`: the `.npy` is read a block of rows at a time, so its size is not
a limit; `--chunk`, `-C` sets how many elements a block holds (1,048,576 by
default, at least 1). Into a Zarr store a block is also a chunk of the new
array, so it is never less than 128 KiB: a smaller one would mean a file per
row. Text (`<U` or `S`) becomes a string array.

For `sparse`: the file is read in two streaming passes, so its size is not a
limit, and it may be gzipped (`counts.mtx.gz`). The first pass checks the
whole file before the element is written. `integer` values stay integers
(int32, or int64 when a value needs it), `real` ones become float64, and
`pattern` entries become ones. Duplicate entries are summed, as scipy does.
Only `coordinate general` files are read: `symmetric`, `skew-symmetric`,
`hermitian` and `complex` files, and dense `array` ones, are refused. An
input whose entries are not in row order is sorted through scratch space
beside the store. A line longer than 16 MiB (16,777,216 bytes), a comment
included, is refused by its number; comments are read a line at a time and
not kept. The size line is checked before anything is sized by it: a size
below 0 or past int64 is refused, and so are more entries than the file's
bytes can hold (four bytes an entry at least, and gzip inflates a byte
1,032 times at most). Under a path with no axis to match, such as
`uns/links`, a matrix may have no more rows than its entries or one of the
store's axes (obs, var, raw's var): the import keeps a count per row, and a
file of a few bytes could otherwise claim millions. Both are refused before
the store is copied.

For `dataframe`: the file is comma- or tab-separated, as its header line
says when it holds commas or tabs and not both; otherwise a `.tsv` or `.tab`
name (gzipped or not) means tabs, and any other name commas. So a `.tsv`
that `export dataframe` wrote, which holds commas, imports as it was
written. The file is read in two streaming passes, and each column is
typed as `pandas.read_csv` types it: integers, floats (a missing value makes
an integer column float64, with NaN), True/False as bool, and text
otherwise. A number is what pandas reads as one, so a label such as `1_1`
stays text, and whole numbers past int64 become uint64, or text past uint64.
A text column that repeats a value becomes a categorical, as anndata makes
it. Use `--categorical col1,col2` to read specific columns as text and make
them categoricals whatever their values: leiden clusters `0`, `1`, `10` stay
labels rather than becoming int64, and `007` keeps its zeros. Missing values
(as pandas reads them) are gaps, and a column with more than 65,536 distinct
values is written as `string-array`. Use `--no-auto-categorical` to keep
all other text as `string-array`. A row with more or fewer fields than the
header, a header that repeats a name, a column with no name (as pandas
writes an unnamed index) or named `_index` besides the index, and a
`--categorical` name the file does not have are refused before the store is
copied.

With `dataframe --merge`, the existing frame keeps its index and row order.
`--on` selects source key columns (the index by default); `--index-column`
selects the corresponding table columns (the first by default). Both accept
comma-separated composite keys with the same number of fields; text that
names a column whole, such as `cell,id` or `id ` with its space, is that one
column. Table keys are not imported as value columns. Keys compare as text
without numeric coercion: `007`, `7`, an empty string and `NA` are distinct
identifiers. Missing source keys are unmatched. Duplicate table keys are
refused even when unused, naming the key and its two data rows; repeated
source keys may look up the same unique table row.

Clashing columns are refused by default. `--suffix` renames only clashing
incoming columns; `--replace` replaces whole data columns in their original
positions, with new columns appended in table order. An unmatched row in a
replaced column gets a missing value. Integer/bool gaps use nullable masks,
categorical gaps use code -1, and floats use NaN. A text column with gaps is
written as a categorical of the values present, with code -1 for a gap, as
anndata writes text with missing values; every anndata from 0.8 reads it.
With `--no-auto-categorical` it stays text, as a `nullable-string-array`,
which needs anndata 0.11 or newer. A categorical keeps only the categories
some source row has, not those of unused table rows. A zero-match left merge
is valid and reports a warning. The summary counts matched and unmatched
source rows and unused table rows.

The two CSV passes share the usual typing rules. Keys, row mappings and
column reorderings use named disk scratch under the output's staging lock;
the row mapping is sorted once for every column, and columns are reordered
one at a time. The free-space check charges the column spools, the largest
column's reorder and a copy of the source. `--chunk` caps key/output row
blocks; byte limits also apply, and a block of long source keys holds fewer
rows. Oversized key records or individual text values are refused with
their byte allowance.
`--how inner` keeps only matched rows of root AnnData `obs` or `var`, in
source order. It subsets X, layers, aligned arrays/dataframes and pairwise
matrices in the same transaction as the incoming columns. An obs join also
subsets raw rows; a var join matches the retained var names against raw's
independent var axis, as `subset` does. Existing categoricals are narrowed
using subset's rules, including their colors in `uns`. No matches is an
empty-selection refusal. Nested dataframes and MuData axes support left
merges only.

Inner selections and categorical positions use disk scratch; dataframe
values are copied in bounded blocks, text in blocks cut to its widest value.
A text value too large to read within the allowance is refused before
anything is written. Matrix subsetting retains the existing
axis-pointer and index-remapping arrays described under `subset`.

```bash
adata import dataframe data.h5ad obs metadata.csv -o joined.h5ad --merge -i barcode
adata import dataframe data.h5ad obs metadata.csv --inplace --merge --on sample,barcode -i sample_id,cell_id --suffix _meta
adata import dataframe data.h5ad var genes.csv -o joined.h5ad --merge --replace
adata import dataframe data.h5ad obs cells.csv -o matched.h5ad --merge --how inner -i barcode
```

For `dict`: an object becomes a mapping, and an array a typed array where its
values share a type: strings, booleans, whole numbers (int64, or uint64 past
it), or numbers (float64, with NaN for a `null` among them). An array that
mixes types, or is ragged, is kept as its JSON text. A key holding `null` is
left out, with a warning, as anndata 0.8 to 0.11 leave out `None`: they
cannot read the `null` encoding, and would refuse the whole store. A whole
number past 64 bits is refused.

For `image`: PNG, JPEG and TIFF files are read, told apart by what they
hold rather than by their names; a file of any other format is refused.
The pixels are kept as the file holds them, (H, W) or (H, W, C).

Names, of a CSV's columns or a JSON object's keys, may not be empty, `.` or
`..`, hold `/`, or be one of Zarr's metadata files (`.zarray`, `.zattrs`,
`.zgroup`, `.zmetadata`, `zarr.json`).

Giving `-o out.zarr` for an `.h5ad` source (or the reverse) converts the store
as it writes.

## Worker threads

`--threads N` takes precedence over `ADATA_THREADS`. Either takes a whole
number of at least 1 (`4`, `+4` and `04` are all four); an empty value is
the same as none. Without either, the
compute worker limit is the smaller of eight and the CPUs available to the
process. CPU affinity and valid `LSB_DJOB_NUMPROC`/`SLURM_CPUS_PER_TASK`
allocations cap explicit requests too; a capped request is reported on
stderr. One worker runs on the calling thread. Pools are created only when
there is parallel CPU work to do, and closed at the end of each command.

Queued tasks share a 128 MiB allowance for their inputs, working buffers
and results, and keep at most one more task than the worker count in
flight. The current caller's block and storage buffers are additional.
A task that cannot fit runs on the caller. Increasing workers can therefore
increase memory use up to the allowance; it does not load the input whole.
This option does not set Zarr's own codec concurrency.

Eligible HDF5 gzip chunks are compressed on the workers and written by the
calling thread. A chunk is eligible when its dataset holds numbers or
booleans, is chunked with gzip alone or shuffle followed by gzip, and one
write covers it whole along with at least one other chunk. The commands
whose writes can qualify are:

- `subset`, `split` and `concat`: the matrices they write;
- `recast`: a sparse matrix's `data`, `indices` and `indptr`, for a change
  of dtype or CSR/CSC layout, and a dense matrix's change of dtype;
- `convert`: an `.h5ad` written with `--compression gzip`, the 10x HDF5
  and loom matrices it exports, and the sparse matrix of a 10x HDF5 or
  loom file it imports;
- `import sparse`: the matrix it writes.

Dense imports gain nothing: `convert --dense` from a loom or a plain HDF5
file writes its matrix in chunks of a whole slab, so no write covers two
of them, and `recast --layout dense` writes an HDF5 matrix unchunked and
uncompressed. `export dataframe`, `export sparse` and `import dataframe`
take `--threads` but write nothing through the workers yet. Other filters,
text, Zarr outputs and partial chunk overwrites use the ordinary writer, as
does every dataset with one worker. Copying compressed chunks without
re-encoding them (HDF5's object-copy path) does not need workers.

Matrix Market imports (`import sparse`, and `convert` from `10x-mtx` and
`parse`) read, inflate and parse their text on the calling thread at any
`--threads`, so the two input passes and their scratch writes are the same
at any count. Parsing on workers was tried and dropped: on a busy farm node,
4 and 8 workers made `import sparse` 4 to 7 times slower than one, most of
the time spent in the kernel. The entry lines are checked 256 KiB
of whole lines at a time, in file order (a 16 MiB input block holding a
longer line is checked whole), and the first piece with a problem is the
one reported. Within a piece, the fields on each line are counted first,
then each is read as a number (an integer must fit int64), then the
coordinates are checked to be whole and within the size line's dimensions;
its entries are then counted against the size line's. The error reported is
the same at any `--threads`. A gzip export (`.mtx.gz`, and an MTX folder's
files, gzipped by default) formats pieces of each matrix block on workers and
compresses each piece into a complete gzip member; members are written in
order, and the decompressed text is identical to the one-worker output,
including fractional values and large integers. With 4 or 8 workers that ran
1.2 to 1.8 times as fast. A plain `.mtx` is formatted on the caller at any
`--threads`: formatting alone gained at most 1.1 times on workers, and on a
4-vCPU runner 0.18.0's workers made it 23% slower. CSV formatting remains
serial.

## Writing outputs

What every command that writes a store or file checks, and how it writes.

**The output is checked before anything is opened.** It may not be an
input, under any name that reaches it: a symlink, `..`, a hard link, or a
change of case on a case-insensitive filesystem (macOS, Windows). Every
input counts, a second one such as `convert`'s `--raw` as much as the
first, and no output, a `--to 10x-mtx` folder included, may lie inside a
Zarr input, through a link among its folders as much as by name. A store
output (`-o` on `subset`, `recast`, `concat`, `import`, and `create`'s path)
may replace an existing store (or an empty folder), but not a folder that is
not a Zarr store or a file that is not HDF5: `-o results/`, as if it were
`split`'s folder, used to delete `results/` and everything in it. An
`export` output may not be a folder or a store. `--inplace` and `-o`
together are refused, rather than `-o` being ignored.

**It is written beside its destination** (`out.adata-tmp.h5ad`) and renamed
into place only once complete; an existing output is renamed aside to
`out.adata-old.h5ad` and deleted once the new one is in place. A failure at
any point, including the last flush to disk when the store is closed, leaves
the existing output (or, with `--inplace`, the source) as it was. When
several outputs are moved into place and one fails, those already moved are
put back by renaming; a step that cannot be undone, or a temporary that
cannot be deleted, is named in a warning before the error, and so is an
output a move left in two places, on a filesystem whose rename copies (an
object store's FUSE mount). Before an
existing output is replaced, its successor is synced to disk, so a power cut
just after cannot lose both, and it takes over the old one's permissions and
group: a private `0640` store stays private. An output that is a symlink,
or a symlinked source with `--inplace`, is followed: the store or file it
points at is replaced, and the link kept. An `export` to a device or a pipe
(`/dev/null`, a FIFO, `>(gzip > out.gz)`) is written as it is.

**One run at a time per output.** A run claims each output with a lock file
beside it (`out.h5ad.adata-lock`, naming its host and process) for as long
as it writes, so a second run writing the same output, a pipeline's retry
while the first attempt still runs, is refused instead of mixing its data
into the first's. A lock left by a run that was killed on the same host is
taken over, by one run at a time, which holds `out.h5ad.adata-lock.takeover`
while it does; one from another host is refused, since that run may still be
writing.

**Scratch goes beside the output, named after it.** A CSC matrix put
together by `concat`, a transpose or a densify in `recast`, and an `import`
or `convert` whose entries arrive out of order sort their entries through
scratch. For an HDF5 output that is a file in the output's folder,
`out.h5ad.adata-scratch-*.h5`, and so are, whatever the output, `concat`'s
buckets and the buckets that sort entries into rows: a transpose's, and an
import's or a conversion's whose entries arrive out of order. Those buckets
take 16 bytes and the value for each entry, uncompressed; beside a Zarr
output, which the free-space check does not cover, that is several times
what its compressed matrix takes. Other scratch of a Zarr output, such as
the CSR a densify goes through, is a group inside the store being written.
It is deleted when the command ends, and a scratch file left by a run
killed outright is named with the rest of its leftovers by the next run.

**A scheduler's SIGTERM** (a time limit, `scancel`, `bkill`), or SIGHUP from
a closed terminal, gets the same cleanup as a failure: the partial output is
removed and the command exits with code 143 (129 for SIGHUP). Only SIGKILL
leaves anything behind; see
[Leftovers](../troubleshooting.md#leftovers-from-an-interrupted-run).

**Free space is checked first, for an HDF5 output.** A disk that fills part
way through an HDF5 write can stop the process inside the HDF5 library,
where nothing can clean up. So `subset`, `recast`, `split`, `concat`,
`convert` and each `import` subcommand, writing an HDF5 store (`.h5ad`,
`.loom`, `.h5`, `.h5mu`), estimate its size and refuse to start when the
output's filesystem has less free than that. A Zarr store that runs out of
space fails with an ordinary error and is removed, so it is not checked. The
estimate follows the source's size on disk: the fraction a `subset` or
`split` keeps, the whole store for `recast` plus what the converted matrices
gain (a wider dtype, a densified matrix), the inputs together for `concat`,
the store plus the file for `import`, the input file or store for `convert`.
A folder input to `convert` (Space Ranger's `outs/`, a Xenium bundle, an MTX
folder, a Parse run), or a Visium or Xenium matrix named on its own, is
measured by the files the conversion reads, its matrix and the tables beside
it, not the images and BAMs the output never carries, and a Xenium
`analysis.tar.gz` by its tables as they are unpacked beside the output while
it is written. A Zarr store whose files are links (datalad, git-annex, DVC)
is measured by the files they point at. CellBender's `--raw` is not counted:
the output takes only the cells' rows of a matrix of every droplet. For
`subset` and `split`, each element is scaled by the share it keeps of the
axes it is aligned to: X and the layers by obs and var, obs, obsm and obsp
by obs, var, varm and varp by var, and uns not at all, so each of `split`'s
stores counts all of it. It is an estimate, and a quota can be smaller than
the free space it sees, so `--no-space-check` skips it.

**`--chunk` is at least 1** wherever it appears. A zero or negative value is
a usage error (exit 2), where it used to write an all-zero dense matrix.

**Outputs keep the source's chunks and shards**, and are read and written a
whole one at a time:

- A Zarr v3 output keeps the source's shards and the inner chunks inside
  them, each clamped to the output. Until 0.17.6, `subset`, `split` and
  `concat` dropped the shard of a sparse matrix and kept its inner chunk:
  under anndata 0.13 that is 245 elements, a file each.
- Each shard, or each chunk of a Zarr or chunked HDF5 output, is written
  once, whole. A shard is rewritten in full for a write of any part of it,
  so writing one a `--chunk` block at a time took hundreds of times longer.
  To write a shard whole, the command holds its rows: a shard, or chunk,
  whose rows across the matrix come to more than 8 MiB is cut along its
  rows to fit (anndata aims at 1 GB shards). While zarr encodes a unit it
  holds about four times that again, so this costs up to about 40 MB.
  `split` shares 128 MiB among the outputs it writes at once, so with many
  groups their shards and chunks are cut further. A Zarr output of a store
  with no chunks of its own (a contiguous h5ad X) takes zarr's own chunks,
  cut the same way.
- `convert` and `import` write what they build a block at a time the same
  way: the obs index of every format, the columns of `import dataframe`,
  Parse, Visium and Xenium, MuData's arrays, and `--dense` X from a text
  matrix (a loom's attributes and a SCope loom's clusterings and
  embeddings are still written a block at a time straight into zarr's
  chunks). An array they make takes zarr's own chunks, cut the same way;
  one they take from a source, such as a MuData's, keeps the source's, or
  takes zarr's own where the source has none, cut the same way. A table's
  columns share 128 MiB among them, as `split`'s outputs do, a text value
  reckoned at its mean width (64 bytes at least). A text matrix's dense X
  takes chunks of whole rows, 8 MiB at most; with `--transpose` it takes
  zarr's own chunks, and is contiguous in an h5ad. An h5ad's columns are
  written contiguous, as anndata writes them uncompressed.
- Zarr v2 has no shards: written from a sharded store, a shard becomes the
  chunk. An HDF5 output of a sharded store lets HDF5 choose its chunks,
  rather than taking the shard's inner chunk.
- A dense matrix is read in whole chunks of the source: `--chunk` rows
  rounded up to whole chunk heights, up to 32 MiB a read (more if
  `--chunk` asks for more), in `subset`, `split`, `concat`, `recast`,
  `convert` and `export array` alike. Where one chunk height across every
  column is over that, as for chunks of (n_obs, 8), `subset`, `split` and
  `convert` read a band of columns, whole chunks at a time; `concat`,
  `recast` and `export` read `--chunk` rows, as before.
- A sparse matrix in `subset` and `split` is read about as many entries a
  block as `--chunk` rows hold on average, in either layout; a column of a
  CSC matrix holding more, a gene expressed in every cell, is read in parts.
  What a block's entries are made into for each output (their positions,
  their columns renumbered, the entries kept) is made 65,536 entries at a
  time, so a block costs its read and about 2.5 MB more, with or without a
  selection.
  A MuData conversion, which has no `--chunk`, reads 32 MiB of `data` and
  `indices` a block, the least `subset` reads (or a row's entries, if a
  row holds more on average).
- Sparse source reads in `concat` and `recast` also use a 32 MiB target,
  counting data and indices together, wider output values, and both copies
  of an array while it is widened (int32 indices to int64). `recast`'s
  cast check reads `data` at the target and checks it `--chunk` values at
  a time. Requested blocks larger than that remain larger. CSR concat adds
  whole rows only while they fit; a requested row block or single row
  already larger than the target retains its existing size. Long empty
  runs have a separate bound on their pointer/count arrays. CSC concat and
  recast's transpose keep their sorting buckets and bucket reads at the
  original sizes: larger source reads do not enlarge that scratch
  workspace.
- A Zarr v3 shard's index is read once per command, not once a read.

## Zarr format selection

New Zarr stores follow the source store's version, so a v2 input is not
silently upgraded. `--zarr-format 2|3` on `create`, `subset`, `split`,
`concat`, `convert` and `recast` overrides that. Writing a Zarr store from
an `.h5ad` source defaults to v3. `concat` follows its Zarr inputs when they
share one version (h5ad inputs do not count) and writes v3 when they differ.

```bash
adata create out.zarr --n-obs 100 --n-var 50 --zarr-format 2
adata subset data.zarr -o out.zarr --obs keep.txt --zarr-format 3
adata split data.zarr --by sample -o parts/ --suffix .zarr --zarr-format 3
adata concat a.zarr b.zarr -o merged.zarr --zarr-format 3
adata convert data.zarr -o v3.zarr --zarr-format 3
```
