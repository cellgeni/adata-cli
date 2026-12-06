---
title: pycisTopic pickles
parent: Formats
grand_parent: Reference
nav_order: 10
---

# pycisTopic pickles

pycisTopic, the scATAC half of SCENIC+, saves its objects only as pickles:
`cistopic_obj.pkl`, and the imputed accessibility and gene activity as
`CistopicImputedFeatures`. They convert without pycisTopic, which is not on
PyPI and pins an old pandas. pandas and scipy, which rebuild the pickle's
tables and matrices, come with an extra: `pip install 'pyadata-cli[pickle]'`.

```bash
adata convert cistopic_obj.pkl -o atac.h5ad
adata convert imputed_acc_obj.pkl -o imputed.h5ad --dense
```

| CistopicObject | AnnData |
|---|---|
| `fragment_matrix` (regions x cells) | `X`, CSR cells x regions, its dtype kept |
| `binary_matrix` | `layers["binary"]` |
| `cell_names`, `cell_data` | obs names, obs (in `cell_names` order) |
| `region_names`, `region_data` | var names, var |
| the selected model's `cell_topic` (`cell_topic_harmony`) | `obsm["X_topic"]` (`obsm["X_topic_harmony"]`), cells x topics |
| the model's `region_topic` | `varm["topic_region"]`, regions x topics |
| `projections["cell"]` and `["region"]`, such as UMAP | `obsm["X_<name>"]`, `varm["X_<name>"]` |
| `project`, `path_to_fragments`, the topic names, the model's metrics, coherence, parameters and other tables | `uns["pycistopic"]` |

A `CistopicImputedFeatures` becomes X, cells x features, CSR, or dense with
`--dense`, with `feature_names` and `cell_names` as var and obs names. Its
matrix is dense for imputed accessibility and sparse for gene activity;
`--dense` makes X dense either way. A matrix that is not numbers is refused.

## Pickles are trusted input

Read a pickle only from a source you would trust with the data itself. It
is read without running anything from it: an unpickler that resolves only
the names a pycisTopic object holds (numpy arrays, scipy sparse matrices,
pandas frames, a few builtins) and refuses any other by name, so a pickle
naming `os.system` is refused rather than run. pycisTopic's own classes are
stood in for by plain holders of their attributes.

What those names are given is checked too, before numpy, scipy or pandas
act on it, and a pickle that fails a check is refused before anything is
written:

- every numpy dtype and array is one numpy itself would write: a plain
  dtype (no structured ones), and data that fills the array's shape
  exactly;
- pandas' and scipy's classes are created empty and given their state, as
  every pickle of them does, never constructed from the file's arguments;
- every sparse matrix has its indices within its shape and an `indptr`
  that rises from 0 to its number of entries, every categorical's codes
  lie within its categories, and every table's blocks hold as many rows as
  its index and each of its columns once. Each is checked as soon as it is
  complete, before anything else in the file can take it apart, and is
  given its state only in the form pandas or scipy pickles it in;
- the few builtins a pickle may call are given only what a pickle of them
  holds (`set` a list, `range` integers), and nothing is hashed, as a
  dict's key, a set's item, or a name, but numbers, text and tuples of
  them, counted first: a tuple made of the same tuple at each level costs
  a pickle a few bytes a level, and comes to twice as many values a
  level;
- a length the file names rather than holds, such as a `range`, a
  `RangeIndex`, or the shape of an empty array or a sparse matrix, is no
  more than the bytes the file holds (inflated, for a gzipped pickle), and
  is counted before anything is made for it, so a small file cannot make
  the conversion take gigabytes.

Dates and times are not read; pycisTopic's objects hold none.

A pickle written by pycisTopic's pandas 1.5 reads with pandas 2 or 3, as CI
checks, and so does one saved again under pandas 3, whose text is held in
Arrow: that text is decoded here, every offset checked against the text it
indexes, without pyarrow. Columns are written as anndata writes them:
Categorical as categorical, nullable integers and booleans as nullable,
numbers held as `object` as numbers (integers as int64, or as uint64 past
it, as pandas reads them; as floats, with a warning, when no integer dtype
holds them, or when a missing value sits beside an integer a float cannot
hold exactly), repeated text as categorical. Anything else on the object is
named in a warning and left out.

A column label is the column's name in the store, and HDF5 and Zarr read a
`/` in a name as a path, and `""`, `.` and `..` as the group itself or its
parent: such a label is renamed (`a/b` to `a_b`, `""` to `_`) with a
warning, to a name no other column has. A sample in `path_to_fragments` is
a key in the same way, but one like that is refused instead: cell_data's
`sample_id` and the cell names, which end with it, name the sample as it
is, and a renamed key would no longer match them. Names are read from a
list, an array, an index or a Series of them, each text or a number; cell
or feature names given as anything else, such as a table, are refused.

Only text, numbers and flat lists or tuples of them are written as text:
a column holding anything else, nested deeper or not plain data, is left
out with a warning, and a label like that refused. Written out, a value
nested in itself would come to twice as much text a level.

## Memory

A pickle cannot be read in part, so it is held in memory whole, as it was
when pycisTopic saved it. Reading it checks each value, which takes about
ten times as long as Python's own `pickle.load`: under a second for a
200 MB pickle. The
fragment matrix is turned into CSR on disk by the streaming transpose
rather than copied in memory. An imputed matrix is written a block of about
a million entries at a time (a block of cells, or of one cell's features
when a cell has more), whatever the number of features, and a dense X is
chunked the same way. A sparse matrix written with `--dense` goes through
CSR on disk first, then a block of cells at a time.
