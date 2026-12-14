---
title: HDF5 matrices
parent: Formats
grand_parent: Reference
nav_order: 9
---

# HDF5 matrices

One 2-D numeric dataset of a plain HDF5 file, as anndata's `read_hdf`
reads it. `--dataset-key` names it; without `--dataset-key` nothing is written, and the
refusal lists the file's 2-D numeric datasets with their shapes and
dtypes, and the 1-D ones that could name their rows and columns.

`--key` names a sample with `--index-unique` or `--label`. Use
`--dataset-key counts --key s1 --label sample` to select both. Until 1.0.0,
old plain HDF5 commands with `--key` and none of those three other options
still select the dataset, with a deprecation warning.

```bash
adata convert matrix.hdf5 -o matrix.h5ad
adata convert matrix.hdf5 -o matrix.h5ad --dataset-key data/counts
adata convert export.h5 -o export.h5ad --from hdf5 --dataset-key exprs --transpose
adata convert matrix.hdf5 -o matrix.h5ad --dataset-key counts --obs-names-key barcodes --var-names-key genes
```

| HDF5 file | AnnData |
|---|---|
| the dataset `--dataset-key` names (its rows are cells; genes with `--transpose`) | X, CSR (`--dense` keeps it dense), its dtype kept but for float16, which a CSR holds as float32 |
| `row_names` and `col_names` at the root, naming the dataset's rows and columns | obs and var names |
| the key and the names' datasets | `uns["hdf5"]` |

| Flag | Meaning |
|---|---|
| `--dataset-key` | The 2-D dataset that becomes X |
| `--transpose` | The dataset holds genes as rows and cells as columns |
| `--obs-names-key`, `--var-names-key` | The 1-D datasets naming the cells and the genes, in place of `row_names` and `col_names` |
| `--dense` | Keep X dense (default: CSR) |
| `--make-unique` | Suffix repeated var names, as `var_names_make_unique` does |

A plain `.h5` is claimed by 10x Genomics files, so one that is no 10x
matrix needs `--from hdf5`; `convert` says so. A `row_names` or `col_names`
whose length does not fit is left out with a warning, and that axis is
numbered. Values keep their dtype, but for float16 in a sparse X: scipy has
no float16 sparse matrix, so anndata could not read one back, and it is
widened to float32, with a warning. `--dense` keeps float16, which anndata
reads. A dataset with no rows or no columns gives the empty X anndata
reads, CSR or dense. The dataset is read a slab of cells at a time, a whole number of
its chunks along the cell axis (columns, with `--transpose`), as a
[loom's matrix](loom.md) is, so each chunk is decompressed once and memory is set by the
slab. When a chunk spans more cells than a slab holds, slabs as wide as
memory allows cut through it, decompressing it once for each; and when it
spans the cells, as one gene to a chunk does, the dataset is read a few
chunks at a time and the entries are sorted into cells through on-disk
buckets. Either way memory stays set by the slab, not by the dataset.
