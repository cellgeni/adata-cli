---
title: 10x and STARsolo MTX folders
parent: Formats
grand_parent: Reference
nav_order: 3
---

# 10x Genomics and STARsolo MTX folders

A folder holding `matrix.mtx`, `barcodes.tsv` and `features.tsv` (or
Cell Ranger 2's `genes.tsv`), each plain or gzipped, is recognised as one.
Every shape Cell Ranger and STARsolo write is read:

* Cell Ranger 3+ (`filtered_feature_bc_matrix/`), with id, name and feature
  type per feature;
* Cell Ranger 2 (`filtered_gene_bc_matrices/`), one subfolder per genome:
  give the parent and `--genome` picks one, or the only one is taken. Only
  folders with `genes.tsv` are taken for genomes: a folder holding other
  matrix folders, such as a run's `filtered/` and `raw/` (STARsolo's
  `Gene/`, Cell Ranger's `outs/`), is refused, naming the one to give;
* STARsolo `Solo.out/Gene/filtered/`, `GeneFull/` and so on, uncompressed,
  with two or three feature columns;
* STARsolo `Solo.out/Velocyto/raw/`: `spliced.mtx`, `unspliced.mtx` and
  `ambiguous.mtx` become layers of those names, and X is a copy of
  `spliced`, the layout scvelo expects;
* any of these with every file under one prefix, as GEO serves them
  (`GSM123_matrix.mtx.gz`, ...).

```bash
adata convert filtered_feature_bc_matrix -o counts.h5ad
adata convert Solo.out/Gene/filtered -o counts.h5ad
adata convert Solo.out/Velocyto/raw -o velocyto.h5ad
adata convert filtered_gene_bc_matrices -o mouse.h5ad --genome mm10
adata convert GSE000_RAW -o sample.h5ad --split-feature-types
adata convert counts.h5ad -o counts_mtx --to 10x-mtx --layer counts
```

The import flags are those of the [10x HDF5 format](10x-h5.md) (`--genome`,
`--var-names`, `--make-unique`, `--feature-type`, `--split-feature-types`),
plus `--compression` for the output store, which is gzip on h5ad unless
given. A folder whose features file has no type column (Cell Ranger 2's
`genes.tsv`, older STARsolo's two-column `features.tsv`) holds gene
expression alone, so `--feature-type "Gene Expression"` keeps every feature,
with a warning, any other type is refused, and `--split-feature-types`
writes one `OUT.Gene_Expression.h5ad` (or `.zarr`), as for a Cell Ranger 2
`.h5`. A `genes.tsv` with a third column refuses them: Cell Ranger 2's
records no types, and scanpy ignores the column. Features are named by gene
id unless `--var-names gene_symbols` is given; with it, reading gives the
var names and columns `scanpy.read_10x_mtx(gex_only=False)` gives, checked
against scanpy in CI, except that integer counts stay integers (int32, int64
when a value needs it) where scanpy converts them to float32; a `real`
matrix is read as float64. Duplicate entries are summed, as scipy does.

A field of `barcodes.tsv` or `features.tsv` that opens with a double quote
is read as pandas' `read_csv` and R's `read.delim` (Seurat's `Read10X`)
read it: R's `write.table` quotes every name by default. The quotes are
dropped, `""` inside the field is one quote, and the field may hold tabs;
a quote anywhere else is part of the name. scanpy's `read_10x_mtx` read the
files so up to 1.12.4; 1.12.5 reads them with quoting off, and keeps the
quotes in the names. A quoted field that does not close on its line, which
pandas would read on into the lines below, is refused with its line.

The matrix is read in two streaming passes, so its size is not a limit: the
first checks the whole folder -- barcode and feature counts against the
matrix, every entry against its size -- before any output exists, and the
second writes X. Files in barcode order, as Cell Ranger and STARsolo write
them, are written straight through; others are sorted through scratch space
beside the output.

Exporting needs `--to 10x-mtx`, since a folder has no extension to say so,
and writes a Cell Ranger 3 folder: gzipped (`--compression none` for plain
files) and three feature columns, from X or the matrix `--layer` names.
Entries are written in the order the matrix stores them: barcode by
barcode from a CSR or dense matrix, as Cell Ranger writes them, and gene by
gene from a CSC one. Matrix Market readers take entries in any order
(scipy's `mmread`, and so scanpy; R's `Matrix::readMM`, and so Seurat);
`adata recast` with `--layout csr` first gives barcode order from CSC.
Feature ids, names and types come from var as for
the [HDF5 export](10x-h5.md), with the same `--force` placeholders; a
probe-level (Flex) matrix writes its probe ids as the ids. Before the folder
exists, names the TSV readers would not read back are refused: one holding a
tab or a line break, which would break the file; one starting with a double
quote, which pandas, R and the import above take for a quoted field, and
scanpy 1.12.5 and later for part of the name; an empty id, type or barcode,
which pandas reads as missing (and an empty barcode's blank line, which
pandas and R skip); and a barcode holding a comma, since scanpy up to
1.12.4 reads `barcodes.tsv` as comma-separated. Names are never quoted to
get around this: readers disagree about quotes, and Cell Ranger never
writes them. An empty name is written, and read by pandas as missing.
