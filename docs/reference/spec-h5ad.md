---
title: "On-disk spec: h5ad"
parent: Reference
nav_order: 4
redirect_from:
  - /ELEMENTS_h5ad.html
---

# AnnData on-disk element specifications — HDF5 (`.h5ad`)

This document describes how *elements* are encoded inside an AnnData **HDF5** container (`.h5ad`).  
It is intended to be GitHub-renderable Markdown (no Sphinx/MyST directives).

> **Scope**
>
> - “Modern” encoding metadata (`encoding-type`, `encoding-version`) is the convention used by **anndata ≥ 0.8**.
> - “Legacy” conventions (notably DataFrame categorical handling) are described for **anndata 0.7.x** files, which are still commonly encountered.

## Table of contents

- [Encoding metadata](#encoding-metadata)
- [AnnData group](#anndata-group)
- [Dense arrays](#dense-arrays)
- [Sparse arrays (CSR/CSC)](#sparse-arrays-csrcsc)
- [DataFrames](#dataframes)
  - [DataFrame v0.2.0](#dataframe-v020)
  - [DataFrame v0.1.0 (legacy: anndata 0.7.x)](#dataframe-v010-legacy-anndata-07x)
  - [Legacy categorical columns (Series-level)](#legacy-categorical-columns-series-level)
- [Mappings](#mappings)
  - [The `dict` encoding (v0.1.0)](#the-dict-encoding-v010)
- [Scalars](#scalars)
- [Categorical arrays](#categorical-arrays)
- [String arrays](#string-arrays)
- [Nullable arrays](#nullable-arrays)
  - [Missing value semantics](#missing-value-semantics)
- [Awkward arrays (experimental)](#awkward-arrays-experimental)
- [Sources](#sources)

## Encoding metadata

**Modern convention (anndata ≥ 0.8):**

- Any element (HDF5 *group* or *dataset*) that participates in the element-dispatch system:
  - **MUST** have attribute `encoding-type` (string)
  - **MUST** have attribute `encoding-version` (string, parseable as a version)

Readers should dispatch first on `encoding-type`, then on `encoding-version`.

**Legacy convention (anndata ≤ 0.7.x):**

- Many objects do *not* have `encoding-type`/`encoding-version`.
- Some elements (e.g. CSR/CSC sparse matrices, legacy DataFrames) *do* use `encoding-type`/`encoding-version`.
- Readers typically infer element kinds from:
  - known AnnData keys (`X`, `obs`, `var`, …),
  - group structure, and/or
  - legacy attributes (e.g. the `categories` attribute on categorical columns).

## AnnData group

### `encoding-type: anndata`, `encoding-version: 0.1.0`

An `AnnData` object **MUST** be stored as an HDF5 **group** with attributes:

- `encoding-type: "anndata"`
- `encoding-version: "0.1.0"`

Required members:

- `obs` — a [DataFrame](#dataframes)
- `var` — a [DataFrame](#dataframes)

Optional members (if present, they must satisfy these constraints):

- `X` — dense array or sparse array; shape `(n_obs, n_var)`
- `layers` — mapping; values dense or sparse arrays; each shape `(n_obs, n_var)`
- `obsm` — mapping; values dense arrays, sparse arrays, or dataframes; first dim `n_obs`
- `varm` — mapping; values dense arrays, sparse arrays, or dataframes; first dim `n_var`
- `obsp` — mapping; values dense or sparse arrays; first two dims `n_obs`
- `varp` — mapping; values dense or sparse arrays; first two dims `n_var`
- `uns` — mapping/dict-like container (recursive)

## Dense arrays

### `encoding-type: array`, `encoding-version: 0.2.0`

- A dense array **MUST** be an HDF5 **dataset**.
- The dataset **MUST** have attributes:
  - `encoding-type: "array"`
  - `encoding-version: "0.2.0"`

> **Legacy note**
>
> In anndata 0.7.x, dense arrays were typically stored as plain datasets *without* `encoding-type`/`encoding-version`.

## Sparse arrays (CSR/CSC)

### `encoding-type: csr_matrix|csc_matrix`, `encoding-version: 0.1.0`

A sparse matrix **MUST** be stored as an HDF5 **group**.

- Group attributes:
  - `encoding-type: "csr_matrix"` **or** `"csc_matrix"`
  - `encoding-version: "0.1.0"`
  - `shape`: integer array of length 2 (matrix shape)
- Group members (datasets):
  - `data`
  - `indices`
  - `indptr`

The exact CSR/CSC semantics follow SciPy’s conventions.

## DataFrames

DataFrames are stored column-wise: each column is stored as a dataset (or group, if the column itself is an encoded element).

<a id="dataframe-v020"></a>
### DataFrame v0.2.0

#### `encoding-type: dataframe`, `encoding-version: 0.2.0`

A dataframe **MUST** be stored as an HDF5 **group**.

- Group attributes:
  - `_index`: string — the key of the dataset to be used as the row index
  - `column-order`: array of strings — original column order
  - `encoding-type: "dataframe"`
  - `encoding-version: "0.2.0"`
- Group members:
  - the index dataset (named by `_index`)
  - one member per column
- All column entries **MUST** have the same length in their first dimension.
- Columns **SHOULD** share chunking along the first dimension.

Columns are independently encoded:
- simple numeric/bool columns are commonly `encoding-type: array`
- categorical columns are commonly `encoding-type: categorical`

<a id="dataframe-v010-legacy-anndata-07x"></a>
### DataFrame v0.1.0 (legacy: anndata 0.7.x)

#### `encoding-type: dataframe`, `encoding-version: 0.1.0`

A legacy dataframe is stored as an HDF5 **group** where:

- Group attributes include:
  - `_index`
  - `column-order`
  - `encoding-type: "dataframe"`
  - `encoding-version: "0.1.0"`
- Each column is a dataset.
- Categorical columns are stored as **integer code datasets**, and their category labels are stored in a reserved subgroup named `__categories`.

**Reserved subgroup:**

- `__categories/<colname>` stores the array of category labels for column `<colname>`.

<a id="legacy-categorical-columns-series-level"></a>
### Legacy categorical columns (Series-level)

In v0.1.0 DataFrames, a categorical column dataset (e.g. `obs/cell_type`) can be identified by the presence of an attribute:

- `categories`: an **HDF5 object reference** pointing to the corresponding `__categories/<colname>` dataset.

Whether the categories are ordered is not on the column. It is the
`ordered` attribute of the labels dataset, `__categories/<colname>`.

A reference holds an address in its own file. Copied into another file by
HDF5 without help, it becomes a null reference, so a copy of a 0.1.0
dataframe either rewrites it as 0.2.0 (`obs` and `var`, and every copy to
Zarr) or has HDF5 repoint the references at the copies (a 0.1.0 dataframe
nested in `raw`, `obsm` or `uns`, copied between HDF5 files).

## Mappings

Mappings are stored as HDF5 **groups** on disk.

- This includes standard AnnData mappings such as `layers`, `obsm`, `varm`, `obsp`, `varp`, and `uns`.
- Mappings are distinct from DataFrames and sparse arrays and do not require special mapping-specific attributes.
- Mapping semantics are recursive: entries in `uns` can themselves be groups containing additional encoded elements.

### The `dict` encoding (v0.1.0)

anndata 0.8 and later tag a mapping group with:

- `encoding-type: "dict"`
- `encoding-version: "0.1.0"`

This is the current encoding, not a legacy one: anndata 0.13 writes it, and
so does this tool, on every mapping group. Files from anndata 0.7.x leave
mappings untagged, and readers accept those too.

## Scalars

### `encoding-version: 0.2.0`

Scalars are stored as **0-dimensional datasets**.

These should typically only occur inside `uns` and are commonly used for saved parameters.

- Numeric scalars:
  - `encoding-type: "numeric-scalar"`
  - `encoding-version: "0.2.0"`
  - value is numeric (including boolean, ints, floats, complex)
- String scalars:
  - `encoding-type: "string"`
  - `encoding-version: "0.2.0"`
  - **HDF5 requirement:** variable-length UTF-8 string dtype

> **Legacy note**
>
> In anndata 0.7.x, scalar strings were commonly stored as `|O` datasets without `encoding-type`/`encoding-version`.

## Categorical arrays

### `encoding-type: categorical`, `encoding-version: 0.2.0`

Categorical arrays are stored as an HDF5 **group** with members:

- `codes`: integer dataset  
  - values are zero-based indices into `categories`
  - signed integer arrays **MAY** use `-1` to denote missing values
- `categories`: array of labels

Group attributes:

- `encoding-type: "categorical"`
- `encoding-version: "0.2.0"`
- `ordered`: boolean (whether the categories are ordered)

## String arrays

### `encoding-type: string-array`, `encoding-version: 0.2.0`

- String arrays **MUST** be stored as HDF5 datasets.
- Dataset attributes:
  - `encoding-type: "string-array"`
  - `encoding-version: "0.2.0"`
- **HDF5 requirement:** variable-length UTF-8 string dtype

## Nullable arrays

These encodings support Pandas nullable integer/boolean/string arrays by storing a `values` array plus a boolean `mask` array.

### `encoding-type: nullable-integer`, `encoding-version: 0.1.0`

- Stored as an HDF5 group with datasets:
  - `values` (integer)
  - `mask` (boolean)

### `encoding-type: nullable-boolean`, `encoding-version: 0.1.0`

- Stored as an HDF5 group with datasets:
  - `values` (boolean)
  - `mask` (boolean)
- `values` and `mask` **MUST** have the same shape.

### `encoding-type: nullable-string-array`, `encoding-version: 0.1.0`

- Stored as an HDF5 group with datasets:
  - `values` (string array)
  - `mask` (boolean)
- Group attributes:
  - `encoding-type: "nullable-string-array"`
  - `encoding-version: "0.1.0"`
  - optional `na-value`: `"NA"` or `"NaN"` (default `"NA"`)

<a id="missing-value-semantics"></a>
#### Missing value semantics

For elements supporting a `na-value` attribute:

- `"NA"`: comparisons propagate missingness (e.g. `"x" == NA` → `NA`)
- `"NaN"`: comparisons yield boolean results (e.g. `"x" == NaN` → `false`)

Readers should preserve semantics when the runtime model supports it.

## Record arrays

### `encoding-type: rec-array`, `encoding-version: 0.2.0`

A numpy record array, as scanpy's `rank_genes_groups` keeps its results in
`uns` (`names`, `scores`, `pvals` and the rest: one field per group). It is a
single dataset with a compound dtype:

- a text field is variable-length UTF-8, as anndata writes it to HDF5 (Zarr
  holds the same field as fixed-width `<U`);
- every other field keeps its dtype.

anndata 0.7.x wrote the same datasets untagged.

## Awkward arrays (experimental)

### `encoding-type: awkward-array`, `encoding-version: 0.1.0`

Ragged arrays are stored by decomposing an Awkward Array into constituent buffers (via `ak.to_buffers`), then storing those buffers as datasets within a group.

Group attributes:

- `encoding-type: "awkward-array"`
- `encoding-version: "0.1.0"`
- `form`: string — serialized Awkward “form”
- `length`: integer — logical length

Group members: datasets for the buffers (often named like `nodeX-*`).

> **Experimental**
>
> This encoding is considered experimental in the anndata 0.9.x series and later.

## What `adata-cli` does with these elements

This tool reads every layout listed above, including the legacy 0.7.x forms,
and always writes the current spec version shown in each section.

| Element | Read | Written |
|---|---|---|
| `anndata` | yes | yes (0.1.0, stamped on every store it creates) |
| `raw` | yes | yes (0.1.0; subset against its own var axis) |
| `dict` | yes | yes (0.1.0, on every mapping group) |
| `dataframe` | 0.2.0 and legacy 0.1.0 | 0.2.0, with `column-order` |
| `array` | yes | yes (0.2.0) |
| `csr_matrix` / `csc_matrix` | yes | yes (0.1.0); both are streamed, never loaded whole |
| `categorical` | 0.2.0, plus both legacy layouts | 0.2.0, preserving `ordered` |
| `string-array` | yes | yes (0.2.0), variable-length UTF-8 |
| `nullable-integer` / `-boolean` / `-string-array` | yes | yes (0.1.0) |
| `numeric-scalar` | yes | yes (0.2.0) |
| `string` | yes | yes (0.2.0), as a 0-d dataset |
| `null` | yes | yes (0.1.0) |
| `rec-array` | yes, tagged or not | copied field by field: text as variable-length UTF-8 to HDF5, as `<U` to Zarr |
| `awkward-array` | reported by `view` and `ls` | not written |

### `null` (`encoding-version: 0.1.0`)

Not in the upstream prose spec, but written by anndata 0.12+ for a `None`
value in `uns`. In HDF5 it is a dataset with a null dataspace (`h5py.Empty`);
in Zarr it is a 0-d boolean array. Both carry `encoding-type: null`.

anndata 0.8 to 0.11 cannot read a `null`, so this tool writes one only where
the source had one. An empty dataspace *without* the tag (anndata never
writes one; other HDF5 writers do) is copied between HDF5 files as it is;
Zarr has no equivalent, so a copy to Zarr leaves it out, with a warning.

### Data held outside the file

HDF5 lets a dataset keep its data in other files (external storage, or a
virtual dataset mapping datasets of other files), and lets a link point
into another file. anndata writes none of these. This tool reads only data
held in the file itself: a store holding any of them is refused when it is
opened, naming the element, and so is an HDF5 source of `convert` (with the
HDF5 files of a folder source), before anything opens it to tell its format.
A `convert` source, or a file of a folder source where an HDF5 file is
read, that is not a regular file (a pipe, a socket, a device) is refused
too: opening it to look inside could wait for ever. So is an object reference to an object the
file gives no name, which no walk of its links would meet, or to no object
at all. A dataset of references is read as the file holds it, a chunk at a
time, as addresses, each followed once: a file of a few kilobytes can claim
billions of unwritten references, and those read as their fill value, which
is followed once too. A dataset whose chunks hold more than 1,048,576
references is refused, since reading any part of a chunk decompresses all
of it, and so is one holding more than 16,777,216 references, or stored in
more than 65,536 chunks, judged from its index before any is read: the
check runs whenever a file is opened, `ls` included, and anndata writes no
dataset of references at all. An attribute holding more than 65,536
references, which HDF5 reads whole, is refused for the same reason; anndata
0.7 writes one.

anndata 0.7 writes plain object references only, as attributes (a
categorical's `categories`). References in any other form are refused in a
dataset: inside a record's field, a subarray or a variable-length sequence,
and region references. HDF5's copy of an element repoints none of them at
their targets' copies, so they would come out as addresses in the source
file, pointing at nothing in the output. In an attribute, where netCDF-4 and
h5py keep a dimension scale's links, they are left alone when the file is
read, since nothing reads through them, and refused when the element
holding them is copied.

A reference is copied to another HDF5 file only inside an element HDF5
copies whole, pointed at the copy of its target; one leading out of the
element is refused, as is a dataset of references copied on its own.

### Elements with no `encoding-type`

Files written by anndata 0.7.x tag only their dataframes, sparse matrices and
`raw`; the root, mappings, dense arrays, scalars and record arrays carry no
encoding attributes. A store whose root is untagged while its `obs` and `var`
are 0.1.0 dataframes is taken for one of these, and opens without a warning
about its root. Untagged elements are classified structurally: a group with `codes` and `categories` is a
categorical, one with `values` and `mask` is a nullable array, one with
`_index` in its attributes is a dataframe, and anything else is a mapping.
Structural inference is only ever a fallback -- a declared `encoding-type`
always wins.

## Sources

- AnnData “on-disk format” prose docs (modern, ≥0.8): https://anndata.readthedocs.io/en/stable/fileformat-prose.html
- AnnData 0.7.8 “on-disk format” prose docs (legacy): https://dokk.org/documentation/anndata/0.7.8/fileformat-prose/
