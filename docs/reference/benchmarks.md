---
title: Benchmarks
parent: Reference
nav_order: 6
redirect_from:
  - /BENCHMARKS.html
---

# Benchmarks

adata-cli measured against anndata, and against scanpy wherever scanpy has a real
equivalent. The [`Benchmark`](https://github.com/cellgeni/adata-cli/blob/main/.github/workflows/benchmark.yml) workflow rewrites
this page after every release and keeps each run's raw numbers in `docs/benchmarks/`.

**Peak RSS is the headline, not wall time.** This tool exists so that memory is set
by `--chunk` rather than by the size of the input. For data that fits in RAM, loading
the whole thing is often faster — so the tables below carry the rows where adata-cli
is the slower of the two, because those are the same measurement. The trade is memory
for time, and a table that hid the cost would not be worth publishing.

These runs read and write a runner's local disk. For a cluster's shared filesystem,
[Performance on cluster storage](cluster-storage.md) measures each command on Lustre,
against other engines and the filesystem's own speed.

## What is measured

Twenty-one cases on a GitHub-hosted runner: concat (inner, outer, `--merge same`),
subset by query, h5ad→zarr (`convert`), `view`, `ls`, `create`, `export` dataframe /
array / sparse, `import dataframe`, MTX folder, text table, Xenium bundle and Visium HD
segmented cell imports (`convert`), `split`, `recast` narrowing and layout, and a peak-RSS-against-input-size
sweep. Inputs
are 50,000 × 20,000 at 5% density, plus the 2,000 × 36,601 shape that hung in 0.5.1.
`recast` narrowing starts from a copy of the main input stored as float64 values
with int64 indices, once with X uncompressed (as `write_h5ad` leaves it) and once
with lzf, and its tables report the file's size before and after.

Every run also reports a startup floor (`--version` for each contender), because the
CLI costs 0.3–1 s to import and `import scanpy` costs 3–8 s; on small inputs that is
the entire measurement.

`export image`, `export dict`, `import image` and `import dict` are not here. No
library offers an equivalent, so the rows would only ever read `n/a`. They are covered
by the complexity guards instead.

## Results — `0.17.14`

| | |
|---|---|
| Tier | `ci`, 50,000 obs x 20,000 var, 5% dense CSR |
| Var-heavy shape | 2,000 obs x 36,601 var |
| Page cache | dropped between runs |
| Address-space ceiling | 12.9 GB per process |
| Repeats | 3 (fastest shown) |
| Platform | Linux x86_64, Python 3.12.15 |
| Versions | adata-cli 0.17.14, anndata 0.13.5, geopandas 1.2.1, scanpy 1.12.6 |
| Generated | 2026-12-12T21:07:11Z |
| vs previous | `0.17.13` |

### `startup`

What does each contender cost before it does any work?

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 0.51 s | 79.2 MB | - | time -28% |
| anndata | 1.05 s | 142.7 MB | - | time -29% |
| scanpy | 2.48 s | 268.7 MB | - | time -27% |

### `concat-inner`

Concatenate two stores on the obs axis, inner join.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 5.98 s | 266.2 MB | 583.6 MB | time -54% |
| anndata (concat_on_disk) | 4.18 s | 333.6 MB | 832.4 MB | time -36% |
| anndata (in memory) | 5.57 s | 1.8 GB | 580.3 MB | time -54% |
| scanpy | n/a | n/a | n/a | - |
| | *scanpy has no concat of its own; it re-exports anndata's* | | | |

### `concat-merge-same`

Concatenate carrying var columns forward -- the REQ-71798 case.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 1.29 s | 252.8 MB | 45.7 MB | time -40% |
| anndata (concat_on_disk) | 1.52 s | 269.4 MB | 63.2 MB | time -33% |
| anndata (in memory) | 1.65 s | 297.9 MB | 44.6 MB | time -39% |

### `subset-query`

Keep the obs rows matching a predicate on an existing column.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 2.29 s | 234.8 MB | 146.3 MB | time -49% |
| anndata (backed) | 2.69 s | 700.6 MB | 146.6 MB | time -47% |
| anndata (in memory) | 2.85 s | 995.1 MB | 146.6 MB | time -46% |
| scanpy (filter_cells) | 5.12 s | 1.6 GB | 291.2 MB | time -44% |

### `h5ad-to-zarr`

Convert a store to Zarr.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 3.52 s | 173.4 MB | 151.6 MB in 4717 files | time -43%, RSS +22% |
| anndata (in memory) | 3.76 s | 785.0 MB | 136.8 MB in 55 files | time -38% |
| scanpy | n/a | n/a | n/a | - |
| | *no streaming converter; scanpy defers to anndata* | | | |

### `inspect`

Report what is in the store, without reading the matrix.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 0.59 s | 89.1 MB | - | time -33% |
| anndata (read_elem on obs) | 1.28 s | 169.8 MB | - | time -30% |
| anndata (full load) | 2.09 s | 593.6 MB | - | time -36% |

### `export-obs`

Write the obs table out as CSV.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 0.69 s | 101.2 MB | 1.8 MB | time -30% |
| anndata (read_elem on obs) | 1.31 s | 170.2 MB | 1.8 MB | time -26% |
| anndata (full load) | 2.13 s | 593.6 MB | 1.8 MB | time -36% |

### `split-by-sample`

Write one store per distinct value of an obs column.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 3.36 s | 206.7 MB | 301.2 MB in 9 files | time -53% |
| anndata (hand-written loop) | 4.08 s | 695.2 MB | 301.7 MB in 8 files | time -48% |

### `ls`

List everything in the store.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 0.58 s | 87.7 MB | - | time -30% |
| h5py (visit) | 1.21 s | 145.6 MB | - | time -25% |
| h5ls -r | n/a | n/a | n/a | - |
| | *h5ls is not installed* | | | |

### `create`

Write an empty store with a given obs/var shape.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 0.62 s | 101.1 MB | 3.4 MB | time -30% |
| anndata | 4.50 s | 245.3 MB | 49.2 MB | time -49% |

### `export-array`

Write a dense element out as .npy.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 0.61 s | 91.6 MB | 10.0 MB | time -28% |
| anndata (read_elem) | 1.19 s | 163.2 MB | 10.0 MB | time -29% |
| anndata (full load) | 2.07 s | 593.4 MB | 10.0 MB | time -37% |

### `export-sparse`

Write X out as Matrix Market text.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 8.48 s | 265.5 MB | 661.3 MB | time -38% |
| anndata (sparse_dataset) | 4.15 s | 977.0 MB | 661.6 MB | time -39% |
| anndata (full load) | 4.24 s | 784.9 MB | 661.6 MB | time -39% |

### `import-dataframe`

Replace obs from a CSV.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 1.34 s | 139.6 MB | 296.0 MB | time -13% |
| anndata | 3.50 s | 603.0 MB | 291.2 MB | time -50% |

### `import-10x-mtx`

Read a gzipped Cell Ranger 3 MTX folder of the same counts into an h5ad. adata-cli streams it in two passes and keeps integer counts; scanpy loads it and converts them to float32.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 11.38 s | 382.6 MB | 279.2 MB | time -44% |
| scanpy | 10.33 s | 3.3 GB | 284.6 MB | time -28% |

### `import-xenium`

Read a Xenium bundle of the same counts -- the cell matrix, a cells.csv.gz of centroids and per-cell counts, and analysis clusters -- into an h5ad with obsm['spatial']. adata-cli matches the cell table to the matrix as it scans it and streams both; 10x's scanpy recipe loads the matrix and reads the tables with pandas. adata-cli keeps the matrix's own gzip, scanpy writes lzf.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 8.42 s | 261.3 MB | 131.9 MB | time -32% |
| scanpy | 5.22 s | 717.8 MB | 280.3 MB | time -38% |

### `import-visium-cells`

Read Space Ranger 4's segmented cells holding the same counts -- the cell matrix, a GeoJSON outline for each cell and its nucleus, and analysis clusters -- into an h5ad with each cell's centroid in obsm['spatial'] and its areas in obs. adata-cli reads the GeoJSON a feature at a time; 10x's Python recipe loads it with geopandas. adata-cli keeps the matrix's own gzip, scanpy writes lzf.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 9.25 s | 242.3 MB | 131.8 MB | time -33% |
| scanpy | 6.33 s | 776.3 MB | 281.2 MB | time -40% |

### `import-csv`

Read a dense count table, a CSV of the first 10,000 cells, into an h5ad. adata-cli reads it twice, a block of lines at a time, and writes CSR int32; anndata's read_csv loads it as dense float32.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 6.38 s | 183.1 MB | 56.5 MB | time -42% |
| anndata | 10.00 s | 1.8 GB | 44.7 MB | time -41% |

### `concat-outer`

Concatenate two stores keeping the union of variables.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 6.23 s | 258.0 MB | 583.6 MB | time -52% |
| anndata (concat_on_disk) | 4.36 s | 333.9 MB | 832.4 MB | time -34% |
| anndata (in memory) | 5.76 s | 1.8 GB | 580.3 MB | time -54% |

### `recast-narrow`

Narrow X from float64 values with int64 indices to float32 and int32, as issue #13 asked. X is uncompressed, as `write_h5ad` leaves it by default, so the output keeps that and the baseline writes it the same way.

| Contender | Wall time | Peak RSS | Input → output | vs previous |
|---|---|---|---|---|
| adata-cli | 2.43 s | 136.7 MB | 815.6 MB → 415.4 MB (-49%) | time -16% |
| anndata (in memory) | 3.32 s | 1.4 GB | 815.6 MB → 417.3 MB (-49%) | time -16% |
| scanpy | n/a | n/a | n/a | - |
| | *no dtype rewrite; scanpy defers to anndata* | | | |

### `recast-narrow-lzf`

The same narrowing on an lzf-compressed X. Integer counts in float64 are mostly zero bytes, which lzf already removes, so expect a small saving on disk; the halving is in memory, once the matrix is loaded.

| Contender | Wall time | Peak RSS | Input → output | vs previous |
|---|---|---|---|---|
| adata-cli | 3.54 s | 146.1 MB | 302.5 MB → 291.1 MB (-4%) | time -58% |
| anndata (in memory) | 3.77 s | 1.4 GB | 302.5 MB → 291.2 MB (-4%) | time -54% |

### `convert-layout`

Transpose X from CSR to CSC. The output should be the size of the input: 0.7.0 fixed a `--layout` that wrote it three times larger.

| Contender | Wall time | Peak RSS | Input → output | vs previous |
|---|---|---|---|---|
| adata-cli (streaming) | 7.35 s | 172.7 MB | 291.2 MB → 297.0 MB (+2%) | time -40% |
| adata-cli (--in-memory) | 7.48 s | 2.3 GB | 291.2 MB → 297.0 MB (+2%) | time -36% |
| anndata (in memory) | 3.79 s | 994.7 MB | 291.2 MB → 297.0 MB (+2%) | time -48% |

### `rss-vs-size`

Does peak memory track input size, at a fixed --chunk? This is the README's claim, stated as a measurement.

| Contender | Wall time | Peak RSS | Output | vs previous |
|---|---|---|---|---|
| adata-cli | 6.11 s | 262.1 MB | 583.6 MB | time -53% |
| anndata (in memory) | 5.74 s | 1.8 GB | 580.3 MB | time -54% |

---

Rows marked `n/a` are operations the baseline does not offer; that is a result, not a gap in the measurement. Where a baseline is faster, the row stands as it is -- the trade this tool makes is memory for time, and hiding the cost would make the table useless.

**Output size** is the file as the filesystem reports it, which for HDF5 includes allocation slack. On a small tier that slack can be several times the stored bytes and the column says more about the writer's allocation strategy than about the data; at `ci` and above it is noise. Zarr stores report a file count alongside, because a directory of small chunks measures much larger than it holds. Where a case exists to change a file's size, the column reads input → output, with the change.

### History

`concat-inner` on adata-cli, run by run. Full results for each are in [`docs/benchmarks/`](https://github.com/cellgeni/adata-cli/tree/main/docs/benchmarks).

| Run | Ref | Tier | Wall time | Peak RSS | Raw |
|---|---|---|---|---|---|
| 2026-12-12T21:07:11Z | `0.17.14` | ci | 5.98 s | 266.2 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.17.14.json) |
| 2026-12-11T13:04:52Z | `0.17.13` | ci | 12.91 s | 257.8 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.17.13.json) |
| 2026-12-09T23:31:06Z | `0.17.12` | ci | 12.51 s | 280.9 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.17.12.json) |
| 2026-12-07T14:55:40Z | `0.17.11` | ci | 12.51 s | 263.9 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.17.11.json) |
| 2026-12-04T13:12:51Z | `0.17.10` | ci | 5.99 s | 248.4 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.17.10.json) |
| 2026-12-04T12:07:42Z | `0.17.9` | ci | 7.34 s | 248.9 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.17.9.json) |
| 2026-12-03T23:44:41Z | `0.17.8` | ci | 6.76 s | 248.5 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.17.8.json) |
| 2026-11-26T21:41:49Z | `0.17.7` | ci | 11.86 s | 255.6 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.17.7.json) |
| 2026-11-04T16:24:50Z | `0.17.6` | ci | 12.34 s | 258.5 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.17.6.json) |
| 2026-11-02T15:36:02Z | `0.17.5` | ci | 9.00 s | 262.8 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.17.5.json) |
| 2026-10-30T17:34:55Z | `0.17.4` | ci | 11.89 s | 251.7 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.17.4.json) |
| 2026-10-29T17:06:00Z | `0.17.3` | ci | 12.45 s | 182.4 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.17.3.json) |
| 2026-10-27T23:35:43Z | `0.17.2` | ci | 12.24 s | 179.6 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.17.2.json) |
| 2026-10-26T23:10:02Z | `0.17.1` | ci | 6.49 s | 174.2 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.17.1.json) |
| 2026-10-26T17:36:48Z | `0.17.0` | ci | 12.22 s | 180.8 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.17.0.json) |
| 2026-10-26T14:36:31Z | `0.16.2` | ci | 7.95 s | 170.5 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.16.2.json) |
| 2026-10-23T17:54:37Z | `0.16.1` | ci | 10.88 s | 180.9 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.16.1.json) |
| 2026-10-23T15:09:41Z | `0.16.0` | ci | 10.94 s | 177.8 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.16.0.json) |
| 2026-10-22T19:08:11Z | `0.15.0` | ci | 12.59 s | 177.9 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.15.0.json) |
| 2026-10-21T16:33:57Z | `0.14.0` | ci | 10.63 s | 172.3 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.14.0.json) |
| 2026-10-20T23:25:54Z | `0.13.0` | ci | 11.79 s | 179.3 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.13.0.json) |
| 2026-10-20T15:49:10Z | `0.12.0` | ci | 12.61 s | 172.8 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.12.0.json) |
| 2026-10-19T19:34:47Z | `0.11.1` | ci | 7.60 s | 174.9 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.11.1.json) |
| 2026-10-19T17:02:30Z | `0.11.0` | ci | 12.24 s | 176.9 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.11.0.json) |
| 2026-10-19T10:48:49Z | `0.10.0` | ci | 12.13 s | 172.9 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.10.0.json) |
| 2026-10-16T11:55:36Z | `0.9.0` | ci | 12.28 s | 176.2 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.9.0.json) |
| 2026-10-15T23:13:08Z | `0.8.0` | ci | 12.11 s | 172.8 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.8.0.json) |
| 2026-10-15T14:55:32Z | `0.7.1` | ci | 15.37 s | 172.4 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.7.1.json) |
| 2026-10-15T12:48:08Z | `0.7.0` | ci | 9.29 s | 170.3 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.7.0.json) |
| 2026-09-24T15:41:03Z | `0.6.1` | ci | 12.26 s | 177.2 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.6.1.json) |
| 2026-09-24T10:35:13Z | `0.6.0` | ci | 5.90 s | 176.2 MB | [json](https://github.com/cellgeni/adata-cli/blob/main/docs/benchmarks/0.6.0.json) |

## How peak memory is measured

Each measured command is forked from a small shim process, not from the benchmark
runner itself. On Linux a forked child inherits its parent's resident pages and
`execve` folds that into the `maxrss` the kernel reports, so a child of a fat parent
cannot appear small: with the runner holding 330 MB, a process allocating nothing
measured 326 MB. The shim brings that floor down to about 8 MB, uniform across every
contender and visible in the `startup` row.

## A caveat on the streaming claim

Peak memory is not flat in input size. Over a 256× span at a fixed chunk, peak
allocation grows 1.6× for `export array`, 2.2× for `export dataframe`, 6.5× for
`export sparse` and 46× for `subset` — far below the input curve, but not constant.
obs columns are read whole and a dense block is `--chunk` × n_var. The benchmark
exists to keep that curve visible rather than to assert a guarantee the code does
not yet meet.

## Running it yourself

```bash
uv run python -m benchmarks.run --tier smoke --out results.json
uv run python -m benchmarks.report results.json
```

Tiers are `smoke` (seconds), `ci` (50,000 × 20,000) and `large` (dispatch only, where
the in-memory baseline is expected to hit the address-space ceiling).

See [Testing](testing.md#performance) for how the baselines are kept honest, and
how this differs from the complexity guards that gate every pull request.
