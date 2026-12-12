# Storage and engine probe

Measures, on an LSF cluster, where adata's time goes on big h5ad files and
which I/O engine would make it scale. Three storage tiers are compared:
Lustre, a compute node's local `/tmp`, and NFS.

- **Job A**: today's `adata`, one step per job, on each input and its 1/4
  and 1/16 slices. The steps are subset (obs to h5ad and to Zarr, var),
  split, convert (Zarr, gzip h5ad, 10x-h5 and back, 10x-mtx, loom), export
  and import MTX, and export obs, var and obsm. For each it records wall,
  CPU, peak RSS and bytes. The inputs in `PROFILE_LABELS` run every step
  again under pyinstrument, which samples from inside the process (py-spy
  needs ptrace, which LSF nodes refuse); `PARTS=profile` submits only
  those reruns.
- **Job B**: read engines on one input's X:
  - h5py;
  - `h5chunks.py`, a read-only zarr store that maps an HDF5 dataset's
    chunks to byte ranges, so zarr-python's concurrent engine reads them
    without libhdf5;
  - the same store fetching through obstore;
  - DuckDB's `h5db` extension;
  - DuckDB's `anndata` extension.
- **Job C**: write engines: h5py (uncompressed and gzip) against Zarr v2
  and v3 under zarr-python's pipeline and under zarrs.
- **Job D**: the text formats: adata against DuckDB for MTX export and
  import and obs to CSV.
- **Job E**: one command on Lustre at several `--chunk` sizes (rows a
  block), twice each, to see what many small reads cost: `export
  dataframe obs`, or `subset --obs` (`WHAT=subset_obs`), whose sparse
  blocks are `--chunk` rows' worth of entries (`PARTS=chunks`, inputs in
  `CHUNK_LABELS`).
- **Job F**: one node's ceiling, with plain byte ranges: buffered reads
  against O_DIRECT at several depths, `lfs ladvise willneed`, several
  processes, two files at once, and buffered against O_DIRECT writes
  (`ceiling.py`, `PARTS=ceiling`).

None of the engines under test is a dependency of adata. They live only in
the probe's own venv.

## Run

1. **Copy the repository and this folder to the probe directory on Lustre:**
   ```
   rsync -a --exclude .venv --exclude .git ./ HOST:$PROBE/repo/
   rsync -a benchmarks/lustre/ HOST:$PROBE/scripts/
   ```
2. **Configure the probe:** copy `probe.conf.example` to
   `$PROBE/probe.conf` and fill it in (paths, LSF group, inputs, slices).
3. **Build the venvs and fetch the DuckDB extensions,** on a host with
   internet access:
   ```
   PROBE=... bash $PROBE/scripts/setup.sh
   ```
4. **Submit everything,** from a submit host:
   ```
   PROBE=... bash $PROBE/scripts/submit.sh
   ```
   The jobs are chained so that the engine measurements don't run against
   each other (see the header of `submit.sh`).
5. **When the jobs are done, write the report:**
   ```
   $PROBE/venv/bin/python $PROBE/scripts/report.py $PROBE/results > report.md
   ```
6. **For the docs,** copy `$PROBE/results` and `$PROBE/profiles` off the
   cluster and make the cleaned summary and the charts of
   `docs/reference/cluster-storage.md` from them:
   ```
   uv run python benchmarks/lustre/evidence.py summarise RESULTS PROFILES -o benchmarks/lustre/results/2026-12.json
   uv run python benchmarks/lustre/evidence.py charts benchmarks/lustre/results/2026-12.json -o docs/_includes/charts
   ```
   The raw results name the inputs' paths and the probe's folders; the
   summary keeps neither, only the numbers the page uses.

To run Job E with another build of adata, say a branch's, install it into a
venv of its own and pass `ADATA` (that venv's `adata`) and `TAG` (a name for
the build, added to the step names) to `PARTS=chunks`.

## Reading the results

### 0.18 DuckDB merge comparison

`merge_duckdb.py` compares DuckDB key matching with the ordinary
`import dataframe --merge` implementation. It runs that same command,
temporarily replacing only its two key sorts and join. Both variants use
the same two CSV passes, lexical/composite key encoder, value typing,
duplicate-key rule (including unused table rows), source order, column
writer and staged transaction. Incoming values never pass through SQL
type inference. This measures the key-matching choice, not a DuckDB CSV
reader, text formatter or complete alternative merge writer.

Use an isolated probe environment with `duckdb==1.5.3` and the same Arrow
and adata dependencies as the reference. No new package extra is selected.

```bash
python -m benchmarks.lustre.merge_duckdb --memory-mib 128 --spill-mib 8192 -- import dataframe input.h5ad obs metadata.csv --merge -o run-output/merged.h5ad --chunk 4096 --threads 4
adata import dataframe input.h5ad obs metadata.csv --merge -o reference-output/merged.h5ad --chunk 4096 --threads 4
python -m pytest tests/test_merge_duckdb.py
```

SQL keys are binary encodings, preserving `007`, `NA`, empty strings,
Unicode and field boundaries. Arrow input batches are byte bounded and
mapping output is fetched in fixed-size batches. Source reads build each
input batch on the caller; SQL workers never advance an HDF5 reader.
One transaction per input table includes its database writes in timing.
The SQL database, spill
and final row map live under scratch named for the output. The database
closes before column writing; failures clean it up within the staging
lock. Run one command per process, since the temporary command hooks are
not thread-safe. `--threads` controls SQL threads too, respecting the
CLI's affinity and scheduler cap.

The [DuckDB memory limit](https://duckdb.org/docs/1.5/configuration/pragmas#memory-limit)
does not cap every native allocation, Python or Arrow. Measure whole-command
RSS and scratch with Job T's process-tree runner from the text-probe draft
(#181), including database startup, loading, sorting, spill and teardown.
Record both memory and spill limits; a refusal under either limit is a
failed comparison, not grounds for silently increasing it. Use the same
final baseline, inputs and dependency versions for alternating 1/4/8-thread
trials on local and Lustre storage. Compare output values, index/column
order, encodings and layout before accepting timings; HDF5 files need not
be byte-identical.

The optional tests reuse the existing pandas/anndata merge oracles on all
three storage backends, and check mapping order, duplicate diagnostics,
transfer bounds and cleanup after failures. Install DuckDB explicitly to
run them; the base CI environment skips this benchmark-only module.
Correctness checks do not establish the Job T performance bar. Fair text
export/import competitors, cluster trials and the backend decision remain
open, and trials wait for the final 0.17 baseline.

### Existing probe metrics

- **CPU share** is (user + system time) / wall:
  - near 1, the step is computing;
  - well under 1, it is waiting on storage;
  - above 1, threads are working in parallel.
- **The slopes** are log(wall time) against log(input size), across an
  input and its slices. 1 means linear.
- **Caching:** before each run the input is dropped from the page cache
  (`posix_fadvise`, and `lfs ladvise` on Lustre), so a rerun on the same
  node isn't flattered. The `cache_drop` column says whether that worked.
- **Disk space:** each output is deleted after it is measured.
