# Storage and engine probe

Measures, on an LSF cluster, where adata's time goes on big h5ad files and
which I/O engine would make it scale. Three storage tiers are compared:
Lustre, a compute node's local `/tmp`, and NFS.

- **Job A**: today's `adata`, one step per job, on each input and its 1/4
  and 1/16 slices. The steps are subset (obs to h5ad and to Zarr, var),
  split, convert (Zarr, gzip h5ad, 10x-h5 and back, 10x-mtx, loom), export
  and import MTX, export obs and export obsm. For each it records wall,
  CPU, peak RSS and bytes.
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

## Reading the results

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
