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

## Job S: the 0.18 candidate against 0.17

Job S decides which 0.18 performance changes ship: gzip chunks compressed
on worker threads (#174), Matrix Market text formatted and parsed on
workers (#179) and coalesced sparse source reads (#184). It times real
`adata` commands end to end, the 0.17 baseline (tag `0.17.13`, `0d8c736`)
against the candidate at `--threads` 1, 4 and 8, paired on one node, on
the probe's Lustre and the node's `/tmp`.

- **Builds** (`setup_s.sh`): one venv a commit under `$PROBE/builds/<sha>/`,
  made with `uv sync --frozen` from that commit's own lock, plus the same
  pyinstrument in both. Commits come from a git mirror (`S_GIT`), or from
  copies of the repository (`BASE_SRC`, `CANDIDATE_SRC`) where the cluster
  cannot reach GitHub. The builds' `uv pip freeze` must match apart from
  adata itself, or setup and the jobs refuse to go on.
- **Workloads** (`job_s.sh`'s `command_for`), one group a job:
  - gzip (#174), from a gzip copy of the input that the baseline makes
    once (anndata writes h5ad uncompressed, and these commands keep their
    source's compression): `convert --compression gzip` of the plain
    input, `subset --obs` (every second cell), `concat` of the copy with
    itself, and `recast --layout` (CSR to CSC);
  - reads (#184): `concat` of the input with itself, `recast --dtype`
    (float32 and float64 swapped, `--force` so the rewrite alone is
    timed), `recast --layout`, and `subset --var` as a control;
  - mtx (#179): `export sparse` of a counts matrix to `.mtx.gz`, and
    `import sparse` of the baseline's export of it. The job refuses a
    matrix whose text is not all integers (`S_MTX_ALLOW_REAL=1` allows
    it). `gzip_mtx_import` (into the gzip copy) and `tenx_mtx_export`
    (`convert --to 10x-mtx`) can be added to `S_MTX_WORKLOADS`.
- **Order:** three rounds (`ROUNDS`). Each runs both tiers, each workload,
  and every variant of it back to back; the variants' order rotates by one
  each round and the tiers' order alternates. Round 1 runs the baseline
  first, so its output is the reference before any candidate runs.
  Afterwards every variant runs each workload once more under pyinstrument,
  on Lustre (`S_PROFILE=0` skips that), into `profiles/$RUN_NAME/`.
- **Each run:** a fresh folder, which holds the output, its staging copy,
  adata's scratch and `TMPDIR`; `sync`, then the inputs dropped from the
  page cache (`measure.drop_cache`, recorded); `measure_tree.py` for wall,
  user and system CPU, the sampled peak RSS of the whole process tree, the
  exact peak of the largest process and the folder's peak allocated size.
  ADATA_IO, ADATA_IO_BUFFER and ADATA_THREADS are cleared, so h5py reads
  for both builds and only `--threads` sets the workers.
- **Equivalence** (`equivalence.py`): each output is compared with the
  reference, the job's first baseline output of that workload: for HDF5
  the element tree, dtypes and HDF5 types, chunking, maxshape, filter
  pipeline, fill values, attributes and values hashed in 64 MiB blocks;
  for text the bytes after decompression. The result goes in the run's
  row; an output that differs has its manifest and differences saved in
  `differences/`. `python equivalence.py selftest` checks the checker.
- **Rows:** `results/$RUN_NAME/<label>_<group>/runs.jsonl`, one a run, with
  both commits, the build's freeze hash, input identity (path, bytes,
  mtime, inode), tier, round and position, requested and effective
  workers (as the candidate counts them on the node) and any cap it
  reported, wall, CPU, RSS, scratch, output size, exit code and the
  equivalence. Beside them: `prep.jsonl` (the timed copies and the
  baseline's gzip and MTX inputs), `builds/` (each freeze and versions),
  `meta/`, `reference/` and `node-<job>.txt`.

Submit, from a submit host, once the probe's scripts are copied
(`rsync -a benchmarks/lustre/ HOST:$PROBE/scripts/`) and `S_LABELS`,
`S_MTX_LABEL` and `S_MTX_MATRIX` are set in `probe.conf`:

```
PROBE=... CANDIDATE_SHA=<candidate sha> PARTS=jobs bash $PROBE/scripts/submit.sh
```

That submits `setup_s.sh` (`normal`, 2 cores, 8 GB), then, after it,
one `job_s.sh` per input in `S_LABELS` and group (gzip, reads) and one for
the MTX group on `S_MTX_LABEL`, each in `long` with 10 cores (8 workers and
the caller; `LSB_DJOB_NUMPROC` caps `--threads`, so fewer slots would time
fewer workers), 24 GB (`-M` and `rusage[mem=]`) and `select[tmp>...]` at
four times the input plus 20 GB: the input, its gzip copy, and `concat`'s
output, twice the input, or a transpose's output and buckets. `S_QUEUE`,
`S_CORES`, `S_MEM_MB`, `S_WORKERS`, `ROUNDS`, `RUN_NAME` (default `jobs`)
and the `S_*_WORKLOADS` override these; `BASE_SHA` defaults to `0d8c736`.
How long a job takes depends on its input; a run on the 55 GB store's
quarter may need `S_QUEUE=basement`.

To read the results, copy `results/$RUN_NAME` off the cluster:

```
python benchmarks/lustre/report_s.py RESULTS/jobs --tsv medians.tsv
```

It counts only timed runs that exited 0 with an equivalent output, and
prints, per input, workload, tier and variant, the median wall time, CPU,
peak RSS and peak scratch, the speed-up over the baseline and over the
candidate at one worker, and the memory ratio. Its last table says which
variants clear the release bar: at least 1.5x the baseline's speed or at
most half its peak memory on both tiers, every run equivalent, three runs
or more a tier.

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
