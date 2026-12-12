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

### 0.18 process prototypes and whole-command memory

`text_process.py` is a benchmark-only competitor for Job T, not a new
`adata` backend. It handles HDF5 dataframe CSV export and CSR/CSC MTX export
using spawned processes. Each process opens the source independently and
checks its identity before and after its reads. It runs no nested compute
pool. The parent owns the staged output and writes results in order.

Run it from the feature checkout (or copy the script beside the other
probe scripts), with the same installed adata dependencies as the CLI:

```bash
python -m benchmarks.lustre.text_process csv input.h5ad obs -o obs.csv --processes 4 --chunk 128
python -m benchmarks.lustre.text_process mtx input.h5ad X -o counts.mtx.gz --processes 4 --chunk 128
```

Use the same `--chunk` on the CLI reference. For MTX it sets the major-axis
block whose floating-point formatting must be preserved; all decompressed
text must compare exactly. Each child holds one task/result, within its
share of `--budget-mib` (128 by default). The budget covers arrays, text,
formatting and transport buffers, excluding each Python interpreter's
fixed memory. A column/block too large for its allowance is refused with
an instruction to reduce `--chunk`. Variable-length strings have no known
width before reading and are checked after decoding a bounded row block.
The prototype has no cache of an entire category dictionary. Its restricted
scope must be recorded with results; it is not a substitute for every CLI
validation or format path.

`measure_tree.py` times the complete command and samples the simultaneous
sum of its RSS and its descendants' RSS. It includes startup, input reads,
transport, spill and final writes. It records the sampling interval and
whether RSS sampling succeeded; a false `rss_complete` disqualifies the
memory comparison. It also samples allocated disk space in a dedicated run
directory, so staged outputs and scratch count together. Sampled peaks can
miss shorter spikes; keep the same intervals and report them. Shared pages
count in each process's RSS, not as unique physical memory.

```bash
python -m benchmarks.lustre.measure_tree --out results.jsonl --log run.log --label csv-process-4 --tier local --scratch run-output -- python -m benchmarks.lustre.text_process csv input.h5ad obs -o run-output/obs.csv --processes 4 --chunk 128
```

`text_duckdb.py` is Job T's DuckDB competitor, benchmark-only too. Python
reads bounded row blocks with h5py, through adata's element readers, and
hands each to DuckDB as an Arrow batch; DuckDB formats the numbers, quotes
and joins the fields, gzips and writes the file in one `COPY ... TO`, in
the source's order. Its spill goes to a scratch folder named after the
output, removed afterwards, so memory is `--chunk` plus `--memory-limit`.
The CSV equals `adata export dataframe` byte for byte, and the Matrix
Market text `adata export sparse` at the same `--chunk` once inflated (a
dense matrix is refused, as adata refuses it). Python still decodes text,
looks up category labels, formats float32 and float16 CSV columns (with
numpy: DuckDB's float32 text is not always the shortest), and tests each
MTX block for whole numbers; the script's docstring says why for each.
Every SQL number format is checked against adata's own at start, and one
that disagrees falls back to Python for the run, said on stderr. `check`
compares two outputs a block at a time, inflating gzip.

```bash
python -m benchmarks.lustre.text_duckdb csv input.h5ad obs -o obs.csv --threads 4 --chunk 10000
python -m benchmarks.lustre.text_duckdb mtx input.h5ad X -o X.mtx.gz --threads 4 --chunk 1000 --memory-limit 1GiB
python -m benchmarks.lustre.text_duckdb check X.mtx.gz reference.mtx.gz
```

`job_t.sh` is Job T, one storage tier per job: Lustre, or the node's
`/tmp` with the input copied there first. For each input and each
workload (obs to CSV, X to fractional `.mtx.gz`) adata writes the
reference (`--threads 1`, untimed); then each variant runs at least three
rounds, the order turned by one each round: adata at its default and at
`--threads` 1, 4 and 8, `text_process.py` at 1, 4 and 8 processes, and
`text_duckdb.py` at 1, 4 and 8 threads. Every run gets a fresh directory,
a cache drop (`measure.drop_cache`) and `measure_tree.py`, and its output
is checked against the reference before its row is `accepted`. Rows in
`results/t_<tier>.jsonl` carry the commits, input identity (path, size,
mtime), tier, worker count, wall, sampled process-tree RSS, peak disk
in the run directory and the check; `t_<tier>_<job>_meta.json` and
`_freeze.txt` beside them hold the settings, versions and `uv pip freeze`.
The header of `job_t.sh` lists its settings (`T_INPUTS`, `T_WORKERS`,
`T_ROUNDS`, the chunks, text_process's budget, DuckDB's memory).

Job T runs in a venv of its own holding the build under test, DuckDB
1.5.3 and pyarrow (the probe's main venv has another DuckDB for Job B), and
needs the commits named, since the copied repository has no `.git`:

```bash
uv venv --python 3.12 $PROBE/venv-jobt
uv pip install --python $PROBE/venv-jobt/bin/python "$PROBE/repo" duckdb==1.5.3 pyarrow==26.0.1
PROBE=... PARTS=t COMMITS="baseline=<0.17 sha> feature=<sha> text-probe=<sha>" bash $PROBE/scripts/submit.sh
```

The DuckDB join competitor for merge, `merge_duckdb.py` (#182), is not
part of `job_t.sh`: it replaces `import dataframe --merge`'s key sort and
join inside `adata.commands.merge`, so it runs from a checkout that also
has the `codex/0.18-merge-duckdb` branch, with that checkout installed in
its venv.

Before Jobs S/T, record the final 0.17 baseline and feature SHAs, resolved
dependencies and inputs, and make a fresh output directory for each run.
Run variants sequentially at 1/4/8 workers on both local and Lustre storage,
alternating their order for at least three rounds. Record cache-drop success
with the existing `measure.drop_cache` helper, and include a separately
labelled profiling run. Compare CSV bytes or decompressed MTX bytes, and
validate imported stores with the same bounded semantic checks, before
accepting any speed or memory result. The old Job D DuckDB MTX path casts
values to float64 and does not implement the complete import contract;
its timings alone cannot choose a 0.18 backend; `text_duckdb.py` replaces
it for Job T, and `merge_duckdb.py` covers merge semantics.

The release bar is at least 1.5× end-to-end speed or at most half peak
memory on both storage tiers, with equivalent results. Neither prototype
correctness checks nor a kernel timing meet that bar. Do not submit these
jobs against the unfinished 0.17 baseline.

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
