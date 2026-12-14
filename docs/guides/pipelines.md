---
title: Pipelines and containers
parent: Guides
nav_order: 6
---

# Pipelines and containers
{: .no_toc }

1. TOC
{:toc}

## The container image

Every release is published as `quay.io/cellgeni/adata-cli:<version>`, and the
latest as `:latest`. The image has the `pickle` and `spatial` extras and
[duckdb](https://duckdb.org) in it, and sets no entrypoint, as Nextflow
needs, so name the command:

```bash
docker run --rm -v "$PWD":/data quay.io/cellgeni/adata-cli:0.16.1 \
    adata view /data/data.h5ad

singularity exec docker://quay.io/cellgeni/adata-cli:0.16.1 \
    adata view data.h5ad
```

{: .important }
Pin the version in a pipeline. `:latest` moves with every release, and a
rerun months later would use different code.

The image runs under any user id and on a read-only root filesystem: a
Singularity or Apptainer bind of your home directory cannot shadow its
packages, and Python's caches go to `/tmp`.

From 0.17.14 each release is built for `linux/amd64` and `linux/arm64`
(Graviton, Ampere, Apple silicon), and Docker pulls the one for your
machine. Each carries an SBOM, listing every Python and Debian package in
it, and the provenance of its build:

{% raw %}
```bash
docker buildx imagetools inspect quay.io/cellgeni/adata-cli:<version> \
    --format '{{ json .SBOM }}'
```
{% endraw %}

From 0.17.5 it runs as an unprivileged user (uid 10001, working directory
`/home/adata`) rather than root when nothing says otherwise. Singularity and
Apptainer always run it as you. With Docker, the user it runs as has to be
able to read your files and write to the output's directory, so run it as
yourself:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/data \
    quay.io/cellgeni/adata-cli:0.17.5 \
    adata convert /data/counts.csv -o /data/counts.h5ad
```

and in Nextflow with Docker, set `docker.runOptions = '-u $(id -u):$(id -g)'`,
as nf-core pipelines do.

In a Nextflow process:

```nextflow
process SUBSET {
    container 'quay.io/cellgeni/adata-cli:0.16.1'
    memory '2 GB'

    input:
    tuple val(id), path(h5ad), path(barcodes)

    output:
    tuple val(id), path("${id}.subset.h5ad")

    script:
    """
    adata subset ${h5ad} -o ${id}.subset.h5ad --obs ${barcodes}
    """
}
```

The image leaves `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` unset. `adata`
is I/O-bound, so setting them to 1 in the pipeline's `env` scope costs nothing
on a shared node and stops numpy sizing its thread pool to the whole machine.

## Outputs appear whole or not at all

Every command that writes a store writes it beside its destination, as
`out.adata-tmp.h5ad`, and renames it into place only when it is complete. An
existing output is first renamed aside to `out.adata-old.h5ad`, and deleted
once the new one is in place. So:

- a failed command leaves no partial output for the next step to read as if
  it were whole, even when the failure is the last flush to disk;
- an existing output, or with `--inplace` the source, survives a failure;
- the temporary store sits in the output's directory, on the same filesystem,
  which needs room for it, not the system's `/tmp`. Commands that can write
  a large store check that room first; see
  [Writing outputs](../reference/commands.md#writing-outputs).

A scheduler's SIGTERM (a time limit, `scancel`, `bkill`) is handled like any
other failure: the temporary store is removed and the command exits with
code 143. Two runs writing the same output cannot overlap: the second is
refused while the first holds `out.h5ad.adata-lock`.

A run killed outright (by the out-of-memory killer, with SIGKILL) cannot
clean up after itself, and the next run that would write the same output
refuses to start:

```
Error: 'out.adata-tmp.h5ad' already exists, probably left by an interrupted
run. Check what it holds, remove it, and try again.
```

An `adata-tmp` store is always incomplete: delete it. An `adata-old` store is
the previous output, left because the run died between the two renames: if
`out.h5ad` is missing, rename `out.adata-old.h5ad` back; otherwise delete it.
A leftover `out.h5ad.adata-lock` goes too, once no run is writing.

{: .note }
In Nextflow, a retried task starts in a fresh work directory and never sees
leftovers. They arise when a script writes outside its work directory.

## Memory and `--chunk`

Memory follows `--chunk` rather than the size of the input. The defaults suit
most data:

| Commands | `--chunk` | Unit |
|---|---|---|
| `subset`, `split`, `concat`, `recast` | 1,024 | rows of a dense matrix |
| `export dataframe` | 10,000 | rows |
| `export array` | 100,000 | elements |
| `export sparse` | 1,000 | rows of a CSR matrix, columns of a CSC one |
| `import array` | 1,048,576 | elements |

A dense block holds `--chunk` × n_var values, so lower it for very wide dense
matrices. It must be at least 1; zero or a negative value is a usage error. Sparse matrices stream in blocks too: in `subset` and `split`, about as
many entries a block as `--chunk` rows hold, and never less than 32 MiB of
them, since a smaller read spends most of its time waiting on a network
filesystem. obs and var columns are read
whole, which is what grows with the number of cells.

Three things are set by the store's layout rather than by `--chunk`, each
bounded:

- A read takes whole chunks of the source, up to 32 MiB.
- An output is written a whole shard or chunk at a time, so its rows are
  held until one is full: at most 8 MiB, and 128 MiB across the outputs
  `split` writes at once. Encoding a shard holds about four times its
  size again, one shard at a time.
- `split` writes up to 128 outputs a pass, an HDF5 one about 0.6 MB open.

See [Writing outputs](../reference/commands.md#writing-outputs).
[Benchmarks](../reference/benchmarks.md) gives peak memory per command on a
50,000 × 20,000 store, measured on every release: between 70 and 330 MB in
0.16.1. A request of 1 to 2 GB leaves room for larger stores.

A loom output is dense by definition, so `convert` to `.loom` warns above
10 GB before compression.

On a cluster's shared filesystem, [Performance on cluster
storage](../reference/cluster-storage.md) measures each command, and what
`--chunk` does to its time.

What `--chunk` does not bound, held whole by design:

- obs and var columns, which is what grows with the number of cells;
- an image: `export image` reads its array whole, `import image` decodes
  its file whole, and a Visium conversion decodes each tissue image whole
  (a PNG can only be read whole) before copying it in strips;
  `--no-images` leaves them out;
- a pycisTopic pickle, which cannot be read in part;
- a JSON document: `import dict` parses the file whole, and `export dict`
  builds its JSON whole (`--max-elements` bounds each array, not the sum);
- the whole matrix, when asked for with `--in-memory` (`recast`'s transpose,
  `export sparse`).

## Huge pages

numpy asks Linux for huge pages (2 MiB) for every array of 4 MiB or more.
On a node whose memory is fragmented, the kernel's default makes each such
allocation wait while it tries to free a huge page, and a step that takes
seconds can take hours, nearly all of it system time. adata turns the
request off for its run. To keep it, set `NUMPY_MADVISE_HUGEPAGE=1`.

## Exit codes and output streams

| Exit code | Meaning |
|---|---|
| 0 | Done. Warnings, if any, are on stderr |
| 1 | Refused or failed. One line on stderr starting `Error:` says why; nothing was written |
| 2 | A usage error: an unknown option, a missing argument, an input path that does not exist |
| 143 | Stopped by SIGTERM (a scheduler's time limit, `scancel`, `bkill`); the partial output was removed |

Data goes to stdout and everything else (progress, notes, warnings, errors)
to stderr, so `adata export dataframe in.h5ad obs > obs.csv` is clean, and
`2> adata.log` keeps the log. Written to a file or a pipe rather than a
terminal, neither stream holds colour codes or a spinner, and a refusal or
failure (exit code 1) is one line however long, so `grep '^Error:'
adata.log` finds it whole. A warning is one line too, starting `Warning:`,
Python's own warnings included. A usage error (exit code 2) is the argument
parser's own message, in a box. A command whose results go to a reader
that stops early, such as `head`, ends quietly with exit code 0, so this
passes under `set -o pipefail`:

```bash
adata ls data.h5ad -1 | head -1
```

A command that writes a store prints only messages, on stderr. If their
reader stops (`2>&1 | head`), the rest are dropped and the command finishes:
its exit code says whether it wrote its output. A name from a store that
holds a control character prints it as an escape (`\n`, `\x1b`), so `ls -1`
gives exactly one path a line.

## Zarr v2 and v3

Outputs keep their source's Zarr version, so a v2 store is never quietly
upgraded:

- A command on a Zarr store writes the same version.
- `concat` writes the version its Zarr inputs share; inputs of different
  versions give v3.
- A Zarr store written from an input that is not Zarr, such as an `.h5ad`, is v3.
- `--zarr-format 2` or `3` chooses, on `create`, `subset`, `split`, `concat`,
  `convert` and `recast`.

anndata reads Zarr v3 from 0.12, which needs zarr-python 3; for an older
reader downstream, write v2. A writable Zarr store's consolidated metadata is
rewritten when `adata` closes it, so anndata, which trusts that index, sees
the new members.

## Worker threads

Set `ADATA_THREADS` or pass `--threads` to commands that offer it. Both are
capped by process affinity and the batch allocation: `LSB_DJOB_NUMPROC`
for LSF, `SLURM_CPUS_PER_TASK` for SLURM. Without a requested count the
limit is eight available CPUs. Use one worker when memory is tight or when
comparing with serial execution. See the [worker memory limits](../reference/commands.md#worker-threads).

## Name each sample at ingest

Use the same cell names in individual sample analyses and in the pooled
object. Keep the original barcode for fragments or metadata that still use it:

```bash
adata convert sample1/filtered_feature_bc_matrix.h5 -o s1.h5ad --key s1 --index-unique _ --label sample --keep-obs-names barcode
adata convert sample2/filtered_feature_bc_matrix.h5 -o s2.h5ad --key s2 --index-unique _ --label sample --keep-obs-names barcode
adata concat s1.h5ad s2.h5ad -o pooled.h5ad
```

Each sample key must be distinct. This does not repair duplicate barcodes
within a sample. The pooled object has the cells, names and values that
`adata concat` with `--keys s1,s2 --index-unique _ --label sample` gives the
raw samples, but `sample`'s categories come out in natural order (`s1`,
`s2`, `s10`) rather than the order the keys were given in. The
[convert reference](../reference/commands.md#convert) gives the collision
rules and same-format copy behavior.
