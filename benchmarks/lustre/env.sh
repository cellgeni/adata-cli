# Sourced by every job (as $PROBE/scripts/env.sh): configuration and environment.
# shellcheck shell=bash
: "${PROBE:?PROBE must point at the probe directory}"
source "$PROBE/probe.conf"
export PROBE NFS_ROOT
export UV_CACHE_DIR=$PROBE/uv-cache
export PY=$PROBE/venv/bin/python
# ADATA, when set, is another build's command (a branch's venv) for Job E.
export ADATA=${ADATA:-$PROBE/venv/bin/adata}
export PATH=$PROBE/venv/bin:$PATH
export DUCKDB_EXT=$PROBE/duckdb-ext
# DuckDB's anndata extension is published for DuckDB 1.5.x only; its runs
# use this interpreter, which has DuckDB 1.5.3 and nothing else.
export DUCK15=$PROBE/venv-duckdb15/bin/python

# input_path LABEL: a configured input, or a slice made by prep.sh.
input_path() {
    local var="INPUT_$1"
    if [[ -n "${!var:-}" ]]; then echo "${!var}"; else echo "$PROBE/inputs/$1.h5ad"; fi
}

# all_labels: inputs, then their slices.
all_labels() {
    local l
    for l in $INPUTS; do echo "$l"; done
    for l in $OBS_SLICES; do echo "${l}_obs4"; echo "${l}_obs16"; done
    for l in $VAR_SLICES; do echo "${l}_var4"; echo "${l}_var16"; done
}

# nfs_labels: what the NFS tier runs on.
nfs_labels() {
    local l
    for l in $NFS_FULL; do echo "$l"; done
    for l in $OBS_SLICES; do echo "${l}_obs4"; echo "${l}_obs16"; done
    for l in $VAR_SLICES; do echo "${l}_var4"; echo "${l}_var16"; done
}
