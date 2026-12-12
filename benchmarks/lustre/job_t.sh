#!/bin/bash
# Job T: text output end to end, adata against its process and DuckDB
# competitors, on one storage tier per job.
#
# For each input in T_INPUTS and each workload in T_WORKLOADS (csv: a
# dataframe to CSV; mtx: a sparse matrix to fractional Matrix Market,
# gzipped), adata first writes the reference output (--threads 1, untimed)
# and its digest. Then every variant runs T_ROUNDS times, the order turned
# by one each round so that no variant always runs first, each in a fresh
# directory, with the input dropped from the page cache first, under
# measure_tree.py (wall, summed process-tree RSS, peak disk in the run
# directory). Each output is checked against the reference (inflated, a
# block at a time) before its row is accepted; the run directory is then
# removed. Rows go to results/t_$TIER.jsonl with the commits, input
# identity, tier, worker count and the check; the job's settings, tool
# versions and `uv pip freeze` go beside them.
#
# Variants: adata (the build under test) at its default workers and at
# --threads N for each N in T_WORKERS; text_process.py at N processes;
# text_duckdb.py at N DuckDB threads.
#
# Environment (submit.sh's PARTS=t sets PROBE and TIER):
#   PROBE        probe root (env.sh, probe.conf, scripts/, results/, logs/)
#   TIER         lustre (read and write on Lustre) | local (the input copied
#                to the node's /tmp, untimed, and every output written there)
#   COMMITS      required: the SHAs under test, as "name=sha ...": the final
#                0.17 baseline, the feature build, this probe branch
#   T_PY         Python with the build under test, duckdb 1.5.3 and pyarrow
#                (default $PROBE/venv-jobt/bin/python)
#   T_ADATA      that build's adata (default beside T_PY; env.sh's ADATA is
#                the probe venv's, which may be another build)
#   T_INPUTS     input labels (default $TEXT_INPUT); T_FRAME (obs), T_MATRIX (X)
#   T_WORKLOADS  "csv mtx";  T_WORKERS "1 4 8";  T_ROUNDS 3 (at least 3)
#   T_CHUNK_CSV, T_CHUNK_MTX   --chunk of adata and DuckDB (10000 and 1000,
#                adata's defaults). The MTX reference is written at
#                T_CHUNK_MTX: adata chooses integer or float text per block.
#   T_PROCESS_CHUNK_CSV (128), T_PROCESS_CHUNK_MTX (16), T_PROCESS_BUDGET_MIB
#                (1024): text_process.py's own settings. Its budget allows
#                1 KiB an entry, so its MTX blocks are a few majors; an
#                output that differs from the reference is recorded, not
#                accepted.
#   T_DUCKDB_MEMORY (1GiB), T_DUCKDB_TEMP (64GiB): DuckDB's memory_limit and
#                max_temp_directory_size
set -uo pipefail
source "$PROBE/scripts/env.sh"
: "${TIER:?TIER must be lustre or local}"
: "${COMMITS:?set COMMITS to the SHAs under test, e.g. baseline=... feature=... text-probe=...}"
T_PY=${T_PY:-$PROBE/venv-jobt/bin/python}
T_ADATA=${T_ADATA:-$(dirname "$T_PY")/adata}
T_INPUTS=${T_INPUTS:-$TEXT_INPUT}
T_FRAME=${T_FRAME:-obs}
T_MATRIX=${T_MATRIX:-X}
T_WORKLOADS=${T_WORKLOADS:-csv mtx}
T_WORKERS=${T_WORKERS:-1 4 8}
T_ROUNDS=${T_ROUNDS:-3}
T_CHUNK_CSV=${T_CHUNK_CSV:-10000}
T_CHUNK_MTX=${T_CHUNK_MTX:-1000}
T_PROCESS_CHUNK_CSV=${T_PROCESS_CHUNK_CSV:-128}
T_PROCESS_CHUNK_MTX=${T_PROCESS_CHUNK_MTX:-16}
T_PROCESS_BUDGET_MIB=${T_PROCESS_BUDGET_MIB:-1024}
T_DUCKDB_MEMORY=${T_DUCKDB_MEMORY:-1GiB}
T_DUCKDB_TEMP=${T_DUCKDB_TEMP:-64GiB}
SCRIPTS=$PROBE/scripts
JOB=${LSB_JOBID:-$$}
STATUS=0
(( T_ROUNDS >= 3 )) || { echo "T_ROUNDS must be at least 3" >&2; exit 2; }
# "Default" means adata's own choice, not one inherited from the shell.
unset ADATA_THREADS

case "$TIER" in
    lustre) WORK=$PROBE/work/t_lustre/$JOB ;;
    local)  WORK=/tmp/adata-jobt-$JOB ;;
    *)      echo "TIER must be lustre or local" >&2; exit 2 ;;
esac
RESULTS=$PROBE/results/t_${TIER}.jsonl
LOG=$PROBE/logs/t_${TIER}_${JOB}.log
mkdir -p "$PROBE/results" "$PROBE/logs"
rm -rf "$WORK"
mkdir -p "$WORK/reference" "$WORK/runs"
trap 'rm -rf "$WORK"' EXIT

# What ran: settings, versions and every installed package.
FREEZE=$PROBE/results/t_${TIER}_${JOB}_freeze.txt
uv pip freeze --python "$T_PY" > "$FREEZE" 2>>"$LOG" || "$T_PY" -c 'import importlib.metadata as m
for d in sorted(m.distributions(), key=lambda d: d.metadata["Name"].lower()): print(d.metadata["Name"] + "==" + d.version)' > "$FREEZE"
"$T_PY" - "$PROBE/results/t_${TIER}_${JOB}_meta.json" <<EOF
import json, socket, subprocess, sys
import adata, duckdb, h5py, numpy, pyarrow
meta = {"job": "$JOB", "tier": "$TIER", "host": socket.gethostname(), "commits": "$COMMITS",
        "adata_command": "$T_ADATA", "python": sys.version, "adata": adata.__version__,
        "duckdb": duckdb.__version__, "pyarrow": pyarrow.__version__, "numpy": numpy.__version__,
        "h5py": h5py.__version__, "hdf5": h5py.version.hdf5_version,
        "settings": {k: v for k, v in {
            "inputs": "$T_INPUTS", "frame": "$T_FRAME", "matrix": "$T_MATRIX", "workloads": "$T_WORKLOADS",
            "workers": "$T_WORKERS", "rounds": "$T_ROUNDS", "chunk_csv": "$T_CHUNK_CSV",
            "chunk_mtx": "$T_CHUNK_MTX", "process_chunk_csv": "$T_PROCESS_CHUNK_CSV",
            "process_chunk_mtx": "$T_PROCESS_CHUNK_MTX", "process_budget_mib": "$T_PROCESS_BUDGET_MIB",
            "duckdb_memory": "$T_DUCKDB_MEMORY", "duckdb_temp": "$T_DUCKDB_TEMP",
            "lsb_djob_numproc": "${LSB_DJOB_NUMPROC:-}"}.items()}}
json.dump(meta, open(sys.argv[1], "w"), indent=1)
print(json.dumps(meta))
EOF
[[ $? -eq 0 ]] || { echo "the Job T interpreter lacks adata, duckdb or pyarrow: $T_PY" >&2; exit 2; }
echo "$(date) host=$(hostname) tier=$TIER work=$WORK commits=$COMMITS" >> "$LOG"

VARIANTS=(adata-default)
for w in $T_WORKERS; do VARIANTS+=("adata-t$w"); done
for w in $T_WORKERS; do VARIANTS+=("process-p$w"); done
for w in $T_WORKERS; do VARIANTS+=("duckdb-t$w"); done

command_for() {  # command_for VARIANT WORKLOAD INPUT OUTPUT: fills CMD
    local variant=$1 workload=$2 in=$3 out=$4 n=${1##*-[tp]}
    local element=$T_FRAME export=dataframe chunk=$T_CHUNK_CSV pchunk=$T_PROCESS_CHUNK_CSV
    if [[ "$workload" == mtx ]]; then
        element=$T_MATRIX export=sparse chunk=$T_CHUNK_MTX pchunk=$T_PROCESS_CHUNK_MTX
    fi
    case "$variant" in
        adata-default) CMD=("$T_ADATA" export "$export" "$in" "$element" -o "$out" --chunk "$chunk") ;;
        adata-t*)      CMD=("$T_ADATA" export "$export" "$in" "$element" -o "$out" --chunk "$chunk" --threads "$n") ;;
        process-p*)    CMD=("$T_PY" "$SCRIPTS/text_process.py" "$workload" "$in" "$element" -o "$out"
                            --processes "$n" --chunk "$pchunk" --budget-mib "$T_PROCESS_BUDGET_MIB" --no-space-check) ;;
        duckdb-t*)     CMD=("$T_PY" "$SCRIPTS/text_duckdb.py" "$workload" "$in" "$element" -o "$out"
                            --threads "$n" --chunk "$chunk" --memory-limit "$T_DUCKDB_MEMORY"
                            --max-temp-size "$T_DUCKDB_TEMP" --no-space-check) ;;
    esac
}
workers_of() { case "$1" in adata-default) echo default ;; *) echo "${1##*-[tp]}" ;; esac; }
drop_cache() {
    "$T_PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path
from measure import drop_cache; print(drop_cache(Path(sys.argv[2])))' "$SCRIPTS" "$1" 2>>"$LOG" || echo failed
}

for label in $T_INPUTS; do
    SRC=$(input_path "$label")
    IN=$SRC
    if [[ "$TIER" == local ]]; then
        IN=$WORK/$label.h5ad
        cp "$SRC" "$IN"
    fi
    for workload in $T_WORKLOADS; do
        case "$workload" in
            csv) NAME=out.csv ;;
            mtx) NAME=out.mtx.gz ;;
            *)   echo "unknown workload $workload" >&2; exit 2 ;;
        esac
        REF=$WORK/reference/${label}_$NAME
        command_for adata-t1 "$workload" "$IN" "$REF"
        echo "$(date) reference $label $workload: ${CMD[*]}" >> "$LOG"
        if ! "${CMD[@]}" >> "$LOG" 2>&1; then
            echo "reference failed for $label $workload; skipped" | tee -a "$LOG" >&2
            STATUS=1
            continue
        fi
        DIGEST=$("$T_PY" "$SCRIPTS/text_duckdb.py" digest "$REF")
        for (( round = 0; round < T_ROUNDS; round++ )); do
            n=${#VARIANTS[@]}
            for (( k = 0; k < n; k++ )); do
                variant=${VARIANTS[$(( (k + round) % n ))]}
                RUN=$WORK/runs/${label}_${workload}_${variant}_r$round
                rm -rf "$RUN"
                mkdir -p "$RUN"
                command_for "$variant" "$workload" "$IN" "$RUN/$NAME"
                cache=$(drop_cache "$IN")
                echo "$(date) round=$round position=$k $variant: ${CMD[*]}" >> "$LOG"
                "$T_PY" "$SCRIPTS/measure_tree.py" --out "$RUN.measure.jsonl" --log "$LOG" \
                    --label "${workload}-${variant}" --tier "$TIER" --scratch "$RUN" -- "${CMD[@]}" > /dev/null
                "$T_PY" "$SCRIPTS/text_duckdb.py" check "$RUN/$NAME" "$REF" --reference-digest "$DIGEST" \
                    --measurement "$RUN.measure.jsonl" --input "$IN" --results "$RESULTS" \
                    --set "job=$JOB" --set "commits=$COMMITS" --set "input_label=$label" --set "source=$SRC" \
                    --set "workload=$workload" --set "variant=$variant" --set "tool=${variant%%-*}" \
                    --set "workers=$(workers_of "$variant")" --set "round=$round" --set "position=$k" \
                    --set "cache_drop=$cache" --set "reference_sha256=$DIGEST" > /dev/null
                rm -rf "$RUN" "$RUN.measure.jsonl"
            done
        done
        rm -f "$REF"
    done
    [[ "$TIER" == local ]] && rm -f "$IN"
done
echo "$(date) done" >> "$LOG"
exit "$STATUS"
