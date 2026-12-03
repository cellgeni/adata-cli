#!/bin/bash
# Jobs B, C and D on one tier: read engines, write engines, text engines.
#
# Environment: PROBE, TIER (lustre | tmp | nfs), KIND (read | write | text);
# for write, optionally WRITE_TRIALS (io_write.py's --trials), ROUNDS and
# WRITE_GB (default 8, 2 on NFS) and WRITE_TAG (a suffix for the results file).
set -uo pipefail
source "$PROBE/scripts/env.sh"
SCRIPTS=$PROBE/scripts
LOG=$PROBE/logs/${KIND}_${TIER}.log
STAGE=$PROBE/results/stage_${KIND}_${TIER}.tsv

case "$TIER" in
    lustre) WORK=$PROBE/work/lustre/$KIND${LSB_JOBID:+-$LSB_JOBID} ;;
    nfs)    WORK=$NFS_ROOT/work/$KIND ;;
    tmp)    WORK=/tmp/adata-probe-${LSB_JOBID:-$$}-$KIND ;;
esac
rm -rf "$WORK"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
echo "$(date) host=$(hostname) tier=$TIER kind=$KIND work=$WORK" >> "$LOG"

# on_tier LABEL: the input's path on this tier, copied there (timed) when
# the tier is /tmp.
on_tier() {
    local src
    if [[ "$TIER" == nfs ]]; then echo "$NFS_ROOT/inputs/$1.h5ad"; return; fi
    src=$(input_path "$1")
    if [[ "$TIER" == tmp ]]; then
        "$PY" "$SCRIPTS/measure.py" --results "$STAGE" --tier tmp --label "$1" --step stage_in \
            --input "$src" --output "$WORK/$1.h5ad" --keep --log "$LOG" -- cp "$src" "$WORK/$1.h5ad" >&2
        echo "$WORK/$1.h5ad"
    else
        echo "$src"
    fi
}

case "$KIND" in
    read)
        label=$READ_INPUT
        [[ "$TIER" == nfs ]] && label=${READ_INPUT}_obs4
        file=$(on_tier "$label")
        extra=()
        [[ "$TIER" == lustre ]] && extra=(--anndata-slice "$(input_path "${READ_INPUT}_obs16")")
        "$PY" "$SCRIPTS/io_read.py" --file "$file" --tier "$TIER" \
            --out "$PROBE/results/read_${TIER}.jsonl" ${extra[@]+"${extra[@]}"} >> "$LOG" 2>&1 ;;
    write)
        gb=8
        [[ "$TIER" == nfs ]] && gb=2
        gb=${WRITE_GB:-$gb}
        extra=()
        [[ -n "${WRITE_TRIALS:-}" ]] && extra+=(--trials "$WRITE_TRIALS")
        [[ -n "${ROUNDS:-}" ]] && extra+=(--rounds "$ROUNDS")
        "$PY" "$SCRIPTS/io_write.py" --dir "$WORK/out" --tier "$TIER" --gb "$gb" \
            --out "$PROBE/results/write_${TIER}${WRITE_TAG:+_$WRITE_TAG}.jsonl" ${extra[@]+"${extra[@]}"} >> "$LOG" 2>&1 ;;
    text)
        file=$(on_tier "$TEXT_INPUT")
        "$PY" "$SCRIPTS/text_engines.py" --file "$file" --matrix "$TEXT_MATRIX" --dir "$WORK/out" \
            --tier "$TIER" --adata "$ADATA" --out "$PROBE/results/text_${TIER}.jsonl" >> "$LOG" 2>&1 ;;
esac
echo "$(date) done" >> "$LOG"
