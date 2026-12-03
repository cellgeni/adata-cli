#!/bin/bash
# Job E: one command at several --chunk sizes, on Lustre, to see what the
# block size costs when a store is read in many small pieces.
#
# Environment (set by submit.sh):
#   PROBE, LABEL, SRC   as for job_a.sh
#   WHAT     export_obs (default): `export dataframe obs` to CSV; or
#            subset_obs: `subset --obs` of every second cell to h5ad, whose
#            sparse matrices are read --chunk rows' worth of entries a block
#   CHUNKS   block sizes in rows (default "1000 10000 100000 1000000")
#   REPEATS  rounds (default 2); each runs every size once, odd rounds in
#            the order given and even rounds reversed, so a drift in the
#            filesystem's load over the job does not favour one size
#   TAG      names the build when ADATA is another one: the steps are
#            WHAT_TAG_chunkN, and the work folder is its own
set -uo pipefail
source "$PROBE/scripts/env.sh"
WHAT=${WHAT:-export_obs}
CHUNKS=${CHUNKS:-1000 10000 100000 1000000}
REPEATS=${REPEATS:-2}
read -r -a SIZES <<< "$CHUNKS"
STEP=$WHAT${TAG:+_$TAG}
WORK=$PROBE/work/lustre/$LABEL/chunks_$STEP
case "$WHAT" in
    export_obs) OUT=$WORK/obs.csv
                CMD=("$ADATA" export dataframe "$SRC" obs -o "$OUT") ;;
    subset_obs) OUT=$WORK/out.h5ad
                CMD=("$ADATA" subset "$SRC" -o "$OUT" --obs "$PROBE/meta/$LABEL/obs_half.txt"
                     --no-space-check) ;;
    *) echo "unknown WHAT $WHAT" >&2; exit 2 ;;
esac
rm -rf "$WORK"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
RESULTS=$PROBE/results/chunks_lustre_${LABEL}.tsv
LOG=$PROBE/logs/chunks_lustre_${LABEL}.log
echo "$(date) host=$(hostname) label=$LABEL what=$STEP adata=$ADATA in=$SRC chunks=$CHUNKS repeats=$REPEATS" >> "$LOG"

for (( round = 1; round <= REPEATS; round++ )); do
    order=("${SIZES[@]}")
    if (( round % 2 == 0 )); then
        order=()
        for (( i = ${#SIZES[@]} - 1; i >= 0; i-- )); do order+=("${SIZES[$i]}"); done
    fi
    for chunk in "${order[@]}"; do
        "$PY" "$PROBE/scripts/measure.py" --results "$RESULTS" --tier lustre --label "$LABEL" \
            --step "${STEP}_chunk$chunk" --log "$LOG" --input "$SRC" --output "$OUT" -- \
            "${CMD[@]}" --chunk "$chunk"
    done
done
