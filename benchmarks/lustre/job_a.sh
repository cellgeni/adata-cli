#!/bin/bash
# Job A: today's adata on one input, one step per array element.
#
# Environment (set by submit.sh):
#   PROBE   probe root on Lustre (env.sh, meta/, results/, logs/)
#   TIER    lustre | tmp | nfs
#   LABEL   input label (its name lists and layout are in meta/$LABEL)
#   SRC     the input h5ad (on Lustre for lustre and tmp, on NFS for nfs)
#   STEPS   space-separated steps; element $LSB_JOBINDEX picks one.
#           An element may also be "label:step" when one array covers
#           several inputs (the NFS array); then LABEL and SRC come from
#           meta/inputs.tsv.
#   PROFILE 1 to run the step under pyinstrument (profiles in profiles/)
set -uo pipefail
source "$PROBE/scripts/env.sh"

read -r -a ALL <<< "$STEPS"
ITEM=${ALL[$(( ${LSB_JOBINDEX:-1} - 1 ))]}
if [[ "$ITEM" == *:* ]]; then
    LABEL=${ITEM%%:*}
    STEP=${ITEM#*:}
    SRC=$(awk -v l="$LABEL" -v t="$TIER" '$1==l && $2==t {print $3}' "$PROBE/meta/inputs.tsv")
else
    STEP=$ITEM
fi
META=$PROBE/meta/$LABEL
SUFFIX=""
[[ "${PROFILE:-0}" == 1 ]] && SUFFIX=_profile
RESULTS=$PROBE/results/a_${TIER}_${LABEL}${SUFFIX}.tsv
LOG=$PROBE/logs/a_${TIER}_${LABEL}_${STEP}${SUFFIX}.log
layout() { "$PY" -c "import json,sys; v=json.load(open('$META/layout.json'))['$1']; print('' if v is None else v)"; }

case "$TIER" in
    lustre) WORK=$PROBE/work/lustre/$LABEL/$STEP ;;
    nfs)    WORK=$NFS_ROOT/work/$LABEL/$STEP ;;
    tmp)    WORK=/tmp/adata-probe-${LSB_JOBID:-$$}-${LSB_JOBINDEX:-0} ;;
esac
rm -rf "$WORK"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT

m() {  # m STEP [measure.py options] -- command
    local step=$1; shift
    local prof=()
    [[ "${PROFILE:-}" == 1 ]] && prof=(--profile "$PROBE/profiles/${TIER}_${LABEL}_${step}.pyisession")
    "$PY" "$PROBE/scripts/measure.py" --results "$RESULTS" --tier "$TIER" --label "$LABEL" \
        --step "$step" --log "$LOG" ${prof[@]+"${prof[@]}"} "$@"
}

IN=$SRC
if [[ "$TIER" == tmp ]]; then
    IN=$WORK/in.h5ad
    m stage_in --input "$SRC" --output "$IN" --keep -- cp "$SRC" "$IN"
fi

echo "$(date) host=$(hostname) tier=$TIER label=$LABEL step=$STEP in=$IN work=$WORK" >> "$LOG"
case "$STEP" in
    subset_obs_h5ad)
        m "$STEP" --input "$IN" --output "$WORK/out.h5ad" -- \
            "$ADATA" subset "$IN" -o "$WORK/out.h5ad" --obs "$META/obs_half.txt" --no-space-check ;;
    subset_obs_zarr)
        m "$STEP" --input "$IN" --output "$WORK/out.zarr" -- \
            "$ADATA" subset "$IN" -o "$WORK/out.zarr" --obs "$META/obs_half.txt" --no-space-check ;;
    subset_var)
        m "$STEP" --input "$IN" --output "$WORK/out.h5ad" -- \
            "$ADATA" subset "$IN" -o "$WORK/out.h5ad" --var "$META/var_half.txt" --no-space-check ;;
    split)
        BY=$(layout split_by)
        if [[ -n "$BY" ]]; then
            m "$STEP" --input "$IN" --output "$WORK/split" -- \
                "$ADATA" split "$IN" --by "$BY" -o "$WORK/split" --no-manifest --no-space-check
        fi ;;
    convert_zarr)
        m "$STEP" --input "$IN" --output "$WORK/out.zarr" -- \
            "$ADATA" convert "$IN" -o "$WORK/out.zarr" --no-space-check ;;
    convert_gzip)
        m "$STEP" --input "$IN" --output "$WORK/out.h5ad" -- \
            "$ADATA" convert "$IN" -o "$WORK/out.h5ad" --compression gzip --no-space-check ;;
    tenx_h5)
        m tenx_h5 --input "$IN" --output "$WORK/out.h5" --keep -- \
            "$ADATA" convert "$IN" -o "$WORK/out.h5" --to 10x-h5 --force --no-space-check
        if [[ -f "$WORK/out.h5" ]]; then
            m tenx_h5_back --input "$WORK/out.h5" --output "$WORK/back.h5ad" -- \
                "$ADATA" convert "$WORK/out.h5" -o "$WORK/back.h5ad" --no-space-check
        fi ;;
    tenx_mtx)
        m "$STEP" --input "$IN" --output "$WORK/mtx" -- \
            "$ADATA" convert "$IN" -o "$WORK/mtx" --to 10x-mtx --force --no-space-check ;;
    loom)
        # loom stores X dense: only where that stays under 20 GB.
        if (( $(layout dense_bytes) <= 20000000000 )); then
            m "$STEP" --input "$IN" --output "$WORK/out.loom" -- \
                "$ADATA" convert "$IN" -o "$WORK/out.loom" --no-space-check
        fi ;;
    mtx)
        m export_mtx --input "$IN" --output "$WORK/X.mtx.gz" --keep -- \
            "$ADATA" export sparse "$IN" X -o "$WORK/X.mtx.gz"
        if [[ -f "$WORK/X.mtx.gz" ]]; then
            m import_mtx --input "$WORK/X.mtx.gz" --output "$WORK/imp.h5ad" -- \
                "$ADATA" import sparse "$IN" X "$WORK/X.mtx.gz" -o "$WORK/imp.h5ad" --no-space-check
        fi ;;
    export_obs)
        m "$STEP" --input "$IN" --output "$WORK/obs.csv" -- \
            "$ADATA" export dataframe "$IN" obs -o "$WORK/obs.csv" ;;
    export_var)
        m "$STEP" --input "$IN" --output "$WORK/var.csv" -- \
            "$ADATA" export dataframe "$IN" var -o "$WORK/var.csv" ;;
    export_obsm)
        KEY=$(layout obsm_first)
        if [[ -n "$KEY" ]]; then
            m "$STEP" --input "$IN" --output "$WORK/obsm.npy" -- \
                "$ADATA" export array "$IN" "obsm/$KEY" -o "$WORK/obsm.npy"
        fi ;;
    *)
        echo "unknown step $STEP" >&2; exit 2 ;;
esac
