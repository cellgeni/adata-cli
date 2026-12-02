#!/bin/bash
# Submit the whole probe to LSF. Run on a submit host, in a login shell:
#   PROBE=/lustre/.../engine-probe bash $PROBE/scripts/submit.sh
#
# Order, so that the engine measurements are not run against each other:
#   prep -> read(lustre) -> write(lustre) -> read(tmp) -> write(tmp)
#        -> text(lustre) -> text(tmp)
#   after write(tmp): Job A on Lustre and /tmp, one array per input, one
#        step at a time (%1); py-spy reruns after each profiled input
#   prep -> Job A on NFS (one array over every input and step, %1)
#        -> read(nfs) -> write(nfs)
set -euo pipefail
source "$PROBE/scripts/env.sh"
RUN=${RUN:-$(date +%m%d%H%M)}
STEPS_A="subset_obs_h5ad subset_obs_zarr subset_var split convert_zarr convert_gzip tenx_h5 tenx_mtx loom mtx export_obs export_obsm"
read -r -a STEP_LIST <<< "$STEPS_A"
N_STEPS=${#STEP_LIST[@]}
mkdir -p "$PROBE/logs" "$PROBE/results" "$PROBE/profiles" "$PROBE/work"

res() {  # res MEM_MB [TMP_MB]
    local sel="mem>$1"
    [[ -n "${2:-}" ]] && sel="$sel && tmp>$2"
    echo "select[$sel] rusage[mem=$1] span[hosts=1]"
}
sub() {  # sub NAME QUEUE CORES MEM_MB TMP_MB DEPEND -- command (env passed through)
    local name=$1 queue=$2 cores=$3 mem=$4 tmp=$5 dep=$6
    shift 6
    [[ "${1:-}" == -- ]] && shift
    local args=(-J "$name" -q "$queue" -G "$GROUP" -n "$cores" -M "$mem" -R "$(res "$mem" "$tmp")"
                -o "$PROBE/logs/%J_%I.out" -e "$PROBE/logs/%J_%I.err")
    [[ -n "$dep" ]] && args+=(-w "$dep")
    bsub "${args[@]}" "$@" | tee -a "$PROBE/logs/submitted_$RUN.txt"
}
size_mb() { local f; f=$(input_path "$1"); echo $(( $(stat -c %s "$f" 2>/dev/null || echo 0) / 1000000 )); }

P=ap${RUN}
sub "${P}_prep" long 2 16000 "" "" -- "$PROBE/scripts/prep.sh"

engines() {  # engines KIND TIER DEPEND TMP_MB
    KIND=$1 TIER=$2 sub "${P}_${1}_${2}" long 32 48000 "$4" "$3" -- "$PROBE/scripts/job_engines.sh"
}
read_mb=$(( $(size_mb "$READ_INPUT") + 30000 ))
text_mb=$(( $(size_mb "$TEXT_INPUT") * 3 + 30000 ))
engines read lustre "ended(${P}_prep)" ""
engines write lustre "ended(${P}_read_lustre)" ""
engines read tmp "ended(${P}_write_lustre)" "$read_mb"
engines write tmp "ended(${P}_read_tmp)" 40000
engines text lustre "ended(${P}_write_tmp)" ""
engines text tmp "ended(${P}_text_lustre)" "$text_mb"

for label in $(all_labels); do
    # Inputs and their slices: a slice's size is not known before prep,
    # so give every /tmp job room for the full input three times over.
    base=${label%%_obs*}
    base=${base%%_var*}
    tmp_mb=$(( $(size_mb "$base") * 3 + 30000 ))
    for tier in lustre tmp; do
        t=""
        [[ "$tier" == tmp ]] && t=$tmp_mb
        TIER=$tier LABEL=$label SRC=$(input_path "$label") STEPS=$STEPS_A \
            sub "${P}_A_${tier}_${label}[1-${N_STEPS}]%1" long 4 16000 "$t" "ended(${P}_write_tmp)" \
            -- "$PROBE/scripts/job_a.sh"
    done
done
for label in $PYSPY_LABELS; do
    TIER=lustre LABEL=$label SRC=$(input_path "$label") STEPS=$STEPS_A PYSPY=1 \
        sub "${P}_P_${label}[1-${N_STEPS}]%1" long 4 16000 "" "ended(${P}_A_lustre_${label})" \
        -- "$PROBE/scripts/job_a.sh"
done

items=()
for label in $(nfs_labels); do
    for step in $STEPS_A; do items+=("$label:$step"); done
done
TIER=nfs LABEL=nfs SRC="" STEPS="${items[*]}" \
    sub "${P}_A_nfs[1-${#items[@]}]%1" long 4 16000 "" "ended(${P}_prep)" -- "$PROBE/scripts/job_a.sh"
engines read nfs "ended(${P}_A_nfs)" ""
engines write nfs "ended(${P}_read_nfs)" ""
echo "submitted run $RUN; job ids in $PROBE/logs/submitted_$RUN.txt"
