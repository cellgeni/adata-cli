#!/bin/bash
# Submit the whole probe to LSF. Run on a submit host, in a login shell:
#   PROBE=/lustre/.../engine-probe bash $PROBE/scripts/submit.sh
#
# Order, so that the engine measurements are not run against each other:
#   prep -> read(lustre) -> write(lustre) -> read(tmp) -> write(tmp)
#        -> text(lustre) -> text(tmp) -> ceiling (Job F)
#   after write(tmp): Job A on Lustre and /tmp, one array per input, one
#        step at a time (%1); profiled reruns after each profiled input
#   prep -> Job A on NFS (one array over every input and step, %1)
#        -> read(nfs) -> write(nfs)
#
# PARTS=profile submits only the profiled reruns, PARTS=chunks only
# Job E (a command by --chunk, on CHUNK_LABELS; WHAT and CHUNKS as in
# job_chunks.sh), PARTS=ceiling only Job F, and PARTS=write only Job C on
# Lustre (WRITE_TRIALS and ROUNDS as in job_engines.sh), after AFTER (an LSF
# dependency expression such as "done(123)") when it is set. PARTS=jobs
# submits Job S (job_s.sh, after setup_s.sh builds its venvs): one job for
# each input in S_LABELS and each workload group (gzip, reads), and one for
# the MTX workloads on S_MTX_LABEL; CANDIDATE_SHA is required, and the S_*
# settings pass through. RUN reuses
# an earlier run's job-name prefix. AVOID_HOSTS keeps jobs off those hosts;
# ON_HOST sends them to one.
set -euo pipefail
source "$PROBE/scripts/env.sh"
RUN=${RUN:-$(date +%m%d%H%M)}
STEPS_A="subset_obs_h5ad subset_obs_zarr subset_var split convert_zarr convert_gzip tenx_h5 tenx_mtx loom mtx export_obs export_var export_obsm"
read -r -a STEP_LIST <<< "$STEPS_A"
N_STEPS=${#STEP_LIST[@]}
mkdir -p "$PROBE/logs" "$PROBE/results" "$PROBE/profiles" "$PROBE/work"

res() {  # res MEM_MB [TMP_MB]; AVOID_HOSTS: hosts never to run on
    local sel="mem>$1" host
    [[ -n "${2:-}" ]] && sel="$sel && tmp>$2"
    for host in ${AVOID_HOSTS:-}; do sel="$sel && hname!='$host'"; done
    echo "select[$sel] rusage[mem=$1] span[hosts=1]"
}
sub() {  # sub NAME QUEUE CORES MEM_MB TMP_MB DEPEND -- command (env passed through)
    local name=$1 queue=$2 cores=$3 mem=$4 tmp=$5 dep=$6
    shift 6
    [[ "${1:-}" == -- ]] && shift
    local args=(-J "$name" -q "$queue" -G "$GROUP" -n "$cores" -M "$mem" -R "$(res "$mem" "$tmp")"
                -o "$PROBE/logs/%J_%I.out" -e "$PROBE/logs/%J_%I.err")
    [[ -n "$dep" ]] && args+=(-w "$dep")
    [[ -n "${ON_HOST:-}" ]] && args+=(-m "$ON_HOST")
    bsub "${args[@]}" "$@" | tee -a "$PROBE/logs/submitted_$RUN.txt"
}
size_mb() { local f; f=$(input_path "$1"); echo $(( $(stat -c %s "$f" 2>/dev/null || echo 0) / 1000000 )); }

P=ap${RUN}
profile() {  # profile LABEL DEPEND: every step of Job A on Lustre, under pyinstrument
    TIER=lustre LABEL=$1 SRC=$(input_path "$1") STEPS=$STEPS_A PROFILE=1 \
        sub "${P}_P_$1[1-${N_STEPS}]%1" long 4 16000 "" "$2" -- "$PROBE/scripts/job_a.sh"
}
chunks() {  # chunks LABEL DEPEND: Job E on one input (WHAT, CHUNKS, TAG, ADATA pass through)
    LABEL=$1 SRC=$(input_path "$1") \
        sub "${P}_C_$1${WHAT:+_$WHAT}${TAG:+_$TAG}" long 2 16000 "" "$2" -- "$PROBE/scripts/job_chunks.sh"
}
s_jobs() {  # s_jobs DEPEND: Job S, its builds first, then a job an input and workload group
    : "${CANDIDATE_SHA:?CANDIDATE_SHA must name the 0.18 candidate commit}"
    export CANDIDATE_SHA BASE_SHA=${BASE_SHA:-0d8c736} RUN_NAME=${RUN_NAME:-jobs}
    # 8 workers and the caller need 9 cores to be real: 10 leaves one for
    # the sampler and the kernel's I/O. LSB_DJOB_NUMPROC caps --threads, so
    # fewer slots would quietly time fewer workers (each row records them).
    local queue=${S_QUEUE:-long} cores=${S_CORES:-10} mem=${S_MEM_MB:-24000} dep=$1 label
    local gzip=${S_GZIP_WORKLOADS:-gzip_convert gzip_subset_obs gzip_concat gzip_recast_layout}
    local reads=${S_READ_WORKLOADS:-concat recast_dtype recast_layout subset_var}
    local mtx=${S_MTX_WORKLOADS:-mtx_export mtx_import}
    sub "${P}_S_setup" normal 2 8000 "" "$dep" -- "$PROBE/scripts/setup_s.sh"
    dep="done(${P}_S_setup)"
    # /tmp holds the input, its gzip copy, and the largest output with its
    # scratch (concat's is twice the input; a transpose's output and buckets
    # about as much): four times the input, plus room.
    for label in ${S_LABELS:-spatial cells_obs4}; do
        S_LABEL=$label S_GROUP=gzip S_WORKLOADS=$gzip \
            sub "${P}_S_${label}_gzip" "$queue" "$cores" "$mem" $(( $(size_mb "$label") * 4 + 20000 )) "$dep" \
            -- "$PROBE/scripts/job_s.sh"
        S_LABEL=$label S_GROUP=reads S_WORKLOADS=$reads \
            sub "${P}_S_${label}_reads" "$queue" "$cores" "$mem" $(( $(size_mb "$label") * 4 + 20000 )) "$dep" \
            -- "$PROBE/scripts/job_s.sh"
    done
    label=${S_MTX_LABEL:-$TEXT_INPUT}
    S_LABEL=$label S_GROUP=mtx S_WORKLOADS=$mtx S_MTX_MATRIX=${S_MTX_MATRIX:-${TEXT_MATRIX:-X}} \
        sub "${P}_S_${label}_mtx" "$queue" "$cores" "$mem" $(( $(size_mb "$label") * 4 + 20000 )) "$dep" \
        -- "$PROBE/scripts/job_s.sh"
}
case "${PARTS:-all}" in
    jobs)    s_jobs "${AFTER:-}" ;;
    profile) for label in $PROFILE_LABELS; do profile "$label" "${AFTER:-}"; done ;;
    chunks)  for label in ${CHUNK_LABELS:-$INPUTS}; do chunks "$label" "${AFTER:-}"; done ;;
    ceiling) sub "${P}_ceiling" long 32 32000 "" "${AFTER:-}" -- "$PROBE/scripts/job_ceiling.sh" ;;
    write)   KIND=write TIER=lustre \
                 sub "${P}_write_lustre${WRITE_TAG:+_$WRITE_TAG}" long 32 48000 "" "${AFTER:-}" -- "$PROBE/scripts/job_engines.sh" ;;
esac
if [[ "${PARTS:-all}" != all ]]; then
    echo "submitted run $RUN; job ids in $PROBE/logs/submitted_$RUN.txt"
    exit 0
fi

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
sub "${P}_ceiling" long 32 32000 "" "ended(${P}_text_tmp)" -- "$PROBE/scripts/job_ceiling.sh"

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
for label in $PROFILE_LABELS; do profile "$label" "ended(${P}_A_lustre_${label})"; done

items=()
for label in $(nfs_labels); do
    for step in $STEPS_A; do items+=("$label:$step"); done
done
TIER=nfs LABEL=nfs SRC="" STEPS="${items[*]}" \
    sub "${P}_A_nfs[1-${#items[@]}]%1" long 4 16000 "" "ended(${P}_prep)" -- "$PROBE/scripts/job_a.sh"
engines read nfs "ended(${P}_A_nfs)" ""
engines write nfs "ended(${P}_read_nfs)" ""
echo "submitted run $RUN; job ids in $PROBE/logs/submitted_$RUN.txt"
