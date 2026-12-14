#!/bin/bash
# Job S: the 0.18 candidate against the 0.17 baseline, end to end, paired on
# one node. It decides which of three 0.18 changes ship: gzip chunks
# compressed on worker threads (#174), Matrix Market text formatted and
# parsed on workers (#179), and larger, coalesced sparse source reads
# (#184). Each job runs one input (S_LABEL) and one group of workloads
# (S_WORKLOADS); submit.sh PARTS=jobs submits a job for each.
#
# Variants: the baseline (BASE_SHA, tag 0.17.13), which has one mode, and
# the candidate (CANDIDATE_SHA) at each worker count in S_WORKERS, passed
# as --threads. Both are venvs that setup_s.sh built from their commits
# with each commit's uv.lock, and the job refuses builds whose dependencies
# differ. h5py reads for both: ADATA_IO and ADATA_IO_BUFFER are removed, and
# ADATA_THREADS too, so only --threads sets the worker count. The count
# the candidate takes on this node (CPU affinity and LSB_DJOB_NUMPROC cap
# it) is recorded in every row, beside any cap it reported.
#
# Tiers: the probe's Lustre (S_LUSTRE_COPY=1, the default, copies the input
# there first, so that reads and writes are on the probe's own filesystem)
# and the node's local disk (S_TMP_ROOT, default /tmp). Every pair runs on
# this one node.
#
# Order: ROUNDS rounds (default 3). A round runs each tier, each workload on
# it, and every variant of that workload back to back, so a pair is
# neighbours in time. The variants' order rotates by one each round (round
# 1 runs the baseline first, which makes its output the workload's
# reference before any candidate run), and the tiers' order alternates.
# After the rounds, each variant runs each workload once more on
# S_PROFILE_TIER under pyinstrument (S_PROFILE=0 skips that); those rows
# are apart and never timed with the rest.
#
# Each run gets a fresh folder, which holds its output, the output's
# staging copy, any scratch adata writes beside it, and TMPDIR, so its peak
# allocated size is the run's disk use. Before each run the inputs are
# dropped from the page cache (measure.drop_cache, best effort, recorded).
# After it the output is compared with the reference (equivalence.py: the
# HDF5 tree, dtypes, chunking, filters and values in 64 MiB blocks, or the
# decompressed text), the result written in the run's row, and the folder
# deleted. A row that is not equivalent does not count (report_s.py).
#
# Environment (submit.sh passes these through):
#   PROBE          probe root on Lustre
#   CANDIDATE_SHA  the 0.18 candidate commit (required)
#   BASE_SHA       the baseline commit (default 0d8c736, tag 0.17.13)
#   S_LABEL        the probe.conf input label to run (required)
#   S_WORKLOADS    the workloads to run (required; see command_for below)
#   S_GROUP        a name for the workload group, in the job's tag
#   S_WORKERS      the candidate's worker counts (default "1 4 8")
#   ROUNDS         timed rounds (default 3)
#   S_TIERS        "lustre tmp" by default
#   S_TMP_ROOT     the node-local tier's folder (default /tmp)
#   S_LUSTRE_COPY  1 to copy the input to the probe's Lustre first (default 1)
#   S_MTX_MATRIX   the matrix the MTX workloads export (default X)
#   S_MTX_TARGET   where mtx_import writes it (default S_MTX_MATRIX)
#   S_MTX_ALLOW_REAL  1 to time MTX workloads on fractional values; by
#                  default the job refuses them, since #179 is about counts
#   S_PROFILE      1 for the profiled runs (default), 0 to skip them
#   S_PROFILE_TIER where they run (default lustre)
#   S_KEEP_WORK    1 keeps the prepared inputs on Lustre at the end
#   S_ALLOW_DEP_DIFF  1 accepts builds whose dependencies differ (refused by default)
#   RUN_NAME       the folder under results/, logs/, profiles/, work/ (default jobs)
# Results: results/$RUN_NAME/<label>_<group>/ holds runs.jsonl (a row a
# timed run), prep.jsonl (inputs made or copied), profiles.jsonl, builds/
# (each build's freeze and versions), meta/, differences/ (manifests of
# outputs that were not equivalent), reference/ and node-<job>.txt.
set -euo pipefail
source "$PROBE/scripts/env.sh"
: "${CANDIDATE_SHA:?CANDIDATE_SHA must name the 0.18 candidate commit}"
: "${S_LABEL:?S_LABEL must name an input label from probe.conf}"
: "${S_WORKLOADS:?S_WORKLOADS must list the workloads to run}"
BASE_SHA=${BASE_SHA:-0d8c736}
RUN=${RUN_NAME:-jobs}
TAG=${S_TAG:-${S_LABEL}_${S_GROUP:-run}}
WORKERS=${S_WORKERS:-1 4 8}
ROUNDS=${ROUNDS:-3}
TIERS=${S_TIERS:-lustre tmp}
PROFILE_TIER=${S_PROFILE_TIER:-lustre}
MTX_MATRIX=${S_MTX_MATRIX:-X}
MTX_TARGET=${S_MTX_TARGET:-$MTX_MATRIX}
JOB=${LSB_JOBID:-local$$}
unset ADATA_IO ADATA_IO_BUFFER ADATA_THREADS

OUT=$PROBE/results/$RUN/$TAG
LOGS=$PROBE/logs/$RUN/$TAG
PROFILES=$PROBE/profiles/$RUN/$TAG
WORK_L=$PROBE/work/$RUN/$TAG-$JOB
WORK_T=${S_TMP_ROOT:-/tmp}/adata-s-$JOB-$TAG
# The references are this job's own: a resubmitted job makes them afresh.
REF=$OUT/reference/$JOB
DRIVER_LOG=$LOGS/driver-$JOB.log
mkdir -p "$OUT/builds" "$LOGS" "$PROFILES" "$WORK_L/inputs"

now() { date +%Y-%m-%dT%H:%M:%S%z; }
log() { echo "$(now) $*" >> "$DRIVER_LOG"; }
die() { log "stopped: $*"; echo "job_s: $*" >&2; exit 1; }
cleanup() {
    rm -rf "$WORK_T"
    if [[ "${S_KEEP_WORK:-0}" != 1 ]]; then rm -rf "$WORK_L"; fi
}
trap cleanup EXIT
# A scheduler's kill (bkill, the run limit) still cleans up the node's disk.
trap 'exit 143' TERM HUP INT
log "job $JOB tag $TAG on $(hostname) workloads: $S_WORKLOADS"

# The builds, which setup_s.sh made, by the SHAs as given; each holds its
# full SHA (the probe's copy of the repository has no .git to ask).
BASE_DIR=$PROBE/builds/$BASE_SHA
CAND_DIR=$PROBE/builds/$CANDIDATE_SHA
for d in "$BASE_DIR" "$CAND_DIR"; do
    [[ -f "$d/READY" ]] || die "no finished build in $d: run setup_s.sh with the same SHAs"
done
BASE_FULL=$(cat "$BASE_DIR/COMMIT")
CAND_FULL=$(cat "$CAND_DIR/COMMIT")
# The harness's interpreter (untimed): the baseline's, which has h5py and numpy.
HPY=$BASE_DIR/venv/bin/python
deps() { grep -v -i -E '^pyadata-cli( |=|@|$)' "$1/freeze.txt"; }
if ! diff <(deps "$BASE_DIR") <(deps "$CAND_DIR") >> "$DRIVER_LOG" 2>&1; then
    [[ "${S_ALLOW_DEP_DIFF:-0}" == 1 ]] || die "the builds' dependencies differ (see $DRIVER_LOG)"
    log "the builds' dependencies differ; accepted (S_ALLOW_DEP_DIFF=1)"
fi
for b in baseline:"$BASE_DIR" candidate:"$CAND_DIR"; do
    cp "${b#*:}/freeze.txt" "$OUT/builds/${b%%:*}.freeze.txt"
    cp "${b#*:}/versions.txt" "$OUT/builds/${b%%:*}.versions.txt"
    cp "${b#*:}/COMMIT" "$OUT/builds/${b%%:*}.commit"
done
# A wrong CANDIDATE_SHA (a 0.17 commit) would time the baseline against itself.
help_text=$(COLUMNS=200 "$CAND_DIR/venv/bin/adata" subset --help 2>&1) || true
[[ "$help_text" == *--threads* ]] || die "the candidate $CAND_FULL has no --threads: is it a 0.18 commit?"

# The variants: the baseline, then the candidate at each worker count.
VARIANTS=base
for w in $WORKERS; do VARIANTS="$VARIANTS c$w"; done
v_dir() { if [[ "$1" == base ]]; then echo "$BASE_DIR"; else echo "$CAND_DIR"; fi; }
v_build() { if [[ "$1" == base ]]; then echo baseline; else echo candidate; fi; }
v_threads() { if [[ "$1" == base ]]; then echo ""; else echo "${1#c}"; fi; }
# What --threads N gives on this node, asked of the candidate itself.
EFFECTIVE=""
for w in $WORKERS; do
    e=$("$CAND_DIR/venv/bin/python" -c 'import sys; from adata.util.workers import thread_count; print(thread_count(int(sys.argv[1])))' "$w")
    [[ "$e" == "$w" ]] || log "--threads $w gives $e workers on this node"
    EFFECTIVE="$EFFECTIVE c$w=$e"
done
v_effective() {
    local pair
    if [[ "$1" == base ]]; then echo 1; return 0; fi
    for pair in $EFFECTIVE; do
        if [[ "${pair%%=*}" == "$1" ]]; then echo "${pair#*=}"; return 0; fi
    done
    echo ""
}

state() {  # state WHEN: the node, its filesystems and the builds, into node-<job>.txt
    {
        echo "== $1 $(now)"
        echo "host=$(hostname) slots=${LSB_DJOB_NUMPROC:-?} cpus=$(nproc) cpus_all=$(nproc --all)" \
             "lsf_job=${LSB_JOBID:-none} queue=${LSB_QUEUE:-none}"
        echo "baseline=$BASE_FULL candidate=$CAND_FULL variants=$VARIANTS effective=$EFFECTIVE"
        echo "cpu_model=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs | tr ' ' _)"
        echo "load=$(cut -d' ' -f1-3 /proc/loadavg | tr ' ' ,)"
        awk '/^(MemTotal|MemAvailable|AnonHugePages):/ {sub(":", "", $1); printf "%s=%skB ", $1, $2} END {print ""}' /proc/meminfo
        echo "thp_enabled=$(cat /sys/kernel/mm/transparent_hugepage/enabled)"
        echo "fs_input=$(findmnt -no FSTYPE,SOURCE -T "$SRC")"
        echo "fs_lustre_work=$(findmnt -no FSTYPE,SOURCE -T "$WORK_L")"
        echo "fs_tmp=$(findmnt -no FSTYPE,SOURCE -T "$(dirname "$WORK_T")")"
        echo "tmp_free_kb=$(df -Pk "$(dirname "$WORK_T")" | awk 'NR==2 {print $4}')"
        echo "lustre_client=$(cat /sys/fs/lustre/version)"
        lfs getstripe -d "$WORK_L"
    } >> "$OUT/node-$JOB.txt" 2>&1 || true
}

# The input, what it holds, and the name lists subset reads.
SRC=$(input_path "$S_LABEL")
[[ -f "$SRC" ]] || die "no input $SRC for label $S_LABEL"
eval "$("$HPY" "$PROBE/scripts/run_s.py" facts --store "$SRC" --matrix "$MTX_MATRIX")"
log "X: $X_ENCODING $X_DTYPE; recast to $CAST_DTYPE and ${OTHER_LAYOUT:-no other layout}; MTX matrix $MTX_MATRIX: $M_ENCODING ${M_DTYPE:-}"
META=$OUT/meta
if [[ ! -f "$META/obs_half.txt" ]]; then
    "$HPY" "$PROBE/scripts/layout.py" "$SRC" "$META" >> "$DRIVER_LOG" 2>&1 || die "could not describe $SRC"
fi
wants() { [[ " $S_WORKLOADS " == *" $1"* ]]; }  # wants PREFIX: a workload starting so is listed
wants_mtx() { wants mtx_ || wants tenx_mtx || wants gzip_mtx; }
if wants_mtx; then
    [[ "$M_ENCODING" == csr_matrix || "$M_ENCODING" == csc_matrix ]] \
        || die "S_MTX_MATRIX=$MTX_MATRIX is $M_ENCODING, not a sparse matrix"
fi
state start

rs() {  # rs ARGS... -- COMMAND: run_s.py run, with what every row of this job shares
    "$HPY" "$PROBE/scripts/run_s.py" run --reference-dir "$REF" --digest-dir "$OUT/differences" \
        --field "run_name=$RUN" --field "job_tag=$TAG" --field "label=$S_LABEL" \
        --field "commits=baseline=$BASE_FULL candidate=$CAND_FULL" "$@"
}
SEQ=0
prep() {  # prep PURPOSE NAME TIER OUTPUT SOURCE -- COMMAND: an input made or copied once, timed, kept
    local purpose=$1 name=$2 tier=$3 output=$4 source=$5
    shift 5
    [[ "${1:-}" == -- ]] && shift
    SEQ=$((SEQ + 1))
    mkdir -p "$(dirname "$output")"
    rs --results "$OUT/prep.jsonl" --purpose "$purpose" --run-id "$TAG-$JOB-p$SEQ" \
        --workload "$name" --variant base --field "tier=$tier" --field build=baseline \
        --field "commit=$BASE_FULL" --freeze "$BASE_DIR/freeze.txt" \
        --log "$LOGS/$purpose-$name-$tier.log" --workdir "$(dirname "$output")" --output "$output" \
        --keep --no-digest --input "$source" --source "$SRC" -- "$@" >> "$DRIVER_LOG" 2>&1 \
        || die "$purpose $name on $tier failed: see $LOGS/$purpose-$name-$tier.log"
}

# Inputs on Lustre: the input (copied to the probe's filesystem, unless
# S_LUSTRE_COPY=0), a gzip copy for the gzip workloads (anndata's default
# h5ad is uncompressed, and subset, concat and recast keep their source's
# compression, so only a gzip source has them write gzip chunks), and the
# baseline's Matrix Market export of the MTX matrix, which every mtx_import
# run reads. The baseline makes them, once, timed into prep.jsonl.
IN_L=$SRC GZ_L="" MTX_L=""
if [[ "${S_LUSTRE_COPY:-1}" == 1 ]]; then
    IN_L=$WORK_L/inputs/in.h5ad
    prep stage in lustre "$IN_L" "$SRC" -- cp "$SRC" "$IN_L"
fi
ADATA_BASE=$BASE_DIR/venv/bin/adata
if wants gzip_; then
    GZ_L=$WORK_L/inputs/gz.h5ad
    prep prep gzip lustre "$GZ_L" "$IN_L" -- \
        "$ADATA_BASE" convert "$IN_L" -o "$GZ_L" --compression gzip --no-space-check
fi
if wants_mtx; then
    MTX_L=$WORK_L/inputs/ref.mtx.gz
    prep prep mtx lustre "$MTX_L" "$IN_L" -- \
        "$ADATA_BASE" export sparse "$IN_L" "$MTX_MATRIX" -o "$MTX_L"
    # Counts are what #179's integer formatting speeds up; fractional values
    # take the per-value path, which Job T measures.
    if ! "$HPY" "$PROBE/scripts/equivalence.py" integer-text "$MTX_L" >> "$DRIVER_LOG" 2>&1; then
        [[ "${S_MTX_ALLOW_REAL:-0}" == 1 ]] \
            || die "$MTX_MATRIX of $S_LABEL holds fractional values: pick a counts matrix (S_MTX_MATRIX) or set S_MTX_ALLOW_REAL=1"
        log "$MTX_MATRIX holds fractional values; timed anyway (S_MTX_ALLOW_REAL=1)"
    fi
fi
# The node-local tier's copies, timed, kept for the whole job.
IN_T="" GZ_T="" MTX_T=""
if [[ " $TIERS " == *" tmp "* ]]; then
    IN_T=$WORK_T/inputs/in.h5ad
    prep stage in tmp "$IN_T" "$IN_L" -- cp "$IN_L" "$IN_T"
    if [[ -n "$GZ_L" ]]; then
        GZ_T=$WORK_T/inputs/gz.h5ad
        prep stage gzip tmp "$GZ_T" "$GZ_L" -- cp "$GZ_L" "$GZ_T"
    fi
    if [[ -n "$MTX_L" ]]; then
        MTX_T=$WORK_T/inputs/ref.mtx.gz
        prep stage mtx tmp "$MTX_T" "$MTX_L" -- cp "$MTX_L" "$MTX_T"
    fi
fi

command_for() {  # command_for WORKLOAD TIER DIR: sets CMD, OUTPUT and INPUTS; 1 skips it
    local in=$IN_L gz=$GZ_L mtx=$MTX_L
    if [[ "$2" == tmp ]]; then in=$IN_T gz=$GZ_T mtx=$MTX_T; fi
    OUTPUT=$3/out.h5ad
    INPUTS=("$in")
    case "$1" in
        # #174: every dataset rewritten as gzip chunks, from the plain input.
        gzip_convert)
            CMD=(convert "$in" -o "$OUTPUT" --compression gzip --no-space-check) ;;
        # #174 on outputs that keep their gzip source's compression; the
        # source's chunks still inflate on the caller.
        gzip_subset_obs)
            INPUTS=("$gz")
            CMD=(subset "$gz" -o "$OUTPUT" --obs "$META/obs_half.txt" --no-space-check) ;;
        gzip_concat)  # and #184's coalesced CSR reads
            INPUTS=("$gz")
            CMD=(concat "$gz" "$gz" -o "$OUTPUT" --keys a,b --index-unique - --no-space-check) ;;
        gzip_recast_layout)  # and #184's transpose reads
            [[ -n "$OTHER_LAYOUT" ]] || return 1
            INPUTS=("$gz")
            CMD=(recast "$gz" X -o "$OUTPUT" --layout "$OTHER_LAYOUT" --no-space-check) ;;
        # #184 on the plain input: concat's CSR (or CSC) reads, recast's
        # cast and its transpose, each a source read with a 32 MiB floor.
        concat)
            CMD=(concat "$in" "$in" -o "$OUTPUT" --keys a,b --index-unique - --no-space-check) ;;
        recast_dtype)
            # --force skips the round-trip check, a full read of its own,
            # so the run times the rewrite alone.
            CMD=(recast "$in" X -o "$OUTPUT" --dtype "$CAST_DTYPE" --force --no-space-check) ;;
        recast_layout)
            [[ -n "$OTHER_LAYOUT" ]] || return 1
            CMD=(recast "$in" X -o "$OUTPUT" --layout "$OTHER_LAYOUT" --no-space-check) ;;
        # Controls: subset shares #184's sizing helper but should not change.
        subset_var)
            CMD=(subset "$in" -o "$OUTPUT" --var "$META/var_half.txt" --no-space-check) ;;
        subset_obs)
            CMD=(subset "$in" -o "$OUTPUT" --obs "$META/obs_half.txt" --no-space-check) ;;
        # #179: integer text formatted and gzipped on workers, as ordered
        # members, then parsed on workers (inflating stays on the caller).
        mtx_export)
            OUTPUT=$3/out.mtx.gz
            CMD=(export sparse "$in" "$MTX_MATRIX" -o "$OUTPUT") ;;
        mtx_import)
            INPUTS=("$mtx" "$in")
            CMD=(import sparse "$in" "$MTX_TARGET" "$mtx" -o "$OUTPUT" --no-space-check) ;;
        gzip_mtx_import)  # #179's parsing into a gzip store, so #174's writer too
            INPUTS=("$mtx" "$gz")
            CMD=(import sparse "$gz" "$MTX_TARGET" "$mtx" -o "$OUTPUT" --no-space-check) ;;
        tenx_mtx_export)  # the same writer behind convert --to 10x-mtx
            OUTPUT=$3/mtx
            CMD=(convert "$in" -o "$OUTPUT" --to 10x-mtx --force --no-space-check)
            if [[ "$MTX_MATRIX" == layers/* ]]; then CMD+=(--layer "${MTX_MATRIX#layers/}"); fi ;;
        *)
            die "unknown workload $1" ;;
    esac
}

run_one() {  # run_one PURPOSE ROUND TIER WORKLOAD VARIANT POSITION
    local purpose=$1 round=$2 tier=$3 workload=$4 variant=$5 position=$6
    local id dir venv threads results i
    local args=() extra=()
    SEQ=$((SEQ + 1))
    id=$TAG-$JOB-$(printf %04d "$SEQ")
    dir=$WORK_L/runs/$id
    [[ "$tier" == tmp ]] && dir=$WORK_T/runs/$id
    if ! command_for "$workload" "$tier" "$dir"; then
        log "skip $workload: X is $X_ENCODING"
        return 0
    fi
    venv=$(v_dir "$variant")/venv
    threads=$(v_threads "$variant")
    [[ -n "$threads" ]] && extra=(--threads "$threads")
    results=$OUT/runs.jsonl
    args=(--purpose "$purpose" --run-id "$id" --workload "$workload" --variant "$variant"
          --field "round=$round" --field "position=$position" --field "tier=$tier"
          --field "build=$(v_build "$variant")"
          --field "commit=$(cat "$(v_dir "$variant")/COMMIT")"
          --field "threads_requested=${threads:-}" --field "threads_effective=$(v_effective "$variant")"
          --freeze "$(v_dir "$variant")/freeze.txt"
          --log "$LOGS/$id-$workload-$variant-$tier.log" --workdir "$dir" --output "$OUTPUT"
          --source "$SRC")
    for i in "${INPUTS[@]}"; do args+=(--input "$i"); done
    if [[ "$purpose" == profile ]]; then
        results=$OUT/profiles.jsonl
        args+=(--profile "$PROFILES/$id-$workload-$variant.pyisession" --python "$venv/bin/python" --no-digest)
    fi
    log "$purpose round $round $tier $workload $variant"
    if ! rs --results "$results" "${args[@]}" -- "$venv/bin/adata" "${CMD[@]}" ${extra[@]+"${extra[@]}"} \
            >> "$DRIVER_LOG" 2>&1; then
        log "$id: $workload $variant on $tier failed; its row records the exit code"
    fi
}

rotate() {  # rotate K WORD...: the words from the Kth on (0-based), wrapping round
    local k=$1 i n
    shift
    local words=("$@")
    n=${#words[@]}
    for (( i = 0; i < n; i++ )); do printf '%s ' "${words[$(( (i + k) % n ))]}"; done
}

for (( round = 1; round <= ROUNDS; round++ )); do
    order=$(rotate $(( round - 1 )) $VARIANTS)
    tiers=$TIERS
    if (( round % 2 == 0 )); then tiers=$(rotate 1 $TIERS); fi
    log "round $round: tiers $tiers; variants $order"
    for tier in $tiers; do
        for workload in $S_WORKLOADS; do
            position=0
            for variant in $order; do
                position=$((position + 1))
                run_one timed "$round" "$tier" "$workload" "$variant" "$position"
            done
        done
    done
done

if [[ "${S_PROFILE:-1}" == 1 && " $TIERS " == *" $PROFILE_TIER "* ]]; then
    for workload in $S_WORKLOADS; do
        for variant in $VARIANTS; do
            run_one profile 0 "$PROFILE_TIER" "$workload" "$variant" 0
        done
    done
fi
state end
log "done"
