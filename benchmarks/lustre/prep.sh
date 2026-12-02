#!/bin/bash
# Prep job: describe each input, cut the slices (timed: they are subsets
# too), describe the slices, and stage the NFS tier's inputs (timed: plain
# Lustre-to-NFS copy speed).
set -uo pipefail
source "$PROBE/scripts/env.sh"
R=$PROBE/results/prep.tsv
LOG=$PROBE/logs/prep.log
mkdir -p "$PROBE/inputs" "$PROBE/meta"

m() {  # m LABEL STEP measure-options -- command
    "$PY" "$PROBE/scripts/measure.py" --results "$R" --tier lustre --label "$1" --step "$2" \
        --log "$LOG" "${@:3}"
}

for l in $INPUTS; do
    "$PY" "$PROBE/scripts/layout.py" "$(input_path "$l")" "$PROBE/meta/$l" >> "$LOG" 2>&1
done

make_slice() {  # make_slice LABEL AXIS K
    local src out
    src=$(input_path "$1")
    out=$PROBE/inputs/${1}_${2}${3}.h5ad
    if [[ ! -f "$out" ]]; then
        m "$1" "slice_${2}${3}" --input "$src" --output "$out" --keep -- \
            "$ADATA" subset "$src" -o "$out" "--$2" "$PROBE/meta/$1/${2}_first_${3}.txt" --no-space-check
    fi
    "$PY" "$PROBE/scripts/layout.py" "$out" "$PROBE/meta/${1}_${2}${3}" >> "$LOG" 2>&1
}
for l in $OBS_SLICES; do make_slice "$l" obs 4; make_slice "$l" obs 16; done
for l in $VAR_SLICES; do make_slice "$l" var 4; make_slice "$l" var 16; done

: > "$PROBE/meta/inputs.tsv"
for l in $(all_labels); do
    printf '%s\tlustre\t%s\n%s\ttmp\t%s\n' "$l" "$(input_path "$l")" "$l" "$(input_path "$l")" \
        >> "$PROBE/meta/inputs.tsv"
done
mkdir -p "$NFS_ROOT/inputs"
for l in $(nfs_labels); do
    dst=$NFS_ROOT/inputs/$l.h5ad
    [[ -f "$dst" ]] || m "$l" stage_nfs --input "$(input_path "$l")" --output "$dst" --keep -- \
        cp "$(input_path "$l")" "$dst"
    printf '%s\tnfs\t%s\n' "$l" "$dst" >> "$PROBE/meta/inputs.tsv"
done
echo "prep done $(date)" >> "$LOG"
