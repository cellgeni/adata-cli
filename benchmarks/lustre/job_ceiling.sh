#!/bin/bash
# Job F: what one node can read from and write to Lustre (ceiling.py).
#
# Environment (set by submit.sh):
#   PROBE          probe root on Lustre
#   CEILING_OTHER  the second input, for two files at once (default peaks)
#   CEILING_POOL   more inputs to read regions from (labels; default none)
#   ROUNDS, REGION_MIB, WRITE_MIB   as ceiling.py's options (1, 4096, 8192)
set -euo pipefail
source "$PROBE/scripts/env.sh"
WORK=$PROBE/work/ceiling
rm -rf "$WORK"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
echo "$(date) host=$(hostname)"
pool=()
for label in ${CEILING_POOL:-}; do pool+=("$(input_path "$label")"); done
"$PY" "$PROBE/scripts/ceiling.py" --file "$(input_path "$READ_INPUT")" \
    --other "$(input_path "${CEILING_OTHER:-peaks}")" ${pool[@]+--pool "${pool[@]}"} \
    --rounds "${ROUNDS:-1}" --region-mib "${REGION_MIB:-4096}" --write-mib "${WRITE_MIB:-8192}" \
    --dir "$WORK" --tier lustre --out "$PROBE/results/ceiling_lustre.jsonl"
