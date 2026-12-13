#!/bin/bash
# Job T's venv: the 0.18 candidate from the build Job S's setup made of it
# (its own uv.lock, `uv sync --frozen`), plus the DuckDB and pyarrow that
# text_duckdb.py and merge_duckdb.py need. Job T then times the same adata
# that Job S does. Needs the internet for the wheels, so it runs as an LSF
# job after setup_s.sh, never on the head node:
#   bsub ... -w "done(<prefix>_S_setup)" env PROBE=... CANDIDATE_SHA=<sha> \
#       bash -l $PROBE/scripts/setup_t.sh
#
# Environment:
#   PROBE          probe root
#   CANDIDATE_SHA  the candidate commit, as given to setup_s.sh
#   T_VENV         the venv to make (default $PROBE/venv-jobt; job_t.sh's
#                  T_PY defaults to its python)
#   T_DUCKDB, T_PYARROW  versions (default 1.5.3 and 26.0.1, as tested)
set -euo pipefail
: "${PROBE:?PROBE must name the probe root}"
: "${CANDIDATE_SHA:?CANDIDATE_SHA must name the candidate commit}"
source "$PROBE/scripts/env.sh"

build=$PROBE/builds/$CANDIDATE_SHA
[[ -f "$build/READY" ]] || { echo "setup_t: $build is not READY; run setup_s.sh first" >&2; exit 1; }
venv=${T_VENV:-$PROBE/venv-jobt}

# A venv is not relocatable, so it is made where it will stay; a half-made
# one from a failed run is removed first.
rm -rf "$venv"
cd "$build/src"
UV_PROJECT_ENVIRONMENT=$venv uv sync --frozen --no-editable --no-dev --python "${S_PYTHON:-3.12}"
uv pip install --python "$venv/bin/python" "duckdb==${T_DUCKDB:-1.5.3}" "pyarrow==${T_PYARROW:-26.0.1}"
"$venv/bin/python" -c 'import adata, duckdb, pyarrow; print("adata", adata.__version__, "duckdb", duckdb.__version__, "pyarrow", pyarrow.__version__)'
uv pip freeze --python "$venv/bin/python" > "$venv/freeze.txt"
cat "$build/COMMIT" > "$venv/COMMIT"
touch "$venv/READY"
