#!/bin/bash
# Job S's two builds, each a venv made from one commit with that commit's own
# uv.lock (`uv sync --frozen`): the 0.17 baseline (BASE_SHA, tag 0.17.13 by
# default) and the 0.18 candidate (CANDIDATE_SHA). Needs the internet for
# the wheels, so it runs as an LSF job ahead of the timed ones (submit.sh
# PARTS=jobs submits it), or on a host with access:
#   PROBE=/lustre/.../engine-probe CANDIDATE_SHA=<sha> bash $PROBE/scripts/setup_s.sh
#
# Each commit's files come from git (S_GIT, fetched into a mirror under
# $PROBE/src, which checks that the SHA exists), or, where the cluster
# cannot reach it, from a copy of the repository at that commit
# (BASE_SRC, CANDIDATE_SRC: rsync'd without .git, as Job T's are). A copy
# cannot prove its commit, so the SHA given is recorded as it is, as Job
# T's COMMITS are.
#
# Environment:
#   CANDIDATE_SHA  the candidate commit (required)
#   BASE_SHA       the baseline commit (default 0d8c736, tag 0.17.13)
#   BASE_SRC, CANDIDATE_SRC  copies of the repository at those commits, in
#                  place of git
#   S_GIT          where to fetch commits from (default the GitHub repository)
#   S_PYTHON       the interpreter version both venvs use (default 3.12)
#   S_PYINSTRUMENT the profiler added to both, for the profile runs
#   S_ALLOW_DEP_DIFF  1 to accept builds whose dependencies differ; by
#                  default that is refused, since Job S compares adata alone
#
# Builds go in $PROBE/builds/<SHA as given>/: src/ (the commit's files),
# venv/, COMMIT (the full SHA, or the SHA given for a copy), freeze.txt
# (`uv pip freeze`), versions.txt and READY once complete. A build already
# READY is left as it is, so rerunning this is cheap and every job of a run
# uses the same venv.
set -euo pipefail
source "$PROBE/scripts/env.sh"
: "${CANDIDATE_SHA:?CANDIDATE_SHA must name the 0.18 candidate commit}"
BASE_SHA=${BASE_SHA:-0d8c736}
S_GIT=${S_GIT:-https://github.com/cellgeni/adata-cli.git}
S_PYTHON=${S_PYTHON:-3.12}
S_PYINSTRUMENT=${S_PYINSTRUMENT:-pyinstrument==5.0.0}
MIRROR=$PROBE/src/adata-cli.git
export UV_PYTHON_INSTALL_DIR=$PROBE/uv-python
mkdir -p "$PROBE/src" "$PROBE/builds"

mirror() {  # a mirror, so a commit reachable only from a pull request's ref resolves too
    if [[ -d "$MIRROR" ]]; then
        git -C "$MIRROR" remote set-url origin "$S_GIT"
        git -C "$MIRROR" fetch --prune --tags origin '+refs/*:refs/*' >&2
    else
        git clone --mirror "$S_GIT" "$MIRROR" >&2
    fi
}
[[ -n "${BASE_SRC:-}" && -n "${CANDIDATE_SRC:-}" ]] || mirror

build() {  # build SHA [SOURCE_COPY]: prints the build's folder once it is READY
    local sha=$1 copy=${2:-} dest full
    dest=$PROBE/builds/$sha
    if [[ ! -f "$dest/READY" ]]; then
        rm -rf "$dest"
        mkdir -p "$dest/src"
        if [[ -n "$copy" ]]; then
            full=$sha
            rsync -a --exclude .git --exclude .venv "$copy/" "$dest/src/"
        else
            full=$(git -C "$MIRROR" rev-parse --verify --quiet "$sha^{commit}") \
                || { echo "setup_s: $sha is not a commit in $S_GIT" >&2; return 1; }
            git -C "$MIRROR" archive --format=tar "$full" | tar -x -C "$dest/src"
        fi
        # --frozen installs exactly the commit's lock; --no-editable copies
        # adata into the venv, so the venv does not depend on src/ staying put.
        (cd "$dest/src" && UV_PROJECT_ENVIRONMENT=$dest/venv \
            uv sync --frozen --no-editable --no-dev --python "$S_PYTHON") >&2
        uv pip install --python "$dest/venv/bin/python" "$S_PYINSTRUMENT" >&2
        uv pip freeze --python "$dest/venv/bin/python" > "$dest/freeze.txt"
        echo "$full" > "$dest/COMMIT"
        "$dest/venv/bin/python" -c "import sys, h5py, numpy, zarr; print(sys.version.split()[0], 'h5py', h5py.__version__, 'hdf5', h5py.version.hdf5_version, 'numpy', numpy.__version__, 'zarr', zarr.__version__)" > "$dest/versions.txt"
        "$dest/venv/bin/adata" --version >> "$dest/versions.txt" 2>&1
        touch "$dest/READY"
    fi
    echo "$dest"
}
base=$(build "$BASE_SHA" "${BASE_SRC:-}")
cand=$(build "$CANDIDATE_SHA" "${CANDIDATE_SRC:-}")
cat "$base/versions.txt" "$cand/versions.txt"

# The same dependencies, adata itself aside: otherwise a difference in h5py,
# HDF5, numpy or zlib would be timed as a difference in adata.
deps() { grep -v -i -E '^pyadata-cli( |=|@|$)' "$1/freeze.txt"; }
if ! diff <(deps "$base") <(deps "$cand"); then
    if [[ "${S_ALLOW_DEP_DIFF:-0}" != 1 ]]; then
        echo "setup_s: the builds' dependencies differ (above); S_ALLOW_DEP_DIFF=1 accepts that" >&2
        exit 1
    fi
    echo "setup_s: the builds' dependencies differ; accepted (S_ALLOW_DEP_DIFF=1)" >&2
fi
echo "baseline $base"
echo "candidate $cand"
