#!/usr/bin/env bash
# Check that an adata-cli image runs, before anything pushes it.
#
#     bash .github/scripts/smoke-image.sh IMAGE VERSION [PLATFORM]
#
# Its help and version, that it runs unprivileged, duckdb, each extra's
# libraries through adata's own code, and convert and view as the caller on
# a read-only root filesystem, as Singularity and Nextflow run it. Given a
# PLATFORM (linux/amd64, linux/arm64), every run is of that platform's
# image, which the script checks first; without one, Docker picks.
#
# tests.yml's `container image` job runs this on each platform on every pull
# request and before a release reaches PyPI; quay-on-tag.yml runs it again
# on the image it pushes. tests/test_image.py converts with each extra.
set -euo pipefail

image=$1
version=$2
platform=${3:-}

options=(--rm)
if [ -n "$platform" ]; then options+=(--platform "$platform"); fi
run() {
  docker run "${options[@]}" "$@"
}

if [ -n "$platform" ]; then
  case "$platform" in
    linux/amd64) expected=x86_64 ;;
    linux/arm64) expected=aarch64 ;;
    *) echo "::error::no machine known for $platform"; exit 1 ;;
  esac
  machine=$(run "$image" uname -m)
  if [ "$machine" != "$expected" ]; then
    echo "::error::the $platform image ran as $machine"
    exit 1
  fi
fi

run "$image" adata --help > /dev/null
reported=$(run "$image" adata --version)
if [ "$reported" != "$version" ]; then
  echo "::error::the image reports $reported, the release is $version"
  exit 1
fi
if [ "$(run "$image" id -u)" = 0 ]; then
  echo "::error::the image runs as root"
  exit 1
fi
run "$image" duckdb -c "select 42"

# Outside the build context, so that a later build of it is not changed.
data=$(mktemp -d "${RUNNER_TEMP:-/tmp}/smoke.XXXXXX")
printf ',g1,g2,g3\nc1,0,1,2\nc2,3,4,5\nc3,6,7,8\n' > "$data/counts.csv"
as_caller() {
  run --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp \
    -v "$data":/data "$image" "$@"
}
as_caller adata convert /data/counts.csv -o /data/counts.h5ad
as_caller adata convert /data/counts.h5ad -o /data/counts.zarr
as_caller adata view /data/counts.zarr

# The extras, which only their converters load: pyarrow (`spatial`) reads a
# Parquet table through formats/parquet.py, as Visium HD's positions are
# read, and pandas and scipy (`pickle`) rebuild a frame and a sparse matrix
# from a pickle, as pycisTopic's are rebuilt. Up to 0.17.13 nothing here
# loaded them, so an image whose pyarrow could not load passed.
as_caller python -c '
import pickle
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import scipy.sparse as sp

from adata.formats.parquet import open_table

pq.write_table(pa.table({"barcode": ["AAAC-1", "AAAG-1"], "in_tissue": [1, 0]}), "/tmp/positions.parquet")
table = open_table(Path("/tmp/positions.parquet"))
read = [values["barcode"].tolist() for _, values in table.blocks(["barcode"])]
assert table.n_rows == 2 and read == [[b"AAAC-1", b"AAAG-1"]], read

frame = pd.DataFrame({"n": [1, 2]}, index=["a", "b"])
matrix = sp.csr_matrix([[0, 1], [2, 0]])
frame_back, matrix_back = pickle.loads(pickle.dumps((frame, matrix)))
assert frame_back.equals(frame) and (matrix_back != matrix).nnz == 0
print("pyarrow", pa.__version__, "pandas", pd.__version__, "scipy", scipy.__version__)
'
