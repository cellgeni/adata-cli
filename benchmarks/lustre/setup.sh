#!/bin/bash
# Build the probe's environment. Needs the internet, so run it on a host
# that has it (a login or interactive node; it is light: a venv and a few
# wheels), after copying the repository to $PROBE/repo and this folder to
# $PROBE/scripts:
#   PROBE=/lustre/.../engine-probe bash $PROBE/scripts/setup.sh
set -euo pipefail
source "$PROBE/scripts/env.sh"
mkdir -p "$PROBE"/{meta,results,logs,profiles,work,inputs} "$DUCKDB_EXT" "$NFS_ROOT"
export UV_PYTHON_INSTALL_DIR=$PROBE/uv-python
uv venv --allow-existing --python 3.12 "$PROBE/venv"
# The repository as it is, plus the engines under test. None of these is a
# dependency of adata; they live only in this venv.
uv pip install --python "$PY" "$PROBE/repo" zarrs duckdb obstore pyarrow pyinstrument
# The anndata extension is published for DuckDB 1.5.x only (h5db for 2.0).
uv venv --allow-existing --python 3.12 "$PROBE/venv-duckdb15"
uv pip install --python "$DUCK15" "duckdb==1.5.3"
install_ext() {  # install_ext PYTHON NAME
    "$1" - <<EOF
import duckdb
con = duckdb.connect(config={"extension_directory": "$DUCKDB_EXT"})
con.execute("INSTALL $2 FROM community")
con.execute("LOAD $2")
print(duckdb.__version__, con.execute(
    "SELECT extension_name, extension_version FROM duckdb_extensions() WHERE loaded AND extension_name = '$2'"
).fetchall())
EOF
}
install_ext "$PY" h5db
install_ext "$DUCK15" anndata
"$PY" -c "import adata, zarr, zarrs, h5py, numcodecs; print('adata', adata.__version__, 'zarr', zarr.__version__, 'h5py', h5py.__version__, 'hdf5', h5py.version.hdf5_version)"
