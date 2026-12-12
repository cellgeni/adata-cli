"""The container image converts with each extra, on each platform it is
built for.

The `container image` job builds the image for every platform it is
published for and runs this file against it, naming the image in
`ADATA_IMAGE` (a reference Docker can pull). Each test runs on each of
`PLATFORMS`, whatever the environment holds, so pytest collects the same
cases wherever it runs, and the job checks that every one ran. The inputs
are the suite's own fixtures. The image converts them as the caller, on a
read-only root filesystem, as Singularity and Nextflow run it, and anndata
reads back what it wrote.

To run it against an image of your own, which `docker build` makes for this
machine's platform alone, select that platform (`-k amd64` on x86-64):

    docker build -t adata-cli:local .
    ADATA_IMAGE=adata-cli:local uv run pytest tests/test_image.py -m integration -k arm64
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import write_cistopic_pickle, write_visium_hd_outs

pytestmark = pytest.mark.integration

ad = pytest.importorskip("anndata")

IMAGE = os.environ.get("ADATA_IMAGE")
#: The platforms the image jobs build (tests/test_packaging.py checks), each
#: with what `uname -m` says there, so a run on the wrong one fails.
PLATFORMS = {"linux/amd64": "x86_64", "linux/arm64": "aarch64"}


def _docker(platform, *args, data: Path | None = None) -> subprocess.CompletedProcess:
    command = ["docker", "run", "--rm", "--platform", platform,
               "--user", f"{os.getuid()}:{os.getgid()}", "--read-only", "--tmpfs", "/tmp"]
    if data is not None:
        command += ["-v", f"{data}:/data"]
    done = subprocess.run([*command, IMAGE, *args], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    return done


@pytest.fixture(params=sorted(PLATFORMS))
def platform(request):
    if IMAGE is None:
        pytest.skip("ADATA_IMAGE names no image to run")
    machine = _docker(request.param, "uname", "-m").stdout.strip()
    assert machine == PLATFORMS[request.param], f"{request.param} ran on {machine}"
    return request.param


def test_the_pickle_extra_converts_a_cistopic_object(tmp_path, platform):
    """F242: the image's smoke test ran neither extra, so an image whose
    pandas or scipy failed to load, on either platform, passed it. pandas
    and scipy rebuild pycisTopic's frames and matrices here."""
    truth = write_cistopic_pickle(tmp_path / "cistopic_obj.pkl")
    _docker(platform, "adata", "convert", "/data/cistopic_obj.pkl", "-o", "/data/out.h5ad",
            data=tmp_path)

    got = ad.read_h5ad(tmp_path / "out.h5ad")
    obj = truth.obj
    assert list(got.obs_names) == obj.cell_names and list(got.var_names) == obj.region_names
    np.testing.assert_array_equal(got.X.toarray(), obj.fragment_matrix.T.toarray())
    np.testing.assert_array_equal(
        got.obsm["X_topic"], obj.selected_model.cell_topic[obj.cell_names].to_numpy().T
    )
    cell_data = obj.cell_data.loc[obj.cell_names]
    assert got.obs["sample_id"].tolist() == cell_data["sample_id"].tolist()


def test_the_spatial_extra_converts_visium_hd_bins(tmp_path, platform):
    """F242: as for the pickle extra; a broken pyarrow, which alone reads
    Visium HD's bin positions, passed the smoke test on either platform."""
    hd = write_visium_hd_outs(tmp_path / "run", sizes=(16,))
    _docker(platform, "adata", "convert", "/data/run/outs", "-o", "/data/out.h5ad",
            "--bin-size", "16", data=tmp_path)

    got = ad.read_h5ad(tmp_path / "out.h5ad")
    truth = hd.bins[16]
    assert list(got.obs_names) == truth.barcodes
    for column in ("in_tissue", "array_row", "array_col"):
        np.testing.assert_array_equal(got.obs[column], getattr(truth, column))
    np.testing.assert_array_equal(got.obsm["spatial"], truth.spatial)
    np.testing.assert_array_equal(got.X.toarray(), truth.counts)
