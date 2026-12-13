"""Zarr stores, v2 and v3, found by their path and read as anndata writes them.

F235: up to 0.17.13 these built their stores by hand with zarr and checked
each output with zarr's reads of the tool's own writing, or not at all (an
export of `uns` checked only that a file existed). The stores are anndata's
own now, and each output is compared with what anndata and pandas make of
the source: the CSV with pandas' `to_csv`, the JSON with anndata's `uns`,
and the subset with anndata's slicing, read back by anndata.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from rich.console import Console
from typer.testing import CliRunner

# Not importorskip: a missing oracle must fail these, not skip them.
import anndata as ad
import pandas as pd

from adata.cli import app
from adata.core.subset import subset_h5ad

runner = CliRunner()


def _create_zarr_store(path: Path, *, zarr_format: Optional[int]) -> ad.AnnData:
    """A small store as anndata writes it, in the Zarr version asked for
    (anndata's default, v3, for None); returns what was written."""
    obj = ad.AnnData(
        X=np.array(
            [
                [1.0, 0.0, 2.5, 0.0],
                [0.0, 3.2, 0.0, 1.1],
                [2.1, 0.0, 1.8, 0.0],
                [0.0, 4.5, 0.0, 2.3],
                [1.5, 0.0, 3.0, 0.0],
            ],
            dtype=np.float32,
        ),
        obs=pd.DataFrame(
            {
                "cell_type": pd.Categorical(["TypeA", "TypeB", "TypeA", "TypeC", "TypeB"]),
                "n_counts": np.array([100, 200, 150, np.nan, 250]),
            },
            index=[f"cell_{i}" for i in range(1, 6)],
        ),
        var=pd.DataFrame(index=[f"gene_{i}" for i in range(1, 5)]),
        uns={"description": np.array(["Test dataset"]), "params": {"k": 15, "metric": "cosine"}},
    )
    if zarr_format is None:
        obj.write_zarr(path)
    else:
        with ad.settings.override(zarr_write_format=zarr_format):
            obj.write_zarr(path)
    return obj


@pytest.fixture(params=[None, 2], ids=["default", "v2"])
def zarr_format(request) -> Optional[int]:
    return request.param


def _store(temp_dir: Path, zarr_format: Optional[int]) -> Path:
    path = temp_dir / f"test_{zarr_format or 'default'}.zarr"
    _create_zarr_store(path, zarr_format=zarr_format)
    return path


def test_the_store_is_the_version_asked_for(temp_dir, zarr_format):
    """The fixture is what it says: anndata wrote Zarr v3 by default."""
    path = _store(temp_dir, zarr_format)
    marker = "zarr.json" if zarr_format is None else ".zgroup"
    assert (path / marker).is_file()


def test_info_zarr_auto_detect(temp_dir, zarr_format):
    store_path = _store(temp_dir, zarr_format)

    result = runner.invoke(app, ["view", str(store_path)])
    output = result.stdout + (result.stderr or "")
    assert result.exit_code == 0, output
    assert "5 × 4" in output


def test_export_dataframe_zarr(temp_dir, zarr_format):
    """The CSV is what pandas writes for the frame anndata reads, but for
    two documented differences: the index column is named as the store
    names it (`_index`, where anndata wrote no name), and a float NaN is
    written `nan`, where pandas writes an empty field. pandas reads both
    alike."""
    store_path = _store(temp_dir, zarr_format)
    output = temp_dir / "obs.csv"

    result = runner.invoke(
        app,
        ["export", "dataframe", str(store_path), "obs", "--output", str(output)],
    )
    assert result.exit_code == 0, result.output

    obs = ad.read_zarr(store_path).obs
    want = obs.to_csv(lineterminator="\n", index_label="_index", na_rep="nan")
    assert output.read_text(encoding="utf-8") == want
    pd.testing.assert_frame_equal(
        pd.read_csv(output, index_col=0),
        pd.read_csv(io.StringIO(obs.to_csv(index_label="_index")), index_col=0),
    )


def test_export_dict_zarr(temp_dir, zarr_format):
    store_path = _store(temp_dir, zarr_format)
    output = temp_dir / "uns.json"

    result = runner.invoke(
        app, ["export", "dict", str(store_path), "uns", str(output)]
    )
    assert result.exit_code == 0, result.output

    uns = ad.read_zarr(store_path).uns
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "description": list(uns["description"]),
        "params": {key: value.item() if hasattr(value, "item") else value
                   for key, value in uns["params"].items()},
    }


def test_subset_zarr_output(temp_dir, zarr_format):
    store_path = _store(temp_dir, zarr_format)
    obs_file = temp_dir / "obs.txt"
    obs_file.write_text("cell_1\ncell_3\n")
    output = temp_dir / "subset.zarr"

    subset_h5ad(
        file=store_path,
        output=output,
        obs_file=obs_file,
        var_file=None,
        chunk_rows=1024,
        console=Console(),
    )
    # The source's Zarr version is kept.
    assert (output / ("zarr.json" if zarr_format is None else ".zgroup")).is_file()

    got = ad.read_zarr(output)
    want = ad.read_zarr(store_path)[["cell_1", "cell_3"]].copy()
    assert list(got.obs_names) == ["cell_1", "cell_3"]
    pd.testing.assert_frame_equal(got.obs, want.obs)
    pd.testing.assert_index_equal(got.var_names, want.var_names)
    assert got.X.dtype == want.X.dtype
    np.testing.assert_array_equal(got.X, want.X)
    assert list(got.uns["description"]) == list(want.uns["description"])
