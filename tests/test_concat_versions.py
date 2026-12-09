"""`concat` outputs, read back by the anndata release that wrote the inputs.

Uses the reference stores of `test_anndata_versions.py`, one per release
from 0.8 to 0.13, so it needs the same environments (marker `integration`).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from adata.cli import app
from adata.elements.read import dataframe_columns, resolve_index
from adata.elements.write import set_column_order
from adata.storage import open_store

from tests.test_anndata_versions import (  # noqa: F401 - fixtures
    N_OBS,
    _out,
    cache,
    fmt,
    read_back,
    release,
    store,
)

pytestmark = [pytest.mark.integration, pytest.mark.timeout(1800)]

runner = CliRunner()


def _without(source: Path, target: Path, column: str) -> Path:
    """A copy of `source` whose obs lacks `column`."""
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)
    with open_store(target, "a") as handle:
        obs = handle.root["obs"]
        kept = [c for c in dataframe_columns(obs, resolve_index(obs, "obs")[1]) if c != column]
        del obs[column]
        set_column_order(obs, kept)
    return target


def test_an_outer_join_missing_a_text_column_opens_in_the_release_that_wrote_the_inputs(
    store, tmp_path, fmt, read_back
):
    """F028: a plain-string column one input lacks was written as a
    nullable-string-array, and anndata 0.8, 0.9 and 0.10 could not open the
    output at all, though they had written both inputs."""
    other = _without(store, tmp_path / f"other.{fmt}", "free_text")
    out = tmp_path / f"merged.{fmt}"
    result = runner.invoke(app, [
        "concat", str(store), str(other), "-o", str(out),
        "--join", "outer", "--index-unique", "-",
    ])
    assert result.exit_code == 0, _out(result)

    assert read_back(out, "a.shape") == f"({2 * N_OBS}, 4)"
    assert read_back(out, "a.obs['free_text'].isna().tolist()") == str(
        [False] * N_OBS + [True] * N_OBS
    )
    assert read_back(out, "list(a.obs['free_text'].astype(object)[:6])") == str(
        ["a", "bb", "ccc", "d", "ee", "f"]
    )
    assert read_back(out, "str(a.obs['cell_type'].dtype)") == "category"


def test_a_csc_concat_with_varp_opens_in_the_release_that_wrote_the_inputs(
    store, tmp_path, fmt, read_back
):
    """F011, F075, F118, F114: CSC X put together through buckets, dense
    layers written with the input's layout, varp merged under --merge and an
    ordered categorical kept ordered -- all opened by the release that wrote
    the inputs, 0.8 to 0.13."""
    csc = tmp_path / f"csc.{fmt}"
    result = runner.invoke(app, [
        "recast", str(store), "X", "layers/counts", "-o", str(csc), "--layout", "csc",
    ])
    assert result.exit_code == 0, _out(result)
    other = tmp_path / f"other.{fmt}"
    shutil.copytree(csc, other) if csc.is_dir() else shutil.copy2(csc, other)

    out = tmp_path / f"merged.{fmt}"
    result = runner.invoke(app, [
        "concat", str(csc), str(other), "-o", str(out), "--merge", "same",
        "--index-unique", "-", "--chunk", "2",
    ])
    assert result.exit_code == 0, _out(result)

    assert read_back(out, "a.shape") == f"({2 * N_OBS}, 4)"
    assert read_back(out, "a.X.format") == "csc"
    assert read_back(out, "bool((a.X.toarray()[:6] == a.X.toarray()[6:]).all())") == "True"
    assert read_back(out, "bool((a.layers['counts'].toarray() == a.layers['dense']).all())") == "True"
    assert read_back(out, "sorted(a.varp)") == "['corr']"
    assert read_back(out, "a.obs['cell_type'].cat.ordered") == "True"


def test_an_outer_joins_padding_opens_in_the_release_that_wrote_the_inputs(
    store, tmp_path, fmt, read_back
):
    """F204, F205: an outer join now pads a dense layer's cells for the genes
    an input lacks with NaN, where it wrote 0, and `--merge first` pads the
    first input's var columns for them, where it dropped every column: a
    boolean column becomes nullable-boolean and plain text a categorical
    with code -1. The release that wrote the inputs, 0.8 to 0.13, opens the
    output and reads the padding as missing."""
    genes = tmp_path / "genes.txt"
    genes.write_text("gene_0\ngene_1\ngene_2\n")
    fewer = tmp_path / f"fewer.{fmt}"
    result = runner.invoke(app, ["subset", str(store), "--var", str(genes), "-o", str(fewer)])
    assert result.exit_code == 0, _out(result)

    out = tmp_path / f"merged.{fmt}"
    result = runner.invoke(app, [
        "concat", str(fewer), str(store), "-o", str(out),
        "--join", "outer", "--merge", "first", "--index-unique", "-",
    ])
    assert result.exit_code == 0, _out(result)

    assert read_back(out, "a.shape") == f"({2 * N_OBS}, 4)"
    # NaN is the one value unequal to itself; numpy is not imported there.
    assert read_back(out, "int((a.layers['dense'] != a.layers['dense']).sum())") == str(N_OBS)
    assert read_back(out, "int((a.X.toarray() != a.X.toarray()).sum())") == "0"
    for column in ("gene_ids", "highly_variable", "feature_types"):
        assert read_back(out, f"a.var[{column!r}].isna().tolist()") == str([False] * 3 + [True])
    assert read_back(out, "list(a.var['gene_ids'].astype(object)[:3])") == str(
        ["ENSG0", "ENSG1", "ENSG2"]
    )
