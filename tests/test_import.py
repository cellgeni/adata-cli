"""Tests for the import command."""

import json
import os
import re
import warnings
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import io as scipy_io
from scipy import sparse
from typer.testing import CliRunner

from rich.console import Console

from adata.cli import app
from tests.conftest import backend_path, backend_zarr_format
from tests.reference_stores import legacy_store
from tests.test_zarr_safety import PICKLE, REFUSED, _anndata_v2, _index_array, _poison
from tests.test_zarr_safety import marker  # noqa: F401 - fixture


runner = CliRunner()
QUIET = Console(quiet=True)


def strip_ansi(text: str) -> str:
    """Strip ANSI escape codes from text."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


class TestImportDataframe:
    def test_import_dataframe_obs_inplace(self, sample_h5ad_file, temp_dir):
        """Test importing CSV into obs with --inplace."""
        csv_file = temp_dir / "new_obs.csv"
        csv_file.write_text(
            "cell_id,score,label\n"
            "cell_1,1.5,A\n"
            "cell_2,2.5,B\n"
            "cell_3,3.5,A\n"
            "cell_4,4.5,C\n"
            "cell_5,5.5,B\n"
        )

        result = runner.invoke(
            app,
            [
                "import",
                "dataframe",
                str(sample_h5ad_file),
                "obs",
                str(csv_file),
                "--inplace",
                "-i",
                "cell_id",
            ],
        )
        assert result.exit_code == 0
        output = strip_ansi(result.output)
        assert "5 rows" in output
        assert "2 columns" in output

        with h5py.File(sample_h5ad_file, "r") as f:
            assert "obs" in f
            obs = f["obs"]
            assert "score" in obs
            assert "label" in obs

    def test_import_dataframe_obs_output(self, sample_h5ad_file, temp_dir):
        """Test importing CSV into obs with output file."""
        csv_file = temp_dir / "new_obs.csv"
        csv_file.write_text(
            "cell_id,score,label\n"
            "cell_1,1.5,A\n"
            "cell_2,2.5,B\n"
            "cell_3,3.5,A\n"
            "cell_4,4.5,C\n"
            "cell_5,5.5,B\n"
        )
        output_file = temp_dir / "output.h5ad"

        result = runner.invoke(
            app,
            [
                "import",
                "dataframe",
                str(sample_h5ad_file),
                "obs",
                str(csv_file),
                "-o",
                str(output_file),
                "-i",
                "cell_id",
            ],
        )
        assert result.exit_code == 0
        assert output_file.exists()

        # Verify output file has the new data
        with h5py.File(output_file, "r") as f:
            assert "obs" in f
            obs = f["obs"]
            assert "score" in obs

        # Verify source file is unchanged
        with h5py.File(sample_h5ad_file, "r") as f:
            obs = f["obs"]
            assert "score" not in obs

    def test_import_dataframe_var(self, sample_h5ad_file, temp_dir):
        """Test importing CSV into var."""
        csv_file = temp_dir / "new_var.csv"
        csv_file.write_text(
            "gene_id,mean,std\n"
            "gene_1,0.1,0.01\n"
            "gene_2,0.2,0.02\n"
            "gene_3,0.3,0.03\n"
            "gene_4,0.4,0.04\n"
        )

        result = runner.invoke(
            app,
            [
                "import",
                "dataframe",
                str(sample_h5ad_file),
                "var",
                str(csv_file),
                "--inplace",
                "-i",
                "gene_id",
            ],
        )
        assert result.exit_code == 0
        assert "4 rows" in strip_ansi(result.output)

    def test_import_dataframe_dimension_mismatch(self, sample_h5ad_file, temp_dir):
        """Test that dimension mismatch is rejected."""
        csv_file = temp_dir / "wrong_obs.csv"
        csv_file.write_text("cell_id,score\ncell_1,1.0\ncell_2,2.0\n")

        result = runner.invoke(
            app,
            [
                "import",
                "dataframe",
                str(sample_h5ad_file),
                "obs",
                str(csv_file),
                "--inplace",
                "-i",
                "cell_id",
            ],
        )
        assert result.exit_code == 1
        assert "mismatch" in result.output.lower()

    def test_import_dataframe_invalid_index_column(self, sample_h5ad_file, temp_dir):
        """Test that invalid index column is rejected."""
        csv_file = temp_dir / "obs.csv"
        csv_file.write_text("a,b,c\n1,2,3\n")

        result = runner.invoke(
            app,
            [
                "import",
                "dataframe",
                str(sample_h5ad_file),
                "obs",
                str(csv_file),
                "--inplace",
                "-i",
                "nonexistent",
            ],
        )
        assert result.exit_code == 1
        assert "has no 'nonexistent' column; it has: a, b, c" in strip_ansi(result.output)

    def test_import_dataframe_at_arbitrary_path(self, sample_h5ad_file, temp_dir):
        """Dataframes can be imported anywhere, not just obs/var (issue #4)."""
        csv_file = temp_dir / "data.csv"
        csv_file.write_text("a,b\n1,2\n")

        result = runner.invoke(
            app,
            [
                "import",
                "dataframe",
                str(sample_h5ad_file),
                "uns/data",
                str(csv_file),
                "--inplace",
            ],
        )
        assert result.exit_code == 0, result.output

        with h5py.File(sample_h5ad_file, "r") as f:
            assert f["uns/data"].attrs["encoding-type"] == "dataframe"
            assert "b" in f["uns/data"]

    def test_import_dataframe_requires_output_or_inplace(
        self, sample_h5ad_file, temp_dir
    ):
        """Test that either --output or --inplace is required."""
        csv_file = temp_dir / "obs.csv"
        csv_file.write_text("a,b\n1,2\n")

        result = runner.invoke(
            app,
            [
                "import",
                "dataframe",
                str(sample_h5ad_file),
                "obs",
                str(csv_file),
            ],
        )
        assert result.exit_code == 1
        assert "Output file is required" in result.output


class TestImportArray:
    def test_import_array_obsm(self, sample_h5ad_file, temp_dir):
        """Test importing NPY into obsm."""
        npy_file = temp_dir / "pca.npy"
        arr = np.random.randn(5, 10).astype(np.float32)
        np.save(npy_file, arr)

        result = runner.invoke(
            app,
            [
                "import",
                "array",
                str(sample_h5ad_file),
                "obsm/X_pca",
                str(npy_file),
                "--inplace",
            ],
        )
        assert result.exit_code == 0
        assert "5×10" in strip_ansi(result.output)

        with h5py.File(sample_h5ad_file, "r") as f:
            assert "obsm/X_pca" in f
            np.testing.assert_allclose(f["obsm/X_pca"][...], arr)

    def test_import_array_varm(self, sample_h5ad_file, temp_dir):
        """Test importing NPY into varm."""
        npy_file = temp_dir / "pcs.npy"
        arr = np.random.randn(4, 5).astype(np.float32)
        np.save(npy_file, arr)

        result = runner.invoke(
            app,
            [
                "import",
                "array",
                str(sample_h5ad_file),
                "varm/PCs",
                str(npy_file),
                "--inplace",
            ],
        )
        assert result.exit_code == 0

        with h5py.File(sample_h5ad_file, "r") as f:
            assert "varm/PCs" in f

    def test_import_array_X(self, sample_h5ad_file, temp_dir):
        """Test importing NPY into X."""
        npy_file = temp_dir / "X.npy"
        arr = np.random.randn(5, 4).astype(np.float32)
        np.save(npy_file, arr)

        result = runner.invoke(
            app,
            [
                "import",
                "array",
                str(sample_h5ad_file),
                "X",
                str(npy_file),
                "--inplace",
            ],
        )
        assert result.exit_code == 0

        with h5py.File(sample_h5ad_file, "r") as f:
            assert "X" in f
            np.testing.assert_allclose(f["X"][...], arr)

    def test_import_array_dimension_mismatch_obsm(self, sample_h5ad_file, temp_dir):
        """Test that obsm dimension mismatch is rejected."""
        npy_file = temp_dir / "bad_pca.npy"
        arr = np.random.randn(10, 5).astype(np.float32)
        np.save(npy_file, arr)

        result = runner.invoke(
            app,
            [
                "import",
                "array",
                str(sample_h5ad_file),
                "obsm/X_pca",
                str(npy_file),
                "--inplace",
            ],
        )
        assert result.exit_code == 1
        assert "mismatch" in result.output.lower()

    def test_import_array_dimension_mismatch_X(self, sample_h5ad_file, temp_dir):
        """Test that X dimension mismatch is rejected."""
        npy_file = temp_dir / "bad_X.npy"
        arr = np.random.randn(5, 10).astype(np.float32)
        np.save(npy_file, arr)

        result = runner.invoke(
            app,
            [
                "import",
                "array",
                str(sample_h5ad_file),
                "X",
                str(npy_file),
                "--inplace",
            ],
        )
        assert result.exit_code == 1
        assert "mismatch" in result.output.lower()

    def test_import_array_requires_output_or_inplace(self, sample_h5ad_file, temp_dir):
        """Test that either --output or --inplace is required."""
        npy_file = temp_dir / "data.npy"
        np.save(npy_file, np.array([1, 2, 3]))

        result = runner.invoke(
            app,
            [
                "import",
                "array",
                str(sample_h5ad_file),
                "obsm/X_pca",
                str(npy_file),
            ],
        )
        assert result.exit_code == 1
        assert "Output file is required" in result.output


class TestImportSparse:
    def test_import_sparse_X(self, sample_h5ad_file, temp_dir):
        """Test importing MTX into X."""
        mtx_file = temp_dir / "X.mtx"
        mtx_file.write_text(
            "%%MatrixMarket matrix coordinate real general\n"
            "% test matrix\n"
            "5 4 5\n"
            "1 1 1.0\n"
            "2 2 2.0\n"
            "3 3 3.0\n"
            "4 4 4.0\n"
            "5 1 5.0\n"
        )

        result = runner.invoke(
            app,
            [
                "import",
                "sparse",
                str(sample_h5ad_file),
                "X",
                str(mtx_file),
                "--inplace",
            ],
        )
        assert result.exit_code == 0
        output = strip_ansi(result.output)
        assert "5×4" in output
        assert "5 non-zero" in output

        with h5py.File(sample_h5ad_file, "r") as f:
            assert "X" in f
            X = f["X"]
            enc = X.attrs.get("encoding-type")
            if isinstance(enc, bytes):
                enc = enc.decode("utf-8")
            assert enc == "csr_matrix"

    def test_import_sparse_layer(self, sample_h5ad_file, temp_dir):
        """Test importing MTX into layers."""
        mtx_file = temp_dir / "layer.mtx"
        mtx_file.write_text(
            "%%MatrixMarket matrix coordinate real general\n"
            "5 4 3\n"
            "1 1 1.0\n"
            "3 2 2.0\n"
            "5 4 3.0\n"
        )

        result = runner.invoke(
            app,
            [
                "import",
                "sparse",
                str(sample_h5ad_file),
                "layers/counts",
                str(mtx_file),
                "--inplace",
            ],
        )
        assert result.exit_code == 0

        with h5py.File(sample_h5ad_file, "r") as f:
            assert "layers/counts" in f

    def test_import_sparse_dimension_mismatch(self, sample_h5ad_file, temp_dir):
        """Test that MTX dimension mismatch is rejected."""
        mtx_file = temp_dir / "bad.mtx"
        mtx_file.write_text(
            "%%MatrixMarket matrix coordinate real general\n" "10 4 1\n" "1 1 1.0\n"
        )

        result = runner.invoke(
            app,
            [
                "import",
                "sparse",
                str(sample_h5ad_file),
                "X",
                str(mtx_file),
                "--inplace",
            ],
        )
        assert result.exit_code == 1
        assert "mismatch" in result.output.lower()

    def test_import_sparse_requires_output_or_inplace(self, sample_h5ad_file, temp_dir):
        """Test that either --output or --inplace is required."""
        mtx_file = temp_dir / "data.mtx"
        mtx_file.write_text(
            "%%MatrixMarket matrix coordinate real general\n" "5 4 1\n" "1 1 1.0\n"
        )

        result = runner.invoke(
            app,
            [
                "import",
                "sparse",
                str(sample_h5ad_file),
                "X",
                str(mtx_file),
            ],
        )
        assert result.exit_code == 1
        assert "Output file is required" in result.output


class TestImportDict:
    def test_import_dict_uns(self, sample_h5ad_file, temp_dir):
        """Test importing JSON into uns."""
        json_file = temp_dir / "metadata.json"
        json_file.write_text(
            json.dumps(
                {
                    "version": "1.0",
                    "colors": ["red", "green", "blue"],
                    "n_pcs": 50,
                }
            )
        )

        result = runner.invoke(
            app,
            [
                "import",
                "dict",
                str(sample_h5ad_file),
                "uns/metadata",
                str(json_file),
                "--inplace",
            ],
        )
        assert result.exit_code == 0
        assert "JSON data" in result.output

        with h5py.File(sample_h5ad_file, "r") as f:
            assert "uns/metadata" in f
            assert "colors" in f["uns/metadata"]
            assert "n_pcs" in f["uns/metadata"]

    def test_import_dict_nested(self, sample_h5ad_file, temp_dir):
        """Test importing nested JSON."""
        json_file = temp_dir / "config.json"
        json_file.write_text(
            json.dumps(
                {
                    "settings": {
                        "threshold": 0.5,
                        "enabled": True,
                    },
                    "labels": ["A", "B", "C"],
                }
            )
        )

        result = runner.invoke(
            app,
            [
                "import",
                "dict",
                str(sample_h5ad_file),
                "uns/config",
                str(json_file),
                "--inplace",
            ],
        )
        assert result.exit_code == 0

        with h5py.File(sample_h5ad_file, "r") as f:
            assert "uns/config/settings" in f
            assert "uns/config/labels" in f

    def test_import_dict_requires_output_or_inplace(self, sample_h5ad_file, temp_dir):
        """Test that either --output or --inplace is required."""
        json_file = temp_dir / "data.json"
        json_file.write_text('{"key": "value"}')

        result = runner.invoke(
            app,
            [
                "import",
                "dict",
                str(sample_h5ad_file),
                "uns/data",
                str(json_file),
            ],
        )
        assert result.exit_code == 1
        assert "Output file is required" in result.output


class TestImportValidation:
    def test_replace_existing_object(self, sample_h5ad_file, temp_dir):
        """Test that existing objects can be replaced."""
        with h5py.File(sample_h5ad_file, "r") as f:
            original_X = np.array(f["X"][...])

        npy_file = temp_dir / "new_X.npy"
        new_arr = np.ones((5, 4), dtype=np.float32) * 999
        np.save(npy_file, new_arr)

        result = runner.invoke(
            app,
            [
                "import",
                "array",
                str(sample_h5ad_file),
                "X",
                str(npy_file),
                "--inplace",
            ],
        )
        assert result.exit_code == 0

        with h5py.File(sample_h5ad_file, "r") as f:
            np.testing.assert_allclose(f["X"][...], new_arr)
            assert not np.allclose(f["X"][...], original_X)


# ---------------------------------------------------------------------------
# Read back with anndata and pandas
#
# The tests above look for the written elements with h5py. These read the
# whole store back with anndata, on every backend, and compare what it holds
# with what pandas, numpy and scipy read from the input (F089).

N_OBS = 6


def _out(result) -> str:
    return " ".join(strip_ansi(result.output).split())


def _read(path: Path):
    """anndata's reading of the store, its complaints about format as errors."""
    from anndata._warnings import OldFormatWarning

    with warnings.catch_warnings():
        warnings.simplefilter("error", OldFormatWarning)
        return ad.read_h5ad(path) if path.suffix == ".h5ad" else ad.read_zarr(path)


def _write_as(obj, temp_dir: Path, backend: str, stem: str) -> Path:
    """`obj` as anndata writes it, on the test's backend."""
    path = backend_path(temp_dir, backend, stem)
    previous = ad.settings.zarr_write_format
    ad.settings.zarr_write_format = backend_zarr_format(backend) or previous
    try:
        obj.write_h5ad(path) if backend == "h5ad" else obj.write_zarr(path)
    finally:
        ad.settings.zarr_write_format = previous
    return path


@pytest.fixture
def written(temp_dir, backend):
    """A store anndata wrote, holding every slot an import can aim at."""
    obj = ad.AnnData(
        X=np.arange(N_OBS * 3, dtype="float32").reshape(N_OBS, 3),
        obs=pd.DataFrame({"n": np.arange(N_OBS)}, index=[f"c{i}" for i in range(N_OBS)]),
        var=pd.DataFrame({"m": [1.0, 2.0, 3.0]}, index=["g1", "g2", "g3"]),
    )
    obj.obsm["X_pca"] = np.ones((N_OBS, 2))
    obj.varm["PCs"] = np.ones((3, 2))
    obj.layers["counts"] = obj.X.copy()
    obj.obsp["distances"] = sparse.csr_matrix(np.eye(N_OBS, dtype="float32"))
    obj.uns["keep"] = {"a": 1}
    obj.raw = obj
    return _write_as(obj, temp_dir, backend, "written")


def _import(kind, store, entry, source, *extra):
    out = store.with_name(f"out{len(list(store.parent.glob('out*')))}{store.suffix}")
    result = runner.invoke(app, ["import", kind, str(store), entry, str(source), "-o", str(out), *extra])
    return result, out


def _pandas_frame(csv: Path, index: str, text=(), sep=","):
    """What anndata writes for `pd.read_csv`'s frame: text that repeats a
    value becomes a categorical. Columns in `text` are read as strings
    (`dtype=str`), as `--categorical` reads them."""
    frame = pd.read_csv(csv, dtype={name: str for name in text}, sep=sep).set_index(index)
    frame.index.name = None
    frame.index = frame.index.astype(str)
    obj = ad.AnnData(obs=frame)
    obj.strings_to_categoricals()
    return obj.obs


def _labels(column) -> list:
    return column.astype(object).where(column.notna(), "<na>").map(str).tolist()


def _same_frame(got, expected) -> None:
    assert list(got.index) == list(expected.index)
    assert list(got.columns) == list(expected.columns)
    for name in expected.columns:
        a, b = got[name], expected[name]
        if isinstance(b.dtype, pd.CategoricalDtype):
            assert isinstance(a.dtype, pd.CategoricalDtype), name
            assert list(a.cat.categories) == list(b.cat.categories), name
            assert a.isna().tolist() == b.isna().tolist(), name
            assert _labels(a) == _labels(b), name
        elif pd.api.types.is_string_dtype(b):
            # Text: str in pandas 3, objects in pandas 2; anndata reads a Zarr
            # string array as objects and an HDF5 one as str.
            assert pd.api.types.is_string_dtype(a), (name, a.dtype)
            assert _labels(a) == _labels(b), name
        elif b.dtype == object:
            # pandas reads True/False with gaps as Python objects, a column
            # anndata cannot write: it stays the text it was, a categorical.
            assert isinstance(a.dtype, pd.CategoricalDtype), name
            assert _labels(a) == _labels(b), name
        else:
            assert a.dtype == b.dtype, (name, a.dtype, b.dtype)
            np.testing.assert_array_equal(a.to_numpy(), b.to_numpy(), name)


CELLS = (
    "﻿cell,score,count,gappy,flag,flags,label,note,sample\n"
    "c0,1.5,1,1,True,True,A,one,1_1\n"
    "c1,,2,,False,,B,two,1_10\n"
    "c2,2.5,3,3,True,False,A,three,11_0\n"
    "c3,NA,4,4,False,True,C,four,2_1\n"
    "c4,3.5,5,5,True,,B,five,2_2\n"
    "c5,4.5,6,6,True,True,A,six,2_3\n"
)


def test_imported_columns_are_typed_as_pandas_reads_them(written, temp_dir):
    """F018: a numeric column with a gap was stored as strings ('1.5', '',
    'NA'), True/False as a categorical of strings, labels like 1_1 as
    integers (F020), and the BOM Excel writes stayed in the first name."""
    csv = temp_dir / "cells.csv"
    csv.write_text(CELLS, encoding="utf-8")

    result, out = _import("dataframe", written, "obs", csv, "-i", "cell")

    assert result.exit_code == 0, _out(result)
    got = _read(out).obs
    expected = _pandas_frame(csv, "cell")
    kinds = {
        k: "text" if pd.api.types.is_string_dtype(v) and v.dtype != "category" else str(v.dtype)
        for k, v in expected.items()
    }
    assert kinds == {
        "score": "float64", "count": "int64", "gappy": "float64", "flag": "bool",
        "flags": "object", "label": "category", "note": "text", "sample": "text",
    }
    _same_frame(got, expected)


def test_a_short_row_is_refused_before_the_store_is_touched(written, temp_dir):
    """F018: a row with too few fields was taken, its missing cells NaN."""
    csv = temp_dir / "cells.csv"
    csv.write_text("cell,a,b\n" + "".join(f"c{i},{i},{i}\n" for i in range(N_OBS - 1)) + f"c{N_OBS - 1},1\n")

    result = runner.invoke(app, ["import", "dataframe", str(written), "obs", str(csv), "--inplace"])

    assert result.exit_code == 1
    assert f"line {N_OBS + 1}: 2 fields where the header has 3" in _out(result)
    assert list(_read(written).obs.columns) == ["n"]


def test_the_export_of_a_dataframe_imports_back_as_pandas_reads_it(temp_dir, backend):
    """F018: nullable integers and categoricals with gaps are exported as
    empty fields, and came back as columns of strings."""
    obs = pd.DataFrame(
        {
            "real": [0.5, np.nan, 1.5, 2.5],
            "whole": pd.array([1, None, 3, 4], dtype="Int64"),
            "flag": [True, False, True, True],
            "maybe": pd.array([True, None, False, True], dtype="boolean"),
            "kind": pd.Categorical(["a", None, "b", "a"]),
            "name": ["w", "x", "y", "z"],
        },
        index=["c0", "c1", "c2", "c3"],
    )
    obj = ad.AnnData(obs=obs)
    path = backend_path(temp_dir, backend, "frames")
    obj.write_h5ad(path) if backend == "h5ad" else obj.write_zarr(path)
    csv, out = temp_dir / "obs.csv", temp_dir / ("back" + path.suffix)

    exported = runner.invoke(app, ["export", "dataframe", str(path), "obs", "-o", str(csv)])
    assert exported.exit_code == 0, _out(exported)
    result = runner.invoke(app, ["import", "dataframe", str(path), "obs", str(csv), "-o", str(out), "-i", "_index"])

    assert result.exit_code == 0, _out(result)
    got = _read(out).obs
    _same_frame(got, _pandas_frame(csv, "_index"))
    assert str(got["whole"].dtype) == "float64" and got["whole"].isna().tolist() == [False, True, False, False]
    assert got["kind"].isna().tolist() == [False, True, False, False]


@pytest.mark.parametrize("name", ["cells.tsv", "cells.tab", "cells.tsv.gz", "cells.txt", "cells.csv"])
def test_a_tab_separated_file_imports_as_pandas_reads_it_with_a_tab(written, temp_dir, name):
    """Every file was read as comma-separated, so a `.tsv` became an index
    of whole lines and no columns, with exit 0. The header line's tabs, or
    the extension, now say it is tab-separated: even a `.csv` whose header
    holds tabs and no comma would otherwise be one column."""
    import gzip

    table = temp_dir / name
    text = CELLS.replace(",", "\t")
    if name.endswith(".gz"):
        with gzip.open(table, "wt", encoding="utf-8") as fh:
            fh.write(text)
    else:
        table.write_text(text, encoding="utf-8")

    result, out = _import("dataframe", written, "obs", table, "-i", "cell")

    assert result.exit_code == 0, _out(result)
    expected = _pandas_frame(table, "cell", sep="\t")
    assert len(expected.columns) == 8
    _same_frame(_read(out).obs, expected)


def test_a_tsv_whose_header_holds_only_commas_is_read_as_csv(written, temp_dir):
    """`export dataframe -o obs.tsv` writes CSV whatever the name: its
    header holds commas and no tab, so the header, not the extension, says
    how to read it, and such a file still imports as it did."""
    table = temp_dir / "cells.tsv"
    table.write_text(CELLS, encoding="utf-8")

    result, out = _import("dataframe", written, "obs", table, "-i", "cell")

    assert result.exit_code == 0, _out(result)
    _same_frame(_read(out).obs, _pandas_frame(table, "cell"))


@pytest.mark.parametrize(
    "name, header, sep",
    [
        ("one.tsv", "cell\n", "\t"),
        ("one.csv", "cell\n", ","),
        ("both.tsv", 'cell\t"a,b"\n', "\t"),
        ("both.txt", '"a\tb",cell\n', ","),
    ],
)
def test_a_header_of_both_delimiters_or_neither_goes_by_the_extension(temp_dir, name, header, sep):
    """A header of one column holds neither delimiter, and a quoted name
    may hold the other one; the extension then decides, `.tsv` and `.tab`
    a tab and anything else a comma."""
    from adata.formats.table import scan_table

    table = temp_dir / name
    row = sep.join(["c0"] + ["1"] * header.count(sep))
    table.write_text("\n" + header + row + "\n")
    assert scan_table(table, delimiter=None).delimiter == sep


def test_categorical_overrides_still_apply(written, temp_dir):
    """--categorical makes a column a categorical of its text whatever its
    values, and --no-auto-categorical keeps the others as strings."""
    csv = temp_dir / "cells.csv"
    csv.write_text(CELLS, encoding="utf-8")

    forced, out = _import(
        "dataframe", written, "obs", csv, "-i", "cell", "--categorical", "note,gappy,score,flag"
    )
    assert forced.exit_code == 0, _out(forced)
    assert "(6 categorical)" in _out(forced)  # the four forced, label and flags
    got = _read(out).obs
    # Every value of `note` differs, so pandas' frame has no categorical to
    # compare it with; the others repeat a value, as the oracle needs.
    assert got["note"].dtype == "category"
    assert _labels(got["note"]) == ["one", "two", "three", "four", "five", "six"]
    expected = _pandas_frame(csv, "cell", text=["gappy", "score", "flag"])
    assert all(expected[c].dtype == "category" for c in ("gappy", "score", "flag"))
    _same_frame(got.drop(columns="note"), expected.drop(columns="note"))
    assert list(got["score"].cat.categories) == ["1.5", "2.5", "3.5", "4.5"]
    assert _labels(got["gappy"]) == ["1", "<na>", "3", "4", "5", "6"]

    plain, out = _import("dataframe", written, "obs", csv, "-i", "cell", "--no-auto-categorical")
    assert plain.exit_code == 0, _out(plain)
    got = _read(out).obs
    assert not any(isinstance(t, pd.CategoricalDtype) for t in got.dtypes)
    assert got["label"].tolist() == ["A", "B", "A", "C", "B", "A"]

    unknown, _ = _import("dataframe", written, "obs", csv, "-i", "cell", "--categorical", "nope")
    assert unknown.exit_code == 1
    assert "--categorical names 'nope', which cells.csv does not have" in _out(unknown)


def test_numeric_labels_named_categorical_survive_a_round_trip(temp_dir, backend):
    """#124: a column named in --categorical whose values looked like
    numbers (leiden's "0", "1", "10") stayed int64, with only a note, so an
    export, edit and import lost the clusters' labels and "007" its zeros."""
    obs = pd.DataFrame(
        {
            "leiden": pd.Categorical(["0", "1", "0", "2", "1", "10"]),
            "code": pd.Categorical(["007", "7", "007", None, "7", "0"]),
            "celltype": pd.Categorical(["T", "B", "T", "NK", "B", "T"]),
            "n_genes": [10, 20, 30, 40, 50, 60],
        },
        index=[f"c{i}" for i in range(6)],
    )
    path = backend_path(temp_dir, backend, "clusters")
    obj = ad.AnnData(obs=obs)
    obj.write_h5ad(path) if backend == "h5ad" else obj.write_zarr(path)
    csv = temp_dir / "obs.csv"
    exported = runner.invoke(app, ["export", "dataframe", str(path), "obs", "-o", str(csv)])
    assert exported.exit_code == 0, _out(exported)

    plain, _ = _import("dataframe", path, "obs", csv)
    forced, out = _import("dataframe", path, "obs", csv, "--categorical", "leiden,code,celltype")

    assert plain.exit_code == 0, _out(plain)
    assert forced.exit_code == 0, _out(forced)
    got = _read(out).obs
    _same_frame(got, _pandas_frame(csv, "_index", text=["leiden", "code"]))
    assert list(got["leiden"].cat.categories) == ["0", "1", "2", "10"]
    assert _labels(got["leiden"]) == list(obs["leiden"])
    assert _labels(got["code"]) == ["007", "7", "007", "<na>", "7", "0"]
    assert got["n_genes"].dtype == "int64"


def test_a_forced_numeric_column_past_the_cap_is_written_as_strings(written, temp_dir, monkeypatch):
    """Past the cap of distinct values a forced column is written as text,
    as the warning says, numbers included."""
    from adata.formats import table

    monkeypatch.setattr(table, "CATEGORY_CAP", 3)
    csv = temp_dir / "cells.csv"
    csv.write_text(CELLS, encoding="utf-8")

    result, out = _import("dataframe", written, "obs", csv, "-i", "cell", "--categorical", "count")

    assert result.exit_code == 0, _out(result)
    # The message names the cap the module was imported with, not the patch.
    assert re.search(r"'count' has more than [\d,]+ distinct values, so it is written as strings", _out(result))
    got = _read(out).obs
    assert pd.api.types.is_string_dtype(got["count"]) and got["count"].dtype != "category"
    assert _labels(got["count"]) == ["1", "2", "3", "4", "5", "6"]


def test_a_dataframe_import_holds_a_block_not_the_file(temp_dir, monkeypatch):
    """F034: the whole CSV was read into a list of dicts and then a list per
    column, so memory grew with the file. Eight times the rows must not
    take much more memory.

    Measured on HDF5. Zarr picks a column's chunks itself, the whole column
    at these sizes, and rewrites a chunk with each block written into it,
    so there memory is set by its chunk as well as by the block."""
    import tracemalloc

    from adata.elements.write import write_dataframe_header
    from adata.formats import dataframe, table

    real_scan, real_write = table.scan_table, table.write_table
    # Small blocks, so that both sizes take several.
    monkeypatch.setattr(dataframe, "scan_table", lambda *a, **k: real_scan(*a, block_bytes=1 << 16, **k), raising=False)
    monkeypatch.setattr(dataframe, "write_table", lambda *a, **k: real_write(*a, block_bytes=1 << 16, **k), raising=False)

    def peak(n: int) -> int:
        path = temp_dir / f"s{n}.h5ad"
        with h5py.File(path, "w") as f:
            write_dataframe_header(f, "obs", [f"c{i}" for i in range(n)], [])
        csv = temp_dir / f"t{n}.csv"
        csv.write_text("id,a,b,c\n" + "".join(f"c{i},{i % 97},{i % 89 / 4},l{i % 7}\n" for i in range(n)))
        with h5py.File(path, "a") as f:
            tracemalloc.start()
            try:
                dataframe.import_dataframe(f, "obs", csv, "id", QUIET)
                return tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()

    small, large = peak(5_000), peak(40_000)
    assert large < 2 * small, f"{small:,} bytes at 5,000 rows, {large:,} at 40,000"


@pytest.mark.parametrize(
    "kind,entry,source",
    [
        ("array", "obs", "rows.npy"),
        ("array", "var", "genes.npy"),
        ("array", "obsm", "rows.npy"),
        ("array", "layers", "matrix.npy"),
        ("array", "uns", "rows.npy"),
        ("array", "raw", "matrix.npy"),
        ("array", "raw/var", "genes.npy"),
        ("sparse", "obs", "matrix.mtx"),
        ("sparse", "obsm", "matrix.mtx"),
        ("sparse", "layers", "matrix.mtx"),
        ("sparse", "obs/col", "matrix.mtx"),
        ("dict", "obs", "params.json"),
        ("dict", "obsm", "params.json"),
        ("dict", "X", "params.json"),
        ("dict", "layers/counts", "params.json"),
        ("dataframe", "obsm", "rows.csv"),
        ("dataframe", "X", "rows.csv"),
        ("dataframe", "uns", "rows.csv"),
        ("array", "obs/n", "matrix.npy"),
        ("image", "uns", "tissue.png"),
        ("image", "layers", "tissue.png"),
    ],
)
def test_an_element_of_the_wrong_kind_is_refused_where_the_layout_fixes_one(
    written, temp_dir, kind, entry, source
):
    """F019: `import array data obs a.npy` (and sparse and dict, into obs,
    var, obsm or layers) exited 0, and anndata could then not read the
    store at all; with --inplace that destroyed the source's obs."""
    np.save(temp_dir / "rows.npy", np.ones((N_OBS, 2)))
    np.save(temp_dir / "genes.npy", np.ones((3, 2)))
    np.save(temp_dir / "matrix.npy", np.ones((N_OBS, 3)))
    scipy_io.mmwrite(temp_dir / "matrix.mtx", sparse.csr_matrix(np.ones((N_OBS, 3))))
    (temp_dir / "params.json").write_text('{"a": 1}')
    (temp_dir / "rows.csv").write_text("id,a\n" + "".join(f"c{i},{i}\n" for i in range(N_OBS)))
    from PIL import Image

    Image.fromarray(np.zeros((4, 4), dtype="uint8")).save(temp_dir / "tissue.png")
    before = _read(written)

    result = runner.invoke(app, ["import", kind, str(written), entry, str(temp_dir / source), "--inplace"])

    assert result.exit_code == 1, _out(result)
    assert any(
        message in _out(result)
        for message in ("would leave a store anndata cannot read", "is a group of elements", "which holds 1-D arrays")
    ), _out(result)
    after = _read(written)
    assert list(after.obs.columns) == list(before.obs.columns)
    np.testing.assert_array_equal(after.obs["n"], before.obs["n"])
    assert set(after.obsm) == set(before.obsm) and set(after.layers) == set(before.layers)


def test_an_entry_inside_a_mapping_is_still_replaced_with_any_kind(written, temp_dir):
    """Naming the entry is how to replace it: a dataframe in obsm with an
    array, or a dict in uns with an array."""
    np.save(temp_dir / "rows.npy", np.full((N_OBS, 2), 7.0))
    result, out = _import("array", written, "obsm/X_pca", temp_dir / "rows.npy")
    assert result.exit_code == 0, _out(result)
    np.testing.assert_array_equal(_read(out).obsm["X_pca"], np.full((N_OBS, 2), 7.0))

    result, out = _import("array", written, "uns/keep", temp_dir / "rows.npy")
    assert result.exit_code == 0, _out(result)
    np.testing.assert_array_equal(_read(out).uns["keep"], np.full((N_OBS, 2), 7.0))


@pytest.mark.parametrize(
    "array",
    [
        np.arange(N_OBS * 4, dtype="int16").reshape(N_OBS, 4),
        np.linspace(0, 1, N_OBS * 2).reshape(N_OBS, 2).astype("float32"),
        np.asfortranarray(np.arange(N_OBS * 3, dtype="float64").reshape(N_OBS, 3)),
        np.array([[f"label {i}", f"é{i}"] for i in range(N_OBS)]),
    ],
    ids=["int16", "float32", "fortran", "text"],
)
def test_an_imported_array_reads_back_as_numpy_saved_it(written, temp_dir, array):
    source = temp_dir / "a.npy"
    np.save(source, array)

    result, out = _import("array", written, "obsm/new", source)

    assert result.exit_code == 0, _out(result)
    got = np.asarray(_read(out).obsm["new"])
    np.testing.assert_array_equal(got, np.load(source))
    if array.dtype.kind != "U":
        assert got.dtype == array.dtype


def test_an_array_import_holds_a_block_not_the_array(new_store, temp_dir):
    """F034: `np.load` read the whole .npy (40 GB for a large X) before
    writing it in one call."""
    import tracemalloc

    from adata.formats.array import import_npy

    path, opener = new_store()
    source = temp_dir / "big.npy"
    np.save(source, np.arange(1 << 20, dtype="float64").reshape(-1, 8))
    with opener("a") as root:
        tracemalloc.start()
        try:
            import_npy(root, "uns/big", source, QUIET, chunk_elements=1 << 12)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peak < (1 << 20) * 8 / 8, f"{peak:,} bytes for an 8 MiB array"
    with opener("r") as root:
        np.testing.assert_array_equal(root["uns"]["big"][...], np.load(source))


def test_an_imported_matrix_reads_back_as_scipy_reads_it(written, temp_dir):
    source = temp_dir / "m.mtx"
    matrix = sparse.random(N_OBS, 3, density=0.5, format="csr", random_state=0, dtype="float64")
    scipy_io.mmwrite(source, matrix)

    result, out = _import("sparse", written, "layers/new", source)

    assert result.exit_code == 0, _out(result)
    got = _read(out).layers["new"]
    expected = scipy_io.mmread(source).tocsr()
    assert sparse.issparse(got) and (got != expected).nnz == 0


def test_a_json_null_is_left_out_so_older_anndata_can_read_the_store(written, temp_dir):
    """F035: a null was written as `encoding-type: null`, which anndata 0.8
    to 0.11 cannot read, so one null in params.json made the whole store
    unreadable to the release that wrote it."""
    source = temp_dir / "params.json"
    source.write_text('{"x": null, "kept": 1, "deep": {"y": null, "z": "s"}}')

    result, out = _import("dict", written, "uns/meta", source)

    assert result.exit_code == 0, _out(result)
    assert "2 null values were left out, as anndata leaves out None: uns/meta/x, uns/meta/deep/y" in _out(result)
    meta = _read(out).uns["meta"]
    assert meta == {"kept": 1, "deep": {"z": "s"}}
    nulls = []
    if out.suffix == ".h5ad":
        with h5py.File(out) as f:
            f.visititems(lambda name, obj: nulls.append(name) if obj.attrs.get("encoding-type") == "null" else None)
    else:
        nulls = [str(p) for p in out.rglob("*") if p.name in ("zarr.json", ".zattrs") and '"null"' in p.read_text()]
    assert nulls == []

    (temp_dir / "null.json").write_text("null")
    refused, _ = _import("dict", written, "uns/meta", temp_dir / "null.json")
    assert refused.exit_code == 1 and "holds only null" in _out(refused)


def test_json_arrays_are_typed_where_their_values_share_a_type(written, temp_dir):
    """F067: a mixed or nullable array was stringified value by value with
    Python's str() (`[1, null]` became ['1', 'None'])."""
    source = temp_dir / "params.json"
    payload = {
        "gaps": [1, None, 3],
        "grid": [[1.5, None], [2, 3]],
        "wide": [2**63, 1],
        "flags": [True, False],
        "mixed": [1, "x"],
        "texts": ["a", None],
        "bools_and_numbers": [True, 1],
        "nulls": [None, None],
    }
    source.write_text(json.dumps(payload))

    result, out = _import("dict", written, "uns/meta", source)

    assert result.exit_code == 0, _out(result)
    meta = _read(out).uns["meta"]
    np.testing.assert_array_equal(meta["gaps"], [1.0, np.nan, 3.0])
    np.testing.assert_array_equal(meta["grid"], [[1.5, np.nan], [2.0, 3.0]])
    assert meta["wide"].dtype == np.uint64 and meta["wide"].tolist() == [2**63, 1]
    assert meta["flags"].dtype == bool
    for name in ("mixed", "texts", "bools_and_numbers", "nulls"):
        assert json.loads(meta[name]) == payload[name], name


@pytest.mark.parametrize(
    "text,message",
    [
        ('{"n": 99999999999999999999999}', "uns/meta/n holds the whole number 99999999999999999999999"),
        ('{"n": [1, -99999999999999999999]}', "which no 64-bit integer holds"),
        ('{"a/b": 1}', "uns/meta has the name 'a/b', which cannot name an element"),
        ('{"ok": {"": 1}}', "uns/meta/ok has the name '', which cannot name an element"),
        ('{".zarray": 1, "x": 1}', "has the name '.zarray', which cannot name an element"),
        ('{"zarr.json": 1}', "has the name 'zarr.json', which cannot name an element"),
        ('[1, 2]', None),
    ],
)
def test_json_that_no_element_can_hold_is_refused_before_writing(written, temp_dir, text, message):
    """F067: an integer past 64 bits was written as an object array that
    made the store unreadable, and a key holding '/' made nested groups. A
    key named as Zarr's metadata files vanished, or failed half way through
    replacing the entry."""
    source = temp_dir / "params.json"
    source.write_text(text)
    entry = "uns" if message is None else "uns/meta"

    result = runner.invoke(app, ["import", "dict", str(written), entry, str(source), "--inplace"])

    assert result.exit_code == 1
    assert (message or "'uns' must stay a mapping") in _out(result)
    assert _read(written).uns == {"keep": {"a": 1}}


@pytest.mark.parametrize(
    "header,index,message",
    [
        (",cell,score", "cell", "has a column with no name, as pandas writes an unnamed index"),
        ("cell,a/b,score", "cell", "has the name 'a/b', which cannot name an element"),
        ("cell,.zattrs,score", "cell", "has the name '.zattrs', which cannot name an element"),
    ],
)
def test_a_column_name_no_element_can_have_is_refused_before_writing(written, temp_dir, header, index, message):
    """A column with no name (`df.to_csv()` writes its index so) failed
    after obs had been deleted, so with --inplace anndata could no longer
    read the source; a name holding '/' made a nested group."""
    csv = temp_dir / "cells.csv"
    csv.write_text(header + "\n" + "".join(f"{i},c{i},{i}\n" for i in range(N_OBS)))

    result = runner.invoke(app, ["import", "dataframe", str(written), "obs", str(csv), "-i", index, "--inplace"])

    assert result.exit_code == 1
    assert message in _out(result)
    assert list(_read(written).obs.columns) == ["n"]


# ---------------------------------------------------------------------------
# What `import array` writes into a dataframe or an aligned entry, as anndata
# reads it back (#140).


@pytest.mark.parametrize(
    "entry,rows,frame",
    [
        ("obs/score", N_OBS, lambda obj: obj.obs),
        ("var/score", 3, lambda obj: obj.var),
        ("raw/var/score", 3, lambda obj: obj.raw.var),
    ],
    ids=["obs", "var", "raw-var"],
)
def test_an_imported_column_is_one_anndata_lists(written, temp_dir, entry, rows, frame):
    """F199: `import array obs/score` exited 0 with the column in the file,
    but not in obs's `column-order`, the list anndata reads a frame's
    columns from: anndata never showed it, and a round trip through
    anndata dropped it."""
    source = temp_dir / "score.npy"
    np.save(source, np.linspace(0.5, 2.5, rows))
    before = list(frame(_read(written)).columns)

    result, out = _import("array", written, entry, source)

    assert result.exit_code == 0, _out(result)
    got = frame(_read(out))
    assert list(got.columns) == before + ["score"]
    np.testing.assert_array_equal(got["score"].to_numpy(), np.load(source))


def test_a_replaced_column_keeps_its_place_and_is_listed_once(written, temp_dir):
    """F199: a new column is added to `column-order`, but one that
    replaces a listed column stays where it was: listed twice, anndata
    would read two columns of one name."""
    np.save(temp_dir / "a.npy", np.arange(N_OBS) * 2.0)
    np.save(temp_dir / "n.npy", np.arange(N_OBS)[::-1].copy())

    result, first = _import("array", written, "obs/a", temp_dir / "a.npy")
    assert result.exit_code == 0, _out(result)
    result, second = _import("array", first, "obs/n", temp_dir / "n.npy")
    assert result.exit_code == 0, _out(result)

    obs = _read(second).obs
    assert list(obs.columns) == ["n", "a"]
    np.testing.assert_array_equal(obs["n"].to_numpy(), np.load(temp_dir / "n.npy"))
    np.testing.assert_array_equal(obs["a"].to_numpy(), np.load(temp_dir / "a.npy"))


@pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
def test_a_column_imported_into_a_store_anndata_0_7_wrote_is_listed(temp_dir, fmt):
    """F199, in anndata 0.7's layout (frames of version 0.1.0, categoricals'
    labels in `__categories`): the new column is listed after the others,
    which read back as they did."""

    def read(path):
        # anndata warns that the layout is old; that is the point here.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ad.read_h5ad(path) if fmt == "h5ad" else ad.read_zarr(path)

    source = legacy_store(fmt, temp_dir / "legacy")
    before = read(source).obs
    np.save(temp_dir / "v.npy", np.arange(len(before), dtype="float64"))
    out = temp_dir / f"out.{fmt}"

    result = runner.invoke(
        app, ["import", "array", str(source), "obs/imported", str(temp_dir / "v.npy"), "-o", str(out)]
    )

    assert result.exit_code == 0, _out(result)
    after = read(out).obs
    assert list(after.columns) == list(before.columns) + ["imported"]
    for column in before.columns:
        pd.testing.assert_series_equal(after[column], before[column])
    np.testing.assert_array_equal(after["imported"].to_numpy(), np.load(temp_dir / "v.npy"))


def test_a_column_of_a_frame_in_obsm_or_uns_is_listed_and_measured(temp_dir, backend):
    """F199: a column of any dataframe, not only obs's, was written without
    being listed, so anndata never read it. A frame in uns, which no axis
    measures, also took a column of any length, which listed would leave a
    store anndata cannot read."""
    obj = ad.AnnData(
        X=np.zeros((N_OBS, 2), dtype="float32"),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(N_OBS)]),
    )
    obj.obsm["meta"] = pd.DataFrame({"a": np.arange(N_OBS)}, index=obj.obs_names)
    obj.uns["table"] = pd.DataFrame({"b": [1.0, 2.0, 3.0, 4.0]}, index=list("wxyz"))
    store = _write_as(obj, temp_dir, backend, "frames")
    np.save(temp_dir / "rows.npy", np.arange(N_OBS) + 0.5)
    np.save(temp_dir / "four.npy", np.array([4.0, 3.0, 2.0, 1.0]))

    result, out = _import("array", store, "obsm/meta/score", temp_dir / "rows.npy")
    assert result.exit_code == 0, _out(result)
    meta = _read(out).obsm["meta"]
    assert list(meta.columns) == ["a", "score"]
    np.testing.assert_array_equal(meta["score"].to_numpy(), np.load(temp_dir / "rows.npy"))

    result, out = _import("array", store, "uns/table/score", temp_dir / "four.npy")
    assert result.exit_code == 0, _out(result)
    table = _read(out).uns["table"]
    assert list(table.columns) == ["b", "score"]
    np.testing.assert_array_equal(table["score"].to_numpy(), np.load(temp_dir / "four.npy"))

    result, out = _import("array", store, "uns/table/wrong", temp_dir / "rows.npy")
    assert result.exit_code == 1
    assert "Row count mismatch: input has 6 rows, but 'uns/table' has 4 rows." in _out(result)
    assert not out.exists()
    assert list(_read(store).uns["table"].columns) == ["b"]


@pytest.mark.parametrize(
    "index_name,entry,message",
    [
        (None, "obs/_index", "'obs/_index' is the index of 'obs', not a column"),
        ("cell", "obs/cell", "'obs/cell' is the index of 'obs', not a column"),
        ("cell", "obs/_index", "anndata keeps '_index' for a dataframe's own members"),
        (None, "obs/__categories", "anndata keeps '__categories' for a dataframe's own members"),
    ],
)
def test_a_column_named_as_the_index_is_refused(temp_dir, backend, index_name, entry, message):
    """F199: a column named as obs's index replaced the index: `import
    array obs/_index` exited 0, and anndata's obs_names became '0.0',
    '1.0', ... `_index` and `__categories` are anndata's own names in a
    frame, whatever the index is called, and are refused too."""
    names = pd.Index([f"c{i}" for i in range(N_OBS)], name=index_name)
    obj = ad.AnnData(
        X=np.zeros((N_OBS, 2), dtype="float32"),
        obs=pd.DataFrame({"n": np.arange(N_OBS)}, index=names),
    )
    store = _write_as(obj, temp_dir, backend, "named")
    np.save(temp_dir / "v.npy", np.arange(N_OBS, dtype="float64"))

    result = runner.invoke(app, ["import", "array", str(store), entry, str(temp_dir / "v.npy"), "--inplace"])

    assert result.exit_code == 1
    assert message in _out(result)
    kept = _read(store).obs
    assert list(kept.index) == [f"c{i}" for i in range(N_OBS)]
    assert list(kept.columns) == ["n"]


def test_a_raw_var_column_is_measured_against_raw_not_var(temp_dir, backend):
    """F200: `import array raw/var/<col>` checked the column against
    nothing, and wrote one of any length into raw/var. raw has variables
    of its own, here 4 where var has 2."""
    full = ad.AnnData(
        X=np.ones((N_OBS, 4), dtype="float32"),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(N_OBS)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(4)]),
    )
    full.raw = full
    store = _write_as(full[:, :2].copy(), temp_dir, backend, "raw")
    np.save(temp_dir / "two.npy", np.arange(2.0))
    np.save(temp_dir / "four.npy", np.arange(4.0) + 0.5)

    result, out = _import("array", store, "raw/var/score", temp_dir / "two.npy")
    assert result.exit_code == 1
    assert "Row count mismatch: input has 2 rows, but raw has 4 variables." in _out(result)
    assert not out.exists()

    result, out = _import("array", store, "raw/var/score", temp_dir / "four.npy")
    assert result.exit_code == 0, _out(result)
    raw_var = _read(out).raw.var
    assert list(raw_var.index) == [f"g{i}" for i in range(4)]
    np.testing.assert_array_equal(raw_var["score"].to_numpy(), np.load(temp_dir / "four.npy"))


@pytest.mark.parametrize(
    "entry,shape,message",
    [
        ("obsm/s", (), "'obsm/s' needs one row per cell (6), but the input is a scalar."),
        ("varm/s", (), "'varm/s' needs one row per feature (3), but the input is a scalar."),
        ("obsp/s", (), "'obsp/s' needs a 6×6 matrix, a row and a column per cell, but the input is a scalar."),
        ("varp/s", (), "'varp/s' needs a 3×3 matrix, a row and a column per feature, but the input is a scalar."),
        ("raw/varm/s", (), "'raw/varm/s' needs one row per variable of raw (3), but the input is a scalar."),
        ("obsp/s", (N_OBS,), "'obsp/s' needs a 6×6 matrix, a row and a column per cell, but the input is 1-D (6)."),
        ("varp/s", (3,), "'varp/s' needs a 3×3 matrix, a row and a column per feature, but the input is 1-D (3)."),
    ],
)
def test_an_input_without_the_dimensions_its_path_needs_is_refused_by_name(
    written, temp_dir, entry, shape, message
):
    """F201: a scalar .npy into obsm, varm, obsp, varp or raw/varm failed
    with 'Error: tuple index out of range'. A 1-D array into obsp or varp
    was written, though anndata cannot read a store holding one."""
    source = temp_dir / "v.npy"
    np.save(source, np.ones(shape))

    result = runner.invoke(app, ["import", "array", str(written), entry, str(source), "--inplace"])

    assert result.exit_code == 1
    assert message in _out(result)
    assert "tuple index" not in _out(result)
    kept = _read(written)
    assert set(kept.obsm) == {"X_pca"} and set(kept.obsp) == {"distances"}


@pytest.mark.parametrize(
    "kind,entry,source",
    [
        ("array", "variance_explained", "v.npy"),
        ("array", "observations", "v.npy"),
        ("array", "Xtra/emb", "v.npy"),
        ("dict", "params", "p.json"),
    ],
)
def test_a_top_level_key_outside_the_layout_is_refused_for_what_it_is(
    written, temp_dir, kind, entry, source
):
    """F202: `obs` and `var` were matched as bare prefixes, so a top-level
    key that starts with them was measured against an axis: `import array
    variance_explained` of 7 values was refused because "var has 3
    features". Such a key is refused for what it is, whatever its name and
    kind: written, it would leave a store anndata cannot read (below)."""
    np.save(temp_dir / "v.npy", np.arange(7, dtype="float64"))
    (temp_dir / "p.json").write_text('{"a": 1}')

    result = runner.invoke(app, ["import", kind, str(written), entry, str(temp_dir / source), "--inplace"])

    assert result.exit_code == 1
    assert f"'{entry}' is outside the AnnData layout" in _out(result)
    assert f"Put it in uns, such as 'uns/{entry}'" in _out(result)
    assert "features" not in _out(result)
    assert _read(written).shape == (N_OBS, 3)


def test_anndata_cannot_read_a_store_holding_a_top_level_key_outside_its_layout(written, backend):
    """F202's oracle: anndata hands every top-level member to `AnnData()`,
    so one it does not know leaves the whole store unreadable. That is why
    `import` refuses such a key, where the audit expected it written."""
    from adata.elements.write import write_dense
    from adata.storage import open_store

    with open_store(written, "a", zarr_format=backend_zarr_format(backend)) as store:
        write_dense(store.root, "variance_explained", np.arange(3.0))

    with pytest.raises(TypeError, match="variance_explained"):
        _read(written)


def test_a_text_column_goes_into_a_frame_that_had_none(temp_dir, backend):
    """F199 for text, into a frame with no columns, whose `column-order` is
    empty (on HDF5, an empty array of floats): anndata lists the column."""
    obj = ad.AnnData(
        X=np.zeros((N_OBS, 2), dtype="float32"),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(N_OBS)]),
    )
    store = _write_as(obj, temp_dir, backend, "bare")
    labels = np.array([f"type {i % 2}" for i in range(N_OBS)])
    np.save(temp_dir / "labels.npy", labels)

    result, out = _import("array", store, "obs/label", temp_dir / "labels.npy")

    assert result.exit_code == 0, _out(result)
    obs = _read(out).obs
    assert list(obs.columns) == ["label"]
    assert obs["label"].astype(str).tolist() == labels.tolist()


def test_a_column_goes_into_an_obs_with_no_encoding_as_anndata_reads_one(temp_dir):
    """anndata reads an obs group with no encoding, as some older writers
    left it, with every member but `obs_names` as a column. Such a frame
    takes a column, with no `column-order` to list it in, rather than
    being refused as a frame encoded as something else is."""
    store = temp_dir / "unencoded.h5ad"
    with h5py.File(store, "w") as handle:
        for axis, names in (("obs", [f"c{i}" for i in range(N_OBS)]), ("var", ["g1", "g2"])):
            group = handle.create_group(axis)
            group.attrs["_index"] = f"{axis}_names"
            group.create_dataset(f"{axis}_names", data=np.array(names, dtype="S"))
        handle["obs"].create_dataset("n", data=np.arange(N_OBS))
        handle.create_dataset("X", data=np.zeros((N_OBS, 2), dtype="float32"))
    np.save(temp_dir / "v.npy", np.arange(N_OBS) + 0.5)

    result, out = _import("array", store, "obs/score", temp_dir / "v.npy")

    assert result.exit_code == 0, _out(result)
    with warnings.catch_warnings():
        # anndata warns that the store has no encoding; that is the point.
        warnings.simplefilter("ignore")
        got = ad.read_h5ad(out)
    assert list(got.obs_names) == [f"c{i}" for i in range(N_OBS)]
    assert sorted(got.obs.columns) == ["n", "score"]
    np.testing.assert_array_equal(got.obs["score"].to_numpy(), np.load(temp_dir / "v.npy"))


@pytest.mark.parametrize("entry", ["mod/x", "obsmap/rna"])
def test_a_mudata_group_in_an_anndata_store_is_refused(written, temp_dir, entry):
    """F202: a top-level `mod` or `obsmap`, as a MuData store has, was
    written into an AnnData store, which anndata then could not read."""
    np.save(temp_dir / "v.npy", np.arange(N_OBS, dtype="float64"))

    result = runner.invoke(app, ["import", "array", str(written), entry, str(temp_dir / "v.npy"), "--inplace"])

    assert result.exit_code == 1
    assert f"'{entry}' is outside the AnnData layout" in _out(result)
    assert "belongs to a MuData store, and this is none" in _out(result)
    assert _read(written).shape == (N_OBS, 3)


def test_a_modality_of_an_h5mu_is_still_a_target(temp_dir):
    """`import` takes a MuData `.h5mu` as the HDF5 file it is, and its
    modalities are AnnData: `mod/rna/obsm/X_new` is written as before,
    though `mod` is no part of AnnData's own top level."""
    obj = ad.AnnData(
        X=np.ones((N_OBS, 3), dtype="float32"),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(N_OBS)]),
        var=pd.DataFrame(index=["g1", "g2", "g3"]),
    )
    obj.write_h5ad(temp_dir / "one.h5ad")
    result = runner.invoke(app, ["convert", str(temp_dir / "one.h5ad"), "-o", str(temp_dir / "one.h5mu")])
    assert result.exit_code == 0, _out(result)
    np.save(temp_dir / "e.npy", np.full((N_OBS, 2), 3.0))

    result = runner.invoke(
        app,
        ["import", "array", str(temp_dir / "one.h5mu"), "mod/rna/obsm/X_new", str(temp_dir / "e.npy"),
         "-o", str(temp_dir / "out.h5mu")],
    )

    assert result.exit_code == 0, _out(result)
    with h5py.File(temp_dir / "out.h5mu", "r") as handle:
        rna = ad.io.read_elem(handle["mod/rna"])
    np.testing.assert_array_equal(rna.obsm["X_new"], np.load(temp_dir / "e.npy"))


def _store_bytes(path: Path):
    """Every byte of a file or store, to show a refusal left it as it was."""
    if path.is_dir():
        return {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}
    return path.read_bytes()


@pytest.mark.parametrize("entry", ["mod/x", "obsmap/x", "varmap/x"])
@pytest.mark.parametrize("mode", ["-o", "--inplace"])
def test_import_dict_refuses_a_mudata_group_in_an_anndata_store_before_the_copy(
    written, temp_dir, monkeypatch, entry, mode
):
    """F202 (#140): `import dict small.h5ad mod/x x.json -o out.h5ad` wrote
    `mod/x` into an AnnData store and exited 0, and anndata could then not
    read the output ("unexpected keyword argument 'mod'"). Only the imports
    that measure a shape asked the store whether it was a MuData, and JSON
    has none. It is now refused with their message, before the source is
    copied, and leaves no output and the source as it was."""
    from adata.commands import import_data

    def copied(*args, **kwargs):
        raise AssertionError("the source was copied before the refusal")

    monkeypatch.setattr(import_data, "copy_path", copied)
    monkeypatch.setattr(import_data, "copy_store_contents", copied)
    (temp_dir / "x.json").write_text(json.dumps({"a": 1}))
    np.save(temp_dir / "v.npy", np.arange(N_OBS, dtype="float64"))
    before = _store_bytes(written)
    out = written.with_name(f"out{written.suffix}")
    target = ["-o", str(out)] if mode == "-o" else ["--inplace"]

    result = runner.invoke(app, ["import", "dict", str(written), entry, str(temp_dir / "x.json"), *target])
    as_array = runner.invoke(app, ["import", "array", str(written), entry, str(temp_dir / "v.npy"), *target])

    assert result.exit_code == 1, _out(result)
    assert f"Error: '{entry}' is outside the AnnData layout" in _out(result)
    assert f"'{entry.split('/')[0]}' belongs to a MuData store, and this is none." in _out(result)
    assert as_array.exit_code == 1 and _out(as_array) == _out(result)
    assert not out.exists()
    assert _store_bytes(written) == before
    assert sorted(p.name for p in temp_dir.glob("*adata-*")) == []


def test_import_dict_still_writes_into_a_modality_of_an_h5mu(temp_dir):
    """F202 (#140): the store decides, not the path alone, so refusing
    MuData's groups in an AnnData store leaves them targets in a MuData:
    `import dict` into `mod/rna/uns/x` of an .h5mu writes there, and
    anndata reads the modality with the entry in its uns."""
    obj = ad.AnnData(
        X=np.ones((N_OBS, 3), dtype="float32"),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(N_OBS)]),
        var=pd.DataFrame(index=["g1", "g2", "g3"]),
    )
    obj.write_h5ad(temp_dir / "one.h5ad")
    result = runner.invoke(app, ["convert", str(temp_dir / "one.h5ad"), "-o", str(temp_dir / "one.h5mu")])
    assert result.exit_code == 0, _out(result)
    (temp_dir / "x.json").write_text(json.dumps({"n": 2, "values": [1.5, 2.5], "label": "rna"}))

    result = runner.invoke(
        app,
        ["import", "dict", str(temp_dir / "one.h5mu"), "mod/rna/uns/x", str(temp_dir / "x.json"),
         "-o", str(temp_dir / "out.h5mu")],
    )

    assert result.exit_code == 0, _out(result)
    with h5py.File(temp_dir / "out.h5mu", "r") as handle:
        rna = ad.io.read_elem(handle["mod/rna"])
    assert rna.uns["x"]["n"] == 2
    np.testing.assert_array_equal(rna.uns["x"]["values"], [1.5, 2.5])
    assert rna.uns["x"]["label"] == "rna"
    assert rna.shape == (N_OBS, 3)
    assert list(rna.obs_names) == [f"c{i}" for i in range(N_OBS)]


def test_the_json_imports_own_write_refuses_a_mudata_group(new_store, temp_dir):
    """F202 (#140): the JSON import's write asks the store too, as the other
    imports' writes do through `validate_dimensions`: `import_json`, called
    without the command's check before the copy, wrote `mod/x` into an
    AnnData store."""
    from adata.formats.json_data import import_json

    (temp_dir / "x.json").write_text(json.dumps({"a": 1}))
    path, opener = new_store()
    with opener("a") as root:
        with pytest.raises(ValueError, match="'mod/x' is outside the AnnData layout.*belongs to a MuData store"):
            import_json(root, "mod/x", temp_dir / "x.json", QUIET)
        assert "mod" not in root


def _hiding_store(tmp_path: Path, payload: Path, where: str) -> Path:
    """A Zarr v2 store whose metadata hides a codec off the lists, as the
    codec guard's tests build it: obs's index names pickle in its own
    .zarray, behind an index of harmless codecs that the root's .zgroup
    embeds ("array-only"), or the index names it and the .zarray does not
    ("index-only")."""
    store = _anndata_v2(tmp_path / "hiding.zarr")
    (store / ".zmetadata").unlink()
    target = _index_array(store)
    benign = json.loads((target / ".zarray").read_text())
    poisoned = {**benign, "compressor": PICKLE, "filters": [{"id": "vlen-utf8"}]}
    if where == "array-only":
        _poison(store, payload, files="zarray")
    embedded = poisoned if where == "index-only" else benign
    root = json.loads((store / ".zgroup").read_text())
    root["consolidated_metadata"] = {
        "kind": "inline", "must_understand": False,
        "metadata": {target.relative_to(store).as_posix(): {**embedded, "attributes": {}}},
    }
    (store / ".zgroup").write_text(json.dumps(root))
    return store


def _an_input(kind: str, directory: Path) -> tuple:
    """A target and an input file of each kind that fit the store
    `_anndata_v2` writes: 4 cells and 3 genes."""
    if kind == "array":
        np.save(directory / "v.npy", np.ones((4, 2)))
        return "obsm/X_new", directory / "v.npy"
    if kind == "sparse":
        (directory / "m.mtx").write_text("%%MatrixMarket matrix coordinate real general\n4 3 1\n1 1 1.0\n")
        return "layers/new", directory / "m.mtx"
    if kind == "dataframe":
        (directory / "t.csv").write_text("cell,n\nc0,1\nc1,2\nc2,3\nc3,4\n")
        return "obs", directory / "t.csv"
    if kind == "image":
        from PIL import Image

        Image.fromarray(np.zeros((4, 4), dtype="uint8")).save(directory / "i.png")
        return "uns/img", directory / "i.png"
    (directory / "x.json").write_text('{"a": 1}')
    return "uns/extra", directory / "x.json"


@pytest.mark.parametrize("where", ["array-only", "index-only"])
@pytest.mark.parametrize("kind", ["array", "sparse", "dataframe", "image", "dict"])
def test_every_import_names_the_array_whose_codec_a_zarr_stores_metadata_hides(
    tmp_path, marker, where, kind
):
    """The pre-check opens a Zarr source with zarr itself, and refused a
    store whose metadata hid a codec off the lists in zarr's own words ("No
    group found in store '...'"), or without naming the array. Through
    `open_store`'s helper it now names the array, and the file that lists
    it where an index does, and writes nothing; the payload, where the
    store holds one, never runs."""
    store = _hiding_store(tmp_path, marker, where)
    entry, source = _an_input(kind, tmp_path)
    out = tmp_path / "out.zarr"

    result = runner.invoke(app, ["import", kind, str(store), entry, str(source), "-o", str(out)])

    assert result.exit_code == 1, _out(result)
    assert re.search(r"obs/_index\S*(, as \.zgroup lists it,)? " + REFUSED, _out(result)), _out(result)
    assert not out.exists()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes are POSIX")
@pytest.mark.parametrize("kind", ["array", "sparse", "dataframe", "image", "dict"])
def test_every_import_refuses_a_named_pipe_as_its_source_without_opening_it(tmp_path, monkeypatch, kind):
    """`import dict pipe.h5ad uns/x x.json -o out.h5ad` waited for ever once
    its pre-check opened the source with h5py, as the other imports' already
    did: opening a named pipe waits for a writer. The source is now refused
    before anything opens it, as `convert` refuses one."""
    source = tmp_path / "pipe.h5ad"
    os.mkfifo(source)
    entry, data = _an_input(kind, tmp_path)
    out = tmp_path / "out.h5ad"

    def opened(*args, **kwargs):
        raise AssertionError("the pipe was opened")

    monkeypatch.setattr(h5py, "File", opened)

    result = runner.invoke(app, ["import", kind, str(source), entry, str(data), "-o", str(out)])

    assert result.exit_code == 1, _out(result)
    assert "is not a regular file (a pipe, a socket or a device)" in _out(result)
    assert not out.exists()
