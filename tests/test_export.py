"""Tests for the export command.

F235: up to 0.17.13 these compared each export with h5py's reads of the
source, or a parser of their own, or only looked for a word in it, so an
export that wrote the wrong text passed. Each is now read by the tool
people read it with and compared with what anndata, pandas or scipy make of
the source: `.npy` by numpy, Matrix Market by scipy, CSV against pandas'
`to_csv`, JSON against anndata's `uns`.
"""

import csv
import gzip
import io
import json
import re
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.io
from typer.testing import CliRunner

# Not importorskip: a missing oracle must fail these, not skip them.
import anndata as ad
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem

from adata.cli import app


runner = CliRunner()


def _element(path: Path, key: str):
    """An element of a store, as anndata reads it."""
    with h5py.File(path, "r") as f:
        return read_elem(f[key])


def _mtx(path: Path) -> np.ndarray:
    """A Matrix Market file as scipy reads it, made dense."""
    matrix = scipy.io.mmread(path)
    return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)


def _as_pandas_writes_it(frame: "pd.DataFrame", index_label: str) -> str:
    """`frame` as pandas' `to_csv` writes it, but for the one difference
    `export dataframe` documents: a float NaN is written `nan`, where pandas
    writes an empty field. Quoting is csv's, which pandas also uses."""
    rows = list(csv.reader(io.StringIO(
        frame.to_csv(lineterminator="\n", index_label=index_label)
    )))
    for j, column in enumerate(frame.columns, start=1):
        values = frame[column]
        if values.dtype.kind == "f":
            for i in np.flatnonzero(np.isnan(values.to_numpy())):
                assert rows[i + 1][j] == ""
                rows[i + 1][j] = "nan"
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows(rows)
    return text.getvalue()


class TestExportArray:
    @pytest.mark.parametrize("chunk", [None, "3"], ids=["default", "chunk"])
    def test_export_array_dense_X(self, sample_h5ad_file, temp_dir, chunk):
        out = temp_dir / "X.npy"
        result = runner.invoke(
            app,
            ["export", "array", str(sample_h5ad_file), "X", "--output", str(out)]
            + (["--chunk", chunk] if chunk else []),
        )
        assert result.exit_code == 0, result.output

        got = np.load(out)
        expected = _element(sample_h5ad_file, "X")
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)


#: The CSR fixture's matrix, and the CSC one's, as their comments draw them.
CSR = np.array(
    [[1.0, 0.0, 2.0], [0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 5.0, 6.0]],
    dtype=np.float32,
)
CSC = np.array(
    [[1.0, 0.0, 3.0, 0.0], [0.0, 0.0, 4.0, 5.0], [2.0, 0.0, 0.0, 6.0]],
    dtype=np.float32,
)


class TestExportSparse:
    def test_export_sparse_csr(self, sample_sparse_csr_h5ad, temp_dir):
        out = temp_dir / "X_csr.mtx"
        result = runner.invoke(
            app,
            [
                "export",
                "sparse",
                str(sample_sparse_csr_h5ad),
                "X",
                "--output",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        np.testing.assert_array_equal(_mtx(out), CSR)

    def test_export_sparse_head_limits_entries(self, sample_sparse_csr_h5ad, temp_dir):
        """`--head 2` keeps the first two entries in row order, and the
        header counts them, or scipy would not read the file."""
        out = temp_dir / "X_csr_head.mtx"
        result = runner.invoke(
            app,
            [
                "export",
                "sparse",
                str(sample_sparse_csr_h5ad),
                "X",
                "--output",
                str(out),
                "--head",
                "2",
            ],
        )
        assert result.exit_code == 0, result.output

        got = scipy.io.mmread(out).tocoo()
        assert got.shape == (4, 3)
        assert got.nnz == 2
        rows, cols = np.nonzero(CSR)
        expected = sp.coo_matrix(
            (CSR[rows[:2], cols[:2]], (rows[:2], cols[:2])), shape=CSR.shape
        )
        np.testing.assert_array_equal(got.toarray(), expected.toarray())

    def test_export_sparse_csc(self, sample_sparse_csc_h5ad, temp_dir):
        out = temp_dir / "X_csc.mtx"
        result = runner.invoke(
            app, ["export", "sparse", str(sample_sparse_csc_h5ad), "X", "--output", str(out)]
        )
        assert result.exit_code == 0, result.output
        np.testing.assert_array_equal(_mtx(out), CSC)

    @pytest.mark.parametrize("layout", ["csr", "csc"])
    def test_an_anndata_matrix_exports_as_scipy_reads_it(self, temp_dir, layout):
        """F235: a matrix anndata wrote, with a row and a column empty, read
        back by scipy as anndata reads it from the store."""
        rng = np.random.default_rng(0)
        dense = rng.poisson(0.7, (7, 5)).astype(np.float64)
        dense[3] = 0
        dense[:, 2] = 0
        path = temp_dir / "src.h5ad"
        ad.AnnData(X=sp.csr_matrix(dense).asformat(layout)).write_h5ad(path)
        out = temp_dir / "X.mtx"

        result = runner.invoke(app, ["export", "sparse", str(path), "X", "-o", str(out)])
        assert result.exit_code == 0, result.output
        np.testing.assert_array_equal(_mtx(out), _element(path, "X").toarray())


class TestExportDict:
    def test_export_dict_uns(self, sample_h5ad_file, temp_dir):
        out = temp_dir / "uns.json"
        result = runner.invoke(
            app, ["export", "dict", str(sample_h5ad_file), "uns", str(out)]
        )
        assert result.exit_code == 0, result.output
        payload = json.loads(out.read_text(encoding="utf-8"))
        # The fixture's `description` is a bare array of one byte string,
        # which anndata takes for a scalar; its values are what it holds.
        with h5py.File(sample_h5ad_file, "r") as f:
            stored = f["uns/description"][...].astype(str).tolist()
        assert payload == {"description": stored} == {"description": ["Test dataset"]}

    def test_an_anndata_uns_exports_as_anndata_reads_it(self, temp_dir):
        """F235: nested mappings, numbers, text and arrays of each, as
        anndata reads them back from the store."""
        path = temp_dir / "src.h5ad"
        ad.AnnData(
            X=np.zeros((2, 2), dtype=np.float32),
            uns={
                "method": "leiden",
                "params": {"resolution": 0.5, "n_iterations": -1, "use_weights": True},
                "colors": np.array(["#1f77b4", "#ff7f0e"]),
                "counts": np.array([3, 1, 4], dtype=np.int64),
            },
        ).write_h5ad(path)
        out = temp_dir / "uns.json"

        result = runner.invoke(app, ["export", "dict", str(path), "uns", str(out)])
        assert result.exit_code == 0, result.output

        def plain(value):
            if isinstance(value, dict):
                return {k: plain(v) for k, v in value.items()}
            if isinstance(value, np.ndarray):
                return value.tolist()
            return value.item() if isinstance(value, np.generic) else value

        assert json.loads(out.read_text(encoding="utf-8")) == plain(ad.read_h5ad(path).uns)


class TestExportDataframe:
    def test_export_dataframe_obs(self, sample_h5ad_file, temp_dir):
        out = temp_dir / "obs.csv"
        result = runner.invoke(
            app,
            ["export", "dataframe", str(sample_h5ad_file), "obs", "--output", str(out)],
        )
        assert result.exit_code == 0, result.output
        # The index column is named as the store names it: anndata reads
        # this fixture's `_index` attribute but leaves the index unnamed.
        obs = ad.read_h5ad(sample_h5ad_file).obs
        assert out.read_text(encoding="utf-8") == _as_pandas_writes_it(obs, "obs_names")

    def test_export_legacy_v010_dataframe(self, sample_legacy_v010_h5ad, temp_dir):
        """Test exporting a legacy v0.1.0 dataframe with categorical columns:
        what pandas writes for the frame the fixture holds (anndata no
        longer reads it), the categorical as its labels."""
        out = temp_dir / "obs_legacy.csv"
        result = runner.invoke(
            app,
            [
                "export",
                "dataframe",
                str(sample_legacy_v010_h5ad),
                "obs",
                "--output",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        expected = pd.DataFrame(
            {
                "cell_type": pd.Categorical.from_codes(
                    [0, 1, 0, 2], ["TypeA", "TypeB", "TypeC"]
                ),
                "n_counts": np.array([100, 200, 150, 300], dtype=np.int32),
            },
            index=pd.Index(["cell_1", "cell_2", "cell_3", "cell_4"], name="obs_names"),
        )
        assert out.read_text(encoding="utf-8") == expected.to_csv(lineterminator="\n")

    @pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
    @pytest.mark.parametrize("chunk", ["1", "1000"])
    def test_every_kind_of_column_exports_as_pandas_writes_it(self, temp_dir, fmt, chunk):
        """F235: a frame of every column kind anndata writes, with missing
        values in each that can hold one, text that needs quoting and text
        beyond ASCII. The CSV is what pandas' `to_csv` writes for the frame
        anndata reads back, but for the documented differences: the index
        column is named as the store names it (`_index`, where anndata wrote
        no name), and a float NaN is written `nan`. pandas reads it as it
        reads its own."""
        n = 6
        obs = pd.DataFrame(
            {
                "cat": pd.Categorical(["a", "b", None, "a", "c", "b"]),
                "f32": np.array([0.1, np.nan, 2.5, 1e-8, 3.0, -0.0], dtype=np.float32),
                "f64": np.array([0.1, np.nan, 1e20, 1 / 3, 100.0, np.inf]),
                "i64": np.arange(n, dtype=np.int64) * 7,
                "flag": np.array([True, False, True, True, False, False]),
                "nint": pd.array([1, None, 3, 4, None, 6], dtype="Int64"),
                "nbool": pd.array([True, None, False, True, None, False], dtype="boolean"),
                "text": np.array(["x", "y,z", 'q"t', "", "two\nlines", "é"], dtype=object),
                "ntext": pd.array(["x", None, "z", "w", None, "v"], dtype="string"),
            },
            index=[f"cell_{i}" for i in range(n)],
        )
        source = ad.AnnData(X=np.zeros((n, 2), dtype=np.float32), obs=obs)
        path = temp_dir / f"src.{fmt}"
        source.write_h5ad(path) if fmt == "h5ad" else source.write_zarr(path)
        out = temp_dir / "obs.csv"

        result = runner.invoke(
            app, ["export", "dataframe", str(path), "obs", "-o", str(out), "--chunk", chunk]
        )
        assert result.exit_code == 0, result.output

        back = (ad.read_h5ad if fmt == "h5ad" else ad.read_zarr)(path).obs
        got = out.read_text(encoding="utf-8")
        assert got == _as_pandas_writes_it(back, index_label="_index")
        pd.testing.assert_frame_equal(
            pd.read_csv(io.StringIO(got), index_col=0),
            pd.read_csv(io.StringIO(back.to_csv(index_label="_index")), index_col=0),
        )


    @pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
    def test_an_output_ending_in_gz_is_gzipped_csv_that_pandas_reads(self, temp_dir, fmt):
        """`-o obs.csv.gz` wrote plain CSV text under the gzip name, which
        `gzip -d` refused and pandas, taking the compression from the name,
        could not read. It is now gzipped, as `export sparse` gzips an
        output ending in .gz, and holds what the plain export holds."""
        obs = pd.DataFrame(
            {
                "cat": pd.Categorical(["a", "b", None, "a"]),
                "f64": [0.5, np.nan, 2.5, 1e20],
                "text": np.array(["x", "y,z", "é", ""], dtype=object),
            },
            index=[f"cell_{i}" for i in range(4)],
        )
        path = temp_dir / f"src.{fmt}"
        source = ad.AnnData(obs=obs)
        source.write_h5ad(path) if fmt == "h5ad" else source.write_zarr(path)
        packed, plain = temp_dir / "obs.csv.gz", temp_dir / "obs.csv"

        for out in (packed, plain):
            result = runner.invoke(app, ["export", "dataframe", str(path), "obs", "-o", str(out)])
            assert result.exit_code == 0, result.output

        assert packed.read_bytes()[:2] == b"\x1f\x8b"
        back = (ad.read_h5ad if fmt == "h5ad" else ad.read_zarr)(path).obs
        text = gzip.decompress(packed.read_bytes()).decode("utf-8")
        assert text == plain.read_text(encoding="utf-8") == _as_pandas_writes_it(back, "_index")
        pd.testing.assert_frame_equal(
            pd.read_csv(packed, index_col=0),
            pd.read_csv(io.StringIO(back.to_csv(index_label="_index")), index_col=0),
        )

    @pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
    @pytest.mark.parametrize(
        "column, member, values, message",
        [
            ("x", None, np.arange(3.0), "'obs/x' has 3 values, but the index of 'obs' has 5"),
            ("x", None, np.arange(7.0), "'obs/x' has 7 values, but the index of 'obs' has 5"),
            ("x", None, np.arange(10.0).reshape(5, 2), "'obs/x' has shape (5, 2)"),
            ("pct[mt]", None, np.arange(3.0), "'obs/pct[mt]' has 3 values"),
            ("cat", "codes", np.zeros(3, dtype=np.int8), "'obs/cat' has 3 values"),
            ("whole", "mask", np.zeros(4, dtype=bool), "'obs/whole' has 4 values"),
        ],
        ids=["short", "long", "2-D", "bracketed-name", "categorical", "nullable"],
    )
    def test_a_column_that_is_not_one_value_a_row_is_refused_before_writing(
        self, temp_dir, fmt, column, member, values, message
    ):
        """A column shorter than the index ended the CSV at its own length,
        with exit 0; a 2-D one was flattened and cut to the index's length,
        a row's second value written as the next row's. Each is refused,
        naming the column, before the output exists. anndata, the oracle,
        refuses to read either store."""
        from adata.storage import create_dataset, open_store

        obs = pd.DataFrame(
            {
                "x": np.arange(5.0),
                "pct[mt]": np.arange(5.0),
                "cat": pd.Categorical(list("aabbc")),
                "whole": pd.array([1, None, 3, 4, 5], dtype="Int64"),
            },
            index=[f"c{i}" for i in range(5)],
        )
        path = temp_dir / f"src.{fmt}"
        source = ad.AnnData(obs=obs)
        source.write_h5ad(path) if fmt == "h5ad" else source.write_zarr(path)
        with open_store(path, "r+") as store:
            parent = store.root["obs"] if member is None else store.root["obs"][column]
            name = column if member is None else member
            attrs = dict(parent[name].attrs)
            del parent[name]
            replaced = create_dataset(parent, name, data=values)
            replaced.attrs.update(attrs)
        with pytest.raises(ValueError):
            (ad.read_h5ad if fmt == "h5ad" else ad.read_zarr)(path)
        out = temp_dir / "obs.csv"

        result = runner.invoke(app, ["export", "dataframe", str(path), "obs", "-o", str(out)])

        assert result.exit_code == 1
        assert message in " ".join(re.sub(r"\x1b\[[0-9;]*m", "", result.output).split())
        assert not out.exists()
        assert sorted(p.name for p in temp_dir.iterdir()) == [path.name]


class TestExportValidation:
    def test_wrong_type_for_dataframe(self, sample_h5ad_file, temp_dir):
        """Test that wrong object type is rejected for dataframe export."""
        out = temp_dir / "X.csv"
        result = runner.invoke(
            app,
            ["export", "dataframe", str(sample_h5ad_file), "X", "--output", str(out)],
        )
        assert result.exit_code == 1
        assert "not a group" in result.output

    def test_sparse_matrix_array_export(self, sample_sparse_csr_h5ad, temp_dir):
        """Test that sparse matrix requires sparse export."""
        out = temp_dir / "X.npy"
        result = runner.invoke(
            app,
            ["export", "array", str(sample_sparse_csr_h5ad), "X", "--output", str(out)],
        )
        # Should fail because X is sparse, not dense
        assert result.exit_code == 1

    def test_nonexistent_object(self, sample_h5ad_file, temp_dir):
        """Test that nonexistent object path is rejected."""
        out = temp_dir / "output.npy"
        result = runner.invoke(
            app,
            [
                "export",
                "array",
                str(sample_h5ad_file),
                "nonexistent/path",
                "--output",
                str(out),
            ],
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower() or "error" in result.output.lower()

    def test_export_dict_unknown_type(self, temp_dir):
        """Test that unknown/complex types can be exported as dict."""
        file_path = temp_dir / "test_unknown.h5ad"
        with h5py.File(file_path, "w") as f:
            g = f.create_group("obs")
            g.create_dataset("obs_names", data=np.array([b"cell1"]))
            g.attrs["_index"] = "obs_names"
            # Create a group without known encoding
            weird = f.create_group("weird_group")
            weird.attrs["encoding-type"] = "some_unknown_encoding"

        out = temp_dir / "weird.json"
        result = runner.invoke(
            app, ["export", "dict", str(file_path), "weird_group", str(out)]
        )
        # Should succeed as it's detected as dict
        assert result.exit_code == 0


class TestExportImage:
    def test_without_an_output_the_image_goes_to_stdout_as_png(self, temp_dir):
        """Every other export writes to stdout without --output; `export image`
        crashed instead, with "'NoneType' object has no attribute 'parent'",
        because it took the output path for granted.
        """
        import io

        from PIL import Image

        pixels = (np.arange(4 * 6 * 3) % 256).astype("uint8").reshape(4, 6, 3)
        path = temp_dir / "img.h5ad"
        with h5py.File(path, "w") as f:
            f.create_group("uns").create_dataset("img", data=pixels)

        result = runner.invoke(app, ["export", "image", str(path), "uns/img"])

        assert result.exit_code == 0, result.output
        image = Image.open(io.BytesIO(result.stdout_bytes))
        assert image.format == "PNG"
        assert np.array_equal(np.asarray(image), pixels)


@pytest.mark.perf
def test_export_array_reads_text_stored_at_a_fixed_width_a_byte_budget_at_a_time(tmp_path):
    """F220: `export array` read text `--chunk` elements a block (100,000 by
    default) whatever its stored width, so 1,000 values stored 100,000 bytes
    wide were read in one block of 100 MB, and a column of 100,000 such in
    blocks of 10 GB. A block holds no more than `TEXT_BYTES` at the stored
    width; the .npy holds what h5py reads from the store."""
    from adata.elements.read import TEXT_BYTES
    from tests.perf_counters import count_io

    path = tmp_path / "wide.h5ad"
    stored = np.array([f"v{i}".encode() for i in range(1000)], dtype="S100000")
    with h5py.File(path, "w") as f:
        f.create_group("uns").create_dataset("wide", data=stored, chunks=(8,), compression="gzip")
    out = tmp_path / "wide.npy"
    with count_io() as io:
        result = runner.invoke(app, ["export", "array", str(path), "uns/wide", "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert 0 < io.largest_by_name["/uns/wide"] <= TEXT_BYTES
    with h5py.File(path, "r") as f:
        assert np.array_equal(np.load(out), f["uns/wide"][...])
