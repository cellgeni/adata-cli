"""Tests for subset.py module functions.

F235: up to 0.17.13 these compared each output with h5py's reads of the
tool's own writing, so a defect that wrote the same wrong thing it read
back passed. Each output is now read back by anndata (`read_elem` for an
element, `read_h5ad` for a store) and compared with what anndata, pandas or
scipy make of the source.
"""

from pathlib import Path

import h5py
import numpy as np
import pytest
from rich.console import Console

# Not importorskip: a missing oracle must fail these, not skip them.
import anndata as ad
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem

from adata.commands.subset import (
    _read_name_file,
    indices_from_name_set,
    subset_axis_group,
    subset_dense_matrix,
    subset_sparse_matrix_group,
    subset_h5ad,
)


def _element(path: Path, key: str):
    """An element of a file, as anndata reads it."""
    with h5py.File(path, "r") as f:
        return read_elem(f[key])


def _same(got, want, what: str) -> None:
    """Two matrices or arrays hold the same values, sparse or dense alike."""
    assert sp.issparse(got) == sp.issparse(want), what
    if sp.issparse(want):
        assert got.format == want.format, what
        got, want = got.toarray(), want.toarray()
    assert got.shape == want.shape, what
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want), err_msg=what)


def _matrix(path: Path, key: str = "X"):
    """A hand-written sparse group as scipy builds it from its arrays.

    The fixtures write `encoding-type` with no `encoding-version`, which
    anndata will not read, so the source's matrix comes from scipy."""
    with h5py.File(path, "r") as f:
        group = f[key]
        kind = group.attrs["encoding-type"]
        kind = kind.decode() if isinstance(kind, bytes) else kind
        cls = sp.csr_matrix if kind == "csr_matrix" else sp.csc_matrix
        return cls(
            (group["data"][...], group["indices"][...], group["indptr"][...]),
            shape=tuple(int(n) for n in group.attrs["shape"]),
        )


def _sliced(matrix, obs=None, var=None):
    """`matrix[obs, var]` as scipy slices it, in the matrix's own format."""
    if obs is not None:
        matrix = matrix[np.asarray(obs)]
    if var is not None:
        matrix = matrix[:, np.asarray(var)]
    return matrix.asformat(matrix.format)


def _assert_store_matches_anndata(out: Path, source, obs=None, var=None) -> None:
    """The store at `out`, as anndata reads it, is `source[obs, var]` as
    anndata slices it: names, obs and var, X and uns."""
    got = ad.read_h5ad(out)
    want = source[
        slice(None) if obs is None else list(obs),
        slice(None) if var is None else list(var),
    ].copy()
    assert list(got.obs_names) == list(want.obs_names)
    assert list(got.var_names) == list(want.var_names)
    for axis in ("obs", "var"):
        got_frame, want_frame = getattr(got, axis), getattr(want, axis)
        if len(want_frame.columns) == 0:
            # pandas types an empty column index by how it was made, object
            # or str; with no columns there is nothing else to compare.
            assert len(got_frame.columns) == 0, axis
            pd.testing.assert_index_equal(got_frame.index, want_frame.index, obj=axis)
        else:
            pd.testing.assert_frame_equal(got_frame, want_frame, obj=axis)
    _same(got.X, want.X, "X")
    assert sorted(got.uns) == sorted(want.uns)
    for key in want.uns:
        np.testing.assert_array_equal(got.uns[key], want.uns[key], err_msg=f"uns/{key}")


class TestReadNameFile:
    """Tests for _read_name_file function."""

    def test_read_name_file(self, temp_dir):
        """Test reading names from file."""
        file_path = temp_dir / "names.txt"
        file_path.write_text("name1\nname2\nname3\n")

        names = _read_name_file(file_path)
        assert names == {"name1", "name2", "name3"}

    def test_read_name_file_with_blanks(self, temp_dir):
        """Test reading names with blank lines."""
        file_path = temp_dir / "names.txt"
        file_path.write_text("name1\n\nname2\n  \nname3\n")

        names = _read_name_file(file_path)
        assert names == {"name1", "name2", "name3"}

    def test_read_name_file_empty(self, temp_dir):
        """Test reading empty file."""
        file_path = temp_dir / "names.txt"
        file_path.write_text("")

        names = _read_name_file(file_path)
        assert names == set()


def _positions(path: Path, keep) -> list:
    """Where `keep`'s names stand among the obs names, as pandas finds them."""
    names = pd.Index(_element(path, "obs/obs_names").astype(str))
    return np.flatnonzero(names.isin(list(keep))).tolist()


class TestIndicesFromNameSet:
    """Tests for indices_from_name_set function."""

    def test_indices_from_name_set_all_found(self, sample_h5ad_file):
        """Test finding all names."""
        keep = {"cell_1", "cell_3", "cell_5"}
        with h5py.File(sample_h5ad_file, "r") as f:
            indices, missing, repeated = indices_from_name_set(f["obs"]["obs_names"], keep)
        assert indices.tolist() == _positions(sample_h5ad_file, keep) == [0, 2, 4]
        assert len(missing) == 0
        assert repeated == 0

    def test_indices_from_name_set_some_missing(self, sample_h5ad_file):
        """Test with some missing names."""
        keep = {"cell_1", "cell_99", "cell_3"}
        with h5py.File(sample_h5ad_file, "r") as f:
            indices, missing, repeated = indices_from_name_set(f["obs"]["obs_names"], keep)
        assert indices.tolist() == _positions(sample_h5ad_file, keep) == [0, 2]
        assert missing == {"cell_99"}

    def test_indices_from_name_set_none_found(self, sample_h5ad_file):
        """Test with no names found."""
        keep = {"nonexistent_1", "nonexistent_2"}
        with h5py.File(sample_h5ad_file, "r") as f:
            indices, missing, repeated = indices_from_name_set(f["obs"]["obs_names"], keep)
        assert indices.tolist() == _positions(sample_h5ad_file, keep) == []
        assert missing == {"nonexistent_1", "nonexistent_2"}

    def test_indices_from_name_set_chunked(self, temp_dir):
        """Test chunked processing with many names."""
        file_path = temp_dir / "large.h5ad"

        # Create file with many names
        with h5py.File(file_path, "w") as f:
            obs = f.create_group("obs")
            obs.attrs["_index"] = "obs_names"
            names = [f"cell_{i}" for i in range(1000)]
            obs.create_dataset("obs_names", data=np.array(names, dtype="S"))

        keep = {f"cell_{i}" for i in [0, 100, 500, 999]}
        with h5py.File(file_path, "r") as f:
            indices, missing, repeated = indices_from_name_set(
                f["obs"]["obs_names"], keep, chunk_size=100
            )
        assert indices.tolist() == _positions(file_path, keep) == [0, 100, 500, 999]
        assert len(missing) == 0
        assert repeated == 0

    def test_a_repeated_name_is_found_in_every_chunk(self, temp_dir):
        """F014: the search stopped once every name had been seen, so a
        name repeated in a later chunk was not found there."""
        file_path = temp_dir / "repeats.h5ad"
        names = [f"cell_{i % 300}" for i in range(1000)]
        with h5py.File(file_path, "w") as f:
            obs = f.create_group("obs")
            obs.attrs["_index"] = "obs_names"
            obs.create_dataset("obs_names", data=np.array(names, dtype="S"))

        keep = {"cell_7", "cell_299", "absent"}
        with h5py.File(file_path, "r") as f:
            indices, missing, repeated = indices_from_name_set(
                f["obs"]["obs_names"], keep, chunk_size=100
            )
        assert indices.tolist() == _positions(file_path, keep)
        assert len(indices) == 2 * 4 - 1  # cell_7 four times, cell_299 three
        assert missing == {"absent"}
        assert repeated == 2


class TestSubsetAxisGroup:
    """Tests for subset_axis_group function."""

    def test_subset_axis_group_with_indices(self, sample_h5ad_file, temp_dir):
        """Test subsetting axis group with indices."""
        output = temp_dir / "subset.h5ad"
        indices = np.array([0, 2, 4], dtype=np.int64)

        with h5py.File(sample_h5ad_file, "r") as src, h5py.File(output, "w") as dst:
            subset_axis_group(src["obs"], dst.create_group("obs"), indices)
            assert dict(dst["obs"].attrs) == dict(src["obs"].attrs)

        got, want = _element(output, "obs"), _element(sample_h5ad_file, "obs")
        assert sorted(got) == sorted(want) == ["cell_type", "n_counts", "obs_names"]
        for key in want:
            np.testing.assert_array_equal(got[key], want[key][indices], err_msg=key)

    def test_subset_axis_group_no_indices(self, sample_h5ad_file, temp_dir):
        """Test copying axis group without subsetting."""
        output = temp_dir / "subset.h5ad"

        with h5py.File(sample_h5ad_file, "r") as src, h5py.File(output, "w") as dst:
            subset_axis_group(src["obs"], dst.create_group("obs"), None)

        got, want = _element(output, "obs"), _element(sample_h5ad_file, "obs")
        assert sorted(got) == sorted(want)
        for key in want:
            np.testing.assert_array_equal(got[key], want[key], err_msg=key)

    def test_subset_axis_group_categorical(self, temp_dir):
        """Test subsetting axis group with categorical column.

        The source is anndata's own (the conftest fixture's categorical has
        no encoding-version, which anndata will not read): the frame read
        back is pandas' `iloc` of it, which, like this function, keeps every
        category."""
        source = temp_dir / "categorical.h5ad"
        ad.AnnData(
            X=np.arange(8, dtype=np.float32).reshape(4, 2),
            obs=pd.DataFrame(
                {"cell_type": pd.Categorical(["TypeA", "TypeB", "TypeA", "TypeC"]),
                 "n_counts": np.array([100, 200, 150, 300], dtype=np.int32)},
                index=[f"cell_{i}" for i in range(1, 5)],
            ),
        ).write_h5ad(source)
        output = temp_dir / "subset.h5ad"

        with h5py.File(source, "r") as src, h5py.File(output, "w") as dst:
            subset_axis_group(src["obs"], dst.create_group("obs"), np.array([0, 2], dtype=np.int64))

        got = _element(output, "obs")
        want = ad.read_h5ad(source).obs.iloc[[0, 2]]
        pd.testing.assert_frame_equal(got, want)
        assert list(got["cell_type"].cat.categories) == ["TypeA", "TypeB", "TypeC"]


class TestSubsetDenseMatrix:
    """Tests for subset_dense_matrix function."""

    @pytest.mark.parametrize(
        "obs, var, chunk",
        [([0, 2, 4], [0, 2], 2), ([1, 3], None, 1), (None, [1, 2], 2)],
        ids=["both_axes", "obs_only", "var_only"],
    )
    def test_subset_dense_matrix(self, sample_h5ad_file, temp_dir, obs, var, chunk):
        """Test subsetting dense matrix on both axes, or one."""
        output = temp_dir / "subset.h5ad"
        obs_idx = None if obs is None else np.array(obs, dtype=np.int64)
        var_idx = None if var is None else np.array(var, dtype=np.int64)

        with h5py.File(sample_h5ad_file, "r") as src, h5py.File(output, "w") as dst:
            subset_dense_matrix(src["X"], dst, "X", obs_idx, var_idx, chunk_rows=chunk)

        want = _element(sample_h5ad_file, "X")
        want = want if obs is None else want[obs]
        want = want if var is None else want[:, var]
        got = _element(output, "X")
        assert got.dtype == want.dtype
        _same(got, want, "X")


class TestSubsetSparseMatrixGroup:
    """Tests for subset_sparse_matrix_group function."""

    @pytest.mark.parametrize(
        "fixture, obs, var",
        [
            ("sample_sparse_csr_h5ad", [0, 2, 3], [0, 2]),
            ("sample_sparse_csr_h5ad", [0, 3], None),
            ("sample_sparse_csc_h5ad", [0, 2], [0, 2, 3]),
            # Row 1 has no non-zero elements.
            ("sample_sparse_csr_h5ad", [1], [0, 1, 2]),
        ],
        ids=["csr_both_axes", "csr_obs_only", "csc_both_axes", "empty_result"],
    )
    def test_subset_sparse_matrix(self, request, temp_dir, fixture, obs, var):
        """Test subsetting a CSR or CSC matrix group, read back by anndata
        and compared with scipy's slicing of the source."""
        source = request.getfixturevalue(fixture)
        output = temp_dir / "subset.h5ad"
        obs_idx = np.array(obs, dtype=np.int64)
        var_idx = None if var is None else np.array(var, dtype=np.int64)

        with h5py.File(source, "r") as src, h5py.File(output, "w") as dst:
            subset_sparse_matrix_group(src["X"], dst, "X", obs_idx, var_idx)

        want = _sliced(_matrix(source), obs, var)
        got = _element(output, "X")
        _same(got, want, "X")
        assert got.nnz == want.nnz


class TestSubsetH5ad:
    """Integration tests for subset_h5ad function."""

    def _subset(self, file, temp_dir, obs=None, var=None, **kwargs):
        def names(stem, values):
            if values is None:
                return None
            path = temp_dir / f"{stem}.txt"
            path.write_text("".join(f"{v}\n" for v in values))
            return path

        output = None if kwargs.get("inplace") else temp_dir / "subset.h5ad"
        subset_h5ad(
            file=file,
            output=output,
            obs_file=names("obs_names", obs),
            var_file=names("var_names", var),
            chunk_rows=1024,
            console=Console(stderr=True),
            **kwargs,
        )
        return output

    def test_subset_h5ad_creates_optional_empty_groups(
        self, sample_h5ad_file, temp_dir
    ):
        """Subset output should include optional AnnData groups even if absent in source."""
        output = self._subset(sample_h5ad_file, temp_dir, obs=["cell_1", "cell_3"])

        with h5py.File(output, "r") as f:
            for key in ("layers", "obsm", "obsp", "varm", "varp"):
                assert key in f
                assert isinstance(f[key], h5py.Group)
        got = ad.read_h5ad(output)
        for key in ("layers", "obsm", "obsp", "varm", "varp"):
            assert [k for k in getattr(got, key).keys() if k is not None] == [], key

    @pytest.mark.parametrize(
        "obs, var",
        [
            (["cell_1", "cell_3", "cell_5"], None),
            (None, ["gene_1", "gene_3"]),
            (["cell_2", "cell_4"], ["gene_2", "gene_4"]),
        ],
        ids=["obs_only", "var_only", "both"],
    )
    def test_subset_h5ad_matches_anndatas_slicing(self, sample_h5ad_file, temp_dir, obs, var):
        """Test subsetting h5ad file by obs, var or both, uns copied whole."""
        source = ad.read_h5ad(sample_h5ad_file)
        output = self._subset(sample_h5ad_file, temp_dir, obs=obs, var=var)
        _assert_store_matches_anndata(output, source, obs, var)

    @pytest.mark.parametrize(
        "fixture, obs, var",
        [
            ("sample_sparse_csr_h5ad", ["cell_1", "cell_3"], None),
            ("sample_sparse_csc_h5ad", None, ["gene_1", "gene_3"]),
            ("sample_sparse_csc_h5ad", ["cell_1", "cell_3"], ["gene_2", "gene_3", "gene_4"]),
        ],
        ids=["csr", "csc", "csc_both"],
    )
    def test_subset_h5ad_sparse(self, request, temp_dir, fixture, obs, var):
        """Test subsetting h5ad files with a CSR or CSC matrix: anndata reads
        the output (not the hand-written source, which has no
        encoding-version), and scipy slices the source."""
        source = request.getfixturevalue(fixture)
        output = self._subset(source, temp_dir, obs=obs, var=var)

        with h5py.File(source, "r") as f:
            obs_names = [n.decode() for n in f["obs/obs_names"][...]]
            var_names = [n.decode() for n in f["var/var_names"][...]]
        rows = None if obs is None else [obs_names.index(n) for n in obs]
        cols = None if var is None else [var_names.index(n) for n in var]
        got = ad.read_h5ad(output)
        assert list(got.obs_names) == (obs or obs_names)
        assert list(got.var_names) == (var or var_names)
        _same(got.X, _sliced(_matrix(source), rows, cols), "X")

    def test_subset_h5ad_obsp_sparse_group(self, temp_dir):
        """Test subsetting obsp sparse matrix groups."""
        file_path = temp_dir / "obsp_sparse.h5ad"
        with h5py.File(file_path, "w") as f:
            obs = f.create_group("obs")
            obs.attrs["_index"] = "obs_names"
            obs_names = ["cell_1", "cell_2", "cell_3", "cell_4"]
            obs.create_dataset("obs_names", data=np.array(obs_names, dtype="S"))

            var = f.create_group("var")
            var.attrs["_index"] = "var_names"
            var_names = ["gene_1", "gene_2"]
            var.create_dataset("var_names", data=np.array(var_names, dtype="S"))

            f.create_dataset("X", data=np.zeros((4, 2), dtype=np.float32))

            obsp = f.create_group("obsp")
            conn = obsp.create_group("connectivities")
            conn.attrs["encoding-type"] = "csr_matrix"
            conn.attrs["encoding-version"] = "0.1.0"
            conn.attrs["shape"] = np.array([4, 4], dtype=np.int64)
            conn.create_dataset("data", data=np.array([1.0, 2.0, 3.0, 4.0]))
            conn.create_dataset("indices", data=np.array([0, 1, 2, 3], dtype=np.int64))
            conn.create_dataset(
                "indptr", data=np.array([0, 1, 2, 3, 4], dtype=np.int64)
            )

        source = ad.read_h5ad(file_path)
        output = self._subset(file_path, temp_dir, obs=["cell_1", "cell_3"])

        _assert_store_matches_anndata(output, source, obs=["cell_1", "cell_3"])
        got = ad.read_h5ad(output).obsp["connectivities"]
        _same(got, source[["cell_1", "cell_3"]].obsp["connectivities"], "obsp")

    def test_subset_h5ad_uns_vlen_strings(self, temp_dir):
        """Test copying uns datasets with variable-length strings."""
        file_path = temp_dir / "uns_strings.h5ad"
        with h5py.File(file_path, "w") as f:
            obs = f.create_group("obs")
            obs.attrs["_index"] = "obs_names"
            obs.create_dataset(
                "obs_names", data=np.array(["cell_1", "cell_2"], dtype="S")
            )

            var = f.create_group("var")
            var.attrs["_index"] = "var_names"
            var.create_dataset(
                "var_names", data=np.array(["gene_1", "gene_2"], dtype="S")
            )

            f.create_dataset("X", data=np.zeros((2, 2), dtype=np.float32))

            uns = f.create_group("uns")
            vlen = h5py.string_dtype(encoding="utf-8")
            uns.create_dataset("labels", data=["a", "b", "c"], dtype=vlen)
            meta = uns.create_group("meta")
            meta.create_dataset("method", data="test", dtype=vlen)

        source = ad.read_h5ad(file_path)
        output = self._subset(file_path, temp_dir, obs=["cell_1"])

        got = ad.read_h5ad(output).uns
        assert list(got["labels"]) == list(source.uns["labels"]) == ["a", "b", "c"]
        assert got["meta"]["method"] == source.uns["meta"]["method"] == "test"

    def test_subset_h5ad_inplace(self, sample_h5ad_file, temp_dir):
        """Test subsetting with --inplace behavior."""
        source = ad.read_h5ad(sample_h5ad_file)
        self._subset(sample_h5ad_file, temp_dir, obs=["cell_1", "cell_3"], inplace=True)
        _assert_store_matches_anndata(sample_h5ad_file, source, obs=["cell_1", "cell_3"])

    def test_subset_h5ad_sparse_entries(self, temp_dir):
        """Test sparse matrices in layers, obsm, varm, obsp, and varp."""
        file_path = temp_dir / "sparse_entries.h5ad"

        def _csr_group(parent, name, shape):
            group = parent.create_group(name)
            group.attrs["encoding-type"] = "csr_matrix"
            group.attrs["encoding-version"] = "0.1.0"
            group.attrs["shape"] = np.array(shape, dtype=np.int64)
            n_rows, n_cols = shape
            data = []
            indices = []
            indptr = [0]
            for r in range(n_rows):
                c = r % n_cols
                data.append(float(r + 1))
                indices.append(c)
                indptr.append(len(indices))
            group.create_dataset("data", data=np.array(data, dtype=np.float32))
            group.create_dataset("indices", data=np.array(indices, dtype=np.int64))
            group.create_dataset("indptr", data=np.array(indptr, dtype=np.int64))
            return group

        with h5py.File(file_path, "w") as f:
            obs = f.create_group("obs")
            obs.attrs["_index"] = "obs_names"
            obs.create_dataset(
                "obs_names",
                data=np.array(["cell_1", "cell_2", "cell_3", "cell_4"], dtype="S"),
            )

            var = f.create_group("var")
            var.attrs["_index"] = "var_names"
            var.create_dataset(
                "var_names", data=np.array(["gene_1", "gene_2", "gene_3"], dtype="S")
            )

            f.create_dataset("X", data=np.zeros((4, 3), dtype=np.float32))

            layers = f.create_group("layers")
            _csr_group(layers, "counts", (4, 3))

            obsm = f.create_group("obsm")
            _csr_group(obsm, "pca", (4, 2))

            varm = f.create_group("varm")
            _csr_group(varm, "pca", (3, 2))

            obsp = f.create_group("obsp")
            _csr_group(obsp, "connectivities", (4, 4))

            varp = f.create_group("varp")
            _csr_group(varp, "correlations", (3, 3))

        source = ad.read_h5ad(file_path)
        obs, var = ["cell_1", "cell_3"], ["gene_1", "gene_3"]
        output = self._subset(file_path, temp_dir, obs=obs, var=var)

        _assert_store_matches_anndata(output, source, obs, var)
        got, want = ad.read_h5ad(output), source[obs, var]
        for mapping, key in (("layers", "counts"), ("obsm", "pca"), ("varm", "pca"),
                             ("obsp", "connectivities"), ("varp", "correlations")):
            element = getattr(got, mapping)[key]
            assert element.shape == (2, 2), mapping
            _same(element, getattr(want, mapping)[key], f"{mapping}/{key}")


def test_subset_writes_none_of_the_sources_own_root_attributes(new_store, temp_dir):
    """Planning that inner merges share made `subset` copy the source's root
    attributes, which neither it (up to 0.17) nor `split` writes; a merge
    keeps them itself."""
    from adata.elements import write as ew
    from adata.storage import open_store

    source, opening = new_store("source")
    with opening() as root:
        ew.write_dataframe_header(root, "obs", ["a", "b", "c"], [])
        ew.write_dataframe_header(root, "var", ["g"], [])
        ew.write_dense(root, "X", np.ones((3, 1), dtype=np.float32), replace=True)
        root.attrs["custom"] = "kept"
    output = temp_dir / ("out.zarr" if source.is_dir() else "out.h5ad")
    subset_h5ad(source, output, None, None, obs_indices=np.array([0, 2]), console=Console(quiet=True))
    with open_store(output, "r") as store:
        assert dict(store.root.attrs) == {"encoding-type": "anndata", "encoding-version": "0.1.0"}
