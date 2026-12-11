"""Inner metadata joins subset aligned elements in one staged write."""

from contextlib import ExitStack, contextmanager
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from adata.commands import merge as command
from adata.elements import spec, write as ew
from adata.storage import open_store
from tests.perf_counters import count_io
from tests.test_merge_dataframe import QUIET, _invoke, _out, _read, _source


def _dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


@pytest.mark.parametrize("axis", ["obs", "var"])
@pytest.mark.parametrize("layout", ["dense", "csr", "csc"])
def test_inner_merges_match_pandas_and_subset_all_aligned_elements(new_store, tmp_path, axis, layout):
    source, opening = _source(new_store)
    with opening("a") as root:
        for frame in ("obs", "var", "obsm/table", "varm/table"):
            group = root[frame]
            n = group["_index"].shape[0]
            ew.write_categorical(group, "kind", np.arange(n, dtype=np.int8) % 2,
                                 ["a", "b", "unused"], ordered=True)
            ew.set_column_order(group, ["retained", "kind"])
        for frame, n in (("obs", 4), ("var", 3)):
            ew.write_masked(root[frame], "nullable", np.arange(n, dtype=np.int32),
                            np.arange(n) == 1, enc_type=spec.NULLABLE_INTEGER)
            ew.set_column_order(root[frame], ["retained", "kind", "nullable"])
        ew.write_string_array(root["uns"], "kind_colors", ["red", "blue", "black"])
        ew.write_dense(root["obsp"], "neighbors", np.arange(16).reshape(4, 4))
        ew.write_dense(root["varp"], "neighbors", np.arange(9).reshape(3, 3))
        if layout != "dense":
            for path in ("X", "layers/counts", "raw/X", "obsp/neighbors", "varp/neighbors"):
                parent_name, _, name = path.rpartition("/")
                parent = root[parent_name] if parent_name else root
                values = np.asarray(parent[name][...])
                del parent[name]
                matrix = (sparse.csr_matrix if layout == "csr" else sparse.csc_matrix)(values)
                ew.write_sparse(parent, name, matrix.data, matrix.indices, matrix.indptr,
                                shape=matrix.shape, enc_type=spec.CSR_MATRIX if layout == "csr" else spec.CSC_MATRIX)
        root.attrs["custom"] = "kept"
    original = _read(source)
    table = tmp_path / "meta.csv"
    table.write_text("id,value\na,3\nb,7\nunused,9\n")
    output = tmp_path / ("out.zarr" if source.is_dir() else "out.h5ad")
    with count_io() as io:
        result = _invoke(source, table, output, "--how", "inner", frame=axis)
    assert result.exit_code == 0, _out(result)
    for path, matrix in (("X", original.X), ("layers/counts", original.layers["counts"]), ("raw/X", original.raw.X)):
        key = path if layout == "dense" else path + "/data"
        read = sum(value for name, value in io.by_name.items() if name.strip("/") == key)
        assert 0 < read <= (matrix.size if layout == "dense" else matrix.nnz)
    selected = getattr(original, axis + "_names").isin(["a", "b"])
    expected = original[selected, :] if axis == "obs" else original[:, selected]
    expected = expected.copy()
    incoming = pd.read_csv(table, index_col=0)
    frame = getattr(expected, axis).join(incoming, how="left", sort=False)
    got = _read(output)
    pd.testing.assert_frame_equal(getattr(got, axis), frame)
    other = "var" if axis == "obs" else "obs"
    pd.testing.assert_frame_equal(getattr(got, other), getattr(expected, other))
    for mapping in ("obsm", "varm"):
        pd.testing.assert_frame_equal(getattr(got, mapping)["table"], getattr(expected, mapping)["table"])
    for left, right in ((got.X, expected.X), (got.layers["counts"], expected.layers["counts"]),
                        (got.obsp["neighbors"], expected.obsp["neighbors"]),
                        (got.varp["neighbors"], expected.varp["neighbors"])):
        np.testing.assert_array_equal(_dense(left), _dense(right))
        if layout != "dense":
            assert left.format == layout
    raw = original.raw.to_adata()
    raw = (raw[selected, :] if axis == "obs" else raw[:, raw.var_names.isin(expected.var_names)]).copy()
    np.testing.assert_array_equal(_dense(got.raw.X), _dense(raw.X))
    pd.testing.assert_frame_equal(got.raw.var, raw.var)
    pd.testing.assert_frame_equal(got.raw.varm["table"], raw.varm["table"])
    assert set(got.uns) == set(expected.uns)
    if "kind_colors" in expected.uns:
        np.testing.assert_array_equal(got.uns["kind_colors"], expected.uns["kind_colors"])
    assert "1 unmatched source rows" in _out(result) and "1 unused table rows" in _out(result)
    with open_store(source, "r") as src, open_store(output, "r") as dst:
        assert src.zarr_format == dst.zarr_format and dst.root.attrs["custom"] == "kept"
    assert not list(tmp_path.glob("*.adata-*"))


@pytest.mark.parametrize("frame", ["raw/var", "obsm/table", "uns/table"])
def test_inner_merge_refuses_frames_without_axis_semantics(new_store, tmp_path, frame):
    source, _ = _source(new_store)
    table = tmp_path / "meta.csv"
    table.write_text("id,value\na,1\n")
    output = tmp_path / "out.h5ad"
    result = _invoke(source, table, output, "--how", "inner", frame=frame)
    assert result.exit_code == 1 and "root AnnData obs or var" in _out(result)
    assert not output.exists() and not list(tmp_path.glob("*.adata-*"))


@pytest.mark.parametrize("problem", ["empty", "duplicates", "mudata", "bad_matrix", "bad_chunks"])
def test_inner_refusals_leave_an_existing_output_untouched(new_store, tmp_path, monkeypatch, problem):
    source, opening = _source(new_store)
    if problem in ("mudata", "bad_matrix", "bad_chunks"):
        with opening("a") as root:
            if problem == "mudata":
                root.create_group("mod")
            elif problem == "bad_chunks":
                # Bypass the storage helper's UTF-8 normalization to keep
                # this deliberately oversized fixed-width source chunk.
                create = root["obs"].create_array if source.is_dir() else root["obs"].create_dataset
                create("bad", shape=(4,), dtype=f"S{40 << 20}", chunks=(2,))
                ew.set_column_order(root["obs"], ["retained", "bad"])
            else:
                ew.write_mapping(root["obsm"], "unsupported")
    table = tmp_path / "meta.csv"
    table.write_text("id,value\n" + ("none,1\n" if problem == "empty" else "a,1\nunused,2\nunused,3\n" if problem == "duplicates" else "a,1\n"))
    output = tmp_path / "out.h5ad"
    with h5py.File(output, "w") as f:
        f.create_dataset("sentinel", data=[19])
    before = output.read_bytes()
    monkeypatch.setattr(command, "write_subset", lambda *a, **k: pytest.fail("wrote before validating the inner selection"))
    result = _invoke(source, table, output, "--how", "inner")
    assert result.exit_code == 1 and "Error:" in _out(result)
    assert output.read_bytes() == before and not list(tmp_path.glob("*.adata-*"))


def test_a_failed_inner_column_write_keeps_the_source_and_cleans_scratch(new_store, tmp_path, monkeypatch):
    """Subsetting and incoming columns must commit as one transaction."""
    from adata.core.merge import ColumnSpool
    source, _ = _source(new_store)
    original = _read(source)
    table = tmp_path / "meta.csv"
    table.write_text("id,value\na,1\n")
    monkeypatch.setattr(ColumnSpool, "write", lambda *a, **k: (_ for _ in ()).throw(OSError("injected inner failure")))
    with pytest.raises(OSError, match="injected inner failure"):
        command.merge_dataframe(source, "obs", table, None, True, QUIET, how="inner", chunk=2)
    got = _read(source)
    pd.testing.assert_frame_equal(got.obs, original.obs)
    np.testing.assert_array_equal(got.X, original.X)
    assert not list(tmp_path.glob("*.adata-*"))


@pytest.mark.perf
def test_inner_frame_reads_remain_bounded_as_columns_grow(new_store, tmp_path, monkeypatch):
    from adata.core import subset
    monkeypatch.setattr(subset, "SPARSE_BLOCK_BYTES", 4096)
    peaks = []
    for n in (128, 2048):
        source, opening = new_store(f"source{n}")
        with opening() as root:
            frame = ew.write_dataframe_header(root, "obs", [str(i) for i in range(n)], ["value", "kind"])
            ew.write_dense(frame, "value", np.arange(n, dtype=np.int64))
            ew.write_categorical(frame, "kind", np.arange(n) % 3, ["a", "b", "c", "unused"])
            ew.write_dataframe_header(root, "var", ["g"], [])
            ew.write_dense(root, "X", np.arange(n, dtype=np.float32).reshape(n, 1), replace=True)
        table = tmp_path / f"meta{n}.csv"
        table.write_text("id,added\n" + "".join(f"{i},1\n" for i in range(0, n, 2)))
        output = tmp_path / f"out{n}.h5ad"
        with count_io() as io:
            command.merge_dataframe(source, "obs", table, output, False, QUIET, how="inner", chunk=8)
        names = ("obs/value", "obs/kind/codes", "obs/_index")
        peaks.append(max(value for key, value in io.largest_elements_by_name.items() if key.strip("/") in names))
        assert _read(output).n_obs == n // 2
    assert peaks == [8, 8]


@pytest.mark.parametrize("mode", ["--replace", "--suffix"])
def test_inner_composite_keys_drop_missing_rows_and_keep_repeated_source_keys(new_store, tmp_path, mode):
    source, opening = _source(new_store)
    with opening() as root:
        frame = root["obs"]
        ew.write_string_array(frame, "sample", ["x"] * 4)
        ew.write_masked(frame, "code", np.array([1, 1, 1, 2], dtype=np.int64),
                        [False, True, False, False], enc_type=spec.NULLABLE_INTEGER)
        ew.set_column_order(frame, ["retained", "sample", "code"])
    table = tmp_path / "meta.csv"
    table.write_text("sample_key,barcode,retained\nx,02,3\nx,1,9\n")
    output = tmp_path / "out.h5ad"
    options = [mode] if mode == "--replace" else [mode, "_meta"]
    result = _invoke(source, table, output, "--how", "inner", "--on", "sample,code", "-i", "sample_key,barcode", *options)
    assert result.exit_code == 0, _out(result)
    got = _read(output)
    assert got.obs_names.tolist() == ["b", "b"]
    assert got.obs["retained" if mode == "--replace" else "retained_meta"].tolist() == [9, 9]
    assert "sample_key" not in got.obs and "barcode" not in got.obs
    np.testing.assert_array_equal(got.X, _read(source).X[[0, 2]])


def test_inner_var_can_leave_raw_with_no_matching_variables(new_store, tmp_path):
    source, opening = _source(new_store)
    with opening() as root:
        root["raw/var/_index"][:] = np.asarray(["r1", "r2", "r3", "r4", "r5"], dtype=object)
        root["raw/varm/table/_index"][:] = np.asarray(["r1", "r2", "r3", "r4", "r5"], dtype=object)
    table = tmp_path / "meta.csv"
    table.write_text("id,value\na,1\n")
    output = tmp_path / "out.h5ad"
    result = _invoke(source, table, output, "--how", "inner", frame="var")
    assert result.exit_code == 0, _out(result)
    got = _read(output)
    assert got.shape == (4, 1) and got.raw.shape == (4, 0)
    assert got.raw.varm["table"].shape == (0, 1)


@pytest.mark.perf
def test_many_categorical_columns_do_not_keep_one_open_mapping_each(new_store, tmp_path, monkeypatch):
    """Retaining category positions for uns colors also retained their mappings."""
    from adata.core import inner
    source, opening = new_store("categories")
    mappings = []
    original = inner.disk_rows

    @contextmanager
    def observed(*args):
        with original(*args) as rows:
            if isinstance(rows, np.memmap):
                mappings.append(rows)
                assert sum(not array._mmap.closed for array in mappings) <= 1
            yield rows

    monkeypatch.setattr(inner, "disk_rows", observed)
    with opening() as root:
        frame = ew.write_dataframe_header(root, "obs", ["a", "b"], [f"c{i}" for i in range(24)])
        for i in range(24):
            ew.write_categorical(frame, f"c{i}", [0, 1], ["a", "b", "unused"])
        with open_store(tmp_path / "copy.h5ad", "w") as out, ExitStack() as scratch:
            writer = inner.FrameSubset(scratch, tmp_path / "copy.h5ad", 1)
            writer.frame(frame, out.root.create_group("obs"), np.array([0]), prune=True)
            assert len(mappings) == 24 and all(array._mmap.closed for array in mappings)
    assert not list(tmp_path.glob("*.adata-*"))
