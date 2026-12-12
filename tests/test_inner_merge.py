"""Inner metadata joins subset aligned elements in one staged write."""

from contextlib import ExitStack, contextmanager
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from adata.cli import app
from adata.commands import merge as command
from adata.core import inner
from adata.core.frame import TEXT_BYTES
from adata.elements import spec, write as ew
from adata.storage import open_store
from tests.perf_counters import count_io
from tests.test_merge_dataframe import QUIET, _invoke, _out, _read, _source, runner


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
        # Arrays beside the dataframes in obsm and varm, dense and CSR.
        for mapping, n in (("obsm", 4), ("varm", 3)):
            values = np.arange(n * 2, dtype=np.float64).reshape(n, 2) + 1
            ew.write_dense(root[mapping], "dense", values)
            matrix = sparse.csr_matrix(np.where(values % 3 == 0, values, 0))
            ew.write_sparse(root[mapping], "csr", matrix.data, matrix.indices, matrix.indptr,
                            shape=matrix.shape, enc_type=spec.CSR_MATRIX)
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
        assert set(getattr(got, mapping)) == set(getattr(expected, mapping)) == {"table", "dense", "csr"}
        pd.testing.assert_frame_equal(getattr(got, mapping)["table"], getattr(expected, mapping)["table"])
        for key in ("dense", "csr"):
            left, right = getattr(got, mapping)[key], getattr(expected, mapping)[key]
            np.testing.assert_array_equal(_dense(left), _dense(right))
            assert sparse.issparse(left) == (key == "csr")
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
    if problem in ("mudata", "bad_matrix", "bad_chunks"):
        # What the store alone decides is refused before the table is read:
        # an unsupported obsm entry was refused only after the scan, sort
        # and join, and a duplicate key in the table was reported instead.
        monkeypatch.setattr(command, "scan_merge", lambda *a, **k: pytest.fail("scanned the table before a store refusal"))
        table.write_text("id,value\na,1\na,2\n")
    result = _invoke(source, table, output, "--how", "inner")
    assert result.exit_code == 1 and "Error:" in _out(result)
    if problem == "bad_matrix":
        assert "Cannot subset obsm/unsupported" in _out(result)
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
    # What `subset` reports for raw/var, which the inner join left unsaid.
    assert "Selected 0 raw/var (of 5)" in _out(result)
    assert "Warning: 1 var names not found in raw/var" in _out(result)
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


def test_a_var_join_reports_the_raw_rows_it_keeps(new_store, tmp_path):
    source, _ = _source(new_store)
    table = tmp_path / "meta.csv"
    table.write_text("id,value\na,1\nx,2\n")
    result = _invoke(source, table, tmp_path / "out.h5ad", "--how", "inner", frame="var")
    assert result.exit_code == 0, _out(result)
    assert "Selected 2 raw/var (of 5)" in _out(result) and "not found in raw/var" not in _out(result)


def _text_store(new_store, values):
    source, opening = new_store("text")
    n = len(values)
    with opening() as root:
        frame = ew.write_dataframe_header(root, "obs", [f"c{i}" for i in range(n)], ["note"])
        ew.write_string_array(frame, "note", values)
        ew.write_dataframe_header(root, "var", ["g"], [])
        ew.write_dense(root, "X", np.arange(n, dtype=np.float32).reshape(n, 1), replace=True)
    return source


def _inner(source, table, output):
    # No --chunk: the default 4,096 rows is what a long column overran.
    return runner.invoke(app, ["import", "dataframe", str(source), "obs", str(table),
                               "-o", str(output), "--merge", "--how", "inner"])


@pytest.mark.parametrize("case", ["long_column", "value_at_the_allowance"])
def test_long_text_is_read_in_shorter_blocks_not_refused(new_store, tmp_path, case):
    """A 4,096-row block of 600-character values took more than the 8 MB
    text allowance, and the inner merge refused it part way through the
    write ("reduce --chunk"); one value of about 2 MB was refused at any
    --chunk. Left merges and subset copied both."""
    if case == "long_column":
        values = [f"{i:04d}" + "x" * 600 for i in range(4000)]
    else:
        values = ["y" * ((TEXT_BYTES - inner.VALUE_BYTES) // 4), "a", "b", "c"]
    source = _text_store(new_store, values)
    table = tmp_path / "meta.csv"
    table.write_text("id,value\n" + "".join(f"c{i},{i}\n" for i in range(0, len(values), 2)))
    output = tmp_path / ("out.zarr" if source.is_dir() else "out.h5ad")
    result = _inner(source, table, output)
    assert result.exit_code == 0, _out(result)
    original = _read(source)
    expected = original[original.obs_names.isin([f"c{i}" for i in range(0, len(values), 2)])].copy()
    got = _read(output)
    pd.testing.assert_series_equal(got.obs["note"], expected.obs["note"])
    np.testing.assert_array_equal(got.X, expected.X)
    assert got.obs["value"].tolist() == list(range(0, len(values), 2))


def test_a_text_value_over_the_allowance_is_refused_before_the_output_exists(new_store, tmp_path, monkeypatch):
    source = _text_store(new_store, ["y" * ((TEXT_BYTES - inner.VALUE_BYTES) // 4 + 1), "a", "b", "c"])
    table = tmp_path / "meta.csv"
    table.write_text("id,value\nc0,1\n")
    output = tmp_path / "out.h5ad"
    with h5py.File(output, "w") as f:
        f.create_dataset("sentinel", data=[19])
    before = output.read_bytes()
    monkeypatch.setattr(command, "scan_merge", lambda *a, **k: pytest.fail("scanned the table before refusing the store"))
    result = _inner(source, table, output)
    assert result.exit_code == 1
    assert "obs/note" in _out(result) and f"more than the {TEXT_BYTES:,} bytes" in _out(result)
    assert output.read_bytes() == before and not list(tmp_path.glob("*.adata-*"))


def test_a_scalar_color_becomes_a_one_color_array_anndata_reads(new_store, tmp_path):
    """The one-element array kept the scalar's `string` encoding, and
    anndata read it back from Zarr as the text "['red']"."""
    source, opening = _source(new_store)
    with opening() as root:
        ew.write_categorical(root["obs"], "kind", np.array([0, 1, 0, 1], dtype=np.int8), ["p", "q"])
        ew.set_column_order(root["obs"], ["retained", "kind"])
        ew.write_scalar(root["uns"], "kind_colors", "red")
    table = tmp_path / "meta.csv"
    table.write_text("id,value\na,1\n")
    output = tmp_path / ("out.zarr" if source.is_dir() else "out.h5ad")
    result = _invoke(source, table, output, "--how", "inner")
    assert result.exit_code == 0, _out(result)
    original = _read(source)
    expected = original[original.obs_names.isin(["a"])].copy()
    got = _read(output)
    assert not isinstance(got.uns["kind_colors"], str)
    np.testing.assert_array_equal(np.asarray(got.uns["kind_colors"]), np.asarray(expected.uns["kind_colors"]))
    assert list(got.uns["kind_colors"]) == ["red"]
    with open_store(output, "r") as store:
        assert spec.encoding_type(store.root["uns/kind_colors"]) == spec.STRING_ARRAY


def test_a_column_an_inner_join_cannot_narrow_is_named(new_store, tmp_path):
    """The refusal spoke of a "new index", from set_index's checks, and
    named neither the frame nor the column."""
    source, opening = _source(new_store)
    with opening() as root:
        ew.write_dense(root["varm/table"], "bad[x]", np.arange(2, dtype=np.int32))
        ew.set_column_order(root["varm/table"], ["retained", "bad[x]"])
    table = tmp_path / "meta.csv"
    table.write_text("id,value\na,1\n")
    output = tmp_path / "out.h5ad"
    result = _invoke(source, table, output, "--how", "inner", frame="var")
    assert result.exit_code == 1
    assert ("--how inner cannot subset varm/table/bad[x]: it does not hold one value "
            "for each of the frame's 3 rows. Nothing was written.") in _out(result)
    assert not output.exists() and not list(tmp_path.glob("*.adata-*"))
    # An obs join copies varm whole, so it has no rows to line up there.
    result = _invoke(source, table, output, "--how", "inner")
    assert result.exit_code == 0, _out(result)
    with open_store(output, "r") as store:
        np.testing.assert_array_equal(store.root["varm/table/bad[x]"][...], np.arange(2))


def test_a_var_join_on_a_column_keeps_raw_rows_by_the_kept_names(new_store, tmp_path):
    source, opening = _source(new_store)
    with opening() as root:
        ew.write_string_array(root["var"], "gene_id", ["G1", "G2", "G3"])
        ew.set_column_order(root["var"], ["retained", "gene_id"])
    table = tmp_path / "meta.csv"
    table.write_text("gene_id,value\nG3,6\nG2,5\nG9,1\n")
    output = tmp_path / ("out.zarr" if source.is_dir() else "out.h5ad")
    result = _invoke(source, table, output, "--how", "inner", "--on", "gene_id", frame="var")
    assert result.exit_code == 0, _out(result)
    original = _read(source)
    expected = original[:, original.var["gene_id"].isin(["G2", "G3"])].copy()
    raw = original.raw.to_adata()
    raw = raw[:, raw.var_names.isin(expected.var_names)].copy()
    got = _read(output)
    assert got.var_names.tolist() == ["a", "x"] and got.var["value"].tolist() == [5, 6]
    pd.testing.assert_frame_equal(got.var.drop(columns="value"), expected.var)
    np.testing.assert_array_equal(got.X, expected.X)
    assert got.raw.var_names.tolist() == raw.var_names.tolist() == ["a", "x"]
    np.testing.assert_array_equal(_dense(got.raw.X), _dense(raw.X))


def test_an_inner_join_refuses_a_clashing_column_by_default(new_store, tmp_path, monkeypatch):
    source, _ = _source(new_store)
    table = tmp_path / "meta.csv"
    table.write_text("id,retained\na,1\n")
    output = tmp_path / "out.h5ad"
    monkeypatch.setattr(command, "write_subset", lambda *a, **k: pytest.fail("wrote despite a clash"))
    result = _invoke(source, table, output, "--how", "inner")
    assert result.exit_code == 1
    assert "Incoming column 'retained' clashes with 'retained'; use --suffix or --replace" in _out(result)
    assert not output.exists() and not list(tmp_path.glob("*.adata-*"))
