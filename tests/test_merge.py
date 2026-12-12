"""Mapped column writes against pandas and anndata, with bounded scratch."""

import gc
import tracemalloc
from contextlib import ExitStack, contextmanager
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest

from adata.core import keys, merge
from adata.elements import spec, write as ew
from adata.storage import RowWriter, create_dataset, open_store
from adata.util.names import natural_sorted
from adata.util.staging import staged_outputs


@contextmanager
def _mapping(beside, targets, table_rows):
    with keys.sorted_records(
        ((keys.row_key(i), keys.row_key(row)) for i, row in enumerate(targets) if row >= 0),
        beside, budget=4096, fan_in=2,
    ) as records:
        yield keys.RowMapping(records, keys.MatchCounts(len(targets), table_rows,
                                                       sum(r >= 0 for r in targets), len({r for r in targets if r >= 0})))


def _template(root, kind, n=3):
    if kind == "category":
        return ew.write_categorical(root, "column", [1, -1, 0], ["é", "细胞", "unused"], ordered=True)
    if kind == "numeric-category":
        return ew.write_categorical(root, "column", [1, -1, 0], np.array([9, 7, 2], dtype=np.int16), ordered=True)
    if kind == "nullable-int":
        return ew.write_masked(root, "column", np.array([7, -9, 12], dtype=np.int16), [False, True, False], spec.NULLABLE_INTEGER)
    if kind == "nullable-uint":
        return ew.write_masked(root, "column", np.array([2**64 - 1, 2**63 + 7, 0], dtype=np.uint64), [False, False, True], spec.NULLABLE_INTEGER)
    if kind == "nullable-bool":
        return ew.write_masked(root, "column", [True, False, True], [False, True, False], spec.NULLABLE_BOOLEAN)
    if kind == "nullable-text":
        return ew.write_masked(root, "column", ["é", "hidden", ""], [False, True, False], spec.NULLABLE_STRING_ARRAY)
    if kind == "text":
        return ew.write_string_array(root, "column", ["", "细胞", "é\ne\u0301"])
    if kind == "bool":
        values = np.array([True, False, True])
    elif kind == "uint64":
        values = np.array([2**64 - 1, 2**63 + 7, 0], dtype=kind)
    elif kind.startswith("float"):
        values = np.array([0.25, np.nan, -3.5], dtype=kind)
    elif kind.startswith("complex"):
        values = np.array([2 + 3j, np.nan, -0.5j], dtype=kind)
    else:
        values = np.array([7, -9, 12], dtype=kind)
    return ew.write_dense(root, "column", values)


def _feed(spool, source, chunk=2):
    if spec.encoding_type(source) == spec.CATEGORICAL:
        values, mask = source["codes"], None
    elif spec.encoding_type(source) in spec.MASKED_TYPES:
        values, mask = source["values"], source["mask"]
    else:
        values, mask = source, None
    for lo in range(0, values.shape[0], chunk):
        spool.add(values[lo:lo + chunk], None if mask is None else mask[lo:lo + chunk])


KINDS = ["int8", "int16", "int32", "int64", "uint64", "bool", "float32", "float64",
         "complex64", "text", "category", "numeric-category", "nullable-int",
         "nullable-uint", "nullable-bool", "nullable-text"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("targets", [[1, 0, 1, 2], [1, -1, 0, 1, 2, -1], [-1, -1]])
def test_mapped_columns_match_pandas_and_anndata(new_store, kind, targets, tmp_path):
    _, source_open = new_store("source")
    _, target_open = new_store("target")
    beside = tmp_path / "output.h5ad"
    with source_open() as source, target_open() as target:
        col = _template(source["uns"], kind)
        col.attrs["note"] = "kept"
        original = pd.Series(ad.io.read_elem(col), index=["b", "c", "a"])
        if -1 in targets and not isinstance(original.dtype, pd.CategoricalDtype):
            if kind.startswith("int") or kind == "uint64":
                original = original.astype("UInt64" if kind == "uint64" else kind.capitalize())
            elif kind == "bool":
                original = original.astype("boolean")
        names = [["b", "c", "a"][row] if row >= 0 else "missing" for row in targets]
        # pandas' many-to-one lookup is the order/missing-value oracle. Cast
        # integers before reindexing so uint64 precision never passes a float.
        expected = original.reindex(names).reset_index(drop=True)
        if kind == "text" and -1 in targets:
            # Text with gaps is a categorical of the values present, in the
            # natural order anndata gives the categories it makes.
            present = natural_sorted({value for value in expected if isinstance(value, str)})
            expected = expected.astype(object).astype(pd.CategoricalDtype(present))
        with _mapping(beside, targets, 3) as mapping, merge.column_spool(col, beside) as spool:
            _feed(spool, col)
            got = spool.write(target["uns"], "joined", mapping, chunk=1)
            actual = pd.Series(ad.io.read_elem(got))
            pd.testing.assert_series_equal(actual, expected)
            assert got.attrs["note"] == "kept"
            if kind.endswith("category"):
                assert got["codes"].dtype == col["codes"].dtype
                assert bool(got.attrs["ordered"])
    assert not list(tmp_path.glob("*.adata-scratch-*"))


@pytest.mark.parametrize("kind", ["uint64", "text", "category", "nullable-bool"])
@pytest.mark.parametrize("target_format", [None, 2, 3])
def test_columns_cross_backends_without_changing_values(new_store, kind, target_format, tmp_path):
    _, source_open = new_store("source")
    output = tmp_path / ("out.h5ad" if target_format is None else "out.zarr")
    with source_open() as source, open_store(output, "w", zarr_format=target_format) as target:
        col = _template(source["uns"], kind)
        with _mapping(output, [2, 0, 1], 3) as mapping, merge.column_spool(col, output) as spool:
            _feed(spool, col)
            got = spool.write(target.root, "column", mapping, chunk=1)
            expected = pd.Series(ad.io.read_elem(col)).iloc[[2, 0, 1]].reset_index(drop=True)
            actual = pd.Series(ad.io.read_elem(got))
            if kind == "text":
                # anndata returns different numpy text dtypes by backend;
                # pandas 3 infers strings differently from those two arrays.
                assert spec.encoding_type(got) == spec.STRING_ARRAY
                actual, expected = actual.astype(object), expected.astype(object)
            pd.testing.assert_series_equal(actual, expected)


@pytest.mark.parametrize("problem", ["budget", "scalar", "matrix", "compound", "encoding", "legacy", "unsigned-codes", "mask-dtype", "mask-shape", "nullable-dtype"])
def test_invalid_column_templates_create_no_scratch(tmp_path, problem):
    with h5py.File(tmp_path / "source.h5ad", "w") as root:
        if problem in ("encoding", "unsigned-codes"):
            source = root.create_group("col")
            spec.set_encoding(source, spec.DICT if problem == "encoding" else spec.CATEGORICAL)
            if problem == "unsigned-codes":
                ew.write_dense(source, "codes", np.array([0], dtype=np.uint8))
                ew.write_string_array(source, "categories", ["a"])
        elif problem.startswith("mask") or problem == "nullable-dtype":
            source = root.create_group("col")
            spec.set_encoding(source, spec.NULLABLE_INTEGER)
            ew.write_dense(source, "values", np.array([1], dtype=float if problem == "nullable-dtype" else int))
            ew.write_dense(source, "mask", np.array([0, 0] if problem == "mask-shape" else [0],
                                                   dtype=int if problem == "mask-dtype" else bool))
        else:
            shape = () if problem == "scalar" else ((2, 2) if problem == "matrix" else (2,))
            source = root.create_dataset("col", shape=shape, dtype=np.dtype([("a", "i4")]) if problem == "compound" else np.int64)
            spec.set_encoding(source, spec.ARRAY)
            if problem == "legacy":
                source.attrs["categories"] = "old"
        with pytest.raises(ValueError):
            with merge.column_spool(source, tmp_path / "out.h5ad", budget=1 if problem == "budget" else 32768):
                pytest.fail("invalid template was accepted")
    assert not list(tmp_path.glob("*.adata-scratch-*"))


def test_scaleoffset_columns_refuse_gaps_that_the_filter_cannot_represent(tmp_path):
    with h5py.File(tmp_path / "source.h5ad", "w") as root:
        col = root.create_dataset("column", data=np.array([1.0, 2.0]), scaleoffset=2)
        spec.set_encoding(col, spec.ARRAY)
        beside = tmp_path / "out.h5ad"
        with _mapping(beside, [0, -1, 1], 2) as mapping, merge.column_spool(col, beside) as spool:
            _feed(spool, col)
            with pytest.raises(ValueError, match="scale-offset"):
                spool.write(root, "result", mapping)
            assert "result" not in root


def test_a_partial_scratch_setup_is_removed(tmp_path, monkeypatch):
    original = merge.scratch_file
    calls = 0

    def fail_second(beside):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("scratch creation failed")
        return original(beside)

    with h5py.File(tmp_path / "source.h5ad", "w") as root:
        col = ew.write_string_array(root, "column", ["a", "b"])  # text keeps two scratch files
        monkeypatch.setattr(merge, "scratch_file", fail_second)
        with pytest.raises(OSError, match="scratch creation failed"):
            with merge.column_spool(col, tmp_path / "out.h5ad"):
                pytest.fail("scratch creation should fail")
    assert not list(tmp_path.glob("*.adata-scratch-*"))


@pytest.mark.parametrize("kind", ["text", "nullable-text"])
def test_invalid_spool_offsets_fail_without_an_unbounded_read(tmp_path, kind):
    with h5py.File(tmp_path / "source.h5ad", "w") as root:
        col = _template(root, kind)
        beside = tmp_path / "out.h5ad"
        with _mapping(beside, [0, 1, 2], 3) as mapping, merge.column_spool(col, beside) as spool:
            _feed(spool, col)
            with spool.index.open("r+b") as f:
                ref = np.zeros(1, dtype=merge._REFERENCE)
                ref["offset"] = 2**63
                ref["length"] = 2**63
                f.write(ref.tobytes())
            with pytest.raises(ValueError, match="reference in merge scratch"):
                spool.write(root, "result", mapping)


def test_cleanup_failure_does_not_replace_the_original_error(tmp_path, monkeypatch):
    original = Path.unlink

    def fail(path, *args, **kwargs):
        if ".adata-scratch-" in path.name:
            raise OSError("cleanup failed")
        return original(path, *args, **kwargs)

    with h5py.File(tmp_path / "source.h5ad", "w") as root:
        col = ew.write_dense(root, "column", np.array([1]))
        with pytest.warns(UserWarning, match="Could not remove merge scratch"), pytest.raises(RuntimeError, match="original failure"):
            with merge.column_spool(col, tmp_path / "out.h5ad"):
                monkeypatch.setattr(Path, "unlink", fail)
                raise RuntimeError("original failure")
    for path in tmp_path.glob("*.adata-scratch-*"):
        original(path)


def test_big_endian_numeric_precision_and_layout_survive(tmp_path):
    path = tmp_path / "out.h5ad"
    with open_store(tmp_path / "source.h5ad", "w") as source, open_store(path, "w") as out:
        col = source.root.create_dataset("col", data=np.array([32767, -32768, 0], dtype=">i2"),
                                         chunks=(2,), compression="gzip", compression_opts=9,
                                         shuffle=True, fletcher32=True)
        spec.set_encoding(col, spec.ARRAY)
        with _mapping(path, [2, -1, 0, 1], 3) as mapping, merge.column_spool(col, path) as spool:
            _feed(spool, col)
            got = spool.write(out.root, "joined", mapping)
            values = got["values"]
            assert values.dtype == col.dtype
            assert (values.chunks, values.compression, values.compression_opts, values.shuffle, values.fletcher32) == ((2,), "gzip", 9, True, True)
            np.testing.assert_array_equal(values[:], [0, 0, 32767, -32768])
            np.testing.assert_array_equal(got["mask"][:], [False, True, False, False])


@pytest.mark.parametrize("targets", [[], [-1, -1]])
def test_empty_tables_can_supply_only_missing_rows(new_store, targets, tmp_path):
    _, opening = new_store()
    with opening() as root:
        col = ew.write_dense(root["uns"], "column", np.array([], dtype=np.int32))
        with _mapping(tmp_path / "out.h5ad", targets, 0) as mapping, merge.column_spool(col, tmp_path / "out.h5ad") as spool:
            result = spool.write(root["uns"], "result", mapping, chunk=1)
            actual = pd.Series(ad.io.read_elem(result))
            expected = pd.Series(pd.array([pd.NA] * len(targets), dtype="Int32")) if targets else pd.Series([], dtype="int32")
            pd.testing.assert_series_equal(actual, expected)


def test_several_columns_share_one_table_pass_without_open_idle_files(new_store, tmp_path, monkeypatch):
    _, opening = new_store()
    beside = tmp_path / "out.h5ad"
    active, peak = 0, 0
    original = Path.open

    @contextmanager
    def counted(path, *args, **kwargs):
        nonlocal active, peak
        if ".adata-scratch-" not in path.name:
            with original(path, *args, **kwargs) as f:
                yield f
            return
        active += 1
        peak = max(peak, active)
        try:
            with original(path, *args, **kwargs) as f:
                yield f
        finally:
            active -= 1

    with opening() as root, _mapping(beside, [2, 0, -1, 1], 3) as mapping, ExitStack() as stack:
        templates = [ew.write_dense(root["uns"], f"c{i}", np.arange(3, dtype=np.int64) + i) for i in range(24)]
        spools = [stack.enter_context(merge.column_spool(col, beside)) for col in templates]
        monkeypatch.setattr(Path, "open", counted)
        for row in range(3):
            for col, spool in zip(templates, spools):
                spool.add(col[row:row + 1])
        assert active == 0
        for i, spool in enumerate(spools):
            got = spool.write(root["uns"], f"j{i}", mapping, chunk=1)
            np.testing.assert_array_equal(got["values"][:], [i + 2, i, 0, i + 1])
        assert peak <= 5  # sorted-run outputs, their input and the two spools


def test_long_values_fit_the_column_sorters_record_allowance(new_store, tmp_path):
    _, opening = new_store()
    beside = tmp_path / "out.h5ad"
    text = "细胞" * 175000  # exceeds the default external key record allowance
    with opening() as root:
        col = ew.write_string_array(root["uns"], "column", [text, ""])
        with _mapping(beside, [1, 0, 0, -1], 2) as mapping, merge.column_spool(col, beside) as spool:
            _feed(spool, col, chunk=1)
            result = spool.write(root["uns"], "result", mapping, chunk=100)
            got = pd.Series(ad.io.read_elem(result))
            expected = pd.Series(pd.Categorical(["", text, text, None], categories=["", text]))
            pd.testing.assert_series_equal(got, expected)


@pytest.mark.parametrize("problem", ["truncated-data", "truncated-index", "bad-count", "table-row", "duplicate", "past-end", "unfinished", "chunk", "existing"])
def test_invalid_plans_are_refused_before_creating_a_column(new_store, tmp_path, problem):
    _, opening = new_store()
    beside = tmp_path / "out.h5ad"
    targets = [0, 9] if problem == "table-row" else [2, 0]
    with opening() as root:
        # Numbers keep no per-row file; a nullable column's mask does.
        col = _template(root["uns"], "nullable-int" if problem == "truncated-index" else "int64")
        with _mapping(beside, targets, 3) as mapping, merge.column_spool(col, beside) as spool:
            if problem != "unfinished":
                _feed(spool, col)
            if problem.startswith("truncated"):
                (spool.data if problem.endswith("data") else spool.index).write_bytes(b"")
            elif problem == "bad-count":
                mapping.counts.matched = 1
            elif problem in ("duplicate", "past-end"):
                mapping.records.path.write_bytes(b"")
                with mapping.records.path.open("wb") as f:
                    for row in ([0, 0] if problem == "duplicate" else [0, 2]):
                        keys._put(f, (keys.row_key(row), keys.row_key(0)))
            elif problem == "existing":
                ew.write_dense(root["uns"], "result", np.array([99]))
            with pytest.raises(ValueError):
                spool.write(root["uns"], "result", mapping, chunk=0 if problem == "chunk" else 2)
            if problem == "existing":
                assert root["uns/result"][0] == 99
            else:
                assert "result" not in root["uns"]


@pytest.mark.parametrize("problem", ["dtype", "shape", "too-many", "unexpected-mask", "large-block", "code", "text-type", "text-size", "nul", "utf8", "missing-mask", "mask-type", "mask-shape"])
def test_invalid_input_blocks_fail_and_clean_all_scratch(new_store, tmp_path, problem):
    _, opening = new_store()
    beside = tmp_path / "out.h5ad"
    kinds = {"code": "category", "text-type": "text", "text-size": "text", "nul": "text", "utf8": "text",
             "missing-mask": "nullable-int", "mask-type": "nullable-int", "mask-shape": "nullable-int"}
    with opening() as root:
        col = _template(root["uns"], kinds.get(problem, "int64"))
        with merge.column_spool(col, beside, budget=4096) as spool:
            mask = None
            values = np.array([1], dtype=np.int64)
            if problem == "dtype":
                values = np.array([1.5])
            elif problem == "shape":
                values = values.reshape(1, 1)
            elif problem == "too-many":
                values = np.arange(4, dtype=np.int64)
            elif problem == "unexpected-mask":
                mask = np.array([False])
            elif problem == "large-block":
                values = np.array(["x" * 2000], dtype="U2000")
            elif problem == "code":
                values = np.array([3])
            elif problem == "text-type":
                values = np.array([None], dtype=object)
            elif problem in ("text-size", "nul", "utf8"):
                values = np.array([{"text-size": "x" * 300, "nul": "a\0b", "utf8": b"\xff"}[problem]], dtype=object)
            elif problem.startswith("mask"):
                mask = np.array([1]) if problem == "mask-type" else np.array([False, True])
            with pytest.raises((ValueError, UnicodeError)):
                spool.add(values, mask)
            with pytest.raises(ValueError, match="closed or failed"):
                spool.add(np.array([], dtype=np.int64))
        assert not list(tmp_path.glob("*.adata-scratch-*"))
        with pytest.raises(ValueError, match="closed or failed"):
            spool.add(np.array([], dtype=np.int64))


@pytest.mark.parametrize("where", ["add", "write", "flush", "interrupt"])
def test_failed_writes_preserve_an_existing_staged_output(tmp_path, monkeypatch, where):
    source_path, output = tmp_path / "source.h5ad", tmp_path / "out.h5ad"
    with open_store(source_path, "w") as source:
        ew.write_dense(source.root, "column", np.array([1, 2, 3], dtype=np.int64))
    with open_store(output, "w") as old:
        old.root.attrs["sentinel"] = "untouched"

    def fail(*args, **kwargs):
        raise KeyboardInterrupt() if where == "interrupt" else OSError("injected failure")

    with pytest.raises((OSError, KeyboardInterrupt)):
        with staged_outputs([output]) as staged, open_store(source_path, "r") as source:
            with _mapping(output, [2, 0, -1, 1], 3) as mapping, merge.column_spool(source.root["column"], output) as spool:
                if where == "add":
                    monkeypatch.setattr(merge.ColumnSpool, "_add", fail)
                _feed(spool, source.root["column"])
                if where in ("write", "interrupt"):
                    monkeypatch.setattr(RowWriter, "write", fail)
                elif where == "flush":
                    monkeypatch.setattr(RowWriter, "flush", fail)
                with open_store(staged[0], "w") as target:
                    spool.write(target.root, "joined", mapping, chunk=1)
    with open_store(output, "r") as old:
        assert old.root.attrs["sentinel"] == "untouched"
    assert not list(tmp_path.glob("*.adata-*"))


@pytest.mark.perf
def test_merge_reads_each_input_once_and_encodes_each_output_unit_once(new_store, tmp_path):
    from tests.perf_counters import count_io

    _, opening = new_store()
    beside = tmp_path / "out.h5ad"
    n = 2048
    with opening() as root:
        col = create_dataset(root["uns"], "column", data=np.arange(n, dtype=np.int32), chunks=(256,))
        spec.set_encoding(col, spec.ARRAY)
        targets = list(range(n - 1, -1, -1))
        with _mapping(beside, targets, n) as mapping, merge.column_spool(col, beside, budget=32768) as spool:
            with count_io() as counts:
                _feed(spool, col, chunk=256)
                result = spool.write(root["uns"], "result", mapping, chunk=3)
            assert counts.read_bytes == n * 4
            assert counts.largest_read <= 256 * 4
            assert counts.written_bytes == n * 4
            assert counts.encoded_bytes == n * 4
            np.testing.assert_array_equal(result[:], targets)


@pytest.mark.perf
def test_shuffled_and_repeated_matches_read_the_spool_only_forward(tmp_path, monkeypatch):
    beside = tmp_path / "out.h5ad"
    rng = np.random.default_rng(11)
    targets = rng.choice(np.array([-1, 2, 7, 19, 63]), size=2048).tolist()
    with h5py.File(tmp_path / "source.h5ad", "w") as root:
        col = ew.write_dense(root, "column", np.arange(64, dtype=np.int64))
        with _mapping(beside, targets, 64) as mapping, merge.column_spool(col, beside, budget=4096) as spool:
            _feed(spool, col, chunk=8)
            original = Path.open
            assert spool.index is None  # a number's place in the spool is its row
            returned = {spool.data: 0}

            class ForwardReader:
                def __init__(self, path, handle):
                    self.path, self.handle = path, handle

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    self.handle.close()

                def seek(self, offset):
                    assert offset >= self.handle.tell()
                    return self.handle.seek(offset)

                def read(self, count):
                    assert count > 0
                    data = self.handle.read(count)
                    returned[self.path] += len(data)
                    return data

            def opened(path, mode="r", *args, **kwargs):
                handle = original(path, mode, *args, **kwargs)
                return ForwardReader(path, handle) if path in returned and mode == "rb" else handle

            monkeypatch.setattr(Path, "open", opened)
            result = spool.write(root, "result", mapping, chunk=3)
            assert returned[spool.data] == 4 * 8
            np.testing.assert_array_equal(result["values"][:], [max(row, 0) for row in targets])


@pytest.mark.perf
def test_merge_memory_is_set_by_the_budget_and_not_the_row_count(tmp_path):
    def measure(n):
        output = tmp_path / f"out{n}.h5ad"
        source_path = tmp_path / f"source{n}.h5ad"
        with open_store(source_path, "w") as source, open_store(output, "w") as out:
            col = create_dataset(source.root, "column", shape=(n,), dtype=np.int64)
            spec.set_encoding(col, spec.ARRAY)
            with keys.sorted_records(((keys.row_key(i), keys.row_key(n - i - 1)) for i in range(n)), output,
                                     budget=32768, fan_in=4) as records:
                mapping = keys.RowMapping(records, keys.MatchCounts(n, n, n, n))
                gc.collect()
                tracemalloc.start()
                try:
                    with merge.column_spool(col, output, budget=32768) as spool:
                        for lo in range(0, n, 32):
                            spool.add(np.arange(lo, min(n, lo + 32), dtype=np.int64))
                        result = spool.write(out.root, "result", mapping, chunk=1000000)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                assert result[0] == n - 1 and result[-1] == 0
        return peak

    small, large = measure(1024), measure(32768)
    assert large < 1_000_000
    assert large < small + 250_000


def test_category_keys_sort_text_as_natural_sorted_does():
    rng = np.random.default_rng(13)
    alphabet = ["a", "A", "b", "0", "1", "2", "9", "é", "é", "-", " ", "٣", "细"]
    values = {"".join(rng.choice(alphabet, size=int(rng.integers(0, 7)))) for _ in range(3000)}
    values |= {"01", "1", "001", "a01", "a1", "a1b", "a1b2", "a10", "a2", "", "Müller", "Muscle"}
    assert sorted(values, key=merge.category_key) == natural_sorted(values)


@pytest.mark.parametrize("targets", [[3, -1, 0, 1, 3, 2, -1], [-1, -1]])
def test_text_with_gaps_is_a_categorical_of_the_values_present(new_store, targets, tmp_path):
    """Text with join gaps was a nullable-string-array, which anndata 0.8 to
    0.10 cannot open at all; concat writes such text as a categorical."""
    _, opening = new_store()
    beside = tmp_path / "out.h5ad"
    words = ["a10", "a2", "", "unused-not-here"]
    with opening() as root:
        col = ew.write_string_array(root["uns"], "column", words)
        col.attrs["note"] = "kept"
        with _mapping(beside, targets, len(words)) as mapping, merge.column_spool(col, beside) as spool:
            _feed(spool, col)
            got = spool.write(root["uns"], "result", mapping, chunk=2)
            assert spec.encoding_type(got) == spec.CATEGORICAL and not bool(got.attrs["ordered"])
            assert got.attrs["note"] == "kept"
            present = natural_sorted({words[t] for t in targets if t >= 0})
            expected = pd.Series(pd.Categorical([words[t] if t >= 0 else None for t in targets], categories=present))
            pd.testing.assert_series_equal(pd.Series(ad.io.read_elem(got)), expected)
            assert got["codes"].dtype == np.int8


def test_nullable_text_with_gaps_stays_nullable_and_keeps_its_na_value(new_store, tmp_path):
    _, opening = new_store()
    beside = tmp_path / "out.h5ad"
    with opening() as root:
        col = ew.write_masked(root["uns"], "column", ["x", "", "z"], [False, True, False],
                              spec.NULLABLE_STRING_ARRAY, na_value="NA")
        with _mapping(beside, [2, -1, 1, 0], 3) as mapping, merge.column_spool(col, beside) as spool:
            _feed(spool, col)
            got = spool.write(root["uns"], "result", mapping)
            assert spec.encoding_type(got) == spec.NULLABLE_STRING_ARRAY
            assert spec.decode_attr(got.attrs["na-value"]) == "NA"
            np.testing.assert_array_equal(got["mask"][:], [False, True, True, False])


@pytest.mark.perf
def test_one_long_value_keeps_the_templates_chunks_within_the_budget(new_store, tmp_path):
    """The column's longest value sized every unit and block: one 1M-char
    value cut a 200,000-row column's chunks to 2 rows, 100,000 Zarr files."""
    _, opening = new_store()
    beside = tmp_path / "out.h5ad"
    budget = 16 << 20
    n, rows_per_chunk = 6000, 1000
    words = np.array([f"v{i}" for i in range(n)], dtype=object)
    words[5] = "x" * 1_000_000
    with opening() as root:
        col = create_dataset(root["uns"], "column", data=words, chunks=(rows_per_chunk,))
        spec.set_encoding(col, spec.STRING_ARRAY)
        with _mapping(beside, list(range(n - 1, -1, -1)), n) as mapping, \
                merge.column_spool(col, beside, budget=budget) as spool:
            for lo in range(0, n, 500):
                spool.add(words[lo:lo + 500])
            gc.collect()
            tracemalloc.start()
            try:
                got = spool.write(root["uns"], "result", mapping)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            assert got.chunks == (rows_per_chunk,)
            text = lambda v: v.decode() if isinstance(v, bytes) else str(v)  # noqa: E731
            assert text(got[n - 6]) == words[5] and text(got[0]) == words[n - 1]
            assert peak < budget


def _float_template(root, layout):
    import numcodecs

    if layout == "hdf5-scaleoffset":
        col = root.create_dataset("column", data=np.array([1.25, 2.5]), scaleoffset=2)
    elif layout == "zarr2-fixedscaleoffset":
        col = root.create_array("column", shape=(2,), dtype="f8", chunks=(2,), filters=[
            numcodecs.FixedScaleOffset(offset=0, scale=100, dtype="f8", astype="i4")])
    elif layout == "zarr2-astype":
        col = root.create_array("column", shape=(2,), dtype="f8", chunks=(2,), filters=[
            numcodecs.AsType(encode_dtype="i4", decode_dtype="f8")])
    elif layout == "zarr2-delta":
        col = root.create_array("column", shape=(2,), dtype="f8", chunks=(2,), filters=[numcodecs.Delta(dtype="f8")])
    else:
        from numcodecs.zarr3 import FixedScaleOffset

        col = root.create_array("column", shape=(2,), dtype="f8", chunks=(2,), filters=[
            FixedScaleOffset(offset=0, scale=100, dtype="<f8", astype="<i4")])
    col[:] = [1.25, 2.5]
    spec.set_encoding(col, spec.ARRAY)
    return col


@pytest.mark.parametrize("layout,fmt", [("hdf5-scaleoffset", None), ("zarr2-fixedscaleoffset", 2),
                                        ("zarr2-astype", 2), ("zarr2-delta", 2), ("zarr3-fixedscaleoffset", 3)])
def test_float_gaps_are_refused_before_the_output_when_its_filters_cannot_hold_nan(tmp_path, layout, fmt):
    """A Zarr FixedScaleOffset template's gaps came back as 0.0: only HDF5's
    scale-offset was refused."""
    source = tmp_path / ("source.h5ad" if fmt is None else "source.zarr")
    beside = tmp_path / ("out.h5ad" if fmt is None else "out.zarr")
    with open_store(source, "w", zarr_format=fmt) as store:
        col = _float_template(store.root, layout)
        with _mapping(beside, [1, -1, 0], 2) as mapping, merge.column_spool(col, beside) as spool:
            spool.add(np.array([1.25, 2.5]))
            with pytest.raises(ValueError, match="cannot hold NaN"):
                spool.check("joined", mapping.counts, backend="hdf5" if fmt is None else "zarr", zarr_format=fmt)
            with _mapping(beside, [1, 0, 0], 2) as full:
                spool.check("joined", full.counts, backend="hdf5" if fmt is None else "zarr", zarr_format=fmt)
    assert not beside.exists()


@pytest.mark.parametrize("target_format", [2, 3])
def test_a_scale_offset_template_writes_nan_gaps_into_zarr(tmp_path, target_format):
    """HDF5 scale-offset does not travel to Zarr, so a Zarr output was
    refused for a filter it would never have had."""
    output = tmp_path / "out.zarr"
    with open_store(tmp_path / "source.h5ad", "w") as source, open_store(output, "w", zarr_format=target_format) as out:
        col = _float_template(source.root, "hdf5-scaleoffset")
        with _mapping(output, [1, -1, 0], 2) as mapping, merge.column_spool(col, output) as spool:
            spool.add(np.array([1.25, 2.5]))
            got = spool.write(out.root, "joined", mapping)
            np.testing.assert_array_equal(got[:], [2.5, np.nan, 1.25])


@pytest.mark.perf
def test_one_mapping_sort_serves_every_column_and_numbers_keep_one_scratch_file(new_store, tmp_path, monkeypatch):
    """Each column validated and sorted the shared mapping again, and kept
    a 17-byte index row for every number whose place is its row."""
    _, opening = new_store()
    beside = tmp_path / "out.h5ad"
    sorts, validations = [], []
    real_sort, real_validate = merge.sorted_records, merge.validate_mapping

    def counted_sort(records, *args, **kwargs):
        sorts.append(1)
        return real_sort(records, *args, **kwargs)

    def counted_validate(mapping):
        validations.append(1)
        return real_validate(mapping)

    n, columns = 500, 4
    targets = [(i * 7) % n if i % 5 else -1 for i in range(n)]
    with opening() as root, _mapping(beside, targets, n) as mapping, ExitStack() as stack:
        templates = [ew.write_dense(root["uns"], f"c{i}", np.arange(n, dtype=np.int64) * (i + 1)) for i in range(columns)]
        spools = [stack.enter_context(merge.column_spool(col, beside)) for col in templates]
        for col, spool in zip(templates, spools):
            _feed(spool, col, chunk=100)
            assert spool.index is None and spool.data.stat().st_size == n * 8
        monkeypatch.setattr(merge, "sorted_records", counted_sort)
        monkeypatch.setattr(merge, "validate_mapping", counted_validate)
        with merge.join_order(mapping, beside) as order:
            for i, spool in enumerate(spools):
                got = spool.write(root["uns"], f"j{i}", order)
                expected = [t * (i + 1) if t >= 0 else 0 for t in targets]
                np.testing.assert_array_equal(got["values"][:], expected)
                np.testing.assert_array_equal(got["mask"][:], [t < 0 for t in targets])
    assert len(validations) == 1
    assert len(sorts) == 1 + columns  # the mapping once, then each column's values


@pytest.mark.parametrize("fmt", [None, 3])
def test_a_mask_added_to_a_plain_column_takes_the_values_layout(tmp_path, fmt):
    """The mask was contiguous and uncompressed beside gzip'd values."""
    output = tmp_path / ("out.h5ad" if fmt is None else "out.zarr")
    source = tmp_path / ("source.h5ad" if fmt is None else "source.zarr")
    n = 4000
    with open_store(source, "w", zarr_format=fmt) as src, open_store(output, "w", zarr_format=fmt) as out:
        if fmt is None:
            col = src.root.create_dataset("column", data=np.arange(n), chunks=(500,), compression="gzip",
                                          compression_opts=9, shuffle=True)
        else:
            col = src.root.create_array("column", shape=(n,), dtype="i8", chunks=(250,), shards=(1000,))
            col[:] = np.arange(n)
        spec.set_encoding(col, spec.ARRAY)
        with _mapping(output, [-1] + list(range(1, n)), n) as mapping, merge.column_spool(col, output) as spool:
            _feed(spool, col, chunk=1000)
            got = spool.write(out.root, "joined", mapping)
        values, mask = got["values"], got["mask"]
        assert mask.chunks == values.chunks == col.chunks
        if fmt is None:
            assert (mask.compression, mask.compression_opts, mask.shuffle) == ("gzip", 9, True)
        else:
            assert mask.shards == values.shards == (1000,)
            assert [type(c).__name__ for c in mask.compressors] == [type(c).__name__ for c in values.compressors]
        np.testing.assert_array_equal(mask[:], [True] + [False] * (n - 1))


@pytest.mark.parametrize("name", ["CD4/CD8", "", ".", "..", "_index", "zarr.json"])
def test_names_no_column_can_have_are_refused_before_anything_is_written(new_store, tmp_path, name):
    """'CD4/CD8' made a group CD4 holding a column CD8."""
    _, opening = new_store()
    beside = tmp_path / "out.h5ad"
    with opening() as root:
        col = _template(root["uns"], "int64")
        with _mapping(beside, [2, 0], 3) as mapping, merge.column_spool(col, beside) as spool:
            _feed(spool, col)
            with pytest.raises(ValueError, match="Cannot name a merged column"):
                spool.check(name, mapping.counts, backend="hdf5")
            members = set(root["uns"].keys())
            with pytest.raises(ValueError, match="Cannot name a merged column"):
                spool.write(root["uns"], name, mapping)
            assert set(root["uns"].keys()) == members
