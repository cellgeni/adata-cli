"""External key order, joins and uniqueness against pandas/anndata."""

import itertools
import tracemalloc
from contextlib import ExitStack

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from adata.core import keys


def _records(values):
    return ((value.encode("utf-8"), keys.row_key(row)) for row, value in enumerate(values))


def _read(records):
    with records.read() as stream:
        return list(stream)


def test_scanner_callbacks_spool_keys_for_one_later_sort(tmp_path):
    beside = tmp_path / "out.h5ad"
    values = [(str(i % 13).encode(), keys.row_key(i)) for i in range(400)]
    with keys.record_spool(beside, budget=4096, fan_in=2) as spool:
        for key, value in values:
            spool.append(key, value)
        assert spool.count == 400
        with keys.sorted_records(spool.read(), beside, budget=4096, fan_in=2) as sorted_keys:
            assert _read(sorted_keys) == sorted(values)
        assert list(spool.read()) == values
        with pytest.raises(ValueError, match="cannot be extended"):
            spool.append(b"late", b"")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("problem", ["type", "size", "interrupt"])
def test_a_failed_key_callback_cleans_its_spool(tmp_path, problem):
    with pytest.raises((TypeError, ValueError, KeyboardInterrupt)):
        with keys.record_spool(tmp_path / "out.h5ad", budget=4096, fan_in=2) as spool:
            if problem == "interrupt":
                raise KeyboardInterrupt
            spool.append("text" if problem == "type" else b"x" * 4096, b"")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("n", [0, 1, 25, 3000])
def test_sorted_runs_match_python_order_and_clean_up(tmp_path, n):
    values = [(f"name{(i * 17) % 31}".encode(), keys.row_key(i)) for i in range(n)]
    with keys.sorted_records(iter(values), tmp_path / "out.h5ad", budget=4096, fan_in=2) as sorted_rows:
        assert _read(sorted_rows) == sorted(values)
        assert sorted_rows.count == n
        with sorted_rows.search() as contains:
            for value in [b"", b"name0", b"name30", b"missing", b"zzzz"]:
                assert contains(value) == any(k == value for k, _ in values)
    assert not list(tmp_path.iterdir())


def test_composite_keys_cannot_confuse_field_boundaries_or_missing_values():
    pairs = list(itertools.product(["", "a", "b", "a\x1fb", "\x00", "é", "e\u0301", "007", "7", "NA"], repeat=2))
    encoded = [keys.composite_key(pair) for pair in pairs]
    assert len(encoded) == len(set(encoded))
    assert keys.composite_key([None, "a"]) is None
    assert keys.composite_key(["", "a"]) is not None
    assert keys.composite_key(["a"]) != keys.composite_key(["a", ""])
    with pytest.raises(ValueError, match="at least one"):
        keys.composite_key([])


def test_duplicate_diagnostics_choose_the_first_repeated_source_row(tmp_path):
    names = ["z", "z", "a", "a", "a", "z", "other"]
    with keys.sorted_records(_records(names), tmp_path / "out.h5ad") as records:
        result = keys.duplicates(records)
        assert (result.rows, result.first_row, result.first_key) == (4, 1, b"z")


@pytest.mark.parametrize("names", [
    [], ["a"], ["a", "b", "c"], ["a", "a", "a-1", "a", "a-3", "a"],
    ["", "", "-1", "", "a-1", "a-1", "a-1-1"],
    ["细胞", "细胞", "细胞-1", "é", "e\u0301", "é"],
])
def test_unique_names_match_anndata_in_original_order(tmp_path, names):
    expected = ad.utils.make_index_unique(pd.Index(names)).tolist()
    with keys.sorted_records(_records(names), tmp_path / "out.h5ad", budget=4096, fan_in=2) as records:
        with keys.unique_names(records, tmp_path / "out.h5ad", budget=4096, fan_in=2) as renamed:
            got = _read(renamed)
            assert [keys.row_number(row) for row, _ in got] == list(range(len(names)))
            assert [value.decode() for _, value in got] == expected
    assert not list(tmp_path.iterdir())


def test_many_presuffixed_names_match_anndatas_collision_algorithm(tmp_path):
    rng = np.random.default_rng(7)
    choices = ["a", "a-1", "a-2", "a-1-1", "a-1-2", "b", "b-1", "b-2", ""]
    names = rng.choice(choices, size=4000).tolist()
    expected = ad.utils.make_index_unique(pd.Index(names)).tolist()
    with keys.sorted_records(_records(names), tmp_path / "out.h5ad", budget=16384, fan_in=4) as records:
        with keys.unique_names(records, tmp_path / "out.h5ad", budget=16384, fan_in=4) as renamed:
            assert [value.decode() for _, value in _read(renamed)] == expected


@pytest.mark.parametrize("left,right", [
    (["b", "a", "b", "no"], ["unused", "b", "a"]),
    (["none", "other"], ["a", "b"]),
    ([], ["a", "b"]), (["a", "a"], []),
    ([None, "", "007", "7", "NA", None], ["", "7", "007", "NA"]),
])
def test_left_matching_agrees_with_pandas_many_to_one_join(tmp_path, left, right):
    source = pd.DataFrame({"key": left, "source_row": range(len(left))})
    table = pd.DataFrame({"key": right, "table_row": range(len(right))})
    expected = source.merge(table, how="left", on="key", sort=False, validate="many_to_one")
    expected = expected.sort_values("source_row")["table_row"].fillna(-1).astype("int64").to_numpy()
    with ExitStack() as stack:
        source_keys = stack.enter_context(keys.sorted_records(
            ((keys.composite_key([value]), keys.row_key(row)) for row, value in enumerate(left) if value is not None),
            tmp_path / "out.h5ad", budget=4096, fan_in=2,
        ))
        table_keys = stack.enter_context(keys.sorted_records(
            ((keys.composite_key([value]), keys.row_key(row)) for row, value in enumerate(right)),
            tmp_path / "out.h5ad", budget=4096, fan_in=2,
        ))
        mapping = stack.enter_context(keys.left_mapping(source_keys, table_keys, tmp_path / "out.h5ad",
                                                         source_rows=len(left), budget=4096, fan_in=2))
        chunks = list(mapping.blocks(rows=2))
        got = np.concatenate([values for _, values in chunks]) if chunks else np.array([], dtype="int64")
        np.testing.assert_array_equal(got, expected)
        assert mapping.counts.matched == int((expected >= 0).sum())
        assert mapping.counts.unmatched == int((expected < 0).sum())
        assert mapping.counts.unused == len(right) - len(set(expected[expected >= 0]))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("left,right", [
    (["a"], ["a", "a"]), (["a"], ["a", "z", "z"]),
    (["z"], ["a", "a", "z"]), ([], ["z", "z"]),
])
def test_duplicate_table_keys_refuse_before_yielding_even_when_unused(tmp_path, left, right):
    with ExitStack() as stack:
        a = stack.enter_context(keys.sorted_records(_records(left), tmp_path / "out.h5ad"))
        b = stack.enter_context(keys.sorted_records(_records(right), tmp_path / "out.h5ad"))
        with pytest.raises(keys.DuplicateKey):
            with keys.left_mapping(a, b, tmp_path / "out.h5ad", source_rows=len(left)):
                pytest.fail("a mapping was yielded before checking every table key")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt, SystemExit])
def test_producer_failure_removes_every_sort_pass(tmp_path, error):
    def broken():
        yield from ((b"key", keys.row_key(i)) for i in range(500))
        raise error("stopped")

    with pytest.raises(error):
        with keys.sorted_records(broken(), tmp_path / "out.h5ad", budget=4096, fan_in=2):
            pytest.fail("broken producer completed")
    assert not list(tmp_path.iterdir())


def test_merge_failure_removes_old_and_new_runs(tmp_path, monkeypatch):
    real = keys._put
    calls = 0

    def fail(handle, record):
        nonlocal calls
        calls += 1
        if calls == 101:
            raise OSError("disk full")
        real(handle, record)

    monkeypatch.setattr(keys, "_put", fail)
    with pytest.raises(OSError, match="disk full"):
        with keys.sorted_records(((b"k", keys.row_key(i)) for i in range(100)),
                                 tmp_path / "out.h5ad", budget=4096, fan_in=2):
            pass
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("record,error", [(("a", b""), TypeError), ((b"a", ""), TypeError),
                                         ((b"x" * 1000, b""), ValueError)])
def test_invalid_or_oversized_records_are_refused_without_scratch_leftovers(tmp_path, record, error):
    with pytest.raises(error):
        with keys.sorted_records([record], tmp_path / "out.h5ad", budget=4096, fan_in=2):
            pass
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("budget,fan_in", [(1, 2), (4096, 1), (4096, 65), (4096, 16)])
def test_invalid_sort_allowances_are_refused(tmp_path, budget, fan_in):
    with pytest.raises(ValueError):
        with keys.sorted_records([], tmp_path / "out.h5ad", budget=budget, fan_in=fan_in):
            pass
    assert not list(tmp_path.iterdir())


@pytest.mark.perf
def test_more_rows_and_runs_do_not_grow_sort_memory_or_scratch_file_count(tmp_path, monkeypatch):
    real = keys._Scratch.new
    peak_files = 0

    def opened(self):
        nonlocal peak_files
        path = real(self)
        peak_files = max(peak_files, len(self.paths))
        return path

    monkeypatch.setattr(keys._Scratch, "new", opened)
    peaks = []
    for n in (1000, 32000):
        def values():
            for i in range(n):
                yield f"{n-i:010d}".encode() + b"x" * 70, keys.row_key(i)

        tracemalloc.start()
        try:
            with keys.sorted_records(values(), tmp_path / "out.h5ad", budget=32768, fan_in=4) as records:
                with records.read() as stream:
                    assert sum(1 for _ in stream) == n
                peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    assert max(peaks) < 1 << 20
    assert peaks[1] - peaks[0] < 256 << 10
    assert peak_files <= 4
