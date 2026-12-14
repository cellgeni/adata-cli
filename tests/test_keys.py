"""External key order, joins and uniqueness against pandas/anndata."""

import io
import itertools
import math
import tracemalloc
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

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


def test_composite_keys_take_utf8_bytes_as_the_same_text_and_refuse_other_types():
    """h5py returns text as bytes where Zarr returns str. composite_key took
    only str: bytes raised AttributeError, and a caller's str(b'x') made a
    key that silently matched nothing."""
    assert keys.composite_key([b"AAAC-1", "s1"]) == keys.composite_key(["AAAC-1", np.str_("s1")])
    assert keys.composite_key([np.bytes_("é".encode())]) == keys.composite_key(["é"])
    with pytest.raises(ValueError, match="not valid UTF-8"):
        keys.composite_key([b"\xff"])
    with pytest.raises(ValueError, match="UTF-8"):
        keys.composite_key(["\ud800"])
    for field in (7, 7.0, np.int64(7), bytearray(b"x")):
        with pytest.raises(TypeError, match="must be text"):
            keys.composite_key([field])


@pytest.mark.parametrize("fields", [("",), ("a|b", "c"), ("a", "b|c"), ("\x00", "é", "细胞", "")])
def test_decoded_keys_give_back_their_fields(fields):
    assert keys.decode_key(keys.composite_key(fields)) == fields


@pytest.mark.parametrize("key", [b"", b"raw name", keys.composite_key(["a"]) + b"x",
                                 keys.composite_key(["a"])[:-1], keys.row_key(0)])
def test_keys_that_are_not_composite_are_not_decoded(key):
    with pytest.raises(ValueError, match="Not a composite key"):
        keys.decode_key(key)


def test_duplicate_table_keys_name_their_fields_and_data_rows(tmp_path):
    """The message showed the encoded key, length prefixes and all:
    b'\\x00\\x00...\\x06AAAC-1...'."""
    table = [["AAAC-1", "s1"], ["B", "x"], ["AAAC-1", "s1"]]
    with ExitStack() as stack:
        left = stack.enter_context(keys.sorted_records([], tmp_path / "out.h5ad"))
        right = stack.enter_context(keys.sorted_records(
            ((keys.composite_key(k), keys.row_key(i)) for i, k in enumerate(table)), tmp_path / "out.h5ad"))
        with pytest.raises(keys.DuplicateKey) as caught:
            with keys.left_mapping(left, right, tmp_path / "out.h5ad", source_rows=0):
                pass
    assert caught.value.fields == ("AAAC-1", "s1")
    assert str(caught.value) == "Duplicate table key ('AAAC-1', 's1') at data rows 1 and 3."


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


def test_a_name_with_no_room_for_a_suffix_is_refused_before_renaming(tmp_path, monkeypatch):
    """A name near the record allowance used to fail part way through the
    renaming sort, once '-1' had pushed its record over the allowance."""
    budget, fan_in = 4096, 2
    longest = keys.record_limit(budget, fan_in) - 8
    names = [b"x" * longest, b"x" * longest]
    with keys.sorted_records(((v, keys.row_key(i)) for i, v in enumerate(names)), tmp_path / "out.h5ad",
                             budget=budget, fan_in=fan_in) as records:
        monkeypatch.setattr(keys, "sorted_records", lambda *a, **k: pytest.fail("renaming started"))
        with pytest.raises(ValueError, match="no room for a '-N' suffix"):
            with keys.unique_names(records, tmp_path / "out.h5ad", budget=budget, fan_in=fan_in):
                pass
    assert not list(tmp_path.iterdir())


def test_the_longest_name_with_room_for_a_suffix_is_renamed(tmp_path):
    budget, fan_in = 4096, 2
    longest = keys.record_limit(budget, fan_in) - 8 - keys._SUFFIX_BYTES
    names = [b"x" * longest] * 3
    with keys.sorted_records(((v, keys.row_key(i)) for i, v in enumerate(names)), tmp_path / "out.h5ad",
                             budget=budget, fan_in=fan_in) as records:
        assert records.largest_key == longest
        with keys.unique_names(records, tmp_path / "out.h5ad", budget=budget, fan_in=fan_in) as renamed:
            assert [v for _, v in _read(renamed)] == [names[0], names[0] + b"-1", names[0] + b"-2"]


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
    """Each size is sorted twice and the smaller peak kept, as the memory
    grid's guards are. CPython rebuilds its table of interned strings when
    they pass a size (3,844,800 bytes at 2**18 slots; see
    `perf_counters.count_allocations`), and where that lands depends on
    every test before. Once 0.17.15's tests ran earlier, it landed in the
    32,000-row sort on the floors job's py3.12 leg: a peak of 3,970,259
    bytes where the 1,000-row sort took 126,025. It happens once, so one of
    the two runs misses it; a sort whose memory grows shows in both."""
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

        runs = []
        for attempt in range(2):
            tracemalloc.start()
            try:
                output = tmp_path / f"out{n}-{attempt}.h5ad"
                with keys.sorted_records(values(), output, budget=32768, fan_in=4) as records:
                    with records.read() as stream:
                        assert sum(1 for _ in stream) == n
                    runs.append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
        peaks.append(min(runs))
    assert max(peaks) < 1 << 20
    assert peaks[1] - peaks[0] < 256 << 10
    assert peak_files <= 4


@pytest.mark.perf
def test_name_lookups_read_only_the_bytes_they_compare(tmp_path, monkeypatch):
    """Lookups seeked through buffered handles, and Python's default buffer
    is the file system's block size (1-16 MiB on Lustre and GPFS): each
    step of each binary search read a whole buffer again. 2M names took 15
    minutes with 4 MiB buffers, 86 s with 4 KiB ones."""
    block = 1 << 20  # st_blksize on a Lustre file with 1 MiB stripes
    real = Path.open
    read = Counter()

    class Counted(io.FileIO):
        def readinto(self, buffer):
            n = super().readinto(buffer)
            read[self.name] += n or 0
            return n

        def read(self, size=-1):
            data = super().read(size)
            read[self.name] += len(data)
            return data

    def opened(path, mode="r", buffering=-1, *args, **kwargs):
        if ".adata-scratch-" not in path.name or mode != "rb":
            return real(path, mode, buffering, *args, **kwargs)
        raw = Counted(str(path), "rb")
        return raw if buffering == 0 else io.BufferedReader(raw, buffering if buffering > 0 else block)

    n = 40000
    names = [f"gene{i % (n // 2):08d}".encode() for i in range(n)]  # every name twice
    monkeypatch.setattr(Path, "open", opened)
    with keys.sorted_records(((v, keys.row_key(i)) for i, v in enumerate(names)), tmp_path / "out.h5ad") as records:
        with keys.unique_names(records, tmp_path / "out.h5ad") as renamed:
            assert renamed.count == n
            looked_up = read[str(records.path)] + read[str(records._offsets)]
        offsets = records._offsets.stat().st_size
        # Two sequential passes over the names (renaming and the offsets
        # index), one over the index, and per renamed row one binary search
        # of a probe each: an offset, a record header and its key.
        probes = (n // 2) * (math.ceil(math.log2(n)) + 1)
        bound = 2 * records.size + offsets + probes * (8 + 16 + len(names[0]) + 8) + 4 * keys.FILE_BUFFER
        assert offsets > block // 4  # the index is larger than a handful of buffers
        assert looked_up <= bound
