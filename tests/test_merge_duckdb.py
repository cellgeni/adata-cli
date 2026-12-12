"""Optional Job T competitor against the same pandas/anndata merge oracles.

Run with DuckDB 1.5.3 in the probe environment. It is deliberately absent
from the package and development dependency lists.
"""

from contextlib import ExitStack
from threading import get_ident

import numpy as np
import pytest

duckdb = pytest.importorskip("duckdb", reason="benchmark-only DuckDB competitor")
pa = pytest.importorskip("pyarrow")

from adata.commands import merge as command
from adata.core.keys import DuplicateKey, composite_key, left_mapping, row_key, sorted_records
from adata.util import workers
from adata.util.staging import Terminated, staged_outputs
from benchmarks.lustre import merge_duckdb as probe
from tests import test_merge_dataframe as oracle


@pytest.fixture
def duck_backend():
    with probe.install_backend(memory_mib=64, spill_mib=256) as value:
        yield value
    assert value.root is None and value.connection is None


@pytest.mark.parametrize("frame", ["obs", "var", "raw/var", "obsm/table", "varm/table", "raw/varm/table", "uns/table"])
def test_duckdb_merges_pass_the_existing_pandas_and_anndata_oracles(new_store, tmp_path, duck_backend, frame):
    oracle.test_left_merges_match_pandas_and_preserve_every_matrix(new_store, tmp_path, frame)


def test_duckdb_keys_keep_lexemes_and_composite_boundaries(new_store, tmp_path, duck_backend):
    oracle.test_composite_keys_keep_lexemes_and_do_not_confuse_field_boundaries(new_store, tmp_path)


@pytest.mark.parametrize("kind", ["float", "categorical", "nullable", "empty"])
def test_duckdb_keys_keep_source_precision_and_missing_distinct_from_empty(new_store, tmp_path, duck_backend, kind):
    oracle.test_source_keys_keep_precision_and_missing_separate_from_empty(new_store, tmp_path, kind)


@pytest.mark.parametrize("mode", ["suffix", "replace"])
def test_duckdb_merges_preserve_the_clash_contract(new_store, tmp_path, duck_backend, mode):
    oracle.test_clashes_have_explicit_column_order_and_missing_value_rules(new_store, tmp_path, mode)


@pytest.mark.parametrize("flags", [[], ["--no-auto-categorical"], ["--categorical", "cluster"]])
def test_duckdb_merges_preserve_the_csv_typing_contract(new_store, tmp_path, duck_backend, flags):
    oracle.test_merge_uses_the_existing_csv_typing_options(new_store, tmp_path, flags)


@pytest.mark.parametrize("body", ["id,value\nnone,1\n", "id,value\n"])
def test_duckdb_merges_keep_zero_match_and_empty_table_semantics(new_store, tmp_path, duck_backend, body):
    oracle.test_zero_match_left_joins_keep_the_source_and_report_missing_values(new_store, tmp_path, body)


@pytest.mark.parametrize("key", ["a", "unused", ""])
def test_duckdb_refuses_duplicate_keys_including_unused_rows(new_store, tmp_path, monkeypatch, duck_backend, key):
    oracle.test_duplicate_table_keys_are_refused_even_if_unused(new_store, tmp_path, monkeypatch, key)


@pytest.mark.parametrize("where", ["write", "close", "scratch-close", "interrupt"])
def test_duckdb_failures_preserve_the_output_and_remove_all_scratch(new_store, tmp_path, monkeypatch, duck_backend, where):
    oracle.test_a_failed_merge_never_replaces_an_existing_output(new_store, tmp_path, monkeypatch, where)


def test_duckdb_keeps_the_table_identity_check(new_store, tmp_path, monkeypatch, duck_backend):
    oracle.test_table_changes_between_passes_keep_an_existing_output(new_store, tmp_path, monkeypatch)


def test_duckdb_output_aliases_are_refused_before_any_source_open(new_store, tmp_path, monkeypatch, duck_backend):
    oracle.test_an_output_alias_is_refused_before_opening_the_source(new_store, tmp_path, monkeypatch)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("source_rows,table_rows", [(0, 0), (0, 19), (23, 0), (1007, 419)])
def test_sql_and_native_maps_match_in_source_order(tmp_path, threads, source_rows, table_rows):
    rng = np.random.default_rng(42)
    order = rng.permutation(table_rows)
    right = [(composite_key([str(int(key))]), row_key(row)) for row, key in enumerate(order)]
    left = [(composite_key([str(int(key))]), row_key(row))
            for row, key in enumerate(rng.integers(0, max(1, table_rows * 2), source_rows)) if row % 7]
    target = tmp_path / "result.h5ad"
    expected = np.full(source_rows, -1, dtype=np.int64)
    lookup = {key: int.from_bytes(row, "big") for key, row in right}
    for key, row in left:
        expected[int.from_bytes(row, "big")] = lookup.get(key, -1)
    for sql in (False, True):
        with ExitStack() as stack:
            stack.enter_context(workers.configure(threads))
            (temp,) = stack.enter_context(staged_outputs([target]))
            temp.write_bytes(b"mapping fixture")
            duck_backend = probe.Backend(64, 256)
            sort, join = (duck_backend.load, duck_backend.mapping) if sql else (sorted_records, left_mapping)
            r = stack.enter_context(sort(iter(right), target, budget=1 << 20))
            l = stack.enter_context(sort(iter(left), target, budget=1 << 20))
            if sql:
                assert duck_backend.connection.execute("SELECT current_setting('threads')").fetchone()[0] == workers.count()
            mapping = stack.enter_context(join(l, r, target, source_rows=source_rows, budget=1 << 20))
            actual = np.concatenate([block for _, block in mapping.blocks(11)]) if source_rows else np.array([], dtype=np.int64)
            np.testing.assert_array_equal(actual, expected)
            assert mapping.counts.matched == int(np.count_nonzero(expected >= 0))
            assert mapping.counts.unused == table_rows - len(set(expected) - {-1})
            with mapping.records.read() as first, mapping.records.read() as second:
                assert list(first) == list(second)
            if sql:
                assert duck_backend.connection is None
                assert duck_backend.root.name.startswith("result.h5ad.adata-scratch-")
        assert not list(tmp_path.glob("*.adata-*"))


def test_duplicate_diagnostics_choose_the_same_key_and_rows(tmp_path):
    right = [(b"z", row_key(0)), (b"a", row_key(3)), (b"z", row_key(1)),
             (b"a", row_key(2)), (b"a", row_key(4))]
    for sort, join in ((sorted_records, left_mapping), (probe.Backend(64, 256).load, None)):
        if join is None:
            join = sort.__self__.mapping
        with ExitStack() as stack:
            r = stack.enter_context(sort(iter(right), tmp_path / "out.h5ad", budget=1 << 20))
            l = stack.enter_context(sort(iter([]), tmp_path / "out.h5ad", budget=1 << 20))
            with pytest.raises(DuplicateKey) as caught:
                stack.enter_context(join(l, r, tmp_path / "out.h5ad", source_rows=0, budget=1 << 20))
            assert (caught.value.key, caught.value.first_row, caught.value.second_row) == (b"a", 2, 3)
    assert not list(tmp_path.glob("*.adata-*"))


@pytest.mark.parametrize("failure", [KeyboardInterrupt, Terminated, BrokenPipeError])
def test_a_failed_sql_load_closes_the_database_and_restores_command_hooks(tmp_path, failure):
    before = command.sorted_records, command.left_mapping

    def records():
        yield b"first", row_key(0)
        raise failure()

    with pytest.raises(failure):
        with probe.install_backend(memory_mib=64) as duck_backend:
            with duck_backend.load(records(), tmp_path / "out.h5ad", budget=8192):
                pytest.fail("the failed Arrow input must not reach a writer")
    assert (command.sorted_records, command.left_mapping) == before
    assert duck_backend.root is None and duck_backend.connection is None
    assert not list(tmp_path.glob("*.adata-*"))


@pytest.mark.perf
def test_arrow_key_batches_are_byte_bounded_before_the_whole_input_is_consumed():
    consumed = 0

    def records():
        nonlocal consumed
        for row in range(50000):
            consumed += 1
            yield (str(row) + "x" * (row % 80)).encode(), row_key(row)

    schema = pa.schema([("k", pa.binary()), ("r", pa.uint64())])
    table = probe.KeyTable("fixture")
    stream = probe.key_batches(records(), table, schema, budget=8192, fan_in=16)
    first = next(stream)
    assert consumed < 40 and first.nbytes < 8192
    rows = len(first)
    for batch in stream:
        assert batch.nbytes < 8192 and len(batch) < 40
        rows += len(batch)
    assert rows == table.count == 50000


def test_oversized_keys_are_refused_before_arrow_copies_them():
    schema = pa.schema([("k", pa.binary()), ("r", pa.uint64())])
    with pytest.raises(ValueError, match="ordinary sort allowance"):
        list(probe.key_batches([(b"x" * 512, row_key(0))], probe.KeyTable("fixture"), schema,
                               budget=8192, fan_in=16))


def test_sql_workers_do_not_pull_source_reads_off_the_caller(tmp_path, monkeypatch):
    """An Arrow reader callback used to run the source generator on a SQL worker."""
    monkeypatch.setattr(probe, "BATCH_BYTES", 4096)
    caller = get_ident()
    seen = []

    def records():
        for row in range(400):
            assert get_ident() == caller
            seen.append(row)
            yield str(row).encode(), row_key(row)

    with workers.configure(4), probe.Backend(64, 256).load(records(), tmp_path / "out.h5ad", budget=8192) as table:
        assert table.count == len(seen) == 400
    assert not list(tmp_path.glob("*.adata-*"))


def test_mapping_scratch_cannot_be_silently_truncated(tmp_path):
    path = tmp_path / "rows.bin"
    path.write_bytes(probe.PAIR.pack(0, 4))
    records = probe.MappingRecords(path, 1)
    path.write_bytes(b"")
    with records.read() as stream, pytest.raises(ValueError, match="changed"):
        list(stream)
