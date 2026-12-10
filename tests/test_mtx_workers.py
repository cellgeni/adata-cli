"""Threaded MTX against serial text, scipy and deterministic memory guards."""

from contextlib import closing
import gc
import gzip
import io
import threading
import tracemalloc
import zlib

import anndata as ad
import numpy as np
import pytest
from scipy import sparse
from scipy.io import mmread
from typer.testing import CliRunner

from adata.cli import app
from adata.formats import mtx, textio
from adata.util import workers

runner = CliRunner()


@pytest.fixture(autouse=True)
def small_tasks(monkeypatch):
    monkeypatch.setattr(workers, "available_cpus", lambda: 16)
    monkeypatch.setattr(mtx, "FORMAT_TASK_ENTRIES", 7)
    monkeypatch.setattr(mtx, "PARSE_TASK_BYTES", 32)
    monkeypatch.delenv("ADATA_THREADS", raising=False)


def _write(path, values, threads, *, gzipped=False, pattern=False, limit=None):
    rows = np.arange(values.size, dtype=np.int64) % 3
    cols = np.arange(values.size, dtype=np.int64) // 3
    with workers.configure(threads) as run, textio.create_binary(path, gzipped=gzipped, members=threads > 1) as fh:
        count = values.size if limit is None else min(limit, values.size)
        mtx.write_header(fh, field="pattern" if pattern else mtx.mtx_field(values.dtype),
                         n_rows=3, n_cols=(values.size + 2) // 3, nnz=count)
        got = mtx.write_entries(fh, iter([(rows, cols, values)]), pattern=pattern, limit=limit)
        assert got == count
        assert run.reserved == 0
    return gzip.decompress(path.read_bytes()) if gzipped else path.read_bytes()


@pytest.mark.parametrize("values", [
    np.array([0, -1, 2**53 + 1, -(2**63), 2**63 - 1] * 5, dtype=np.int64),
    np.array([0, 1, 2**63, 2**64 - 1] * 7, dtype=np.uint64),
    np.array([True, False] * 13),
    np.array([1e10] * 9 + [0.1, np.nan, np.inf, -np.inf, -0.0] * 3, dtype=np.float32),
    np.array([1e20] * 9 + [0.1, np.nan, np.inf, -np.inf, -0.0] * 3, dtype=np.float64),
    np.array([0, 10000000000, -42] * 9, dtype=np.float64),
], ids=["int64", "uint64", "bool", "float32", "float64", "whole-floats"])
@pytest.mark.parametrize("gzipped", [False, True])
@pytest.mark.parametrize("limit", [None, 0, 10])
def test_parallel_exports_keep_the_exact_serial_text(tmp_path, values, gzipped, limit):
    reference = _write(tmp_path / "serial", values, 1, gzipped=gzipped, limit=limit)
    got = _write(tmp_path / "parallel", values, 4, gzipped=gzipped, limit=limit)
    assert got == reference
    if values.dtype != np.uint64:
        np.testing.assert_array_equal(mmread(io.BytesIO(got)).toarray(), mmread(io.BytesIO(reference)).toarray())
    else:
        count = len(values) if limit is None else min(limit, len(values))
        lines = got.splitlines()[2:]
        assert [int(line.split()[2]) for line in lines] == values[:count].tolist()


def test_pattern_members_have_deterministic_headers_and_read_as_one_stream(tmp_path):
    path = tmp_path / "counts.mtx.gz"
    expected = _write(path, np.ones(25), 4, gzipped=True, pattern=True)
    first = path.read_bytes()
    _write(path, np.ones(25), 4, gzipped=True, pattern=True)
    assert path.read_bytes() == first
    pending, parts = first, []
    while pending:
        assert pending[:10] == b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff"
        reader = zlib.decompressobj(31)
        parts.append(reader.decompress(pending))
        assert reader.eof
        pending = reader.unused_data
    assert len(parts) == 5  # header and four ordered entry members
    assert b"".join(parts) == expected
    with gzip.open(path, "rb") as fh:
        assert fh.read() == expected
    assert mmread(path).nnz == 25


@pytest.mark.parametrize("level", [1, 4, 9])
def test_an_empty_member_stream_is_a_complete_gzip_file(tmp_path, level):
    path = tmp_path / "empty.gz"
    with textio.create_binary(path, gzipped=True, level=level, members=True):
        pass
    assert gzip.decompress(path.read_bytes()) == b""


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("field", ["integer", "real", "pattern"])
@pytest.mark.parametrize("gzipped", [False, True])
def test_parallel_parsing_matches_scipy_across_task_and_input_blocks(tmp_path, threads, field, gzipped):
    path = tmp_path / "counts.mtx"
    lines = [f"%%MatrixMarket matrix coordinate {field} general", "% comment", "", "4 3 37"]
    for i in range(37):
        value = "" if field == "pattern" else f" {i + (0.25 if field == 'real' else 1)}"
        lines.append(f"{i % 4 + 1} {(i * 2) % 3 + 1}{value}")
        if i % 3 == 0:
            lines.append("")
    text = "\r\n".join(lines).rstrip().encode()
    path.write_bytes(gzip.compress(text) if gzipped else text)
    with workers.configure(threads) as run:
        pieces = list(mtx.iter_entries(mtx.read_header(path), block_bytes=73))
        assert run.reserved == 0
    rows, cols, values = (np.concatenate(parts) for parts in zip(*pieces))
    got = sparse.coo_matrix((values, (rows, cols)), shape=(4, 3)).toarray()
    np.testing.assert_array_equal(got, mmread(io.BytesIO(text)).toarray())


@pytest.mark.parametrize("bad", ["1 1", "1 1 x", "1 1 9223372036854775808", "5 1 2", "1 0 2", "1.5 1 2"])
def test_the_same_first_error_reaches_one_and_four_workers(tmp_path, bad):
    path = tmp_path / "bad.mtx"
    path.write_text("%%MatrixMarket matrix coordinate integer general\n4 3 4\n1 1 1\n" + bad + "\n1 2\n1 1 7 8\n")
    errors = []
    for threads in (1, 4):
        with workers.configure(threads) as run, pytest.raises(ValueError) as error:
            list(mtx.iter_entries(mtx.read_header(path)))
        errors.append(str(error.value))
        assert run.reserved == 0
    assert errors[0] == errors[1]


def test_a_later_faster_parse_error_cannot_hide_an_earlier_error(tmp_path, monkeypatch):
    path = tmp_path / "bad.mtx"
    path.write_text("%%MatrixMarket matrix coordinate integer general\n2 2 4\n1 1 1\n1 1\n2 2 2\n2 2 2 2\n")
    monkeypatch.setattr(mtx, "PARSE_TASK_BYTES", 11)
    original, later = mtx._parse_entries, threading.Event()

    def parse(item):
        if item[2] == 3:
            assert later.wait(5)
        else:
            later.set()
        return original(item)

    monkeypatch.setattr(mtx, "_parse_entries", parse)
    with workers.configure(4) as run, pytest.raises(ValueError, match="line 4 does not hold 3 fields"):
        list(mtx.iter_entries(mtx.read_header(path)))
    assert run.reserved == 0


def test_a_long_line_keeps_the_audited_limit_and_runs_inline_when_it_cannot_fit(tmp_path):
    path = tmp_path / "long.mtx"
    path.write_text("%%MatrixMarket matrix coordinate integer general\n1 1 1\n1 " + " " * 200 + "1 7\n")
    with workers.configure(4, byte_budget=1000) as run:
        parts = list(mtx.iter_entries(mtx.read_header(path), block_bytes=64))
        assert run._pool is None
    assert parts[0][2].tolist() == [7]


def test_reading_and_writing_stays_on_the_caller_while_cpu_tasks_use_workers(tmp_path, monkeypatch):
    path = tmp_path / "in.mtx"
    path.write_text("%%MatrixMarket matrix coordinate integer general\n1 1 30\n" + "1 1 7\n" * 30)
    caller, parsing, formatting = threading.get_ident(), set(), set()
    original_parse, original_format, original_lines = mtx._parse_entries, mtx._format_entries, mtx.iter_line_blocks

    def parse(item):
        parsing.add(threading.get_ident())
        return original_parse(item)

    def format_(item):
        formatting.add(threading.get_ident())
        return original_format(item)

    def lines(*args, **kwargs):
        assert threading.get_ident() == caller
        yield from original_lines(*args, **kwargs)

    class Output(io.BytesIO):
        def write(self, data):
            assert threading.get_ident() == caller
            return super().write(data)

    monkeypatch.setattr(mtx, "_parse_entries", parse)
    monkeypatch.setattr(mtx, "_format_entries", format_)
    monkeypatch.setattr(mtx, "iter_line_blocks", lines)
    with workers.configure(4) as run:
        mtx.write_entries(Output(), mtx.iter_entries(mtx.read_header(path)))
        assert run.reserved == 0
    assert parsing and formatting and caller not in parsing | formatting


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_a_formatter_failure_keeps_an_existing_export_and_settles_workers(tmp_path, monkeypatch, failure):
    source, output = tmp_path / "in.h5ad", tmp_path / "out.mtx.gz"
    ad.AnnData(sparse.csr_matrix(np.ones((30, 5), dtype=np.int32))).write_h5ad(source)
    output.write_bytes(b"existing output")

    def fail(item):
        raise failure("formatter failed")

    monkeypatch.setattr(mtx, "_format_entries", fail)
    result = runner.invoke(app, ["export", "sparse", str(source), "X", "-o", str(output), "--threads", "4"])
    assert result.exit_code != 0
    assert output.read_bytes() == b"existing output"
    assert not list(tmp_path.glob("*adata-*"))
    assert workers.count() == 1
    assert not any(t.name.startswith("adata-work") for t in threading.enumerate())


def test_a_closed_output_pipe_settles_the_remaining_format_tasks():
    class Stopped:
        def write(self, data):
            raise BrokenPipeError("reader stopped")

    values = np.arange(100)
    with workers.configure(4) as run, pytest.raises(BrokenPipeError):
        mtx.write_entries(Stopped(), iter([(values, values, values)]))
    assert run.reserved == 0


def test_closing_a_partly_consumed_parser_releases_its_queue(tmp_path):
    path = tmp_path / "in.mtx"
    path.write_text("%%MatrixMarket matrix coordinate integer general\n1 1 100\n" + "1 1 7\n" * 100)
    with workers.configure(4) as run:
        with closing(mtx.iter_entries(mtx.read_header(path))) as entries:
            assert next(entries)[0].size > 0
        assert run.reserved == 0


@pytest.mark.perf
@pytest.mark.parametrize("kind", ["format", "parse"])
def test_a_task_fits_its_declared_workspace_and_result_allowance(tmp_path, kind):
    n = 4096
    if kind == "format":
        values = np.array([2**63 - 1, -(2**63)] * (n // 2), dtype=np.int64)
        item = (values, values, values, False, True, 4)
        function, budget = mtx._format_entries, n * mtx.FORMAT_ENTRY_BYTES + (1 << 16)
    else:
        text = b"1 1 1\n" * n + b"1 1 -9223372036854775808\n"
        item = (text, mtx.MtxHeader(tmp_path / "memory.mtx", "integer", 2, 2, n + 1), 1)
        function, budget = mtx._parse_entries, len(text) * mtx.PARSE_EXPANSION + (1 << 16)
    function(item)
    gc.collect()
    tracemalloc.start()
    try:
        result = function(item)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result is not None
    assert peak <= budget


@pytest.mark.perf
def test_parser_memory_does_not_grow_with_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(mtx, "PARSE_TASK_BYTES", 512)
    path = tmp_path / "in.mtx"
    peaks = []
    for n in (2000, 64000):
        with path.open("wb") as fh:
            fh.write(f"%%MatrixMarket matrix coordinate integer general\n1 1 {n}\n".encode())
            for lo in range(0, n, 1000):
                fh.write(b"1 1 7\n" * min(1000, n - lo))
        gc.collect()
        tracemalloc.start()
        try:
            with workers.configure(4, byte_budget=512 << 10) as run:
                count = sum(values.size for _, _, values in mtx.iter_entries(mtx.read_header(path), block_bytes=4096))
                assert run.reserved == 0
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
        assert count == n
    assert max(peaks) < 1 << 20
    assert peaks[1] < peaks[0] + (256 << 10)
