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

#: The parse span the docs describe (256 KiB), read before `small_tasks`
#: shrinks it for the other tests.
REAL_PARSE_TASK_BYTES = mtx.PARSE_TASK_BYTES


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
def test_parsing_matches_scipy_across_spans_and_input_blocks_at_any_thread_count(tmp_path, threads, field, gzipped):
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


def test_a_long_line_keeps_the_audited_limit_and_is_parsed_whole(tmp_path):
    path = tmp_path / "long.mtx"
    path.write_text("%%MatrixMarket matrix coordinate integer general\n1 1 1\n1 " + " " * 200 + "1 7\n")
    with workers.configure(4, byte_budget=1000) as run:
        parts = list(mtx.iter_entries(mtx.read_header(path), block_bytes=64))
        assert run._pool is None
    assert parts[0][2].tolist() == [7]


@pytest.mark.parametrize("gzipped", [False, True], ids=["plain", "gzip"])
def test_parsing_reading_and_writing_stay_on_the_caller_while_gzip_formatting_uses_workers(
    tmp_path, monkeypatch, gzipped
):
    """Two regressions. 0.18's candidate parsed each span of the input on
    the workers. Each span allocates and frees its arrays, and on 4 and 8
    threads a busy farm node spent more time in the kernel than in Python:
    `import sparse` of a 1 GB `.mtx.gz` ran 4 to 7 times slower than on one
    thread. And 0.18.0 formatted plain `.mtx` on the workers too, where
    they gain little: the benchmark's `export-sparse` took 23% longer than
    0.17.15's on a 4-vCPU runner. Parsing stays on the caller, and so does
    formatting plain text; only a gzip export formats and compresses its
    members on the workers."""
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
    output = Output()
    with workers.configure(4) as run:
        fh = textio.GzipMembers(output, 6) if gzipped else output
        assert mtx.write_entries(fh, mtx.iter_entries(mtx.read_header(path))) == 30
        assert run.reserved == 0
        # Closing the run clears its pool, so ask while it is open.
        assert (run._pool is not None) == gzipped
    assert parsing == {caller}
    if gzipped:
        assert formatting and caller not in formatting
        assert gzip.decompress(output.getvalue()) == b"1 1 7\n" * 30
    else:
        assert not formatting
        assert output.getvalue() == b"1 1 7\n" * 30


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
    """Only gzip output is formatted on the workers since 0.18.1, so the
    stopped reader takes gzip members: given plain text, this test went
    serial and no longer had a task queued when the write failed."""
    class Stopped:
        def write(self, data):
            raise BrokenPipeError("reader stopped")

    values = np.arange(100)
    with workers.configure(4) as run:
        with pytest.raises(BrokenPipeError):
            mtx.write_entries(textio.GzipMembers(Stopped(), 4), iter([(values, values, values)]))
        assert run._pool is not None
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


_HEAD = "%%MatrixMarket matrix coordinate integer general\n4 3 200000\n"


def _lines(**bad):
    """200,000 good entry lines, with `bad` (body index to text) in place;
    the file's first entry is line 3."""
    body = ["1 1 1"] * 200000
    for index, text in bad.items():
        body[int(index.lstrip("_"))] = text
    return _HEAD + "\n".join(body) + "\n"


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("text,message", [
    # A range error in the first span reported before a field-count error
    # in the third.
    (_lines(_3000="5 1 2", _100000="1 1"), "a row index is outside 1..4, the size its header gives."),
    # Spans of 43,690 six-byte lines: the third starts at line 87,383.
    (_lines(_100000="1 1 x"), "a line from line 87,383 on is not 3 numbers (integers)."),
    # Within one span, fields are counted before numbers are read...
    (_lines(_100="1 1 x", _200="1 1"), "line 203 does not hold 3 fields: it holds 2."),
    # ...and numbers are read before ranges are checked.
    (_lines(_100="5 1 1", _200="1 1 x"), "a line from line 3 on is not 3 numbers (integers)."),
], ids=["range-then-fields", "not-a-number", "fields-first", "numbers-before-ranges"])
def test_the_first_span_with_a_problem_is_reported_at_any_thread_count(tmp_path, monkeypatch, threads, text, message):
    """0.17 checked a whole 16 MiB block's field counts before any of its
    numbers or ranges, so a row out of range near the top of a file was
    reported as a short line 97,000 lines below it, and a word as "from line
    3 on". The text is now checked 256 KiB at a time in file order, as the
    docs say, and the same error is reported at one worker and at four."""
    assert REAL_PARSE_TASK_BYTES == 256 << 10
    monkeypatch.setattr(mtx, "PARSE_TASK_BYTES", REAL_PARSE_TASK_BYTES)
    path = tmp_path / "bad.mtx"
    path.write_text(text)
    with workers.configure(threads) as run, pytest.raises(ValueError) as error:
        list(mtx.iter_entries(mtx.read_header(path)))
    assert str(error.value) == f"bad.mtx: {message}"
    assert run.reserved == 0


@pytest.mark.perf
@pytest.mark.parametrize("threads", [1, 4])
def test_an_unsorted_import_writes_each_bucket_once_per_input_block(tmp_path, monkeypatch, threads):
    """The parser yielded the entries of each parse span rather than of each
    input block, and the bucket scatter writes once for every bucket a yield
    reaches. A genes x cells file sorted by gene, read as cells, took 157
    scratch writes where one yield per 16 MiB block took 4, at one worker
    as at four: 64 times the writes, each a 64th of the size, on Lustre."""
    from adata.core import csr_build
    from tests.conftest import write_10x_mtx

    monkeypatch.setattr(mtx, "PARSE_TASK_BYTES", 1024)
    # Buckets of 4,096 entries (MIN_BUCKET_ENTRIES), so several of them.
    monkeypatch.setattr(mtx, "DEFAULT_CHUNK", 64)
    counts = np.random.default_rng(0).poisson(0.8, (400, 100))
    source = write_10x_mtx(
        tmp_path / "mtx", counts,
        barcodes=[f"BC{i:06d}-1" for i in range(400)],
        ids=[f"ENSG{i}" for i in range(100)], names=[f"G{i}" for i in range(100)],
        order="gene",
    )
    writes, buckets = [], []
    original_write, original_init = csr_build._write_at, csr_build.BucketSorter.__init__

    def write_at(handle, data, offset):
        writes.append(data.nbytes)
        return original_write(handle, data, offset)

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        buckets.append(self.n_buckets)

    monkeypatch.setattr(csr_build, "_write_at", write_at)
    monkeypatch.setattr(csr_build.BucketSorter, "__init__", init)
    output = tmp_path / "out.h5ad"
    result = runner.invoke(app, ["convert", str(source), "-o", str(output), "--threads", str(threads)])
    assert result.exit_code == 0, result.output
    # The whole file is one input block, cut into about 200 parse spans.
    # Sorted by gene, that block reaches every bucket: one write each.
    assert len(buckets) == 1 and buckets[0] > 1
    assert len(writes) == buckets[0]
    assert sum(writes) == 24 * np.count_nonzero(counts)
    np.testing.assert_array_equal(ad.read_h5ad(output).X.toarray(), counts)
