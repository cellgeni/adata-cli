"""Benchmark-only DuckDB text competitors must write adata's bytes.

Job T's DuckDB competitor (`benchmarks/lustre/text_duckdb.py`) is only worth
timing if its output equals `adata export dataframe` and the inflated
`adata export sparse`. Run with DuckDB 1.5.3 and pyarrow 26.0.1 in the probe
environment; neither is a dependency of adata, so without them this module
is skipped:

    uv run --with duckdb==1.5.3 --with pyarrow==26.0.1 pytest tests/test_text_duckdb.py
"""

import gzip
import json
import os

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from typer.testing import CliRunner

duckdb = pytest.importorskip("duckdb", reason="benchmark-only DuckDB competitor")
pa = pytest.importorskip("pyarrow")

from adata.cli import app
from adata.elements import spec, write as ew
from adata.formats import mtx, sparse as sparse_format
from adata.storage import open_store
from adata.util import workers
from benchmarks.lustre import text_duckdb as probe

runner = CliRunner()


@pytest.fixture(autouse=True)
def cpus(monkeypatch):
    monkeypatch.setattr(workers, "available_cpus", lambda: 8)


def _cli(*args):
    result = runner.invoke(app, [*map(str, args), "--threads", "1"])
    assert result.exit_code == 0, result.output


def _text(path):
    data = path.read_bytes()
    return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data


def _leftovers(folder):
    return sorted(p.name for p in folder.iterdir() if ".adata-" in p.name)


# Values whose text is easy to get wrong: Python's repr of a double, numpy's
# of a float32 (scientific from 1e6), and the doubles DuckDB itself prints
# wrongly (powers of two) or as -nan.
DOUBLES = [0.1, np.nan, np.copysign(np.nan, -1), -0.0, 1e16, 1e-5, 0.1 + 0.2, 5e-324, np.inf,
           -np.inf, 2.0 ** 81, 2.0 ** 806, 1 / 3, 123456789012345.6]
SINGLES = [0.1, np.nan, -0.0, 1e6, 16777216, 1e-4, 1e-45, -264800992, 3112.46875, 123456.79,
           999999.94, 3.4028235e38, 1.5e-5, 2.0]


def _frame_source(path, rows=14):
    """An obs with every column kind adata writes as text, missing values too."""
    pick = lambda values: [values[i % len(values)] for i in range(rows)]
    obs = pd.DataFrame({
        "double": np.array(pick(DOUBLES), dtype=np.float64),
        "single": np.array(pick(SINGLES), dtype=np.float32),
        "half": np.array(pick([0.1, 1000, 1e-7, np.nan, 0, 65504]), dtype=np.float16),
        "unsigned": np.array(pick([2**64 - 1, 0, 2**63, 7]), dtype=np.uint64),
        "small": np.array(pick([-128, 0, 127, 5]), dtype=np.int8),
        "flag": np.array(pick([True, False, True])),
        "label": pd.Categorical(pick(["café", 'a,"b', None, "line\nbreak", "#hash", "", "日本", "cr\rx"])),
        "number_label": pd.Categorical(pick([1.5, 2.25, None, 1e20])),
        "count": pd.array(pick([1, None, -3, 7]), dtype="Int64"),
        "maybe": pd.array(pick([True, None, False]), dtype="boolean"),
    }, index=[f"cell,{i}" if i % 3 else f'"c{i}"' for i in range(rows)])
    ad.AnnData(sparse.csr_matrix(np.ones((rows, 2))), obs=obs).write_h5ad(path)
    with h5py.File(path, "a") as root:
        frame = root["obs"]
        ew.write_string_array(frame, "note", pick(["", "plain", "a,b", "tab\there", "é", " lead"]))
        ew.write_masked(frame, "maybe_text", pick(["x", "", "y,z", "w"]), pick([False, False, True, False]),
                        spec.NULLABLE_STRING_ARRAY)
        # anndata 0.7's layout: codes as a dataset naming its labels by reference.
        labels = frame.create_group("__categories").create_dataset("legacy", data=np.array([b"p", b"q,r"]))
        codes = frame.create_dataset("legacy", data=np.array(pick([0, 1, -1]), dtype=np.int8))
        codes.attrs["categories"] = labels.ref
        order = [str(c) for c in frame.attrs["column-order"]] + ["note", "maybe_text", "legacy"]
        ew.set_column_order(frame, order)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("gzipped", [False, True])
def test_csv_matches_the_cli_byte_for_byte_for_every_column_kind(tmp_path, threads, gzipped):
    source, reference = tmp_path / "in.h5ad", tmp_path / "ref.csv"
    output = tmp_path / ("out.csv.gz" if gzipped else "out.csv")
    _frame_source(source)
    _cli("export", "dataframe", source, "obs", "-o", reference)
    probe.run(source, "obs", output, threads=threads, chunk=5)
    expected = reference.read_bytes()
    assert _text(output) == expected
    assert (output.read_bytes()[:2] == b"\x1f\x8b") == gzipped
    # The fixture reaches the cases that differ from DuckDB's own text.
    for text in [b"2.4178516392292583e+24", b"-2.64801e+08", b"1e+06", b'"a,""b"', b",#hash,",
                 b",nan,", b"True", b"18446744073709551615", b"1e+20", b"q,r"]:
        assert text in expected, text
    assert expected.split(b"\n")[0].endswith(b",note,maybe_text,legacy")
    assert _leftovers(tmp_path) == []


def test_random_float_bits_keep_adata_text(tmp_path):
    source, reference, output = tmp_path / "in.h5ad", tmp_path / "ref.csv", tmp_path / "out.csv"
    rng = np.random.default_rng(5)
    rows = 3000
    with open_store(source, "w") as store:
        frame = ew.write_dataframe_header(store.root, "obs", [str(i) for i in range(rows)], ["d", "s"])
        ew.write_dense(frame, "d", rng.integers(0, 2**64, rows, dtype=np.uint64).view(np.float64))
        ew.write_dense(frame, "s", rng.integers(0, 2**32, rows, dtype=np.uint64).astype(np.uint32).view(np.float32))
    _cli("export", "dataframe", source, "obs", "-o", reference)
    probe.run(source, "obs", output, threads=4, chunk=700)
    assert output.read_bytes() == reference.read_bytes()


def test_sql_and_numpy_formatters_agree_with_adata_so_none_falls_back(tmp_path):
    """The fast paths are the ones timed: a probe that failed would quietly
    format in Python, and DuckDB 1.5.3's own double text fails it."""
    with probe.duck(tmp_path / "out.csv", threads=2, memory_limit="64MiB", max_temp="64MiB") as con:
        assert probe.calibrate(con, list(probe.FORMATTERS)) == dict.fromkeys(probe.FORMATTERS, True)
        powers = pa.table({"v": pa.array([2.0 ** 81, 2.0 ** 806])})
        con.register("powers", powers)
        plain = [row[0] for row in con.execute("SELECT CAST(v AS VARCHAR) FROM powers").fetchall()]
        guarded = [row[0] for row in con.execute("SELECT jt_f64(v) FROM powers").fetchall()]
    assert plain != [repr(2.0 ** 81), repr(2.0 ** 806)]
    assert guarded == [repr(2.0 ** 81), repr(2.0 ** 806)]
    assert probe.numpy_text(np.float32) and probe.numpy_text(np.float16)
    assert [chr(code) for code in probe.quoted_characters()] == ["\n", "\r", '"', ","]


@pytest.mark.parametrize("rows", [0, 3])
def test_a_frame_of_only_its_index_writes_empty_values_as_python_csv_does(tmp_path, rows):
    source, reference, output = tmp_path / "in.h5ad", tmp_path / "ref.csv", tmp_path / "out.csv"
    with open_store(source, "w") as store:
        ew.write_dataframe_header(store.root, "obs", ["", "a", ""][:rows], [])
    _cli("export", "dataframe", source, "obs", "-o", reference)
    probe.run(source, "obs", output, threads=2)
    assert output.read_bytes() == reference.read_bytes()


def test_header_names_needing_quotes_and_case_only_twins_keep_the_cli_header(tmp_path):
    source, reference, output = tmp_path / "in.h5ad", tmp_path / "ref.csv", tmp_path / "out.csv"
    names = ["a,b", 'say "x"', "new\nline", "Sample", "sample", "#n", "é"]
    with open_store(source, "w") as store:
        frame = ew.write_dataframe_header(store.root, "obs", ["r0", "r1"], names)
        for i, name in enumerate(names):
            ew.write_dense(frame, name, np.array([i, -i]))
    _cli("export", "dataframe", source, "obs", "-o", reference)
    probe.run(source, "obs", output, threads=2)
    assert output.read_bytes() == reference.read_bytes()


def test_a_large_dictionary_is_read_a_block_of_labels_at_a_time(tmp_path, monkeypatch):
    source, reference, output = tmp_path / "in.h5ad", tmp_path / "ref.csv", tmp_path / "out.csv"
    with open_store(source, "w") as store:
        frame = ew.write_dataframe_header(store.root, "obs", [f"r{i}" for i in range(9)], ["label"])
        ew.write_categorical(frame, "label", [4, 0, -1, 2, 2, 3, 1, 4, 0], ["a", "b,c", "", "d", "é"])
    _cli("export", "dataframe", source, "obs", "-o", reference)
    monkeypatch.setattr(probe, "LABELS_KEPT", 2)
    reads = []
    original = h5py.Dataset.__getitem__

    def get(dataset, selection):
        values = original(dataset, selection)
        if dataset.name.endswith("categories"):
            reads.append(np.asarray(values).size)
        return values

    monkeypatch.setattr(h5py.Dataset, "__getitem__", get)
    probe.run(source, "obs", output, threads=2, chunk=4)
    assert output.read_bytes() == reference.read_bytes()
    assert max(reads) <= 4


def _matrix_source(path, dtype, layout, values=None):
    """A matrix whose blocks of three majors are whole or fractional, with
    explicit zeros (-0.0 among them, written 0 in a whole block and -0 in a
    fractional one), extreme magnitudes and values needing 17 digits."""
    if values is None:
        values = np.array([1e17, 3.0, -2.0, -0.0] * 3
                          + [0.1, 0.0, -0.0, 1 / 3, -5e-324, 1.7976931348623157e308, 0.1 + 0.2, -1e-300] * 3
                          + [7.0, 0.5, -1e20, 2.0 ** 81], dtype=np.float64)
    with np.errstate(over="ignore"):  # float16 holds 1e17 as inf: still fractional text
        values = values.astype(dtype)
    majors = values.size // 4
    with open_store(path, "w") as store:
        ew.write_sparse(store.root, "X", values, np.tile(np.arange(4, dtype=np.int32), majors),
                        np.arange(0, values.size + 1, 4, dtype=np.int64),
                        (majors, 4) if layout == "csr" else (4, majors),
                        spec.CSR_MATRIX if layout == "csr" else spec.CSC_MATRIX)


@pytest.mark.parametrize("layout", ["csr", "csc"])
@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
@pytest.mark.parametrize("threads", [1, 4])
def test_fractional_mtx_matches_the_cli_once_inflated(tmp_path, layout, dtype, threads):
    source, reference, output = tmp_path / "in.h5ad", tmp_path / "ref.mtx.gz", tmp_path / "out.mtx.gz"
    _matrix_source(source, dtype, layout)
    _cli("export", "sparse", source, "X", "-o", reference, "--chunk", 3)
    stats = {}
    probe.run(source, "X", output, mode="mtx", threads=threads, chunk=3, stats=stats)
    assert _text(output) == _text(reference)
    assert stats["max_rows"] <= 3 * 4
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("dtype", ["int32", "uint64", "bool"])
def test_integer_and_boolean_matrices_match_the_cli(tmp_path, dtype):
    source, reference, output = tmp_path / "in.h5ad", tmp_path / "ref.mtx", tmp_path / "out.mtx"
    values = {"int32": [5, -2, 0, 2**31 - 1], "uint64": [2**64 - 1, 0, 3, 2**63],
              "bool": [True, False, True, True]}[dtype]
    _matrix_source(source, dtype, "csr", np.array(values * 2, dtype=dtype))
    _cli("export", "sparse", source, "X", "-o", reference)
    probe.run(source, "X", output, mode="mtx", threads=2)
    assert output.read_bytes() == reference.read_bytes()


def test_blocks_cut_by_entries_keep_the_cli_whole_number_choice(tmp_path, monkeypatch):
    """adata writes a block of whole floats as integers, and cuts a block at
    about EXPORT_BLOCK_ENTRIES entries as well as at --chunk majors."""
    source, reference, output = tmp_path / "in.h5ad", tmp_path / "ref.mtx", tmp_path / "out.mtx"
    _matrix_source(source, "float64", "csr")
    monkeypatch.setattr(mtx, "EXPORT_BLOCK_ENTRIES", 9)
    monkeypatch.setattr(sparse_format, "EXPORT_BLOCK_ENTRIES", 9)
    _cli("export", "sparse", source, "X", "-o", reference, "--chunk", 1000)
    stats = {}
    probe.run(source, "X", output, mode="mtx", threads=4, chunk=1000, stats=stats)
    assert output.read_bytes() == reference.read_bytes()
    assert stats["max_rows"] == 8  # two majors of four entries: a third would pass nine
    # The third major (whole) shares a block with the fourth (fractional),
    # so its -0.0 is written as -0 here, where --chunk 3 wrote it as 0.
    assert b"\n3 4 -0\n" in output.read_bytes()


def test_an_empty_matrix_writes_only_its_header(tmp_path):
    source, reference, output = tmp_path / "in.h5ad", tmp_path / "ref.mtx.gz", tmp_path / "out.mtx.gz"
    with open_store(source, "w") as store:
        ew.write_sparse(store.root, "X", np.zeros(0), np.zeros(0, dtype=np.int32), np.zeros(4, dtype=np.int64), (3, 5))
    _cli("export", "sparse", source, "X", "-o", reference)
    probe.run(source, "X", output, mode="mtx", threads=2)
    assert _text(output) == _text(reference)


def test_a_dense_matrix_is_refused_as_the_cli_refuses_it(tmp_path):
    source, reference, output = tmp_path / "in.h5ad", tmp_path / "ref.mtx", tmp_path / "out.mtx"
    ad.AnnData(np.array([[0.5, 0.0], [0.0, 1.25]])).write_h5ad(source)
    result = runner.invoke(app, ["export", "sparse", str(source), "X", "-o", str(reference)])
    assert result.exit_code == 1 and "CSR/CSC matrix group (not a dataset)" in result.output
    with pytest.raises(ValueError, match=r"CSR/CSC matrix group \(not a dataset\)"):
        probe.run(source, "X", output, mode="mtx")
    assert not output.exists() and not reference.exists()
    assert _leftovers(tmp_path) == []


def test_csv_batches_hold_at_most_the_chunk(tmp_path):
    source, output = tmp_path / "in.h5ad", tmp_path / "out.csv"
    _frame_source(source, rows=40)
    stats = {}
    probe.run(source, "obs", output, threads=4, chunk=6, stats=stats)
    assert stats["batches"] == 7 and stats["max_rows"] == 6


def test_duckdb_spills_only_into_scratch_named_after_the_output_and_removes_it(tmp_path):
    target = tmp_path / "out.mtx.gz"
    with probe.duck(target, threads=2, memory_limit="32MiB", max_temp="1GiB") as con:
        (scratch,) = [p for p in tmp_path.iterdir() if p.name.startswith("out.mtx.gz.adata-scratch-")]
        assert con.execute("SELECT current_setting('temp_directory')").fetchone()[0] == str(scratch / "spill")
        # Four times the memory limit, held by a table that must go to disk.
        con.execute("CREATE TEMP TABLE held AS SELECT range AS a, range * 2 AS b FROM range(8000000)")
        spilled = sum(f.stat().st_size for f in (scratch / "spill").rglob("*") if f.is_file())
        assert spilled > 32 << 20
        assert con.execute("SELECT sum(a) FROM held").fetchone()[0] == 8_000_000 * 7_999_999 // 2
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failure", [ValueError, KeyboardInterrupt])
def test_a_failed_read_keeps_the_existing_output_and_removes_all_scratch(tmp_path, monkeypatch, failure):
    source, output = tmp_path / "in.h5ad", tmp_path / "out.csv"
    _frame_source(source, rows=40)
    output.write_bytes(b"existing output")
    original, calls = probe.read_block, []

    def broken(*args):
        calls.append(args)
        if len(calls) > 20:  # past the first batch, inside DuckDB's COPY
            raise failure("source broke")
        return original(*args)

    monkeypatch.setattr(probe, "read_block", broken)
    with pytest.raises(failure, match="source broke"):
        probe.run(source, "obs", output, threads=4, chunk=6)
    assert output.read_bytes() == b"existing output"
    assert _leftovers(tmp_path) == []


def test_changed_input_identity_is_refused_during_the_copy(tmp_path, monkeypatch):
    source, output = tmp_path / "in.h5ad", tmp_path / "out.mtx"
    _matrix_source(source, "float64", "csr")
    original = probe.whole

    def touched(values):
        info = source.stat()
        os.utime(source, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000))
        return original(values)

    monkeypatch.setattr(probe, "whole", touched)
    with pytest.raises(ValueError, match="input changed"):
        probe.run(source, "X", output, mode="mtx", chunk=3)
    assert not output.exists()
    assert _leftovers(tmp_path) == []


def test_output_aliases_are_refused_before_the_input_is_opened(tmp_path, monkeypatch):
    source = tmp_path / "in.h5ad"
    _matrix_source(source, "float64", "csr")
    monkeypatch.setattr(probe, "open_store", lambda *a, **k: pytest.fail("opened an aliased output"))
    with pytest.raises(ValueError):
        probe.run(source, "X", source, mode="mtx")


def test_check_compares_text_through_gzip_and_names_the_first_difference(tmp_path):
    plain, packed, other = tmp_path / "a.mtx", tmp_path / "b.mtx.gz", tmp_path / "c.mtx"
    text = b"%%MatrixMarket\n1 1 0.5\n2 2 0.25\n"
    plain.write_bytes(text)
    packed.write_bytes(gzip.compress(text[:9]) + gzip.compress(text[9:]))  # two members, as workers write
    other.write_bytes(text.replace(b"0.25", b"0.26"))
    assert probe.compare(packed, plain, block=4) == {"equal": True, "bytes": len(text)}
    found = probe.compare(other, packed, block=4)
    assert found == {"equal": False, "first_difference": text.index(b"0.25") + 3, "line": 3,
                     "candidate": "2 2 0.26", "reference": "2 2 0.25"}
    assert probe.check(tmp_path / "missing", plain) == {"equal": False, "error": "no output"}
    shorter = tmp_path / "d.mtx"
    shorter.write_bytes(text[:-3])
    assert probe.compare(shorter, plain, block=5)["first_difference"] == len(text) - 3
    assert probe.digest(packed, block=3) == probe.digest(plain)
    digest = probe.digest(plain)[0]
    assert probe.check(packed, plain, reference_digest=digest)["equal"]
    assert probe.check(other, plain, reference_digest=digest)["line"] == 3


def test_check_rows_accept_only_an_equivalent_complete_measurement(tmp_path):
    reference, candidate, results = tmp_path / "ref.csv", tmp_path / "out.csv", tmp_path / "t.jsonl"
    reference.write_bytes(b"a\n1\n")
    candidate.write_bytes(b"a\n1\n")
    measured = tmp_path / "run.jsonl"
    measured.write_text(json.dumps({"exit": 0, "wall_s": 1.5, "rss_complete": True}) + "\n")
    assert probe.main(["check", str(candidate), str(reference), "--measurement", str(measured),
                       "--set", "variant=duckdb", "--set", "workers=4", "--input", str(reference),
                       "--results", str(results)]) == 0
    row = json.loads(results.read_text())
    assert row["accepted"] and row["workers"] == 4 and row["variant"] == "duckdb"
    assert row["input"]["bytes"] == 4 and row["wall_s"] == 1.5
    measured.write_text(json.dumps({"exit": 0, "rss_complete": False}) + "\n")
    probe.main(["check", str(candidate), str(reference), "--measurement", str(measured), "--results", str(results)])
    candidate.write_bytes(b"a\n2\n")
    measured.write_text(json.dumps({"exit": 0, "rss_complete": True}) + "\n")
    assert probe.main(["check", str(candidate), str(reference), "--measurement", str(measured),
                       "--results", str(results)]) == 1
    assert [json.loads(line)["accepted"] for line in results.read_text().splitlines()] == [True, False, False]
