"""Job T competitor: CSV and Matrix Market text formatted and written by DuckDB.

Benchmark-only and HDF5-only, like `text_process.py`. Neither DuckDB nor
pyarrow is a dependency of adata; they live in the probe's own venv.

Python reads the source with h5py, through adata's own element readers, a
bounded row block at a time (`--chunk` rows of a dataframe; for a matrix
the block `adata export sparse` formats: at most `--chunk` majors and about
`mtx.EXPORT_BLOCK_ENTRIES` entries). Each block goes to DuckDB as one Arrow
batch, which DuckDB pulls from its own threads. DuckDB turns numbers into
text, quotes and joins the fields, gzips (for a `.gz` output) and writes
the file in one `COPY ... TO`, in the source's order (insertion order is
preserved, so nothing is sorted). The output is staged as adata stages it,
and DuckDB's spill goes to a scratch folder named after the output, which
is removed afterwards. Memory is set by `--chunk` (the batches the scan
holds, one per thread) plus `--memory-limit`.

The bytes must equal adata's: `adata export dataframe` for `csv`, and the
decompressed bytes of `adata export sparse` at the same `--chunk` for
`mtx`. Where DuckDB alone cannot give them, Python prepares the batch:

- text is decoded as adata decodes it (UTF-8, invalid bytes replaced), and
  category labels are looked up by Python, a block's labels at a time;
- the header line is Python's csv module's, as adata writes it, handed to
  DuckDB as the output column's name;
- a float32 or float16 CSV column is formatted by numpy (`astype(str)`,
  checked at start to equal adata's per-value `str`). adata prints numpy's
  shortest text, in scientific notation from 1e6 under numpy 2. DuckDB has
  no half float, and its FLOAT text is not always the shortest: it keeps
  digits where the shortest candidate lies exactly on a rounding boundary
  that round-half-even makes valid (float32 -264800992 is `-2.64801e+08`
  to numpy, `-264800992.0` to DuckDB; 50 of 9,678 probe values differ). A
  SQL search for the shortest `printf('%.Ne')` that casts back matched all
  but 6 of 10,786 probes, at 55 s for 2 million values on 8 threads, where
  numpy takes 0.4 s on one;
- Matrix Market float16 values are widened exactly to float32 (DuckDB
  formats `%.9g` of the same number);
- adata writes a block of whole floats as integers, so Python tests each
  block (three vectorised passes) and sends the answer as a flag.

DuckDB's `printf('%.17g')` and `printf('%.9g')` equal Python's `%`, and
its float64 text Python's `repr`, but for two faults the SQL works round.
A NaN with its sign bit set prints as `-nan` (Python prints `nan`). And
some powers of two print wrongly: 2**81 as `4.835703278458517e+24`, twice
its value, and 2**806 with a digit `A`. So the SQL keeps DuckDB's text only
where it reads back as the same value, and otherwise takes the shortest
`printf('%.Ne')` that does, laid out as `repr` lays it out; that matched
every power of two and 4 million random values, at 2.3 times the plain
cast's time. Each SQL formatter is checked at start against adata's own on
a probe of special, boundary and random values; one that disagrees is
replaced by Python formatting for the run, and stderr says so.

    python text_duckdb.py csv input.h5ad obs -o obs.csv --threads 4 --chunk 10000
    python text_duckdb.py mtx input.h5ad X -o X.mtx.gz --threads 4 --chunk 1000
    python text_duckdb.py check run/X.mtx.gz reference/X.mtx.gz
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import warnings

import numpy as np

from adata.core.recast import describe
from adata.elements import spec
from adata.elements.read import (
    TEXT_KINDS, _format_values, categories_dataset, dataframe_columns,
    decode_str_array, element_len, read_block, read_whole, resolve_index,
)
from adata.formats import mtx
from adata.formats.common import _get_encoding_type, _resolve
from adata.formats.textio import GZIP_MAGIC
from adata.storage import is_dataset, is_group, open_store
from adata.util import workers
from adata.util.path import check_output
from adata.util.staging import check_free_space, disk_size, scratch_file, staged_outputs

#: Category dictionaries up to this many labels are read once and kept, as
#: adata keeps every dictionary; a larger one is looked up a block at a time.
LABELS_KEPT = 1 << 16

#: Matrix pointers read at once while planning blocks.
POINTER_WINDOW = 1 << 16

#: Bytes compared or hashed at a time by `check`.
CHECK_BLOCK = 1 << 20


def stamp(path):
    info = Path(path).stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def unchanged(path, expected):
    if stamp(path) != expected:
        raise ValueError("The input changed during the DuckDB text probe.")


def literal(text):
    return "'" + str(text).replace("'", "''") + "'"


def identifier(text):
    if "\x00" in text:
        raise ValueError("DuckDB cannot name a column with a NUL character in it.")
    return '"' + text.replace('"', '""') + '"'


# ---------------------------------------------------------------------------
# SQL formatters, and the probe that checks them against adata's


def quoted_characters():
    """The ASCII characters that make Python's csv module quote a field.

    Asked of the module rather than assumed: they are `,`, `"`, `\\n` and
    `\\r` today, and adata's text is whatever the module does.
    """
    found = []
    for code in range(128):
        text = io.StringIO(newline="")
        csv.writer(text, lineterminator="\n").writerow([f"a{chr(code)}b", "c"])
        if text.getvalue().startswith('"'):
            found.append(code)
    return found


def macros():
    quote = " OR ".join(f"contains(x, chr({code}))" for code in quoted_characters()) or "false"
    shortest = " ".join(f"WHEN CAST(printf('%.{p}e', v) AS DOUBLE) = v THEN printf('%.{p}e', v)"
                        for p in range(16))
    return [
        # Python's csv QUOTE_MINIMAL: quote only fields holding a special
        # character, doubling quotes inside. DuckDB's own quoting also
        # quotes every field with a '#' in it, and an empty string.
        f"""CREATE TEMP MACRO jt_csv(x) AS
            CASE WHEN {quote} THEN '"' || replace(x, '"', '""') || '"' ELSE x END""",
        "CREATE TEMP MACRO jt_bool(v) AS CASE WHEN v THEN 'True' WHEN NOT v THEN 'False' END",
        "CREATE TEMP MACRO jt_g(v, f) AS CASE WHEN isnan(v) THEN 'nan' ELSE printf(f, v) END",
        # Python's repr of a double whose DuckDB text does not read back:
        # the shortest correctly rounded digits that do, from 1 to 17.
        f"CREATE TEMP MACRO jt_shortest(v) AS CASE {shortest} ELSE printf('%.16e', v) END",
        "CREATE TEMP MACRO jt_digits(s) AS rtrim(replace(split_part(ltrim(s, '-'), 'e', 1), '.', ''), '0')",
        "CREATE TEMP MACRO jt_exponent(s) AS CAST(split_part(s, 'e', 2) AS INTEGER)",
        """CREATE TEMP MACRO jt_repr(d, e) AS CASE
            WHEN e >= 16 OR e < -4 THEN left(d, 1) || CASE WHEN length(d) > 1 THEN '.' || substr(d, 2) ELSE '' END
                || 'e' || CASE WHEN e < 0 THEN '-' ELSE '+' END
                || CASE WHEN abs(e) < 10 THEN '0' ELSE '' END || CAST(abs(e) AS VARCHAR)
            WHEN e < 0 THEN '0.' || repeat('0', -e - 1) || d
            WHEN length(d) <= e + 1 THEN d || repeat('0', e + 1 - length(d)) || '.0'
            ELSE left(d, e + 1) || '.' || substr(d, e + 2) END""",
        """CREATE TEMP MACRO jt_f64(v) AS CASE
            WHEN isnan(v) THEN 'nan'
            WHEN isinf(v) OR TRY_CAST(CAST(v AS VARCHAR) AS DOUBLE) = v THEN CAST(v AS VARCHAR)
            ELSE CASE WHEN v < 0 THEN '-' ELSE '' END
                || jt_repr(jt_digits(jt_shortest(v)), jt_exponent(jt_shortest(v))) END""",
    ]


def probe_values(dtype, count=4096):
    """Special, boundary and random values of a float dtype."""
    dtype = np.dtype(dtype)
    rng = np.random.default_rng(20261211)
    unsigned = np.dtype(f"u{dtype.itemsize}")
    random_bits = rng.integers(0, np.iinfo(unsigned).max, size=count, dtype=np.uint64, endpoint=True)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        powers = (10.0 ** np.arange(-325, 309, dtype=np.float64)).astype(dtype)
        scaled = (rng.standard_normal(count) * 10.0 ** rng.integers(-40, 40, count)).astype(dtype)
        twos = np.ldexp(1.0, np.arange(-1074, 1024)).astype(dtype)
        chosen = np.array([1e-4, 1e6, 1e16, 2.0 ** 53, 1 / 3, 0.1]).astype(dtype)
    edges = np.concatenate([powers, twos, chosen])
    edges = edges[np.isfinite(edges)]
    special = np.array([0.0, -0.0, np.nan, np.copysign(np.nan, -1), np.inf, -np.inf], dtype=dtype)
    return np.concatenate([
        special, edges, -edges, np.nextafter(edges, dtype.type(np.inf)),
        np.nextafter(edges, dtype.type(0)), random_bits.astype(unsigned).view(dtype), scaled,
    ])


#: Each SQL formatter, the dtype it formats, and adata's formatter for it.
FORMATTERS = {
    "float64": (np.float64, "jt_f64(v)", _format_values),
    "%.17g": (np.float64, "jt_g(v, '%.17g')", lambda values: ["%.17g" % v for v in values.tolist()]),
    "%.9g": (np.float32, "jt_g(v, '%.9g')", lambda values: ["%.9g" % v for v in values.tolist()]),
}


def numpy_text(dtype):
    """Whether numpy's vectorised `astype(str)` gives adata's per-value text."""
    values = probe_values(dtype)
    return values.astype(str).tolist() == _format_values(values)


def calibrate(con, names):
    """Which of `names` (FORMATTERS keys) DuckDB formats exactly as adata."""
    import pyarrow as pa

    found = {}
    for name in names:
        dtype, sql, expected = FORMATTERS[name]
        values = probe_values(dtype)
        con.register("jt_probe", pa.table({"v": pa.array(values)}))
        try:
            got = [row[0] for row in con.execute(f"SELECT {sql} FROM jt_probe").fetchall()]
        finally:
            con.unregister("jt_probe")
        found[name] = got == list(expected(values))
    return found


# ---------------------------------------------------------------------------
# DuckDB


@contextmanager
def duck(target, *, threads, memory_limit, max_temp):
    """An in-memory DuckDB whose spill goes to scratch named after `target`."""
    import duckdb

    root = scratch_file(target)
    root.unlink()
    root.mkdir()
    con = None
    try:
        con = duckdb.connect(":memory:", config={
            "threads": threads, "memory_limit": memory_limit,
            "max_temp_directory_size": max_temp, "temp_directory": str(root / "spill"),
            "preserve_insertion_order": True,
            "autoinstall_known_extensions": False, "autoload_known_extensions": False,
        })
        con.execute("SET enable_progress_bar = false")
        for statement in macros():
            con.execute(statement)
        yield con
    finally:
        unwinding = sys.exc_info()[0] is not None
        try:
            if con is not None:
                try:
                    con.close()
                except Exception as error:
                    if not unwinding:
                        raise
                    warnings.warn(f"Could not close DuckDB: {error}", stacklevel=2)
        finally:
            try:
                shutil.rmtree(root)
            except OSError as error:
                warnings.warn(f"Could not remove DuckDB scratch {root}: {error}", stacklevel=2)


class Batches:
    """Arrow batches pulled by DuckDB's threads; keeps the source's error.

    DuckDB reports a failure inside the stream as its own error, with the
    Python exception flattened into text. Keeping the original lets the
    caller raise it as itself (a refusal stays a ValueError). `check` runs
    after each block is read: the input's identity, as `text_process` checks.
    """

    def __init__(self, blocks, *, check=None, stats=None):
        self.blocks, self.check, self.stats, self.error = blocks, check, stats, None

    def __iter__(self):
        try:
            for batch in self.blocks:
                if self.check is not None:
                    self.check()
                if self.stats is not None:
                    self.stats["batches"] = self.stats.get("batches", 0) + 1
                    self.stats["max_rows"] = max(self.stats.get("max_rows", 0), batch.num_rows)
                    self.stats["max_bytes"] = max(self.stats.get("max_bytes", 0), batch.nbytes)
                yield batch
                del batch
        except BaseException as error:
            self.error = error
            raise


def copy(con, schema, batches, line, header, temp, *, gzipped):
    """Write one text column named `header` (the file's first line)."""
    import duckdb
    import pyarrow as pa

    con.register("jt_source", pa.RecordBatchReader.from_batches(schema, iter(batches)))
    try:
        con.execute(
            f"COPY (SELECT {line} AS {identifier(header)} FROM jt_source) TO {literal(temp)} "
            f"(FORMAT csv, HEADER true, QUOTE '', ESCAPE '', "
            f"COMPRESSION {'gzip' if gzipped else 'none'})")
    except duckdb.Error as error:
        if batches.error is not None:
            raise batches.error from error
        raise
    finally:
        con.unregister("jt_source")


# ---------------------------------------------------------------------------
# dataframe to CSV


class Column:
    """How one dataframe column reaches DuckDB: Arrow type, reader, SQL."""

    def __init__(self, arrow_type, read, sql):
        self.arrow_type, self.read, self.sql = arrow_type, read, sql


def _values_column(values, mask, formats):
    """A plain dataset, or a masked group's `values` and `mask`."""
    import pyarrow as pa

    if len(values.shape) != 1:
        raise ValueError(f"{values.name} is not one-dimensional; adata flattens it.")
    kind, size = values.dtype.kind, values.dtype.itemsize
    sql = arrow_type = None
    if kind in TEXT_KINDS:
        arrow_type, sql = pa.string(), "jt_csv({})"
    elif kind == "b":
        arrow_type, sql = pa.bool_(), "jt_bool({})"
    elif kind in "iu":
        arrow_type, sql = pa.from_numpy_dtype(values.dtype), "CAST({} AS VARCHAR)"
    elif kind == "f" and size == 8 and formats.get("float64"):
        arrow_type, sql = pa.float64(), "jt_f64({})"
    elif kind == "f" and size < 8 and formats.get(f"numpy{size * 8}"):
        arrow_type, sql = pa.string(), "{}"
    python = sql is None  # a probe that failed, or another kind (complex, dates)

    def read(lo, hi):
        block = read_block(values, lo, hi)
        absent = None if mask is None else np.asarray(mask[lo:hi], dtype=bool)
        if python:
            return pa.array(_format_values(block), type=pa.string(), mask=absent)
        if kind == "f" and size < 8:
            return pa.array(block.astype(str), type=pa.string(), mask=absent)
        if kind in TEXT_KINDS:
            return pa.array(block, type=pa.string(), mask=absent)
        return pa.array(block, type=arrow_type, mask=absent)

    return Column(pa.string() if python else arrow_type, read, "jt_csv({})" if python else sql)


def _categorical_column(codes, labels):
    import pyarrow as pa

    total = int(labels.shape[0])
    kept = None
    if total <= LABELS_KEPT:
        kept = pa.array(decode_str_array(read_whole(labels)).reshape(-1), type=pa.string())

    def read(lo, hi):
        found = np.asarray(codes[lo:hi], dtype=np.int64)
        valid = (found >= 0) & (found < total)
        if kept is not None:
            index, dictionary = np.where(valid, found, 0), kept
        else:
            # Only the labels this block uses, never the whole dictionary.
            used = np.unique(found[valid])
            raw = np.asarray(labels[used]) if used.size else np.array([], dtype=object)
            dictionary = pa.array(decode_str_array(raw), type=pa.string())
            index = np.searchsorted(used, np.where(valid, found, used[0] if used.size else 0))
        return pa.DictionaryArray.from_arrays(
            pa.array(index.astype(np.int32), mask=~valid), dictionary)

    return Column(pa.dictionary(pa.int32(), pa.string()), read, "jt_csv({})")


def frame_column(frame, name, rows, formats):
    """The reader and SQL for one column, laid out as adata reads it."""
    if name not in frame:
        raise RuntimeError(f"Column {name!r} not found in group {getattr(frame, 'name', '?')!r}")
    obj = frame[name]
    if element_len(obj) != rows:
        raise ValueError(f"Column {name!r} has {element_len(obj)} rows, not the index's {rows}.")
    if is_dataset(obj):
        if "categories" in obj.attrs:
            return _categorical_column(obj, categories_dataset(obj, frame))
        return _values_column(obj, None, formats)
    if is_group(obj):
        encoding = spec.encoding_type(obj)
        if encoding == spec.CATEGORICAL or (encoding is None and "codes" in obj):
            return _categorical_column(obj["codes"], categories_dataset(obj, frame))
        if encoding in spec.MASKED_TYPES or (encoding is None and "values" in obj and "mask" in obj):
            return _values_column(obj["values"], obj["mask"], formats)
        raise ValueError(f"Unsupported group encoding {encoding!r} for element {getattr(obj, 'name', '?')!r}.")
    raise TypeError(f"Unsupported element type: {type(obj)}")


def csv_plan(root, path, chunk, formats):
    """The header line, the batches' schema, their source and the line's SQL."""
    import pyarrow as pa

    group = _resolve(root, path)
    if not is_group(group):
        raise ValueError(f"'{path}' is not a group and cannot be exported as CSV.")
    try:
        index, index_name = resolve_index(group)
    except KeyError as error:
        raise ValueError(f"'{path}' is not a dataframe: it has no index.") from error
    if isinstance(index_name, bytes):
        index_name = index_name.decode("utf-8")
    rows = element_len(index)
    names = [index_name] + [name for name in dataframe_columns(group, index_name) if name != index_name]
    columns = [frame_column(group, name, rows, formats) for name in names]
    text = io.StringIO(newline="")
    csv.writer(text, lineterminator="\n").writerow(names)
    header = text.getvalue()[:-1]
    schema = pa.schema([(f"c{i}", column.arrow_type) for i, column in enumerate(columns)])
    fields = [f"COALESCE({column.sql.format(f'c{i}')}, '')" for i, column in enumerate(columns)]
    # Python's csv quotes a row's only field when it is empty, so that the
    # line is not blank; with two or more fields an empty one stays bare.
    line = f"CASE WHEN {fields[0]} = '' THEN '\"\"' ELSE {fields[0]} END" if len(fields) == 1 \
        else " || ',' || ".join(fields)

    def blocks():
        for lo in range(0, rows, chunk):
            hi = min(lo + chunk, rows)
            yield pa.record_batch([column.read(lo, hi) for column in columns], schema=schema)

    return header, schema, blocks(), line


# ---------------------------------------------------------------------------
# sparse matrix to Matrix Market


def major_blocks(pointer, chunk):
    """`adata export sparse`'s blocks: (lo, hi, pointers lo..hi), in order.

    At most `chunk` majors and about `mtx.EXPORT_BLOCK_ENTRIES` entries,
    and one major at least, exactly as `mtx._major_blocks` cuts them; the
    pointers are read a window at a time rather than all at once.
    """
    majors = pointer.shape[0] - 1
    start, window = 0, np.zeros(1, dtype=np.int64)
    lo = 0
    while lo < majors:
        stop = min(lo + chunk, majors)
        if stop > start + window.size - 1:
            start = lo
            window = np.asarray(pointer[lo:min(lo + max(chunk, POINTER_WINDOW), majors) + 1], dtype=np.int64)
        pointers = window[lo - start:stop - start + 1]
        if np.any(np.diff(pointers) < 0):
            raise ValueError("The sparse pointer is not monotonic.")
        hi = int(np.searchsorted(pointers, pointers[0] + mtx.EXPORT_BLOCK_ENTRIES, side="right")) - 1
        hi = lo + min(max(hi, 1), stop - lo)
        yield lo, hi, pointers[:hi - lo + 1]
        lo = hi


def whole(values):
    """Whether adata writes this block's float values as integers."""
    return bool(np.isfinite(values).all() and (np.abs(values) < 2 ** 53).all()
                and np.array_equal(values, np.trunc(values)))


def mtx_plan(root, path, chunk, formats):
    import pyarrow as pa

    group = _resolve(root, path)
    if not is_group(group):
        raise ValueError("MTX export requires a CSR/CSC matrix group (not a dataset).")
    encoding = _get_encoding_type(group)
    if encoding not in (spec.CSR_MATRIX, spec.CSC_MATRIX):
        raise ValueError(f"Target group encoding-type is {encoding!r}; expected 'csr_matrix' or 'csc_matrix'.")
    if not all(is_dataset(group.get(key)) for key in ("data", "indices", "indptr")):
        raise ValueError("Sparse matrix group must contain datasets: data, indices, indptr")
    matrix = describe(group)
    mtx.check_sparse(matrix)
    text = io.BytesIO()
    mtx.write_header(text, field=mtx.mtx_field(matrix.dtype), n_rows=matrix.shape[0],
                     n_cols=matrix.shape[1], nnz=matrix.nnz, comments=["% generated by adata-cli"])
    header = text.getvalue().decode("utf-8")[:-1]

    kind = np.dtype(matrix.dtype).kind
    floating = kind == "f"
    narrow = floating and np.dtype(matrix.dtype).itemsize <= 4
    pattern = "%.9g" if narrow else "%.17g"
    python = floating and not formats.get(pattern)
    if python:
        value_type, value = pa.string(), "v"
    elif floating:
        value_type = pa.float32() if narrow else pa.float64()
        value = f"CASE WHEN w THEN CAST(CAST(v AS BIGINT) AS VARCHAR) ELSE jt_g(v, '{pattern}') END"
    elif kind == "b":
        value_type, value = pa.bool_(), "CAST(CAST(v AS TINYINT) AS VARCHAR)"
    else:
        value_type, value = pa.from_numpy_dtype(matrix.dtype), "CAST(v AS VARCHAR)"
    schema = pa.schema([("r", pa.int64()), ("c", pa.int64()), ("v", value_type), ("w", pa.bool_())])
    line = f"CAST(r + 1 AS VARCHAR) || ' ' || CAST(c + 1 AS VARCHAR) || ' ' || {value}"
    csr = spec.encoding_type(group) == spec.CSR_MATRIX

    def blocks():
        indices, data = group["indices"], group["data"]
        for lo, hi, pointers in major_blocks(group["indptr"], chunk):
            start, end = int(pointers[0]), int(pointers[-1])
            if end <= start:
                continue
            minor = np.asarray(indices[start:end], dtype=np.int64)
            values = np.asarray(data[start:end])
            major = np.repeat(np.arange(lo, hi, dtype=np.int64), np.diff(pointers))
            rows, cols = (major, minor) if csr else (minor, major)
            flag = whole(values) if floating else False
            if python:
                values = (values.astype(np.int64).astype(str) if flag
                          else np.array([pattern % v for v in values.tolist()], dtype=object))
            elif values.dtype == np.float16:
                values = values.astype(np.float32)  # exact: DuckDB has no half float
            yield pa.record_batch([pa.array(rows), pa.array(cols), pa.array(values, type=value_type),
                                   pa.array(np.full(rows.size, flag))], schema=schema)

    return header, schema, blocks(), line


# ---------------------------------------------------------------------------
# a run


def run(source, path, target, *, mode="csv", threads=4, chunk=None, memory_limit="512MiB",
        max_temp="8GiB", space_check=True, stats=None, report=None):
    """Write `path` of `source` to `target` as adata's CSV or Matrix Market."""
    source, target = Path(source), Path(target)
    check_output(target, [source], store=False)
    if not source.is_file():
        raise ValueError("The DuckDB text probe accepts HDF5 files only.")
    if mode not in ("csv", "mtx"):
        raise ValueError("Use csv or mtx mode.")
    chunk = (10_000 if mode == "csv" else 1_000) if chunk is None else chunk
    if chunk < 1:
        raise ValueError("Use a positive chunk.")
    threads = workers.thread_count(threads)
    expected = stamp(source)
    gzipped = target.suffix == ".gz"
    with staged_outputs([target]) as (temp,):
        check_free_space(target, lambda: 4 * disk_size(source), check=space_check)
        with open_store(source, "r", require_anndata=False) as store, \
                duck(target, threads=threads, memory_limit=memory_limit, max_temp=max_temp) as con:
            unchanged(source, expected)
            wanted = ["float64"] if mode == "csv" else ["%.17g", "%.9g"]
            formats = calibrate(con, wanted)
            if mode == "csv":
                formats.update(numpy32=numpy_text(np.float32), numpy16=numpy_text(np.float16))
            if report is not None:
                import duckdb

                failed = ", ".join(name for name, ok in formats.items() if not ok)
                report(f"DuckDB {duckdb.__version__}; {threads} threads; memory limit {memory_limit}; "
                       + (f"per-value Python text, as a faster formatter disagreed with adata: {failed}"
                          if failed else "every number formatter agrees with adata's"))
            plan = csv_plan if mode == "csv" else mtx_plan
            header, schema, blocks, line = plan(store.root, path, chunk, formats)
            batches = Batches(blocks, check=lambda: unchanged(source, expected), stats=stats)
            copy(con, schema, batches, line, header, temp, gzipped=gzipped)
            unchanged(source, expected)
    return target


# ---------------------------------------------------------------------------
# equivalence


@contextmanager
def open_text(path):
    """A file's text as bytes, inflated if it is gzipped (by its magic)."""
    with open(path, "rb") as raw:
        magic = raw.read(2)
        raw.seek(0)
        if magic == GZIP_MAGIC:
            with gzip.open(raw, "rb") as inflated:
                yield inflated
        else:
            yield raw


def digest(path, block=CHECK_BLOCK):
    """SHA-256 and length of a file's (inflated) text, a block at a time."""
    hasher, size = hashlib.sha256(), 0
    with open_text(path) as stream:
        while data := stream.read(block):
            hasher.update(data)
            size += len(data)
    return hasher.hexdigest(), size


def compare(candidate, reference, block=CHECK_BLOCK):
    """Compare two outputs' (inflated) text a block at a time.

    Holds two blocks, whatever the files' sizes. Reports the first byte and
    line that differ, with that line from each file (up to 200 bytes, and
    only as far as the current blocks reach).
    """
    offset, line, start = 0, 1, b""  # start: the current line so far, as both files have it
    with open_text(candidate) as left, open_text(reference) as right:
        while True:
            a, b = left.read(block), right.read(block)
            if a != b:
                at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                line += a.count(b"\n", 0, at)
                cut = a.rfind(b"\n", 0, at)
                head = (a[cut + 1:at] if cut >= 0 else start + a[:at])[-100:]

                def excerpt(data):
                    end = data.find(b"\n", at)
                    return (head + data[at:end if end >= 0 else len(data)])[:200].decode("utf-8", "replace")

                return {"equal": False, "first_difference": offset + at, "line": line,
                        "candidate": excerpt(a), "reference": excerpt(b)}
            if not a:
                return {"equal": True, "bytes": offset}
            offset += len(a)
            line += a.count(b"\n")
            cut = a.rfind(b"\n")
            start = (start + a if cut < 0 else a[cut + 1:])[-100:]


def identity(path):
    info = Path(path).stat()
    return {"path": str(path), "bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
            "inode": info.st_ino}


def check(candidate, reference, *, reference_digest=None, block=CHECK_BLOCK):
    """Whether `candidate` holds the same text as `reference`; see `compare`."""
    if not Path(candidate).is_file():
        return {"equal": False, "error": "no output"}
    if reference_digest is not None:
        found, size = digest(candidate, block)
        if found == reference_digest:
            return {"equal": True, "bytes": size, "sha256": found}
    return compare(candidate, reference, block)


def record(result, *, measurement=None, values=(), input_path=None, results=None):
    """One row: a measure_tree row, `key=value` settings and the check."""
    row = {}
    if measurement is not None:
        lines = Path(measurement).read_text().splitlines()
        row.update(json.loads(lines[-1]) if lines else {"exit": None, "error": "not measured"})
    for item in values:
        key, _, value = item.partition("=")
        row[key] = int(value) if value.isdigit() else value
    if input_path is not None:
        row["input"] = identity(input_path)
    row["equivalence"] = result
    row["accepted"] = bool(result.get("equal") and row.get("exit", 0) == 0 and row.get("rss_complete", True))
    if results is not None:
        with Path(results).open("a") as output:
            output.write(json.dumps(row) + "\n")
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("csv", "mtx"):
        sub = commands.add_parser(mode)
        sub.add_argument("source", type=Path)
        sub.add_argument("path")
        sub.add_argument("--output", "-o", type=Path, required=True)
        sub.add_argument("--threads", type=int, default=4)
        sub.add_argument("--chunk", type=int, default=None,
                         help="rows (csv, default 10000) or majors (mtx, default 1000) per block")
        sub.add_argument("--memory-limit", default="512MiB")
        sub.add_argument("--max-temp-size", default="8GiB")
        sub.add_argument("--no-space-check", action="store_true")
    sub = commands.add_parser("check", help="compare an output with adata's, inflating gzip")
    sub.add_argument("candidate", type=Path)
    sub.add_argument("reference", type=Path)
    sub.add_argument("--reference-digest", help="the reference's sha256 (from `digest`), to skip reading it")
    sub.add_argument("--measurement", type=Path, help="a measure_tree.py row to merge")
    sub.add_argument("--set", dest="values", action="append", default=[], metavar="KEY=VALUE")
    sub.add_argument("--input", type=Path, help="record this input's path, size and mtime")
    sub.add_argument("--results", type=Path, help="append the row to this JSONL file")
    sub = commands.add_parser("digest", help="print the sha256 of a file's (inflated) text")
    sub.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "digest":
        print(digest(args.path)[0])
        return 0
    if args.mode == "check":
        result = check(args.candidate, args.reference, reference_digest=args.reference_digest)
        row = record(result, measurement=args.measurement, values=args.values,
                     input_path=args.input, results=args.results)
        print(json.dumps(row))
        return 0 if result["equal"] else 1
    run(args.source, args.path, args.output, mode=args.mode, threads=args.threads, chunk=args.chunk,
        memory_limit=args.memory_limit, max_temp=args.max_temp_size,
        space_check=not args.no_space_check, report=lambda text: print(text, file=sys.stderr))
    return 0


if __name__ == "__main__":
    sys.exit(main())
