"""Tests for the streaming CSV table reader (`formats/table.py`).

The oracle is pandas: `pd.read_csv` and then anndata's write, which turns a
text column that repeats a value into a categorical. What anndata reads back
from our dataframe must equal that, value for value and type for type.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import h5py
import numpy as np
import pytest

from adata.formats import table
from adata.formats.table import scan_table, write_table

ad = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")
from anndata.io import read_elem  # noqa: E402


def test_scan_callbacks_keep_composite_key_lexemes_in_the_first_pass(tmp_path):
    path = tmp_path / "keys.csv"
    path.write_text('barcode,sample,value\n007,NA,1\n,sα,2\n"a,b",sα,3\n', encoding="utf-8")
    observed = []

    def rows(header, block):
        assert header == ["barcode", "sample", "value"]
        observed.extend(tuple(row[:2]) for row in block)

    scan = scan_table(path, index="barcode", exclude=("sample",), on_rows=rows, block_bytes=20)
    assert observed == [("007", "NA"), ("", "sα"), ("a,b", "sα")]
    assert [column.name for column in scan.columns] == ["value"]
    assert scan.dtype_of(scan.columns[0]) == "int64"
    assert scan.n_rows == 3


def test_scan_checks_row_width_before_calling_a_composite_key_consumer(tmp_path):
    path = tmp_path / "keys.csv"
    path.write_text("id,sample,value\na,s,1\nb,s\n")

    def rows(*args):
        pytest.fail("an invalid block reached the key consumer")

    with pytest.raises(ValueError, match="2 fields"):
        scan_table(path, on_rows=rows)


def test_scan_resolves_its_index_and_exclusions_from_the_header(tmp_path):
    path = tmp_path / "keys.csv"
    path.write_text('value,"cell,id",sample\n1,a,s\n2,b,s\n')
    headers = []

    def resolve(header):
        headers.append(header)
        return "cell,id", ("sample",)

    scan = scan_table(path, on_header=resolve, block_bytes=12)
    assert headers and all(header == ["value", "cell,id", "sample"] for header in headers)
    assert scan.index == "cell,id" and [column.name for column in scan.columns] == ["value"]
    assert scan.dtype_of(scan.columns[0]) == "int64"


def test_scan_can_exclude_every_column_from_value_typing(tmp_path):
    path = tmp_path / "keys.csv"
    path.write_text("id,sample\na,s\nb,s\nc,t\n")
    seen = []
    scan = scan_table(path, exclude=("sample",), on_rows=lambda header, rows: seen.extend(rows), block_bytes=8)
    assert scan.columns == [] and scan.n_rows == 3
    assert seen == [["a", "s"], ["b", "s"], ["c", "t"]]

CSV = """id,count,score,flag,label,note,gappy,empty
c1,3,0.5,True,a,x one,1,
c2,4,1.5,False,b,"x, two",,
c3,5,2,True,a,x three,3,
c4,6,NaN,False,b,x four,NA,
"""


def _write(tmp_path: Path, text: str, name: str = "t.csv", gz: bool = False) -> Path:
    path = tmp_path / name
    data = text.encode()
    path.write_bytes(gzip.compress(data) if gz else data)
    return path


def _expected(path: Path, index: str = "id", rows=None):
    frame = pd.read_csv(path, compression="infer").set_index(index)
    frame.index.name = None
    frame.index = frame.index.astype(str)
    if rows is not None:
        frame = frame.iloc[rows]
    obj = ad.AnnData(obs=frame)
    obj.strings_to_categoricals()
    return obj.obs


def _read_back(tmp_path: Path, scan, **kwargs):
    store = tmp_path / "t.h5"
    with h5py.File(store, "w") as f:
        write_table(f, "obs", scan, **kwargs)
    with h5py.File(store, "r") as f:
        return read_elem(f["obs"])


def _same(got, expected) -> None:
    assert list(got.index) == list(expected.index)
    assert list(got.columns) == list(expected.columns)
    for column in expected.columns:
        a, b = got[column], expected[column]
        if isinstance(b.dtype, pd.CategoricalDtype):
            assert isinstance(a.dtype, pd.CategoricalDtype), column
            assert list(a.cat.categories) == list(b.cat.categories), column
            assert a.isna().tolist() == b.isna().tolist(), column
            assert a.astype(object).fillna("<na>").tolist() == b.astype(object).fillna("<na>").tolist(), column
        else:
            assert a.dtype == b.dtype, (column, a.dtype, b.dtype)
            np.testing.assert_array_equal(a.to_numpy(), b.to_numpy(), column)


@pytest.mark.parametrize("gz", [False, True], ids=["plain", "gzip"])
def test_each_column_is_typed_as_pandas_reads_it(tmp_path, gz):
    path = _write(tmp_path, CSV, name="t.csv.gz" if gz else "t.csv", gz=gz)
    scan = scan_table(path, index="id")
    kinds = {c.name: scan.dtype_of(c) for c in scan.columns}
    assert kinds == {
        "count": "int64", "score": "float64", "flag": "bool", "label": "category",
        "note": "str", "gappy": "float64", "empty": "float64",
    }
    _same(_read_back(tmp_path, scan), _expected(path))


def test_rows_straddling_blocks_are_read_whole(tmp_path):
    rows = ["id,n,label"] + [f"c{i},{i},{'ab'[i % 2]}" for i in range(200)]
    path = _write(tmp_path, "\n".join(rows) + "\n")
    scan = scan_table(path, index="id", block_bytes=7)
    assert scan.n_rows == 200
    _same(_read_back(tmp_path, scan, block_bytes=13), _expected(path))


def test_a_subset_of_rows_is_written_as_anndata_subsets(tmp_path):
    """anndata drops the categories no remaining row uses."""
    path = _write(tmp_path, CSV)
    scan = scan_table(path, index="id", block_bytes=30)
    rows = np.array([1, 3])
    _same(_read_back(tmp_path, scan, rows=rows, block_bytes=30), _expected(path, rows=rows))


def test_select_records_the_rows_holding_a_value(tmp_path):
    scan = scan_table(_write(tmp_path, CSV), index="id", select=("label", "b"), block_bytes=20)
    assert scan.selected.tolist() == [1, 3]


def test_a_text_column_past_the_cap_stays_strings(tmp_path, monkeypatch):
    """Tracking every distinct value would hold the column; past the cap a
    column is written as strings even if some repeat."""
    monkeypatch.setattr(table, "CATEGORY_CAP", 3)
    rows = ["id,label"] + [f"c{i},{'abcde'[i % 5]}" for i in range(20)]
    scan = scan_table(_write(tmp_path, "\n".join(rows) + "\n"), index="id")
    assert scan.dtype_of(scan.columns[0]) == "str"


def test_an_index_column_other_than_the_first_is_taken_out(tmp_path):
    path = _write(tmp_path, CSV)
    scan = scan_table(path, index="label")
    assert [c.name for c in scan.columns] == ["id", "count", "score", "flag", "note", "gappy", "empty"]


@pytest.mark.parametrize(
    "text,message",
    [
        ("id,a\nc1,1\nc2,1,2\n", "t.csv, line 3: 3 fields where the header has 2"),
        ("id,a,a\nc1,1,2\n", "repeats the column 'a'"),
        ("", "is empty"),
        ('id,a\nc1,"open\n', "A quoted field may not span lines"),
    ],
)
def test_a_malformed_table_is_refused(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        scan_table(_write(tmp_path, text), index="id")


def test_a_missing_index_column_is_named(tmp_path):
    with pytest.raises(ValueError, match="no 'bc_wells' column"):
        scan_table(_write(tmp_path, CSV), index="bc_wells")


def test_categories_are_ordered_and_gaps_counted_as_anndata_does(tmp_path):
    """anndata orders categories naturally (A2 before A10), and a column of
    distinct values with one gap is still a categorical whose gap is code -1;
    sorting plainly, and counting the gap as a value, both used to differ."""
    wells = ["A1", "A10", "A2", "B1", "A10", "A2"]
    tags = ["x", "y", "", "z", "w", "v"]
    rows = ["id,well,tag"] + [f"c{i},{w},{t}" for i, (w, t) in enumerate(zip(wells, tags))]
    path = _write(tmp_path, "\n".join(rows) + "\n")
    scan = scan_table(path, index="id")
    got = _read_back(tmp_path, scan)
    assert list(got["well"].cat.categories) == ["A1", "A2", "A10", "B1"]
    assert got["tag"].dtype == "category"
    assert got["tag"].isna().tolist() == [False, False, True, False, False, False]
    _same(got, _expected(path))


def test_natural_order_matches_natsort():
    natsort = pytest.importorskip("natsort")
    from adata.util.names import natural_sorted

    values = [
        "A10", "A2", "a1", "B1", "A1", "x10", "x9", "1.5", "10", "9", "01", "1",
        "", "A", "A01b", "A1b", "GRCh38", "GRCh37", "mm10", "s10_r2", "s2_r10",
    ]
    assert natural_sorted(values) == natsort.natsorted(sorted(values))


def test_a_file_with_no_header_line_reads_with_the_names_given(tmp_path):
    """Space Ranger 1 writes `tissue_positions_list.csv` with no header."""
    body = "AAAC-1,1,0,0,1251,1210\nAAAG-1,0,1,1,1260.5,-30\nAAAT-1,1,2,0,1270,1300\n"
    names = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]
    path = _write(tmp_path, body)

    got = _read_back(tmp_path, scan_table(path, names=names, block_bytes=16))

    expected = pd.read_csv(path, header=None, names=names).set_index("barcode")
    expected.index.name = None
    _same(got, expected)
    assert table.read_small_table(path, names=names)[1][0][0] == "AAAC-1"


def test_on_index_sees_every_index_value_once_and_in_order(tmp_path):
    path = _write(tmp_path, CSV)
    seen = []

    scan_table(path, on_index=seen.extend, block_bytes=24)

    assert seen == ["c1", "c2", "c3", "c4"]


def test_without_distinct_values_columns_are_typed_the_same(tmp_path):
    """An analysis projection's scan kept every distinct value of every
    column as a string, up to the cap: some 60 MB for a PCA's ten columns,
    for categories a table of numbers never has."""
    path = _write(tmp_path, CSV)
    tracked, untracked = scan_table(path, index="id"), scan_table(path, index="id", distinct=False)

    # Numbers, booleans and an empty column as before; text, with no
    # categories, stays strings.
    expected = ["str" if c.kind == "text" else tracked.dtype_of(c) for c in tracked.columns]
    assert [untracked.dtype_of(c) for c in untracked.columns] == expected
    assert expected == ["int64", "float64", "bool", "str", "str", "float64", "float64"]
    assert all(c.seen is None for c in untracked.columns)


def test_without_distinct_values_booleans_with_gaps_are_not_categories(tmp_path):
    """They were typed category with no categories to write, so every
    value would have been written as missing."""
    path = _write(tmp_path, "id,flag\nc1,True\nc2,\nc3,False\n")
    assert scan_table(path, index="id").dtype_of(scan_table(path, index="id").columns[0]) == "category"
    untracked = scan_table(path, index="id", distinct=False)
    assert untracked.dtype_of(untracked.columns[0]) == "str"


#: Values pandas' C parser reads as a number, or does not. Python's `int()`
#: and `float()` accept some it does not: `1_1` is 11 to `int()`.
LITERALS = [
    "1_1", "1_0.5", "11_0", "٣", "١", "0x10", "1d5", "1e", "e5", "-", "+", ".",
    "1.5.", "NAN", "+nan", "1 2", "inF", "True ", " NA",
    " 1", "1 ", "\t1", "+1", "-0", "01", "1.", ".5", "1e5", "1E+5", "1.e5",
    "-.5e-3", "inf", "-Infinity", "iNfInItY", "1e500", " inf", "-inf ", "+inf",
    "1" * 5000,
]


@pytest.mark.parametrize("literal", LITERALS, ids=lambda v: repr(v)[:24])
def test_a_value_is_a_number_only_when_pandas_reads_one(tmp_path, literal):
    """F020: typing by `int()` and `float()` read the label `1_1` as the
    integer 11 (so `1_10` and `11_0` were both 110), and digits of other
    scripts as numbers. pandas reads both as text."""
    path = tmp_path / "t.csv"
    path.write_text(f'id,a\nx,"{literal}"\ny,2\n', encoding="utf-8")
    scan = scan_table(path, index="id")
    expected = pd.read_csv(path)["a"].dtype
    got = scan.dtype_of(scan.columns[0])
    assert got == (str(expected) if expected.kind in "iuf" else "str"), (literal, expected)


def test_python_only_number_literals_stay_the_labels_they_are(tmp_path):
    """F020: `1_1`, `1_10` and `11_0` were stored as 11, 110 and 110."""
    path = _write(
        tmp_path,
        "id,lab,frac,arabic,padded,floats\n"
        "c1,1_1,1_0.5,٣,  1,1.\n"
        "c2,1_10,1.5,1,2 ,.5\n"
        "c3,11_0,2,2,+3,-Infinity\n"
        "c4,2,3,3,-0,1e5\n",
    )
    scan = scan_table(path, index="id")
    got = _read_back(tmp_path, scan)
    assert got["lab"].tolist() == ["1_1", "1_10", "11_0", "2"]
    assert {c.name: scan.dtype_of(c) for c in scan.columns} == {
        "lab": "str", "frac": "str", "arabic": "str", "padded": "int64", "floats": "float64",
    }
    _same(got, _expected(path))


@pytest.mark.parametrize(
    "first,then",
    [("True", "1111"), ("1111", "True"), ("False", "2.555")],
    ids=["bools-then-ints", "ints-then-bools", "bools-then-floats"],
)
def test_a_column_is_typed_from_every_block_not_the_last(tmp_path, first, then):
    """F068: blocks of True/False and then blocks of integers were typed
    int64, because each block narrowed from the kind before it rather than
    from everything seen; writing the True values then crashed.

    Every line is as long, and five fill a block, so the change of kind
    falls between two blocks rather than inside one."""
    width = len(first) + 6
    rows = ["id".ljust(width - 3) + ",a"] + [
        f"c{i:03d},{first if i < 39 else then}" for i in range(79)
    ]
    assert {len(row) for row in rows} == {width - 1}
    path = _write(tmp_path, "\n".join(rows) + "\n")
    index = rows[0].split(",")[0]
    scan = scan_table(path, index=index, block_bytes=5 * width)
    assert scan.dtype_of(scan.columns[0]) == "category"
    _same(_read_back(tmp_path, scan, block_bytes=5 * width), _expected(path, index=index))


def test_whole_numbers_past_int64_are_typed_as_pandas_types_them(tmp_path):
    """F069: they were typed float64, which cannot hold them: 2**63 + 1 was
    stored as 2**63. pandas reads them as uint64, or as text beside a
    negative number."""
    big = 2**63 + 1
    path = _write(
        tmp_path,
        "id,wide,top,signed,gappy,mixed\n"
        f"c1,{big},18446744073709551615,{big},{big},{big}\n"
        f"c2,1,0,-1,,1.5\n"
        f"c3,2,1,-1,{big},2\n",
    )
    scan = scan_table(path, index="id", block_bytes=40)
    assert {c.name: scan.dtype_of(c) for c in scan.columns} == {
        "wide": "uint64", "top": "uint64", "signed": "category",
        "gappy": "category", "mixed": "float64",
    }
    got = _read_back(tmp_path, scan)
    assert got["wide"].tolist() == [big, 1, 2]
    # pandas, falling back to text here, keeps the gap as the string "";
    # everywhere else a gap is missing, and so it is here.
    assert got["gappy"].isna().tolist() == [False, True, False]
    # pandas' default float parser rounds 2**63 + 1 up by 2,048; its exact
    # one agrees with Python's.
    exact = pd.read_csv(path, float_precision="round_trip")["mixed"]
    np.testing.assert_array_equal(got["mixed"].to_numpy(), exact.to_numpy())
    same = ["wide", "top", "signed"]
    _same(got[same], _expected(path)[same])


def test_whole_numbers_past_uint64_are_kept_as_text(tmp_path):
    """F069: they were typed float64 and rounded. pandas holds them as
    Python integers, a column anndata cannot write, so the digits are kept
    as text rather than rounded."""
    huge, low = str(2**64), str(-(2**63) - 1)
    path = _write(tmp_path, f"id,a,b\nc1,{huge},{low}\nc2,1,1\n")
    scan = scan_table(path, index="id")
    assert [scan.dtype_of(c) for c in scan.columns] == ["str", "str"]
    assert pd.read_csv(path)["a"].tolist() == [2**64, 1]
    got = _read_back(tmp_path, scan)
    assert got["a"].tolist() == [huge, "1"] and got["b"].tolist() == [low, "1"]


@pytest.mark.timeout(60)
def test_a_long_block_of_numbers_ending_in_a_word_is_typed_at_once(tmp_path):
    """The number pattern could split "12" two ways, and before giving up on
    a block of whole numbers that ended in a word it tried every split of
    every line: the time doubled with each line, and 40 lines took days."""
    rows = ["id,donor"] + [f"c{i},{10 + i}" for i in range(2_000)] + ["c_last,unknown"]
    path = _write(tmp_path, "\n".join(rows) + "\n")
    scan = scan_table(path, index="id")
    assert scan.dtype_of(scan.columns[0]) == "str"
    _same(_read_back(tmp_path, scan), _expected(path))


def test_a_quoted_newline_does_not_pass_for_two_numbers(tmp_path):
    """A block's values were joined with newlines to be matched at once, so
    "1\n2" read as two whole numbers; the column was typed int64 and
    writing it then failed, half way through replacing obs."""
    path = _write(tmp_path, 'id,a,b\nc0,"1\n2",x\nc1,3,y\nc2,4,x\n')
    scan = scan_table(path, index="id")
    assert scan.dtype_of(scan.columns[0]) == "str"
    assert pd.read_csv(path)["a"].tolist() == ["1\n2", "3", "4"]
    assert _read_back(tmp_path, scan)["a"].tolist() == ["1\n2", "3", "4"]


def _open_store(path: Path, fmt: str, mode: str = "w"):
    """A store of the backend `fmt` names, at `path`."""
    from adata.storage import open_store

    return open_store(path, mode, zarr_format=None if fmt == "h5ad" else int(fmt[-1]))


@pytest.mark.perf
@pytest.mark.parametrize("fmt", ["h5ad", "zarr2", "zarr3"])
@pytest.mark.parametrize("subset", [False, True], ids=["all-rows", "some-rows"])
def test_a_table_is_written_a_whole_chunk_at_a_time(tmp_path, monkeypatch, fmt, subset):
    """F225: `write_table` wrote each block of rows, a megabyte of text,
    straight into arrays in zarr's own chunks, so each chunk was encoded
    once a block: `import dataframe` of 400,000 rows into Zarr v3 encoded
    the index 17 times over and the numbers 3 times, and the codes
    `drop_unused` rewrites for a subset of rows (Parse) were rewritten a
    block at a time too. Every array goes through `RowWriter` now, in
    chunks cut to what it holds, each chunk encoded once a pass. An h5ad's
    columns stay contiguous, as anndata writes them."""
    import adata.storage as storage
    from tests.perf_counters import arrays_in, count_io, encoded_once

    # Units of a few hundred rows, blocks of about ten: many blocks a unit.
    monkeypatch.setattr(storage, "WRITE_UNIT_BYTES", 4 << 10)
    n = 2_000
    rows = ["id,count,frac,label,note"] + [
        f"c{i},{i * 7},{i / 8},{'c' if i == 1 else 'ab'[i % 2]},note {i}" for i in range(n)
    ]
    path = _write(tmp_path, "\n".join(rows) + "\n")
    scan = scan_table(path, index="id")
    picked = np.arange(0, n, 2) if subset else None  # leaves only "a": drop_unused
    store = tmp_path / ("t.h5ad" if fmt == "h5ad" else "t.zarr")
    with _open_store(store, fmt) as out, count_io() as io:
        write_table(out.root, "obs", scan, rows=picked, block_bytes=256)

    with _open_store(store, fmt, "r") as out:
        group = out.root
        written = dict(arrays_in(group["obs"]))
        for key, array in written.items():
            if key.endswith("categories"):
                continue  # written whole, not a block at a time
            name = next(k for k in io.encoded_by_name if k.strip("/") == f"obs/{key}")
            once = encoded_once(array)
            if fmt == "h5ad":
                assert once is None, f"{key} is chunked: an h5ad's columns stay contiguous"
                continue
            # Codes a subset leaves categories unused in are written twice:
            # once as read, once remapped by `drop_unused`.
            passes = 2 if subset and key == "label/codes" else 1
            assert io.encoded_by_name[name] == passes * once, (
                f"obs/{key} encoded {io.encoded_by_name[name] / once:.1f} times its units"
            )
        assert written["_index"].shape == (len(picked) if subset else n,)
        expected = _expected(path, rows=None if picked is None else picked.tolist())
        if fmt != "h5ad":
            # anndata reads a Zarr `string-array` as objects, an h5ad's as str.
            expected = expected.astype(
                {c: object for c in expected.columns if isinstance(expected[c].dtype, pd.StringDtype)}
            )
        _same(read_elem(group["obs"]), expected)


@pytest.mark.perf
@pytest.mark.parametrize("fmt", ["zarr2", "zarr3"])
@pytest.mark.parametrize("repeats", [False, True], ids=["strings", "categorical"])
def test_a_text_column_is_written_a_whole_chunk_at_a_time(tmp_path, monkeypatch, fmt, repeats):
    """F225: `write_text_column`, which the loom import writes its text
    attributes with, wrote each block straight into zarr's own chunks too,
    each chunk encoded once a block. It writes through `RowWriter` now."""
    import zarr

    import adata.storage as storage
    from adata.formats.table import write_text_column
    from tests.perf_counters import count_io, encoded_once

    monkeypatch.setattr(storage, "WRITE_UNIT_BYTES", 4 << 10)
    n = 2_000
    values = [f"t{i % 3}" if repeats else f"text {i}" for i in range(n)]
    store = tmp_path / "t.zarr"
    with _open_store(store, fmt) as out, count_io() as io:
        write_text_column(out.root, "attr", n, lambda: (values[lo : lo + 37] for lo in range(0, n, 37)))
    root = zarr.open_group(str(store), mode="r")
    key = "attr/codes" if repeats else "attr"
    name = next(k for k in io.encoded_by_name if k.strip("/") == key)
    assert io.encoded_by_name[name] == encoded_once(root[key]), (
        f"{key} encoded {io.encoded_by_name[name] / encoded_once(root[key]):.1f} times its units"
    )
    got = read_elem(root["attr"])
    assert list(np.asarray(got, dtype=object)) == values


@pytest.mark.parametrize("change,message", [
    ("grow", r"t.csv changed while it was read: more than 4 rows."),
    ("shrink", r"t.csv changed while it was read: 3 rows, not 4."),
])
def test_a_table_that_changed_after_its_scan_is_refused(tmp_path, change, message):
    """A file that grew after its scan was written past the end of its
    arrays, and failed with h5py's or zarr's own error; it is refused with
    the file's name, as one that shrank already was."""
    path = _write(tmp_path, CSV)
    scan = scan_table(path, index="id")
    lines = CSV.splitlines()
    path.write_text("\n".join(lines + ["c5,7,1,True,a,x five,5,"] if change == "grow" else lines[:-1]) + "\n")
    with h5py.File(tmp_path / "t.h5", "w") as f, pytest.raises(ValueError, match=message):
        write_table(f, "obs", scan)


@pytest.mark.parametrize("given,message", [
    (5, r"Column 'attr' has more than 4 values."),
    (3, r"Column 'attr' has 3 values, not 4."),
])
def test_a_text_column_of_another_length_is_refused(tmp_path, given, message):
    from adata.formats.table import write_text_column

    values = [f"v{i}" for i in range(given)]
    with h5py.File(tmp_path / "t.h5", "w") as f, pytest.raises(ValueError, match=message):
        write_text_column(f, "attr", 4, lambda: (values[lo : lo + 2] for lo in range(0, given, 2)))


@pytest.mark.perf
@pytest.mark.parametrize("fmt", ["zarr2", "zarr3"])
def test_a_wide_table_holds_one_budget_across_its_columns(tmp_path, monkeypatch, fmt):
    """From B10's review of F225's fix: each column's writer held a whole
    unit of its own, up to 8 MiB, with a text value reckoned at 64 bytes
    whatever its width, so a Zarr table held up to 8 MiB a column: 40
    columns of 150,000 distinct values took 624 MB. The writers share
    `WRITE_BUFFER_BYTES` now, as `split`'s outputs do, a text value
    reckoned at its measured width, so a table forty columns wide holds
    no more than one four columns wide."""
    import adata.storage as storage
    from tests.perf_counters import count_allocations

    monkeypatch.setattr(storage, "WRITE_BUFFER_BYTES", 1 << 20)
    n = 5_000

    def measure(width: int) -> int:
        header = "id," + ",".join(f"t{j}" for j in range(width))
        lines = [header] + [
            f"c{i}," + ",".join(f"{j:02d}-{i:06d}-" + "x" * 50 for j in range(width))
            for i in range(n)
        ]
        path = _write(tmp_path, "\n".join(lines) + "\n", name=f"w{width}.csv")
        scan = scan_table(path, index="id")
        store = tmp_path / f"w{width}.zarr"
        with _open_store(store, fmt) as out, count_allocations() as peak:
            write_table(out.root, "obs", scan, block_bytes=64 << 10)
        with _open_store(store, fmt, "r") as out:
            got = read_elem(out.root["obs"])
        assert got.index.tolist() == [f"c{i}" for i in range(n)]
        assert got[f"t{width - 1}"].tolist()[-1] == f"{width - 1:02d}-{n - 1:06d}-" + "x" * 50
        return peak[0]

    narrow, wide = measure(4), measure(40)
    # Whole columns, 5,000 values of 60 characters, would be 0.4 MB each.
    assert wide - narrow < 6 << 20, (
        f"40 columns took {(wide - narrow) / 2**20:.1f} MiB more than 4: each holds a unit of its own"
    )


@pytest.mark.perf
def test_a_table_s_codes_are_cut_to_the_writers_share(tmp_path, monkeypatch):
    """`create_categorical` leaves a categorical's codes in zarr's own
    chunks, which a writer given a share of the table's budget may not
    hold, and then writes them a block at a time, each chunk once a
    block. They are cut to the share where they hold more (B10's review)."""
    import adata.storage as storage
    from tests.perf_counters import count_io, encoded_once

    monkeypatch.setattr(storage, "WRITE_BUFFER_BYTES", 3 << 10)  # 1 KiB each, of 3 writers
    n = 4_000
    rows = ["id,label,count"] + [f"c{i},{'abc'[i % 3]},{i}" for i in range(n)]
    path = _write(tmp_path, "\n".join(rows) + "\n")
    scan = scan_table(path, index="id")
    store = tmp_path / "t.zarr"
    with _open_store(store, "zarr3") as out, count_io() as io:
        write_table(out.root, "obs", scan, block_bytes=256)
    with _open_store(store, "zarr3", "r") as out:
        codes = out.root["obs"]["label"]["codes"]
        assert codes.chunks[0] * codes.dtype.itemsize <= 1 << 10, codes.chunks
        name = next(k for k in io.encoded_by_name if k.strip("/") == "obs/label/codes")
        assert io.encoded_by_name[name] == encoded_once(codes)
        _same(read_elem(out.root["obs"]), _expected(path).astype({"count": "int64"}))
