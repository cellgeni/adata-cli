"""Tests for the obs/var predicate language."""

from __future__ import annotations

import numpy as np
import pytest

from adata.core.query import MAX_NESTING, Column, QueryError, compile_query, referenced_columns

pd = pytest.importorskip("pandas")

COLUMNS = {
    "cluster": ["A", "B", "A", "C"],
    "n_counts": ["10", "200", "30", "4000"],
    "flag": ["True", "False", "True", "False"],
}


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("cluster == A", [True, False, True, False]),
        ("cluster != A", [False, True, False, True]),
        ("cluster in A,B", [True, True, True, False]),
        ("cluster not in A", [False, True, False, True]),
        ("n_counts > 100", [False, True, False, True]),
        ("n_counts >= 30", [False, True, True, True]),
        ("n_counts < 30", [True, False, False, False]),
        ("n_counts <= 30", [True, False, True, False]),
        ("flag == True", [True, False, True, False]),
        ("cluster == A and n_counts > 20", [False, False, True, False]),
        ("cluster == C or n_counts < 20", [True, False, False, True]),
        ("not cluster == A", [False, True, False, True]),
        ("(cluster == A or cluster == C) and n_counts > 20", [False, False, True, True]),
    ],
)
def test_predicates(expr, expected):
    assert compile_query(expr)(COLUMNS).tolist() == expected


def test_quoted_values_allow_spaces():
    columns = {"label": ["cell type A", "other"]}
    assert compile_query('label == "cell type A"')(columns).tolist() == [True, False]


def test_parenthesised_value_list():
    assert compile_query("cluster in (A, C)")(COLUMNS).tolist() == [
        True,
        False,
        True,
        True,
    ]


def test_referenced_columns_ignores_values():
    assert referenced_columns("cluster == A and n_counts > 5") == [
        "cluster",
        "n_counts",
    ]
    assert referenced_columns("cluster in A,B") == ["cluster"]


def test_unknown_column_is_reported():
    with pytest.raises(QueryError, match="nope"):
        compile_query("nope == 1")(COLUMNS)


def test_ordering_operator_needs_a_number():
    with pytest.raises(QueryError, match="needs a number"):
        compile_query("cluster > abc")(COLUMNS)


def test_unparseable_numbers_do_not_match():
    """A non-numeric entry is simply excluded rather than raising."""
    columns = {"x": ["1", "not-a-number", "3"]}
    assert compile_query("x > 0")(columns).tolist() == [True, False, True]


def test_empty_query_rejected():
    with pytest.raises(QueryError):
        compile_query("   ")


def test_unbalanced_parentheses_rejected():
    with pytest.raises(QueryError):
        compile_query("(cluster == A")


# ---------------------------------------------------------------------------
# value lists (F012)


CELL_TYPES = [
    "CD4-positive, alpha-beta T cell",
    "B cell",
    "CD8-positive, alpha-beta T cell",
    "alpha-beta T cell",
]


@pytest.mark.parametrize(
    "expr",
    [
        'ct in ("CD4-positive, alpha-beta T cell", "B cell")',
        "ct in ('CD4-positive, alpha-beta T cell','B cell')",
        'ct in ("CD4-positive, alpha-beta T cell" "B cell")',
        'ct in "CD4-positive, alpha-beta T cell", "B cell"',
    ],
)
def test_a_quoted_label_with_a_comma_is_one_label(expr):
    """F012: `in` split every value at its commas, quoted or not, so
    `"CD4-positive, alpha-beta T cell"` became `CD4-positive` and
    `alpha-beta T cell`: the CD4 cells were missed and the plain
    `alpha-beta T cell` rows matched instead, with exit 0."""
    wanted = pd.Series(CELL_TYPES).isin(["CD4-positive, alpha-beta T cell", "B cell"])
    assert compile_query(expr)({"ct": CELL_TYPES}).tolist() == wanted.tolist()
    negated = expr.replace(" in ", " not in ", 1)
    assert compile_query(negated)({"ct": CELL_TYPES}).tolist() == (~wanted).tolist()


@pytest.mark.parametrize(
    "expr", ["cluster in A,C", "cluster in A, C", "cluster in (A,C)", "cluster in (A C)"]
)
def test_bare_words_in_a_list_are_still_separated_by_commas(expr):
    wanted = pd.Series(COLUMNS["cluster"]).isin(["A", "C"])
    assert compile_query(expr)(COLUMNS).tolist() == wanted.tolist()


def test_a_quoted_empty_label_can_be_listed():
    """Quoted values are taken literally, so `""` is a label in a list, as
    it is after `==`; it used to be dropped as an empty item."""
    labels = ["", "a", "b"]
    assert compile_query('x in ("", a)')({"x": labels}).tolist() == [True, True, False]


def test_an_unquoted_comma_after_equality_asks_for_quotes():
    with pytest.raises(QueryError, match="quote"):
        compile_query("ct == CD4-positive, alpha-beta")


# ---------------------------------------------------------------------------
# operators without spaces (F119)

TYPED = {
    "n_counts": np.array([10, 200, 30, 4000], dtype=np.int64),
    "cluster": np.array(["A", "B", "A", "C"]),
}
FRAME = pd.DataFrame(TYPED)


@pytest.mark.parametrize(
    "expr",
    [
        "n_counts>100",
        "n_counts>=30",
        "n_counts<30",
        "n_counts<=-1",
        "cluster==A",
        "cluster!=A",
        "cluster==A and n_counts>20",
        "(cluster==A or cluster==C)and n_counts>20",
        "not(n_counts>=200)",
    ],
)
def test_operators_need_no_spaces_around_them(expr):
    """F119: a bare word ran up to the next space, so `n_counts>1000` was
    one word and the query failed with 'Unexpected end of query.', which
    gave no hint that spaces were needed. pandas reads these the same way."""
    wanted = FRAME.eval(expr.replace("==A", "=='A'").replace("==C", "=='C'")
                        .replace("!=A", "!='A'"))
    assert compile_query(expr)(TYPED).tolist() == wanted.tolist()


@pytest.mark.parametrize("expr,hint", [("cluster = A", "=="), ("n_counts =< 3", "=="),
                                       ("n_counts ! 3", "!=")])
def test_a_lone_equals_or_bang_says_which_operators_there_are(expr, hint):
    with pytest.raises(QueryError, match=f"Unknown operator.*{hint}"):
        compile_query(expr)


def test_an_unclosed_quote_is_reported_as_one():
    with pytest.raises(QueryError, match="quote"):
        compile_query('cluster == "A')


# ---------------------------------------------------------------------------
# numbers and booleans compare by value (F120)

VALUES = pd.DataFrame(
    {
        "total_counts": np.array([0, 1000, 2.5, 0], dtype=np.float32),
        "pct_mt": np.array([0.1, 0.3, 0.1, 0.7], dtype=np.float32),
        "n_genes": np.array([0, 3, 7, 0], dtype=np.int32),
        "is_doublet": np.array([True, False, False, True]),
        "score": np.array([1.0, np.nan, 2.0, np.nan]),
        "small": np.array([1, 2, 3, 4], dtype=np.int8),
    }
)
COLUMN_CHUNK = {name: Column(VALUES[name].to_numpy()) for name in VALUES}


@pytest.mark.parametrize(
    "expr,pandas_expr",
    [
        ("total_counts != 0", None),
        ("total_counts == 0", None),
        ("total_counts == 1000", None),
        ("total_counts == 1e3", "total_counts == 1000"),
        ("total_counts > 0", None),
        ("pct_mt == 0.1", None),
        ("pct_mt <= 0.1", None),
        ("pct_mt > 0.1", None),
        ("n_genes != 0", None),
        ("n_genes == 3.0", None),
        ("n_genes < 2.5", None),
        ("n_genes in (0, 7)", "n_genes in [0, 7]"),
        ("n_genes not in 0,7", "n_genes not in [0, 7]"),
        ("is_doublet == true", "is_doublet == True"),
        ("is_doublet == TRUE", "is_doublet == True"),
        ("is_doublet != true", "is_doublet != True"),
        ("is_doublet == False", None),
        ("is_doublet == 1", "is_doublet == True"),
        ("is_doublet in (false)", "is_doublet == False"),
        ("score != 1", None),
        ("score >= 1", None),
        ("small == 1000", None),
        ("small < 1000", None),
        ("small > -1000", None),
    ],
)
def test_numbers_and_booleans_compare_by_value_as_pandas_does(expr, pandas_expr):
    """F120: equality compared each value's repr with the text typed, so
    `total_counts != 0` kept the zeros of a float32 column (0.0 is not
    '0'), `is_doublet == true` matched nothing, and float32 values of 0.1
    missed `pct_mt <= 0.1` because they were widened to 0.10000000149011612
    first. Values now compare at the column's dtype, as pandas compares them."""
    wanted = VALUES.eval(pandas_expr or expr)
    assert compile_query(expr)(COLUMN_CHUNK).tolist() == wanted.tolist()


def test_nan_selects_the_missing_values_of_a_number_column():
    """A missing number (NaN, or masked in a nullable column) equals no
    value, so `!=` keeps it as pandas does, and `== nan` is how to ask for it."""
    masked = Column(np.array([1, 0, 3, 1], dtype=np.int64),
                    missing=np.array([False, True, False, False]))
    chunk = dict(COLUMN_CHUNK, masked=masked)
    expected = pd.Series(pd.array([1, None, 3, 1], dtype="Int64"))
    query = compile_query
    assert query("score == nan")(chunk).tolist() == VALUES["score"].isna().tolist()
    assert query("score != NaN")(chunk).tolist() == VALUES["score"].notna().tolist()
    assert query("masked == nan")(chunk).tolist() == expected.isna().tolist()
    assert query("masked != 1")(chunk).tolist() == (expected != 1).fillna(True).tolist()
    assert query("masked == 1")(chunk).tolist() == (expected == 1).fillna(False).tolist()
    assert query("masked > 0")(chunk).tolist() == (expected > 0).fillna(False).tolist()
    assert query("masked in (3, nan)")(chunk).tolist() == (
        expected.isin([3]) | expected.isna()
    ).tolist()


@pytest.mark.parametrize(
    "expr,message",
    [
        ("total_counts == abc", "holds numbers"),
        ("n_genes in (1, two)", "holds numbers"),
        ("is_doublet == yes", "true or false"),
        ("total_counts == 1_000", "holds numbers"),
    ],
)
def test_a_value_that_is_not_of_the_columns_type_is_refused(expr, message):
    """`!=` with a typo used to keep every row; it is refused instead."""
    with pytest.raises(QueryError, match=message):
        compile_query(expr)(COLUMN_CHUNK)


def test_a_keyword_is_a_value_where_a_value_belongs():
    """Review of #94: with commas made separate tokens, `OR` in
    `state in (OR, WA)` read as the keyword, where main had read `OR,` as a
    word: US state codes OR and IN were refused."""
    states = {"state": ["OR", "WA", "CA", "IN"]}
    wanted = pd.Series(states["state"]).isin(["OR", "WA", "IN"])
    for expr in ("state in (OR, WA, IN)", "state in OR,WA,IN", "state in (OR WA IN)"):
        assert compile_query(expr)(states).tolist() == wanted.tolist()
    assert compile_query("state == OR or state == IN")(states).tolist() == [True, False, False, True]


# ---------------------------------------------------------------------------
# F206: long and deep queries


@pytest.mark.parametrize("terms", [2, 1_200, 5_000])
def test_a_query_of_thousands_of_terms_selects_what_pandas_selects(terms):
    """F206: each `or` and `and` wrapped the predicate so far in one more
    function, so a generated query of about 1,000 terms failed with
    "maximum recursion depth exceeded". The terms of a chain are now one
    list, evaluated in a loop, and a run of `not` is counted, not nested."""
    frame = pd.DataFrame({"k": np.arange(3 * terms), "t": np.arange(3 * terms) % 7})
    wanted = list(range(0, 2 * terms, 2))
    columns = {"k": frame["k"].to_numpy(), "t": frame["t"].to_numpy()}

    either = " or ".join(f"k == {v}" for v in wanted)
    assert compile_query(either)(columns).tolist() == frame["k"].isin(wanted).tolist()
    neither = " and ".join(f"k != {v}" for v in wanted)
    assert compile_query(neither)(columns).tolist() == (~frame["k"].isin(wanted)).tolist()
    mixed = " or ".join(f"k == {v} and t != 3" for v in wanted)
    assert compile_query(mixed)(columns).tolist() == (frame["k"].isin(wanted) & (frame["t"] != 3)).tolist()
    for count in (terms, terms + 1):
        negated = compile_query("not " * count + "k == 4")(columns)
        expected = frame["k"] != 4 if count % 2 else frame["k"] == 4
        assert negated.tolist() == expected.tolist()


def test_parentheses_nested_too_deep_are_refused_as_a_query_error():
    """F206: about 330 nested parentheses ran the parser out of Python's
    stack, and the command printed "maximum recursion depth exceeded".
    Nesting beyond MAX_NESTING is a QueryError that says what to do; up to
    it, a query selects what pandas does."""
    columns = {"k": np.arange(10)}
    # MAX_NESTING levels in all, the innermost around `k > 7`.
    nested = "(" * (MAX_NESTING - 1) + "k == 3 or (k > 7)" + ")" * (MAX_NESTING - 1)
    assert compile_query(nested)(columns).tolist() == pd.Series(columns["k"]).isin([3, 8, 9]).tolist()
    for depth in (MAX_NESTING + 1, 400, 5_000):
        with pytest.raises(QueryError, match=f"nests parentheses more than {MAX_NESTING} deep"):
            compile_query("(" * depth + "k == 3" + ")" * depth)
    # `not` before each level counts too, without a frame of its own.
    deep_not = "not (" * MAX_NESTING + "k == 3" + ")" * MAX_NESTING
    assert compile_query(deep_not)(columns).tolist() == (pd.Series(columns["k"]) == 3).tolist()


# ---------------------------------------------------------------------------
# F231: a list of numbers


class _Counted(np.ndarray):
    """A column that counts the comparisons made of it whole."""

    comparisons = 0

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if ufunc in (np.equal, np.not_equal, np.less, np.less_equal, np.greater,
                     np.greater_equal):
            _Counted.comparisons += 1
        plain = tuple(np.asarray(x) if isinstance(x, _Counted) else x for x in inputs)
        return getattr(ufunc, method)(*plain, **kwargs)


@pytest.mark.perf
def test_a_list_of_numbers_compares_the_column_once_not_once_a_value(monkeypatch):
    """F231: `x in (...)` on a number column compared the whole column with
    each value of the list in turn, parsing the value again for every
    chunk: 10,000 values over 2,000,000 rows took 6.4 s, 644 times
    `np.isin`. The list is parsed once, however many chunks it meets, and
    matched in one pass, so a list 100 times longer makes no more
    comparisons of the column. pandas' `isin` checks the rows."""
    import adata.core.query as query_module

    parsed = []
    number = query_module._number
    monkeypatch.setattr(query_module, "_number",
                        lambda text: parsed.append(text) or number(text))
    rng = np.random.default_rng(0)
    values = rng.integers(0, 50_000, 200_000)
    missing = rng.random(values.size) < 0.01
    column = Column(values.view(_Counted), missing=missing)
    expected = pd.Series(pd.array(np.where(missing, None, values), dtype="Int64"))

    made = {}
    for k in (10, 1_000):
        wanted = rng.choice(50_000, k, replace=False)
        query = compile_query("x in (" + ", ".join(map(str, wanted)) + ")")
        _Counted.comparisons = 0
        parsed.clear()
        got = query({"x": column})
        made[k] = _Counted.comparisons
        assert got.tolist() == expected.isin(wanted).fillna(False).tolist()
        # A second chunk of the same column parses nothing again.
        query({"x": Column(values[:100].view(_Counted), missing=missing[:100])})
        assert len(parsed) == k, f"{len(parsed)} values parsed for a list of {k}"
    assert made[1_000] == made[10] <= 1, made


@pytest.mark.parametrize(
    "dtype,listed",
    [
        ("float32", "0.1, 16777217, 1e40, -0, nan"),
        ("float16", "70000, 0.1, 2"),
        ("float64", "2.5, inf, 3"),
        ("int8", "300, -129, 4, 1.0, 2.5"),
        ("int64", f"{2**63}, {2**53 + 1}, {float(2**53)}, 7"),
        ("uint64", f"-1, -1.0, {float(2**64)}, 5"),
        ("bool", "true, 0"),
    ],
)
def test_an_in_list_meets_each_value_as_equality_does(dtype, listed):
    """F231 matches the list at once; each value still meets the column as
    `==` meets it, at the column's dtype (numpy is the oracle): float32
    0.1, 16777217 as 16777216, 1e40 as float32 inf, an integer out of an
    integer column's range nowhere, a fraction at float64. A missing value
    is in the list only by `nan`, and `not in` keeps it otherwise."""
    rng = np.random.default_rng(1)
    if dtype == "bool":
        values = rng.random(64) < 0.5
    elif dtype.startswith(("int", "uint")):
        info = np.iinfo(dtype)
        values = rng.integers(max(info.min, -8), min(info.max, 8), 64).astype(dtype)
        values[:2] = [info.max, info.min]
        if dtype == "int64":
            values[2:4] = [2**53, 2**53 + 1]
    else:
        pool = [0.1, 16777216, np.inf, -np.inf, -0.0, 0.0, 2, 2.5, 3, np.nan]
        values = rng.choice(np.array(pool, dtype=np.float64), 64).astype(dtype)
    missing = np.zeros(64, dtype=bool)
    missing[5] = True
    column = Column(values, missing=missing)

    options = [o.strip() for o in listed.split(",")]
    gone = missing | (np.isnan(values) if values.dtype.kind == "f" else False)
    expected = np.zeros(64, dtype=bool)
    for option in options:
        if option == "nan":
            expected |= gone
            continue
        if dtype == "bool":
            target = option == "true"
        else:
            target = int(option) if option.lstrip("+-").isdigit() else float(option)
        with np.errstate(over="ignore", invalid="ignore"):
            expected |= (values == target) & ~gone
    assert compile_query(f"x in ({listed})")({"x": column}).tolist() == expected.tolist()
    assert compile_query(f"x not in ({listed})")({"x": column}).tolist() == (~expected).tolist()
