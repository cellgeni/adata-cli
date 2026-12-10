"""A small predicate language for selecting obs/var rows.

Deliberately not SQL. The point is to express the common filters -- one or two
comparisons on annotation columns -- without pulling a query engine into a tool
whose selling point is streaming with light dependencies. Anything more
involved is better served by exporting to CSV and using duckdb.

Grammar::

    expr    := or_expr
    or_expr := and_expr ( "or" and_expr )*
    and_expr:= term ( "and" term )*
    term    := "not" term | "(" expr ")" | comparison
    comparison := IDENT OP VALUE | IDENT ["not"] "in" LIST
    OP      := == | != | < | <= | > | >=
    LIST    := "(" VALUE ( [","] VALUE )* ")" | VALUE ( "," VALUE )*

A value is a bare word or a quoted string. A bare word ends at a space, a
parenthesis, a comma or an operator character, so `n_counts>1000` is three
tokens; a value holding any of those is quoted, and a quoted value is taken
literally, commas and all.

A column is compared at the type it is stored as. Numbers and booleans
compare by value, at the column's dtype, as pandas compares them: a float32
column meets `0.1` as float32 0.1. A missing number equals no value, so
`!=` keeps it, and `nan` names it. Text compares by its string, and a
missing text entry reads as "". The ordering operators parse text entries
as numbers, and an entry that will not parse does not match.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

_TOKEN = re.compile(
    r"""
    \s*(?:
        (?P<lparen>\()
      | (?P<rparen>\))
      | (?P<comma>,)
      | (?P<op>==|!=|<=|>=|<|>)
      | (?P<word>"[^"]*"|'[^']*'|[^\s()=!<>,"'][^\s()=!<>,]*)
    )
    """,
    re.VERBOSE,
)

_KEYWORDS = {"and", "or", "not", "in"}

_OPERATORS = "==, !=, <, <=, > or >="


class QueryError(ValueError):
    """Raised when a query cannot be parsed or refers to a missing column."""


@dataclass
class Token:
    kind: str
    text: str


def tokenize(expr: str) -> List[Token]:
    tokens: List[Token] = []
    pos = 0
    while pos < len(expr):
        match = _TOKEN.match(expr, pos)
        if match is None:
            rest = expr[pos:].strip()
            if rest == "":
                break
            if rest[0] in "=!":
                raise QueryError(f"Unknown operator at {rest!r}: use {_OPERATORS}.")
            if rest[0] in "\"'":
                raise QueryError(f"Unclosed quote at {rest!r}.")
            raise QueryError(f"Cannot parse query at {rest!r}")
        pos = match.end()
        for kind in ("lparen", "rparen", "comma", "op", "word"):
            text = match.group(kind)
            if text is None:
                continue
            if kind == "word" and text.lower() in _KEYWORDS:
                # The text as typed: where a value belongs, a keyword is
                # one (`state in (OR, WA)`).
                tokens.append(Token(text.lower(), text))
            else:
                tokens.append(Token(kind, text))
            break
    return tokens


def _unquote(text: str) -> str:
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return text


@dataclass
class Column:
    """One chunk of a column, at the type it is stored as.

    `values` holds numbers, booleans or text (numpy `U`). `missing` is True
    where an entry is missing: masked in a nullable column, NaN, or a
    category code of -1; a missing text entry holds "". `text`, where set,
    is how the entries read as text, when that is not `values` rendered by
    `str` (a categorical's numeric categories, as stored).
    """

    values: np.ndarray
    missing: Optional[np.ndarray] = None
    text: Optional[np.ndarray] = None

    def labels(self) -> np.ndarray:
        """The entries as text, as `split` names its outputs."""
        if self.text is not None:
            return self.text
        if self.values.dtype.kind == "U":
            return self.values
        return np.asarray([str(v) for v in self.values.tolist()], dtype=str)

    def is_missing(self) -> np.ndarray:
        missing = np.zeros(len(self.values), dtype=bool)
        if self.missing is not None:
            missing |= self.missing
        if self.values.dtype.kind == "f":
            missing |= np.isnan(self.values)
        return missing


#: A predicate maps a chunk of columns to a boolean mask over its rows. A
#: column is a `Column`, or a plain sequence (read as one with no gaps).
Predicate = Callable[[Dict[str, Any]], np.ndarray]


#: How deep parentheses may nest. Each level costs the parser three Python
#: frames and the predicate one, so this keeps both far below Python's
#: recursion limit of 1,000, whatever calls them.
MAX_NESTING = 100


class _Parser:
    def __init__(self, tokens: Sequence[Token]) -> None:
        self.tokens = list(tokens)
        self.pos = 0
        self.depth = 0

    def peek(self) -> Optional[Token]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> Token:
        token = self.peek()
        if token is None:
            raise QueryError("Unexpected end of query.")
        self.pos += 1
        return token

    def parse(self) -> Predicate:
        node = self.parse_or()
        token = self.peek()
        if token is not None and token.kind == "comma":
            raise QueryError(
                "Unexpected ',' in query: a value holding a comma needs quotes, "
                "as in label == \"a, b\"."
            )
        if token is not None:
            raise QueryError(f"Unexpected {token.text!r} in query.")
        return node

    # A chain of `or` (or `and`) terms is one list, evaluated in a loop, and
    # a run of `not` one count. Folded one operator at a time, as they were,
    # a query generated with 1,200 terms nested 1,200 functions deep and
    # failed with "maximum recursion depth exceeded".

    def parse_or(self) -> Predicate:
        operands = [self.parse_and()]
        while self.peek() is not None and self.peek().kind == "or":
            self.take()
            operands.append(self.parse_and())
        return _combine(operands, np.logical_or)

    def parse_and(self) -> Predicate:
        operands = [self.parse_term()]
        while self.peek() is not None and self.peek().kind == "and":
            self.take()
            operands.append(self.parse_term())
        return _combine(operands, np.logical_and)

    def parse_term(self) -> Predicate:
        negations = 0
        while self.peek() is not None and self.peek().kind == "not":
            self.take()
            negations += 1
        token = self.peek()
        if token is None:
            raise QueryError("Unexpected end of query.")

        if token.kind == "lparen":
            if self.depth >= MAX_NESTING:
                raise QueryError(
                    f"The query nests parentheses more than {MAX_NESTING} deep; "
                    "write it with fewer levels, such as a list: "
                    "`col in (a, b, c)`."
                )
            self.take()
            self.depth += 1
            inner = self.parse_or()
            self.depth -= 1
            closing = self.take()
            if closing.kind != "rparen":
                raise QueryError("Unbalanced parentheses in query.")
        else:
            inner = self.parse_comparison()

        if negations % 2:
            return lambda cols: np.logical_not(inner(cols))
        return inner

    def parse_comparison(self) -> Predicate:
        name_token = self.take()
        if name_token.kind != "word":
            raise QueryError(f"Expected a column name, got {name_token.text!r}.")
        column = _unquote(name_token.text)

        op_token = self.take()
        if op_token.kind == "not":
            following = self.take()
            if following.kind != "in":
                raise QueryError("Expected 'in' after 'not'.")
            return _membership(column, self._take_list(), negate=True)
        if op_token.kind == "in":
            return _membership(column, self._take_list(), negate=False)
        if op_token.kind != "op":
            raise QueryError(
                f"Expected a comparison operator after {column!r}, "
                f"got {op_token.text!r}."
            )

        return _comparison(column, op_token.text, self._take_value())

    def _take_value(self) -> str:
        token = self.take()
        return self._value(token, "Expected a value")

    @staticmethod
    def _value(token: Token, expected: str) -> str:
        if token.kind == "word":
            return _unquote(token.text)
        if token.kind in _KEYWORDS:
            return token.text
        raise QueryError(f"{expected}, got {token.text!r}.")

    def _take_list(self) -> List[str]:
        """The values after `in`: in parentheses, separated by commas or
        spaces, or bare and separated by commas. Each is one token, so a
        quoted value keeps its commas."""
        token = self.peek()
        if token is not None and token.kind == "lparen":
            self.take()
            items: List[str] = []
            while True:
                nxt = self.take()
                if nxt.kind == "rparen":
                    return items
                if nxt.kind == "comma":
                    continue
                items.append(self._value(nxt, "Expected a value in the list"))
        items = [self._take_value()]
        while self.peek() is not None and self.peek().kind == "comma":
            self.take()
            items.append(self._take_value())
        return items


def _combine(operands: List[Predicate], op: Any) -> Predicate:
    """One predicate of `operands` joined by `op` (`np.logical_or` or
    `np.logical_and`), each evaluated in turn into one mask."""
    if len(operands) == 1:
        return operands[0]

    def run(cols: Dict[str, Any]) -> np.ndarray:
        # A copy, so that the first operand's own array is never written to.
        mask = np.array(operands[0](cols), dtype=bool)
        for operand in operands[1:]:
            op(mask, operand(cols), out=mask)
        return mask

    return run


def _column(cols: Dict[str, Any], name: str) -> Column:
    if name not in cols:
        raise QueryError(
            f"Column {name!r} not found. Available: {', '.join(sorted(cols))}"
        )
    column = cols[name]
    if isinstance(column, Column):
        return column
    values = np.asarray(column)
    return Column(values.astype(str) if values.dtype.kind in "OST" else values)


def _as_float(values: np.ndarray, column: str) -> np.ndarray:
    """Parse a string column as floats, treating unparseable entries as NaN."""
    out = np.full(len(values), np.nan, dtype=np.float64)
    for i, v in enumerate(values):
        try:
            out[i] = float(v)
        except (TypeError, ValueError):
            continue
    return out


_INTEGER = re.compile(r"[+-]?\d+")
_NUMBER = re.compile(
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?(?:inf|infinity|nan)",
    re.IGNORECASE,
)


def _number(text: str) -> Optional[Union[int, float]]:
    """`text` as a number, or None. An integer stays an int, so it compares
    exactly with an int64 column; Python-only spellings such as `1_000` are
    not numbers here."""
    text = text.strip()
    if _INTEGER.fullmatch(text):
        return int(text)
    if _NUMBER.fullmatch(text):
        return float(text)
    return None


def _boolean(text: str) -> Optional[bool]:
    folded = text.strip().lower()
    if folded in ("true", "1"):
        return True
    if folded in ("false", "0"):
        return False
    return None


def _is_nan(text: str) -> bool:
    return text.strip().lower() in ("nan", "+nan", "-nan")


def _kind(column: Column) -> str:
    kind = column.values.dtype.kind
    if kind == "b":
        return "boolean"
    if kind in "iuf":
        return "number"
    return "text"


def _equal(column: Column, name: str, value: str) -> np.ndarray:
    """Where `column` equals `value`: at its stored type, and never where an
    entry is missing, unless `value` is `nan`."""
    values = column.values
    kind = _kind(column)
    if kind == "text":
        return values == value
    if _is_nan(value):
        return column.is_missing()
    if kind == "boolean":
        target = _boolean(value)
        if target is None:
            raise QueryError(
                f"Column {name!r} holds true/false values; compare it with "
                f"true or false, not {value!r}."
            )
    else:
        target = _number(value)
        if target is None:
            raise QueryError(
                f"Column {name!r} holds numbers, so it compares with a number, "
                f"not {value!r}."
            )
    # A Python number meets a numpy array at the array's dtype, so a float32
    # column compares with float32(0.1), not with the float64 0.1.
    with np.errstate(over="ignore", invalid="ignore"):
        result = values == target
    return result & ~column.is_missing()


_ORDERING = {
    "<": np.less,
    "<=": np.less_equal,
    ">": np.greater,
    ">=": np.greater_equal,
}


def _comparison(column: str, op: str, value: str) -> Predicate:
    def run(cols: Dict[str, Any]) -> np.ndarray:
        values = _column(cols, column)
        if op == "==":
            return _equal(values, column, value)
        if op == "!=":
            return np.logical_not(_equal(values, column, value))

        threshold = _number(value)
        if threshold is None:
            raise QueryError(f"Operator {op!r} needs a number, but got {value!r}.")
        kind = _kind(values)
        if kind == "text":
            numeric = _as_float(values.values, column)
        elif kind == "boolean":
            numeric = values.values.astype(np.int8)
        else:
            numeric = values.values
        with np.errstate(over="ignore", invalid="ignore"):
            result = _ORDERING[op](numeric, threshold)
        return result & ~values.is_missing() if kind != "text" else result

    return run


def _membership(column: str, options: Sequence[str], negate: bool) -> Predicate:
    """`column in (options)`, each chunk matched against the whole list at
    once (`np.isin`), the list parsed once for each dtype it meets.

    A number or boolean column was compared once for every value of the
    list (`_equal`): 10,000 values over 2,000,000 rows took 6.4 s, 644 times
    `np.isin` (F231). The list now meets the column as `_equal` meets each
    value (`_listed`), so the rows it keeps are the same.
    """
    wanted = list(dict.fromkeys(options))
    nan = any(_is_nan(option) for option in wanted)
    rest = [option for option in wanted if not _is_nan(option)]
    parsed: Dict[Any, Tuple[np.ndarray, Optional[np.ndarray]]] = {}

    def run(cols: Dict[str, Any]) -> np.ndarray:
        values = _column(cols, column)
        kind = _kind(values)
        if kind == "text":
            mask = np.isin(values.values, wanted)
        else:
            dtype = values.values.dtype
            if dtype not in parsed:
                parsed[dtype] = _listed(rest, dtype, column, kind)
            same, wider = parsed[dtype]
            mask = np.isin(values.values, same)
            if wider is not None:
                mask |= np.isin(values.values.astype(np.float64), wider)
            missing = values.is_missing()
            mask &= ~missing
            if nan:
                mask |= missing
        return np.logical_not(mask) if negate else mask

    return run


def _listed(
    options: Sequence[str], dtype: np.dtype, name: str, kind: str
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """The values of an `in` list (`nan` aside) that a column of `dtype`
    can equal, at `dtype`; and for an integer column, its fractional
    values, at float64. As `==` meets a Python number (`_equal`): a float
    column meets each at its own dtype (`10**40` is float32 inf), an
    integer column meets an integer out of its range nowhere and a fraction
    at float64. A value the column cannot meet raises the error `_equal`
    raises for it, for the first such value in the list."""
    if kind == "boolean":
        flags = []
        for option in options:
            flag = _boolean(option)
            if flag is None:
                raise QueryError(
                    f"Column {name!r} holds true/false values; compare it with "
                    f"true or false, not {option!r}."
                )
            flags.append(flag)
        return np.array(flags, dtype=dtype), None
    numbers: List[Union[int, float]] = []
    for option in options:
        number = _number(option)
        if number is None:
            raise QueryError(
                f"Column {name!r} holds numbers, so it compares with a number, "
                f"not {option!r}."
            )
        if dtype.kind == "f" and isinstance(number, int):
            # An integer past float64's range: the OverflowError `==` gives,
            # here and not after a later value's error.
            float(number)
        numbers.append(number)
    if dtype.kind == "f":
        with np.errstate(over="ignore"):
            return np.array(numbers, dtype=dtype), None
    info = np.iinfo(dtype)
    whole = [n for n in numbers if isinstance(n, int) and info.min <= n <= info.max]
    fractions = [n for n in numbers if isinstance(n, float)]
    wider = np.array(fractions, dtype=np.float64) if fractions else None
    return np.array(whole, dtype=dtype), wider


def compile_query(expr: str) -> Predicate:
    """Compile a query string into a predicate over a chunk of columns."""
    tokens = tokenize(expr)
    if not tokens:
        raise QueryError("Query is empty.")
    return _Parser(tokens).parse()


def referenced_columns(expr: str) -> List[str]:
    """Names that look like column references, so only those need reading."""
    tokens = tokenize(expr)
    names: List[str] = []
    for i, token in enumerate(tokens):
        if token.kind != "word":
            continue
        following = tokens[i + 1] if i + 1 < len(tokens) else None
        if following is not None and following.kind in ("op", "in", "not"):
            name = _unquote(token.text)
            if name not in names:
                names.append(name)
    return names
