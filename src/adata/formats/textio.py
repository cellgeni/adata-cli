"""Reading and writing large text files a block at a time, gzipped or not.

MTX and TSV files from Cell Ranger and STARsolo run to tens of gigabytes,
and the obvious ways of reading them -- a Python object per line, or
`np.loadtxt` -- cost more in memory or time than the matrix they describe.
Everything here works on blocks of about `TEXT_BLOCK_BYTES`: read a block,
cut it at its last newline, and parse or format the whole block with numpy.

Whether a file is gzipped is decided by its first two bytes, not its name:
Cell Ranger gzips its files and STARsolo does not, and files are renamed in
transit often enough that the suffix is not evidence.
"""

from __future__ import annotations

import gzip
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

GZIP_MAGIC = b"\x1f\x8b"


def gzip_member(data: bytes, level: int = 4) -> bytes:
    """A complete member with no filename or timestamp, on every Python."""
    result = gzip.compress(data, compresslevel=level, mtime=0)
    # Python 3.12 delegates mtime=0 to zlib, which puts the host OS in
    # this byte. GzipFile and Python 3.13+ consistently use 255 (unknown).
    return result[:9] + b"\xff" + result[10:]


class GzipMembers:
    """A caller-owned stream accepting both text and precompressed members."""

    def __init__(self, raw: BinaryIO, level: int) -> None:
        self.raw, self.level = raw, level
        self.written = False

    def write(self, data: bytes) -> int:
        self.write_member(gzip_member(data, self.level))
        return len(data)

    def write_member(self, data: bytes) -> None:
        self.raw.write(data)
        self.written = True


#: Bytes of a text file handled at once: about a million MTX lines. Not
#: `elements.read.TEXT_BYTES`, the 64 MiB a read of text in a store holds.
TEXT_BLOCK_BYTES = 1 << 24

#: The longest line the readers of Matrix Market folders take, its newline
#: included: a block. No line of an MTX, features or barcodes file comes
#: near it, and a longer one, which gzip inflates from a few kilobytes,
#: would be held whole. Tables whose lines hold a cell's every value
#: (`convert text`, CSV) are read without this cap.
MAX_LINE_BYTES = TEXT_BLOCK_BYTES


class LineTooLong(ValueError):
    """A line longer than its reader takes; `line_too_long` says where."""

    def __init__(self, limit: int) -> None:
        super().__init__(f"a line is longer than {limit:,} bytes")
        self.limit = limit


def line_too_long(path: Path, line: int, limit: int) -> ValueError:
    """The refusal of line `line` of `path`, longer than `limit` bytes."""
    return ValueError(
        f"{Path(path).name}, line {line:,}: longer than the {limit:,} bytes "
        "adata reads of one line."
    )


def is_gzip(path: Path) -> bool:
    with open(path, "rb") as fh:
        return fh.read(2) == GZIP_MAGIC


@contextmanager
def open_binary(path: Path) -> Iterator[BinaryIO]:
    """Open a file for reading as bytes, inflating it if it is gzipped."""
    if is_gzip(path):
        with gzip.open(path, "rb") as fh:
            yield fh
    else:
        with open(path, "rb") as fh:
            yield fh


@contextmanager
def create_binary(path: Path, *, gzipped: bool, level: int = 4,
                  members: bool = False) -> Iterator[BinaryIO | GzipMembers]:
    """Create a file for writing bytes, gzipped if asked.

    The gzip header's timestamp and file name are left empty, so the same
    content always gives the same bytes. With `members`, CPU workers may
    return complete members for the caller to write with `write_member`.
    """
    with open(path, "wb") as raw:
        if not gzipped:
            yield raw
            return
        if members:
            stream = GzipMembers(raw, level)
            yield stream
            if not stream.written:
                stream.write(b"")
            return
        with gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", compresslevel=level, mtime=0
        ) as fh:
            yield fh


def iter_line_blocks(
    fh: BinaryIO, block_bytes: int = TEXT_BLOCK_BYTES, max_line: Optional[int] = None
) -> Iterator[bytes]:
    """Blocks of whole lines, each ending in a newline but perhaps the last.

    A line longer than a block is gathered in pieces and joined once: adding
    each read to the bytes before it copied them all again, which for a
    header naming a million cells read a block at a time was quadratic.
    With `max_line`, a line gathered past that many bytes, its newline
    included, raises `LineTooLong` before more of it is held. A line inside
    one block is never longer than the block, which is the cap in effect
    for a smaller `max_line`.
    """
    carry: List[bytes] = []
    carried = 0
    while True:
        chunk = fh.read(block_bytes)
        if not chunk:
            break
        cut = chunk.rfind(b"\n")
        if cut < 0:
            carry.append(chunk)
            carried += len(chunk)
            if max_line is not None and carried > max_line:
                raise LineTooLong(max_line)
            continue
        if max_line is not None and carry and carried + chunk.find(b"\n") + 1 > max_line:
            raise LineTooLong(max_line)
        carry.append(chunk[: cut + 1])
        yield b"".join(carry)
        carry = [chunk[cut + 1 :]] if cut + 1 < len(chunk) else []
        carried = len(carry[0]) if carry else 0
    if carry:
        if max_line is not None and carried > max_line:
            raise LineTooLong(max_line)
        yield b"".join(carry)


def _lines(block: bytes) -> List[bytes]:
    lines = block.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    return [line[:-1] if line.endswith(b"\r") else line for line in lines]


class TextSize(NamedTuple):
    """What `measure_lines` found of a file."""

    #: Lines, not counting blank ones at its end.
    lines: int
    #: Bytes, as read: inflated, for a gzipped file.
    bytes: int
    #: Tab-separated fields, about: a line's first, and one a tab.
    fields: int


def count_lines(
    path: Path,
    block_bytes: int = TEXT_BLOCK_BYTES,
    *,
    first_field: bool = False,
    max_line: int = MAX_LINE_BYTES,
) -> int:
    """Lines in a file, not counting blank ones at its end (`measure_lines`)."""
    return measure_lines(path, block_bytes, first_field=first_field, max_line=max_line).lines


def measure_lines(
    path: Path,
    block_bytes: int = TEXT_BLOCK_BYTES,
    *,
    first_field: bool = False,
    max_line: int = MAX_LINE_BYTES,
) -> TextSize:
    """A file's lines, not counting blank ones at its end, and its bytes and
    fields, a block at a time: a file is measured before it is held, and a
    line longer than `max_line` bytes is refused.

    With `first_field`, each line's first field is checked as
    `iter_first_column` will read it: one that opens with a double quote
    must close on its line, or the file is refused here, before anything
    is written, rather than when the column is read.
    """
    total = 0
    trailing_blank = 0
    number = 0
    size = 0
    tabs = 0
    with open_binary(path) as fh:
        try:
            for block in iter_line_blocks(fh, block_bytes, max_line):
                size += len(block)
                tabs += block.count(b"\t")
                if not (first_field and b'"' in block):
                    # Counted without a Python object per line, which cost
                    # ten times the block for a file of short lines. A
                    # line is blank if it is all whitespace, as `strip`
                    # has it, so the block's last other line ends where
                    # `rstrip` stops.
                    lines = block.count(b"\n") + (not block.endswith(b"\n"))
                    kept = block.rstrip()
                    if kept:
                        last = kept.count(b"\n") + 1
                        total += trailing_blank + last
                        trailing_blank = lines - last
                    else:
                        trailing_blank += lines
                    number += lines
                    continue
                for line in _lines(block):
                    number += 1
                    if line.strip():
                        total += trailing_blank + 1
                        trailing_blank = 0
                        if line.startswith(b'"'):
                            try:
                                split_fields(line, 1)
                            except _Unclosed:
                                raise _unclosed(path, number) from None
                    else:
                        trailing_blank += 1
        except LineTooLong as error:
            raise line_too_long(path, number + 1, error.limit) from None
    return TextSize(total, size, total + tabs)


class _Unclosed(Exception):
    """A quoted field whose closing quote is not on its line."""


def _quoted(line: bytes, start: int) -> Tuple[bytes, int]:
    """The field that opens with the double quote at `line[start]`, read as
    pandas reads it, and where it ends: at the next tab, or the line's end.

    It runs to the quote that closes it, tabs and all, and `""` inside it
    is one quote. What follows the closing quote, up to the next tab, is
    kept, as pandas keeps it.
    """
    parts: List[bytes] = []
    at = start + 1
    while True:
        close = line.find(b'"', at)
        if close < 0:
            raise _Unclosed
        parts.append(line[at:close])
        if line[close + 1 : close + 2] != b'"':
            break
        parts.append(b'"')
        at = close + 2
    end = line.find(b"\t", close + 1)
    end = len(line) if end < 0 else end
    parts.append(line[close + 1 : end])
    return b"".join(parts), end


def split_fields(line: bytes, limit: Optional[int] = None) -> List[bytes]:
    """The tab-separated fields of `line`, the first `limit` of them if given.

    A field that opens with a double quote is quoted, as pandas' `read_csv`
    reads it (and so scanpy's `read_10x_mtx` before 1.12.5): R's
    `write.table` quotes every name by default. A quote anywhere else is
    part of the field, as it is to pandas; R's `read.delim` would take it
    for the start of a quoted field. A quoted field may not span lines:
    each line is read on its own, so one that does is refused
    (`_Unclosed`) rather than misread.
    """
    if b'"' not in line:
        return line.split(b"\t") if limit is None else line.split(b"\t", limit)[:limit]
    fields: List[bytes] = []
    at = 0
    while True:
        if line[at : at + 1] == b'"':
            value, end = _quoted(line, at)
        else:
            end = line.find(b"\t", at)
            end = len(line) if end < 0 else end
            value = line[at:end]
        fields.append(value)
        if end >= len(line) or len(fields) == limit:
            return fields
        at = end + 1


def _unclosed(path: Path, line: int) -> ValueError:
    return ValueError(
        f"{Path(path).name}, line {line:,}: a field opens with a double quote "
        "that does not close on its line. A quoted field may hold tabs, but "
        "not line breaks."
    )


def iter_first_column(
    path: Path,
    rows_per_block: int,
    block_bytes: int = TEXT_BLOCK_BYTES,
    *,
    max_line: int = MAX_LINE_BYTES,
) -> Iterator[List[str]]:
    """The first tab-separated field of each line, `rows_per_block` at a time.

    A barcodes file has one column, but some tools add more; only the first
    is the barcode. Blank lines at the end are ignored, as `count_lines` does.
    A quoted field is unquoted (`split_fields`). A line longer than
    `max_line` bytes is refused, and a block holds fewer rows where they
    would pass `block_bytes`: `rows_per_block` barcodes of a few megabytes
    each were held at once.
    """
    pending: List[str] = []
    held = 0
    blank = 0
    number = 0
    with open_binary(path) as fh:
        blocks = iter_line_blocks(fh, block_bytes, max_line)
        while True:
            try:
                block = next(blocks, None)
            except LineTooLong as error:
                raise line_too_long(path, number + 1, error.limit) from None
            if block is None:
                break
            quoted = b'"' in block
            for line in _lines(block):
                number += 1
                if not line.strip():
                    blank += 1
                    continue
                if blank:
                    pending.extend([""] * blank)
                    blank = 0
                if quoted:
                    try:
                        first = split_fields(line, 1)[0]
                    except _Unclosed:
                        raise _unclosed(path, number) from None
                else:
                    first = line.split(b"\t", 1)[0]
                pending.append(first.decode("utf-8"))
                held += len(first)
                if len(pending) >= rows_per_block or held >= block_bytes:
                    yield pending[:rows_per_block]
                    pending = pending[rows_per_block:]
                    held = sum(map(len, pending))
    if pending:
        yield pending


def read_tsv(
    path: Path,
    block_bytes: int = TEXT_BLOCK_BYTES,
    *,
    max_line: int = MAX_LINE_BYTES,
    max_rows: Optional[int] = None,
) -> List[List[str]]:
    """Every line of a small tab-separated file, split into fields, a
    quoted field unquoted (`split_fields`); blank lines at its end are left
    out, as `count_lines` leaves them.

    Read a block at a time, so the file's bytes are never held beside its
    fields. A line longer than `max_line` bytes is refused, and with
    `max_rows` a file of more lines, once one more is read: blank lines are
    held only while they could still be rows, so a file that ends in a
    flood of them costs no more than one that does not.
    """
    rows: List[List[str]] = []
    blank: List[bytes] = []
    spare = 0  # blank lines past max_rows: trailing, or a refusal
    number = 0

    def fields(line: bytes) -> List[str]:
        try:
            return [value.decode("utf-8") for value in split_fields(line)]
        except _Unclosed:
            raise _unclosed(path, number) from None

    with open_binary(path) as fh:
        try:
            for block in iter_line_blocks(fh, block_bytes, max_line):
                for line in _lines(block):
                    number += 1
                    full = max_rows is not None and len(rows) + len(blank) >= max_rows
                    if not line.strip():
                        if full:
                            spare += 1
                        else:
                            blank.append(line)
                        continue
                    if full or spare:
                        raise ValueError(f"{Path(path).name} has more than {max_rows:,} lines.")
                    rows.extend(fields(b) for b in blank)
                    blank = []
                    rows.append(fields(line))
        except LineTooLong as error:
            raise line_too_long(path, number + 1, error.limit) from None
    return rows


# ---------------------------------------------------------------------------
# formatting


def _magnitude(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Each integer's absolute value as uint64, and whether it is negative.

    In uint64 so that every int64 and every uint64 has one: `abs` of the
    int64 minimum is itself, and casting a uint64 above the int64 maximum to
    int64 wraps it negative.
    """
    if values.dtype.kind == "u":
        return values.astype(np.uint64), np.zeros(values.shape, dtype=bool)
    signed = values.astype(np.int64)
    negative = signed < 0
    magnitude = signed.astype(np.uint64)
    # Two's complement: the magnitude of a negative value is ~v + 1.
    magnitude[negative] = ~magnitude[negative] + np.uint64(1)
    return magnitude, negative


def _digits(magnitude: np.ndarray, negative: np.ndarray) -> np.ndarray:
    """How many characters each integer takes, its sign included."""
    count = np.ones(magnitude.shape, dtype=np.int64)
    rest = magnitude // np.uint64(10)
    while rest.any():
        count += rest > 0
        rest //= np.uint64(10)
    return count + negative


def format_int_rows(columns: Sequence[np.ndarray], sep: bytes = b" ") -> bytes:
    """Integer columns as text: one line per row, fields separated by `sep`.

    Vectorised: each column becomes a matrix of digit characters, right
    aligned, with a mask dropping the leading padding, so no Python object
    is made per value. Measured at about ten million lines a second, the
    same as %-formatting a tuple per line but without the tuples.
    """
    if len(sep) != 1:
        raise ValueError("format_int_rows needs a one-byte separator.")
    n = int(columns[0].shape[0]) if columns else 0
    if n == 0:
        return b""
    pieces: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    for i, column in enumerate(columns):
        magnitude, negative = _magnitude(np.asarray(column))
        widths = _digits(magnitude, negative)
        width = int(widths.max())
        chars = np.empty((n, width), dtype=np.uint8)
        rest = magnitude.copy()
        for k in range(width - 1, -1, -1):
            chars[:, k] = (rest % np.uint64(10)).astype(np.uint8) + ord("0")
            rest //= np.uint64(10)
        if negative.any():
            chars[negative, width - widths[negative]] = ord("-")
        pieces.append(chars)
        masks.append(np.arange(width) >= (width - widths)[:, None])
        last = i == len(columns) - 1
        end = np.full((n, 1), ord("\n") if last else sep[0], dtype=np.uint8)
        pieces.append(end)
        masks.append(np.ones((n, 1), dtype=bool))
    return np.hstack(pieces)[np.hstack(masks)].tobytes()


def float_format(dtype: np.dtype) -> str:
    """The shortest %-format that reads back to exactly the same value."""
    return "%.9g" if np.dtype(dtype).itemsize <= 4 else "%.17g"


def format_rows(
    columns: Sequence[np.ndarray], last: Optional[np.ndarray], sep: bytes = b" ",
    *, integer_floats: bool = True,
) -> bytes:
    """Integer `columns`, then an optional value column of any numeric dtype.

    Integer values -- and floats that all hold whole numbers, which is how
    counts usually arrive -- take the vectorised path. Other floats are
    formatted per value, exactly: `%.9g` round-trips a float32, `%.17g` a
    float64. `integer_floats=False` retains a containing fractional
    block's format when its pieces happen to contain only whole values.
    """
    if last is None:
        return format_int_rows(columns, sep)
    values = np.asarray(last)
    if values.dtype.kind in "iub":
        return format_int_rows([*columns, values], sep)
    if values.dtype.kind == "f" and integer_floats:
        whole = np.isfinite(values).all() and (np.abs(values) < 2**53).all()
        if whole and np.array_equal(values, np.trunc(values)):
            return format_int_rows([*columns, values.astype(np.int64)], sep)
    fmt = float_format(values.dtype)
    sep_text = sep.decode()
    head = format_int_rows(columns, sep).split(b"\n")[:-1]
    return b"".join(
        prefix + (sep_text + (fmt % value) + "\n").encode()
        for prefix, value in zip(head, values.tolist())
    )
