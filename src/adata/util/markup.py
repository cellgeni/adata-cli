"""Text from a store or the command line, put into Rich markup.

Everything the CLI prints goes through Rich, which reads `[word]` as a style
tag. Member names, labels, paths and attribute values are data, and scanpy's
own QC column is `pct_counts[mt]`: printed as it is, it shows as
`pct_counts`, and a value holding `[/x]` stops the command. Every such value
goes into a message, status line, progress description or tree label through
`literal`.

They are also untrusted: a store's author picks its member names. A control
character in one is a command to the terminal, not text, so `visible` shows
it as an escape instead, for `literal` and for output written without Rich.
"""

from __future__ import annotations

from rich.markup import escape

#: The C0 controls, DEL and the C1 controls, each as Python spells it in a
#: string: `\x1b`, `\n`, `\x9b`. A terminal reads ESC (and CSI, its one-byte
#: C1 form) as the start of a command that can clear the screen, move the
#: cursor over earlier output or set the window's title; Rich drops only a
#: few of them (BEL, BS, VT, FF, CR) and passes the rest through.
_CONTROLS = {code: repr(chr(code))[1:-1] for code in (*range(0x20), *range(0x7F, 0xA0))}


def visible(value: object) -> str:
    """`value` as text, with each control character shown as an escape.

    A name holding a newline stays on one line, and one holding an escape
    sequence prints the sequence rather than running it. A backslash is
    left as it is, so a path prints as it always did.
    """
    return str(value).translate(_CONTROLS)


def literal(value: object) -> str:
    """`value` as markup that prints it as it is, whatever follows it, with
    its control characters shown as escapes (`visible`).

    `rich.markup.escape` doubles a trailing backslash, so that a tag after it
    is still read as a tag; where text follows instead, the doubled one is
    printed. Here trailing backslashes are doubled and followed by an empty
    span, which reads the same before a tag and before text.
    """
    text = visible(value)
    body = text.rstrip("\\")
    trailing = len(text) - len(body)
    if not trailing:
        return escape(body)
    return escape(body) + "\\" * (2 * trailing) + "[i][/i]"
