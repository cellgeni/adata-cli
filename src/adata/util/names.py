"""Names: turning labels into filenames, and duplicates into unique names."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Set

#: The most bytes of UTF-8 a stem from `sanitize_label` holds. A file name
#: holds 255 bytes on most filesystems, and the stem has to leave room for
#: the rest of every name made from it: the extension (`.h5ad`, `.zarr`),
#: the numeric suffix `unique_names` adds (`_12`), and the longest name
#: staging makes beside an output, its scratch file
#: (`.h5ad.adata-scratch-1a2b3c4d.h5`) or its lock's takeover guard
#: (`.h5ad.adata-lock.takeover`). 200 + 5 + 5 + 34 bytes, staging's own
#: allowance for a scratch name, is 244.
MAX_STEM_BYTES = 200


def _keeps(char: str) -> bool:
    """Whether a stem keeps `char`: a letter or digit of any script, a
    combining mark (Hindi's vowel signs, which carry its words), or one of
    `_`, `.` and `-`."""
    return char.isalnum() or char in "_.-" or unicodedata.category(char).startswith("M")


def _cut(text: str, limit: int = MAX_STEM_BYTES) -> str:
    """`text` cut to at most `limit` bytes of UTF-8, between characters."""
    data = text.encode("utf-8")
    if len(data) <= limit:
        return text
    return data[:limit].decode("utf-8", errors="ignore")


def sanitize_label(label: Optional[str]) -> str:
    """Turn a column value into something safe to use as a filename.

    Letters and digits of every script are kept, as written in NFC, the
    form that spells `ü` as one character: `Zürich` stays `Zürich`, and
    `日本語` stays `日本語`. Keeping ASCII alone made `Zrich` of the one and
    `NA`, the name of the rows with no value, of the other. Whitespace and
    slashes become `_`, and the rest of the punctuation goes. The result is
    cut to `MAX_STEM_BYTES` bytes: a longer label made a name no filesystem
    takes, and the run failed after printing its plan. Two labels the cut
    makes alike are told apart by `unique_names`.

    A missing value (None), and a label with nothing filename-safe in it,
    become `NA`.
    """
    text = unicodedata.normalize("NFC", label or "").strip()
    if not text:
        return "NA"
    text = text.replace("/", "_").replace("\\", "_")
    text = re.sub(r"\s+", "_", text)
    text = "".join(char for char in text if _keeps(char))
    return _cut(text) or "NA"


def same_file_key(stem: str) -> str:
    """What two stems naming one file on some filesystem have in common.

    macOS and Windows ignore case, and macOS treats the composed and the
    decomposed spelling of `ü` (NFC and NFD) as one name, so stems are
    compared after both: canonical caseless matching, as Unicode defines it.
    """
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", stem).casefold())


def unique_names(labels: Sequence[Optional[str]]) -> Dict[Optional[str], str]:
    """Map each label to a distinct filename stem.

    Sanitising can map two different labels onto the same stem ("a/b" and
    "a b"), and a suffixed stem can be a later label's own ("CD4+", "CD4",
    "CD4_1"); stems differing only in case (`T`, `t`), or in how a letter
    is composed (`ü` as one character or two), are one file on macOS and
    Windows. Any of these put two outputs on one path. So stems are claimed
    in turn, compared as `same_file_key` compares them, each against every
    stem given out: first a missing value (None), as `NA`; then the labels
    that are filenames already, as themselves; then the rest, as their
    sanitised form where that is free. Whatever is left gets the first free
    numeric suffix, in the order given: "CD4+", "CD4", "CD4_1" become
    "CD4_2", "CD4", "CD4_1". Two long labels cut to one stem
    (`sanitize_label`) are told apart the same way.
    """
    taken: Set[str] = set()
    mapping: Dict[Optional[str], str] = {}
    stems = {label: sanitize_label(label) for label in labels}

    def claim_own(wanted) -> None:
        for label in labels:
            if label in mapping or not wanted(label):
                continue
            if same_file_key(stems[label]) not in taken:
                taken.add(same_file_key(stems[label]))
                mapping[label] = stems[label]

    claim_own(lambda label: label is None)
    claim_own(lambda label: stems[label] == label)
    claim_own(lambda label: True)
    # Each stem's search starts where its last one ended: every number below
    # that is taken, and stays taken. Starting from 1 each time made 4,000
    # labels that the cut makes alike cost 8 million probes.
    next_count: Dict[str, int] = {}
    for label in labels:
        if label in mapping:
            continue
        stem = stems[label]
        count = next_count.get(stem, 1)
        while same_file_key(f"{stem}_{count}") in taken:
            count += 1
        taken.add(same_file_key(f"{stem}_{count}"))
        mapping[label] = f"{stem}_{count}"
        next_count[stem] = count + 1
    return mapping


#: The files Zarr keeps a group's or an array's metadata in. A member of one
#: of these names overwrites them, in any case on a filesystem that ignores
#: case, as macOS's and Windows' do.
ZARR_METADATA_NAMES = frozenset({".zarray", ".zattrs", ".zgroup", ".zmetadata", "zarr.json"})

#: The most bytes a file name holds on most filesystems. A Zarr store holds
#: each member as a file or a folder, so a member's name can be no longer.
NAME_MAX = 255


def column_name_problem(name: str) -> Optional[str]:
    """Why `name` cannot name a dataframe column in every backend, or None.

    "", "." and ".." name no member, and "/" nests groups. `_index` is the
    name the frame's own index is stored under, which anndata reserves, and
    `__categories` held anndata 0.7's categories. Zarr's metadata files
    would be overwritten, and a name longer than a file name holds fails in
    a Zarr store part way through the write.
    """
    if name in ("", ".", ".."):
        return "it names no member of a store"
    if "/" in name:
        return "'/' separates a store's groups"
    if name in ("_index", "__categories"):
        return "anndata keeps it for a frame's own index and categories"
    if name.casefold() in ZARR_METADATA_NAMES:
        return "Zarr keeps its metadata in a file of that name"
    if len(name.encode("utf-8", "surrogatepass")) > NAME_MAX:
        return f"it is longer than the {NAME_MAX} bytes a file name holds, as Zarr needs"
    return None


def storable(name: str) -> str:
    """`name` as an HDF5 or Zarr member can hold it: `/` separates their
    paths, and "", "." and ".." name the group itself or its parent."""
    return f"_{name}" if name in ("", ".", "..") else name.replace("/", "_")


def claim(name: str, taken: Set[str]) -> str:
    """`name`, or the first of `name_1`, `name_2`, ... not in `taken`.

    The name returned is added to `taken`, so claiming several in turn
    gives distinct names.
    """
    candidate, count = name, 0
    while candidate in taken:
        count += 1
        candidate = f"{name}_{count}"
    taken.add(candidate)
    return candidate


def count_duplicates(names: Sequence[str]) -> int:
    """How many names repeat one that came before them."""
    return len(names) - len(set(names))


def make_index_unique(names: Sequence[str], join: str = "-") -> List[str]:
    """anndata's `make_index_unique`, without pandas.

    The first occurrence of a name is kept; each later one gets `-1`, `-2`,
    and so on, skipping any suffixed name that already exists. Matching
    anndata exactly matters: names made unique here and names made unique
    by `var_names_make_unique` after reading must be the same names.
    """
    values = list(names)
    taken = set(values)
    if len(taken) == len(values):
        return values

    seen: set = set()
    counter: Counter = Counter()
    for i, value in enumerate(values):
        if value not in seen:
            seen.add(value)
            continue
        while True:
            counter[value] += 1
            candidate = f"{value}{join}{counter[value]}"
            if candidate not in taken:
                taken.add(candidate)
                values[i] = candidate
                break
    return values


_DIGITS = re.compile(r"(\d+)")


def natural_key(text: str) -> tuple:
    """Sort key putting "A2" before "A10", as natsort's default does, on the
    text in NFD form as natsort compares it: "Müller" after "Muscle"."""
    parts = _DIGITS.split(unicodedata.normalize("NFD", text))
    return tuple(int(part) if i % 2 else part for i, part in enumerate(parts))


def natural_sorted(values: Iterable[str]) -> List[str]:
    """`values` in natsort's default order, which is how anndata orders the
    categories it makes from strings (`strings_to_categoricals`). Equal keys
    ("01" and "1") keep their plain sorted order, as natsort's stable sort
    of pandas' sorted categories does."""
    return sorted(sorted(values), key=natural_key)
