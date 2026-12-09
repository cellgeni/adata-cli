"""Output names from labels: never two for one file, and missing kept apart.

The stems come from `util.names.unique_names`, which split, convert's
`--split-feature-types` and Parse's `--all-samples` share.
"""

from __future__ import annotations

import csv
import random
import re
import unicodedata

import numpy as np
import pytest

from adata.util.names import MAX_STEM_BYTES, same_file_key, sanitize_label, unique_names
from tests.conftest import write_10x_h5
from tests.test_subset_oracle import _out, invoke, ok, read_anndata, write_anndata

ad = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")


@pytest.mark.parametrize(
    "labels",
    [
        ["CD4+", "CD4", "CD4_1"],
        ["a ", "a_1", "a"],
        ["T", "t", "T cell", "t_cell", "t cell"],
        ["a/b", "a b", "a_b", "A_B_1"],
        ["NA", "", None, "+++"],
    ],
)
def test_unique_names_never_gives_two_labels_one_file(labels):
    """F044: a suffixed stem was not checked against the stems of later
    labels (`CD4+`, `CD4`, `CD4_1` gave `CD4`, `CD4_1`, `CD4_1`), and stems
    differing only in case (`T`, `t`) are one file on macOS and Windows.
    Both made two outputs share one path."""
    stems = unique_names(labels)
    assert set(stems) == set(labels)
    folded = [stem.casefold() for stem in stems.values()]
    assert len(set(folded)) == len(folded), stems
    assert all(stem and stem not in (".", "..") for stem in stems.values())


def test_a_label_keeps_its_own_name_when_nothing_else_claims_it():
    assert unique_names(["B cell", "T/NK", "x"]) == {"B cell": "B_cell", "T/NK": "T_NK", "x": "x"}


def test_a_label_that_is_a_filename_already_keeps_it():
    """Review of #94: `CD4+`, `CD4`, `CD4_1` were named `CD4`, `CD4_1`,
    `CD4_1_1` -- distinct, but `CD4_1.h5ad` held the label `CD4`. A label
    that needs no sanitising now keeps its name, and the label that was
    sanitised onto it takes the suffix."""
    assert unique_names(["CD4+", "CD4", "CD4_1"]) == {"CD4": "CD4", "CD4_1": "CD4_1", "CD4+": "CD4_2"}
    assert unique_names(["a ", "a_1", "a"]) == {"a": "a", "a_1": "a_1", "a ": "a_2"}


def test_missing_values_claim_na_before_any_label():
    assert unique_names(["NA", "", None]) == {None: "NA", "NA": "NA_1", "": "NA_2"}


def test_feature_types_that_name_one_file_get_their_own_outputs(tmp_path):
    """F044 through convert: feature types `A+`, `A` and `A_1` were given
    `m.A`, `m.A_1` and `m.A_1`, and the conversion failed with a false
    'another adata run is writing' message about its own lock."""
    counts = np.arange(12, dtype=np.int32).reshape(4, 3) % 3
    h5 = write_10x_h5(
        tmp_path / "m.h5", counts, barcodes=[f"b{i}-1" for i in range(4)],
        ids=["f0", "f1", "f2"], names=["f0", "f1", "f2"], types=["A+", "A", "A_1"],
    )
    ok("convert", h5, "-o", tmp_path / "m.h5ad", "--split-feature-types")
    names = {
        p.name: list(read_anndata(p).var_names) for p in tmp_path.glob("m.*.h5ad")
    }
    assert names == {"m.A.h5ad": ["f1"], "m.A_1.h5ad": ["f2"], "m.A_2.h5ad": ["f0"]}


def test_split_labels_that_sanitise_alike_or_differ_in_case_get_their_own_stores(
    tmp_path, backend
):
    """F044: `CD4+`, `CD4` and `CD4_1` were given `CD4`, `CD4_1` and
    `CD4_1`, and `T` and `t` are one file on macOS and Windows; split then
    opened one temporary twice and failed with an opaque HDF5 or Zarr
    error, and --dry-run listed two groups on one path. (B1's #111 had
    already fixed split's paths; this keeps them distinct from the root.)"""
    labels = ["CD4+", "CD4", "CD4_1", "T", "t", "CD4+"]
    obs = pd.DataFrame({"grp": pd.Categorical(labels)}, index=[f"c{i}" for i in range(6)])
    source = ad.AnnData(np.arange(12, dtype=np.float32).reshape(6, 2), obs=obs)
    src = write_anndata(source, tmp_path, backend)
    parts = tmp_path / "parts"

    dry = invoke("split", src, "--by", "grp", "-o", parts, "--dry-run")
    assert dry.exit_code == 0, _out(dry)
    ok("split", src, "--by", "grp", "-o", parts)

    stems = {"CD4+": "CD4_2", "CD4": "CD4", "CD4_1": "CD4_1", "T": "T", "t": "t_1"}
    listed = "".join(_out(dry).split())  # Rich wraps the long paths
    for label, stem in stems.items():
        path = parts / f"{stem}{src.suffix}"
        assert f"parts/{path.name}(" in listed
        assert list(read_anndata(path).obs_names) == list(obs.index[obs.grp == label])


def test_split_writes_missing_labels_and_empty_labels_to_different_stores(
    tmp_path, backend
):
    """F122: missing values read as '', so split wrote the rows with no label
    and the rows labelled '' into one NA store, listed once in the manifest.
    Missing values now get their own store, NA, as groupby(dropna=False)
    gives them their own group."""
    labels = [None, "", None, "x", "", "x"]
    obs = pd.DataFrame(
        {"grp": pd.Categorical(labels), "txt": pd.array(labels, dtype="string")},
        index=[f"c{i}" for i in range(6)],
    )
    source = ad.AnnData(np.ones((6, 2), dtype=np.float32), obs=obs)
    src = write_anndata(source, tmp_path, backend)

    for column in ("grp", "txt"):
        parts = tmp_path / f"parts-{column}"
        result = ok("split", src, "--by", column, "-o", parts)
        assert "missing" in _out(result)
        names = {"NA": obs[column].isna(), "NA_1": obs[column] == "", "x": obs[column] == "x"}
        for stem, rows in names.items():
            got = read_anndata(parts / f"{stem}{src.suffix}")
            assert list(got.obs_names) == list(obs.index[rows.fillna(False).to_numpy(bool)])
        with open(parts / f"{src.stem}_manifest.csv", newline="") as fh:
            manifest = list(csv.DictReader(fh))
        assert [(row["value"], row["n"]) for row in manifest] == [("", "2"), ("", "2"), ("x", "2")]
        assert [row["anndatas"].rsplit("/", 1)[-1] for row in manifest] == [
            f"NA{src.suffix}", f"NA_1{src.suffix}", f"x{src.suffix}"
        ]


# ---------------------------------------------------------------------------
# F209, F210: long labels and labels in other scripts


def _manifest(parts, src):
    """The manifest's value -> store name, which split writes as a list."""
    with open(parts / f"{src.stem}_manifest.csv", newline="", encoding="utf-8") as fh:
        return {row["value"]: row["anndatas"].rsplit("/", 1)[-1] for row in csv.DictReader(fh)}


def test_split_cuts_a_label_too_long_for_a_file_name(tmp_path, backend):
    """F209: a label is a stem as it is, so one over the 255 bytes a file
    name holds planned fine, then failed with "File name too long" while
    staging. Stems are now cut to MAX_STEM_BYTES bytes, between characters,
    and two labels the cut makes alike get their own stores, as pandas
    groups them."""
    long_x = "x" * 300
    long_y = "x" * 250 + "y"
    wide = "日本" * 60
    labels = ["short", long_x, long_y, wide, "short", long_x]
    obs = pd.DataFrame({"grp": pd.Categorical(labels)}, index=[f"c{i}" for i in range(len(labels))])
    source = ad.AnnData(np.arange(2 * len(labels), dtype=np.float32).reshape(-1, 2), obs=obs)
    src = write_anndata(source, tmp_path, backend)
    parts = tmp_path / "parts"
    ok("split", src, "--by", "grp", "-o", parts)

    stores = _manifest(parts, src)
    assert set(stores) == set(labels)
    assert len(set(stores.values())) == len(stores)
    for label, name in stores.items():
        assert len(name.encode("utf-8")) <= MAX_STEM_BYTES + len("_1") + len(src.suffix)
        assert list(read_anndata(parts / name).obs_names) == list(obs.index[obs.grp == label])
    assert stores["short"] == f"short{src.suffix}"
    assert stores[long_x] == "x" * MAX_STEM_BYTES + src.suffix
    assert stores[long_y] == "x" * MAX_STEM_BYTES + "_1" + src.suffix
    assert stores[wide] == "日本" * 33 + src.suffix  # 198 bytes: a character is not split


def test_split_keeps_letters_and_digits_of_every_script(tmp_path, backend):
    """F210: stems kept only [A-Za-z0-9_.-], so `Zürich` was written as
    `Zrich` and `日本語` as `NA`, the name of the rows with no value. Letters,
    digits and combining marks of every script are kept now, as written in
    NFC; `Zürich` written with a combining diaeresis (NFD) is one file name
    with it on macOS, so it gets a store of its own. The stores hold what
    pandas groups under each label."""
    labels = ["Zürich", "日本語", "plain", "Zu\u0308rich", "हिन्दी", "Ελλάδα", "café 2", "★", None]
    obs = pd.DataFrame({"grp": pd.Categorical(labels)}, index=[f"c{i}" for i in range(len(labels))])
    source = ad.AnnData(np.ones((len(labels), 2), dtype=np.float32), obs=obs)
    src = write_anndata(source, tmp_path, backend)
    parts = tmp_path / "parts"
    ok("split", src, "--by", "grp", "-o", parts)

    stems = {
        "Zürich": "Zürich", "日本語": "日本語", "plain": "plain", "Zu\u0308rich": "Zürich_1",
        "हिन्दी": "हिन्दी", "Ελλάδα": "Ελλάδα", "café 2": "café_2", "★": "NA_1", None: "NA",
    }
    for label, stem in stems.items():
        rows = obs.grp.isna() if label is None else obs.grp == label
        got = read_anndata(parts / f"{stem}{src.suffix}")
        assert list(got.obs_names) == list(obs.index[rows.to_numpy(bool)]), label


def _old_sanitize(label):
    """sanitize_label as 0.17.11 had it, for ASCII labels."""
    text = (label or "").strip()
    if not text:
        return "NA"
    text = text.replace("/", "_").replace("\\", "_")
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^A-Za-z0-9_.-]+", "", text)
    return text or "NA"


def test_ascii_labels_that_fit_keep_the_stems_they_had():
    """F209, F210: the stems of ASCII labels that fit are what they were,
    so the feature types of convert's --split-feature-types and Parse's
    samples keep their file names."""
    rng = random.Random(0)
    alphabet = "".join(chr(c) for c in range(32, 127)) + "\t"
    labels = ["Gene Expression", "Antibody Capture", "CRISPR Guide Capture", "T/NK", "CD4+", "a b", ""]
    labels += ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, MAX_STEM_BYTES))) for _ in range(2_000)]
    for label in labels:
        assert sanitize_label(label) == _old_sanitize(label), repr(label)
    assert sanitize_label("x" * (MAX_STEM_BYTES + 1)) == "x" * MAX_STEM_BYTES


def test_stems_that_name_one_file_on_some_filesystem_are_told_apart():
    """F210: with letters of every script kept, two stems can differ in
    case beyond ASCII (`Ä`, `ä`) or in how a letter is composed, and still
    be one file on macOS. unique_names compares them as it does."""
    nfd = unicodedata.normalize("NFD", "Zürich")
    stems = unique_names(["Zürich", nfd, "ZÜRICH", "Straße", "STRASSE"])
    # `ZÜRICH_1` would be `Zürich_1`'s file, which the NFD spelling took.
    assert stems == {"Zürich": "Zürich", nfd: "Zürich_1", "ZÜRICH": "ZÜRICH_2", "Straße": "Straße",
                     "STRASSE": "STRASSE_1"}
    keys = [same_file_key(stem) for stem in stems.values()]
    assert len(set(keys)) == len(keys)


@pytest.mark.perf
def test_naming_labels_the_cut_makes_alike_costs_linear_work(monkeypatch):
    """F209, found in review: each label's numeric suffix was searched for
    from 1, so labels that the 200-byte cut makes alike cost probes that grew
    with the square of their number: 4,000 of them took 2.7 s. Counted, not
    timed: the probes of `same_file_key` stay a few a label."""
    import adata.util.names as names

    calls = [0]
    real = names.same_file_key

    def counted(stem):
        calls[0] += 1
        return real(stem)

    monkeypatch.setattr(names, "same_file_key", counted)
    for n in (500, 2_000):
        calls[0] = 0
        stems = names.unique_names(["p" * 250 + str(i) for i in range(n)])
        assert len(set(stems.values())) == n
        assert calls[0] <= 5 * n, (n, calls[0])


def test_stems_are_distinct_files_on_this_filesystem(tmp_path):
    """F210, with the filesystem as the oracle: every stem unique_names gives
    is a file of its own here. On macOS, whose disks ignore case and how a
    letter is composed, stems compared by case alone would share a file."""
    labels = ["Zürich", unicodedata.normalize("NFD", "Zürich"), "ZÜRICH", "zürich_1", "Ä", "ä",
              "e\u0301", "\u00e9", "Straße", "x" * 300, "x" * 250 + "y", "T", "t", "CD4+", "CD4"]
    stems = unique_names(labels)
    for label, stem in stems.items():
        (tmp_path / f"{stem}.h5ad").write_text(str(label), encoding="utf-8")
    assert len(list(tmp_path.iterdir())) == len(labels)
    for label, stem in stems.items():
        assert (tmp_path / f"{stem}.h5ad").read_text(encoding="utf-8") == str(label)
