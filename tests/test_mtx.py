"""Tests for `adata convert` to and from 10x / STARsolo Matrix Market folders.

Fixtures are written as text by hand (see conftest), in each layout Cell
Ranger and STARsolo produce. What anndata reads back is checked against the
counts the fixture was built from; agreement with scanpy's `read_10x_mtx` is
checked in test_external_readers.py, which needs scanpy's environment.
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import List

import numpy as np
import pytest
from typer.testing import CliRunner

from adata.cli import app
from tests.conftest import write_10x_mtx, write_mtx_file, write_starsolo_velocyto

ad = pytest.importorskip("anndata")
sparse = pytest.importorskip("scipy.sparse")
mmread = pytest.importorskip("scipy.io").mmread

runner = CliRunner()
pytestmark = pytest.mark.usefixtures("mtx_workers")
_ANSI = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")

N_CELLS = 30
IDS = [f"ENSG{i:05d}" for i in range(6)] + ["CD3", "CD4"]
NAMES = ["A", "B", "B", "C", "D", "E", "CD3_TotalSeqB", "CD4_TotalSeqB"]
TYPES = ["Gene Expression"] * 6 + ["Antibody Capture"] * 2


def _out(result) -> str:
    text = result.stdout + (result.stderr or "")
    return " ".join(_ANSI.sub("", text).split())


def _barcodes(n: int = N_CELLS) -> List[str]:
    return [f"AAACCCAAG{i:07d}-1" for i in range(n)]


def _counts(n_cells: int = N_CELLS, n_features: int = len(IDS), seed: int = 0):
    counts = np.random.default_rng(seed).poisson(1.2, (n_cells, n_features))
    counts[-1] = 0
    return counts


def _read(path: Path):
    return ad.read_zarr(path) if path.suffix == ".zarr" else ad.read_h5ad(path)


def _convert(*args):
    return runner.invoke(app, ["convert", *map(str, args)])


def _ok(*args):
    result = _convert(*args)
    assert result.exit_code == 0, _out(result)
    return result


def _debris(directory: Path) -> List[str]:
    return sorted(p.name for p in directory.rglob("*") if "adata-" in p.name)


@pytest.fixture
def counts():
    return _counts()


@pytest.fixture
def cr3(tmp_path, counts) -> Path:
    return write_10x_mtx(
        tmp_path / "filtered_feature_bc_matrix", counts,
        barcodes=_barcodes(), ids=IDS, names=NAMES, types=TYPES,
    )


# ---------------------------------------------------------------------------
# import


@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
@pytest.mark.parametrize("layout", ["cr3", "cr2", "starsolo", "starsolo2col"])
def test_each_layout_imports_as_scanpy_reads_it(tmp_path, counts, layout, suffix):
    types = TYPES if layout in ("cr3", "starsolo") else None
    folder = write_10x_mtx(
        tmp_path / "in", counts, barcodes=_barcodes(), ids=IDS, names=NAMES,
        types=types, layout=layout,
    )
    out = tmp_path / f"out{suffix}"
    _ok(folder, "-o", out, "--var-names", "gene_symbols")

    got = _read(out)
    assert got.X.dtype == np.int32, "integer counts stay integers"
    assert np.array_equal(got.X.toarray(), counts)
    assert got.X.has_sorted_indices
    assert list(got.obs_names) == _barcodes()
    assert list(got.var_names) == NAMES
    assert list(got.var["gene_ids"]) == IDS
    if types is None:
        assert list(got.var.columns) == ["gene_ids"]
    else:
        assert list(got.var.columns) == ["gene_ids", "feature_types"]
        assert got.var["feature_types"].dtype == "category"
        assert list(got.var["feature_types"]) == TYPES
    assert got.uns["cellranger"]["layout"] == "mtx"


@pytest.mark.parametrize("order", ["cell", "gene", "shuffled"])
def test_entry_order_does_not_change_the_store(tmp_path, counts, order, monkeypatch):
    import adata.core.csr_build as csr_build
    import adata.formats.mtx as mtx_module

    if order == "cell":
        # In barcode order, as Cell Ranger and STARsolo write it: no buckets.
        def refuse(*args, **kwargs):
            raise AssertionError("an ordered file must not go through the buckets")

        monkeypatch.setattr(csr_build, "BucketSorter", refuse)
    else:
        monkeypatch.setattr(mtx_module, "DEFAULT_CHUNK", 8)

    folder = write_10x_mtx(
        tmp_path / "in", counts, barcodes=_barcodes(), ids=IDS, names=NAMES,
        types=TYPES, order=order,
    )
    out = tmp_path / "out.h5ad"
    _ok(folder, "-o", out)
    assert np.array_equal(_read(out).X.toarray(), counts)
    assert _debris(tmp_path) == []


def test_duplicate_entries_are_summed_and_reported(tmp_path, counts):
    folder = write_10x_mtx(
        tmp_path / "in", counts, barcodes=_barcodes(), ids=IDS, names=NAMES,
        types=TYPES, duplicates=5,
    )
    out = tmp_path / "out.h5ad"
    result = _ok(folder, "-o", out)
    assert "duplicate entries" in _out(result)
    assert np.array_equal(_read(out).X.toarray(), counts)


def test_real_values_become_float64(tmp_path, counts):
    folder = write_10x_mtx(
        tmp_path / "in", counts * 0.5, barcodes=_barcodes(), ids=IDS, names=NAMES,
        types=TYPES, field="real",
    )
    out = tmp_path / "out.h5ad"
    _ok(folder, "-o", out)
    got = _read(out).X
    assert got.dtype == np.float64
    assert np.array_equal(got.toarray(), counts * 0.5)


def test_var_names_and_make_unique_follow_scanpy(cr3, tmp_path):
    out = tmp_path / "ids.h5ad"
    result = _ok(cr3, "-o", out)
    assert "repeat an earlier one" not in _out(result), "ids are the default names"
    got = _read(out)
    assert list(got.var_names) == IDS
    assert list(got.var["gene_symbols"]) == NAMES

    out = tmp_path / "unique.h5ad"
    result = _ok(cr3, "-o", out, "--var-names", "gene_symbols")
    assert "repeat an earlier one" in _out(result)
    out = tmp_path / "unique2.h5ad"
    _ok(cr3, "-o", out, "--var-names", "gene_symbols", "--make-unique")
    names = list(_read(out).var_names)
    assert len(set(names)) == len(names)


def test_feature_types_can_be_kept_or_split(cr3, tmp_path, counts):
    out = tmp_path / "gex.h5ad"
    _ok(cr3, "-o", out, "--feature-type", "Gene Expression")
    got = _read(out)
    assert list(got.var_names) == IDS[:6]
    assert np.array_equal(got.X.toarray(), counts[:, :6])

    out = tmp_path / "split.h5ad"
    _ok(cr3, "-o", out, "--split-feature-types")
    assert not out.exists()
    gex = _read(tmp_path / "split.Gene_Expression.h5ad")
    adt = _read(tmp_path / "split.Antibody_Capture.h5ad")
    assert np.array_equal(gex.X.toarray(), counts[:, :6])
    assert np.array_equal(adt.X.toarray(), counts[:, 6:])
    assert list(adt.var_names) == IDS[6:]


def test_velocyto_matrices_become_layers_with_x_as_spliced(tmp_path):
    layers = {
        "spliced": _counts(seed=1),
        "unspliced": _counts(seed=2),
        "ambiguous": _counts(seed=3),
    }
    folder = write_starsolo_velocyto(
        tmp_path / "Velocyto" / "raw", layers, barcodes=_barcodes(), ids=IDS, names=NAMES
    )
    out = tmp_path / "velo.h5ad"
    result = _ok(folder, "-o", out)
    assert "STARsolo velocyto" in _out(result)

    got = _read(out)
    for name, expected in layers.items():
        assert np.array_equal(got.layers[name].toarray(), expected), name
    assert np.array_equal(got.X.toarray(), layers["spliced"])


def test_a_velocyto_folder_without_ambiguous_is_fine(tmp_path):
    layers = {"spliced": _counts(seed=1), "unspliced": _counts(seed=2)}
    folder = write_starsolo_velocyto(
        tmp_path / "v", layers, barcodes=_barcodes(), ids=IDS, names=NAMES
    )
    out = tmp_path / "velo.h5ad"
    _ok(folder, "-o", out)
    # Recent anndata also lists X itself, under None.
    assert set(_read(out).layers) - {None} == {"spliced", "unspliced"}


def test_geo_prefixed_files_are_found(tmp_path, counts):
    folder = write_10x_mtx(
        tmp_path / "GSM123", counts, barcodes=_barcodes(), ids=IDS, names=NAMES,
        types=TYPES, prefix="GSM123_sample_",
    )
    out = tmp_path / "out.h5ad"
    _ok(folder, "-o", out)
    assert np.array_equal(_read(out).X.toarray(), counts)


def test_two_samples_in_one_folder_are_refused(tmp_path, counts):
    folder = tmp_path / "two"
    for prefix in ("A_", "B_"):
        write_10x_mtx(folder, counts, barcodes=_barcodes(), ids=IDS, names=NAMES,
                      types=TYPES, prefix=prefix)
    result = _convert(folder, "-o", tmp_path / "out.h5ad")
    assert result.exit_code == 1
    assert "'A_', 'B_'" in _out(result)


def test_cell_ranger_2_genome_folders(tmp_path, counts):
    root = tmp_path / "filtered_gene_bc_matrices"
    write_10x_mtx(root / "hg19", counts, barcodes=_barcodes(), ids=IDS, names=NAMES, layout="cr2")
    out = tmp_path / "one.h5ad"
    _ok(root, "-o", out)
    assert _read(out).uns["cellranger"]["genome"] == "hg19"

    write_10x_mtx(root / "mm10", counts[:, :3], barcodes=_barcodes(), ids=IDS[:3],
                  names=NAMES[:3], layout="cr2")
    result = _convert(root, "-o", tmp_path / "two.h5ad")
    assert result.exit_code == 1
    assert "pick one with --genome" in _out(result)

    out = tmp_path / "mm10.h5ad"
    _ok(root, "-o", out, "--genome", "mm10")
    assert np.array_equal(_read(out).X.toarray(), counts[:, :3])


@pytest.mark.parametrize(
    "run,subfolders,layout",
    [
        ("Solo.out/Gene", ["filtered", "raw"], "starsolo"),
        ("outs", ["filtered_feature_bc_matrix", "raw_feature_bc_matrix"], "cr3"),
        ("count", ["sample_filtered_feature_bc_matrix"], "cr3"),
        # Cell Ranger 2's file names, as DropletUtils' write10xCounts writes them.
        ("droplets", ["filtered", "raw"], "cr2"),
        ("droplets", ["filtered"], "cr2"),
    ],
)
def test_a_runs_filtered_and_raw_folders_are_not_taken_for_genomes(tmp_path, counts, run, subfolders, layout):
    """F105: a folder holding a run's filtered/ and raw/ matrices, as
    STARsolo's Gene/ and Cell Ranger's outs/ do, was read as Cell Ranger 2's
    one folder per genome: refused with 'pick one with --genome'; and with
    one such folder, as Cell Ranger multi's count/ holds, converted with its
    name recorded as the genome. Only a Cell Ranger 2 folder (genes.tsv) is
    a genome."""
    root = tmp_path / run
    for name in subfolders:
        write_10x_mtx(root / name, counts, barcodes=_barcodes(), ids=IDS, names=NAMES,
                      types=TYPES, layout=layout)
    out = tmp_path / "out.h5ad"
    result = _convert(root, "-o", out)
    assert result.exit_code == 1
    assert "not Cell Ranger 2's one folder per genome" in _out(result)
    assert f"such as {root.name}/{subfolders[0]}" in _out(result)
    assert not out.exists()

    _ok(root / subfolders[0], "-o", out)
    got = _read(out)
    assert np.array_equal(got.X.toarray(), counts)
    assert "genome" not in got.uns["cellranger"]


def test_cell_ranger_metadata_is_kept_and_written_back(tmp_path, counts):
    comment = '%metadata_json: {"software_version": "cellranger-7.1.0", "format_version": 2}'
    folder = write_10x_mtx(
        tmp_path / "in", counts, barcodes=_barcodes(), ids=IDS, names=NAMES,
        types=TYPES, comments=[comment],
    )
    out = tmp_path / "out.h5ad"
    _ok(folder, "-o", out)
    attrs = _read(out).uns["cellranger"]["attrs"]
    assert attrs["software_version"] == "cellranger-7.1.0"

    back = tmp_path / "back"
    _ok(out, "-o", back, "--to", "10x-mtx")
    with gzip.open(back / "matrix.mtx.gz", "rt") as fh:
        header = [next(fh) for _ in range(2)]
    assert header[1].startswith("%metadata_json:")
    assert '"software_version": "cellranger-7.1.0"' in header[1]


def test_a_metadata_comment_too_long_to_keep_is_left_out_with_a_warning(tmp_path, counts):
    """F221: the `%metadata_json` comment, the one comment kept, was kept
    however long, and its values written into uns one by one. One longer
    than `METADATA_BYTES` is left out, and the matrix still imports."""
    from adata.formats.mtx import METADATA_BYTES

    values = {f"key{i}": i for i in range(10_000)}
    comment = "%metadata_json: " + __import__("json").dumps(values)
    assert len(comment) > METADATA_BYTES
    folder = write_10x_mtx(
        tmp_path / "in", counts, barcodes=_barcodes(), ids=IDS, names=NAMES,
        types=TYPES, comments=[comment],
    )
    out = tmp_path / "out.h5ad"
    result = _ok(folder, "-o", out)
    assert (
        f"Not kept: matrix.mtx.gz's %metadata_json comment, {len(comment) + 1:,} bytes "
        f"long, more than the {METADATA_BYTES:,} adata keeps of it."
    ) in _out(result)
    got = _read(out)
    assert "attrs" not in got.uns["cellranger"]
    assert np.array_equal(got.X.toarray(), counts)


@pytest.mark.perf
def test_features_are_counted_before_they_are_held(tmp_path, counts):
    """F221: features.tsv was read whole, split into lines and fields, and
    only then counted against the matrix, so a features.tsv.gz of a few
    hundred kilobytes inflating to 100 MB was held several times over before
    it was refused. It is counted a block at a time, and refused unheld."""
    from tests.perf_counters import count_allocations

    folder = write_10x_mtx(
        tmp_path / "in", counts, barcodes=_barcodes(), ids=IDS, names=NAMES, types=TYPES
    )
    extra = b"x\ty\tGene Expression\n" * (1 << 16)
    with gzip.open(folder / "features.tsv.gz", "wb", compresslevel=1) as fh:
        for row in zip(IDS, NAMES, TYPES):
            fh.write(("\t".join(row) + "\n").encode())
        for _ in range(80):
            fh.write(extra)
    assert (folder / "features.tsv.gz").stat().st_size < 1e6
    out = tmp_path / "out.h5ad"
    with count_allocations() as peak:
        result = _convert(folder, "-o", out)
    assert result.exit_code == 1
    assert (
        f"features.tsv.gz lists {len(IDS) + 80 * (1 << 16):,} features, but the matrix has "
        f"{len(IDS)} rows"
    ) in _out(result)
    assert not out.exists()
    assert peak[0] < 160e6, f"held {peak[0] / 1e6:.0f} MB"


def test_features_holding_more_than_the_budget_once_read_are_refused(tmp_path, counts, monkeypatch):
    """F221, found in review: each line of features.tsv was capped, but not
    their sum, so a features.tsv.gz of 523 KB, its 32 lines inflating to
    16 MiB each and matching the matrix's 32 rows, made convert hold
    1.25 GB. var holds the features whole, so they are bounded as a 10x
    matrix's are: by `TEXT_BYTES` once read, and `STORED_RATIO` times what
    the file stores."""
    from adata.elements import read as er

    monkeypatch.setattr(er, "TEXT_BYTES", 1 << 20)
    names = [n + "x" * 200_000 for n in NAMES]
    folder = write_10x_mtx(tmp_path / "in", counts, barcodes=_barcodes(), ids=IDS, names=names, types=TYPES)
    out = tmp_path / "out.h5ad"
    result = _convert(folder, "-o", out)
    assert result.exit_code == 1
    assert "features.tsv.gz would hold 1,60" in _out(result)
    assert "more than the 1,048,576 bytes of text adata reads whole, and than 64 times" in _out(result)
    assert not out.exists()

    # Stored as it reads, the same features are no inflation, and import.
    plain = write_10x_mtx(tmp_path / "plain", counts, barcodes=_barcodes(), ids=IDS,
                          names=names, types=TYPES, layout="starsolo")
    _ok(plain, "-o", tmp_path / "plain.h5ad")
    assert list(_read(tmp_path / "plain.h5ad").var["gene_symbols"]) == names


@pytest.mark.parametrize("name", ["barcodes.tsv.gz", "features.tsv.gz"])
def test_a_line_past_the_cap_in_a_folder_is_refused_before_anything_is_written(tmp_path, counts, name):
    """F221: through the converter, a barcodes or features line longer than
    `MAX_LINE_BYTES` (which gzip inflates from a few kilobytes) is refused
    by its number while planning, having held at most that."""
    from adata.formats.textio import MAX_LINE_BYTES

    folder = write_10x_mtx(tmp_path / "in", counts, barcodes=_barcodes(), ids=IDS, names=NAMES, types=TYPES)
    with gzip.open(folder / name, "wb", compresslevel=1) as fh:
        chunk = b"a" * (1 << 20)
        for _ in range((MAX_LINE_BYTES >> 20) + 1):
            fh.write(chunk)
        fh.write(b"\n")
    out = tmp_path / "out.h5ad"
    result = _convert(folder, "-o", out)
    assert result.exit_code == 1
    assert f"{name}, line 1: longer than the {MAX_LINE_BYTES:,} bytes adata reads of one line" in _out(result)
    assert not out.exists()


# ---------------------------------------------------------------------------
# refusals: nothing may be left behind
# ---------------------------------------------------------------------------
# refusals: nothing may be left behind


@pytest.mark.parametrize(
    "spoil,message",
    [
        ("barcodes", "lists 29 barcodes, but the matrix has 30"),
        ("features", "lists 7 features, but the matrix has 8"),
        ("symmetric", "'symmetric'"),
        ("range", "outside"),
        ("short", "has 3 entries"),
    ],
)
def test_a_broken_folder_writes_nothing(tmp_path, counts, spoil, message):
    folder = write_10x_mtx(
        tmp_path / "in", counts, barcodes=_barcodes(), ids=IDS, names=NAMES, types=TYPES,
        layout="starsolo",
    )
    if spoil == "barcodes":
        (folder / "barcodes.tsv").write_text("\n".join(_barcodes()[:-1]) + "\n")
    elif spoil == "features":
        lines = (folder / "features.tsv").read_text().splitlines()[:-1]
        (folder / "features.tsv").write_text("\n".join(lines) + "\n")
    elif spoil == "symmetric":
        text = (folder / "matrix.mtx").read_text().replace("general", "symmetric", 1)
        (folder / "matrix.mtx").write_text(text)
    elif spoil == "range":
        with open(folder / "matrix.mtx", "a") as fh:
            fh.write("99 1 1\n")
        lines = (folder / "matrix.mtx").read_text().splitlines()
        f, c, n = lines[1].split()
        lines[1] = f"{f} {c} {int(n) + 1}"
        (folder / "matrix.mtx").write_text("\n".join(lines) + "\n")
    elif spoil == "short":
        lines = (folder / "matrix.mtx").read_text().splitlines()[:5]
        f, c, _ = lines[1].split()
        lines[1] = f"{f} {c} 4"
        (folder / "matrix.mtx").write_text("\n".join(lines) + "\n")

    out = tmp_path / "out.h5ad"
    result = _convert(folder, "-o", out)
    assert result.exit_code == 1
    assert message in _out(result)
    assert not out.exists()
    assert _debris(tmp_path) == []


@pytest.mark.parametrize(
    "layout,args,message",
    [
        (
            "starsolo2col", ["--feature-type", "Peaks"],
            "No features of type 'Peaks'; features.tsv records no feature types, "
            "so this folder holds gene expression only.",
        ),
        (
            "cr2", ["--feature-type", "Antibody Capture"],
            "No features of type 'Antibody Capture'; genes.tsv records no feature "
            "types, so this folder holds gene expression only.",
        ),
        ("cr3", ["--genome", "hg19"], "no genome per feature"),
        ("cr3", ["--var-names", "symbols"], "--var-names must be one of"),
        ("cr3", ["--compression", "zstd"], "not available for h5ad"),
        ("cr3", ["--layer", "counts"], "does not apply"),
    ],
)
def test_options_that_do_not_fit_are_refused(tmp_path, counts, layout, args, message):
    folder = write_10x_mtx(
        tmp_path / "in", counts, barcodes=_barcodes(), ids=IDS, names=NAMES,
        types=TYPES if layout == "cr3" else None, layout=layout,
    )
    result = _convert(folder, "-o", tmp_path / "out.h5ad", *args)
    assert result.exit_code == 1
    assert message in _out(result)
    assert list(tmp_path.glob("out*")) == []


@pytest.mark.parametrize(
    "layout, prefix, features",
    [
        ("cr2", "", "genes.tsv"),
        ("starsolo2col", "", "features.tsv"),
        ("cr2", "GSM1_", "GSM1_genes.tsv"),  # as GEO serves them
    ],
    ids=["cr2", "starsolo2col", "geo-prefix"],
)
@pytest.mark.parametrize(
    "flags, written",
    [
        (["--feature-type", "Gene Expression"], "out.h5ad"),
        (["--split-feature-types"], "out.Gene_Expression.h5ad"),
    ],
    ids=["feature-type", "split"],
)
def test_the_type_flags_take_an_untyped_folder_as_gene_expression(
    tmp_path, counts, layout, prefix, features, flags, written
):
    """#127: --feature-type and --split-feature-types were refused on a
    folder whose features file has no type column, so a pipeline had to
    look inside each 10x input before it chose its flags. Such a folder
    (Cell Ranger 2, older STARsolo) holds gene expression alone."""
    folder = write_10x_mtx(
        tmp_path / "in", counts, barcodes=_barcodes(), ids=IDS, names=NAMES,
        layout=layout, prefix=prefix,
    )
    plain = tmp_path / "plain.h5ad"
    _ok(folder, "-o", plain)

    result = _ok(folder, "-o", tmp_path / "out.h5ad", *flags)

    assert sorted(p.name for p in tmp_path.glob("out*.h5ad")) == [written]
    got, expected = _read(tmp_path / written), _read(plain)
    assert list(got.obs_names) == list(expected.obs_names)
    assert list(got.var_names) == list(expected.var_names)
    assert list(got.var.columns) == list(expected.var.columns)
    for name in expected.var.columns:
        assert list(got.var[name]) == list(expected.var[name]), name
    assert "feature_types" not in got.var.columns
    assert got.X.dtype == expected.X.dtype
    assert np.array_equal(got.X.toarray(), expected.X.toarray())
    assert (
        f"Warning: {features} records no feature types; every feature is taken "
        "as 'Gene Expression', the only type such a folder holds."
    ) in _out(result)
    assert _debris(tmp_path) == []


@pytest.mark.parametrize("flags", [["--feature-type", "Gene Expression"], ["--split-feature-types"]])
def test_a_genes_tsv_with_a_third_column_refuses_the_type_flags(tmp_path, counts, flags):
    """GEO often serves a Cell Ranger 3 features.tsv renamed genes.tsv, as
    old Seurat wanted, antibodies and all. Its third column is not read (as
    in scanpy), so taking the folder as gene expression would keep the
    antibodies; the flags are refused, saying what to do."""
    folder = tmp_path / "in"
    write_10x_mtx(
        folder, counts, barcodes=_barcodes(), ids=IDS, names=NAMES, types=TYPES,
        layout="starsolo",
    )
    (folder / "features.tsv").rename(folder / "genes.tsv")

    result = _convert(folder, "-o", tmp_path / "out.h5ad", *flags)

    assert result.exit_code == 1
    assert (
        "genes.tsv has a third column, which is not read: Cell Ranger 2's "
        "genes.tsv records no feature types, and scanpy ignores it. If it holds "
        "Cell Ranger 3's feature types, name the file features.tsv to filter on them."
    ) in _out(result)
    assert list(tmp_path.glob("out*")) == []
    # Without the flags it converts as before, the third column unread.
    _ok(folder, "-o", tmp_path / "plain.h5ad")


def _r_quoted(value: str) -> str:
    """A string as R's `write.table(quote = TRUE, qmethod = "double")` writes it."""
    return '"' + value.replace('"', '""') + '"'


@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_a_quoted_folder_imports_with_the_names_pandas_reads(tmp_path, counts, suffix):
    """F214: barcodes and features written by R's write.table, which quotes
    every name, kept their quotes in obs and var, where pandas -- as
    scanpy's read_10x_mtx called it before 1.12.5 -- unquotes them, as R's
    read.delim does."""
    pd = pytest.importorskip("pandas")
    names = list(NAMES)
    names[3], names[4] = 'say "hi"', "tab\there"
    folder = write_10x_mtx(
        tmp_path / "in", counts, barcodes=[_r_quoted(b) for b in _barcodes()],
        ids=[_r_quoted(i) for i in IDS], names=[_r_quoted(n) for n in names],
        types=[_r_quoted(t) for t in TYPES],
    )
    out = tmp_path / f"out{suffix}"
    _ok(folder, "-o", out, "--var-names", "gene_symbols")
    # As scanpy 1.12.4 read them: pandas' defaults.
    features = pd.read_csv(folder / "features.tsv.gz", header=None, sep="\t")
    cells = pd.read_csv(folder / "barcodes.tsv.gz", header=None)
    got = _read(out)
    assert list(got.obs_names) == list(cells[0]) == _barcodes()
    assert list(got.var_names) == list(features[1]) == names
    assert list(got.var["gene_ids"]) == list(features[0]) == IDS
    assert list(got.var["feature_types"]) == list(features[2]) == TYPES
    assert np.array_equal(got.X.toarray(), counts)


def test_names_pandas_takes_for_missing_stay_text(tmp_path, counts):
    """A gene may be named nan or NA (FlyBase has one named nan). Names are
    read as text, as scanpy reads them since 1.12.5, where pandas' defaults
    took them for missing values (scverse/scanpy#4329)."""
    import csv

    pd = pytest.importorskip("pandas")
    names = ["nan", "NA", "NaN", "null", "None", "n/a", "#N/A", "B"]
    barcodes = _barcodes()
    barcodes[0], barcodes[1] = "NA", "nan"
    folder = write_10x_mtx(
        tmp_path / "in", counts, barcodes=barcodes, ids=IDS, names=names, types=TYPES,
    )
    out = tmp_path / "out.h5ad"
    _ok(folder, "-o", out, "--var-names", "gene_symbols")

    def literal(path):  # scanpy 1.12.5's _read_str_tsv
        return pd.read_csv(
            path, sep="\t", header=None, dtype=str, na_filter=False, quoting=csv.QUOTE_NONE
        )

    got = _read(out)
    assert list(got.var_names) == list(literal(folder / "features.tsv.gz")[1]) == names
    assert list(got.obs_names) == list(literal(folder / "barcodes.tsv.gz")[0]) == barcodes


@pytest.mark.parametrize("where", ["features", "barcodes"])
def test_a_quote_that_does_not_close_on_its_line_is_refused(tmp_path, monkeypatch, counts, where):
    """F214: a quoted field is read within its line. One that does not close
    there, which pandas would read on into the lines below, is refused with
    its line while the conversion is planned, so nothing is written."""
    from adata.conversion import mtx

    def refuse(*args, **kwargs):
        raise AssertionError("the write started")

    monkeypatch.setattr(mtx.MtxImport, "write", refuse)
    ids, barcodes = list(IDS), _barcodes()
    if where == "features":
        ids[2] = '"' + ids[2]
    else:
        barcodes[2] = '"' + barcodes[2]
    folder = write_10x_mtx(
        tmp_path / "in", counts, barcodes=barcodes, ids=ids, names=NAMES, types=TYPES,
    )
    out = tmp_path / "out.h5ad"
    result = _convert(folder, "-o", out)
    assert result.exit_code == 1
    assert (
        f"{where}.tsv.gz, line 3: a field opens with a double quote that does not "
        "close on its line"
    ) in _out(result)
    assert not out.exists()
    assert _debris(tmp_path) == []


def test_a_single_mtx_file_points_to_its_folder(tmp_path, counts):
    path = write_mtx_file(tmp_path / "matrix.mtx", counts)
    result = _convert(path, "-o", tmp_path / "out.h5ad")
    assert result.exit_code == 1
    assert "import sparse" in _out(result)


def test_a_zarr_store_is_not_taken_for_a_matrix_folder(tmp_path, cr3):
    store = tmp_path / "s.zarr"
    _ok(cr3, "-o", store)
    out = tmp_path / "copy.h5ad"
    _ok(store, "-o", out)
    assert _read(out).shape == (N_CELLS, len(IDS))


# ---------------------------------------------------------------------------
# export


def _text(path: Path) -> str:
    with gzip.open(path, "rt") if path.suffix == ".gz" else open(path) as fh:
        return fh.read()


def test_import_then_export_gives_back_the_same_files(cr3, tmp_path):
    store = tmp_path / "s.h5ad"
    _ok(cr3, "-o", store)
    back = tmp_path / "back"
    _ok(store, "-o", back, "--to", "10x-mtx")

    for name in ("matrix.mtx.gz", "barcodes.tsv.gz", "features.tsv.gz"):
        assert _text(back / name) == _text(cr3 / name), name


@pytest.mark.parametrize("layout", ["csr", "csc", "dense"])
def test_export_from_any_layout_reads_back_in_scipy(tmp_path, counts, layout):
    X = {"csr": sparse.csr_matrix, "csc": sparse.csc_matrix, "dense": np.asarray}[layout](
        counts.astype(np.int32)
    )
    store = tmp_path / "s.h5ad"
    ad.AnnData(
        X=X,
        obs={"_": np.zeros(N_CELLS)},
        var={"gene_ids": IDS, "feature_types": TYPES},
    ).write_h5ad(store)
    folder = tmp_path / "out"
    _ok(store, "-o", folder, "--to", "10x-mtx")

    back = mmread(str(folder / "matrix.mtx.gz"))
    assert np.array_equal(back.toarray().T, counts)
    assert "integer" in _text(folder / "matrix.mtx.gz").splitlines()[0]


@pytest.mark.parametrize("layout", ["csr", "csc", "dense"])
def test_export_writes_entries_in_the_order_the_matrix_stores_them(tmp_path, counts, layout):
    """F216: the docs said the export writes entries in barcode order, but a
    CSC X is written gene by gene, the order it stores them in; scipy reads
    either as the same matrix. The docs now say which order each gives."""
    X = {"csr": sparse.csr_matrix, "csc": sparse.csc_matrix, "dense": np.asarray}[layout](
        counts.astype(np.int32)
    )
    store = tmp_path / "s.h5ad"
    ad.AnnData(X=X, var={"gene_ids": IDS, "feature_types": TYPES}).write_h5ad(store)
    folder = tmp_path / "out"
    _ok(store, "-o", folder, "--to", "10x-mtx")

    lines = [line for line in _text(folder / "matrix.mtx.gz").splitlines() if not line.startswith("%")]
    entries = [tuple(int(v) for v in line.split()[:2]) for line in lines[1:]]
    by_gene = layout == "csc"
    order = sorted(entries, key=(lambda e: e) if by_gene else (lambda e: (e[1], e[0])))
    assert entries == order, "gene by gene from CSC, barcode by barcode otherwise"
    assert np.array_equal(mmread(str(folder / "matrix.mtx.gz")).toarray().T, counts)

    page = (Path(__file__).parents[1] / "docs/reference/formats/10x-mtx.md").read_text()
    assert "gene by gene from a CSC" in " ".join(page.split())


def test_export_uncompressed_with_a_layer(cr3, tmp_path, counts):
    store = tmp_path / "s.h5ad"
    _ok(cr3, "-o", store)
    obj = ad.read_h5ad(store)
    obj.layers["counts"] = obj.X.copy()
    obj.X = obj.X.astype(np.float32) / 2
    obj.write_h5ad(store)

    folder = tmp_path / "plain"
    _ok(store, "-o", folder, "--to", "10x-mtx", "--layer", "counts", "--compression", "none")
    assert sorted(p.name for p in folder.iterdir()) == [
        "barcodes.tsv", "features.tsv", "matrix.mtx",
    ]
    assert np.array_equal(mmread(str(folder / "matrix.mtx")).toarray().T, counts)

    result = _ok(store, "-o", tmp_path / "x", "--to", "10x-mtx")
    assert "holds float64 values" in _out(result)


def test_export_overwrites_an_existing_folder_only_when_asked(cr3, tmp_path):
    store = tmp_path / "s.h5ad"
    _ok(cr3, "-o", store)
    folder = tmp_path / "out"
    _ok(store, "-o", folder, "--to", "10x-mtx")

    result = _convert(store, "-o", folder, "--to", "10x-mtx")
    assert result.exit_code == 1
    assert "--overwrite" in _out(result)

    _ok(store, "-o", folder, "--to", "10x-mtx", "--overwrite")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        ["filtered_feature_bc_matrix", "s.h5ad", "out"]
    )


@pytest.mark.parametrize("version", [2, 3])
def test_a_folder_output_inside_the_zarr_input_is_refused(cr3, tmp_path, version):
    """F173: an MTX output skipped the output check every store output
    passes, so `--to 10x-mtx -o in.zarr/mtx --force` wrote matrix.mtx and
    its tables among the chunks of the store being read, exit 0. The check
    that refuses an output inside a Zarr input covers a folder of files
    too."""
    store = tmp_path / "in.zarr"
    _ok(cr3, "-o", store, "--zarr-format", str(version))
    before = sorted(p.relative_to(store).as_posix() for p in store.rglob("*"))

    result = _convert(store, "--to", "10x-mtx", "-o", store / "mtx", "--force")
    assert result.exit_code == 1, _out(result)
    assert "Output path is the input" in _out(result)
    assert sorted(p.relative_to(store).as_posix() for p in store.rglob("*")) == before
    assert np.array_equal(_read(store).X.toarray(), _counts())


@pytest.mark.parametrize(
    "target,args",
    [
        ("mtx", ["--to", "10x-mtx", "--force"]),
        ("out.h5ad", []),
        ("_index", ["--to", "h5ad", "--overwrite"]),
    ],
    ids=["mtx-folder", "h5ad", "over-one-of-its-arrays"],
)
def test_an_output_through_a_link_into_the_zarr_input_is_refused(cr3, tmp_path, target, args):
    """F173: the check compared the folders an output is written into with
    the store by name only, so through a link into the store -- `link`
    pointing at in.zarr/var -- `-o link/mtx` wrote into it, and `-o
    link/_index --overwrite` replaced one of the store's own arrays with a
    whole store, exit 0. Those folders are judged as the filesystem
    resolves them."""
    store = tmp_path / "in.zarr"
    _ok(cr3, "-o", store, "--zarr-format", "2")
    before = sorted(p.relative_to(store).as_posix() for p in store.rglob("*"))
    link = tmp_path / "link"
    link.symlink_to(store / "var", target_is_directory=True)

    result = _convert(store, "-o", link / target, *args)
    assert result.exit_code == 1, _out(result)
    assert "Output path is the input" in _out(result)
    assert sorted(p.relative_to(store).as_posix() for p in store.rglob("*")) == before
    adata = _read(store)
    assert np.array_equal(adata.X.toarray(), _counts())
    assert list(adata.var_names) == IDS


def test_an_output_beside_the_zarr_input_named_through_it_is_written(cr3, tmp_path):
    """F173, the same check: it matched the folders an output is written
    into by name, so `-o in.zarr/../out.h5ad`, beside the store, was
    refused as one inside it. Judged as the filesystem resolves it, it is
    written."""
    store = tmp_path / "in.zarr"
    _ok(cr3, "-o", store)
    _ok(store, "-o", store / ".." / "out.h5ad")
    assert np.array_equal(_read(tmp_path / "out.h5ad").X.toarray(), _counts())


@pytest.mark.parametrize(
    "args,message",
    [
        (["--compression", "lzf"], "gzipped or not"),
        (["--genome", "hg19"], "does not apply"),
    ],
)
def test_export_refuses_options_that_do_not_fit(cr3, tmp_path, args, message):
    store = tmp_path / "s.h5ad"
    _ok(cr3, "-o", store)
    result = _convert(store, "-o", tmp_path / "out", "--to", "10x-mtx", *args)
    assert result.exit_code == 1
    assert message in _out(result)
    assert not (tmp_path / "out").exists()


def test_a_barcode_with_a_tab_is_refused(tmp_path, counts):
    store = tmp_path / "s.h5ad"
    ad.AnnData(
        X=sparse.csr_matrix(counts.astype(np.int32)),
        obs={"_": np.zeros(N_CELLS)},
        var={"gene_ids": IDS, "feature_types": TYPES},
    ).write_h5ad(store)
    obj = ad.read_h5ad(store)
    obj.obs_names = ["a\tb"] + _barcodes()[1:]
    obj.write_h5ad(store)

    result = _convert(store, "-o", tmp_path / "out", "--to", "10x-mtx")
    assert result.exit_code == 1
    assert "tab or a line break" in _out(result)
    assert not (tmp_path / "out").exists()
    assert _debris(tmp_path) == []


def _store_named(tmp_path: Path, counts, *, barcodes=None, names=None, ids=None) -> Path:
    store = tmp_path / "s.h5ad"
    obj = ad.AnnData(
        X=sparse.csr_matrix(counts.astype(np.int32)),
        obs={"_": np.zeros(N_CELLS)},
        var={"gene_ids": ids or IDS, "gene_symbols": names or NAMES, "feature_types": TYPES},
    )
    obj.obs_names = barcodes or _barcodes()
    obj.var_names = IDS
    obj.write_h5ad(store)
    return store


@pytest.mark.parametrize(
    "where,value,message",
    [
        ("barcode", '"AAAC-1', "A barcode starts with a double quote"),
        ("name", '"quoted', "A feature name contains a double quote"),
        ("barcode", "", "A barcode is empty"),
        ("barcode", "AAAC,1", "A barcode contains a comma"),
        ("id", "", "A feature id is empty"),
    ],
)
def test_names_pandas_and_r_would_misread_are_refused(tmp_path, counts, where, value, message):
    """F106: a name starting with a double quote was written as it was, and
    pandas (so scanpy) and R read it as a quoted field running on into the
    next lines; an empty barcode made a blank line, which they skip, moving
    every later barcode up a row. Found in review: scanpy reads barcodes.tsv
    as comma-separated, so a comma cut a barcode short, and pandas reads an
    empty id as missing."""
    barcodes, names, ids = _barcodes(), list(NAMES), list(IDS)
    if where == "barcode":
        barcodes[3] = value
    elif where == "id":
        ids[3] = value
    else:
        names[3] = value
    store = _store_named(tmp_path, counts, barcodes=barcodes, names=names, ids=ids)
    out = tmp_path / "out"
    result = _convert(store, "-o", out, "--to", "10x-mtx")
    assert result.exit_code == 1
    assert message in _out(result)
    assert not out.exists()
    assert _debris(tmp_path) == []


@pytest.mark.parametrize(
    "where,value,message",
    [
        ("name", '"quoted', "A feature name contains a double quote"),
        ("name", 'say "hi"', "A feature name contains a double quote"),
        ("id", 'ENSG"1', "A feature id contains a double quote"),
        ("name", "tab\there", "A feature name contains a tab or a line break"),
        ("barcode", '"AAAC-1', "A barcode starts with a double quote"),
    ],
    ids=["name-leading", "name-inner", "id-inner", "name-tab", "barcode-leading"],
)
def test_a_name_that_would_need_quotes_is_refused_not_quoted(tmp_path, counts, where, value, message):
    """F214: the import now unquotes a field that opens with a quote, as
    pandas reads it, while scanpy 1.12.5 and later read the quotes as part
    of the name, and so does Seurat's Read10X in barcodes. Seurat may read
    features.tsv with R's read.delim, which starts a quoted field at a quote
    anywhere in a field. Readers disagree, and Cell Ranger never quotes, so
    the export refuses a feature field holding a quote, or a barcode
    starting with one, rather than quoting it, and says why."""
    names, ids, barcodes = list(NAMES), list(IDS), _barcodes()
    {"name": names, "id": ids, "barcode": barcodes}[where][3] = value
    out = tmp_path / "out"
    store = _store_named(tmp_path, counts, names=names, ids=ids, barcodes=barcodes)
    result = _convert(store, "-o", out, "--to", "10x-mtx")
    assert result.exit_code == 1
    assert message in _out(result)
    assert "scanpy 1.12.5 and later, and Seurat for barcodes, read the quotes as part of the name" in _out(result)
    assert "Cell Ranger never writes them, so names are not quoted" in _out(result)
    assert not out.exists()
    assert _debris(tmp_path) == []


def test_barcodes_holding_quotes_round_trip_through_the_import(tmp_path, counts):
    """F214: with the import unquoting a field that opens with a quote, a
    barcode holding one anywhere else, which the export writes as it is,
    must still come back as it was written, as pandas reads it too. (A
    feature field may hold no quote at all: see the refusals above.)"""
    pd = pytest.importorskip("pandas")
    barcodes = _barcodes()
    barcodes[5], barcodes[6] = 'AAAC"1', 'AAAG""2"'
    store = _store_named(tmp_path, counts, barcodes=barcodes)
    folder, back = tmp_path / "out", tmp_path / "back.h5ad"
    _ok(store, "-o", folder, "--to", "10x-mtx")
    _ok(folder, "-o", back, "--var-names", "gene_symbols")
    cells = pd.read_csv(folder / "barcodes.tsv.gz", header=None, sep="\t")
    source, got = ad.read_h5ad(store), _read(back)
    assert list(got.obs_names) == list(source.obs_names) == list(cells[0]) == barcodes
    assert list(got.var_names) == NAMES


def test_an_empty_name_reads_back_in_pandas(tmp_path, counts):
    """An empty name is exported: pandas reads it as missing, as it reads a
    gap in the table it came from. (A quote inside a name used to be
    exported too; F214 refuses it, since R's read.delim reads on from it.)"""
    pd = pytest.importorskip("pandas")
    names = list(NAMES)
    names[4] = ""
    out = tmp_path / "out"
    _ok(_store_named(tmp_path, counts, names=names), "-o", out, "--to", "10x-mtx")
    # As scanpy's read_10x_mtx read it up to 1.12.4.
    features = pd.read_csv(out / "features.tsv.gz", header=None, sep="\t")
    assert list(features[1].fillna("")) == names


def test_a_probe_level_matrix_exports_its_probe_ids(tmp_path, counts):
    """F045: an imported Flex matrix exported its gene ids as the feature
    ids, the same for several probes, and lost the probe ids."""
    from tests.conftest import write_10x_h5

    pd = pytest.importorskip("pandas")
    probes = [f"ENSG{i // 2}|G{i // 2}|h{i}" for i in range(len(IDS))]
    h5 = write_10x_h5(
        tmp_path / "flex.h5", counts, barcodes=_barcodes(), ids=probes,
        names=[f"G{i // 2}|h{i}" for i in range(len(IDS))],
        probe_gene_ids=[f"ENSG{i // 2}" for i in range(len(IDS))],
    )
    store, out = tmp_path / "flex.h5ad", tmp_path / "out"
    _ok(h5, "-o", store, "--make-unique")
    _ok(store, "-o", out, "--to", "10x-mtx")
    # As scanpy's read_10x_mtx reads it.
    features = pd.read_csv(out / "features.tsv.gz", header=None, sep="\t")
    assert list(features[0]) == probes


def test_a_folder_output_needs_to(cr3, tmp_path):
    store = tmp_path / "s.h5ad"
    _ok(cr3, "-o", store)
    result = _convert(store, "-o", tmp_path / "out")
    assert result.exit_code == 1
    assert "--to 10x-mtx" in _out(result)


def test_export_writes_the_whole_uint64_range_exactly(tmp_path):
    """Found in review: values above INT64_MAX wrapped negative, and the
    int64 minimum hung the formatter."""
    values = np.array([np.iinfo(np.uint64).max, 2**63, 1], dtype=np.uint64)
    store = tmp_path / "s.h5ad"
    ad.AnnData(
        X=sparse.csr_matrix((values, [0, 1, 0], [0, 2, 3]), shape=(2, 2)),
        obs={"_": np.zeros(2)},
        var={"gene_ids": ["a", "b"], "feature_types": ["Gene Expression"] * 2},
    ).write_h5ad(store)
    folder = tmp_path / "out"
    _ok(store, "-o", folder, "--to", "10x-mtx")

    lines = _text(folder / "matrix.mtx.gz").splitlines()
    assert lines[0].endswith("integer general")
    assert lines[-3:] == [
        f"1 1 {np.iinfo(np.uint64).max}",
        f"2 1 {2**63}",
        "1 2 1",
    ]
