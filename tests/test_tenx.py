"""Tests for `adata convert` to and from 10x Genomics HDF5 matrices.

The fixtures are built the way Cell Ranger writes them (see conftest). What
anndata reads back from our h5ad is checked here against the counts the
fixture was built from; agreement with scanpy itself is checked in
test_external_readers.py, which needs scanpy's environment.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

import h5py
import numpy as np
import pytest
from typer.testing import CliRunner

from adata.cli import app
from tests.conftest import write_10x_h5, write_10x_v2_h5

ad = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")
sparse = pytest.importorskip("scipy.sparse")

runner = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")

N_CELLS = 24
IDS = [f"ENSG{i:05d}" for i in range(6)] + ["CD3", "CD4"]
NAMES = ["A", "B", "B", "C", "D", "E", "CD3_TotalSeqB", "CD4_TotalSeqB"]
TYPES = ["Gene Expression"] * 6 + ["Antibody Capture"] * 2


def _out(result) -> str:
    text = result.stdout + (result.stderr or "")
    return " ".join(_ANSI.sub("", text).split())


def _barcodes(n: int = N_CELLS) -> List[str]:
    return [f"AAACCCAAG{i:07d}-1" for i in range(n)]


def _counts(n_cells: int = N_CELLS, n_features: int = len(IDS), seed: int = 0):
    counts = np.random.default_rng(seed).poisson(0.7, (n_cells, n_features))
    counts[-1] = 0
    return counts


def _read(path: Path):
    return ad.read_zarr(path) if path.suffix == ".zarr" else ad.read_h5ad(path)


def _convert(*args: str):
    return runner.invoke(app, ["convert", *map(str, args)])


def _ok(*args: str):
    result = _convert(*args)
    assert result.exit_code == 0, _out(result)
    return result


@pytest.fixture
def counts():
    return _counts()


@pytest.fixture
def tenx(tmp_path, counts) -> Path:
    return write_10x_h5(
        tmp_path / "filtered_feature_bc_matrix.h5",
        counts,
        barcodes=_barcodes(),
        ids=IDS,
        names=NAMES,
        types=TYPES,
        extra={"pattern": [""] * 6 + ["5PNNNNNNNNNN(BC)"] * 2},
    )


# ---------------------------------------------------------------------------
# import


@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_import_maps_the_matrix_as_scanpy_does(tenx, tmp_path, counts, suffix):
    out = tmp_path / f"out{suffix}"
    _ok(tenx, "-o", out, "--var-names", "gene_symbols")
    got = _read(out)

    assert got.X.dtype == np.dtype("int32"), "counts stay integers"
    assert np.array_equal(got.X.toarray(), counts)
    assert list(got.obs_names) == _barcodes()
    assert list(got.var_names) == NAMES
    assert list(got.var.columns) == ["gene_ids", "feature_types", "genome", "pattern"]
    assert list(got.var["gene_ids"]) == IDS
    assert list(got.var["feature_types"]) == TYPES
    assert set(got.var["genome"]) == {"GRCh38"}
    # Encoded as anndata's own writer would: repeated strings as categoricals.
    assert got.var["feature_types"].dtype == "category"
    assert got.var["gene_ids"].dtype != "category"


def test_import_keeps_the_run_metadata(tenx, tmp_path):
    out = tmp_path / "out.h5ad"
    _ok(tenx, "-o", out)
    meta = _read(out).uns["cellranger"]
    assert meta["layout"] == 3
    assert list(meta["feature_tag_keys"]) == ["genome", "pattern"]
    assert meta["attrs"]["software_version"] == "cellranger-8.0.1"
    assert list(meta["attrs"]["original_gem_groups"]) == [1]


def test_import_warns_about_repeated_names_and_can_fix_them(tenx, tmp_path):
    result = _ok(tenx, "-o", tmp_path / "dup.h5ad", "--var-names", "gene_symbols")
    assert "1 var names repeat an earlier one" in _out(result)

    out = tmp_path / "unique.h5ad"
    result = _ok(tenx, "-o", out, "--var-names", "gene_symbols", "--make-unique")
    assert "repeat an earlier one" not in _out(result)
    expected = ad.AnnData(np.zeros((1, len(NAMES))), var=pd.DataFrame(index=NAMES))
    expected.var_names_make_unique()
    assert list(_read(out).var_names) == list(expected.var_names)


def test_var_names_are_the_gene_ids_by_default(tenx, tmp_path):
    """Symbols repeat (the fixture repeats one, as real references do), so
    naming var by them needed --make-unique; ids do not."""
    out = tmp_path / "ids.h5ad"
    result = _ok(tenx, "-o", out)
    assert "repeat an earlier one" not in _out(result)
    got = _read(out)
    assert list(got.var_names) == IDS
    assert list(got.var.columns) == ["gene_symbols", "feature_types", "genome", "pattern"]
    assert list(got.var["gene_symbols"]) == NAMES


def test_a_feature_type_can_be_kept_on_its_own(tenx, tmp_path, counts):
    out = tmp_path / "rna.h5ad"
    result = _ok(tenx, "-o", out, "--feature-type", "Gene Expression")
    assert "keeping 6 features" in _out(result)
    got = _read(out)
    assert list(got.var_names) == IDS[:6]
    assert np.array_equal(got.X.toarray(), counts[:, :6])


def test_split_feature_types_writes_one_output_each(tenx, tmp_path, counts):
    out = tmp_path / "sample.h5ad"
    _ok(tenx, "-o", out, "--split-feature-types")

    rna = _read(tmp_path / "sample.Gene_Expression.h5ad")
    adt = _read(tmp_path / "sample.Antibody_Capture.h5ad")
    assert not out.exists()
    assert np.array_equal(rna.X.toarray(), counts[:, :6])
    assert np.array_equal(adt.X.toarray(), counts[:, 6:])
    assert list(adt.var_names) == IDS[6:]
    assert list(rna.obs_names) == list(adt.obs_names) == _barcodes()


def test_split_names_its_outputs_like_split_does(tmp_path):
    """Two types that sanitise to the same stem must not overwrite each other."""
    h5 = write_10x_h5(
        tmp_path / "m.h5", _counts(n_features=2), barcodes=_barcodes(),
        ids=["a", "b"], names=["a", "b"], types=["A/B", "A B"],
    )
    _ok(h5, "-o", tmp_path / "m.zarr", "--split-feature-types")
    assert sorted(p.name for p in tmp_path.glob("m.*.zarr")) == ["m.A_B.zarr", "m.A_B_1.zarr"]


@pytest.mark.parametrize(
    "extra,message",
    [
        (["--feature-type", "Peaks"], "No features of type 'Peaks'; this file has: Gene Expression, Antibody Capture"),
        (["--feature-type", "Gene Expression", "--split-feature-types"], "pass one or the other"),
        (["--genome", "mm10"], "No features of genome 'mm10'; this file has: GRCh38"),
        (["--var-names", "symbols"], "--var-names must be one of"),
        (["--layer", "counts"], "--layer does not apply when converting 10x-h5 to h5ad"),
        (["--compression", "gzip"], "--compression does not apply"),
    ],
)
def test_bad_import_options_are_refused_before_writing(tenx, tmp_path, extra, message):
    out = tmp_path / "out.h5ad"
    result = _convert(tenx, "-o", out, *extra)
    assert result.exit_code == 1
    assert message in _out(result)
    assert not out.exists()


def test_a_genome_filter_keeps_that_genomes_features(tmp_path):
    counts = _counts(n_features=4)
    h5 = write_10x_h5(
        tmp_path / "barnyard.h5", counts, barcodes=_barcodes(),
        ids=list("abcd"), names=list("ABCD"), genomes=["GRCh38", "mm10", "GRCh38", "mm10"],
    )
    out = tmp_path / "mouse.h5ad"
    _ok(h5, "-o", out, "--genome", "mm10")
    got = _read(out)
    assert list(got.var_names) == ["b", "d"]
    assert np.array_equal(got.X.toarray(), counts[:, [1, 3]])


def test_a_probe_barcode_matrix_names_genes_and_probes(tmp_path):
    h5 = write_10x_h5(
        tmp_path / "flex.h5", _counts(n_features=4), barcodes=_barcodes(),
        ids=["p1", "p2", "p3", "p4"], names=["G1", "G1", "G2", "G3"],
        probe_gene_ids=["E1", "E1", "E2", "E3"],
        untagged={"filtered_probes": [True, False, True, True]},
        filtered_barcodes=[i % 2 == 0 for i in range(N_CELLS)],
    )
    out = tmp_path / "flex.h5ad"
    _ok(h5, "-o", out)
    got = _read(out)
    assert list(got.var_names) == ["E1", "E1", "E2", "E3"]
    assert list(got.var["gene_symbols"]) == ["G1", "G1", "G2", "G3"]
    assert list(got.var["probe_ids"]) == ["p1", "p2", "p3", "p4"]
    assert got.var["filtered_probes"].dtype == bool
    assert list(got.var["filtered_probes"]) == [True, False, True, True]
    assert got.obs["filtered_barcodes"].dtype == bool
    assert list(got.obs["filtered_barcodes"]) == [i % 2 == 0 for i in range(N_CELLS)]


def _v2(tmp_path: Path, genomes=("hg19", "mm10")) -> Path:
    return write_10x_v2_h5(
        tmp_path / "v2.h5",
        {
            genome: (_counts(n_features=3, seed=i), _barcodes(), [f"{genome}_{j}" for j in range(3)], list("xyz"))
            for i, genome in enumerate(genomes)
        },
    )


def test_a_cell_ranger_2_file_needs_a_genome_when_it_has_several(tmp_path):
    h5 = _v2(tmp_path)
    result = _convert(h5, "-o", tmp_path / "out.h5ad")
    assert result.exit_code == 1
    assert "holds 2 genomes (hg19, mm10); pick one with --genome" in _out(result)

    out = tmp_path / "mm10.h5ad"
    _ok(h5, "-o", out, "--genome", "mm10")
    got = _read(out)
    assert list(got.var_names) == ["mm10_0", "mm10_1", "mm10_2"]
    assert list(got.var.columns) == ["gene_symbols"]
    assert list(got.var["gene_symbols"]) == list("xyz")
    assert np.array_equal(got.X.toarray(), _counts(n_features=3, seed=1))
    assert got.uns["cellranger"]["genome"] == "mm10"
    assert got.uns["cellranger"]["layout"] == 2


def test_a_cell_ranger_2_file_with_one_genome_needs_no_flag(tmp_path):
    out = tmp_path / "out.h5ad"
    _ok(_v2(tmp_path, genomes=("hg19",)), "-o", out)
    assert _read(out).shape == (N_CELLS, 3)


@pytest.mark.parametrize(
    "extra,message",
    [
        (["--genome", "dm6"], "No genome 'dm6' in this file; it has: hg19, mm10"),
        (
            ["--genome", "hg19", "--feature-type", "Peaks"],
            "No features of type 'Peaks'; Cell Ranger 2's layout records no "
            "feature types, so this file holds gene expression only.",
        ),
    ],
)
def test_bad_cell_ranger_2_options_are_refused(tmp_path, extra, message):
    result = _convert(_v2(tmp_path), "-o", tmp_path / "o.h5ad", *extra)
    assert result.exit_code == 1
    assert message in _out(result)
    assert list(tmp_path.glob("o*")) == []


def _same_conversion(got, expected) -> None:
    assert list(got.obs_names) == list(expected.obs_names)
    assert list(got.var_names) == list(expected.var_names)
    assert list(got.var.columns) == list(expected.var.columns)
    for name in expected.var.columns:
        assert list(got.var[name]) == list(expected.var[name]), name
    assert got.X.dtype == expected.X.dtype
    assert np.array_equal(got.X.toarray(), expected.X.toarray())


@pytest.mark.parametrize(
    "flags, written",
    [
        (["--feature-type", "Gene Expression"], "o.h5ad"),
        (["--split-feature-types"], "o.Gene_Expression.h5ad"),
    ],
    ids=["feature-type", "split"],
)
def test_the_type_flags_take_a_cell_ranger_2_file_as_gene_expression(tmp_path, flags, written):
    """#127: --feature-type and --split-feature-types were refused on a Cell
    Ranger 2 file, so a pipeline had to know each input's 10x version before
    it chose its flags. Cell Ranger 2 measured gene expression alone."""
    h5 = _v2(tmp_path)
    plain = tmp_path / "plain.h5ad"
    _ok(h5, "-o", plain, "--genome", "hg19")

    result = _ok(h5, "-o", tmp_path / "o.h5ad", "--genome", "hg19", *flags)

    assert sorted(p.name for p in tmp_path.glob("o*.h5ad")) == [written]
    _same_conversion(_read(tmp_path / written), _read(plain))
    assert (
        "Warning: Cell Ranger 2's layout records no feature types; every feature "
        "is taken as 'Gene Expression', the only type such a file holds."
    ) in _out(result)


def test_an_inconsistent_matrix_is_refused_before_writing(tenx, tmp_path):
    with h5py.File(tenx, "a") as f:
        del f["matrix/barcodes"]
        f["matrix/barcodes"] = np.array([b"x"] * 3)
    out = tmp_path / "out.h5ad"
    result = _convert(tenx, "-o", out)
    assert result.exit_code == 1
    assert "Inconsistent 10x matrix" in _out(result) and "3 barcodes" in _out(result)
    assert not out.exists()


def _spoil(path: Path, how: str) -> None:
    with h5py.File(path, "a") as f:
        m = f["matrix"]
        if how == "feature_type":
            del m["features/feature_type"]
            m["features/feature_type"] = np.array([b"Gene Expression"] * 3)
        elif how == "a tag":
            del m["features/pattern"]
            m["features/pattern"] = np.array([b""] * 5)
        elif how == "gene_id":
            m["features/gene_id"] = np.array([b"E1"] * 2)
        elif how == "filtered_barcodes":
            m["filtered_barcodes"] = np.ones(N_CELLS - 1, dtype=bool)
        elif how == "indptr end":
            indptr = m["indptr"][...]
            indptr[-1] -= 1
            m["indptr"][...] = indptr
        elif how == "indptr start":
            indptr = m["indptr"][...]
            indptr[0] = 1
            m["indptr"][...] = indptr
        elif how == "indptr order":
            indptr = m["indptr"][...]
            indptr[1], indptr[2] = indptr[2] + 1, indptr[1]
            m["indptr"][...] = indptr


@pytest.mark.parametrize(
    "how,message",
    [
        ("feature_type", "3 feature feature_type"),
        ("a tag", "5 feature pattern"),
        ("gene_id", "2 feature gene_id"),
        ("filtered_barcodes", f"{N_CELLS - 1} filtered_barcodes"),
        ("indptr end", "an indptr that ends at"),
        ("indptr start", "an indptr that does not start at 0"),
        ("indptr order", "an indptr that goes back"),
    ],
)
def test_a_matrix_inconsistent_anywhere_is_refused_before_writing(tenx, tmp_path, how, message):
    """F109: only the ids, names, barcodes and indptr length were checked, so
    a file malformed anywhere else was copied into a store anndata and
    scanpy cannot read, or failed deep in the copy."""
    _spoil(tenx, how)
    out = tmp_path / "out.h5ad"
    result = _convert(tenx, "-o", out)
    assert result.exit_code == 1
    assert "Inconsistent 10x matrix" in _out(result) and message in _out(result)
    assert not out.exists()


@pytest.mark.parametrize("bad", [len(IDS), -1])
@pytest.mark.parametrize("extra", [[], ["--feature-type", "Gene Expression"]])
def test_an_entry_outside_the_features_is_refused(tenx, tmp_path, bad, extra):
    """F109: an index past the features was copied into X unchecked, which
    scipy then reads out of bounds; under a feature filter a negative one
    was quietly taken from the end of the lookup."""
    with h5py.File(tenx, "a") as f:
        indices = f["matrix/indices"][...]
        indices[3] = bad
        f["matrix/indices"][...] = indices
    out = tmp_path / "out.h5ad"
    result = _convert(tenx, "-o", out, *extra)
    assert result.exit_code == 1
    assert f"an entry has feature index {bad}, outside its {len(IDS)} features" in _out(result)
    assert not out.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == [tenx.name]


def _widen(path: Path, dataset: str, values, width: int) -> None:
    """Rewrite `dataset` as gzip'd text stored `width` bytes wide."""
    with h5py.File(path, "a") as f:
        del f[dataset]
        f.create_dataset(
            dataset, data=np.array(values, dtype=f"S{width}"), compression="gzip", chunks=(1,)
        )


@pytest.mark.parametrize("layout", ["v3", "v2"])
def test_feature_text_holding_more_than_the_budget_is_refused(tmp_path, layout):
    """F219, as the audit built it: a 10x matrix's features are read whole
    and were decoded into a numpy `<U` array, so 40 gzip'd names stored
    2,000,000 bytes wide, a 90 KB file, made convert add 491 MB. Features
    that would hold more than `TEXT_BYTES` once read, and more than
    `STORED_RATIO` times what the file stores of them, are refused while
    planning, before they are read or anything is written."""
    from adata.elements.read import STORED_RATIO, TEXT_BYTES
    from tests.perf_counters import count_io

    n, width = 40, 2_000_000
    counts = _counts(n_cells=3, n_features=n)
    barcodes, ids = ["A", "B", "C"], [f"g{i}" for i in range(n)]
    if layout == "v3":
        path = write_10x_h5(tmp_path / "crafted.h5", counts, barcodes=barcodes, ids=ids,
                            names=ids, types=["Gene Expression"] * n)
        name, holder = "matrix/features/name", "matrix/features"
    else:
        path = write_10x_v2_h5(tmp_path / "crafted.h5", {"hg19": (counts, barcodes, ids, ids)})
        name, holder = "hg19/gene_names", "hg19"
    _widen(path, name, [b"N" * width] * n, width)
    assert path.stat().st_size < 1e6
    out = tmp_path / "out.h5ad"
    with count_io() as io:
        result = _convert(path, "-o", out)
    assert result.exit_code == 1
    assert re.search(
        rf"{holder} in crafted.h5 would hold 80,0\d\d,\d{{3}} bytes of text once read, from "
        rf"[\d,]+ bytes stored: more than the {TEXT_BYTES:,} bytes of text adata reads whole, "
        rf"and than {STORED_RATIO} times what the file stores", _out(result),
    ), _out(result)
    assert f"/{name}" not in io.largest_by_name, "refused before it was read"
    assert not out.exists()

    # Within the budget, wide names read as h5py reads them.
    _widen(path, name, [f"name{i}".encode() for i in range(n)], 100_000)
    _ok(path, "-o", out, "--var-names", "gene_symbols")
    assert list(_read(out).var_names) == [f"name{i}" for i in range(n)]


def test_wide_features_are_refused_only_past_what_the_file_stores(tmp_path, monkeypatch):
    """F219, found in review: each feature dataset was refused on its
    declared size alone, past `TEXT_BYTES` however much of it the file
    really stored, so an honest 10x file (2.3M ATAC peak ids stored 30
    bytes wide declare 69 MB, from some 15 MB gzip'd) could not convert.
    Past the budget, features are refused only when they would also hold
    more than `STORED_RATIO` times what the file stores of them, as only a
    crafted file does. With the budget at 1 MiB, 60,000 honest peak ids,
    each dataset declaring more than the budget, convert, read back as h5py
    stores them; the same width filled with one letter is refused."""
    from adata.elements import read as er

    monkeypatch.setattr(er, "TEXT_BYTES", 1 << 20)
    n = 60_000
    rng = np.random.default_rng(0)
    starts = rng.integers(0, 10**8, n)
    peaks = [f"chr{1 + i % 22}:{s}-{s + int(w)}" for i, (s, w) in enumerate(zip(starts, rng.integers(200, 2000, n)))]
    counts = np.zeros((3, n), dtype=np.int64)
    counts[0, :5] = 1

    def file(name, values):
        path = write_10x_h5(tmp_path / name, counts, barcodes=["A", "B", "C"], ids=peaks,
                            names=peaks, types=["Peaks"] * n)
        with h5py.File(path, "a") as f:  # every one gzip'd, as Cell Ranger stores them
            for key in ("id", "name", "feature_type", "genome"):
                data = values if key in ("id", "name") else f[f"matrix/features/{key}"][...]
                del f[f"matrix/features/{key}"]
                f["matrix/features"].create_dataset(key, data=data, compression="gzip")
        return path

    honest = file("honest.h5", np.array([p.encode() for p in peaks]))
    with h5py.File(honest) as f:
        declared = sum(f[f"matrix/features/{k}"].size * f[f"matrix/features/{k}"].dtype.itemsize for k in ("id", "name"))
        stored = sum(f[f"matrix/features/{k}"].id.get_storage_size() for k in ("id", "name"))
    assert declared > 2 << 20 and declared < er.STORED_RATIO * stored  # each past the budget, honestly
    out = tmp_path / "honest.h5ad"
    _ok(honest, "-o", out, "--var-names", "gene_symbols")
    assert list(_read(out).var_names) == peaks

    width = max(map(len, peaks))
    crafted = file("crafted.h5", np.full(n, b"N" * width, dtype=f"S{width}"))
    result = _convert(crafted, "-o", tmp_path / "crafted.h5ad")
    assert result.exit_code == 1
    assert "matrix/features in crafted.h5 would hold" in _out(result)
    assert not (tmp_path / "crafted.h5ad").exists()


@pytest.mark.perf
def test_barcodes_are_read_a_byte_budget_at_a_time(tmp_path, monkeypatch):
    """F219, the barcodes' side: they were read 262,144 a block whatever
    their stored width, as fixed-width text that every value costs in full.
    They are read as many at a time as `TEXT_BYTES` holds, and anndata
    reads back the names h5py reads from the file."""
    from adata.elements import read as er
    from tests.perf_counters import count_io

    monkeypatch.setattr(er, "TEXT_BYTES", 64 << 10)
    n = 3000
    barcodes = [f"AAAC{i:06d}-1" for i in range(n)]
    path = write_10x_h5(tmp_path / "wide.h5", _counts(n_cells=n), barcodes=barcodes,
                        ids=IDS, names=NAMES, types=TYPES)
    _widen(path, "matrix/barcodes", [b.encode() for b in barcodes], 1000)
    out = tmp_path / "out.h5ad"
    with count_io() as io:
        _ok(path, "-o", out)
    assert 0 < io.largest_by_name["/matrix/barcodes"] <= 64 << 10
    assert list(_read(out).obs_names) == barcodes

    # A barcode wider than the budget cannot be read within it: refused.
    monkeypatch.setattr(er, "TEXT_BYTES", 999)
    result = _convert(path, "-o", tmp_path / "refused.h5ad")
    assert result.exit_code == 1
    assert "matrix/barcodes in wide.h5 stores text 1,000 bytes wide a row" in _out(result)
    assert not (tmp_path / "refused.h5ad").exists()


def test_barcodes_stored_in_chunks_past_the_budget_are_refused(tmp_path):
    """F219, found in review: a read unpacks whole chunks, and the file
    chooses their shape, larger than the dataset if it likes, so three
    barcodes stored 100,000 bytes wide in gzip'd chunks of 5,000 (a 507 KB
    file) made convert take 593 MB. They are refused before they are read,
    naming the dataset and the limit."""
    from adata.elements.read import TEXT_BYTES
    from tests.perf_counters import count_io

    path = write_10x_h5(tmp_path / "chunked.h5", _counts(n_cells=3), barcodes=["A", "B", "C"],
                        ids=IDS, names=NAMES, types=TYPES)
    with h5py.File(path, "a") as f:
        del f["matrix/barcodes"]
        f["matrix"].create_dataset(
            "barcodes", data=np.array([b"A", b"B", b"C"], dtype="S100000"), chunks=(5000,),
            maxshape=(None,), compression="gzip",
        )
    out = tmp_path / "out.h5ad"
    with count_io() as io:
        result = _convert(path, "-o", out)
    assert result.exit_code == 1
    assert (
        "matrix/barcodes in chunked.h5 is stored in chunks of 500,000,000 bytes, more than "
        f"the {TEXT_BYTES:,} bytes adata reads at once"
    ) in _out(result)
    assert "/matrix/barcodes" not in io.largest_by_name
    assert not out.exists()


def test_features_never_written_are_refused_however_narrow(tmp_path):
    """F219, found in review: only fixed-width text was measured, so
    features held as variable-length text and never written (5,000,000
    rows each, a 17 KB file) made convert take 606 MB: a value costs its
    Python str whatever its width. The features together may hold no more
    than `TEXT_BYTES` once read, each value's cost counted, and
    `STORED_RATIO` times what the file stores of them."""
    from tests.perf_counters import count_io

    n = 5_000_000
    path = tmp_path / "vlen.h5"
    with h5py.File(path, "w") as f:
        m = f.create_group("matrix")
        m["data"] = np.array([1], dtype=np.int32)
        m["indices"] = np.array([0], dtype=np.int64)
        m["indptr"] = np.array([0, 1, 1, 1], dtype=np.int64)
        m["shape"] = np.array([n, 3], dtype=np.int64)
        m["barcodes"] = np.array([b"A", b"B", b"C"])
        features = m.create_group("features")
        for key in ("id", "name", "feature_type"):
            features.create_dataset(key, shape=(n,), dtype=h5py.string_dtype(), chunks=(1 << 16,), compression="gzip")
    assert path.stat().st_size < 1e6
    out = tmp_path / "out.h5ad"
    with count_io() as io:
        result = _convert(path, "-o", out)
    assert result.exit_code == 1
    assert "matrix/features in vlen.h5 would hold 1,080,000,000 bytes of text once read, from 0 bytes stored" in _out(result)
    assert not [name for name in io.largest_by_name if name.startswith("/matrix/features")]
    assert not out.exists()


def test_a_feature_type_absent_from_the_genome_is_refused(tmp_path):
    """F101: --genome G with --feature-type T, where T exists but not in G,
    wrote an output of no features at all."""
    h5 = write_10x_h5(
        tmp_path / "barnyard.h5", _counts(n_features=4), barcodes=_barcodes(),
        ids=list("abcd"), names=list("ABCD"),
        types=["Gene Expression", "Gene Expression", "Antibody Capture", "Gene Expression"],
        genomes=["GRCh38", "mm10", "mm10", "mm10"],
    )
    out = tmp_path / "out.h5ad"
    result = _convert(h5, "-o", out, "--genome", "GRCh38", "--feature-type", "Antibody Capture")
    assert result.exit_code == 1
    assert (
        "No features of type 'Antibody Capture' in genome 'GRCh38'; "
        "its types are: Gene Expression"
    ) in _out(result)
    assert not out.exists()

    _ok(h5, "-o", out, "--genome", "mm10", "--feature-type", "Antibody Capture")
    assert list(_read(out).var_names) == ["c"]


@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_text_cell_ranger_escaped_reads_as_the_characters(tmp_path, suffix):
    """F110: Cell Ranger writes text outside ASCII as XML character
    references; they are read back as the characters they stand for. Found
    in review: a reference to a character no store can hold (a NUL, a lone
    surrogate) failed the import part-way; it stays as written."""
    names = ["IFN&#947;", "Gr&#xE9;", "A&B", "nul&#0;", "half&#55296;"]
    h5 = write_10x_h5(
        tmp_path / "escaped.h5", _counts(n_features=5), barcodes=_barcodes(),
        ids=list("abcde"), names=names,
    )
    out = tmp_path / f"out{suffix}"
    _ok(h5, "-o", out, "--var-names", "gene_symbols")
    assert list(_read(out).var_names) == ["IFNγ", "Gré", "A&B", "nul&#0;", "half&#55296;"]


def test_a_10x_file_is_recognised_by_its_content(tenx, tmp_path):
    renamed = tenx.rename(tmp_path / "counts.dat")
    _ok(renamed, "-o", tmp_path / "out.h5ad")


def test_an_h5ad_is_not_mistaken_for_a_10x_file(tenx, tmp_path):
    h5ad = tmp_path / "from10x.h5ad"
    _ok(tenx, "-o", h5ad)
    # An .h5 output is a 10x file, and so a 10x source is a 10x-to-10x request.
    result = _convert(tenx, "-o", tmp_path / "copy.h5")
    assert result.exit_code == 1
    assert "Cannot convert 10x-h5 to 10x-h5 directly" in _out(result)
    # Whereas an h5ad named .h5 is still an h5ad.
    renamed = h5ad.rename(tmp_path / "anndata.h5")
    _ok(renamed, "-o", tmp_path / "back.zarr")


# ---------------------------------------------------------------------------
# export


def _datasets(path: Path) -> dict:
    found = {}
    with h5py.File(path) as handle:
        handle.visititems(
            lambda name, obj: found.__setitem__(name, (obj[...], obj.dtype))
            if isinstance(obj, h5py.Dataset) else None
        )
        found["/attrs"] = {k: handle.attrs[k] for k in handle.attrs}
        found["/keys"] = list(handle.keys())
    return found


def test_a_round_trip_reproduces_the_cell_ranger_file(tenx, tmp_path):
    h5ad, back = tmp_path / "x.h5ad", tmp_path / "back.h5"
    _ok(tenx, "-o", h5ad)
    _ok(h5ad, "-o", back)

    before, after = _datasets(tenx), _datasets(back)
    assert after["/keys"] == ["matrix"], "Seurat reads every root member as a genome"
    assert sorted(before) == sorted(after)
    for key in before:
        if key.startswith("/"):
            continue
        assert np.array_equal(before[key][0], after[key][0]), key
        assert before[key][1] == after[key][1], key
    assert {k: np.asarray(v).tolist() for k, v in before["/attrs"].items()} == {
        k: np.asarray(v).tolist() for k, v in after["/attrs"].items()
    }


def _flex(path: Path) -> Path:
    """A probe-barcode matrix laid out as Cell Ranger's (see conftest)."""
    genes = ["ENSG1", "ENSG1", "ENSG2", "ENSG3"]
    symbols = ["G1", "G1", "G2", "G3"]
    return write_10x_h5(
        path, _counts(n_features=4), barcodes=_barcodes(),
        ids=[f"{g}|{n}|h{i}" for i, (g, n) in enumerate(zip(genes, symbols))],
        names=[f"{n}|h{i}" for i, n in enumerate(symbols)],
        probe_gene_ids=genes,
        extra={"gene_name": symbols, "probe_region": ["spliced", "unspliced", "spliced", "none"]},
        untagged={"filtered_probes": [True, False, True, True]},
        filtered_barcodes=[i % 2 == 0 for i in range(N_CELLS)],
    )


@pytest.mark.parametrize(
    "flags",
    [[], ["--var-names", "gene_symbols"], ["--make-unique"], ["--var-names", "gene_symbols", "--make-unique"]],
    ids=["ids", "symbols", "ids-unique", "symbols-unique"],
)
@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_a_probe_level_matrix_round_trips_to_the_same_file(tmp_path, flags, suffix):
    """F045, F048: an imported Flex matrix exported its gene ids -- or, after
    --make-unique, suffixed ones -- as features/id, dropped the probe ids and
    gene_id, and wrote filtered_probes as 'True'/'False' strings, which read
    back as always true."""
    flex, h5ad, back = _flex(tmp_path / "flex.h5"), tmp_path / f"x{suffix}", tmp_path / "back.h5"
    _ok(flex, "-o", h5ad, *flags)
    _ok(h5ad, "-o", back)

    before, after = _datasets(flex), _datasets(back)
    assert sorted(before) == sorted(after)
    for key in before:
        if key.startswith("/"):
            continue
        assert np.array_equal(before[key][0], after[key][0]), key
        assert before[key][1] == after[key][1], key


@pytest.mark.parametrize("dtype", ["bool", "boolean"])
def test_a_boolean_field_rewritten_by_anndata_exports_as_bool(tmp_path, dtype):
    """F048: a boolean field went out as 'True'/'False' strings. Read and
    written again by anndata, as numpy bool or pandas' nullable boolean, it
    must still go out as bool."""
    flex, h5ad, back = _flex(tmp_path / "flex.h5"), tmp_path / "x.h5ad", tmp_path / "back.h5"
    _ok(flex, "-o", h5ad)
    obj = ad.read_h5ad(h5ad)
    obj.var["filtered_probes"] = obj.var["filtered_probes"].astype(dtype)
    obj.write_h5ad(h5ad)
    _ok(h5ad, "-o", back)
    with h5py.File(flex) as before, h5py.File(back) as after:
        expected = before["matrix/features/filtered_probes"]
        got = after["matrix/features/filtered_probes"]
        assert got.dtype == expected.dtype == bool
        assert list(got[...]) == list(expected[...])


def test_make_unique_keeps_the_gene_ids_it_suffixes(tmp_path):
    """F045: naming a Flex matrix's features by gene id with --make-unique
    suffixed the ids, and nothing kept the real ones."""
    out = tmp_path / "x.h5ad"
    _ok(_flex(tmp_path / "flex.h5"), "-o", out, "--make-unique")
    var = _read(out).var
    assert list(var.index) == ["ENSG1", "ENSG1-1", "ENSG2", "ENSG3"]
    assert list(var["gene_ids"]) == ["ENSG1", "ENSG1", "ENSG2", "ENSG3"]
    assert list(var.columns[:2]) == ["gene_symbols", "gene_ids"]

    plain = tmp_path / "plain.h5ad"
    _ok(write_10x_h5(
        tmp_path / "genes.h5", _counts(), barcodes=_barcodes(), ids=IDS, names=NAMES, types=TYPES,
    ), "-o", plain, "--make-unique")
    assert "gene_ids" not in _read(plain).var, "unique ids need nothing kept"


@pytest.mark.parametrize("layout", ["csr", "csc", "dense"])
@pytest.mark.parametrize("compression", [None, "lzf"])
def test_export_writes_any_matrix_layout_as_cell_ranger_does(tmp_path, layout, compression):
    counts = _counts().astype(np.int32)
    X = {"csr": sparse.csr_matrix, "csc": sparse.csc_matrix, "dense": np.asarray}[layout](counts)
    source = tmp_path / "in.h5ad"
    ad.AnnData(
        X=X,
        obs=pd.DataFrame(index=_barcodes()),
        var=pd.DataFrame({"gene_ids": IDS, "feature_types": TYPES}, index=NAMES),
    ).write_h5ad(source, compression=compression)

    out = tmp_path / "out.h5"
    _ok(source, "-o", out)
    with h5py.File(out) as f:
        m = f["matrix"]
        for key in ("data", "indices", "indptr", "barcodes"):
            assert m[key].compression == "gzip", f"{key} must be readable outside h5py"
        assert dict(m.attrs) == {}, "no AnnData attributes on a Cell Ranger group"
        assert m["barcodes"].dtype.kind == "S"
        assert m["features/id"].dtype.kind == "S"
        assert list(m["shape"][...]) == [len(IDS), N_CELLS]
        assert list(m["features/_all_tag_keys"][...]) == [b"genome"]
        assert f.attrs["filetype"] == "matrix"
        assert not [k for k in f.keys() if k != "matrix"]
    assert not list(tmp_path.glob("*scratch*"))

    got = _read(_ok_import(out, tmp_path))
    assert np.array_equal(got.X.toarray(), counts)
    assert list(got.var_names) == IDS
    assert list(got.var["gene_symbols"]) == NAMES
    assert list(got.var["feature_types"]) == TYPES
    assert list(got.obs_names) == _barcodes()


@pytest.mark.perf
def test_export_writes_wide_names_a_byte_budget_at_a_time(tmp_path, monkeypatch):
    """F219, found in review: the export writes text at a fixed width, as
    wide as the longest value, and did so 262,144 rows a block and 65,536
    a chunk, so one name of 100,000 characters among 5,000 cells made
    `--to 10x-h5` take 1.09 GB, and a chunk past 4 GiB which HDF5 refuses.
    Blocks and chunks hold at most `TEXT_BYTES`; the names read back as
    anndata reads them from the source."""
    from adata.elements import read as er
    from tests.perf_counters import count_io

    monkeypatch.setattr(er, "TEXT_BYTES", 64 << 10)
    n_cells, n_genes = 3000, 200
    barcodes = [f"AAAC{i:06d}-1" for i in range(n_cells)]
    barcodes[7] = "B" * 1000
    genes = [f"G{i}" for i in range(n_genes)]
    genes[3] = "N" * 1000
    source = tmp_path / "in.h5ad"
    ad.AnnData(
        X=sparse.random(n_cells, n_genes, density=0.01, format="csr", random_state=0, dtype=np.float32),
        obs=pd.DataFrame(index=barcodes),
        var=pd.DataFrame({"gene_ids": genes, "feature_types": ["Gene Expression"] * n_genes}, index=genes),
    ).write_h5ad(source)
    out = tmp_path / "out.h5"
    with count_io() as io:
        _ok(source, "-o", out)
    for name in ("/matrix/barcodes", "/matrix/features/name", "/matrix/features/id"):
        assert 0 < io.written_by_name[name], name
    assert io.largest_write <= 64 << 10, f"a write of {io.largest_write:,} bytes"
    with h5py.File(out) as f:
        for key in ("barcodes", "features/name"):
            dataset = f["matrix"][key]
            assert dataset.chunks[0] * dataset.dtype.itemsize <= 64 << 10, key
        got = [v.decode() for v in f["matrix/barcodes"][...]]
        names = [v.decode() for v in f["matrix/features/name"][...]]
    expected = ad.read_h5ad(source)
    assert got == list(expected.obs_names)
    assert names == list(expected.var_names)


def _ok_import(h5: Path, tmp_path: Path) -> Path:
    out = tmp_path / f"{h5.stem}.reread.h5ad"
    _ok(h5, "-o", out)
    return out


def _anndata_source(tmp_path: Path, **var_columns) -> Path:
    counts = _counts().astype(np.float32)
    obj = ad.AnnData(
        X=sparse.csr_matrix(counts),
        obs=pd.DataFrame(index=_barcodes()),
        var=pd.DataFrame(var_columns or None, index=NAMES),
    )
    obj.layers["counts"] = sparse.csr_matrix(counts.astype(np.int32))
    obj.raw = obj
    path = tmp_path / "source.h5ad"
    obj.write_h5ad(path)
    return path


def test_export_refuses_to_invent_ids_and_types_unless_forced(tmp_path):
    source = _anndata_source(tmp_path)
    out = tmp_path / "out.h5"
    result = _convert(source, "-o", out)
    assert result.exit_code == 1
    assert "no gene ids" in _out(result) and "no feature types" in _out(result)
    assert "--force" in _out(result)
    assert not out.exists()

    result = _ok(source, "-o", out, "--force")
    assert "Writing placeholders" in _out(result)
    with h5py.File(out) as f:
        assert [v.decode() for v in f["matrix/features/id"][...]] == NAMES
        assert set(f["matrix/features/feature_type"][...]) == {b"Gene Expression"}


def test_export_warns_when_the_matrix_is_not_counts(tmp_path):
    source = _anndata_source(tmp_path, gene_ids=IDS, feature_types=TYPES)
    result = _ok(source, "-o", tmp_path / "x.h5")
    assert "X holds float32 values" in _out(result)

    result = _ok(source, "-o", tmp_path / "counts.h5", "--layer", "counts")
    assert "holds" not in _out(result)
    with h5py.File(tmp_path / "counts.h5") as f:
        assert f["matrix/data"].dtype == np.dtype("int32")


@pytest.mark.parametrize("layer", ["counts", "layers/counts", "raw/X"])
def test_layer_picks_the_matrix_to_export(tmp_path, layer):
    source = _anndata_source(tmp_path, gene_ids=IDS, feature_types=TYPES)
    out = tmp_path / "out.h5"
    _ok(source, "-o", out, "--layer", layer)
    got = _read(_ok_import(out, tmp_path))
    assert np.array_equal(got.X.toarray(), _counts())
    assert list(got.var_names) == IDS


def test_var_names_that_are_ids_export_with_their_symbols(tmp_path):
    source = _anndata_source(tmp_path, gene_symbols=NAMES, feature_types=TYPES)
    # Make the index the ids, as --var-names gene_ids leaves it.
    obj = ad.read_h5ad(source)
    obj.var_names = IDS
    obj.write_h5ad(source)

    out = tmp_path / "out.h5"
    _ok(source, "-o", out)
    with h5py.File(out) as f:
        assert [v.decode() for v in f["matrix/features/id"][...]] == IDS
        assert [v.decode() for v in f["matrix/features/name"][...]] == NAMES


def _ids_named_source(tmp_path: Path) -> Path:
    """var named by gene id, as `convert` imports by default, with more columns."""
    source = _anndata_source(
        tmp_path, gene_symbols=NAMES, feature_types=TYPES,
        alias=[n.lower() for n in NAMES], ensembl=[f"v2.{i}" for i in IDS],
    )
    obj = ad.read_h5ad(source)
    obj.var_names = IDS
    obj.write_h5ad(source)
    return source


@pytest.mark.parametrize(
    "flags,ids,names",
    [
        ([], IDS, NAMES),
        (["--gene-names-column", "alias"], IDS, [n.lower() for n in NAMES]),
        (["--gene-ids-column", "ensembl"], [f"v2.{i}" for i in IDS], NAMES),
    ],
    ids=["default", "names-column", "ids-column"],
)
def test_naming_one_column_keeps_var_names_that_are_ids(tmp_path, flags, ids, names):
    """F046: --gene-names-column turned off reading the var names as ids, so
    an export of a store named by id was refused for having no gene ids;
    --gene-ids-column made the ids the feature names."""
    source = _ids_named_source(tmp_path)
    out = tmp_path / "out.h5"
    _ok(source, "-o", out, *flags)
    with h5py.File(out) as f:
        assert [v.decode() for v in f["matrix/features/id"][...]] == ids
        assert [v.decode() for v in f["matrix/features/name"][...]] == names


def test_var_names_that_are_symbols_are_not_taken_for_ids(tmp_path):
    """Found in review: with F046's fix first written, naming any column for
    the names made the var names ids, so a store named by symbol exported its
    symbols as ids without the refusal that asks for --force."""
    source = _anndata_source(tmp_path, alias=[n.lower() for n in NAMES], feature_types=TYPES)
    out = tmp_path / "out.h5"
    result = _convert(source, "-o", out, "--gene-names-column", "alias")
    assert result.exit_code == 1
    assert "var has no gene ids" in _out(result)
    assert not out.exists()


def test_a_flex_store_with_nothing_recorded_exports_cell_ranger_s_fields(tmp_path):
    """F045, F048: a Flex store whose fields were not recorded -- an older
    import, or scanpy's read_10x_h5 written out -- dropped filtered_probes,
    gene_name and probe_region, and listed only genome and gene_id as tags."""
    flex, h5ad, back = _flex(tmp_path / "flex.h5"), tmp_path / "x.h5ad", tmp_path / "back.h5"
    _ok(flex, "-o", h5ad, "--var-names", "gene_symbols")
    obj = ad.read_h5ad(h5ad)
    del obj.uns["cellranger"]
    obj.write_h5ad(h5ad)
    _ok(h5ad, "-o", back)

    before, after = _datasets(flex), _datasets(back)
    for key in before:
        if key.startswith("matrix/"):
            assert np.array_equal(before[key][0], after[key][0]), key
            assert before[key][1] == after[key][1], key


def test_a_missing_boolean_is_written_as_false_with_a_warning(tmp_path):
    """F048: a nullable boolean with a missing value went out as strings,
    where 'False' reads back as true. A 10x file has no missing booleans."""
    flex, h5ad, back = _flex(tmp_path / "flex.h5"), tmp_path / "x.h5ad", tmp_path / "back.h5"
    _ok(flex, "-o", h5ad)
    obj = ad.read_h5ad(h5ad)
    obj.var["filtered_probes"] = pd.array([True, None, True, False], dtype="boolean")
    obj.write_h5ad(h5ad)
    result = _ok(h5ad, "-o", back)
    assert "var['filtered_probes'] has 1 missing values, written as False" in _out(result)
    with h5py.File(back) as f:
        got = f["matrix/features/filtered_probes"]
        assert got.dtype == bool
        assert list(got[...]) == [True, False, True, False]


def test_float16_counts_export_as_float32(tmp_path):
    """F049: float16 data was written as it was, and imported back into a
    float16 CSR that scipy, and so anndata, cannot read."""
    counts = _counts()
    source = tmp_path / "half.h5ad"
    var = pd.DataFrame({"gene_ids": IDS, "feature_types": TYPES}, index=NAMES)
    ad.AnnData(X=counts.astype(np.float16), obs=pd.DataFrame(index=_barcodes()), var=var).write_h5ad(source)
    obj = ad.read_h5ad(source)
    obj.X = sparse.csr_matrix(counts.astype(np.float32))
    obj.layers["csc"] = sparse.csc_matrix(counts.astype(np.float32))
    obj.write_h5ad(tmp_path / "wide.h5ad")
    # Narrow the sparse matrices' data on disk: anndata cannot write float16 sparse.
    with h5py.File(tmp_path / "wide.h5ad", "a") as f:
        for path in ("X/data", "layers/csc/data"):
            data = f[path][...].astype(np.float16)
            del f[path]
            f[path] = data

    for src, layer in ((source, "X"), (tmp_path / "wide.h5ad", "X"), (tmp_path / "wide.h5ad", "csc")):
        out = tmp_path / f"{src.stem}.{layer}.h5"
        result = _ok(src, "-o", out, "--layer", layer)
        assert "float16 values are written as float32" in _out(result)
        with h5py.File(out) as f:
            assert f["matrix/data"].dtype == np.float32
        got = _read(_ok_import(out, tmp_path))
        assert got.X.dtype == np.float32
        assert np.array_equal(got.X.toarray(), counts)


@pytest.mark.parametrize("dtype", ["<f2", ">f2"], ids=["little-endian", "big-endian"])
@pytest.mark.parametrize("extra", [[], ["--feature-type", "Gene Expression"]])
def test_a_float16_matrix_imports_as_float32(tenx, tmp_path, counts, extra, dtype):
    """F049: a 10x file holding float16 data -- as this export wrote one --
    was imported into a float16 CSR, which anndata cannot read. F211, found
    in review: a big-endian float16 is no `np.float16`, and was not widened."""
    with h5py.File(tenx, "a") as f:
        data = f["matrix/data"][...].astype(dtype)
        del f["matrix/data"]
        f["matrix/data"] = data
    out = tmp_path / "out.h5ad"
    _ok(tenx, "-o", out, *extra)
    got = _read(out)
    keep = slice(None) if not extra else slice(0, 6)
    assert got.X.dtype == np.float32
    assert np.array_equal(got.X.toarray(), counts[:, keep])


def test_text_outside_ascii_exports_as_cell_ranger_writes_it(tmp_path):
    """F110: names and barcodes were written as UTF-8 bytes in strings typed
    ASCII, which scanpy decodes as ASCII and fails on. Cell Ranger writes
    XML character references; written so, they also read back as written."""
    names = ["IFNγ", "Gré", "A&B", "C", "D", "E", "F", "G"]
    barcodes = [f"é{b}" for b in _barcodes()]
    source = tmp_path / "text.h5ad"
    ad.AnnData(
        X=sparse.csr_matrix(_counts().astype(np.int32)),
        obs=pd.DataFrame(index=barcodes),
        var=pd.DataFrame({"gene_ids": IDS, "feature_types": TYPES}, index=names),
    ).write_h5ad(source)
    out = tmp_path / "out.h5"
    result = _ok(source, "-o", out)
    assert "2 feature ids and names are not ASCII (such as 'IFNγ')" in _out(result)
    assert f"{N_CELLS} barcodes are not ASCII" in _out(result)
    assert "scanpy shows the references" in _out(result)
    with h5py.File(out) as f:
        for key in ("features/name", "barcodes"):
            assert h5py.check_string_dtype(f[f"matrix/{key}"].dtype).encoding == "ascii"
        stored = [v.decode("ascii") for v in f["matrix/features/name"][...]]
        assert stored == [n.encode("ascii", "xmlcharrefreplace").decode() for n in names]
        assert stored[0] == "IFN&#947;"

    got = _read(_ok_import(out, tmp_path))
    assert list(got.var["gene_symbols"]) == names
    assert list(got.obs_names) == barcodes


def test_columns_can_be_named_for_export(tmp_path):
    source = _anndata_source(
        tmp_path, ensembl=IDS, symbol=NAMES, modality=TYPES,
    )
    out = tmp_path / "out.h5"
    _ok(
        source, "-o", out, "--gene-ids-column", "ensembl",
        "--gene-names-column", "symbol", "--feature-types-column", "modality",
    )
    with h5py.File(out) as f:
        assert [v.decode() for v in f["matrix/features/id"][...]] == IDS
        assert [v.decode() for v in f["matrix/features/feature_type"][...]] == TYPES

    result = _convert(source, "-o", tmp_path / "bad.h5", "--gene-ids-column", "nope")
    assert result.exit_code == 1
    assert "--gene-ids-column nope: no such var column" in _out(result)


@pytest.mark.parametrize(
    "extra,message",
    [
        (["--layer", "nope"], "'layers/nope' not found"),
        (["--genome", "mm10"], "--genome does not apply when converting h5ad to 10x-h5"),
        (["--zarr-format", "2"], "--zarr-format does not apply"),
    ],
)
def test_bad_export_options_are_refused_before_writing(tmp_path, extra, message):
    source = _anndata_source(tmp_path, gene_ids=IDS, feature_types=TYPES)
    out = tmp_path / "out.h5"
    result = _convert(source, "-o", out, *extra)
    assert result.exit_code == 1
    assert message in _out(result)
    assert not out.exists()


def test_a_cell_ranger_2_import_exports_as_v3_without_pytables_attributes(tmp_path):
    """Carried over, PYTABLES_FORMAT_VERSION makes Seurat read the file as v2."""
    h5ad, back = tmp_path / "v2.h5ad", tmp_path / "v3.h5"
    _ok(_v2(tmp_path, genomes=("hg19",)), "-o", h5ad)
    obj = ad.read_h5ad(h5ad)
    obj.var["feature_types"] = "Gene Expression"
    obj.write_h5ad(h5ad)

    _ok(h5ad, "-o", back)
    with h5py.File(back) as f:
        assert "PYTABLES_FORMAT_VERSION" not in f.attrs
        assert f.attrs["filetype"] == "matrix" and f.attrs["version"] == 2
        assert "features" in f["matrix"]


def test_a_zarr_source_exports_too(tenx, tmp_path, counts):
    zarr_path, back = tmp_path / "x.zarr", tmp_path / "back.h5"
    _ok(tenx, "-o", zarr_path)
    _ok(zarr_path, "-o", back)
    got = _read(_ok_import(back, tmp_path))
    assert np.array_equal(got.X.toarray(), counts)
    assert got.uns["cellranger"]["attrs"]["software_version"] == "cellranger-8.0.1"


@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_symbols_made_unique_export_as_the_names_they_were(tenx, tmp_path, suffix):
    """F212: with --var-names gene_symbols --make-unique, the suffixed names
    were var's only record of the features' names, so an export wrote B-1
    as Cell Ranger's features/name where the source has B twice."""
    h5ad, back = tmp_path / f"x{suffix}", tmp_path / "back.h5"
    _ok(tenx, "-o", h5ad, "--var-names", "gene_symbols", "--make-unique")
    var = _read(h5ad).var
    expected = ad.AnnData(np.zeros((1, len(NAMES))), var=pd.DataFrame(index=NAMES))
    expected.var_names_make_unique()
    assert list(var.index) == list(expected.var_names)
    assert list(var["gene_symbols"]) == NAMES, "the names as they were, beside the ids"
    assert list(var.columns[:2]) == ["gene_ids", "gene_symbols"]

    _ok(h5ad, "-o", back)
    before, after = _datasets(tenx), _datasets(back)
    assert sorted(before) == sorted(after)
    for key in before:
        if not key.startswith("/"):
            assert np.array_equal(before[key][0], after[key][0]), key
            assert before[key][1] == after[key][1], key


def test_make_unique_adds_no_column_when_no_name_repeats(tenx, tmp_path):
    """F212: the unsuffixed names are kept only when --make-unique changes
    one, so var is laid out as scanpy lays it out otherwise."""
    out = tmp_path / "ab.h5ad"
    _ok(tenx, "-o", out, "--var-names", "gene_symbols", "--make-unique",
        "--feature-type", "Antibody Capture")
    var = _read(out).var
    assert list(var.index) == NAMES[6:]
    assert "gene_symbols" not in var


def test_mtx_export_writes_the_names_made_unique_as_they_were(tenx, tmp_path):
    """F212: the MTX export reads names as the HDF5 one does, so it wrote
    the suffixed names into features.tsv too."""
    h5ad, folder = tmp_path / "x.h5ad", tmp_path / "mtx"
    _ok(tenx, "-o", h5ad, "--var-names", "gene_symbols", "--make-unique")
    _ok(h5ad, "-o", folder, "--to", "10x-mtx")
    features = pd.read_csv(folder / "features.tsv.gz", sep="\t", header=None, dtype=str)
    with h5py.File(tenx) as f:
        assert list(features[1]) == [v.decode() for v in f["matrix/features/name"][...]]
        assert list(features[0]) == [v.decode() for v in f["matrix/features/id"][...]]


def _targeted(path: Path, target_sets: dict) -> Path:
    """A targeted matrix: the tenx fixture with Cell Ranger's target sets."""
    return write_10x_h5(
        path, _counts(), barcodes=_barcodes(), ids=IDS, names=NAMES, types=TYPES,
        target_sets=target_sets,
    )


_SETS = {"Pan-Cancer Panel": [0, 2, 3, 5], "Immunology": [1, 2], "Empty": []}


@pytest.mark.parametrize(
    "suffix,flags", [(".h5ad", []), (".zarr", []), (".zarr", ["--zarr-format", "2"])],
    ids=["h5ad", "zarr3", "zarr2"],
)
def test_target_sets_round_trip_through_uns(tmp_path, suffix, flags):
    """F217: Flex's and targeted assays' features/target_sets was neither
    read into the store nor written back, so a round trip through an h5ad
    lost which features each panel targets."""
    source = _targeted(tmp_path / "in.h5", _SETS)
    h5ad, back = tmp_path / f"x{suffix}", tmp_path / "back.h5"
    _ok(source, "-o", h5ad, *flags)
    sets = _read(h5ad).uns["cellranger"]["target_sets"]
    assert {name: list(ids) for name, ids in sets.items()} == {
        name: [IDS[i] for i in indices] for name, indices in _SETS.items()
    }, "each set by its features' ids"

    _ok(h5ad, "-o", back)
    before, after = _datasets(source), _datasets(back)
    assert sorted(before) == sorted(after)
    for name in _SETS:
        key = f"matrix/features/target_sets/{name}"
        assert np.array_equal(before[key][0], after[key][0]), name
        assert after[key][1] == np.uint32, "uint32, as Cell Ranger writes them"


def test_target_sets_follow_var_through_a_subset(tmp_path):
    """F217: the sets are kept by feature id, not position, so after var is
    subset and reordered (by anndata here) each set still names its own
    features, at their new positions."""
    source = _targeted(tmp_path / "in.h5", _SETS)
    h5ad, subset, back = tmp_path / "x.h5ad", tmp_path / "sub.h5ad", tmp_path / "back.h5"
    _ok(source, "-o", h5ad)
    keep = [5, 2, 7, 0, 1]
    ad.read_h5ad(h5ad)[:, keep].copy().write_h5ad(subset)
    _ok(subset, "-o", back)
    with h5py.File(back) as f:
        assert [v.decode() for v in f["matrix/features/id"][...]] == [IDS[i] for i in keep]
        for name, indices in _SETS.items():
            expected = sorted(keep.index(i) for i in indices if i in keep)
            assert list(f[f"matrix/features/target_sets/{name}"][...]) == expected, name


def test_split_outputs_each_export_their_own_features_of_each_set(tmp_path):
    """F217: an output that keeps some of the features still records each set
    whole; its export writes the set's features that it holds."""
    source = _targeted(tmp_path / "in.h5", _SETS)
    out = tmp_path / "x.h5ad"
    _ok(source, "-o", out, "--split-feature-types")
    for label, columns in (("Gene_Expression", range(6)), ("Antibody_Capture", range(6, 8))):
        back = tmp_path / f"{label}.h5"
        _ok(tmp_path / f"x.{label}.h5ad", "-o", back)
        kept = list(columns)
        with h5py.File(back) as f:
            for name, indices in _SETS.items():
                expected = [kept.index(i) for i in indices if i in kept]
                assert list(f[f"matrix/features/target_sets/{name}"][...]) == expected


@pytest.mark.parametrize(
    "flags",
    [[], ["--var-names", "gene_symbols"], ["--make-unique"], ["--var-names", "gene_symbols", "--make-unique"]],
    ids=["ids", "symbols", "ids-unique", "symbols-unique"],
)
def test_a_flex_matrix_round_trips_its_target_sets(tmp_path, flags):
    """F217: a probe-level (Flex) matrix is where target sets come from;
    each lists probes, so the sets follow the probe ids, whichever way var
    is named, and the whole file round trips."""
    genes = ["ENSG1", "ENSG1", "ENSG2", "ENSG3"]
    symbols = ["G1", "G1", "G2", "G3"]
    flex = write_10x_h5(
        tmp_path / "flex.h5", _counts(n_features=4), barcodes=_barcodes(),
        ids=[f"{g}|{n}|h{i}" for i, (g, n) in enumerate(zip(genes, symbols))],
        names=[f"{n}|h{i}" for i, n in enumerate(symbols)],
        probe_gene_ids=genes,
        extra={"gene_name": symbols, "probe_region": ["spliced", "unspliced", "spliced", "none"]},
        untagged={"filtered_probes": [True, False, True, True]},
        target_sets={"Human WTA": [0, 1, 3], "Custom": [2]},
    )
    h5ad, back = tmp_path / "x.h5ad", tmp_path / "back.h5"
    _ok(flex, "-o", h5ad, *flags)
    _ok(h5ad, "-o", back)
    before, after = _datasets(flex), _datasets(back)
    assert sorted(before) == sorted(after)
    for key in before:
        if not key.startswith("/"):
            assert np.array_equal(before[key][0], after[key][0]), key
            assert before[key][1] == after[key][1], key


def test_an_empty_target_sets_group_round_trips(tmp_path):
    """F217, found in review: a file whose target_sets group holds no set
    lost the group, where Cell Ranger writes it for an empty set list."""
    source = _targeted(tmp_path / "in.h5", {})
    h5ad, back = tmp_path / "x.h5ad", tmp_path / "back.h5"
    _ok(source, "-o", h5ad)
    assert dict(_read(h5ad).uns["cellranger"]["target_sets"]) == {}
    _ok(h5ad, "-o", back)
    with h5py.File(source) as before, h5py.File(back) as after:
        assert list(before["matrix/features/target_sets"]) == []
        assert list(after["matrix/features/target_sets"]) == []


def test_target_sets_of_repeated_ids_warn(tmp_path):
    """F217, found in review: sets are matched by id, so where the exported
    ids repeat (Cell Ranger's never do), a set holds every feature with the
    id, and the export says so."""
    source = _targeted(tmp_path / "in.h5", {"Panel": [0, 2]})
    h5ad, back = tmp_path / "x.h5ad", tmp_path / "back.h5"
    _ok(source, "-o", h5ad)
    obj = ad.read_h5ad(h5ad)
    obj.var["gene_ids"] = [IDS[0], IDS[0], *IDS[2:]]
    obj.write_h5ad(h5ad)
    result = _ok(h5ad, "-o", back)
    assert "1 target-set entry names a feature id that several exported features share" in _out(result)
    with h5py.File(back) as f:
        assert list(f["matrix/features/target_sets/Panel"][...]) == [0, 1, 2]


def test_a_target_set_that_lists_no_feature_indices_is_left_out(tmp_path):
    """F217: a set that is not a 1-D array of feature indices is left out
    with a warning, and the others are kept: the matrix reads without it."""
    source = _targeted(tmp_path / "in.h5", {"Good": [0, 1]})
    with h5py.File(source, "a") as f:
        sets = f["matrix/features/target_sets"]
        sets["Too far"] = np.array([0, len(IDS)], dtype=np.uint32)
        sets["Fractions"] = np.array([0.5])
        sets["Grid"] = np.zeros((2, 2), dtype=np.uint32)
    out = tmp_path / "x.h5ad"
    result = _ok(source, "-o", out)
    assert "Not kept: features/target_sets Fractions, Grid, Too far" in _out(result)
    with h5py.File(source) as f:
        assert len(f["matrix/features/target_sets"]) == 4
    assert list(_read(out).uns["cellranger"]["target_sets"]) == ["Good"]


# ---------------------------------------------------------------------------
# names


@pytest.mark.parametrize(
    "names",
    [
        ["a", "a", "b"],
        ["a", "a", "a-1", "a"],
        ["x-1", "x", "x", "x"],
        ["g", "g-1", "g", "g-1", "g"],
        ["a", "b", "c"],
    ],
)
def test_make_index_unique_matches_anndata(names):
    from adata.util.names import make_index_unique

    expected = list(ad.utils.make_index_unique(pd.Index(names)))
    assert make_index_unique(names) == expected
