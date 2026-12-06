"""Tests for dimension validation on import.

This is the guard that stops an import leaving a store internally
inconsistent, so every axis-bearing path needs a case that passes and one
that fails.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
from rich.console import Console

from adata.elements import write as ew
from adata.formats.validate import (
    DATAFRAME_PATHS,
    TOP_LEVEL,
    check_layout,
    check_target,
    validate_dimensions,
)

console = Console(stderr=True)

N_OBS, N_VAR, N_RAW_VAR = 3, 2, 5


@pytest.fixture
def root(new_store):
    """A store with obs=3, var=2 and a raw component whose var is 5."""
    path, opener = new_store()
    with opener("a") as r:
        ew.write_sparse(r, "X", [1.0], [0], [0, 1, 1, 1], (N_OBS, N_VAR))
        raw = ew.write_mapping(r, "raw")
        ew.write_dataframe_header(
            raw, "var", [f"rg{i}" for i in range(N_RAW_VAR)], []
        )
        ew.write_sparse(
            raw, "X", [1.0], [0], [0, 1, 1, 1], (N_OBS, N_RAW_VAR)
        )
    with opener("r") as r:
        yield r


@pytest.mark.parametrize(
    "path,shape",
    [
        ("obs", (N_OBS,)),
        ("var", (N_VAR,)),
        ("X", (N_OBS, N_VAR)),
        ("layers/counts", (N_OBS, N_VAR)),
        ("obsm/X_pca", (N_OBS, 10)),
        ("varm/PCs", (N_VAR, 10)),
        ("obsp/conn", (N_OBS, N_OBS)),
        ("varp/corr", (N_VAR, N_VAR)),
        ("raw/var", (N_RAW_VAR,)),
        ("raw/X", (N_OBS, N_RAW_VAR)),
        ("raw/varm/PCs", (N_RAW_VAR, 3)),
        ("obs/score", (N_OBS,)),
        ("var/score", (N_VAR,)),
        ("raw/var/score", (N_RAW_VAR,)),
    ],
)
def test_correct_shapes_are_accepted(root, path, shape):
    validate_dimensions(root, path, shape, console)


@pytest.mark.parametrize(
    "path,shape,message",
    [
        ("obs", (99,), "obs has 3 cells"),
        ("var", (99,), "var has 2 features"),
        ("X", (99, N_VAR), "First dimension mismatch"),
        ("X", (N_OBS, 99), "Second dimension mismatch"),
        ("X", (N_OBS,), "requires 2D"),
        ("layers/counts", (99, N_VAR), "First dimension mismatch"),
        ("obsm/X_pca", (99, 10), "First dimension mismatch"),
        ("varm/PCs", (99, 10), "First dimension mismatch"),
        ("obsp/conn", (N_OBS, 99), "must be square"),
        ("varp/corr", (N_VAR, 99), "must be square"),
        ("raw/var", (99,), "raw has 5 variables"),
        ("raw/X", (99, N_RAW_VAR), "First dimension mismatch"),
        ("raw/X", (N_OBS, 99), "raw has 5 variables"),
        ("raw/X", (N_OBS,), "raw/X requires 2D"),
        ("raw/varm/PCs", (99, 3), "raw has 5 variables"),
        ("obs/score", (99,), "obs has 3 cells"),
        ("obs/score", (N_OBS, 2), "which holds 1-D arrays, but the input's shape is 3×2"),
        ("raw/var/score", (N_VAR,), "raw has 5 variables"),
        ("obsm/s", (), "'obsm/s' needs one row per cell (3), but the input is a scalar"),
        ("varm/s", (), "'varm/s' needs one row per feature (2), but the input is a scalar"),
        ("obsp/conn", (N_OBS,), "'obsp/conn' needs a 3×3 matrix, a row and a column per cell, but the input is 1-D (3)"),
        ("varp/corr", (), "'varp/corr' needs a 2×2 matrix, a row and a column per feature, but the input is a scalar"),
        ("raw/varm/PCs", (), "'raw/varm/PCs' needs one row per variable of raw (5), but the input is a scalar"),
        ("obs/_index", (N_OBS,), "'obs/_index' is the index of 'obs', not a column"),
        ("raw/var/_index", (N_RAW_VAR,), "'raw/var/_index' is the index of 'raw/var', not a column"),
        ("var/__categories", (N_VAR,), "anndata keeps '__categories' for a dataframe's own members"),
    ],
)
def test_wrong_shapes_are_rejected(root, path, shape, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        validate_dimensions(root, path, shape, console)


def test_raw_var_is_measured_against_raw_x_not_the_main_var(root):
    """raw usually holds more genes than the main object; the two must not mix."""
    validate_dimensions(root, "raw/var", (N_RAW_VAR,), console)
    with pytest.raises(ValueError):
        validate_dimensions(root, "raw/var", (N_VAR,), console)


def test_unknown_paths_pass_with_a_note(root, capsys):
    validate_dimensions(root, "uns/anything", (7,), console)


def test_leading_slash_is_normalised(root):
    with pytest.raises(ValueError, match="obs has 3 cells"):
        validate_dimensions(root, "/obs", (99,), console)


def test_dataframe_paths_are_the_ones_import_image_refuses():
    assert DATAFRAME_PATHS == {"obs", "var", "raw/var"}


def test_validation_is_skipped_when_an_axis_cannot_be_read(new_store):
    """A store with no obs must not make every import fail."""
    path, opener = new_store()
    with opener("a") as root:
        del root["obs"]
    with opener("r") as root:
        validate_dimensions(root, "obsm/x", (99, 2), console)
        # Not "expected None×None", as obsp's square check said with no obs.
        validate_dimensions(root, "obsp/x", (99, 2), console)


def test_raw_without_x_falls_back_to_raw_var(new_store):
    path, opener = new_store()
    with opener("a") as root:
        raw = ew.write_mapping(root, "raw")
        ew.write_dataframe_header(raw, "var", ["a", "b", "c", "d"], [])
    with opener("r") as root:
        validate_dimensions(root, "raw/var", (4,), console)
        with pytest.raises(ValueError, match="raw has 4 variables"):
            validate_dimensions(root, "raw/var", (2,), console)


@pytest.mark.parametrize("path", ["variance_explained", "observations", "obsolete/x", "varnish"])
def test_a_path_that_only_starts_with_an_axis_name_is_not_measured_against_it(root, path, capsys):
    """F202: 'obs' and 'var' were matched as bare prefixes, so a path that
    only began with the letters was measured against an axis, and
    `variance_explained` refused because "var has 2 features"."""
    validate_dimensions(root, path, (99,), console)
    assert "No dimension validation" in capsys.readouterr().err


@pytest.mark.parametrize("path", ["variance_explained", "params", "Xtra/emb", "x", "raw.X", "shape"])
def test_a_top_level_name_outside_the_layout_is_refused(path):
    """F202: such a name is not measured against an axis, but refused for
    what it is: anndata hands every top-level member to `AnnData()`, and
    cannot read a store holding one it does not know."""
    with pytest.raises(ValueError, match="outside the AnnData layout"):
        check_target(path, "array")


@pytest.mark.parametrize(
    "path", [*TOP_LEVEL[:-1], "raw/X", "raw/varm/PCs", "uns/anything/deep", "mod/rna/obsm/X_umap", "obsmap/rna"]
)
def test_every_name_of_the_layout_is_still_a_target(path):
    """`check_target` cannot see the store, so it also lets a MuData
    store's own groups (`mod/rna/...`) through; `validate_dimensions`, which
    can, judges them (below)."""
    kind = "dataframe" if path in DATAFRAME_PATHS else "dict" if path == "uns" else "array"
    if path in ("obsm", "varm", "obsp", "varp", "layers"):
        path = f"{path}/entry"
    assert check_target(path, kind) == path


def test_a_column_of_a_frame_the_store_does_not_have_is_refused(new_store):
    """F199: `raw/var/score` in a store with no raw was written into
    mappings made for it and exited 0; anndata then showed a raw copied
    from X, without the column."""
    path, opener = new_store()
    with opener("r") as root:
        with pytest.raises(ValueError, match="which this store does not hold as a dataframe"):
            validate_dimensions(root, "raw/var/score", (N_VAR,), console)


def test_a_column_of_a_frame_outside_obs_and_var_is_measured_against_its_index(new_store):
    """F199: a frame anywhere, such as one in uns, takes a column as long as
    its index; no axis measures it, and pandas builds no frame otherwise."""
    path, opener = new_store()
    with opener("a") as root:
        ew.write_dataframe_header(root["uns"], "table", ["a", "b", "c", "d"], [])
    with opener("r") as root:
        validate_dimensions(root, "uns/table/score", (4,), console)
        with pytest.raises(ValueError, match="input has 3 rows, but 'uns/table' has 4 rows"):
            validate_dimensions(root, "uns/table/score", (3,), console)
        with pytest.raises(ValueError, match="is the index of 'uns/table'"):
            validate_dimensions(root, "uns/table/_index", (4,), console)


@pytest.mark.parametrize("path", ["raw/var/ft/categories", "raw/var/sub/col"])
@pytest.mark.parametrize("shape", [(2,), ()], ids=["two", "scalar"])
def test_a_path_inside_a_column_of_raw_var_is_not_measured_as_a_column(root, path, shape, capsys):
    """F200's check measures the columns of raw/var, not paths inside one: a
    categorical's two labels were refused because raw has 5 variables, and
    a scalar there failed with 'tuple index out of range'."""
    validate_dimensions(root, path, shape, console)
    assert "No dimension validation" in capsys.readouterr().err


def test_a_frame_encoded_as_anything_but_a_dataframe_takes_no_column(new_store):
    """F199: a column of a raw/var that 0.17.8 had made a dict (importing
    into a store with no raw did) was written unmeasured and unlisted, and
    anndata showed no column."""
    path, opener = new_store()
    with opener("a") as root:
        ew.write_mapping(ew.write_mapping(root, "raw"), "var")
    with opener("r") as root:
        with pytest.raises(ValueError, match="which this store does not hold as a dataframe"):
            validate_dimensions(root, "raw/var/other", (7,), console)


def test_a_frame_with_no_encoding_takes_a_column(new_store):
    """anndata reads an obs group with no encoding, as older writers left
    it, with every member as a column, so such a frame takes one."""
    path, opener = new_store()
    with opener("a") as root:
        for key in list(root["obs"].attrs):
            if key != "_index":
                del root["obs"].attrs[key]
    with opener("r") as root:
        assert "encoding-type" not in root["obs"].attrs
        validate_dimensions(root, "obs/score", (N_OBS,), console)
        with pytest.raises(ValueError, match="is the index of 'obs'"):
            validate_dimensions(root, "obs/_index", (N_OBS,), console)


@pytest.mark.parametrize("path", ["mod/x", "obsmap/rna", "varmap/rna"])
def test_a_mudata_group_is_refused_in_a_store_that_is_no_mudata(root, path):
    """F202: `mod`, `obsmap` and `varmap` are a MuData store's own groups;
    written into an AnnData store, they left one anndata could not read
    ("unexpected keyword argument 'mod'")."""
    with pytest.raises(ValueError, match="outside the AnnData layout.*belongs to a MuData store"):
        validate_dimensions(root, path, (N_OBS,), console)


def test_a_mudata_group_passes_in_a_store_laid_out_as_a_mudata(new_store, capsys):
    """Judged by the layout (modalities under `mod`), not the root's
    encoding: opening a store to write stamps AnnData's on it, so the copy
    an import writes into says "anndata" even when it is an .h5mu."""
    path, opener = new_store()
    with opener("a") as root:
        ew.write_mapping(ew.write_mapping(root, "mod"), "rna")
    with opener("r") as root:
        assert str(root.attrs["encoding-type"]) == "anndata"
        validate_dimensions(root, "mod/rna/obsm/x", (N_OBS, 2), console)
        validate_dimensions(root, "obsmap/rna", (N_OBS,), console)
    assert "No dimension validation" in capsys.readouterr().err


@pytest.mark.parametrize("path", ["mod/x", "obsmap/rna", "varmap/rna", "/mod"])
def test_check_layout_refuses_a_mudata_group_in_a_store_that_is_no_mudata(root, path):
    """F202 (#140): `import dict` into `mod/x` was written into an AnnData
    store, which anndata could then not read: the store was asked whether
    it was a MuData only in `validate_dimensions`, which a JSON import never
    calls, since JSON has no shape. `check_layout` asks it whatever is
    written, and `validate_dimensions` refuses through it, in its words."""
    with pytest.raises(ValueError, match="outside the AnnData layout.*belongs to a MuData store") as asked:
        check_layout(root, path)
    with pytest.raises(ValueError) as measured:
        validate_dimensions(root, path, (N_OBS,), console)
    assert str(measured.value) == str(asked.value)


@pytest.mark.parametrize("path", ["X", "uns/mod", "obsm/mod", "raw/var/mod", "uns/obsmap/x"])
def test_check_layout_passes_every_path_of_the_anndata_layout(root, path):
    """F202 (#140): only a MuData's own top-level groups are judged; a key
    of AnnData's own groups may be called `mod`, in any store."""
    check_layout(root, path)


@pytest.mark.parametrize("path", ["mod/rna/uns/x", "obsmap/rna", "varmap/rna"])
def test_check_layout_lets_a_store_laid_out_as_a_mudata_hold_its_own_groups(new_store, path):
    """F202 (#140): the store decides, by its layout (modalities under
    `mod`), so a MuData's own groups stay targets there, JSON's included."""
    store_path, opener = new_store()
    with opener("a") as root:
        ew.write_mapping(ew.write_mapping(root, "mod"), "rna")
    with opener("r") as root:
        check_layout(root, path)


@pytest.mark.parametrize("path", ["/", "/ mod/x"])
def test_validate_dimensions_judges_the_layout_of_the_path_as_given(root, path, capsys):
    """F202 (#140) review: `check_layout`, moved out of `validate_dimensions`,
    was handed the path already normalised and normalised it again: "/"
    was refused ("Object path must be non-empty.") where it had passed with
    a note, and "/ mod/x" was judged as "mod/x". Both pass with a note, as
    before the move."""
    validate_dimensions(root, path, (N_OBS,), console)
    assert "No dimension validation" in capsys.readouterr().err
