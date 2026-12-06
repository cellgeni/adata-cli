"""What the CLI prints: names as the store spells them, errors where a pipeline
looks for them, help text that keeps its brackets.

Rich reads `[word]` in anything it prints as a style tag. Store member names,
labels and paths can hold square brackets (`pct_counts[mt]` is scanpy's own
QC column), so every such string has to be escaped before it reaches Rich, or
it is silently rewritten, or crashes the command on a closing tag.
"""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from typer.main import get_command
from typer.testing import CliRunner

from adata import cli
from adata.cli import app

runner = CliRunner()

#: Names scanpy and users really write, and ones Rich would read as tags.
OBS_COLUMNS = ["pct_counts[mt]", "qc[bold]", "[red]flag"]
OBSM_KEY = "X_[red]umap"
LABELS = ["s[1]", "[red]b", "x[/y]"]


def _bracketed_store(path: Path) -> Path:
    """An h5ad whose obs columns, obsm key and labels hold square brackets."""
    obs = pd.DataFrame(
        {
            OBS_COLUMNS[0]: np.arange(6.0),
            OBS_COLUMNS[1]: list("ababab"),
            OBS_COLUMNS[2]: [True, False] * 3,
            "batch[1]": pd.Categorical([LABELS[0]] * 2 + [LABELS[1]] * 2 + [LABELS[2]] * 2),
        },
        index=[f"c{i}" for i in range(6)],
    )
    adata = ad.AnnData(np.ones((6, 3), dtype="float32"), obs=obs)
    adata.obsm[OBSM_KEY] = np.zeros((6, 2))
    adata.write_h5ad(path)
    # An attribute value holding a closing tag: `view ENTRY` prints attributes.
    with h5py.File(path, "a") as f:
        f[f"obsm/{OBSM_KEY}"].attrs["note"] = "[/oops]"
    return path


@pytest.fixture
def bracketed(tmp_path) -> Path:
    return _bracketed_store(tmp_path / "names.h5ad")


def test_view_and_ls_print_member_names_with_square_brackets_as_they_are(bracketed):
    """F042: Rich took `[mt]` in `pct_counts[mt]` for a style tag, so `view`
    listed `pct_counts` and `ls` showed `X_umap` for `X_[red]umap`, names
    the next command then could not find."""
    truth = ad.read_h5ad(bracketed)
    names = list(truth.obs.columns) + list(truth.obsm.keys())
    for argv in (
        ["view", str(bracketed)],
        ["view", "--tree", "--depth", "1", str(bracketed)],
        ["ls", str(bracketed)],
        ["ls", "--long", str(bracketed)],
    ):
        result = runner.invoke(app, argv)
        assert result.exit_code == 0, (argv, result.output)
        for name in names:
            assert name in result.stdout, (argv, name, result.stdout)


def test_view_of_an_entry_prints_its_path_and_attributes_as_they_are(bracketed):
    """F042: an attribute value holding `[/oops]` raised Rich's MarkupError,
    so `view` failed on a valid store, and the path lost its `[red]`."""
    result = runner.invoke(app, ["view", str(bracketed), f"obsm/{OBSM_KEY}"])
    assert result.exit_code == 0, result.output
    assert f"obsm/{OBSM_KEY}" in result.stdout
    with h5py.File(bracketed, "r") as f:
        note = f[f"obsm/{OBSM_KEY}"].attrs["note"]
    assert f"note: {note}" in result.stdout


def test_split_names_its_column_and_groups_with_square_brackets_as_they_are(
    bracketed, tmp_path
):
    """F042: `Splitting on obs[batch]` lost `[batch]`, a `[red]b` label was
    coloured and renamed `b`, and an `x[/y]` label crashed the plan."""
    labels = list(ad.read_h5ad(bracketed).obs["batch[1]"].cat.categories)
    result = runner.invoke(
        app, ["split", str(bracketed), "--by", "batch[1]", "-o", str(tmp_path / "out"), "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    assert "obs[batch[1]]" in result.stderr
    for label in labels:
        assert repr(label) in result.stderr, (label, result.stderr)


def test_messages_name_an_output_whose_path_holds_square_brackets(bracketed, tmp_path):
    """F042: paths are user input too; `Wrote [red]out.h5ad` lost `[red]`."""
    output = tmp_path / "[red]out.h5ad"
    result = runner.invoke(
        app, ["recast", str(bracketed), "X", "-o", str(output), "--dtype", "float64"]
    )
    assert result.exit_code == 0, result.output
    assert ad.read_h5ad(output).X.dtype == np.float64
    assert f"Wrote {output}" in result.stderr


def test_view_of_a_missing_entry_fails_on_stderr_with_exit_1(sample_h5ad_file):
    """F096: the `Error:` line went to stdout with exit 0, so a script took
    it for the entry's description; `ls` already failed properly."""
    result = runner.invoke(app, ["view", str(sample_h5ad_file), "obsm/X_missing"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr.startswith("Error:")
    assert "obsm/X_missing" in result.stderr


def _run_redirected(argv, tmp_path, env=None):
    """Run the CLI as a pipeline step does: every stream a file, no terminal."""
    out, err = tmp_path / "out.txt", tmp_path / "err.txt"
    clean = {k: v for k, v in os.environ.items() if k not in ("FORCE_COLOR", "COLUMNS", "NO_COLOR")}
    clean["TERM"] = "xterm-256color"
    clean.update(env or {})
    with open(out, "wb") as stdout, open(err, "wb") as stderr:
        code = subprocess.run(
            [sys.executable, "-c", "from adata.cli import main; main()", *argv],
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            env=clean,
            timeout=120,
        ).returncode
    return code, out.read_text(), err.read_text()


def test_an_error_in_a_log_file_is_one_plain_line_starting_error(sample_h5ad_file, tmp_path):
    """F151: the stderr console forced a terminal, so `2> log` held cursor
    and colour codes before `Error:` and the message wrapped at column 80:
    `grep '^Error:' log` found nothing, against what the pipeline docs say."""
    deep = tmp_path / ("a_rather_long_folder_name_" * 4) / "and_a_long_output_name.h5ad"
    code, out, err = _run_redirected(
        ["subset", str(sample_h5ad_file), "-o", str(deep), "--obs-query", "nope == 1"], tmp_path
    )
    assert code == 1
    assert out == ""
    assert "\x1b" not in err
    errors = [line for line in err.splitlines() if line.startswith("Error:")]
    assert len(errors) == 1, err
    assert "nope" in errors[0]
    assert err.endswith(errors[0] + "\n"), err


def test_output_piped_to_a_file_has_no_terminal_codes(sample_h5ad_file, tmp_path):
    """F151: neither stream holds ANSI codes when it is not a terminal."""
    code, out, err = _run_redirected(["view", "--tree", str(sample_h5ad_file)], tmp_path)
    assert code == 0, err
    assert "\x1b" not in out + err
    assert "obs" in out


def _help_sources():
    """(command path, help text) for every command and option, as written."""
    found = []

    def walk(command, path):
        found.append((path, command.help or ""))
        for param in command.params:
            found.append((path, getattr(param, "help", None) or ""))
        for name, sub in (getattr(command, "commands", None) or {}).items():
            walk(sub, path + [name])

    walk(get_command(app), [])
    return found


def _rendered_help(path):
    result = runner.invoke(app, path + ["--help"], env={"COLUMNS": "400"}, terminal_width=400)
    assert result.exit_code == 0, result.output
    return " ".join(result.output.split())


def test_convert_help_keeps_the_extras_in_its_install_hints():
    """F160: Rich read `[spatial]` and `[pickle]` as tags, so the hints said
    only "(needs pyadata-cli)", which anyone reading them already has."""
    rendered = _rendered_help(["convert"])
    assert "pyadata-cli[spatial]" in rendered
    assert "pyadata-cli[pickle]" in rendered


def test_every_bracketed_word_in_help_text_survives_rendering():
    """F160, in general: any `[word]` a help string holds reaches the reader."""
    tag = re.compile(r"\\?\[([a-z#/@][^\[\]]*)\]")
    missing = []
    for path, text in _help_sources():
        words = {f"[{m}]" for m in tag.findall(text)}
        if not words:
            continue
        rendered = _rendered_help(path)
        missing += [(path, w) for w in sorted(words) if w not in rendered]
    assert not missing, missing


def _leave_raises(monkeypatch):
    """`main` ends a failed run with os._exit, which would end pytest too."""

    def leave(code):
        raise SystemExit(code)

    monkeypatch.setattr(cli, "_leave", leave)


def test_main_runs_the_arguments_it_is_given(monkeypatch, capsys):
    """F161: `main(argv)` ignored argv and parsed the host's sys.argv, so an
    embedding caller ran some other command, or failed on its arguments."""
    _leave_raises(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["adata", "no-such-command"])
    with pytest.raises(SystemExit) as done:
        cli.main(["--version"])
    assert done.value.code == 0
    assert capsys.readouterr().out.strip() == version("pyadata-cli")


def test_the_deprecated_entry_point_warns_on_stderr_and_runs_its_arguments(
    monkeypatch, capsys
):
    """F161: `main_deprecated(argv)` passed argv on to a `main` that dropped it."""
    _leave_raises(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["h5ad", "no-such-command"])
    with pytest.raises(SystemExit) as done:
        cli.main_deprecated(["--version"])
    assert done.value.code == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == version("pyadata-cli")
    assert "'h5ad' command is deprecated" in captured.err


def test_main_run_from_the_command_line_leaves_with_the_failing_code(monkeypatch, tmp_path):
    """Run as the `adata` command, a failed run still ends through `_leave`."""
    codes = []
    monkeypatch.setattr(cli, "_leave", lambda code: codes.append(code))
    monkeypatch.setattr(sys, "argv", ["adata", "view", str(tmp_path / "missing.h5ad")])
    with pytest.raises(SystemExit):
        cli.main()
    assert codes == [2]


def _huge_pages() -> bool:
    """Whether numpy asks for huge pages now, leaving it as it is."""
    from numpy._core.multiarray import _set_madvise_hugepage

    now = bool(_set_madvise_hugepage(False))
    _set_madvise_hugepage(now)
    return now


@pytest.mark.parametrize("chosen,during", [(None, False), ("1", True), ("0", True)])
def test_a_run_asks_numpy_for_no_huge_pages_unless_the_user_chose(monkeypatch, chosen, during):
    """On a node whose memory was fragmented, numpy's request for huge pages
    made every page fault wait on a failed compaction: a 2 GB write had
    written nothing after 55 minutes, and took 11 seconds without it. A run
    turns the request off, keeps a NUMPY_MADVISE_HUGEPAGE the user set (numpy
    read it at import), and puts the setting back for a caller that runs on."""
    from numpy._core.multiarray import _set_madvise_hugepage

    if chosen is None:
        monkeypatch.delenv("NUMPY_MADVISE_HUGEPAGE", raising=False)
    else:
        monkeypatch.setenv("NUMPY_MADVISE_HUGEPAGE", chosen)
    seen = []
    monkeypatch.setattr(cli, "app", lambda **_: seen.append(_huge_pages()))
    before = _set_madvise_hugepage(True)
    try:
        cli.main(["view", "x.h5ad"])
        after = _huge_pages()
    finally:
        _set_madvise_hugepage(before)
    assert seen == [during]
    assert after is True


@pytest.mark.parametrize(
    "value", ["plain", "pct_counts[mt]", "[red]b", "x[/y]", "x[red", "a]b", "end\\", "two\\\\", "a\\[b]", "[link=x]y"]
)
@pytest.mark.parametrize(
    "template,expected",
    [
        ("[cyan]{}[/]", "{}"),
        ("{}: tail", "{}: tail"),
        ("'{}'", "'{}'"),
        ("[dim]{}[/dim] [green]ok[/]", "{} ok"),
    ],
)
def test_literal_prints_any_value_as_it_is_whatever_follows_it(value, template, expected):
    """F042, from the review: `rich.markup.escape` doubles a trailing
    backslash so a tag after it still counts, and where text followed instead
    the name printed with two (`Skipping obsm/emb\\\\: ...`).

    A template never writes brackets around a value (`obs\\[{}]`): a value
    with an unclosed `[` would close into a tag there, so split escapes the
    whole `obs[column]`."""
    from rich.text import Text

    from adata.util.markup import literal

    assert Text.from_markup(template.format(literal(value))).plain == expected.format(value)


def test_split_names_a_column_holding_an_unclosed_bracket_as_it_is(tmp_path):
    """F042, from the review: `obs\\[{column}]` closed a column `x[red` into the
    tag `[red]`, so the header read `Splitting on obs[x` in red."""
    obs = pd.DataFrame({"x[red": pd.Categorical(["a", "a", "b"]), "y\\": ["u", "v", "v"]},
                       index=["c0", "c1", "c2"])
    path = tmp_path / "open.h5ad"
    ad.AnnData(np.ones((3, 2), dtype="float32"), obs=obs).write_h5ad(path)
    for column in ad.read_h5ad(path).obs.columns:
        result = runner.invoke(
            app, ["split", str(path), "--by", column, "-o", str(tmp_path / "out"), "--dry-run"]
        )
        assert result.exit_code == 0, result.output
        assert f"Splitting on obs[{column}]: 2 groups" in result.stderr


def test_a_name_ending_in_a_backslash_prints_with_one(tmp_path):
    """F042, from the review: view printed `Path: uns/slash\\\\`."""
    path = tmp_path / "slash.h5ad"
    adata = ad.AnnData(np.ones((2, 2), dtype="float32"))
    adata.uns["slash\\"] = np.arange(3)
    adata.write_h5ad(path)
    assert "slash\\" in ad.read_h5ad(path).uns
    viewed = runner.invoke(app, ["view", str(path), "uns/slash\\"])
    assert viewed.exit_code == 0, viewed.output
    assert "Path: uns/slash\\\n" in viewed.stdout
    listed = runner.invoke(app, ["ls", str(path), "uns"])
    assert listed.exit_code == 0, listed.output
    assert "slash\\\n" in listed.stdout and "slash\\\\" not in listed.stdout


def test_main_given_arguments_raises_on_failure_rather_than_ending_the_process(monkeypatch):
    """F161, from the review: a failure in `main(argv)` ended the process with
    os._exit, so a test or notebook embedding the CLI died with it."""
    left = []
    monkeypatch.setattr(cli, "_leave", lambda code: left.append(code))
    with pytest.raises(SystemExit) as done:
        cli.main(["view", "/no/such/store.h5ad"])
    assert done.value.code == 2
    assert left == []


# ---------------------------------------------------------------------------
# F183, F186: control characters in names


#: Every character a terminal may take as a command: C0, DEL and C1.
CONTROLS = [chr(c) for c in (*range(0x20), *range(0x7F, 0xA0))]
_CONTROL = re.compile("[\x00-\x1f\x7f-\x9f]")

#: A member name that sets the window's title (OSC), clears the screen
#: (CSI 2J), and opens a CSI in its one-byte C1 form.
STEERING = "col\x1b]0;TITLE-SET\x07\x1b[2J\x9b31mred"


def test_literal_shows_every_control_character_as_an_escape():
    """F183: `literal` escaped only Rich's markup, and Rich drops only BEL,
    BS, VT, FF and CR, so an ESC in a member name reached the terminal:
    `\\x1b]0;...\\x07` set the window's title and `\\x1b[2J` cleared the screen."""
    from rich.text import Text

    from adata.util.markup import literal

    for char in CONTROLS:
        shown = Text.from_markup(f"[cyan]{literal('a' + char + 'b')}[/]").plain
        assert shown == "a" + repr(char)[1:-1] + "b", repr(char)  # as Python spells it
        assert not _CONTROL.search(shown), repr(char)
    assert Text.from_markup(literal(STEERING)).plain == repr(STEERING)[1:-1]


def _steering_store(path: Path) -> Path:
    adata = ad.AnnData(np.ones((2, 2), dtype="float32"))
    adata.uns[STEERING] = np.arange(3)
    adata.write_h5ad(path)
    with h5py.File(path, "r") as f:
        assert list(f["uns"]) == [STEERING]  # the name, as h5py reads it back
    return path


def test_names_from_a_store_cannot_steer_the_terminal(tmp_path):
    """F183: `ls`, `view` and the messages that name a member printed its
    escape sequences raw, so opening a store from elsewhere could set the
    window's title, clear the screen or rewrite what was printed before."""
    from adata.util.markup import visible

    store = _steering_store(tmp_path / "names.h5ad")
    entry = f"uns/{STEERING}"
    for argv, expect in (
        (["ls", store], 0),
        (["ls", "--long", store, "uns"], 0),
        (["view", "--tree", store], 0),
        (["view", store, entry], 0),
        (["view", store, entry + "-missing"], 1),
        (["export", "dict", store, entry + "-missing"], 1),
    ):
        code, out, err = _run_redirected([str(a) for a in argv], tmp_path)
        assert code == expect, (argv, out, err)
        assert not _CONTROL.search((out + err).replace("\n", "")), (argv, out + err)
        assert visible(STEERING) in out + err, (argv, out + err)


def test_ls_plain_writes_every_member_on_a_line_of_its_own(tmp_path):
    """F186: `ls --plain` wrote each name as it is, so a member `uns/obs\\nX`
    came out as the two paths `uns/obs` and `X`, and a pipeline then acted
    on the real top-level obs and X."""
    from adata.util.markup import visible

    store = tmp_path / "names.h5"
    names = ["obs\nX", "tab\there", "cr\rhere", "nel\x85here", "fs\x1chere", STEERING]
    with h5py.File(store, "w") as f:
        uns = f.create_group("uns")
        for name in names:
            uns.create_dataset(name, data=np.arange(2))
        members = []
        f.visit(members.append)  # h5py's own walk: the oracle
    assert len(members) == 1 + len(names)

    code, out, err = _run_redirected(["ls", "-1", str(store)], tmp_path)
    assert code == 0, err
    lines = out.split("\n")
    assert lines.pop() == ""
    assert sorted(lines) == sorted(visible(m) for m in members)
    assert "X" not in lines and "uns/obs" not in lines
    assert not _CONTROL.search(out.replace("\n", ""))


# ---------------------------------------------------------------------------
# F184: a reader that stops early


def _clean_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("FORCE_COLOR", "COLUMNS", "NO_COLOR")}
    env["TERM"] = "xterm-256color"
    return env


def _read_then_close(argv, cwd, take=None):
    """Run the CLI in `cwd` with stdout a pipe that is closed after its
    first line (`take` None) or `take` bytes, as `| head` closes it; the
    exit code, what was read, and stderr. Nothing more is read after closing."""
    proc = subprocess.Popen(
        [sys.executable, "-c", "from adata.cli import main; main()", *map(str, argv)],
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_clean_env(),
    )
    try:
        head = proc.stdout.readline() if take is None else proc.stdout.read(take)
        proc.stdout.close()
        err = proc.stderr.read()
        return proc.wait(timeout=120), head, err.decode()
    finally:
        proc.kill()


def _wide_store(path: Path, n: int = 2000) -> Path:
    """A plain HDF5 file whose listing outgrows any pipe's buffer, so the
    writes go on after the reader has gone."""
    with h5py.File(path, "w") as f:
        for i in range(n):
            f.create_dataset(f"d{i:05d}_{'x' * 100}", data=[i])
    return path


@pytest.mark.parametrize("plain", [True, False], ids=["plain", "tree"])
def test_ls_piped_into_head_ends_quietly_with_exit_0(tmp_path, plain):
    """F184: `adata ls store -1 | head -1` printed the line, then
    `Error: [Errno 32] Broken pipe` with exit 1, and the tree ended with
    exit 1 and nothing said (Rich's console ends the process itself),
    either failing a `pipefail` script; only `export` ended quietly (#91)."""
    store = _wide_store(tmp_path / "wide.h5")
    with h5py.File(store, "r") as f:
        first = sorted(f)[0]

    code, head, err = _read_then_close(["ls", store.name] + (["-1"] if plain else []), tmp_path)
    assert (code, err) == (0, "")
    assert head.decode().strip() == (first if plain else store.name)


def test_export_image_piped_into_head_ends_quietly_with_exit_0(tmp_path):
    """F184: `adata export image store img | head -c 8` ended with
    `Error: [Errno 32] Broken pipe` and exit 1, where every other export
    ended quietly (#91)."""
    from PIL import PngImagePlugin

    store = tmp_path / "img.h5ad"
    adata = ad.AnnData(np.ones((2, 2), dtype="float32"))
    adata.uns["img"] = np.random.default_rng(0).integers(0, 255, (600, 600, 3), dtype=np.uint8)
    adata.write_h5ad(store)

    code, head, err = _read_then_close(["export", "image", store, "uns/img"], tmp_path, take=8)
    assert (code, err) == (0, "")
    assert head == PngImagePlugin._MAGIC


@pytest.mark.parametrize("argv", [["ls", "-1", "short.h5"], ["--version"]], ids=["ls", "version"])
def test_short_output_whose_reader_is_gone_still_ends_quietly(tmp_path, argv):
    """F184: a listing short enough to wait in stdout's buffer met the
    closed pipe only at the interpreter's exit, which reported it as an
    ignored BrokenPipeError and exited 120; `--version`, printed outside
    any command, ended with Rich's own exit 1."""
    store = tmp_path / "short.h5"
    with h5py.File(store, "w") as f:
        f.create_dataset("X", data=[[1.0]])
    proc = subprocess.Popen(
        [sys.executable, "-c", "from adata.cli import main; main()", *argv],
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_clean_env(),
    )
    proc.stdout.close()  # long before the interpreter has started, let alone listed
    err = proc.stderr.read().decode()
    assert (proc.wait(timeout=120), err) == (0, "")


def test_view_piped_into_head_ends_quietly_with_exit_0(tmp_path):
    """F184: `adata view --tree store | head -1` ended with exit 1 and
    nothing said: Rich's console ends the process itself when a write meets
    a pipe whose reader has gone."""
    store = tmp_path / "wide.h5ad"
    ad.AnnData(np.ones((2, 2), dtype="float32")).write_h5ad(store)
    with h5py.File(store, "a") as f:
        for i in range(2000):
            f["uns"].create_dataset(f"d{i:05d}_{'x' * 100}", data=[i])

    code, head, err = _read_then_close(["view", "--tree", store.name], tmp_path)
    assert (code, err) == (0, "")
    assert head.decode().startswith("An object with n_obs × n_var: 2 × 2")


def test_a_closed_pipe_leaves_the_results_console_working_for_the_next_run(
    monkeypatch, capsys, sample_h5ad_file
):
    """F184, from the review: the results console was made quiet for the
    rest of the process, as Rich makes it, so after one run whose reader had
    gone, a caller embedding `main` saw every later run print nothing."""

    class Closed(io.StringIO):
        def write(self, text):
            raise BrokenPipeError(32, "Broken pipe")

    working = sys.stdout
    monkeypatch.setattr(sys, "stdout", Closed())
    with pytest.raises(SystemExit) as done:
        cli.main(["ls", str(sample_h5ad_file)])
    assert done.value.code == 0
    monkeypatch.setattr(sys, "stdout", working)
    with pytest.raises(SystemExit) as done:
        cli.main(["ls", str(sample_h5ad_file)])
    assert done.value.code == 0
    printed = capsys.readouterr().out
    with h5py.File(sample_h5ad_file, "r") as f:
        assert list(f) and all(name in printed for name in f)


@pytest.mark.parametrize("command", ["create", "export dataframe", "export dict"])
def test_a_run_with_stdout_closed_still_succeeds(tmp_path, command):
    """F184, from the review: started with stdout closed (`>&-`), Python has
    no sys.stdout. Flushing it before the run ended took one for granted, so
    a store written in full ended in a traceback and exit 1. `export ... -o
    file` failed the same way already on `main`, with `'NoneType' object has
    no attribute 'flush'`: the check every export makes for a reader that
    stopped flushed stdout too, and staging then threw the finished file away."""
    import json

    source = tmp_path / "in.h5ad"
    obs = pd.DataFrame({"n": [1, 2, 3]}, index=["c0", "c1", "c2"])
    ad.AnnData(np.ones((3, 2), dtype="float32"), obs=obs, uns={"k": 1}).write_h5ad(source)
    out = tmp_path / {"create": "made.h5ad", "export dataframe": "obs.csv", "export dict": "uns.json"}[command]
    argv = {
        "create": ["create", out, "--n-obs", "3", "--n-var", "2"],
        "export dataframe": ["export", "dataframe", source, "obs", "-o", out],
        "export dict": ["export", "dict", source, "uns", "-o", out],
    }[command]
    result = subprocess.run(
        ["sh", "-c", 'exec "$@" >&-', "sh", sys.executable, "-c",
         "from adata.cli import main; main()", *map(str, argv)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env=_clean_env(),
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert b"Traceback" not in result.stderr and b"Error" not in result.stderr
    if command == "create":
        assert ad.read_h5ad(out).shape == (3, 2)
    elif command == "export dataframe":
        assert pd.read_csv(out, index_col=0)["n"].tolist() == ad.read_h5ad(source).obs["n"].tolist()
    else:
        assert json.loads(out.read_text()) == {"k": ad.read_h5ad(source).uns["k"]}


def _messages_unread(argv) -> int:
    """Run the CLI with stderr a pipe closed before its first message
    (`2>&1 | head` gone), and stdout read; the exit code."""
    proc = subprocess.Popen(
        [sys.executable, "-c", "from adata.cli import main; main()", *map(str, argv)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_clean_env(),
    )
    proc.stderr.close()  # long before its first message
    assert proc.stdout.read() == b""
    return proc.wait(timeout=120)


def test_a_writer_whose_messages_have_no_reader_finishes_and_says_so(tmp_path):
    """F184, from the review: Rich ended a run at the first message it could
    not write, with exit 1, whether that came before the store was written
    or after it was renamed into place, so a `pipefail` script could not
    tell. Messages are dropped instead, and the exit code says whether the
    command did its work."""
    source = tmp_path / "in.h5ad"
    obs = pd.DataFrame({"grp": pd.Categorical(list("abab"))}, index=[f"c{i}" for i in range(4)])
    ad.AnnData(np.ones((4, 3), dtype="float32"), obs=obs).write_h5ad(source)
    kept, refused = tmp_path / "kept.h5ad", tmp_path / "refused.h5ad"

    assert _messages_unread(["subset", source, "-o", kept, "-q", "grp == a"]) == 0
    assert list(ad.read_h5ad(kept).obs_names) == list(obs.index[obs["grp"] == "a"])
    assert _messages_unread(["subset", source, "-o", refused, "-q", "missing == 1"]) == 1
    assert not refused.exists()

def test_a_python_warning_prints_as_one_warning_line(tmp_path):
    """F185: Python's own format printed a warning from the storage layer as
    `.../storage/__init__.py:315: UserWarning: ...` and then that line of
    source, where every other warning the CLI prints is a `Warning:` line."""
    import warnings

    store = tmp_path / "plain.h5"
    with h5py.File(store, "w") as f:
        f.create_dataset("X", data=[[1.0]])
    python_style = warnings.formatwarning("m", UserWarning, "storage.py", 315)
    assert re.match(r"storage\.py:315: UserWarning: m", python_style)  # what it used to print

    code, out, err = _run_redirected(["view", str(store)], tmp_path)
    assert code == 1
    lines = err.splitlines()
    assert len(lines) == 2, err
    assert lines[0].startswith(f"Warning: Store '{store}' root has missing or invalid AnnData attrs")
    assert lines[1].startswith("Error:")
    assert not re.search(r"\.py:\d+: \w*Warning", err)


def test_a_warning_is_escaped_and_main_puts_back_pythons_own_display(monkeypatch, capsys):
    """F185: the warning's message is escaped as any other message is, and
    `main` leaves `warnings.showwarning` as it found it, for an embedding
    caller."""
    import warnings

    from adata.util.markup import visible

    message = "kept [red]as is[/] " + STEERING
    before = warnings.showwarning

    def run(**_):
        warnings.warn(message, UserWarning)
        raise SystemExit(0)

    monkeypatch.setattr(cli, "app", run)
    with pytest.raises(SystemExit):
        cli.main(["view", "x.h5ad"])
    assert warnings.showwarning is before
    err = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().err)  # FORCE_COLOR's codes, if set
    assert err == f"Warning: {visible(message)}\n"
