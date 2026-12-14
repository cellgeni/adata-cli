"""The workflows test what they say, publish only what passed, and hold no
token they do not need.

Three of the four workflows run only for a release, so a mistake in them
shows up at a release and nowhere earlier. These tests read the workflow
files, the Dockerfile and Dependabot's config as GitHub and Docker would, and
check the properties that matter at the next tag: which jobs can publish in
which run, which hold a write token, and what each runs. Their scripts run
here against real git repositories and stand-ins for `gh`. The `workflows`
job in tests.yml lints the same files with actionlint and zizmor.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
# Not importorskip: a missing parser must fail these, not skip them. PyYAML
# comes with zarr (through donfig), and markdown-it-py with rich.
import yaml
from markdown_it import MarkdownIt

ROOT = Path(__file__).parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def _load(name):
    workflow = yaml.safe_load((WORKFLOWS / name).read_text())
    # YAML 1.1 reads the bare key `on` as True.
    if True in workflow:
        workflow["on"] = workflow.pop(True)
    return workflow


def _workflows():
    return sorted(path.name for path in WORKFLOWS.glob("*.yml"))


def _evaluate(expression, results, github, inputs, outputs):
    """A job's `if:`, for the subset of GitHub's expression syntax used here.

    `results` holds the result of each job it needs, and `outputs` their
    outputs. As on GitHub, an expression with no status function is
    implicitly `success() && (...)`.
    """
    expression = " ".join(expression.split())  # `if: |` spans lines
    if expression.startswith("${{"):
        expression = expression[3:-2]
    implicit = not re.search(r"\b(success|failure|always|cancelled)\(\)", expression)
    succeeded = all(result == "success" for result in results.values())

    py = re.sub(
        r"\bneeds\.([\w-]+)\.result\b", lambda m: repr(results[m[1]]), expression
    )
    py = re.sub(
        r"\bneeds\.([\w-]+)\.outputs\.([\w-]+)",
        lambda m: repr(outputs.get(m[1], {}).get(m[2], "")),
        py,
    )

    def lookup(path):
        # As on GitHub, a property of something absent is null, not an error:
        # `github.event.pull_request.head.repo.fork` on a push. A context
        # this stand-in does not model is an error, so a misspelt one is too.
        first, *rest = path.split(".")
        value = github[first]
        for key in rest:
            value = value.get(key) if isinstance(value, dict) else None
        return value

    py = re.sub(r"\bgithub\.([\w.]+)", lambda m: repr(lookup(m[1])), py)
    py = re.sub(r"\binputs\.(\w+)", lambda m: repr(inputs.get(m[1])), py)
    py = py.replace("&&", " and ").replace("||", " or ")
    py = re.sub(r"!(?!=)", " not ", py)
    py = py.replace("always()", "True").replace("success()", repr(succeeded))
    py = py.replace("failure()", "False").replace("cancelled()", "False")
    py = py.replace("startsWith(", "_starts(")
    value = bool(eval(py, {"__builtins__": {}, "_starts": str.startswith}))
    return value and (succeeded or not implicit)


def _run(workflow, event, ref, inputs=None, failing=(), outputs=None, *,
         actor="maintainer", payload=None):
    """Each job's result in one run, given which jobs fail if they run and
    what the jobs that ran put out. `actor` is who started the run, and
    `payload` the event's (`github.event`)."""
    jobs = workflow["jobs"]
    github = {
        "event_name": event,
        "ref": ref,
        "ref_type": "tag" if ref.startswith("refs/tags/") else "branch",
        "ref_name": ref.rsplit("/", 1)[-1],
        "actor": actor,
        "event": payload or {},
    }
    results = {}

    def result(name):
        if name not in results:
            needs = jobs[name].get("needs", [])
            needs = [needs] if isinstance(needs, str) else needs
            before = {need: result(need) for need in needs}
            runs = _evaluate(
                str(jobs[name].get("if", "success()")), before, github,
                inputs or {}, outputs or {},
            )
            results[name] = (
                "skipped" if not runs else "failure" if name in failing else "success"
            )
        return results[name]

    for name in jobs:
        result(name)
    return results


PUBLISHERS = {"publish-testpypi", "publish-pypi", "image", "github-release"}
TAG = "refs/tags/0.17.5"


@pytest.mark.parametrize(
    "event, ref, target, failing, published",
    [
        ("push", TAG, None, (), {"publish-pypi", "image", "github-release"}),
        ("workflow_dispatch", TAG, "testpypi", (), {"publish-testpypi"}),
        ("workflow_dispatch", TAG, "pypi", (), {"publish-pypi", "image", "github-release"}),
        ("workflow_dispatch", "refs/heads/main", "testpypi", (), {"publish-testpypi"}),
        # check-version refuses a branch, so the run fails rather than pass.
        ("workflow_dispatch", "refs/heads/main", "pypi", ("check-version",), set()),
        ("push", TAG, None, ("test",), set()),
        ("push", TAG, None, ("check-version",), set()),
        ("push", TAG, None, ("build",), set()),
        ("push", TAG, None, ("publish-pypi",), set()),
        # PyPI has the version by then, so the release still announces it.
        ("push", TAG, None, ("image",), {"publish-pypi", "github-release"}),
    ],
    ids=[
        "tag", "testpypi-dispatch-from-tag", "pypi-dispatch-from-tag",
        "testpypi-dispatch-from-branch", "pypi-dispatch-from-branch",
        "tests-fail", "tag-is-not-the-version", "build-fails", "pypi-upload-fails",
        "image-fails",
    ],
)
def test_each_run_publishes_exactly_what_passed(event, ref, target, failing, published):
    """F142, F143: up to 0.17.4 a TestPyPI dispatch from a tag also
    published to PyPI, a PyPI dispatch from a branch published whatever
    pyproject said, and the image was pushed, and :latest moved, on any tag,
    tests or no tests.
    """
    inputs = {"target": target} if target else {}
    results = _run(_load("publish.yml"), event, ref, inputs, failing)
    assert {
        job for job in PUBLISHERS if results.get(job) == "success"
    } == published
    for job in failing:
        assert results[job] == "failure", f"{job} must run, so the run goes red"


@pytest.mark.parametrize(
    "event, target, failing, starts",
    [
        ("push", None, (), True),
        ("workflow_dispatch", "pypi", (), True),
        ("workflow_dispatch", "testpypi", (), False),
        ("push", None, ("check-version",), False),
        ("push", None, ("test",), False),
        ("push", None, ("publish-pypi",), False),
        ("push", None, ("github-release",), False),
        # PyPI and the release page have the version, so it is measured.
        ("push", None, ("image",), True),
    ],
    ids=[
        "tag", "pypi-dispatch", "testpypi-dispatch", "tag-refused", "tests-fail",
        "pypi-upload-fails", "release-fails", "image-fails",
    ],
)
def test_the_benchmark_starts_only_once_the_release_is_out(
    tmp_path, event, target, failing, starts
):
    """F195: up to 0.17.10 every tag pushed started benchmark.yml, beside
    publish.yml, and its results were committed to main even for a tag that
    publish.yml refused. Now only publish.yml starts it, once PyPI has the
    version and the release page exists, by a dispatch from the tag."""
    assert set(_load("benchmark.yml")["on"]) == {"workflow_dispatch"}
    inputs = {"target": target} if target else {}
    results = _run(_load("publish.yml"), event, TAG, inputs, failing)
    assert (results["benchmark"] == "success") == starts

    # What the dispatch asks for, against what benchmark.yml takes: GitHub
    # refuses a dispatch naming an input the workflow lacks, or a choice it
    # does not offer, and by then PyPI has the release.
    calls = tmp_path / "calls"
    done = _bash(
        _script("publish.yml", "benchmark", "start"), tmp_path,
        PATH=_stand_in(tmp_path, "gh", 'printf "%s\\n" "$@" > "$CALLS"\n'),
        CALLS=str(calls), TAG="0.17.5",
    )
    assert done.returncode == 0, done.stderr
    args = calls.read_text().splitlines()
    assert args[:2] == ["workflow", "run"] and (WORKFLOWS / args[2]).is_file()
    assert args[args.index("--ref") + 1] == "0.17.5"
    fields = dict(
        args[i + 1].split("=", 1) for i, arg in enumerate(args) if arg == "-f"
    )
    declared = _load(args[2])["on"]["workflow_dispatch"]["inputs"]
    assert set(fields) <= set(declared)
    for name, value in fields.items():
        if declared[name]["type"] == "choice":
            assert value in declared[name]["options"], name
        if declared[name]["type"] == "boolean":
            assert value in {"true", "false"}, name
    assert fields == {"tier": "ci", "publish": "true"}


def _script(workflow, job, step_id):
    steps = _load(workflow)["jobs"][job]["steps"]
    return next(step for step in steps if step.get("id") == step_id)["run"]


def _environ():
    """This process's environment, less what points git at a repository:
    run from a git hook, GIT_DIR and GIT_INDEX_FILE would aim the tests' git
    at the checkout running them."""
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def _bash(script, cwd, **env):
    """A `run:` script under GitHub's default shell, `bash -e`, with no
    pipefail."""
    return subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=cwd,
        env={**_environ(), **env},
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "ref_type, ref_name, declared, ok",
    [
        ("tag", "0.17.5", "0.17.5", True),
        ("tag", "0.17.5", "0.17.4", False),
        ("branch", "main", "0.17.5", False),
    ],
    ids=["tag-is-the-version", "tag-is-not-the-version", "branch"],
)
def test_check_version_passes_only_a_tag_that_names_the_version(
    tmp_path, ref_type, ref_name, declared, ok
):
    """F142: up to 0.17.4 a PyPI dispatch from a branch skipped the version
    check and published whatever pyproject.toml declared."""
    (tmp_path / "pyproject.toml").write_text(f'[project]\nversion = "{declared}"\n')
    output = tmp_path / "output"
    done = _bash(
        _script("publish.yml", "check-version", "version"), tmp_path,
        GITHUB_REF_TYPE=ref_type, GITHUB_REF_NAME=ref_name,
        GITHUB_OUTPUT=str(output),
    )
    assert (done.returncode == 0) == ok, done.stdout + done.stderr
    if ok:
        assert output.read_text() == f"version={declared}\n"


#: git kept apart from the user's and the system's configuration (a signing
#: key, hooks), with an identity of its own.
GIT = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "adata-cli tests",
    "GIT_AUTHOR_EMAIL": "tests@example.org",
    "GIT_COMMITTER_NAME": "adata-cli tests",
    "GIT_COMMITTER_EMAIL": "tests@example.org",
}


def _git(cwd, *args):
    return subprocess.run(
        ["git", *args], cwd=cwd, env={**_environ(), **GIT},
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def _release_history(repo):
    """main is A, B. A release branch makes R off A; M merges it into main,
    and S is what a squash merge would have put on main instead."""
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "A")
    a = _git(repo, "rev-parse", "HEAD")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "B")
    b = _git(repo, "rev-parse", "HEAD")
    _git(repo, "switch", "-q", "-c", "release/0.17.5", a)
    (repo / "pyproject.toml").write_text('[project]\nversion = "0.17.5"\n')
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-q", "-m", "Release 0.17.5")
    r = _git(repo, "rev-parse", "HEAD")
    tree = f"{r}^{{tree}}"
    m = _git(repo, "commit-tree", tree, "-p", b, "-p", r, "-m", "Merge release/0.17.5")
    s = _git(repo, "commit-tree", tree, "-p", b, "-m", "Release 0.17.5 (squashed)")
    return {"A": a, "B": b, "R": r, "M": m, "S": s}


@pytest.mark.parametrize(
    "tagged, main, decoy, ok",
    [
        ("B", "B", None, True),
        ("A", "B", None, True),
        ("R", "M", None, True),
        ("R", "B", None, False),
        ("R", "S", None, False),
        ("B", None, None, False),
        # git reads a bare `origin/main` as this tag before the remote's main.
        ("R", "B", "R", False),
    ],
    ids=[
        "main", "earlier-on-main", "merged-release-branch", "unmerged-release-branch",
        "squash-merged-release-branch", "main-not-fetched", "tag-named-origin/main",
    ],
)
def test_a_release_tag_must_be_on_main(tmp_path, tagged, main, decoy, ok):
    """F193: release tags were not restricted to commits on main. The
    repository's settings are the gate now; check-version adds the check
    that the tagged commit is one main has, as git itself answers it, so a
    tag pushed by mistake on an unmerged or squashed branch publishes
    nothing."""
    job = _load("publish.yml")["jobs"]["check-version"]
    checkout = next(s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@"))
    assert checkout["with"]["fetch-depth"] == 0, "check-version needs main's history"

    commits = _release_history(tmp_path)
    _git(tmp_path, "checkout", "-q", "--detach", commits[tagged])
    if main:
        _git(tmp_path, "update-ref", "refs/remotes/origin/main", commits[main])
    if decoy:
        _git(tmp_path, "tag", "origin/main", commits[decoy])
    done = _bash(
        _script("publish.yml", "check-version", "on-main"), tmp_path,
        GITHUB_REF_NAME="0.17.5", **GIT,
    )
    assert (done.returncode == 0) == ok, done.stdout + done.stderr
    if not ok:
        assert "::error::" in done.stdout


@pytest.mark.parametrize(
    "heading, ok",
    [
        ("## 0.17.5\n\nText.\n", True),
        ("## 0.17.4\n\nText.\n", False),
        ("## 0.17.5 (soon)\n\nText.\n", False),
        ("## 0.17.5\n\n## 0.17.4\n\nText.\n", False),
        ("## 0.17.5\n", False),
    ],
    ids=["has-the-section", "no-section", "heading-is-not-the-tag", "section-is-empty", "heading-ends-the-file"],
)
def test_check_version_refuses_a_tag_the_changelog_does_not_cover(tmp_path, heading, ok):
    """The release's notes are the tag's changelog section, so a tag with
    none, or with no text in it, is refused before anything is published:
    once PyPI has the version the tag cannot change to mend the notes."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "changelog.md").write_text(f"# Changelog\n\n{heading}")
    done = _bash(
        _script("publish.yml", "check-version", "changelog"), tmp_path, TAG="0.17.5",
    )
    assert (done.returncode == 0) == ok, done.stdout + done.stderr


def test_the_release_notes_are_the_tags_changelog_section(tmp_path):
    """GitHub releases stopped at 0.11.1: they were cut by hand and the
    checklist never said so. publish.yml now writes the notes from the
    changelog, the tag's section alone."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "changelog.md").write_text(
        "# Changelog\n\n## 0.17.6\n\nNewer.\n\n## 0.17.5\n\nThis one.\n\n"
        "### Fixed\n\n- **A fix**.\n\n## 0.17.4\n\nOlder.\n"
    )
    script = _script("publish.yml", "github-release", "notes")

    done = _bash(script, tmp_path, TAG="0.17.5")
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "notes.md").read_text() == "\nThis one.\n\n### Fixed\n\n- **A fix**.\n\n"

    # A tag the changelog lacks gives empty notes, and the job fails.
    assert _bash(script, tmp_path, TAG="0.17.9").returncode != 0


def test_the_real_changelog_gives_notes_for_its_newest_release(tmp_path):
    (tmp_path / "docs").mkdir()
    changelog = (ROOT / "docs" / "changelog.md").read_text()
    (tmp_path / "docs" / "changelog.md").write_text(changelog)
    newest = re.search(r"^## (\S+)$", changelog, re.M)[1]
    done = _bash(_script("publish.yml", "github-release", "notes"), tmp_path, TAG=newest)
    assert done.returncode == 0, done.stdout + done.stderr
    notes = (tmp_path / "notes.md").read_text()
    assert notes.strip() and "\n## " not in notes


def _rendered_on_the_site(markdown):
    """As the changelog's page shows it: a newline inside a paragraph is a
    space."""
    md = MarkdownIt("commonmark").enable("table")
    md.add_render_rule("softbreak", lambda *args, **kwargs: " ")
    return md.render(markdown)


def _rendered_on_github(markdown):
    """As GitHub shows a release's notes: every newline inside a paragraph
    is a line break."""
    return MarkdownIt("commonmark", {"breaks": True}).enable("table").render(markdown)


def _notes(tmp_path, changelog, tag):
    """The changelog section, and the notes github-release makes of it."""
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "docs" / "changelog.md").write_text(changelog)
    done = _bash(_script("publish.yml", "github-release", "notes"), tmp_path, TAG=tag)
    assert done.returncode == 0, done.stdout + done.stderr
    return (tmp_path / "section.md").read_text(), (tmp_path / "notes.md").read_text()


def test_the_release_notes_read_as_the_changelog_does(tmp_path):
    """F197: GitHub shows each newline in a release's notes as a line break,
    and the notes were the changelog's section as wrapped, so every release
    page from 0.17.7 showed its paragraphs ragged. Every section of the real
    changelog now gives notes that GitHub shows as the site shows the
    section; markdown-it, set as each of them renders, is the oracle."""
    changelog = (ROOT / "docs" / "changelog.md").read_text()
    tags = re.findall(r"^## (\S+)$", changelog, re.M)
    assert len(tags) > 20
    for tag in tags:
        section, notes = _notes(tmp_path, changelog, tag)
        assert _rendered_on_github(notes) == _rendered_on_the_site(section), tag


#: The words each part of a release section may hold, from 0.17.0 on.
CAPS = {"summary": 70, "needs attention": 35, "entry": 60, "sub-bullet": 30}

ATTENTION = "**Needs attention:**"


def _words(markdown):
    """Words as a reader counts them: a link's target is not read."""
    return len(re.sub(r"\]\([^)]*\)", "]", markdown).split())


#: Tokens whose text a reader reads, besides a paragraph's: a code block or
#: an HTML block (a `<details>`) is as long to read as the words it holds.
TEXT = {"inline", "fence", "code_block", "html_block"}


def _parts(section):
    """Each part of a release section that a cap applies to, as (kind, text):
    the summary above the first heading, each item of the list after its
    Needs attention label, and each entry under a heading, whose own text
    leaves out its sub-bullets. Any other list above the first heading is
    summary, and a table is one block of text wherever it stands."""
    parts, items, summary, table = [], [], [], None
    heading = under_heading = attention = False

    def text(content):
        nonlocal attention
        if items:
            items[-1][1].append(content)
        elif under_heading:
            parts.append(("entry", content))
        elif content.strip() == ATTENTION:
            attention = True
        else:
            summary.append(content)

    for token in MarkdownIt("commonmark").enable("table").parse(section):
        if token.type == "heading_open":
            heading = under_heading = True
        elif token.type == "heading_close":
            heading = False
        elif token.type == "list_item_open":
            if items:
                kind = "sub-bullet"
            elif under_heading:
                kind = "entry"
            else:
                kind = "needs attention" if attention else "summary"
            items.append((kind, []))
        elif token.type == "list_item_close":
            kind, content = items.pop()
            if kind == "summary":
                summary.extend(content)
            else:
                parts.append((kind, " ".join(content)))
        elif token.type == "table_open":
            table = []
        elif token.type == "table_close":
            text(" ".join(table))
            table = None
        elif token.type in TEXT and not heading:
            if table is not None:
                table.append(token.content)
            else:
                text(token.content)
    return [("summary", " ".join(summary)), *parts]


def test_each_release_section_from_0_17_is_short_enough_to_read():
    """The sections of 0.17.0 to 0.18.0 grew until they were hard to read:
    summaries listed every fix in up to 220 words, 0.17.5 ran to 2,700 words
    over 59 entries, and 0.17.13's entries averaged 126 words, on scratch
    layouts and HDF5 internals. Each part of a section now has a cap (the
    shape is in AGENTS.md, under Releases); the detail belongs in the issue
    or pull request an entry links."""
    changelog = (ROOT / "docs" / "changelog.md").read_text()
    # A heading with more than the version (`## 0.19.0 (2027-01-05)`) would
    # fold its section into the one before, unchecked; publish.yml would not
    # find it either.
    headings = re.findall(r"^## (.*)$", changelog, re.M)
    assert [h for h in headings if not re.fullmatch(r"\d+\.\d+\.\d+", h)] == ["0.3.2 and earlier"]
    split = re.split(r"^## (\d+\.\d+\.\d+)$", changelog, flags=re.M)[1:]
    releases = dict(zip(split[::2], split[1::2]))
    assert len(releases) > 20
    long = []
    for tag, section in releases.items():
        if tuple(map(int, tag.split("."))) < (0, 17, 0):
            continue
        for kind, text in _parts(section):
            if (words := _words(text)) > CAPS[kind]:
                long.append(f"{tag} {kind}, {words} words: {' '.join(text.split()[:8])} …")
    assert not long, "\n".join(long)


@pytest.mark.parametrize(
    "section, kind, words",
    [
        ("A summary.\n\n### Fixed\n\n- **A lead** ([#1](https://e.org/1)). Text.\n",
         "entry", [4]),
        ("Sum.\n\n**Needs attention:**\n\n- One thing\n  to know.\n", "needs attention", [4]),
        # A group's own text is its lead alone, not its sub-bullets.
        ("Sum.\n\n### Fixed\n\n- **A group**:\n  - one fix;\n  - another.\n", "entry", [2]),
        ("Sum.\n\n### Fixed\n\n- **A group**:\n  - one fix;\n  - another.\n", "sub-bullet", [2, 1]),
        ("Two\nlines.\n\n**Needs attention:**\n\n- x\n\n### Fixed\n\n- y\n", "summary", [2]),
        # 0.17.2's entry goes on after its sub-bullets.
        ("S.\n\n### Added\n\n- **Lead**:\n  - a b\n\n  Then more.\n", "entry", [3]),
        ("Sum.\n\n- not a\n- label\n\n### Fixed\n\n- y\n", "summary", [4]),
        ("S.\n\n### Fixed\n\n- e\n\n  ```\n  a b c d\n  ```\n", "entry", [5]),
        ("S.\n\n<details>\nfour words in here\n</details>\n", "summary", [7]),
        ("S.\n\n### Fixed\n\n| a | b |\n|---|---|\n| c | d |\n", "entry", [4]),
    ],
    ids=[
        "entry", "needs-attention", "group-lead", "sub-bullets",
        "summary-leaves-the-label-out", "paragraph-after-sub-bullets",
        "unlabelled-list-is-summary", "code-block", "html-block", "table-is-one-block",
    ],
)
def test_the_caps_count_each_part_of_a_section(section, kind, words):
    """Each shape a section can take is counted against one cap: nothing a
    reader reads escapes them, and a part is counted once."""
    assert [_words(text) for part, text in _parts(section) if part == kind] == words


#: One case for each way the notes step reads a line: what Markdown joins,
#: and what it keeps on a line of its own.
SECTIONS = {
    "paragraph": "A paragraph wrapped\nacross three lines, as the\nchangelog wraps it.\n",
    "heading-after-paragraph": "Text that\nwraps.\n### Fixed\n#\nA bare `#` is a heading too.\n",
    "list": (
        "- **A lead** ([#1](https://example.org/1)). The text wraps, and the\n"
        "  command exited\n  0.\n"
        "  - A nested item that\n    wraps too.\n"
        "- An item that names\n  #139 at the start of a line.\n"
        "- Lazy\ncontinuation.\n"
    ),
    "numbered": "1. A numbered item\n   that wraps.\n2. The next one.\n\nIn a paragraph\n2. is no list.\n",
    "number-after-item": "- An item\n2. starts a numbered list\n",
    "item-paragraph": "- An item\n\n  with a second paragraph\n  that wraps.\n2. And a list.\n",
    "hard-breaks": "Breaks here\\\nand here  \nbut a path ends C:\\\\\nand wraps.\n",
    "rules": "Text\n\n---\n\n* * *\nafter\na rule.\n\n- - -\n\n_ _ _\n",
    "setext": "A title\nthat wraps\n==\n\nAnother\n--\n",
    "quote-table-links": (
        "> A quote.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n"
        "See [a] and\n[b].\n\n[a]: https://example.org/a\n[b]: https://example.org/b\n"
    ),
    "fences": (
        "```bash\nadata view a.h5ad\n~~~\nadata ls a.h5ad\n```\n\n"
        "~~~\nkept\n```\nas is\n~~~\nA paragraph after\na fence.\n"
    ),
}


@pytest.mark.parametrize("section", SECTIONS.values(), ids=SECTIONS.keys())
def test_the_release_notes_keep_the_lines_markdown_keeps(tmp_path, section):
    """F197: the notes must join only what Markdown joins. A heading, a
    rule, a list item, a numbered item that starts a list, a quote, a table
    row, a link definition, a fence's lines and a hard break keep their own
    lines. A wrapped line that only looks like a list item (`0.`, or a
    number other than 1 inside a paragraph) or a heading (`#139`) joins the
    line before it. Each case runs on every awk CI runs the suite on."""
    section = "\n" + section
    _, notes = _notes(tmp_path, f"# Changelog\n\n## 0.17.5\n{section}\n## 0.17.4\n", "0.17.5")
    assert _rendered_on_github(notes) == _rendered_on_the_site(section + "\n")


def test_the_oracle_sees_ragged_notes():
    """F197: the section as it was published, wrapped lines and all, does
    not render on GitHub as on the site; the check above would catch notes
    that kept them."""
    section = SECTIONS["paragraph"]
    assert "<br />" in _rendered_on_github(section)
    assert _rendered_on_github(section) != _rendered_on_the_site(section)


def test_the_image_is_pushed_only_from_publish():
    """F143: quay-on-tag.yml ran on every tag by itself until 0.17.4."""
    assert set(_load("quay-on-tag.yml")["on"]) == {"workflow_call"}
    image = _load("publish.yml")["jobs"]["image"]
    assert image["uses"] == "./.github/workflows/quay-on-tag.yml"
    assert "inherit" not in str(image.get("secrets")), "pass Quay's secrets by name"


def test_every_job_that_publishes_runs_in_an_environment():
    """F193: the publishing environment was not restricted. Every job that
    can publish now runs in an environment, which is where the repository's
    settings restrict it (release tags only, and for PyPI the maintainer's
    approval): PyPI's token comes only to a job in `pypi` or `testpypi`, and
    Quay's secrets only to a job in `quay`."""
    jobs = {
        (name, job_name): job
        for name in _workflows()
        for job_name, job in _load(name)["jobs"].items()
    }
    assert jobs["publish.yml", "publish-pypi"]["environment"] == "pypi"
    assert jobs["publish.yml", "publish-testpypi"]["environment"] == "testpypi"
    assert jobs["quay-on-tag.yml", "docker"]["environment"] == "quay"
    for (name, job_name), job in jobs.items():
        if "uses" in job:
            continue  # its called workflow's jobs are checked here
        oidc = (job.get("permissions") or {}).get("id-token") == "write"
        if oidc and job.get("environment") not in {"pypi", "testpypi"}:
            # F238: Codecov takes an OIDC token too. A job that holds one
            # outside the publishing environments runs in no run that
            # publish.yml starts (a tag pushed, or a dispatch from a tag or
            # a branch), and runs Codecov's action and no script.
            assert name != "publish.yml", job_name
            for event, ref in [("push", TAG), ("workflow_dispatch", TAG),
                               ("workflow_dispatch", "refs/heads/main"),
                               ("workflow_dispatch", "refs/heads/release/0.17.5")]:
                assert _run(_load(name), event, ref)[job_name] == "skipped", (
                    f"{name}: {job_name} runs inside publish.yml ({event} {ref})"
                )
            steps = job["steps"]
            assert not any("run" in step for step in steps), f"{name}: {job_name}"
            assert {step["uses"].split("@")[0] for step in steps} <= {
                "actions/checkout", "actions/download-artifact", "codecov/codecov-action",
            }, f"{name}: {job_name}"
        if "secrets.QUAY_" in str(job):
            assert job.get("environment") == "quay", f"{name}: {job_name}"


def _stand_in(tmp_path, name, body):
    """A `name` on PATH, ahead of the real one, that runs this shell body."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / name).write_text("#!/bin/sh\n" + body)
    (bin_dir / name).chmod(0o755)
    return f"{bin_dir}{os.pathsep}{os.environ['PATH']}"


def _stand_in_git(tmp_path, tags, *, fails=False):
    """A `git` on PATH that answers `ls-remote --tags` with these tags."""
    listing = "".join(f"{'0' * 40}\trefs/tags/{tag}\n" for tag in tags)
    body = "exit 128\n" if fails else f"cat <<'EOF'\n{listing}EOF\n"
    return _stand_in(tmp_path, "git", body)


#: quay.io's :latest and GitHub's Latest are decided by the same test, each
#: in the job that acts on it.
LATEST_STEPS = [("quay-on-tag.yml", "docker"), ("publish.yml", "github-release")]

LATEST_CASES = pytest.mark.parametrize(
    "version, tags, latest",
    [
        ("0.17.5", ["0.9.0", "0.17.4", "0.17.5"], "true"),
        ("0.17.10", ["0.17.9", "0.17.10"], "true"),
        ("0.16.3", ["0.16.3", "0.17.5"], "false"),
        ("1.0.0rc1", ["0.17.5", "1.0.0rc1"], "false"),
        ("1.0.0-beta", ["0.17.5", "1.0.0-beta"], "false"),
    ],
    ids=["newest", "by-number", "backport", "rc", "hyphenated-pre-release"],
)


@LATEST_CASES
def test_latest_moves_only_to_the_newest_final_release(tmp_path, version, tags, latest):
    """F143: up to 0.17.4 :latest moved for any tag without a hyphen, so
    1.0.0rc1, or a 0.16.x backport tagged after 0.17.0, would have taken it.
    Runs the step's own script against a stand-in for `git ls-remote`."""
    steps = _load("quay-on-tag.yml")["jobs"]["docker"]["steps"]
    meta = next(s for s in steps if s.get("id") == "meta")
    assert "enable=${{ steps.latest.outputs.latest == 'true' }}" in meta["with"]["tags"]

    output = tmp_path / "output"
    done = _bash(
        _script("quay-on-tag.yml", "docker", "latest"), tmp_path,
        PATH=_stand_in_git(tmp_path, tags), VERSION=version,
        GITHUB_OUTPUT=str(output),
    )
    assert done.returncode == 0, done.stderr
    assert output.read_text() == f"latest={latest}\n"


@LATEST_CASES
def test_a_release_is_marked_latest_only_when_it_is_the_newest(
    tmp_path, version, tags, latest
):
    """F198: `gh release create` marks a new release Latest unless told
    otherwise, so a 0.16.x backport tagged after 0.17.0 would have become
    GitHub's Latest release while quay.io's :latest stayed on 0.17. The
    release now asks for Latest exactly when :latest would move: the same
    test, run against a stand-in for `git ls-remote`, and what the release
    step then asks of a stand-in `gh`."""
    assert _script("publish.yml", "github-release", "latest") == _script(
        "quay-on-tag.yml", "docker", "latest"
    ), "the two decisions must be the same test"

    output = tmp_path / "output"
    done = _bash(
        _script("publish.yml", "github-release", "latest"), tmp_path,
        PATH=_stand_in_git(tmp_path, tags), VERSION=version,
        GITHUB_OUTPUT=str(output),
    )
    assert done.returncode == 0, done.stderr
    assert output.read_text() == f"latest={latest}\n"

    # No release yet, so the step creates one, with what the step above put out.
    calls = tmp_path / "calls"
    gh = 'echo "$*" >> "$CALLS"\n[ "$1 $2" = "release view" ] && exit 1\nexit 0\n'
    done = _bash(
        _script("publish.yml", "github-release", "create"), tmp_path,
        PATH=_stand_in(tmp_path, "gh", gh), CALLS=str(calls),
        TAG=version, LATEST=output.read_text().strip().split("=")[1],
    )
    assert done.returncode == 0, done.stderr
    create = calls.read_text().splitlines()[-1]
    assert create == (
        f"release create {version} --verify-tag --title {version} "
        f"--notes-file notes.md --latest={latest}"
    )
    step = next(
        s for s in _load("publish.yml")["jobs"]["github-release"]["steps"]
        if s.get("id") == "create"
    )
    assert step["env"]["LATEST"] == "${{ steps.latest.outputs.latest }}"


@pytest.mark.parametrize("workflow, job", LATEST_STEPS, ids=["image", "release"])
def test_a_failed_tag_lookup_fails_the_job(tmp_path, workflow, job):
    """F143: GitHub runs a `run:` script as `bash -e`, without pipefail, so a
    failed `git ls-remote` read as "no release is newer" and the job went on
    to push with :latest left behind. The release's step is the same test,
    and fails the same way."""
    output = tmp_path / "output"
    done = _bash(
        _script(workflow, job, "latest"), tmp_path,
        PATH=_stand_in_git(tmp_path, [], fails=True), VERSION="0.17.5",
        GITHUB_OUTPUT=str(output),
    )
    assert done.returncode != 0
    assert not output.exists() or "latest=" not in output.read_text()


def test_the_image_pushed_is_the_image_that_was_checked():
    """F143: the image is built once, run by the smoke script, and that image
    is pushed. A second build after the check could differ from what ran.
    F242: the one build now makes both platforms and pushes them to the
    job's own registry only; Quay gets a copy of that index, named by the
    digest the smoke script ran, and the job checks that Quay holds it."""
    job = _load("quay-on-tag.yml")["jobs"]["docker"]
    steps = job["steps"]
    builds = [s for s in steps if s.get("uses", "").startswith("docker/build-push-action@")]
    assert len(builds) == 1 and builds[0]["with"]["tags"] == "${{ env.CANDIDATE }}"
    assert job["env"]["CANDIDATE"].startswith("localhost:5000/")
    names = [s.get("name", "") for s in steps]
    smoke = next(i for i, s in enumerate(steps) if "smoke-image.sh" in s.get("run", ""))
    push = next(i for i, s in enumerate(steps) if "imagetools create" in s.get("run", ""))
    assert steps.index(builds[0]) < smoke < push, names
    assert not any("docker push" in s.get("run", "") for s in steps), "nothing else is pushed"
    for step in (steps[smoke], steps[push]):
        assert step["env"]["DIGEST"] == f"${{{{ steps.{builds[0]['id']}.outputs.digest }}}}"
        assert '"$CANDIDATE@$DIGEST"' in step["run"] or 'image="$CANDIDATE@$DIGEST"' in step["run"]
    assert '"$pushed" != "$DIGEST"' in steps[push]["run"], "Quay is asked what it holds"


def test_every_pull_request_and_release_builds_and_runs_the_image():
    """F138, F143: the Dockerfile was built only when a tag was pushed, so a
    broken image was found after PyPI had the release. tests.yml builds it
    and runs the same smoke script, and publish.yml's `test` runs tests.yml.
    """
    tests = _load("tests.yml")
    for event, ref in [("pull_request", "refs/pull/1/merge"), ("push", TAG)]:
        results = _run(tests, event, ref)
        assert results["image"] == "success", event
    steps = tests["jobs"]["image"]["steps"]
    assert any("smoke-image.sh" in s.get("run", "") for s in steps)
    # PyPI needs build, which needs test: the run of tests.yml holding this job.
    publish = _load("publish.yml")["jobs"]
    assert "build" in publish["publish-pypi"]["needs"]
    assert "test" in publish["build"]["needs"]


def test_the_lint_runs_on_pull_requests_and_not_inside_a_release():
    """zizmor's online audits ask GitHub at run time, so on a tag a new
    advisory or an API outage would stop a release of unchanged code."""
    tests = _load("tests.yml")
    assert _run(tests, "pull_request", "refs/pull/1/merge")["workflows"] == "success"
    assert _run(tests, "push", "refs/heads/main")["workflows"] == "success"
    assert _run(tests, "push", TAG)["workflows"] == "skipped"


@pytest.mark.parametrize(
    "ref, publish, measured, pushes",
    [
        # What publish.yml dispatches once a release is out.
        (TAG, True, "true", True),
        (TAG, True, "", False),
        (TAG, False, "true", False),
        ("refs/heads/main", True, "true", True),
        ("refs/heads/main", False, "true", False),
    ],
    ids=[
        "release", "release-not-measured", "dispatch-from-tag",
        "dispatch-from-branch-publish", "dispatch-from-branch",
    ],
)
def test_benchmark_results_are_pushed_only_when_measured_and_asked_for(
    ref, publish, measured, pushes
):
    """F084, F085: the job that can push runs only after a measurement, and
    a dispatch from a tag that did not ask to publish no longer overwrites
    that release's results with another tier."""
    results = _run(
        _load("benchmark.yml"), "workflow_dispatch", ref, {"publish": publish},
        outputs={"benchmark": {"measured": measured}},
    )
    assert (results["publish"] == "success") == pushes


#: `python3 -m benchmarks.report RESULTS --out FILE` writes the summary, and
#: `... --docs DIR --publish` the page and the run's raw numbers.
REPORT = """\
case "$4" in
  --out) echo "summary" > "$5" ;;
  --docs)
    mkdir -p "$5/reference" "$5/benchmarks"
    cat "$3" > "$5/reference/benchmarks.md"
    cp "$3" "$5/benchmarks/0.17.5.json" ;;
esac
"""


def test_benchmark_results_go_to_a_branch_for_a_pull_request(tmp_path):
    """F195: up to 0.17.10 the benchmark committed its results to main
    itself, unreviewed, with `[skip ci]`; the ruleset planned for main
    refuses such a push, and a pull request from a `[skip ci]` commit gets
    no checks. The step now pushes a branch off main, which a re-run
    replaces, and links the pull request to open. git is the oracle for
    what reached the remote."""
    origin = tmp_path / "origin.git"
    seed = tmp_path / "seed"
    seed.mkdir()
    _git(seed, "init", "-q", "-b", "main")
    _git(seed, "commit", "-q", "--allow-empty", "-m", "main")
    _git(tmp_path, "clone", "-q", "--bare", str(seed), str(origin))
    main = _git(origin, "rev-parse", "refs/heads/main")

    for run, numbers in enumerate(["first run\n", "re-run\n"]):
        checkout = tmp_path / f"checkout{run}"
        _git(tmp_path, "clone", "-q", "--branch", "main", str(origin), str(checkout))
        results = tmp_path / "runner" / "results" / "results.json"
        results.parent.mkdir(parents=True, exist_ok=True)
        results.write_text(numbers)
        summary = tmp_path / f"summary{run}.md"
        done = _bash(
            _script("benchmark.yml", "publish", "push"), checkout,
            PATH=_stand_in(tmp_path, "python3", REPORT),
            REF_NAME="0.17.5", RUNNER_TEMP=str(tmp_path / "runner"),
            GITHUB_SERVER_URL="https://github.com",
            GITHUB_REPOSITORY="cellgeni/adata-cli",
            GITHUB_STEP_SUMMARY=str(summary), **GIT,
        )
        assert done.returncode == 0, done.stdout + done.stderr

        assert _git(origin, "rev-parse", "refs/heads/main") == main, "main moved"
        branch = "refs/heads/benchmark/0.17.5"
        assert _git(origin, "rev-parse", f"{branch}^") == main
        assert _git(origin, "show", f"{branch}:docs/benchmarks/0.17.5.json") == numbers.strip()
        assert _git(origin, "log", "-1", "--format=%s", branch) == "Benchmark results for 0.17.5"
        link = "https://github.com/cellgeni/adata-cli/compare/main...benchmark/0.17.5?expand=1"
        assert link in summary.read_text() and link in done.stdout


def test_one_release_runs_at_a_time_and_none_is_cancelled():
    """F196: two tags pushed together ran two releases at once, which raced
    to move quay.io's :latest and GitHub's Latest. publish.yml now has one
    concurrency group for every run, whatever its ref, and never cancels a
    run in progress: one stopped after PyPI has the version would leave it
    with no image or release page."""
    concurrency = _load("publish.yml")["concurrency"]
    assert "${{" not in concurrency["group"], "one group for every tag"
    assert concurrency["cancel-in-progress"] is False


@pytest.mark.parametrize("name", _workflows())
def test_every_job_has_a_timeout(name):
    """F196: publish.yml's jobs had no timeout, so a hung step could hold a
    release run, and the tokens it was given, for GitHub's default of six
    hours. A job that calls a workflow takes no timeout of its own; the
    called workflow's jobs are checked here too."""
    for job_name, job in _load(name)["jobs"].items():
        if "uses" not in job:
            assert 0 < job.get("timeout-minutes", 0) <= 90, f"{name}: {job_name}"


LEVELS = {"none": 0, "read": 1, "write": 2}


def test_a_called_workflow_asks_for_no_more_than_its_caller_grants():
    """F142: a called workflow's jobs get no more than the calling job
    grants, and one that asks for more fails the whole run as it starts:
    on a tag, no release at all."""
    for name in _workflows():
        workflow = _load(name)
        for job_name, job in workflow["jobs"].items():
            uses = job.get("uses", "")
            if not uses.startswith("./"):
                continue
            granted = job.get("permissions", workflow.get("permissions"))
            assert isinstance(granted, dict), f"{name}: {job_name} grants nothing explicit"
            called = _load(Path(uses).name)
            for inner_name, inner in called["jobs"].items():
                asked = inner.get("permissions", called.get("permissions")) or {}
                for scope, level in asked.items():
                    assert LEVELS[level] <= LEVELS[granted.get(scope, "none")], (
                        f"{name}: {job_name} grants {scope}: "
                        f"{granted.get(scope, 'none')}, but {Path(uses).name}: "
                        f"{inner_name} asks for {level}"
                    )


@pytest.mark.parametrize("name", _workflows())
def test_every_job_says_what_its_token_may_do(name):
    """F142: the repository's default token can write, so a job that names
    no permissions gets write access to everything. publish.yml named none
    up to 0.17.4."""
    workflow = _load(name)
    for job_name, job in workflow["jobs"].items():
        assert "permissions" in job or "permissions" in workflow, f"{name}: {job_name}"


INSTALLS = re.compile(
    r"(^|[\s;&|(])(uv|uvx|pip3?|pipx|conda|mamba|npm|npx|cargo|gem|apt|apt-get|curl|wget)\s"
)


@pytest.mark.parametrize("name", _workflows())
def test_a_job_that_can_push_installs_nothing(name):
    """F084: up to 0.17.4 the benchmark job held contents: write while it
    installed the newest anndata and scanpy from PyPI and ran them."""
    workflow = _load(name)
    default = workflow.get("permissions") or {}
    for job_name, job in workflow["jobs"].items():
        permissions = job.get("permissions", default)
        if not isinstance(permissions, dict) or permissions.get("contents") != "write":
            continue
        for step in job.get("steps", []):
            uses = step.get("uses", "")
            assert not uses.startswith(("astral-sh/setup-uv", "actions/setup-python")), (
                f"{name}: {job_name} sets up an installer"
            )
            assert not INSTALLS.search(step.get("run", "")), (
                f"{name}: {job_name} installs in {step.get('name')!r}"
            )


#: Contexts whose values someone other than the workflow's author chooses:
#: a tag or branch name, an input, the event's payload, another job's output.
UNTRUSTED = re.compile(
    r"\$\{\{[^}]*\b(github\.(ref|ref_name|head_ref|event)|inputs\.|needs\.|steps\.)"
)


@pytest.mark.parametrize("name", _workflows())
def test_no_shell_script_interpolates_an_untrusted_value(name):
    """F141: `${{ }}` is pasted into the script before the shell sees it, so
    a tag named `$(...)` ran as code. benchmark.yml did this with the tag up
    to 0.17.4; pass such values through `env:` instead."""
    for job_name, job in _load(name)["jobs"].items():
        for step in job.get("steps", []):
            found = UNTRUSTED.search(step.get("run", ""))
            assert not found, f"{name}: {job_name}: {found and found[0]}"


USES = re.compile(r"^\s*-?\s*uses:\s*(\S+)(.*)$", re.M)


@pytest.mark.parametrize("name", _workflows())
def test_every_action_is_pinned_to_a_commit(name):
    """F141: a tag such as `v4` can be moved to other code by whoever
    controls the action, and ran in jobs that hold secrets or publish."""
    for action, rest in USES.findall((WORKFLOWS / name).read_text()):
        if action.startswith("./"):
            continue
        ref = action.rpartition("@")[2]
        assert re.fullmatch(r"[0-9a-f]{40}", ref), f"{name}: {action}"
        assert re.match(r"\s+# v\d", rest), f"{name}: {action} has no version comment"


def test_each_python_leg_runs_its_own_python():
    """F144: uv takes its interpreter from .python-version (3.12) before the
    one on PATH, so up to 0.17.4 the py3.13 leg ran the suite on 3.12.
    UV_PYTHON outranks the file, and the leg checks what it got before
    testing."""
    job = _load("tests.yml")["jobs"]["tests"]
    assert job["env"]["UV_PYTHON"] == "${{ matrix.python-version }}"
    pinned = (ROOT / ".python-version").read_text().strip()
    assert any(v != pinned for v in job["strategy"]["matrix"]["python-version"])
    checks = [s for s in job["steps"] if "$UV_PYTHON" in s.get("run", "")]
    assert checks and job["steps"].index(checks[0]) < next(
        i for i, s in enumerate(job["steps"]) if "pytest" in s.get("run", "")
    )


def test_the_image_is_built_from_pinned_inputs_and_runs_unprivileged():
    """F138: up to 0.17.4 the base was a floating tag, duckdb was unzipped
    into /usr/local/bin unchecked, and the image ran as root."""
    dockerfile = (ROOT / "Dockerfile").read_text()
    instructions = re.findall(r"^([A-Z]+)\s+(.*)$", dockerfile, re.M)

    base = [arg for op, arg in instructions if op == "FROM"]
    assert base and all(re.search(r"@sha256:[0-9a-f]{64}$", b) for b in base)

    download = dockerfile.index("duckdb_cli-linux")
    assert dockerfile.index("sha256sum -c", download) < dockerfile.index("unzip", download)
    for arch in ("AMD64", "AARCH64"):
        assert re.search(rf"^ARG DUCKDB_SHA256_{arch}=[0-9a-f]{{64}}$", dockerfile, re.M)

    users = [arg for op, arg in instructions if op == "USER"]
    assert users and users[-1].split(":")[0] not in {"0", "root"}
    last_run = max(i for i, (op, _) in enumerate(instructions) if op == "RUN")
    assert instructions.index(("USER", users[-1])) > last_run, (
        "a RUN after USER would fail for want of root"
    )


def test_every_workflow_installs_the_same_uv():
    """F141: setup-uv installed whatever uv was newest when a job ran, so a
    release could build and publish with a uv no pull request had run."""
    versions = set()
    for name in _workflows():
        for job in _load(name)["jobs"].values():
            for step in job.get("steps", []):
                if step.get("uses", "").startswith("astral-sh/setup-uv@"):
                    versions.add(str((step.get("with") or {}).get("version")))
    assert len(versions) == 1, versions
    assert re.fullmatch(r"\d+\.\d+\.\d+", versions.pop())


def test_dependabot_watches_everything_this_repository_pins():
    """F194: nothing proposed updates to what the repository pins. The
    actions are pinned by commit, so without Dependabot they never moved,
    not even for an advisory, and neither did the lock or the image's base.
    Each ecosystem is checked against the files Dependabot reads for it."""
    config = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text())
    assert config["version"] == 2
    updates = {update["package-ecosystem"]: update for update in config["updates"]}
    assert set(updates) == {"github-actions", "uv", "docker"}
    assert all(update["directory"] == "/" for update in updates.values())
    for update in updates.values():
        assert update["schedule"]["interval"] in {"daily", "weekly", "monthly"}
        assert update["cooldown"]["default-days"] >= 7

    # github-actions reads .github/workflows, where every action is pinned
    # by commit with its version in a comment, which Dependabot keeps.
    assert _workflows()
    # uv reads uv.lock, and moves only it: pyproject.toml's lower bounds
    # are the floors that CI tests, and move by hand.
    assert (ROOT / "uv.lock").is_file()
    assert updates["uv"]["versioning-strategy"] == "lockfile-only"
    # docker reads the Dockerfile, and moves a digest only with the tag that
    # names its version.
    base = re.findall(r"^FROM\s+(\S+)", (ROOT / "Dockerfile").read_text(), re.M)
    assert base and all(re.fullmatch(r"[^@\s]+:[^@\s]+@sha256:[0-9a-f]{64}", b) for b in base)


def test_a_vulnerability_has_a_private_way_to_be_reported():
    """F194: there was no SECURITY.md, so whoever found a file that made
    adata run its code had no private way to say so, and the obvious public
    one. It points to GitHub's private vulnerability reporting for this
    repository, the one pyproject.toml names."""
    policy = (ROOT / "SECURITY.md").read_text()
    repository = re.search(
        r'^Repository = "(.+)"$', (ROOT / "pyproject.toml").read_text(), re.M
    )[1]
    assert f"{repository}/security/advisories/new" in policy
    assert f"{repository}/issues" not in policy


# ---------------------------------------------------------------------------
# Every test runs somewhere, and a silent failure fails (B12, #146)

SCRIPTS = ROOT / ".github" / "scripts"
PR = "refs/pull/1/merge"
#: A pull request from a branch of this repository, as GitHub's event has it.
SAME_REPO = {"pull_request": {"head": {"repo": {"fork": False}}}}


def _script_module(name):
    """A script in .github/scripts, imported as the job runs it."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _names(job):
    """The names GitHub shows for a job, one per leg of its matrix."""
    name = job["name"]
    if "${{ matrix.python-version }}" not in name:
        return [name]
    return [
        name.replace("${{ matrix.python-version }}", version)
        for version in job["strategy"]["matrix"]["python-version"]
    ]


def _runs(job):
    return "\n".join(step.get("run", "") for step in job.get("steps", []))


def _pytest_files(job):
    """The test files a job's pytest commands name."""
    return set(re.findall(r"\b(tests/test_\w+\.py)\b", _runs(job)))


def _check_ran_args(job):
    """The arguments of a job's check_ran.py command, as the shell splits them."""
    import shlex

    commands = [step["run"] for step in job["steps"] if "check_ran.py" in step.get("run", "")]
    assert commands, f"{job['name']} does not check what ran with check_ran.py"
    args = shlex.split(commands[0].replace("\\\n", " "))
    return args[args.index(".github/scripts/check_ran.py") + 1:]


def _option(args, name):
    return [args[i + 1] for i, arg in enumerate(args) if arg == name]


def test_no_action_runs_on_a_retired_node():
    """F232: every Node-based action was pinned to a node20 major, which
    GitHub is retiring, and nothing would have said so before the runners
    dropped node20 and every job, the release's included, failed to start.
    The version comment cannot tell which runtime a commit runs on, so the
    `workflow lint` job reads each pinned action's action.yml from GitHub,
    following composite actions into the actions they use. Here its
    verdicts are checked against action.yml files as checkout v4.2.2 (node20),
    codecov v7.1.1 (composite, using github-script on node24) and the
    publish-unit-test-result action (docker) ship them."""
    runtimes = _script_module("check_action_runtimes")

    # It reads every action the workflows pin, no more and no fewer.
    pinned = {
        action
        for name in _workflows()
        for action, _ in USES.findall((WORKFLOWS / name).read_text())
        if not action.startswith("./")
    }
    assert {
        spec for name in _workflows()
        for spec in runtimes.actions_in((WORKFLOWS / name).read_text())
    } == pinned

    files = {
        ("actions/checkout", "", "v4"): "runs:\n  using: node20\n  main: dist/index.js\n",
        ("actions/checkout", "", "v7"): "runs:\n  using: 'node24'\n  main: dist/index.js\n",
        ("codecov/codecov-action", "", "v7"): (
            "runs:\n  using: \"composite\"\n  steps:\n"
            "    - uses: actions/github-script@v8 # v8.0.0\n"
            "    - uses: ./local/generated\n"
            "    - uses: docker://alpine:3\n"
        ),
        ("codecov/codecov-action", "", "v4"): (
            "runs:\n  using: composite\n  steps:\n    - uses: actions/github-script@v6\n"
        ),
        ("actions/github-script", "", "v8"): "runs:\n  using: node24\n",
        ("actions/github-script", "", "v6"): "runs:\n  using: node16\n",
        ("enricomi/publish", "composite", "v2"): "runs:\n  using: 'docker'\n  image: x\n",
        ("some/action", "", "v1"): "runs:\n  using: node26\n",
    }

    def fetch(repo, path, ref):
        return files.get((repo, path, ref))

    def verdict(*specs):
        return runtimes.check(specs, fetch)[1]

    assert verdict(
        "actions/checkout@v7", "codecov/codecov-action@v7",
        "enricomi/publish/composite@v2", "some/action@v1",
    ) == []
    assert "node20" in " ".join(verdict("actions/checkout@v4"))
    # A retired runtime two levels down, named after what brought it in.
    (problem,) = verdict("codecov/codecov-action@v4")
    assert "actions/github-script@v6" in problem and "node16" in problem
    assert "codecov/codecov-action@v4" in problem
    assert verdict("missing/action@v1"), "an action.yml it cannot read must fail it"
    assert runtimes.check(
        ["enricomi/publish/composite@v2"], lambda *a: "runs:\n  using: node\n"
    )[1], "a runtime it does not know must fail it"

    # The lint job runs it, with a token for GitHub's API, on every pull
    # request and push to main.
    tests = _load("tests.yml")
    steps = [
        s for s in tests["jobs"]["workflows"]["steps"]
        if "check_action_runtimes.py" in s.get("run", "")
    ]
    assert steps, "the lint job reads no action's runtime"
    assert steps[0]["env"]["GH_TOKEN"] == "${{ github.token }}"
    for event, ref in (("pull_request", PR), ("push", "refs/heads/main")):
        assert _run(tests, event, ref)["workflows"] == "success"


def test_the_suite_runs_on_python_3_14_and_every_python_classified():
    """F233: CI ran Python 3.12 and 3.13 only, while the pickle reader
    overrides the opcodes of pure-Python `pickle._Unpickler` and reads its
    private stacks, which 3.14 could change with no job to notice. The unit
    suite and the cost guards each have a 3.14 leg, and a leg for every
    Python the classifiers name."""
    pyproject = (ROOT / "pyproject.toml").read_text()
    classified = set(re.findall(r"Programming Language :: Python :: (3\.\d+)\"", pyproject))
    assert classified, "no Python version classifiers"
    jobs = _load("tests.yml")["jobs"]
    for job_name, marker in (("tests", "not integration and not perf"),
                             ("perf", "perf and not integration")):
        legs = set(jobs[job_name]["strategy"]["matrix"]["python-version"])
        assert "3.14" in legs, job_name
        assert classified <= legs, (job_name, classified - legs)
        assert f'-m "{marker}"' in _runs(jobs[job_name]), job_name
        assert jobs[job_name]["env"]["UV_PYTHON"] == "${{ matrix.python-version }}"


def _case_insensitive_files():
    """The test files with tests that skip unless the filesystem folds case."""
    return {
        f"tests/{path.name}" for path in (ROOT / "tests").glob("test_*.py")
        if re.search(r"^def _case_insensitive\(", path.read_text(), re.M)
    }


def test_the_case_insensitive_tests_run_on_macos():
    """F236: F082's tests, of an output that is its input in another case,
    skip unless the filesystem folds case. CI ran on Ubuntu alone, so they
    had never run in CI, though macOS, where F082 deleted the input, is a
    platform the docs name. A job runs them on macOS, on every pull request,
    and fails if any case skips, or if F082's two tests did not pass."""
    import ast

    jobs = _load("tests.yml")["jobs"]
    macos = [
        (name, job) for name, job in jobs.items()
        if str(job.get("runs-on", "")).startswith("macos-")
    ]
    assert len(macos) == 1, "one job on macOS"
    name, job = macos[0]
    assert _run(_load("tests.yml"), "pull_request", PR, payload=SAME_REPO)[name] == "success"
    assert "tests/test_write_safety.py" in _pytest_files(job)
    assert _case_insensitive_files() <= _pytest_files(job)

    args = _check_ran_args(job)
    assert not _option(args, "--skip-allowed"), "no case may skip on macOS"
    # Every case the job runs, by pytest's count.
    assert int(_option(args, "--at-least")[0]) >= 300
    required = _option(args, "--must-pass")
    tree = ast.parse((ROOT / "tests" / "test_write_safety.py").read_text())
    case_tests = {
        node.name for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
        and "_case_insensitive(" in ast.unparse(node)
        and "pytest.skip" in ast.unparse(node)
    }
    assert set(required) == case_tests == {
        "test_a_case_only_alias_of_the_input_is_refused",
        "test_split_will_not_write_a_group_over_its_input_in_another_case",
    }
    check = next(s for s in job["steps"] if "check_ran.py" in s.get("run", ""))
    assert check.get("if") == "always()", "it reports even when pytest failed"


def _pytest_junit(tmp_path, body):
    """JUnit XML from a real pytest run of a test file holding `body`."""
    test_file = tmp_path / "test_shape.py"
    test_file.write_text(body)
    results = tmp_path / "results.xml"
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "-c", os.devnull, "--rootdir", str(tmp_path), str(test_file),
         f"--junitxml={results}"],
        cwd=tmp_path, env=_environ(), capture_output=True, text=True,
    )
    assert results.is_file()
    return results


def _check_ran(results, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPTS / "check_ran.py"), str(results), *args],
        env=_environ(), capture_output=True, text=True,
    )


ORACLE_FAILS_TO_IMPORT = """\
import pytest

def test_read_by_scanpy():
    pytest.importorskip("no_such_oracle_installed")

@pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
def test_read_by_anndata(fmt):
    pass
"""


def test_every_case_of_the_reader_and_compatibility_jobs_must_run(tmp_path):
    """F239: the external-readers job passed once 8 of its 28 cases had run,
    while a case whose oracle would not import skipped through
    `importorskip`: scanpy or PyTables broken by a release would have left
    most of the job skipped and green. Both integration jobs now check
    pytest's results with check_ran.py: no external-reader case may skip,
    and of the compatibility cases only those anndata 0.7 cannot run. The
    checker's verdicts are checked against what pytest itself writes."""
    results = _pytest_junit(tmp_path, ORACLE_FAILS_TO_IMPORT)
    done = _check_ran(results, "--at-least", "2")
    assert done.returncode == 1
    assert "could not import 'no_such_oracle_installed'" in done.stdout
    assert "2 cases ran: 2 passed, 0 failed, 1 skipped" in done.stdout
    # Allowed by name, the skip passes; too few cases, or one named that
    # did not pass, fails.
    assert _check_ran(results, "--skip-allowed", "could not import .*").returncode == 0
    assert _check_ran(results, "--skip-allowed", "could not import .*",
                      "--at-least", "3").returncode == 1
    assert _check_ran(results, "--skip-allowed", "could not import .*",
                      "--must-pass", "test_read_by_anndata").returncode == 0
    assert _check_ran(results, "--skip-allowed", "could not import .*",
                      "--must-pass", "test_read_by_scanpy").returncode == 1

    jobs = _load("tests.yml")["jobs"]
    readers = _check_ran_args(jobs["external-readers"])
    assert not _option(readers, "--skip-allowed"), "no reader case may skip"
    allowed = _option(_check_ran_args(jobs["compatibility"]), "--skip-allowed")
    assert allowed == [
        r"anndata 0\.7 cannot read the current encoding",
        "this release did not write a nullable column",
    ]
    # Each allowed reason is one the tests give, word for word.
    source = (ROOT / "tests" / "test_anndata_versions.py").read_text()
    assert 'pytest.skip(f"anndata {release.label} cannot read the current encoding")' in source
    assert 'pytest.skip("this release did not write a nullable column")' in source
    from tests.reference_stores import RELEASES

    assert [r.label for r in RELEASES if not r.reads_back] == ["0.7"]


def _integration_counts():
    """Integration cases by file, as pytest collects them."""
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-qqq", "-p", "no:cacheprovider",
         "-m", "integration", "tests/"],
        cwd=ROOT, env=_environ(), capture_output=True, text=True,
    )
    counts = dict(
        (path, int(count))
        for path, count in re.findall(r"^(tests/test_\w+\.py): (\d+)$", done.stdout, re.M)
    )
    assert counts, done.stdout + done.stderr
    return counts


def test_every_integration_test_runs_in_a_job():
    """F241: test_loom.py's check of the looms the audit fixes write and the
    whole of test_concat_versions.py are `integration` tests, which the unit
    jobs leave out, and neither integration job named their files, so no job
    ran them. Every file pytest finds integration tests in is now named by a
    job that selects them, on every pull request, and its floor is no more
    than the cases the job selects."""
    counts = _integration_counts()
    tests = _load("tests.yml")
    results = _run(tests, "pull_request", PR, payload=SAME_REPO)
    selecting = {
        name: job for name, job in tests["jobs"].items()
        if re.search(r'pytest\b[^\n]*-m (integration|"integration")\b', _runs(job))
        or re.search(r'pytest\b(?:[^\n]*\\\n)*[^\n]*-m integration\b', _runs(job))
    }
    for path in counts:
        owners = [name for name, job in selecting.items() if path in _pytest_files(job)]
        assert owners, f"{path} has integration tests that no job runs"
        assert all(results[name] == "success" for name in owners), owners
    for name, job in selecting.items():
        selected = sum(counts.get(path, 0) for path in _pytest_files(job))
        assert 0 < int(_option(_check_ran_args(job), "--at-least")[0]) <= selected, name


def test_the_job_names_say_what_the_jobs_run():
    """F237: `anndata 0.8-0.13 compatibility` checked 0.7.8 too, and
    `10x h5 against scanpy and PyTables` every converter against its own
    reader. Branch rules will require these names, so they say what the jobs
    run before that: the compatibility job's spans the releases
    tests/reference_stores.py pins. Every name GitHub shows for a job in
    tests.yml is in docs/reference/testing.md's table of CI jobs, and every
    name there is a job's."""
    from tests.reference_stores import RELEASES

    jobs = _load("tests.yml")["jobs"]
    oldest = RELEASES[0].spec.split("==")[1]
    newest = RELEASES[-1].label
    assert f"anndata {oldest}-{newest} compatibility" == jobs["compatibility"]["name"]
    assert "10x" not in jobs["external-readers"]["name"]

    shown = {name for job in jobs.values() for name in _names(job)}
    text = (ROOT / "docs" / "reference" / "testing.md").read_text()
    table = text.split("CI (`.github/workflows/tests.yml`) runs these jobs", 1)[1]
    rows = re.findall(r"^\| (`[^|]*`) \|", table.split("\n\n", 2)[1], re.M)
    documented = {name for row in rows for name in re.findall(r"`([^`]+)`", row)}
    assert documented == shown, (documented - shown, shown - documented)


def test_coverage_reaches_codecov_or_the_run_fails():
    """F238: every leg uploaded coverage with no token, which Codecov refuses
    for this repository ("Token required"), and `fail_ci_if_error: false`
    hid it on every run, so coverage history and any badge were stale. One
    job uploads now, signed in with the run's OIDC token, and an upload that
    fails fails the run. It alone asks for the token, and it runs where
    GitHub gives one: on main and on this repository's own pull requests,
    not on Dependabot's or a fork's, nor in any run publish.yml starts."""
    import fnmatch

    tests = _load("tests.yml")
    jobs = tests["jobs"]
    job = jobs["coverage"]
    assert job["permissions"]["id-token"] == "write"
    assert all(
        (other.get("permissions") or {}).get("id-token") is None
        for name, other in jobs.items() if name != "coverage"
    )
    uploads = [
        (name, step) for name, other in jobs.items() for step in other.get("steps", [])
        if step.get("uses", "").startswith("codecov/codecov-action@")
    ]
    assert [name for name, _ in uploads] == ["coverage"]
    options = uploads[0][1]["with"]
    assert options["use_oidc"] is True and options["fail_ci_if_error"] is True
    assert "token" not in options
    # The CLI the action downloads is pinned, as everything else a job runs.
    assert re.fullmatch(r"v\d+\.\d+\.\d+", str(options["version"]))
    for name in _workflows():
        for other in _load(name)["jobs"].values():
            for step in other.get("steps", []):
                assert (step.get("with") or {}).get("fail_ci_if_error") is not False, name

    # It uploads what every leg of the unit suite saved.
    assert job["needs"] == ["tests"]
    download = next(s for s in job["steps"] if "download-artifact" in s.get("uses", ""))
    saved = next(
        s["with"]["name"] for s in jobs["tests"]["steps"]
        if "upload-artifact" in s.get("uses", "")
    )
    for version in jobs["tests"]["strategy"]["matrix"]["python-version"]:
        artifact = saved.replace("${{ matrix.python-version }}", version)
        assert fnmatch.fnmatch(artifact, download["with"]["pattern"]), artifact
    assert options["directory"] == download["with"]["path"]

    fork = {"pull_request": {"head": {"repo": {"fork": True}}}}
    for event, ref, actor, payload, runs in [
        ("push", "refs/heads/main", "maintainer", None, True),
        ("pull_request", PR, "maintainer", SAME_REPO, True),
        ("pull_request", PR, "dependabot[bot]", SAME_REPO, False),
        ("pull_request", PR, "someone", fork, False),
        # Inside publish.yml: a tag pushed, or a dispatch from any ref.
        ("push", TAG, "maintainer", None, False),
        ("workflow_dispatch", TAG, "maintainer", None, False),
        ("workflow_dispatch", "refs/heads/release/0.17.5", "maintainer", None, False),
    ]:
        result = _run(tests, event, ref, actor=actor, payload=payload)["coverage"]
        assert (result == "success") == runs, (event, actor, payload)


def test_the_floors_job_holds_what_it_does_not_test_still(tmp_path):
    """F240: the floors job held only the direct dependencies at their floors
    and resolved everything else afresh, at the newest version on the day,
    so a release of a package this project does not name could turn it red
    with no change here. Every package uv.lock pins is now held at the
    lock's version, and one the lock lacks at the newest as of when uv.lock
    last changed. git is the oracle for that time: here, a history in which
    uv.lock changed, then other files did, then a branch was merged."""
    job = _load("tests.yml")["jobs"]["floors"]
    assert "locked" in {step.get("id") for step in job["steps"]}, (
        "the floors job does not read when uv.lock last changed"
    )
    script = _script("tests.yml", "floors", "locked")

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")

    def commit(date, **files):
        for name, text in files.items():
            (repo / name).write_text(text)
            _git(repo, "add", name)
        env = {**_environ(), **GIT, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
        subprocess.run(["git", "commit", "-q", "-m", date], cwd=repo, env=env, check=True)

    commit("2026-11-02T09:00:00+01:00", **{"uv.lock": "one"})
    commit("2026-11-20T12:00:00+00:00", **{"uv.lock": "two"})
    commit("2026-12-01T12:00:00+00:00", **{"README.md": "later"})
    _git(repo, "switch", "-q", "-c", "topic")
    commit("2026-12-05T12:00:00+00:00", **{"src.py": "x"})
    _git(repo, "switch", "-q", "main")
    env = {**_environ(), **GIT, "GIT_COMMITTER_DATE": "2026-12-09T12:00:00+00:00",
           "GIT_AUTHOR_DATE": "2026-12-09T12:00:00+00:00"}
    subprocess.run(["git", "merge", "-q", "--no-ff", "-m", "merge", "topic"],
                   cwd=repo, env=env, check=True)

    output = tmp_path / "output"
    done = _bash(script, repo, GITHUB_OUTPUT=str(output))
    assert done.returncode == 0, done.stdout + done.stderr
    assert output.read_text() == "at=2026-11-20T12:00:00Z\n"

    # A checkout without uv.lock's history stops the job.
    shallow = tmp_path / "empty"
    shallow.mkdir()
    _git(shallow, "init", "-q")
    assert _bash(script, shallow, GITHUB_OUTPUT=str(output)).returncode != 0

    # The install pins what uv.lock pins, but the direct dependencies, and
    # resolves the rest as of that time.
    install = next(s for s in job["steps"] if "pip compile" in s.get("run", ""))
    command = install["run"].replace("\\\n", " ")
    assert install["env"]["LOCKED_AT"] == "${{ steps.locked.outputs.at }}"
    assert "uv export --frozen --all-extras" in command
    assert "floor_pins.py locked.txt > constraints.txt" in command
    for flag in ("--resolution lowest-direct", "--constraint constraints.txt",
                 '--exclude-newer "$LOCKED_AT"'):
        assert flag in command, flag
    assert "check_floors.py --locked locked.txt" in command
    checkout = next(s for s in job["steps"] if "actions/checkout" in s.get("uses", ""))
    assert checkout["with"]["fetch-depth"] == 0, "uv.lock's history"

    # floor_pins.py keeps a line of `uv export` for every package but the
    # direct dependencies, markers and all, against the real pyproject.toml.
    pins = _script_module("floor_pins")
    import tomllib

    direct = pins.direct_dependencies(tomllib.loads((ROOT / "pyproject.toml").read_text()))
    assert {"numpy", "h5py", "anndata", "pandas", "pytest", "typer"} <= direct
    exported = [
        "anndata==0.13.4",
        "    # via pyadata-cli",
        "colorama==0.4.6 ; sys_platform == 'win32'",
        "Markdown_It.Py==4.0.0",
        "numpy==2.5.5 ; python_full_version >= '3.12'",
        "-e .",
        "",
    ]
    assert pins.pins(exported, direct) == [
        "colorama==0.4.6 ; sys_platform == 'win32'",
        "Markdown_It.Py==4.0.0",
    ]

    # check_floors.py --locked then finds each pin held, judging a line by
    # its marker: uv.lock forks by Python version, so a package may be
    # pinned once below 3.14 and again from it, and only the line for this
    # interpreter applies.
    floors = _script_module("check_floors")
    locked = [
        "pydantic-core==2.46.5 ; python_full_version < '3.14'",
        "pydantic-core==2.47.0 ; python_full_version >= '3.14'",
        "colorama==0.4.6 ; sys_platform == 'win32'",
        "numpy==2.5.5",
        "donfig==0.8.1.post1",
        "    # via zarr",
    ]
    installed = {"pydantic-core": "2.46.5", "numpy": "2.3.5", "donfig": "0.8.1.post1"}
    linux_312 = {"python_full_version": "3.12.4", "sys_platform": "linux"}
    assert floors.held_to_the_lock(locked, installed, {"numpy"}, linux_312) == (2, [])
    held, wrong = floors.held_to_the_lock(
        locked, installed, {"numpy"}, {**linux_312, "python_full_version": "3.14.0"}
    )
    assert (held, wrong) == (1, ["pydantic-core: installed 2.46.5, uv.lock 2.47.0"])
    assert floors.held_to_the_lock(
        locked, {**installed, "donfig": "0.8.2"}, {"numpy"}, linux_312
    )[1] == ["donfig: installed 0.8.2, uv.lock 0.8.1.post1"]
