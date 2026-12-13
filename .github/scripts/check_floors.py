"""Check that each direct dependency is installed at its floor.

The floors job in tests.yml resolves pyproject.toml with
`--resolution lowest-direct`. A floor the resolver stepped over without a
word (a release that was never published, or one that conflicts with
another requirement) would leave the job testing a version pyproject does
not name, so this compares what is installed with what is declared, and
imports each one.

    python .github/scripts/check_floors.py [--locked LOCKED] [EXTRA ...]

checks the dependencies and the named extras; with no extras, all of them.
With `--locked`, the `uv export` that floor_pins.py read, it also checks
that every other package the lock pins is installed at the lock's version:
that the job held them still, as it means to.
"""

import importlib
import sys
import tomllib
from importlib.metadata import distributions, packages_distributions, version
from typing import Dict, Iterable, List, Optional, Set, Tuple

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version


def held_to_the_lock(
    locked: Iterable[str],
    installed: Dict[str, str],
    direct: Set[str],
    environment: Optional[Dict[str, str]] = None,
) -> Tuple[int, List[str]]:
    """(how many packages are at the lock's version, those that are not),
    from the lines of a `uv export`: each package it pins here, but the
    direct dependencies, against what is installed.

    A line whose marker does not hold for this interpreter and platform
    (`environment`, by default this one's) is another's: uv.lock forks by
    Python version, and may pin a package at one version below 3.14 and
    another from it. A package that is not installed is one only another
    platform, or only the lock's newer releases, need.
    """
    held, wrong = 0, []
    for line in locked:
        text = line.strip()
        if not text or text.startswith(("#", "-")):
            continue
        req = Requirement(text)
        if req.marker is not None and not req.marker.evaluate(environment):
            continue
        pinned = [s.version for s in req.specifier if s.operator == "=="]
        name = canonicalize_name(req.name)
        if len(pinned) != 1 or name in direct or name not in installed:
            continue
        if Version(installed[name]) != Version(pinned[0]):
            wrong.append(f"{name}: installed {installed[name]}, uv.lock {pinned[0]}")
        else:
            held += 1
    return held, wrong


def main(args: List[str]) -> None:
    with open("pyproject.toml", "rb") as f:
        project = tomllib.load(f)["project"]
    locked_file = None
    if "--locked" in args:
        at = args.index("--locked")
        locked_file = args[at + 1]
        del args[at:at + 2]
    extras = args or list(project["optional-dependencies"])
    lines = list(project["dependencies"])
    for extra in extras:
        lines += project["optional-dependencies"][extra]

    floors: Dict[str, Version] = {}
    wrong = []
    for line in lines:
        req = Requirement(line)
        found = [Version(s.version) for s in req.specifier if s.operator == ">="]
        if len(found) != 1:
            wrong.append(f"{line}: no single >= floor")
            continue
        name = canonicalize_name(req.name)
        # A package in two lists (pandas in pickle and dev) resolves to the
        # higher of its floors.
        floors[name] = max(found[0], floors.get(name, found[0]))

    # Each distribution's own module, which is named after it or is the only
    # one it installs (Pillow's PIL). pyarrow's list also holds directories
    # of its source tree, which do not import.
    modules: Dict[str, List[str]] = {}
    for module, dists in packages_distributions().items():
        for dist in dists:
            modules.setdefault(canonicalize_name(dist), []).append(module)

    for name, floor in sorted(floors.items()):
        installed = version(name)
        if Version(installed) != floor:
            wrong.append(f"{name}: installed {installed}, floor {floor}")
            continue
        # The tests importorskip anndata, pandas, scipy and others, so a
        # floor that installs but does not import would skip them and pass.
        candidates = modules.get(name, [])
        own = name.replace("-", "_")
        module = own if own in candidates else (candidates + [None])[0]
        if module is None or (len(candidates) > 1 and module != own):
            wrong.append(f"{name}: cannot tell its module from {candidates}")
            continue
        try:
            importlib.import_module(module)
        except Exception as e:
            wrong.append(f"{name} {installed}: import {module} fails: {e!r}")
            continue
        print(f"{name} {installed}")

    if locked_file:
        installed = {
            canonicalize_name(d.metadata["Name"]): d.version for d in distributions()
        }
        with open(locked_file, encoding="utf-8") as f:
            held, off = held_to_the_lock(f, installed, set(floors))
        wrong += off
        print(f"{held} other packages at uv.lock's versions")

    if wrong:
        sys.exit(
            "not installed as pyproject.toml's floors and uv.lock say:\n  "
            + "\n  ".join(wrong)
        )


if __name__ == "__main__":
    main(sys.argv[1:])
