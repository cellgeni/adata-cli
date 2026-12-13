"""Write the constraints that hold the floors job's other packages still.

The floors job resolves pyproject.toml with `--resolution lowest-direct`, so
that each direct dependency is at its floor. Everything else used to be
resolved afresh, at the newest version on the day, so a release of any
package the project does not name could turn the job red with no change
here (F240). This prints, from `uv export` of uv.lock, a constraint for
every locked package that is not a direct dependency:

    uv export --frozen --all-extras --no-hashes --no-emit-project -o locked.txt
    python3 .github/scripts/floor_pins.py locked.txt > constraints.txt

so those packages are at the versions the other jobs test, and move when
uv.lock does, in a pull request. The standard library alone: it runs
before anything is installed.
"""

from __future__ import annotations

import re
import sys
import tomllib
from typing import Iterable, List, Set

NAME = re.compile(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)")


def canonical(name: str) -> str:
    """A distribution's name as PEP 503 compares it."""
    return re.sub(r"[-_.]+", "-", name).lower()


def direct_dependencies(pyproject: dict) -> Set[str]:
    """The names pyproject.toml requires, in its dependencies or any extra."""
    project = pyproject["project"]
    lines = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        lines += extra
    return {canonical(NAME.match(line)[1]) for line in lines}


def pins(locked: Iterable[str], direct: Set[str]) -> List[str]:
    """The lines of a `uv export` that pin a package not in `direct`."""
    kept = []
    for line in locked:
        text = line.strip()
        if not text or text.startswith(("#", "-")):
            continue
        match = NAME.match(text)
        if match and "==" in text and canonical(match[1]) not in direct:
            kept.append(text)
    return kept


def main(argv: List[str]) -> int:
    if len(argv) != 1:
        sys.exit("usage: floor_pins.py LOCKED_REQUIREMENTS")
    with open("pyproject.toml", "rb") as f:
        direct = direct_dependencies(tomllib.load(f))
    with open(argv[0], encoding="utf-8") as f:
        kept = pins(f, direct)
    if not kept:
        sys.exit(f"{argv[0]} pins nothing beyond the direct dependencies")
    print("\n".join(kept))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
