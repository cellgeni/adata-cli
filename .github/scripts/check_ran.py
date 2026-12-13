"""Check that the cases a job exists for ran, from pytest's JUnit XML.

A job whose tests skip passes as surely as one whose tests pass. The
integration jobs once passed with most of their cases skipped (an oracle
that failed to import skips, through `importorskip`), and the macOS job
exists for tests that skip everywhere else. So a job names what it needs:

    python3 .github/scripts/check_ran.py RESULTS.xml \
        [--at-least N] [--skip-allowed REGEX ...] [--must-pass NAME ...]

and this fails, listing why, when

* fewer than N cases ran (a marker or a path that selects too little);
* a case skipped for a reason no `--skip-allowed` pattern matches in full
  (none is allowed by default);
* no case named NAME passed (a parametrised case `NAME[...]` counts).

It reads the file pytest wrote and nothing else, with the standard library
alone, so it runs before or without the project's environment.
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Case:
    name: str
    outcome: str  # "passed", "skipped", "failed"
    reason: str = ""


def read_cases(path: str) -> List[Case]:
    """Every testcase in a JUnit file, as pytest writes it."""
    root = ET.parse(path).getroot()
    cases = []
    for case in root.iter("testcase"):
        skipped = case.find("skipped")
        if case.find("failure") is not None or case.find("error") is not None:
            outcome, reason = "failed", ""
        elif skipped is not None:
            outcome, reason = "skipped", skipped.get("message", "")
        else:
            outcome, reason = "passed", ""
        cases.append(Case(case.get("name", ""), outcome, reason))
    return cases


def problems(
    cases: List[Case],
    *,
    at_least: int = 1,
    skip_allowed: Optional[List[str]] = None,
    must_pass: Optional[List[str]] = None,
) -> List[str]:
    """Why these cases are not what the job needs; empty when they are."""
    found = []
    ran = [c for c in cases if c.outcome != "skipped"]
    if len(ran) < at_least:
        found.append(f"{len(ran)} cases ran, fewer than the {at_least} this job expects")

    allowed = [re.compile(pattern) for pattern in skip_allowed or []]
    # pytest's message for `pytest.skip("x")` is "x"; an importorskip's is
    # "could not import 'scanpy': ...", which no pattern should allow.
    unexpected = Counter(
        c.reason for c in cases
        if c.outcome == "skipped" and not any(p.fullmatch(c.reason) for p in allowed)
    )
    for reason, count in sorted(unexpected.items()):
        found.append(f"{count} skipped: {reason or '(no reason given)'}")

    for name in must_pass or []:
        if not any(
            c.outcome == "passed" and (c.name == name or c.name.startswith(name + "["))
            for c in cases
        ):
            found.append(f"no case named {name} passed")
    return found


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", help="the JUnit XML pytest wrote (--junitxml)")
    parser.add_argument("--at-least", type=int, default=1, metavar="N")
    parser.add_argument("--skip-allowed", action="append", default=[], metavar="REGEX")
    parser.add_argument("--must-pass", action="append", default=[], metavar="NAME")
    args = parser.parse_args(argv)

    cases = read_cases(args.results)
    counts = Counter(c.outcome for c in cases)
    print(
        f"{len(cases) - counts['skipped']} cases ran: {counts['passed']} passed, "
        f"{counts['failed']} failed, {counts['skipped']} skipped"
    )
    for reason, count in sorted(Counter(
        c.reason for c in cases if c.outcome == "skipped"
    ).items()):
        print(f"  {count} skipped: {reason}")

    found = problems(
        cases, at_least=args.at_least, skip_allowed=args.skip_allowed,
        must_pass=args.must_pass,
    )
    for problem in found:
        print(f"::error::{problem}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
