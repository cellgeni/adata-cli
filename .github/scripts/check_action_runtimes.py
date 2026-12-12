"""Check that no action the workflows use runs on a retired Node.js.

GitHub runs a JavaScript action on the Node.js its `action.yml` names
(`runs: using: node20`) and retires old versions: once a runtime is gone, a
job using such an action no longer starts, publish.yml's included. Up to
0.17.11 every Node-based action here was on node20, which GitHub is
retiring (F232). A version comment cannot say which runtime a commit uses,
so this reads it:

    python .github/scripts/check_action_runtimes.py [WORKFLOWS_DIR]

finds every action the workflows use, reads its `action.yml` at the commit
they pin through GitHub's API (with GH_TOKEN when it is set), and follows
a composite action into the actions it uses in turn. It fails if one runs
on Node.js older than OLDEST_NODE, names a runtime it does not know, or
cannot be read. It needs PyYAML and the network, so the `workflow lint`
job runs it, not the unit suite.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import yaml

#: The oldest Node.js GitHub still runs actions on. node20 is being retired;
#: move this up when GitHub announces the next.
OLDEST_NODE = 24

USES = re.compile(r"^\s*-?\s*uses:\s*['\"]?([^\s'\"#]+)", re.M)

#: (owner/repo, path inside it, ref) -> the action.yml's text, or None.
Fetch = Callable[[str, str, str], Optional[str]]


def actions_in(text: str) -> List[str]:
    """The remote actions a workflow or composite action names, as written.

    `./...` is in the repository itself, or for a composite action in the
    workspace it runs in, and `docker://...` is an image, not an action.
    """
    return [u for u in USES.findall(text) if not u.startswith(("./", "docker://"))]


def split(spec: str) -> Tuple[str, str, str]:
    """`owner/repo/path@ref` as (owner/repo, path, ref)."""
    name, _, ref = spec.partition("@")
    owner, repo, *path = name.split("/")
    return f"{owner}/{repo}", "/".join(path), ref


def runtime(action_yml: str) -> str:
    return str((yaml.safe_load(action_yml) or {}).get("runs", {}).get("using", "")).strip()


def check(specs: Iterable[str], fetch: Fetch) -> Tuple[List[str], List[str]]:
    """(one line per action read, the problems found), following composite
    actions into what they use."""
    lines: List[str] = []
    found: List[str] = []
    seen: Dict[str, str] = {}
    queue = [(spec, None) for spec in specs]
    while queue:
        spec, parent = queue.pop(0)
        if spec in seen:
            continue
        repo, path, ref = split(spec)
        text = fetch(repo, path, ref)
        via = f" (used by {parent})" if parent else ""
        if text is None:
            seen[spec] = "unreadable"
            found.append(f"{spec}{via}: no action.yml or action.yaml at {ref}")
            continue
        using = runtime(text)
        seen[spec] = using
        lines.append(f"{spec}{via}: {using or '(none)'}")
        node = re.fullmatch(r"node(\d+)", using)
        if node:
            if int(node[1]) < OLDEST_NODE:
                found.append(
                    f"{spec}{via} runs on {using}, which GitHub retires: "
                    f"move it to a version on node{OLDEST_NODE} or later"
                )
        elif using == "composite":
            queue += [(inner, spec) for inner in actions_in(text)]
        elif using != "docker":
            found.append(f"{spec}{via}: runtime {using!r} is not one this check knows")
    return lines, found


def fetch_from_github(repo: str, path: str, ref: str) -> Optional[str]:
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    for name in ("action.yml", "action.yaml"):
        where = f"{path}/{name}" if path else name
        request = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/contents/{where}?ref={ref}",
            headers={
                "Accept": "application/vnd.github.raw+json",
                "X-GitHub-Api-Version": "2022-11-28",
                **({"Authorization": f"Bearer {token}"} if token else {}),
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            if error.code == 404:
                continue
            raise
        # The raw media type returns the file itself; were the API to send
        # its JSON wrapper instead, the content is base64 inside it.
        if body.lstrip().startswith("{") and '"content"' in body:
            import base64

            body = base64.b64decode(json.loads(body)["content"]).decode("utf-8")
        return body
    return None


def main(argv: Optional[List[str]] = None, fetch: Fetch = fetch_from_github) -> int:
    args = sys.argv[1:] if argv is None else argv
    folder = Path(args[0] if args else ".github/workflows")
    specs = sorted({
        spec
        for path in sorted(folder.glob("*.y*ml"))
        for spec in actions_in(path.read_text(encoding="utf-8"))
    })
    lines, found = check(specs, fetch)
    for line in lines:
        print(line)
    for problem in found:
        print(f"::error::{problem}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
