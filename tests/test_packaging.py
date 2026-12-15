"""What the package and its image claim, checked against what is built.

The wheel and sdist are the ones `uv build` makes of this checkout, read
as pip and PyPI read them, rather than pyproject.toml. The build runs
offline with an empty cache, so only the running uv's own build backend
can make them: one fetched from PyPI would be outside the lock.

The image is built and run for each platform in the `container image`
job, which also runs tests/test_image.py against it. Here its Dockerfile,
.dockerignore and the two workflows that build it are read as Docker and
GitHub read them.
"""

from __future__ import annotations

import email.parser
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
#: GitHub sets this in every job; there a skip would hide a check.
IN_CI = os.environ.get("GITHUB_ACTIONS") == "true"


def _load(name):
    workflow = yaml.safe_load((WORKFLOWS / name).read_text())
    # YAML 1.1 reads the bare key `on` as True.
    if True in workflow:
        workflow["on"] = workflow.pop(True)
    return workflow


def _backend() -> Requirement:
    (requirement,) = PYPROJECT["build-system"]["requires"]
    backend = Requirement(requirement)
    assert backend.name == "uv-build" or backend.name == "uv_build"
    assert PYPROJECT["build-system"]["build-backend"] == "uv_build"
    return backend


def _workflow_uvs() -> set:
    """The uv every workflow's setup-uv installs."""
    found = set()
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for job in _load(path.name)["jobs"].values():
            for step in job.get("steps", []):
                if step.get("uses", "").startswith("astral-sh/setup-uv@"):
                    found.add(str(step["with"]["version"]))
    return found


def _image_uv() -> str:
    """The uv in the image's base, which runs `uv sync` there."""
    (base,) = re.findall(r"^FROM\s+(\S+)", (ROOT / "Dockerfile").read_text(), re.M)
    found = re.fullmatch(r"ghcr\.io/astral-sh/uv:(\d+\.\d+\.\d+)-\S+@sha256:[0-9a-f]{64}", base)
    assert found, f"{base} names no uv version: say here which uv the image runs"
    return found[1]


@dataclass
class Built:
    uv: str
    wheel_files: list
    sdist_files: list
    wheel_metadata: email.message.Message
    sdist_metadata: email.message.Message


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Built:
    uv = os.environ.get("UV") or shutil.which("uv")
    if uv is None:
        if IN_CI:
            pytest.fail("no uv on PATH")
        pytest.skip("no uv on PATH to build with")
    version = subprocess.run(
        [uv, "--version"], capture_output=True, text=True, check=True
    ).stdout.split()[1]
    if IN_CI:
        assert version in _workflow_uvs(), f"CI runs uv {version}, not the workflows' uv"
    elif Version(version) not in _backend().specifier:
        pytest.skip(f"uv {version} is outside {_backend()}; CI's uv builds it")

    # Offline, with an empty cache: only the running uv's own backend can
    # build it, and a backend fetched from PyPI would be outside the lock.
    # With the Python running these tests: uv otherwise looks for the one
    # .python-version names, which a leg on another Python may not have, and
    # offline it cannot fetch it.
    out = tmp_path_factory.mktemp("dist")
    done = subprocess.run(
        [uv, "build", "--offline", "--no-cache", "--python", sys.executable,
         "--out-dir", str(out), str(ROOT)],
        capture_output=True, text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr

    (wheel,) = out.glob("*.whl")
    (sdist,) = out.glob("*.tar.gz")
    parse = email.parser.Parser().parsestr
    with zipfile.ZipFile(wheel) as archive:
        wheel_files = archive.namelist()
        (meta,) = [n for n in wheel_files if n.endswith(".dist-info/METADATA")]
        wheel_metadata = parse(archive.read(meta).decode())
    with tarfile.open(sdist) as archive:
        sdist_files = archive.getnames()
        (info,) = [n for n in sdist_files if n.count("/") == 1 and n.endswith("/PKG-INFO")]
        sdist_metadata = parse(archive.extractfile(info).read().decode())
    return Built(version, wheel_files, sdist_files, wheel_metadata, sdist_metadata)


def test_the_package_claims_no_type_hints(built):
    """F246: the wheel shipped py.typed and claimed "Typing :: Typed", so a
    type checker trusted hints that nothing checks: mypy finds 212 errors
    in src/adata. The package is a command, not a library API, so both
    went (decided on 2026-12-04), from the wheel, the sdist and the
    package the suite runs."""
    assert not [n for n in built.wheel_files if n.endswith("py.typed")]
    assert not [n for n in built.sdist_files if n.endswith("py.typed")]
    for metadata in (built.wheel_metadata, built.sdist_metadata):
        assert not [c for c in metadata.get_all("Classifier") if c.startswith("Typing ::")]

    import importlib.resources

    assert not importlib.resources.files("adata").joinpath("py.typed").is_file()


def _ci_pythons() -> set:
    """The Pythons the unit suite's legs run on."""
    matrix = _load("tests.yml")["jobs"]["tests"]["strategy"]["matrix"]
    versions = {str(v) for v in matrix.get("python-version", [])}
    versions |= {str(i["python-version"]) for i in matrix.get("include", []) if "python-version" in i}
    return versions


#: The system a runner label names, as a classifier names it.
RUNNER_SYSTEMS = {
    "ubuntu": "Operating System :: POSIX :: Linux",
    "macos": "Operating System :: MacOS",
    "windows": "Operating System :: Microsoft :: Windows",
}


def _ci_systems() -> set:
    """The systems tests.yml's jobs run on, from its runner labels."""
    labels = re.findall(r"\b(ubuntu|macos|windows)-(?:latest|\d)", (WORKFLOWS / "tests.yml").read_text())
    return {RUNNER_SYSTEMS[label] for label in labels}


def test_the_classifiers_claim_the_systems_and_pythons_that_are_tested(built):
    """F244: the classifiers said "OS Independent", but staging's locks,
    signals and renames are POSIX, their Windows branches are untested,
    and no job runs on Windows. They now name Linux and macOS, both POSIX,
    and every system a job in tests.yml runs on is among them; and exactly
    the Pythons the unit suite's legs run, so a new leg's Python joins."""
    for metadata in (built.wheel_metadata, built.sdist_metadata):
        classifiers = metadata.get_all("Classifier")
        systems = {c for c in classifiers if c.startswith("Operating System ::")}
        assert systems == {"Operating System :: POSIX :: Linux", "Operating System :: MacOS"}
        tested = _ci_systems()
        assert "Operating System :: POSIX :: Linux" in tested
        assert tested <= systems, "every system CI runs on is claimed"
        pythons = {
            c.rpartition(" :: ")[2] for c in classifiers
            if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", c)
        }
        assert pythons == _ci_pythons(), "the classifiers name the Pythons tests.yml runs"


def test_every_uv_that_builds_the_package_uses_its_own_backend():
    """F245: the build backend was pinned to uv_build 0.8.x while CI ran uv
    0.13.1 and the image uv 0.9.30, so every build, the release's included,
    fetched an old backend from PyPI, outside the lock. The range now holds
    each uv that builds the package: the one every workflow installs, and
    the one in the image's base. (The `built` fixture shows it: it builds
    offline with an empty cache, which only the running uv's own backend
    can, and in CI that uv is the workflows'.)"""
    specifier = _backend().specifier
    workflows = _workflow_uvs()
    assert workflows and all(Version(v) in specifier for v in workflows), (workflows, specifier)
    assert Version(_image_uv()) in specifier, (_image_uv(), specifier)


def test_the_image_runs_the_python_that_python_version_names():
    """The image's `uv sync` takes its interpreter from .python-version, so
    a base whose Python differed from the file's would have uv fetch a
    second interpreter into the image at build time, one the base's digest
    does not pin. Local work and the benchmarks run the file's Python too,
    so it is one the unit suite runs on."""
    (base,) = re.findall(r"^FROM\s+(\S+)", (ROOT / "Dockerfile").read_text(), re.M)
    found = re.fullmatch(
        r"ghcr\.io/astral-sh/uv:\d+\.\d+\.\d+-python(\d+\.\d+)-\S+@sha256:[0-9a-f]{64}", base
    )
    assert found, f"{base} names no Python: say here which Python the image runs"
    pinned = (ROOT / ".python-version").read_text().strip()
    assert found[1] == pinned, (base, pinned)
    assert pinned in _ci_pythons(), (pinned, _ci_pythons())


DEBIAN_PACKAGE = re.compile(r"[a-z0-9][a-z0-9.+-]*")
#: Debian's version syntax: [epoch:]upstream[-revision], no wildcard.
DEBIAN_VERSION = re.compile(r"(\d+:)?[0-9][A-Za-z0-9.+~:-]*")


def _run_commands(dockerfile) -> list:
    """Each RUN instruction's commands, a command as its words: comment
    lines dropped and continued lines joined, as Docker reads the file,
    then split at `&&`, `;` and `|`, none of which the Dockerfile quotes."""
    kept = [line for line in dockerfile.splitlines() if not line.lstrip().startswith("#")]
    runs = []
    for instruction in "\n".join(kept).replace("\\\n", " ").splitlines():
        keyword, _, script = instruction.partition(" ")
        if keyword == "RUN":
            for separator in ("&&", ";", "|"):
                script = script.replace(separator, "\n")
            runs.append([command.split() for command in script.splitlines() if command.split()])
    return runs


@dataclass(frozen=True)
class Apt:
    subcommand: str | None
    arguments: tuple
    options: tuple


def _apt(words) -> Apt | None:
    """A command's words as apt reads them, if it is apt: options come
    anywhere, `-o` takes the next word as its value, the first other word
    is the subcommand and the rest are its arguments.

    Read a word at a time, as the image jobs' SBOM step reads them. A
    pattern for this is ambiguous, `-o` being an option alone as well as
    one with a value, and the one first used here backtracked exponentially
    on '-o -! ' repeated (CodeQL's py/redos)."""
    if words[:1] not in (["apt"], ["apt-get"]):
        return None
    options, plain, rest = [], [], iter(words[1:])
    for word in rest:
        if word == "-o":
            options.append(f"-o {next(rest, '')}")
        elif word.startswith("-"):
            options.append(word)
        else:
            plain.append(word)
    return Apt(plain[0] if plain else None, tuple(plain[1:]), tuple(options))


def _pinned(dockerfile) -> dict:
    """Each package an apt install names, to the version it pins ('' if none)."""
    return {
        name: version
        for run in _run_commands(dockerfile) for command in run
        if (apt := _apt(command)) and apt.subcommand == "install"
        for name, _, version in [package.partition("=") for package in apt.arguments]
    }


def test_the_image_installs_each_debian_package_at_a_pinned_version():
    """F242: the image's base is pinned by digest, but the packages apt
    added took whatever Debian served on the day, so a rebuilt release
    could differ from the one tested. Each now names its version, from a
    dated snapshot of Debian's archive and its security archive: pinned
    against the live archive, which keeps only a package's newest version,
    a release's image could not have been built again once Debian
    published a fix. The live sources are put back after the install."""
    dockerfile = (ROOT / "Dockerfile").read_text()
    runs = _run_commands(dockerfile)
    assert not [c for run in runs for c in run if {"apt", "apt-get"} & set(c[1:])], (
        "apt starts its command, where _apt reads it"
    )
    pinned = _pinned(dockerfile)
    assert pinned
    for name, version in pinned.items():
        assert DEBIAN_PACKAGE.fullmatch(name) and DEBIAN_VERSION.fullmatch(version), (name, version)

    (snapshot,) = re.findall(r"^ARG DEBIAN_SNAPSHOT=(\S+)$", dockerfile, re.M)
    assert re.fullmatch(r"\d{8}T\d{6}Z", snapshot), "a fixed moment, not a moving one"
    (run,) = [run for run in runs if any(_apt(command) for command in run)]
    script = " ".join(" ".join(command) for command in run)
    assert "https://snapshot.debian.org/archive/$archive/$DEBIAN_SNAPSHOT" in script
    assert "for archive in debian debian-security" in script and "bookworm-security" in script
    apt = {i: _apt(command) for i, command in enumerate(run) if _apt(command)}
    (update,) = [i for i, a in apt.items() if a.subcommand == "update"]
    installs = [i for i, a in apt.items() if a.subcommand == "install"]
    written = next(i for i, command in enumerate(run) if "/etc/apt/sources.list.d/snapshot.sources" in command)
    restored = run.index(["mv", "/etc/apt/debian.sources.live", "/etc/apt/sources.list.d/debian.sources"])
    assert written < update < min(installs) and max(installs) < restored
    # snapshot.debian.org is a server like any other: each fetch is retried.
    for i in (update, *installs):
        assert [o for o in apt[i].options if o.startswith("-o Acquire::Retries=")], run[i]


def test_the_build_context_is_only_what_uv_sync_needs():
    """F242: .dockerignore listed what to leave out, so the tests, docs and
    benchmarks went into the build context, and so would any new folder.
    It now leaves everything out but what `uv sync --locked` reads: the
    project's metadata and lock, the files pyproject.toml names, and src/.
    The `container image` job lists the context Docker sends and fails on
    anything else."""
    lines = [
        line.strip() for line in (ROOT / ".dockerignore").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert lines[0] == "*", "everything is left out first"
    admitted = {line[1:].rstrip("/") for line in lines if line.startswith("!")}
    project = PYPROJECT["project"]
    named = {project["readme"], *project["license-files"]}
    assert admitted == {"pyproject.toml", "uv.lock", ".python-version", "src"} | named
    assert all(not line.startswith("!") for line in lines[lines.index("!src/") + 1:]), (
        "what comes after src/ only leaves things out"
    )


#: The platforms each image job builds, and the job that builds them.
IMAGE_JOBS = [("tests.yml", "image"), ("quay-on-tag.yml", "docker")]
PLATFORMS = "linux/amd64,linux/arm64"
DIGEST_PINNED = re.compile(r"\S+@sha256:[0-9a-f]{64}")


def _uses(steps, action):
    return [s for s in steps if s.get("uses", "").startswith(f"{action}@")]


@pytest.mark.parametrize("workflow, job", IMAGE_JOBS, ids=["pull request", "release"])
def test_each_image_job_builds_every_platform_with_an_sbom_and_runs_each(workflow, job):
    """F242: the image was built for amd64 alone and carried no SBOM or
    provenance, and the job that checked it ran neither the arm64 image nor
    either extra. Both jobs now build linux/amd64 and linux/arm64 in one
    build, with an SBOM and provenance, into the job's own registry, and run
    the smoke script on each platform; the pull request's job also converts
    with each extra on each platform (tests/test_image.py). The images that
    do the work (QEMU, the registry, the SBOM's scanner) are pinned by
    digest, as the base is."""
    spec = _load(workflow)["jobs"][job]
    steps = spec["steps"]
    assert spec["env"]["PLATFORMS"] == PLATFORMS

    (build,) = _uses(steps, "docker/build-push-action")
    options = build["with"]
    assert options["platforms"] == "${{ env.PLATFORMS }}"
    assert options.get("push") is True and "load" not in options
    assert options["tags"] == "${{ env.CANDIDATE }}"
    assert spec["env"]["CANDIDATE"].startswith("localhost:5000/"), "pushed only to the job's registry"
    assert DIGEST_PINNED.fullmatch(options["sbom"].partition("generator=")[2])
    assert options["provenance"] == "mode=max"

    registry = spec["services"]["registry"]
    assert DIGEST_PINNED.fullmatch(registry["image"]) and registry["ports"] == ["5000:5000"]
    (qemu,) = _uses(steps, "docker/setup-qemu-action")
    assert DIGEST_PINNED.fullmatch(qemu["with"]["image"])
    assert qemu["with"]["platforms"] == "arm64"
    assert str(qemu["with"]["cache-image"]).lower() == "false", "no cache in a release job"
    (buildx,) = _uses(steps, "docker/setup-buildx-action")
    assert buildx["with"]["driver-opts"] == "network=host", "the builder reaches the registry"

    (smoke,) = [s for s in steps if "smoke-image.sh" in s.get("run", "")]
    assert steps.index(build) < steps.index(smoke)
    assert smoke["env"]["DIGEST"] == f"${{{{ steps.{build['id']}.outputs.digest }}}}"
    assert "for platform in ${PLATFORMS//,/ }" in smoke["run"]
    assert 'smoke-image.sh "$CANDIDATE@$DIGEST" "$VERSION" "$platform"' in smoke["run"]


def test_the_pull_requests_image_job_converts_with_each_extra_on_every_platform():
    """F242: the image job ran neither extra, on either platform. It runs
    tests/test_image.py, whose cases are each extra on each platform the
    image jobs build, the same cases wherever pytest collects them
    (test_release_pipeline.py collects them without the job's variables),
    and it checks with check_ran.py that every one of them ran: none may
    skip."""
    from tests import test_image

    assert sorted(test_image.PLATFORMS) == sorted(PLATFORMS.split(","))
    steps = _load("tests.yml")["jobs"]["image"]["steps"]
    (run,) = [s for s in steps if "tests/test_image.py" in s.get("run", "")]
    (check,) = [s for s in steps if "check_ran.py" in s.get("run", "")]
    assert steps.index(run) < steps.index(check) and check.get("if") == "always()"
    assert "--junitxml=image-results.xml" in run["run"]
    args = check["run"].split()
    assert args[args.index(".github/scripts/check_ran.py") + 1] == "image-results.xml"
    assert "--skip-allowed" not in args

    environ = {k: v for k, v in os.environ.items() if not k.startswith("ADATA_IMAGE")}
    collected = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-qqq", "-p", "no:cacheprovider",
         "-m", "integration", "tests/test_image.py"],
        cwd=ROOT, env=environ, capture_output=True, text=True,
    )
    (count,) = re.findall(r"^tests/test_image\.py: (\d+)$", collected.stdout, re.M)
    tests = [name for name in vars(test_image) if name.startswith("test_")]
    assert int(count) == len(tests) * len(test_image.PLATFORMS) == 4
    assert args[args.index("--at-least") + 1] == count


def _release_only(step) -> bool:
    """Quay's login and the copy to Quay: what only a release runs."""
    return "secrets." in str(step) or "imagetools create" in step.get("run", "")


def test_a_release_runs_the_pull_requests_image_steps_and_then_only_login_and_copy():
    """F242: every pull request runs, word for word, the steps that build
    and check the image a release pushes: both platforms, the SBOM and
    provenance, the job's own registry, and the smoke script on each
    platform. All a tag adds is Quay's login and one copy, by digest, of
    what ran, so a mistake anywhere else shows on a pull request."""
    pull_request = _load("tests.yml")["jobs"]["image"]
    release = _load("quay-on-tag.yml")["jobs"]["docker"]

    shared = [s for s in release["steps"] if not _release_only(s)]
    order = [pull_request["steps"].index(s) for s in shared if s in pull_request["steps"]]
    assert len(order) == len(shared), [s.get("name", s.get("uses")) for s in shared if s not in pull_request["steps"]]
    assert order == sorted(order), "in the same order"
    smoke = next(s for s in shared if "smoke-image.sh" in s.get("run", ""))
    assert shared[-1] is smoke, "a release runs nothing of its own before the smoke script"

    login, copy = release["steps"][len(shared):]
    assert [s for s in release["steps"] if _release_only(s)] == [login, copy]
    assert "imagetools create" in copy["run"] and '"$CANDIDATE@$DIGEST"' in copy["run"]
    (rehearsal,) = [s for s in pull_request["steps"] if "imagetools create --dry-run" in s.get("run", "")]
    assert rehearsal["env"] == copy["env"], "the pull request rehearses the release's copy"
    assert pull_request["steps"].index(smoke) < pull_request["steps"].index(rehearsal)
    # The release's test of what Quay holds, line for line, is a shared step
    # too, made of the job's own registry: every pull request tries it first.
    (hashing,) = [line.strip() for line in copy["run"].splitlines() if "sha256sum" in line]
    assert [s for s in shared if hashing in s.get("run", "")], hashing
    assert pull_request["services"] == release["services"]
    assert {k: v for k, v in release["env"].items() if k != "VERSION"} == pull_request["env"]
    assert release["env"]["VERSION"] == "${{ inputs.version }}"
    assert "environment" not in pull_request and release["environment"] == "quay"


def test_quays_secrets_reach_only_the_login_and_go_to_it_on_stdin():
    """F242: Quay's credentials go to `docker login` through the login
    step's environment and its stdin, never on a command line or to an
    action; the build before it gets no secret, token or build argument
    (provenance at mode=max records the build's arguments), and runs from a
    path, for which build-push-action passes no GitHub token."""
    release = _load("quay-on-tag.yml")["jobs"]["docker"]
    steps = release["steps"]
    holding = [s for s in steps if "secrets." in str(s)]
    assert len(holding) == 1
    (login,) = holding
    assert login["env"] == {
        "QUAY_USERNAME": "${{ secrets.QUAY_USERNAME }}",
        "QUAY_TOKEN": "${{ secrets.QUAY_TOKEN }}",
    }
    assert "--password-stdin" in login["run"] and "secrets." not in login["run"]
    assert '"$QUAY_TOKEN" |' in login["run"], "the token goes in on stdin"
    assert not _uses(steps, "docker/login-action")

    (build,) = _uses(steps, "docker/build-push-action")
    assert build["with"]["context"] == "."
    assert not {"secrets", "secret-files", "secret-envs", "build-args", "ssh", "github-token"} & set(build["with"])
    smoke = next(s for s in steps if "smoke-image.sh" in s.get("run", ""))
    assert steps.index(build) < steps.index(smoke) < steps.index(login)


def _stand_in_docker(tmp_path, machine):
    """A `docker` on PATH that logs each call and answers as an image would,
    with `uname -m` answering `machine`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls"
    (bin_dir / "docker").write_text(
        "#!/bin/sh\n"
        # One line a call, though an argument (python -c's code) spans lines.
        f"printf '%s\\n' \"$(echo \"$*\" | tr '\\n' ' ')\" >> \"{log}\"\n"
        'case "$*" in\n'
        f'  *"uname -m") echo {machine} ;;\n'
        '  *"adata --version") echo 9.9.9 ;;\n'
        '  *"id -u") echo 10001 ;;\n'
        "esac\n"
    )
    (bin_dir / "docker").chmod(0o755)
    return log, f"{bin_dir}{os.pathsep}{os.environ['PATH']}"


@pytest.mark.parametrize(
    "platform, machine, ok",
    [("linux/arm64", "aarch64", True), ("linux/amd64", "x86_64", True),
     ("linux/arm64", "x86_64", False), ("linux/s390x", "s390x", False)],
)
def test_the_smoke_script_runs_every_check_on_the_platform_it_names(tmp_path, platform, machine, ok):
    """F242: the smoke script ran whatever Docker picked, so the arm64 image
    was never run. Given a platform it now runs each check on that
    platform's image, after checking that the image runs as that machine,
    and loads each extra through adata's own code."""
    log, path = _stand_in_docker(tmp_path, machine)
    done = subprocess.run(
        ["bash", str(ROOT / ".github" / "scripts" / "smoke-image.sh"), "image@sha256:1", "9.9.9", platform],
        env={**os.environ, "PATH": path, "RUNNER_TEMP": str(tmp_path)},
        capture_output=True, text=True,
    )
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
    calls = log.read_text().splitlines() if log.exists() else []
    assert all(c.startswith(f"run --rm --platform {platform} ") for c in calls), calls
    if ok:
        assert len(calls) > 5
        assert any("pyarrow.parquet" in c and "scipy.sparse" in c and "--read-only" in c for c in calls)
    else:
        assert len(calls) <= 1, "nothing runs on a platform it cannot name, or the wrong machine"


#: apt's options every way the SBOM step reads them: before and after the
#: subcommand, and `-o` among the packages; before an update, enough `-o -!`
#: to have kept the first pattern busy for years; and an install in a
#: comment, which that pattern read as one.
APT_EVERY_WAY = (
    "FROM scratch\n"
    "RUN apt-get" + " -o -!" * 50 + " update \\\n"
    "    && apt-get install -y \\\n"
    "         a=1 \\\n"
    "         -o Dpkg::Options::=--force-confold \\\n"
    "         b=2:3.4-5 \\\n"
    "    && apt -qq -o Acquire::Retries=5 install c=6~deb12u1; true\n"
    "# apt-get install commented=1\n"
)


def _check_sbom(work, dockerfile, sbom) -> subprocess.CompletedProcess:
    """The image jobs' SBOM step, run in `work` on `dockerfile`, with a
    stand-in `docker` that gives each platform an SBOM of `sbom` (name to
    version)."""
    (step,) = [s for s in _load("tests.yml")["jobs"]["image"]["steps"] if "json .SBOM" in s.get("run", "")]
    (work / "temp").mkdir(parents=True)
    (work / "bin").mkdir()
    packages = [{"name": name, "versionInfo": version} for name, version in sbom.items()]
    answer = dict.fromkeys(PLATFORMS.split(","), {"SPDX": {"packages": packages}})
    (work / "answer.json").write_text(json.dumps(answer))
    (work / "bin" / "docker").write_text(f'#!/bin/sh\ncat "{work / "answer.json"}"\n')
    (work / "bin" / "docker").chmod(0o755)
    (work / "Dockerfile").write_text(dockerfile)
    # A session of its own, so that a timeout ends the step's python3 as
    # well as its bash: the pattern this replaced would have run for years.
    step_run = subprocess.Popen(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
        cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
        env={
            **os.environ, "PATH": f"{work / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "RUNNER_TEMP": str(work / "temp"), "PLATFORMS": PLATFORMS, "VERSION": "9.9.9",
            "CANDIDATE": "localhost:5000/adata-cli:candidate", "DIGEST": "sha256:1",
        },
    )
    try:
        stdout, stderr = step_run.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(step_run.pid, signal.SIGKILL)
        step_run.communicate()
        raise
    return subprocess.CompletedProcess(step_run.args, step_run.returncode, stdout, stderr)


@pytest.mark.parametrize("which", ["Dockerfile", "apt every way"])
def test_the_sbom_step_wants_each_version_the_dockerfile_pins(tmp_path, which):
    """F242: the step that checks each platform's SBOM reads the versions
    the Dockerfile pins for itself, and read them with a pattern that,
    ambiguous about `-o` (an option alone, or one with a value), could
    backtrack exponentially (CodeQL's py/redos), and that took an install
    in a comment for one. It now reads apt's words one at a time. Run here with a stand-in `docker`, it wants exactly the
    versions `_pinned` finds, in the image's Dockerfile and in one that
    places apt's options every way the step allows, and fails when the
    SBOM has another."""
    if which == "Dockerfile":
        dockerfile = (ROOT / "Dockerfile").read_text()
        pinned = _pinned(dockerfile)
    else:
        dockerfile = APT_EVERY_WAY
        pinned = {"a": "1", "b": "2:3.4-5", "c": "6~deb12u1"}
        assert _pinned(dockerfile) == pinned
    sbom = {"pyadata-cli": "9.9.9", "pandas": "3.0.0", "scipy": "1.15.0", "pyarrow": "18.0.0", **pinned}
    done = _check_sbom(tmp_path / "same", dockerfile, sbom)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.count(f"all of {sorted(sbom)} as pinned") == 2, done.stdout

    name = min(pinned)
    done = _check_sbom(tmp_path / "other", dockerfile, {**sbom, name: "0"})
    assert done.returncode != 0, done.stdout
    assert f"has {name} ['0'], not {pinned[name]}" in done.stderr, done.stderr
