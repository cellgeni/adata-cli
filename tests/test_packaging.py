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
import os
import re
import shutil
import subprocess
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
    return re.fullmatch(r"ghcr\.io/astral-sh/uv:(\d+\.\d+\.\d+)-\S+@sha256:[0-9a-f]{64}", base)[1]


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
    out = tmp_path_factory.mktemp("dist")
    done = subprocess.run(
        [uv, "build", "--offline", "--no-cache", "--out-dir", str(out), str(ROOT)],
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


DEBIAN_PACKAGE = re.compile(r"[a-z0-9][a-z0-9.+-]*")
#: Debian's version syntax: [epoch:]upstream[-revision], no wildcard.
DEBIAN_VERSION = re.compile(r"(\d+:)?[0-9][A-Za-z0-9.+~:-]*")


def test_the_image_installs_each_debian_package_at_a_pinned_version():
    """F242: the image's base is pinned by digest, but the packages apt
    added took whatever Debian served on the day, so a rebuilt release
    could differ from the one tested. Each now names its version."""
    dockerfile = (ROOT / "Dockerfile").read_text().replace("\\\n", " ")
    installs = re.findall(r"apt-get install ([^&]*)", dockerfile)
    assert installs
    packages = [arg for line in installs for arg in line.split() if not arg.startswith("-")]
    assert packages
    for package in packages:
        name, equals, version = package.partition("=")
        assert equals and DEBIAN_PACKAGE.fullmatch(name), package
        assert DEBIAN_VERSION.fullmatch(version), package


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


@pytest.mark.parametrize("workflow, job", IMAGE_JOBS, ids=["pull request", "release"])
def test_each_image_job_builds_every_platform_with_an_sbom_and_runs_each(workflow, job):
    """F242: the image was built for amd64 alone and carried no SBOM or
    provenance, and the job that checked it ran neither the arm64 image nor
    either extra. Both jobs now build linux/amd64 and linux/arm64 in one
    build, with an SBOM and provenance, into the job's own registry; run
    the smoke script on each platform; and the pull request's job converts
    with each extra on each platform (tests/test_image.py). The images that
    do the work (QEMU, the registry, the SBOM's scanner) are pinned by
    digest, as the base is."""
    spec = _load(workflow)["jobs"][job]
    steps = spec["steps"]
    assert spec["env"]["PLATFORMS"] == PLATFORMS

    (build,) = [s for s in steps if s.get("uses", "").startswith("docker/build-push-action@")]
    options = build["with"]
    assert options["platforms"] == "${{ env.PLATFORMS }}"
    assert options.get("push") is True and "load" not in options
    assert options["tags"] == "${{ env.CANDIDATE }}"
    assert spec["env"]["CANDIDATE"].startswith("localhost:5000/"), "pushed only to the job's registry"
    assert DIGEST_PINNED.fullmatch(options["sbom"].partition("generator=")[2])
    assert options["provenance"] == "mode=max"

    registry = spec["services"]["registry"]
    assert DIGEST_PINNED.fullmatch(registry["image"]) and registry["ports"] == ["5000:5000"]
    (qemu,) = [s for s in steps if s.get("uses", "").startswith("docker/setup-qemu-action@")]
    assert DIGEST_PINNED.fullmatch(qemu["with"]["image"])
    assert qemu["with"]["platforms"] == "arm64"
    assert str(qemu["with"]["cache-image"]).lower() == "false", "no cache in a release job"
    (buildx,) = [s for s in steps if s.get("uses", "").startswith("docker/setup-buildx-action@")]
    assert buildx["with"]["driver-opts"] == "network=host", "the builder reaches the registry"

    smoke = [s for s in steps if "smoke-image.sh" in s.get("run", "")]
    assert len(smoke) == 1
    script = smoke[0]["run"]
    assert "DOCKER_DEFAULT_PLATFORM" in script and "PLATFORMS" in script
    assert steps.index(build) < steps.index(smoke[0])
    assert smoke[0]["env"]["DIGEST"] == "${{ steps.build.outputs.digest }}"
    assert build["id"] == "build"
