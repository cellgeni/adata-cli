"""Which filesystem a path is on (`storage.fsinfo`), and how the direct-I/O
reader reads it.

The mount table is the kernel's own text, so it is given here as text:
the tests run the same on a laptop and on CI, and on no Lustre at all.
"""

from __future__ import annotations

import os

import pytest

from adata.storage import fsinfo
from adata.storage.fsinfo import LUSTRE, NFS, IOProfile, filesystem, fstype_at, io_profile


def _line(mount_id: int, mount_point: str, fstype: str, *, optional: str = "shared:1") -> str:
    """A /proc/self/mountinfo line, `optional` its optional fields."""
    fields = [str(mount_id), "1", "0:1", "/", mount_point, "rw,relatime"]
    if optional:
        fields += optional.split()
    return " ".join(fields + ["-", fstype, "source", "rw"])


MOUNTS = "\n".join([
    _line(21, "/", "ext4"),
    _line(22, "/proc", "proc", optional=""),
    _line(23, "/lustre", "lustre", optional="shared:7 master:3"),
    _line(24, "/lustre/scratch126", "lustre"),
    _line(25, "/nfs", "autofs"),
    _line(26, "/nfs/users", "autofs"),
    # The automounter's placeholder, then the share mounted over it.
    _line(27, "/nfs/users/nfs_a", "autofs"),
    _line(28, "/nfs/users/nfs_a", "nfs4"),
    _line(29, "/mnt/My\\040Drive", "fuse.sshfs"),
    _line(30, "/tmp", "tmpfs"),
    "a line the kernel never writes",
])


@pytest.mark.parametrize(
    "path, expected",
    [
        ("/lustre/scratch126/cellgeni/data.h5ad", "lustre"),
        ("/lustre/other/data.h5ad", "lustre"),
        ("/nfs/users/nfs_a/data.h5ad", "nfs4"),
        ("/nfs/users/nfs_b/data.h5ad", "autofs"),
        ("/mnt/My Drive/data.h5ad", "fuse.sshfs"),
        ("/tmp/x.h5ad", "tmpfs"),
        ("/home/me/data.h5ad", "ext4"),
        ("/", "ext4"),
    ],
)
def test_the_longest_mount_point_that_holds_a_path_names_its_filesystem(path, expected):
    assert fstype_at(path, MOUNTS) == expected


def test_a_mount_point_is_matched_by_whole_folders_not_by_prefix():
    """/lustre2 is not inside /lustre."""
    mounts = "\n".join([_line(1, "/", "xfs"), _line(2, "/lustre", "lustre")])
    assert fstype_at("/lustre2/data.h5ad", mounts) == "xfs"
    assert fstype_at("/lustre", mounts) == "lustre"


def test_a_mount_point_with_a_space_is_decoded():
    mounts = fsinfo.parse_mountinfo(_line(1, "/mnt/a\\040b\\011c\\134d", "nfs"))
    assert mounts == [("/mnt/a b\tc\\d", "nfs")]


def test_the_fstype_is_found_after_any_number_of_optional_fields():
    for optional in ("", "shared:1", "shared:1 master:2 propagate_from:3 unbindable"):
        line = _line(1, "/data", "lustre", optional=optional)
        assert fsinfo.parse_mountinfo(line) == [("/data", "lustre")]


def test_a_table_with_no_mount_for_a_path_says_unknown():
    assert fstype_at("/data/x.h5ad", _line(1, "/data2", "xfs")) == "unknown"
    assert fstype_at("/data/x.h5ad", "") == "unknown"


def test_a_path_that_does_not_exist_yet_is_on_its_nearest_parents_filesystem(tmp_path):
    real = os.path.realpath(tmp_path)
    mounts = "\n".join([_line(1, "/", "ext4"), _line(2, real, "lustre")])
    out = tmp_path / "not" / "yet" / "out.h5ad"
    assert filesystem(out, mountinfo=mounts) == "lustre"


def test_a_symlinked_path_is_on_its_targets_filesystem(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    real = os.path.realpath(tmp_path / "real")
    mounts = "\n".join([_line(1, "/", "ext4"), _line(2, real, "lustre")])
    assert filesystem(tmp_path / "link" / "x.h5ad", mountinfo=mounts) == "lustre"


def test_off_linux_the_filesystem_is_unknown(monkeypatch, tmp_path):
    monkeypatch.setattr(fsinfo.sys, "platform", "darwin")
    assert filesystem(tmp_path) == "unknown"


def test_an_unreadable_mount_table_says_unknown(monkeypatch, tmp_path):
    monkeypatch.setattr(fsinfo.sys, "platform", "linux")
    monkeypatch.setattr(fsinfo, "MOUNTINFO", str(tmp_path / "no-such-mountinfo"))
    assert filesystem(tmp_path) == "unknown"


def test_the_mount_table_is_read_from_proc_on_linux(monkeypatch, tmp_path):
    table = tmp_path / "mountinfo"
    table.write_text("\n".join([_line(1, "/", "ext4"), _line(2, os.path.realpath(tmp_path), "nfs")]))
    monkeypatch.setattr(fsinfo.sys, "platform", "linux")
    monkeypatch.setattr(fsinfo, "MOUNTINFO", str(table))
    assert filesystem(tmp_path / "x.h5ad") == "nfs"


@pytest.mark.parametrize(
    "fstype, expected",
    [
        ("lustre", LUSTRE),
        ("nfs", NFS),
        ("nfs4", NFS),
        ("ext4", None),
        ("xfs", None),
        ("btrfs", None),
        ("tmpfs", None),
        ("overlay", None),
        ("squashfs", None),
        ("fuse.sshfs", None),
        ("apfs", None),
        ("unknown", None),
    ],
)
def test_lustre_and_nfs_have_a_profile_and_everything_else_keeps_h5py(fstype, expected):
    assert io_profile(fstype) == expected


def test_the_profiles_start_where_the_lustre_probe_measured():
    assert LUSTRE == IOProfile(
        direct=True, request_bytes=16 << 20, in_flight=16, buffer_bytes=256 << 20
    )
    assert NFS == IOProfile(
        direct=False, request_bytes=4 << 20, in_flight=32, buffer_bytes=128 << 20
    )
    with pytest.raises(Exception):
        LUSTRE.in_flight = 8  # frozen
