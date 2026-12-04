"""Which filesystem a path is on, and how to read from it.

The direct-I/O reader (`rawio`) pays off where every read is a network
round trip: on Lustre, h5py and every other library read an uncompressed
h5ad at 260-500 MB/s, one chunk at a time through the page cache, while
plain byte ranges of the same file, read with O_DIRECT in 16 MiB requests,
16 to 32 at once, reached 4-5 GB/s on every node measured
(`docs/reference/cluster-storage.md`). On a local disk the page cache is
already fast, and h5py is kept.

`filesystem` reads the kernel's own mount table, so it needs no tool and no
privilege; `io_profile` maps a filesystem type to the settings to read it
with, or to None for h5py.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

MOUNTINFO = "/proc/self/mountinfo"

MiB = 1 << 20


@dataclass(frozen=True)
class IOProfile:
    """How the direct-I/O reader reads a filesystem.

    `direct` opens files with O_DIRECT, past the page cache; `request_bytes`
    is the size of one read, `in_flight` how many run at once, and
    `buffer_bytes` the most the reader holds of its own at any time: reads
    in flight, chunks waiting to be put in place, and read-ahead.
    """

    direct: bool
    request_bytes: int
    in_flight: int
    buffer_bytes: int


#: Measured on Lustre in December 2026 (`benchmarks/lustre/`): 16 MiB
#: requests, 16 in flight, past the page cache, reached 4-5 GB/s.
LUSTRE = IOProfile(direct=True, request_bytes=16 * MiB, in_flight=16, buffer_bytes=256 * MiB)

#: Provisional, until NFS is measured: through the page cache (NFS clients
#: differ in what they allow with O_DIRECT), smaller requests, more of them.
NFS = IOProfile(direct=False, request_bytes=4 * MiB, in_flight=32, buffer_bytes=128 * MiB)

_PROFILES = {
    "lustre": LUSTRE,
    "nfs": NFS,
    "nfs4": NFS,
}


def io_profile(fstype: str) -> Optional[IOProfile]:
    """The settings to read a filesystem of `fstype` with, or None for h5py.

    Local filesystems (ext4, xfs, btrfs, tmpfs, overlay, squashfs, apfs),
    FUSE mounts and anything unknown keep h5py: the page cache already
    serves them well, or nothing has been measured there.
    """
    return _PROFILES.get(str(fstype))


_ESCAPE = re.compile(r"\\([0-7]{3})")


def _unescape(field: str) -> str:
    """A mountinfo field with the kernel's octal escapes (`\\040` for a
    space, `\\011` tab, `\\012` newline, `\\134` backslash) decoded."""
    return _ESCAPE.sub(lambda match: chr(int(match.group(1), 8)), field)


def parse_mountinfo(text: str) -> List[Tuple[str, str]]:
    """`(mount point, fstype)` for each line of /proc/self/mountinfo, in
    order.

    A line is `id parent major:minor root mount-point options
    [optional fields...] - fstype source super-options`: the optional fields
    vary in number, so the fstype is found after the lone `-`.
    """
    mounts = []
    for line in text.splitlines():
        fields = line.split(" ")
        try:
            separator = fields.index("-", 6)
        except ValueError:
            continue
        if len(fields) <= separator + 1 or len(fields) < 5:
            continue
        mounts.append((_unescape(fields[4]), fields[separator + 1]))
    return mounts


def _within(path: str, mount_point: str) -> bool:
    if mount_point == "/":
        return path.startswith("/")
    return path == mount_point or path.startswith(mount_point.rstrip("/") + "/")


def _existing(path: Path) -> Path:
    """`path` resolved, or its nearest parent that exists, resolved: an
    output that is about to be written is on its folder's filesystem."""
    path = Path(os.path.abspath(path))
    for candidate in (path, *path.parents):
        if candidate.exists():
            return Path(os.path.realpath(candidate))
    return Path("/")


def filesystem(path: os.PathLike, mountinfo: Optional[str] = None) -> str:
    """The type of the filesystem `path` is on (`lustre`, `nfs4`, `ext4`...).

    The mount whose mount point is the longest prefix of the path's real
    path, as /proc/self/mountinfo lists it; where two are mounted on the
    same point the later one, which hides the earlier (an NFS share an
    automounter has mounted over its `autofs` placeholder). A path that
    does not exist yet is taken by its nearest parent that does. Off Linux,
    or where the table cannot be read, `"unknown"`.

    `mountinfo` is the table's text, for tests.
    """
    if mountinfo is None:
        if not sys.platform.startswith("linux"):
            return "unknown"
        try:
            with open(MOUNTINFO, encoding="utf-8", errors="surrogateescape") as handle:
                mountinfo = handle.read()
        except OSError:
            return "unknown"
    return fstype_at(str(_existing(Path(path))), mountinfo)


def fstype_at(real_path: str, mountinfo: str) -> str:
    """The type of the mount holding `real_path`, an absolute path with no
    symbolic links, by the table `mountinfo` (`filesystem`)."""
    best: Optional[Tuple[int, str]] = None
    for mount_point, fstype in parse_mountinfo(mountinfo):
        if not _within(real_path, mount_point):
            continue
        length = len(mount_point.rstrip("/"))
        if best is None or length >= best[0]:
            best = (length, fstype)
    return best[1] if best is not None else "unknown"
