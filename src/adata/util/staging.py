"""Write outputs beside their destination, and move them into place at the end.

A command that fails half way must not leave a half-written store where the
output should be: the next command to open it would read whatever got written
as if it were the whole thing. Writing to a temporary sibling and renaming it
only on success means the output either appears whole or not at all.

An existing output is renamed aside (`out.adata-old.zarr`) before its
successor is renamed in, and deleted only once every output is in place. If a
rename fails part way, the outputs already swapped are put back, by renaming
them. A run killed between the two renames leaves the old data under the
`adata-old` name, never nowhere, and the next run refuses to start until that
has been dealt with. So does the scratch a run writes beside its output
(`out.h5ad.adata-scratch-*.h5`, from `scratch_file`), which is named after
the output so that the next run can find it.

Two runs writing the same output would race past that check, so each output
is claimed first with a lock file (`out.h5ad.adata-lock`) that only one run
can create. A lock left by a run that was killed on this host is taken over,
by one run at a time; one from another host, whose run cannot be checked, is
refused. A scheduler's SIGTERM (or a closed terminal's SIGHUP) is turned
into an exception where it lands, so it gets the same cleanup as a failure.

An output that is a symlink is written through: the file or store it points
at is replaced, and the link kept.
"""

from __future__ import annotations

import glob
import os
import shutil
import signal
import socket
import tempfile
import threading
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence, Tuple, Union

from adata.util.path import is_zarr_path


def _sibling(path: Path, tag: str) -> Path:
    """`out.zarr` -> `out.<tag>.zarr`, keeping the suffix that picks the backend."""
    return path.with_name(f"{path.stem}.{tag}{path.suffix}")


def _temp_for(path: Path) -> Path:
    temp = _sibling(path, "adata-tmp")
    if path.suffix != ".zarr" and is_zarr_path(path):
        # A Zarr store named without the suffix. A temporary named the same
        # way would not exist yet, and so be opened as HDF5. Only a Zarr
        # store: any other directory, such as an MTX folder, keeps its name.
        temp = temp.with_name(f"{temp.name}.zarr")
    return temp


def lock_for(path: Path) -> Path:
    """The lock file claiming `path` while a run writes it."""
    return path.with_name(f"{path.name}.adata-lock")


#: What a scratch file's name holds between its output's name and the rest.
SCRATCH_TAG = ".adata-scratch-"


def _scratch_base(path: Path) -> str:
    """The name the scratch of the output `path` is written for starts with.

    `path` is the store being written (`out.adata-tmp.h5ad`), or another
    scratch file of the same output (`out.h5ad.adata-scratch-1a2b.h5`), for
    scratch made beside scratch, as a densify's transpose does. Both give
    `out.h5ad`. Any other file gives its own name.
    """
    name = path.name
    head, tag, _ = name.rpartition(SCRATCH_TAG)
    if tag:
        return head
    head, tag, tail = name.rpartition(".adata-tmp")
    if tag:
        return head + tail
    return name


def scratch_file(beside: Path) -> Path:
    """Create an empty scratch file for the store `beside`; return its path.

    In `beside`'s folder, rather than the system temp directory, which on a
    cluster node is often far too small for a matrix's worth of entries. And
    named after the output (`out.h5ad.adata-scratch-1a2b3c4d.h5`), so that if
    the run is killed outright, the next run's leftover check finds what it
    left and names it with the rest. A hidden name of its own
    (`.adata-1a2b3c4d.concat-scratch.h5`) stayed there unseen after the
    files the refusal named were deleted, 16 bytes or more a stored entry
    (F191). The caller deletes it.
    """
    beside = Path(beside)
    where = beside.parent
    fd, path = tempfile.mkstemp(
        prefix=f"{_scratch_base(beside)}{SCRATCH_TAG}",
        suffix=".h5",
        dir=str(where) if where.is_dir() else None,
    )
    os.close(fd)
    return Path(path)


def _scratch_left(temp: Path) -> List[Path]:
    """The scratch files an earlier run writing `temp`'s output left."""
    pattern = f"{glob.escape(_scratch_base(temp))}{SCRATCH_TAG}*"
    try:
        return sorted(temp.parent.glob(pattern))
    except OSError:  # pragma: no cover - a folder that cannot be listed
        return []


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def _exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _discard(path: Path, settle: float = 0.5) -> None:
    """Remove a failed write's temporary, and keep it removed.

    zarr writes chunks from its own event-loop thread, and an exception in
    ours (a failed chunk, or SIGTERM landing mid-write) does not stop the
    writes already in flight: they can recreate part of a store while it is
    being deleted. A directory is therefore removed until it stays gone.
    """
    if not (path.is_dir() and not path.is_symlink()):
        _remove(path)
        return
    deadline = time.monotonic() + settle
    while True:
        try:
            _remove(path)
        except OSError:  # a file appeared under rmtree; go round again
            if time.monotonic() >= deadline:
                raise
        time.sleep(0.05)
        if not _exists(path) or time.monotonic() >= deadline:
            break
    _remove(path)


class Terminated(SystemExit):
    """A termination signal, raised where it arrived so cleanup runs.

    A SystemExit, so commands' `except Exception` lets it through and the
    process ends with the shell's code for the signal (143 for SIGTERM).
    """


class _Signals:
    """Turn SIGTERM and SIGHUP into `Terminated` for the life of a write.

    Python's default for both is to die on the spot, skipping every
    `finally`; a scheduler's SIGTERM then left the temporaries behind for
    the next run to refuse. A signal that is ignored or already handled is
    left alone (`nohup` ignores SIGHUP), and so is everything off the main
    thread, where Python cannot install handlers.

    While `deferred` is set -- the swap, and the cleanup after a failure --
    a signal is held and raised once that is done, so an interruption never
    stops half way through putting things back.
    """

    NAMES = ("SIGTERM", "SIGHUP")

    def __init__(self) -> None:
        self.deferred = False
        self.pending: Optional[int] = None
        self._previous: List[Tuple[int, object]] = []

    def _handle(self, signum: int, frame: object) -> None:
        if self.deferred:
            self.pending = signum
            return
        raise Terminated(128 + signum)

    def __enter__(self) -> "_Signals":
        if threading.current_thread() is not threading.main_thread():
            return self
        for name in self.NAMES:
            signum = getattr(signal, name, None)
            if signum is None:  # pragma: no cover - Windows has no SIGHUP
                continue
            if signal.getsignal(signum) is not signal.SIG_DFL:
                continue
            self._previous.append((signum, signal.signal(signum, self._handle)))
        return self

    def __exit__(self, *exc: object) -> None:
        for signum, previous in reversed(self._previous):
            signal.signal(signum, previous)
        self._previous.clear()

    @contextmanager
    def hold(self) -> Iterator[None]:
        """Hold signals for the duration; raise one that came, after."""
        self.deferred = True
        try:
            yield
        finally:
            self.deferred = False
            if self.pending is not None:
                # Even over a failure in the body: the run was asked to stop,
                # and its exit code should say so.
                signum, self.pending = self.pending, None
                raise Terminated(128 + signum)


def _pid_namespace() -> str:
    """This process's PID namespace, where Linux names one; "-" elsewhere.

    Two containers can share a hostname but not their process ids, and a
    pid looked up in the wrong namespace looks dead.
    """
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return "-"


def _stamp() -> str:
    return f"{socket.gethostname()} {os.getpid()} {_pid_namespace()}\n"


def _holder(lock: Path) -> Optional[Tuple[str, int, str]]:
    """The host, process id and PID namespace a lock names, if readable."""
    try:
        fields = lock.read_text().split()
        host, pid = fields[0], int(fields[1])
        return host, pid, fields[2] if len(fields) > 2 else "?"
    except (OSError, ValueError, IndexError):
        return None


def _dead(holder: Optional[Tuple[str, int, str]]) -> bool:
    """Is the run that made a lock gone? Knowable only where it ran: on this
    host, in this PID namespace."""
    if holder is None or os.name == "nt":
        return False
    host, pid, namespace = holder
    if host != socket.gethostname() or namespace != _pid_namespace():
        return False
    if pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:  # alive, as another user
        return False
    return False


def _guard_for(lock: Path) -> Path:
    """The file a run holds while it takes `lock` over."""
    return lock.with_name(f"{lock.name}.takeover")


def _take_over(lock: Path, holder: Tuple[str, int, str]) -> bool:
    """Delete the lock of the dead run `holder`, so this run can claim it.

    One run at a time, holding `out.h5ad.adata-lock.takeover`, made with
    O_EXCL as the lock itself is; and only once it has read the lock again
    while it holds that, so a lock that is no longer the dead run's is left
    alone. Two runs that had both read the dead run's lock used to act on
    it at once: renaming it aside to check it, the later one moved the fresh
    lock of the one that had just taken over, and when a third run claimed
    the empty path meanwhile, deleted it, so two runs wrote one output
    (F192). False when another run is taking it over or has done so; a
    takeover guard left by a run killed in those few steps is named in the
    refusal, never removed here, since removing it would reopen the race.
    """
    guard = _guard_for(lock)
    try:
        fd = os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    try:
        try:
            os.write(fd, _stamp().encode())
        finally:
            os.close(fd)
        if not _exists(lock):
            return True
        current = _holder(lock)
        if current != holder or not _dead(current):
            return False
        try:
            lock.unlink()
        except FileNotFoundError:  # pragma: no cover - deleted by hand meanwhile
            pass
        return True
    finally:
        try:
            guard.unlink()
        except FileNotFoundError:  # pragma: no cover - deleted by hand meanwhile
            pass


def _refusal(lock: Path, holder: Optional[Tuple[str, int, str]]) -> FileExistsError:
    output = lock.name[: -len(".adata-lock")]
    who = (
        f"another adata run (process {holder[1]} on {holder[0]})"
        if holder
        else "another adata run"
    )
    message = (
        f"'{lock}' exists: {who} is writing '{output}', or was killed before "
        "it could clean up. If that run is no longer alive, delete the lock "
        "and try again."
    )
    guard = _guard_for(lock)
    if _exists(guard) and _dead(_holder(guard)):
        message += (
            f" '{guard}' was left by a run killed while taking the lock over: "
            "delete it too."
        )
    return FileExistsError(message)


def _claim(locks: Sequence[Path]) -> List[Path]:
    """Create every lock file, or none: another run holds one of them."""
    held: List[Path] = []
    stamp = _stamp().encode()
    try:
        for lock in locks:
            for attempt in range(2):
                try:
                    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                    break
                except FileExistsError:
                    holder = _holder(lock)
                    if not (attempt == 0 and _dead(holder) and _take_over(lock, holder)):
                        raise _refusal(lock, holder) from None
            held.append(lock)
            try:
                os.write(fd, stamp)
            finally:
                os.close(fd)
    except BaseException:
        _release(held)
        raise
    return held


def _release(locks: Sequence[Path]) -> None:
    for lock in locks:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def _fsync_tree(path: Path) -> None:
    """Push a file, or a directory tree, out to the disk.

    A file that fails to sync is an error: its contents may never reach the
    disk. A Zarr store can hold millions of chunk files, and an fsync each
    is a round trip per file on a network filesystem, so a tree is flushed
    with one `sync()` where there is one.
    """
    if path.is_dir() and not path.is_symlink():
        if _sync_filesystem(path):
            return
        for root, dirs, files in os.walk(path):  # pragma: no cover - Windows
            for name in files:
                _fsync_file(Path(root) / name)
            _fsync_dir(Path(root))
    elif path.exists():
        _fsync_file(path)


def _sync_filesystem(path: Path) -> bool:
    """Flush the filesystem `path` is on; False where there is no way to.

    Linux's syncfs() waits for that filesystem alone. sync() waits for every
    mount on the node -- other jobs' writes, a hung network mount -- so it
    is the fallback only where syncfs() does not exist (macOS, where sync()
    does not wait anyway).
    """
    try:
        import ctypes

        syncfs = getattr(ctypes.CDLL(None, use_errno=True), "syncfs", None)
    except (OSError, AttributeError):  # pragma: no cover - no libc to ask
        syncfs = None
    if syncfs is not None:  # pragma: no cover - Linux
        fd = os.open(path, os.O_RDONLY)
        try:
            if syncfs(fd) != 0:
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error), str(path))
        finally:
            os.close(fd)
        return True
    if hasattr(os, "sync"):
        os.sync()
        return True
    return False  # pragma: no cover - Windows


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:  # pragma: no cover - platform without directory handles
        return
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover - filesystem refuses directory fsync
        pass
    finally:
        os.close(fd)


def _keep_permissions(source: Path, target: Path) -> None:
    """Give `target` the mode and group of the `source` it replaces.

    A new file gets the umask's mode, so replacing a store the owner had
    made private (640) quietly made it world-readable (644). For a Zarr
    store, the top directory's.
    """
    try:
        st = source.stat()
    except OSError:
        return
    if source.is_dir() != target.is_dir():
        return  # a file's mode would lock a directory's owner out of it
    try:
        os.chmod(target, st.st_mode & 0o7777)
    except OSError:  # pragma: no cover - not ours to change
        pass
    try:
        os.chown(target, -1, st.st_gid)
    except (OSError, AttributeError):  # pragma: no cover - not in that group
        pass


def _leftovers(paths: Sequence[Path]) -> None:
    """Refuse to start while any earlier run's temporary, backup or scratch
    exists.

    Every one is named at once, so a split over many groups is cleared up in
    one go rather than one rerun per leftover.
    """
    found = [p for p in paths if _exists(p)]
    if not found:
        return
    names = ", ".join(f"'{p}'" for p in found)
    if len(found) == 1:
        message = f"{names} already exists, probably left by an interrupted run."
    else:
        message = (
            f"{len(found)} files from an interrupted run already exist: {names}."
        )
    raise FileExistsError(
        f"{message} Check what {'it holds' if len(found) == 1 else 'they hold'}, "
        f"remove {'it' if len(found) == 1 else 'them'}, and try again."
    )


@contextmanager
def staged_outputs(outputs: Sequence[Path]) -> Iterator[List[Path]]:
    """Yield temporary paths to write `outputs` to; move them into place after.

    On success each output is swapped in: an existing one is set aside first
    and deleted only once every new output is in place. On failure the
    temporary paths are deleted and the outputs are left as they were.

    A replaced output passes its permissions on to its successor, which is
    synced to disk before the old one is deleted.
    """
    outputs = [_follow(Path(p)) for p in outputs]
    temps = [_temp_for(p) for p in outputs]
    backups = [_sibling(p, "adata-old") for p in outputs]

    for output in outputs:
        output.parent.mkdir(parents=True, exist_ok=True)

    with _Signals() as signals:
        locks: List[Path] = []
        try:
            with signals.hold():
                locks = _claim([lock_for(p) for p in outputs])
            # Under the locks, so any scratch named after an output is an
            # earlier run's, not a live one's.
            _leftovers(
                temps + backups + [p for temp in temps for p in _scratch_left(temp)]
            )

            try:
                yield temps
                # Before signals are held: a sync can take a while, and a
                # SIGTERM during it should still clean up.
                _settle(outputs, temps)
            except BaseException:
                with signals.hold():
                    _clean_up(temps)
                raise

            with signals.hold():
                _swap(outputs, temps, backups)
        finally:
            with signals.hold():
                _release(locks)


def _follow(path: Path) -> Path:
    """Where an output that is a symlink really is.

    Renaming the link aside and the new store into its place made the link
    a private copy, and left the store it pointed at, which others read
    through the link, unchanged.
    """
    return Path(os.path.realpath(path)) if path.is_symlink() else path


def _settle(outputs: List[Path], temps: List[Path]) -> None:
    """Make each new output ready to replace an existing one."""
    for output, temp in zip(outputs, temps):
        if _exists(output):
            _keep_permissions(output, temp)
            # The old copy is deleted once this is in place; until the new
            # one is on disk, a power cut would leave neither.
            _fsync_tree(temp)


def _swap(outputs: List[Path], temps: List[Path], backups: List[Path]) -> None:
    replacing = [_exists(output) for output in outputs]
    try:
        for output, temp, backup, had_output in zip(
            outputs, temps, backups, replacing
        ):
            if had_output:
                output.rename(backup)
            temp.rename(output)
    except BaseException:
        _put_back(outputs, temps, backups, replacing)
        raise

    if any(replacing):
        for parent in {output.parent for output in outputs}:
            _fsync_dir(parent)
    for output, backup, had_output in zip(outputs, backups, replacing):
        if not had_output:
            continue
        try:
            _remove(backup)
        except OSError as error:
            # Every output is in place: the run succeeded. The old copy
            # will block the next run, which says what to do with it.
            warnings.warn(
                f"Wrote '{output}', but could not delete the old copy at "
                f"'{backup}': {error}. Delete it before the next run.",
                stacklevel=4,
            )


def _put_back(
    outputs: List[Path], temps: List[Path], backups: List[Path], replacing: List[bool]
) -> None:
    """Undo a swap that failed part way, newest output first.

    By renaming alone, which happens whole or not at all: each new output
    goes back to its temporary name, and the old one back in place.
    Deleting the new output first, as this used to, could fail half way (a
    read-only folder in a Zarr store, NFS's `.nfs` files), and that error
    stopped the loop: the output was left half deleted with its old copy
    aside, the outputs before it stayed swapped, and the error replaced the
    one that had failed the swap (F190). Where each output stands is read
    from the disk, so a step that fails leaves the others to be tried, and
    is reported. The temporaries are deleted last.
    """
    for output, temp, backup, had_output in reversed(
        list(zip(outputs, temps, backups, replacing))
    ):
        set_aside = had_output and _exists(backup)
        if had_output and not set_aside:
            continue  # never reached: the old output is where it was
        if _exists(output):  # the new one made it in
            try:
                output.rename(temp)
            except OSError as error:
                where = f"; the old one is at '{backup}'" if set_aside else ""
                warnings.warn(
                    f"Could not move the new '{output}' back aside after the "
                    f"failure below: {error}. It is whole, but written by a "
                    f"run that failed{where}.",
                    stacklevel=5,
                )
                continue
        if set_aside:
            try:
                backup.rename(output)
            except OSError as error:
                warnings.warn(
                    f"Could not put the old '{output}' back after the failure "
                    f"below: {error}. It is at '{backup}'; rename it back.",
                    stacklevel=5,
                )
    _clean_up(temps)


def _clean_up(temps: Sequence[Path]) -> None:
    """Delete a failed run's temporaries, each whatever became of the others.

    Runs while the failure is raised, and must not replace it: an error
    deleting one temporary (a read-only folder in a Zarr store, NFS's `.nfs`
    files) used to take the failure's place and leave the rest. What cannot
    be deleted is reported; the next run refuses until it is gone.
    """
    for temp in temps:
        try:
            _discard(temp)
        except OSError as error:
            warnings.warn(
                f"Could not delete '{temp}', left by the failure below: "
                f"{error}. Delete it before the next run.",
                stacklevel=5,
            )


# ---------------------------------------------------------------------------
# free space


def disk_size(path: Path) -> int:
    """Bytes held by a file, or by every file in a directory tree."""
    path = Path(path)
    if path.is_dir():
        total = 0
        for root, _, files in os.walk(path):
            for name in files:
                try:
                    total += os.lstat(os.path.join(root, name)).st_size
                except OSError:  # pragma: no cover - removed while walking
                    pass
        return total
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n:,.1f} {unit}"
        n /= 1000
    return f"{n:,.1f} TB"  # pragma: no cover - unreachable


def check_free_space(
    output: Path,
    needed: Union[float, Callable[[], float]],
    *,
    check: bool = True,
) -> None:
    """Refuse to start an HDF5 output that the disk it goes on cannot hold.

    A full disk part way through an HDF5 write can abort the process inside
    the HDF5 library, where no exception reaches us and nothing is cleaned
    up. Checking first is the only defence. A Zarr store that runs out of
    space fails with an ordinary error and is cleaned up, so it is not
    checked, and the source is not measured for it: `needed` may be a
    function, called only when the check runs. It is an estimate, so
    `check=False` (`--no-space-check`) skips it.
    """
    output = _follow(Path(output))
    if not check or output.suffix == ".zarr" or is_zarr_path(output):
        return
    if callable(needed):
        needed = needed()
    if needed <= 0:
        return
    directory = Path(output).absolute().parent
    while not directory.exists() and directory != directory.parent:
        directory = directory.parent
    try:
        free = shutil.disk_usage(directory).free
    except OSError:  # pragma: no cover - nothing to measure
        return
    if free < needed:
        raise OSError(
            f"Not enough free space for '{output}': it needs about "
            f"{_human(needed)} and {directory} has {_human(free)} free. Free "
            "some space or write elsewhere; if the estimate is wrong, pass "
            "--no-space-check."
        )
