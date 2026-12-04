"""Tests for `adata.util.staging`, the write-beside-then-rename helper.

Every command that writes a store goes through it, so its failure paths are
tested here directly rather than through each command.
"""

from __future__ import annotations

import os
import socket
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from adata.util import staging
from adata.util.staging import scratch_file, staged_outputs


def _names(directory: Path) -> list:
    return sorted(p.name for p in directory.iterdir())


def test_staging_replaces_an_existing_directory_rather_than_nesting_in_it(tmp_path):
    out = tmp_path / "out.zarr"
    out.mkdir()
    (out / "old").write_text("old")

    with staged_outputs([out]) as (temp,):
        temp.mkdir()
        (temp / "new").write_text("new")

    assert _names(out) == ["new"]
    assert _names(tmp_path) == ["out.zarr"]


def test_staging_moves_several_outputs_together(tmp_path):
    outs = [tmp_path / "a.h5ad", tmp_path / "b.h5ad"]
    with staged_outputs(outs) as temps:
        assert [t.suffix for t in temps] == [".h5ad", ".h5ad"]
        for temp in temps:
            temp.write_text(temp.name)

    assert [p.read_text() for p in outs] == ["a.adata-tmp.h5ad", "b.adata-tmp.h5ad"]


def test_a_failure_while_writing_keeps_the_existing_output(tmp_path):
    out = tmp_path / "out.h5ad"
    out.write_text("old")

    with pytest.raises(RuntimeError):
        with staged_outputs([out]) as (temp,):
            temp.write_text("half")
            raise RuntimeError("interrupted")

    assert out.read_text() == "old"
    assert _names(tmp_path) == ["out.h5ad"]


def test_a_leftover_backup_is_refused_not_deleted(tmp_path):
    """After a run killed mid-swap, the backup may be the only copy."""
    out = tmp_path / "out.h5ad"
    backup = tmp_path / "out.adata-old.h5ad"
    backup.write_text("the only copy")

    with pytest.raises(FileExistsError, match="adata-old"):
        with staged_outputs([out]):
            pytest.fail("the body must not run")

    assert backup.read_text() == "the only copy"


def test_a_leftover_temporary_is_refused(tmp_path):
    out = tmp_path / "out.h5ad"
    (tmp_path / "out.adata-tmp.h5ad").write_text("stale")

    with pytest.raises(FileExistsError, match="adata-tmp"):
        with staged_outputs([out]):
            pytest.fail("the body must not run")


def test_a_failed_swap_puts_back_the_outputs_already_swapped(tmp_path, monkeypatch):
    outs = [tmp_path / "a.h5ad", tmp_path / "b.h5ad"]
    for out in outs:
        out.write_text(f"old {out.stem}")

    real_rename = Path.rename

    def rename(self, target):
        if self.name == "b.adata-tmp.h5ad":
            raise OSError("disk full")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)

    with pytest.raises(OSError, match="disk full"):
        with staged_outputs(outs) as temps:
            for temp in temps:
                temp.write_text(f"new {temp.name}")

    assert [p.read_text() for p in outs] == ["old a", "old b"]
    assert _names(tmp_path) == ["a.h5ad", "b.h5ad"]


def test_a_zarr_store_named_without_the_suffix_stays_zarr(tmp_path):
    """`store.adata-tmp` would not exist yet, and so be opened as HDF5."""
    out = tmp_path / "store"
    out.mkdir()
    (out / "zarr.json").write_text("{}")

    with staged_outputs([out]) as (temp,):
        assert temp.suffix == ".zarr"
        temp.mkdir()
        (temp / "zarr.json").write_text('{"new": true}')

    assert (out / "zarr.json").read_text() == '{"new": true}'
    assert _names(tmp_path) == ["store"]


def test_a_directory_that_is_not_zarr_keeps_its_name(tmp_path):
    """An MTX output folder is a directory too, and must not be staged as Zarr."""
    out = tmp_path / "filtered_feature_bc_matrix"
    out.mkdir()
    (out / "matrix.mtx.gz").write_bytes(b"old")

    with staged_outputs([out]) as (temp,):
        assert temp.name == "filtered_feature_bc_matrix.adata-tmp"
        temp.mkdir()
        (temp / "matrix.mtx.gz").write_bytes(b"new")

    assert (out / "matrix.mtx.gz").read_bytes() == b"new"
    assert _names(tmp_path) == ["filtered_feature_bc_matrix"]


# ---------------------------------------------------------------------------
# F190: a swap that fails part way is put back by renaming


def _writable_again(directory: Path) -> None:
    for root, dirs, _ in os.walk(directory):
        for name in dirs:
            os.chmod(os.path.join(root, name), 0o755)


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="POSIX permissions, which root ignores",
)
def test_a_failed_swap_puts_back_an_output_whose_new_copy_cannot_be_deleted(tmp_path):
    """F190: the rollback deleted each swapped output before renaming its
    old copy back. A new Zarr store holding a read-only folder could not be
    deleted, and that error stopped the rollback: `a.zarr` was left half
    deleted with the old data stranded in `a.adata-old.zarr`, and the
    PermissionError replaced the error that failed the swap. The new copy
    is renamed aside now, which cannot fail half way."""
    first, second = tmp_path / "a.zarr", tmp_path / "b.h5ad"
    first.mkdir()
    (first / "zarr.json").write_text("old a")
    second.write_text("old b")

    try:
        with pytest.warns(UserWarning, match=r"Could not delete .*a\.adata-tmp\.zarr"):
            with pytest.raises(FileNotFoundError) as raised:
                with staged_outputs([first, second]) as (temp_a, _):
                    temp_a.mkdir()
                    (temp_a / "zarr.json").write_text("new a")
                    locked = temp_a / "locked"
                    locked.mkdir()
                    (locked / "chunk").write_text("x")
                    os.chmod(locked, stat.S_IRUSR | stat.S_IXUSR)
                    # b's temporary is never written, so its rename fails.
    finally:
        _writable_again(tmp_path)

    assert "b.adata-tmp.h5ad" in str(raised.value), "the swap's own error is raised"
    assert (first / "zarr.json").read_text() == "old a"
    assert second.read_text() == "old b"
    assert not (tmp_path / "a.adata-old.zarr").exists()
    assert not (tmp_path / "b.adata-old.h5ad").exists()


def test_a_rollback_step_that_fails_is_reported_and_the_rest_still_run(
    tmp_path, monkeypatch
):
    """F190: one step of the rollback failing stopped every step after it,
    and its error replaced the one that failed the swap. Now each step runs
    whatever became of the others, and the one that failed says where the
    old copy is."""
    outs = [tmp_path / "a.h5ad", tmp_path / "b.h5ad"]
    for out in outs:
        out.write_text(f"old {out.stem}")
    real_rename = Path.rename

    def rename(self, target):
        if self.name == "b.adata-tmp.h5ad":
            raise OSError("disk full")
        if self.name == "a.adata-old.h5ad":
            raise PermissionError(13, "Permission denied", str(self))
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.warns(UserWarning, match=r"old .*a\.h5ad' back .* at .*a\.adata-old\.h5ad"):
        with pytest.raises(OSError, match="disk full"):
            with staged_outputs(outs) as temps:
                for temp in temps:
                    temp.write_text(f"new {temp.name}")

    # b was put back; a's old copy is where the warning says.
    assert outs[1].read_text() == "old b"
    assert not outs[0].exists()
    assert (tmp_path / "a.adata-old.h5ad").read_text() == "old a"
    assert _names(tmp_path) == ["a.adata-old.h5ad", "b.h5ad"]


def test_a_new_output_that_was_swapped_in_is_taken_out_again(tmp_path, monkeypatch):
    """The rollback by renaming (F190) also takes out an output that did not
    exist before the run, when a later output's swap fails: renamed back to
    its temporary name, then deleted with the rest."""
    fresh, existing = tmp_path / "new.h5ad", tmp_path / "old.h5ad"
    existing.write_text("old")
    real_rename = Path.rename

    def rename(self, target):
        if self.name == "old.adata-tmp.h5ad":
            raise OSError("disk full")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(OSError, match="disk full"):
        with staged_outputs([fresh, existing]) as temps:
            for temp in temps:
                temp.write_text("new")

    assert _names(tmp_path) == ["old.h5ad"]
    assert existing.read_text() == "old"


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="POSIX permissions, which root ignores",
)
def test_a_temporary_that_cannot_be_deleted_keeps_the_failure_and_the_cleanup(tmp_path):
    """F190, on the write's own failure path: an error deleting one
    temporary replaced the failure being cleaned up after, and left the
    temporaries after it in place."""
    outs = [tmp_path / "a.zarr", tmp_path / "b.h5ad"]
    try:
        with pytest.warns(UserWarning, match=r"Could not delete .*a\.adata-tmp\.zarr"):
            with pytest.raises(RuntimeError, match="interrupted"):
                with staged_outputs(outs) as (temp_a, temp_b):
                    locked = temp_a / "locked"
                    locked.mkdir(parents=True)
                    (locked / "chunk").write_text("x")
                    os.chmod(locked, stat.S_IRUSR | stat.S_IXUSR)
                    temp_b.write_text("half")
                    raise RuntimeError("interrupted")
    finally:
        _writable_again(tmp_path)

    assert not (tmp_path / "b.adata-tmp.h5ad").exists()
    assert not outs[0].exists() and not outs[1].exists()


# ---------------------------------------------------------------------------
# F191: scratch is named after its output, so a killed run's is found


def test_scratch_is_named_after_the_output_beside_its_store(tmp_path):
    """F191: scratch was `.adata-<random>.<kind>-scratch.h5`, a name no
    later run could tie to an output. It is named after the output now,
    from the store being written or from another scratch file of it."""
    for store, expected in (
        (tmp_path / "out.adata-tmp.h5ad", "out.h5ad"),
        (tmp_path / "out.adata-tmp.zarr", "out.zarr"),
        (tmp_path / "plain.h5", "plain.h5"),
    ):
        scratch = scratch_file(store)
        assert scratch.parent == tmp_path
        assert scratch.name.startswith(f"{expected}.adata-scratch-"), scratch.name
        assert scratch.suffix == ".h5"
        inner = scratch_file(scratch)  # scratch beside scratch
        assert inner.name.startswith(f"{expected}.adata-scratch-"), inner.name
        assert inner != scratch
        scratch.unlink()
        inner.unlink()


def test_scratch_left_by_a_killed_run_is_named_with_the_rest(tmp_path):
    """F191: a run killed outright left its scratch, and the next run's
    refusal named only the temporary, so the scratch outlived the clean-up
    it asked for. Scratch of another output in the folder is not this
    one's, and does not block it."""
    out = tmp_path / "out.h5ad"
    (tmp_path / "out.adata-tmp.h5ad").write_text("partial")
    left = scratch_file(tmp_path / "out.adata-tmp.h5ad")
    others = [scratch_file(tmp_path / name) for name in
              ("out.adata-tmp.zarr", "out2.adata-tmp.h5ad")]

    with pytest.raises(FileExistsError) as raised:
        with staged_outputs([out]):
            pytest.fail("the body must not run")
    message = str(raised.value)
    assert "out.adata-tmp.h5ad" in message and left.name in message
    assert not any(other.name in message for other in others)

    for path in (tmp_path / "out.adata-tmp.h5ad", left):
        path.unlink()
    with staged_outputs([out]) as (temp,):
        temp.write_text("new")
    assert out.read_text() == "new"


# ---------------------------------------------------------------------------
# F192: one run at a time takes a dead run's lock over


def _dead_stamp() -> str:
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    return f"{socket.gethostname()} {gone.pid} {staging._pid_namespace()}\n"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process ids")
def test_a_lock_taken_over_is_held_by_one_run_only(tmp_path, monkeypatch):
    """F192: a run that had read the dead run's lock before another took it
    over renamed the new holder's fresh lock aside to check it; a third run
    claimed the empty path meanwhile, the late run's link back failed, and
    it deleted the fresh lock. Two runs then wrote one output. A takeover
    now reads the lock again under a guard of its own, and leaves a lock
    that is no longer the dead run's alone."""
    lock = staging.lock_for(tmp_path / "out.h5ad")
    stale = _dead_stamp()
    lock.write_text(stale)
    holder = staging._holder(lock)
    assert staging._dead(holder)

    held = staging._claim([lock])  # run A takes the dead run's lock over
    claimed = os.stat(lock).st_ino
    assert lock.read_text() != stale

    # Run B read the dead run's lock before A took it over, and run C
    # arrives while B reads the lock again: the window the old takeover
    # left the path empty in.
    third = []
    real_holder = staging._holder

    def holder_with_a_third_run(path):
        if not third:
            third.append(None)  # first, as run C reads the lock too
            try:
                third[0] = staging._claim([lock])
            except FileExistsError:
                pass
        return real_holder(path)

    monkeypatch.setattr(staging, "_holder", holder_with_a_third_run)
    assert staging._take_over(lock, holder) is False
    monkeypatch.setattr(staging, "_holder", real_holder)

    assert third == [None], "run C claimed the lock run A holds"
    assert os.stat(lock).st_ino == claimed, "run B replaced run A's lock"
    staging._release(held)
    assert _names(tmp_path) == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process ids")
def test_a_takeover_in_progress_elsewhere_is_left_to_finish(tmp_path):
    """F192: while another run holds the takeover guard, a dead run's lock
    is not touched: that run is about to replace it."""
    lock = staging.lock_for(tmp_path / "out.h5ad")
    lock.write_text(_dead_stamp())
    guard = staging._guard_for(lock)
    guard.write_text(staging._stamp().replace(str(os.getpid()), str(os.getppid())))

    with pytest.raises(FileExistsError) as raised:
        staging._claim([lock])
    assert lock.exists() and guard.exists()
    assert str(guard) not in str(raised.value), "a live guard is not reported as left"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process ids")
def test_a_takeover_guard_left_by_a_killed_run_is_named(tmp_path):
    """F192: a run killed in the few steps of a takeover leaves its guard,
    which would block every later takeover of that lock. It is never
    removed automatically, since that would reopen the race; the refusal
    names it beside the lock."""
    lock = staging.lock_for(tmp_path / "out.h5ad")
    lock.write_text(_dead_stamp())
    guard = staging._guard_for(lock)
    guard.write_text(_dead_stamp())

    with pytest.raises(FileExistsError) as raised:
        staging._claim([lock])
    message = str(raised.value)
    assert str(lock) in message and str(guard) in message
    assert lock.exists() and guard.exists()

    guard.unlink()
    held = staging._claim([lock])
    assert staging._holder(lock)[1] == os.getpid()
    staging._release(held)
    assert _names(tmp_path) == []
