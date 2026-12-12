"""Worker order, input consumption and shared memory reservations."""

from contextlib import closing
import re
import threading

import pytest
from typer.testing import CliRunner

from adata.util import workers

runner = CliRunner()


def _out(result):
    return " ".join(re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", result.output).split())


@pytest.fixture(autouse=True)
def cpus(monkeypatch):
    monkeypatch.setattr(workers, "available_cpus", lambda: 16)
    monkeypatch.delenv("ADATA_THREADS", raising=False)


def test_the_cli_count_wins_over_the_environment(monkeypatch):
    monkeypatch.setenv("ADATA_THREADS", "4")
    assert workers.thread_count() == 4
    assert workers.thread_count(2) == 2
    monkeypatch.delenv("ADATA_THREADS")
    assert workers.thread_count() == 8
    assert workers.thread_count(32) == 16


@pytest.mark.parametrize("value", ["zero", "0", "-2", "1.5", "1e3", 1.5, True])
def test_an_invalid_requested_count_is_refused(value):
    with pytest.raises(ValueError, match="must be"):
        workers.thread_count(value)


def test_affinity_and_scheduler_allocations_limit_the_count(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(workers.os, "sched_getaffinity", lambda _: {1, 2, 3, 4}, raising=False)
    monkeypatch.setenv("LSB_DJOB_NUMPROC", "3")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    assert workers.available_cpus() == 2
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "unknown")
    assert workers.available_cpus() == 3
    monkeypatch.delattr(workers.os, "sched_getaffinity")
    monkeypatch.setattr(workers.os, "process_cpu_count", lambda: 1, raising=False)
    assert workers.available_cpus() == 1


def test_a_capped_request_is_reported_and_a_finished_run_is_restored():
    messages = []
    with workers.configure(32, report=messages.append) as run:
        assert workers.count() == 16
        assert run._pool is None
    assert workers.count() == 1
    assert messages == ["Using 16 worker threads, limited by the CPUs available to this job."]


def test_one_worker_runs_on_the_callers_thread():
    with workers.configure(1) as run:
        result = list(workers.ordered_map(lambda _: threading.get_ident(), range(3), task_bytes=1))
        assert result == [threading.get_ident()] * 3
        assert run._pool is None


def test_results_stay_in_input_order_when_a_later_task_finishes_first():
    later = threading.Event()

    def work(i):
        if i == 0:
            assert later.wait(5)
        else:
            later.set()
        return i

    with workers.configure(2):
        assert list(workers.ordered_map(work, range(10), task_bytes=1)) == list(range(10))


def test_the_byte_budget_limits_consumption_before_the_iterator_is_read():
    seen = []

    def items():
        for i in range(20):
            seen.append(i)
            yield i

    with workers.configure(4, byte_budget=10) as run:
        with closing(workers.ordered_map(lambda i: i, items(), task_bytes=4)) as output:
            assert next(output) == 0
            assert seen == [0, 1]
            assert run.reserved == 8
            assert next(output) == 1
            assert seen == [0, 1, 2]
        assert run.reserved == 0


def test_a_window_bounds_even_tiny_tasks():
    seen = []

    def items():
        for i in range(20):
            seen.append(i)
            yield i

    with workers.configure(4):
        with closing(workers.ordered_map(abs, items(), task_bytes=1, window=2)) as output:
            assert next(output) == 0
            assert seen == [0, 1]


def test_overlapping_maps_share_the_allowance_without_waiting_on_each_other():
    with workers.configure(2, byte_budget=8) as run:
        with closing(workers.ordered_map(abs, range(8), task_bytes=4)) as outer:
            assert next(outer) == 0
            assert run.reserved == 8
            got = list(workers.ordered_map(lambda _: threading.get_ident(), range(3), task_bytes=4))
            assert got == [threading.get_ident()] * 3
            assert run.reserved == 8
        assert run.reserved == 0


def test_a_task_larger_than_the_allowance_runs_inline():
    with workers.configure(4, byte_budget=8) as run:
        got = list(workers.ordered_map(lambda _: threading.get_ident(), [1, 2], task_bytes=9))
        assert got == [threading.get_ident()] * 2
        assert run.reserved == 0
        assert run._pool is None


@pytest.mark.parametrize("failure", [ValueError, KeyboardInterrupt, SystemExit])
def test_a_worker_failure_releases_the_queue_and_reaches_the_caller(failure):
    def work(i):
        if i == 0:
            raise failure("failed task")
        return i

    with workers.configure(2, byte_budget=8) as run:
        with pytest.raises(failure, match="failed task"):
            list(workers.ordered_map(work, range(8), task_bytes=4))
        assert run.reserved == 0
        assert list(workers.ordered_map(abs, [-1], task_bytes=4)) == [1]


def test_an_input_failure_releases_reservations():
    def items():
        yield 1
        raise ValueError("failed read")

    with workers.configure(2) as run:
        with pytest.raises(ValueError, match="failed read"):
            list(workers.ordered_map(abs, items(), task_bytes=4))
        assert run.reserved == 0


def test_a_worker_cannot_start_another_pool():
    def work(_):
        with workers.configure(2):
            pass

    with workers.configure(2):
        with pytest.raises(RuntimeError, match="another worker pool"):
            list(workers.ordered_map(work, [1], task_bytes=1))


def test_a_nested_run_restores_the_outer_configuration():
    with workers.configure(4):
        with workers.configure(2):
            assert workers.count() == 2
        assert workers.count() == 4
    assert workers.count() == 1


def test_each_cli_invocation_owns_and_closes_its_workers(tmp_path, monkeypatch):
    from adata import cli

    source = tmp_path / "input.h5ad"
    source.touch()
    seen = []

    def subset(**kwargs):
        seen.append(workers.count())
        assert list(workers.ordered_map(abs, [-1, -2], task_bytes=8)) == [1, 2]

    monkeypatch.setattr(cli, "subset_h5ad", subset)
    args = ["subset", str(source), "-o", str(tmp_path / "out.h5ad"), "--obs-query", "score > 1"]
    for count in [4, 1]:
        result = runner.invoke(cli.app, args + ["--threads", str(count)])
        assert result.exit_code == 0, _out(result)
        assert workers.count() == 1
    assert seen == [4, 1]


def test_invalid_environment_threads_are_refused_before_the_command(tmp_path, monkeypatch):
    from adata import cli

    source = tmp_path / "input.h5ad"
    source.touch()
    monkeypatch.setenv("ADATA_THREADS", "zero")
    monkeypatch.setattr(cli, "subset_h5ad", lambda **_: pytest.fail("command ran"))
    result = runner.invoke(cli.app, ["subset", str(source), "--obs-query", "score > 1"])
    assert result.exit_code != 0
    assert "integer" in _out(result)
    assert workers.count() == 1


def _subset_seeing_the_count(tmp_path, monkeypatch, seen):
    from adata import cli

    source = tmp_path / "input.h5ad"
    source.touch()
    monkeypatch.setattr(cli, "subset_h5ad", lambda **_: seen.append(workers.count()))
    return cli, ["subset", str(source), "-o", str(tmp_path / "out.h5ad"), "--obs-query", "score > 1"]


@pytest.mark.parametrize("value,expected", [("", 8), (" ", 8), ("+4", 4), ("04", 4), (" 4 ", 4)])
def test_blank_and_signed_counts_mean_the_same_from_every_source(tmp_path, monkeypatch, value, expected):
    """`ADATA_THREADS=` failed every command offering --threads: click took
    it for unset, then the worker setup read the variable again and refused
    it. And `+4` or `04` passed click but not the library's own parser."""
    assert workers.thread_count(value) == expected
    monkeypatch.setenv("ADATA_THREADS", value)
    assert workers.thread_count() == expected
    with workers.configure() as run:
        assert run.threads == expected
    seen = []
    cli, args = _subset_seeing_the_count(tmp_path, monkeypatch, seen)
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, _out(result)
    monkeypatch.delenv("ADATA_THREADS")
    result = runner.invoke(cli.app, args + ["--threads", value])
    assert result.exit_code == 0, _out(result)
    assert seen == [expected, expected]


def test_a_failed_parse_after_threads_leaves_no_run(tmp_path, monkeypatch):
    """The run was entered in --threads' callback and left on the context's
    close; when a later option failed, click never closed that context, and
    the run stayed current for as long as the traceback lived (a CliRunner
    result keeps it), so later commands ran with its workers."""
    cli, args = _subset_seeing_the_count(tmp_path, monkeypatch, [])
    result = runner.invoke(cli.app, args + ["--threads", "4", "--chunk", "0"])
    assert result.exit_code == 2
    assert result.exc_info is not None  # the traceback, and its frames, still alive
    assert workers.count() == 1
    assert workers._CURRENT.get() is None
    assert not [t for t in threading.enumerate() if t.name.startswith("adata-work")]
