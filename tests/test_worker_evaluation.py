"""Tests for confirmed failure handling in the worker evaluation runner."""

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal

import pytest

from cocoonet import _worker_evaluation
from cocoonet._contracts.failure import FailureScope
from cocoonet._contracts.identity import AttemptId, FoldId, ModelId, ParentId, WorkerId
from cocoonet._contracts.state import AttemptStatus, StopReason
from cocoonet._storage.execution_state import ExecutionStateRecord, load_execution_state, replace_execution_state
from cocoonet._storage.logging import LogChannel, decode_structured_log_record
from cocoonet._storage.paths import (
    build_worker_parent_storage_layout,
    build_worker_storage_layout,
    worker_bundle_publication_paths,
)
from cocoonet._storage.publication import StorageError
from cocoonet._worker_control import WorkerAttemptStoppedError, WorkerControl
from cocoonet._worker_resources import WorkerResourceMonitor


@pytest.mark.parametrize(
    ("kind", "scope", "status"),
    [
        ("boundary_crash", FailureScope.WORKER_PROCESS, AttemptStatus.ATTEMPT_FAILED),
        ("sandbox_violation", FailureScope.FIT_PREDICTION, AttemptStatus.RUNNING),
        (None, None, AttemptStatus.RUNNING),
    ],
)
def test_run_worker_evaluation_attempt_records_only_confirmed_faults(
    tmp_path: Path,
    kind: Literal["sandbox_violation", "boundary_crash"] | None,
    scope: FailureScope | None,
    status: AttemptStatus,
) -> None:
    """Persist confirmed faults while ordinary timeouts carry no fault classification."""
    layout = build_worker_storage_layout(tmp_path)
    state = ExecutionStateRecord(
        parent_id=ParentId("0123456789abcdef"),
        worker_id=WorkerId("worker"),
        model_label="model",
        model_id=ModelId("1"),
        attempt_id=AttemptId("attempt"),
        attempt_status=AttemptStatus.RUNNING,
    )
    parent = build_worker_parent_storage_layout(layout, state.parent_id)
    parent.parent_root.mkdir(parents=True)
    bundle = worker_bundle_publication_paths(parent, state.model_id)
    monitor = WorkerResourceMonitor(disk_path=tmp_path, memory_reserve_pct=1.0, disk_reserve_pct=1.0)
    reservations: dict[AttemptId, int] = {}
    session_marker = parent.parent_root / "session"

    async def start(cpu_limit: int) -> None:
        """Open the test session for the reserved CPU quota."""
        session_marker.write_text(str(cpu_limit), encoding="utf-8")

    async def invoke(request: bytes) -> bytes:
        """Supply explicit fault evidence or an unclassified timeout."""
        assert request == b"predict"
        assert session_marker.read_text(encoding="utf-8") == "1"
        if kind is None:
            raise TimeoutError("Invocation deadline expired.")
        try:
            raise RuntimeError("Boundary diagnostic.")
        except RuntimeError as error:
            raise _worker_evaluation.ConfirmedBoundaryFaultError(
                kind, "prediction", error, fold_id=FoldId("2")
            ) from error

    async def close() -> None:
        """Close the session before its CPU reservation is released."""
        assert reservations == {state.attempt_id: 1}
        session_marker.unlink()

    async def evaluate(staging: Path, request: Callable[[bytes], Awaitable[bytes]]) -> bytes:
        """Route one fold request through the real session supervisor."""
        assert staging == bundle.staging
        return await request(b"predict")

    async def exercise() -> tuple[ExecutionStateRecord, ...]:
        """Run one staged attempt and reload its published status."""
        await replace_execution_state(parent.execution_state_csv, (state,))
        expected_error = TimeoutError if kind is None else _worker_evaluation.ConfirmedBoundaryFaultError
        with pytest.raises(expected_error):
            await _worker_evaluation.run_worker_evaluation_attempt(
                layout,
                state,
                WorkerControl(),
                monitor,
                start,
                evaluate,
                invoke,
                close,
                reservations=reservations,
                requested_cpus=1,
                poll_interval_s=60.0,
                grace_period_s=0.0,
            )
        return await load_execution_state(parent.execution_state_csv)

    (stored_state,) = asyncio.run(exercise())
    assert stored_state.attempt_status is status
    assert reservations == {}
    assert not session_marker.exists()
    assert not bundle.final.exists()

    error_log = bundle.staging / "logs" / "worker_error.log"
    if scope is None:
        assert not error_log.exists()
    else:
        record = decode_structured_log_record(error_log.read_bytes())
        assert record.failure is not None
        assert record.failure.scope is scope
        assert record.failure.context.attempt_id == state.attempt_id
        assert record.failure.context.fold_id == FoldId("2")
        assert "RuntimeError: Boundary diagnostic." in record.failure.traceback


class _ExhaustingMonitor(WorkerResourceMonitor):
    """Report live headroom for admission, then exhausted memory on watchdog polls."""

    def __init__(self, disk_path: Path) -> None:
        """Initialize a monitor that exhausts memory after its first sample."""
        super().__init__(disk_path=disk_path, memory_reserve_pct=1.0, disk_reserve_pct=1.0)
        self._admitted = False

    def sample(self) -> tuple[int, tuple[int, int, int], tuple[int, int, int]]:
        """Return live headroom for admission, then exhausted memory for the watchdog."""
        cpus, (mem_total, mem_avail, mem_above), disk = super().sample()
        if not self._admitted:
            self._admitted = True
            return cpus, (mem_total, mem_avail, mem_above), disk
        return cpus, (mem_total, 0, 0), disk


@pytest.mark.parametrize("outcome", ["finished", "stopped", "exhausted"])
def test_run_worker_evaluation_attempt_logs_worker_system_events(  # noqa: C901
    tmp_path: Path,
    outcome: Literal["finished", "stopped", "exhausted"],
) -> None:
    """Record worker-wide lifecycle, stop, and resource-exhaustion events in sys_logs."""
    layout = build_worker_storage_layout(tmp_path)
    state = ExecutionStateRecord(
        parent_id=ParentId("0123456789abcdef"),
        worker_id=WorkerId("worker"),
        model_label="model",
        model_id=ModelId("1"),
        attempt_id=AttemptId("attempt"),
        attempt_status=AttemptStatus.RUNNING,
    )
    parent = build_worker_parent_storage_layout(layout, state.parent_id)
    parent.parent_root.mkdir(parents=True)
    control = WorkerControl()
    monitor: WorkerResourceMonitor = (
        _ExhaustingMonitor(tmp_path)
        if outcome == "exhausted"
        else WorkerResourceMonitor(disk_path=tmp_path, memory_reserve_pct=1.0, disk_reserve_pct=1.0)
    )
    reservations: dict[AttemptId, int] = {}

    async def start(_: int) -> None:
        """Accept the reserved CPU quota."""

    async def invoke(request: bytes) -> bytes:
        """Echo the request payload."""
        return request

    async def close() -> None:
        """Release the test session."""

    async def evaluate(_: Path, request: Callable[[bytes], Awaitable[bytes]]) -> bytes:
        """Complete, trigger a cooperative stop, or wait for resource exhaustion."""
        if outcome == "stopped":
            control.request_stop(StopReason.PARENT_INTERRUPTED)
        elif outcome == "exhausted":
            await asyncio.sleep(60.0)
        return await request(b"predict")

    async def exercise() -> tuple[bytes | None, tuple[Literal["memory", "disk"], ...]] | None:
        """Run one evaluation attempt under the selected outcome."""
        await replace_execution_state(parent.execution_state_csv, (state,))
        call = _worker_evaluation.run_worker_evaluation_attempt(
            layout,
            state,
            control,
            monitor,
            start,
            evaluate,
            invoke,
            close,
            reservations=reservations,
            requested_cpus=1,
            poll_interval_s=0.01 if outcome == "exhausted" else 60.0,
            grace_period_s=0.0,
        )
        if outcome == "stopped":
            with pytest.raises(WorkerAttemptStoppedError):
                await call
            return None
        return await call

    result = asyncio.run(exercise())
    running_log = layout.sys_logs / "worker_system_running.log"
    error_log = layout.sys_logs / "worker_system_error.log"
    running_records = tuple(
        decode_structured_log_record(line) for line in running_log.read_bytes().splitlines(keepends=True)
    )

    if outcome == "finished":
        assert result == (b"predict", ())
        assert tuple(record.event for record in running_records) == ("attempt_started", "attempt_finished")
        assert all(record.channel is LogChannel.RUNNING for record in running_records)
        assert not error_log.exists()
    elif outcome == "stopped":
        assert result is None
        assert tuple(record.event for record in running_records) == ("attempt_started", "attempt_stopped")
        assert running_records[1].attributes == (("stop_reason", "parent_interrupted"),)
        assert not error_log.exists()
    else:
        assert result == (None, ("memory",))
        assert tuple(record.event for record in running_records) == ("attempt_started",)
        error_record = decode_structured_log_record(error_log.read_bytes())
        assert error_record.channel is LogChannel.ERROR
        assert error_record.event == "worker_resource_exhausted"
        assert error_record.attributes == (("memory_exhausted", True), ("disk_exhausted", False))
        (stored_state,) = asyncio.run(load_execution_state(parent.execution_state_csv))
        assert stored_state.attempt_status is AttemptStatus.ATTEMPT_FAILED


def test_persist_attempt_status_handles_concurrent_sibling_row_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry cleanly when another attempt updates a sibling row in execution_state.csv."""
    state_csv = tmp_path / "execution_state.csv"
    row_one = ExecutionStateRecord(
        parent_id=ParentId("0123456789abcdef"),
        worker_id=WorkerId("wrk001"),
        model_label="m1",
        model_id=ModelId("1"),
        attempt_id=AttemptId("1"),
        attempt_status=AttemptStatus.RUNNING,
    )
    row_two = ExecutionStateRecord(
        parent_id=ParentId("0123456789abcdef"),
        worker_id=WorkerId("wrk001"),
        model_label="m2",
        model_id=ModelId("2"),
        attempt_id=AttemptId("2"),
        attempt_status=AttemptStatus.RUNNING,
    )
    row_two_done = ExecutionStateRecord(
        parent_id=row_two.parent_id,
        worker_id=row_two.worker_id,
        model_label=row_two.model_label,
        model_id=row_two.model_id,
        attempt_id=row_two.attempt_id,
        attempt_status=AttemptStatus.ATTEMPT_FINISHED_WITHOUT_ERROR,
    )
    real_replace = _worker_evaluation.replace_execution_state
    injected_race = False

    async def racing_replace(
        path: Path,
        records: tuple[ExecutionStateRecord, ...],
        /,
        *,
        expected_records: tuple[ExecutionStateRecord, ...] = (),
    ) -> None:
        """Mutate sibling row_two once before delegating to replace_execution_state."""
        nonlocal injected_race
        if not injected_race:
            injected_race = True
            await real_replace(path, (row_one, row_two_done), expected_records=(row_two,))
        await real_replace(path, records, expected_records=expected_records)

    async def exercise() -> tuple[ExecutionStateRecord, ...]:
        """Persist row_one transition across an external sibling update and concurrent transitions."""
        await replace_execution_state(state_csv, (row_one, row_two))
        monkeypatch.setattr(_worker_evaluation, "replace_execution_state", racing_replace)
        await _worker_evaluation._persist_attempt_status(state_csv, row_one, AttemptStatus.ATTEMPT_FAILED)
        return await load_execution_state(state_csv)

    persisted = asyncio.run(exercise())
    assert injected_race is True
    assert persisted[0].attempt_status is AttemptStatus.ATTEMPT_FAILED
    assert persisted[1].attempt_status is AttemptStatus.ATTEMPT_FINISHED_WITHOUT_ERROR


def test_run_worker_evaluation_attempt_persists_failed_status_even_if_diagnostic_log_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transition execution_state.csv to ATTEMPT_FAILED even when log_execution_failure raises."""
    layout = build_worker_storage_layout(tmp_path)
    state = ExecutionStateRecord(
        parent_id=ParentId("0123456789abcdef"),
        worker_id=WorkerId("wrk001"),
        model_label="model",
        model_id=ModelId("1"),
        attempt_id=AttemptId("1"),
        attempt_status=AttemptStatus.RUNNING,
    )
    parent = build_worker_parent_storage_layout(layout, state.parent_id)
    parent.parent_root.mkdir(parents=True)
    monitor = WorkerResourceMonitor(disk_path=tmp_path, memory_reserve_pct=1.0, disk_reserve_pct=1.0)

    async def start(_: int) -> None:
        """Accept the reserved CPU quota."""

    async def invoke(_: bytes) -> bytes:
        """Simulate a confirmed boundary crash."""
        raise _worker_evaluation.ConfirmedBoundaryFaultError("boundary_crash", "invocation", RuntimeError("crashed"))

    async def close() -> None:
        """Release the session."""

    async def evaluate(_: Path, request: Callable[[bytes], Awaitable[bytes]]) -> bytes:
        """Send one invocation through the supervisor."""
        return await request(b"fit")

    async def failing_log(*args: object, **kwargs: object) -> None:
        """Simulate an attempt-log storage error."""
        raise StorageError("Diagnostic log write failed.")

    async def exercise() -> tuple[ExecutionStateRecord, ...]:
        """Run one crashing attempt with a failing diagnostic log and reload persisted state."""
        await replace_execution_state(parent.execution_state_csv, (state,))
        monkeypatch.setattr(_worker_evaluation, "log_execution_failure", failing_log)
        with pytest.raises(StorageError, match="Diagnostic log write failed"):
            await _worker_evaluation.run_worker_evaluation_attempt(
                layout,
                state,
                WorkerControl(),
                monitor,
                start,
                evaluate,
                invoke,
                close,
                reservations={},
                requested_cpus=1,
                poll_interval_s=60.0,
                grace_period_s=0.0,
            )
        return await load_execution_state(parent.execution_state_csv)

    (stored_state,) = asyncio.run(exercise())
    assert stored_state.attempt_status is AttemptStatus.ATTEMPT_FAILED
