"""Worker-side orchestration for one evaluation attempt."""

import errno
from asyncio import AbstractEventLoop, Lock, get_running_loop, to_thread
from collections.abc import Awaitable, Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Literal
from uuid import uuid4
from weakref import WeakKeyDictionary

from cocoonet._contracts.execution import ConfirmedBoundaryFaultError
from cocoonet._contracts.failure import TraceContext
from cocoonet._contracts.identity import AttemptId, FailureId
from cocoonet._contracts.state import AttemptStatus
from cocoonet._execution_data import classify_execution_failure, log_execution_failure
from cocoonet._storage.execution_state import ExecutionStateRecord, load_execution_state, replace_execution_state
from cocoonet._storage.paths import (
    WorkerStorageLayout,
    build_worker_parent_storage_layout,
    resolve_physical_path,
    worker_bundle_publication_paths,
)
from cocoonet._storage.publication import StorageError
from cocoonet._worker_control import (
    WorkerAttemptStoppedError,
    WorkerControl,
    log_worker_attempt_lifecycle,
    log_worker_resource_exhaustion,
    run_worker_session_attempt,
)
from cocoonet._worker_resources import WorkerResourceMonitor

_MAX_STATE_TRANSITION_ATTEMPTS = 8
_STATE_TRANSITION_LOCKS: WeakKeyDictionary[AbstractEventLoop, dict[Path, Lock]] = WeakKeyDictionary()


def _state_transition_lock(state_csv: Path) -> Lock:
    """Return the event-loop-local lock serializing worker state transitions for one file."""
    loop = get_running_loop()
    locks = _STATE_TRANSITION_LOCKS.setdefault(loop, {})
    key = resolve_physical_path(state_csv)
    lock = locks.get(key)
    if lock is None:
        lock = Lock()
        locks[key] = lock
    return lock


async def _persist_attempt_status(
    state_csv: Path,
    state: ExecutionStateRecord,
    status: AttemptStatus,
) -> None:
    """Atomically transition one current execution-state row while tolerating concurrent sibling updates."""
    async with _state_transition_lock(state_csv):
        for attempt_number in range(_MAX_STATE_TRANSITION_ATTEMPTS):
            rows = await load_execution_state(state_csv)
            if state not in rows:
                raise ValueError(f"Execution-state revision is stale for attempt {state.attempt_id!r}.")
            revised = tuple(replace(state, attempt_status=status) if row == state else row for row in rows)
            try:
                await replace_execution_state(state_csv, revised, expected_records=(state,))
                return
            except ValueError:
                # Retry only if a sibling row changed concurrently while our target row is still intact.
                if attempt_number + 1 >= _MAX_STATE_TRANSITION_ATTEMPTS:
                    raise
                refreshed = await load_execution_state(state_csv)
                if state not in refreshed:
                    raise


async def _record_confirmed_fault(
    bundle: Path,
    state_csv: Path,
    state: ExecutionStateRecord,
    fault: ConfirmedBoundaryFaultError,
) -> None:
    """Record a confirmed fault diagnostic and ensure any terminal attempt status is persisted."""
    _, status = classify_execution_failure(fault.kind)
    try:
        await log_execution_failure(
            bundle,
            fault.kind,
            fault.error,
            failure_id=FailureId(uuid4().hex),
            context=TraceContext(
                stage=fault.stage,
                parent_id=state.parent_id,
                model_id=state.model_id,
                attempt_id=state.attempt_id,
                worker_id=state.worker_id,
                fold_id=fault.fold_id,
            ),
        )
    except (OSError, StorageError) as log_error:
        # Persist terminal attempt status even if writing attempt diagnostics fails.
        if status is not None:
            try:
                await _persist_attempt_status(state_csv, state, status)
            except (OSError, StorageError) as state_error:
                log_error.add_note(f"Failed to persist attempt status {status.value!r}: {state_error!r}")
        raise
    if status is not None:
        await _persist_attempt_status(state_csv, state, status)


async def run_worker_evaluation_attempt[Result](
    layout: WorkerStorageLayout,
    state: ExecutionStateRecord,
    control: WorkerControl,
    monitor: WorkerResourceMonitor,
    start_attempt: Callable[[int], Awaitable[None]],
    evaluate: Callable[[Path, Callable[[bytes], Awaitable[bytes]]], Awaitable[Result]],
    invoke: Callable[[bytes], Awaitable[bytes]],
    close_boundary: Callable[[], Awaitable[None]],
    *,
    reservations: dict[AttemptId, int],
    requested_cpus: int,
    poll_interval_s: float,
    grace_period_s: float,
) -> tuple[Result | None, tuple[Literal["memory", "disk"], ...]]:
    """Run a worker evaluation and record confirmed faults in its staged bundle.

    Parameters
    ----------
    layout : WorkerStorageLayout
        Managed storage for the worker owning the attempt.
    state : ExecutionStateRecord
        Current persisted RUNNING row, including the assigned worker.
    control : WorkerControl
        Cooperative stop state for this attempt.
    monitor : WorkerResourceMonitor
        Worker reserve monitor used by the session supervisor.
    start_attempt, invoke, close_boundary : callable
        Boundary startup, request exchange, and shutdown operations.
    evaluate : callable
        Evaluation receiving the staged bundle and the stop-aware request function.
    reservations : dict
        Worker-owned pending and active CPU reservations.
    requested_cpus : int
        Logical CPU quota requested for the attempt.
    poll_interval_s : float
        Delay between watchdog observations in seconds.
    grace_period_s : float
        Delay before force-closing a stopped invocation in seconds.

    Returns
    -------
    tuple
        Supervisor result and any exhausted worker reserves.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the attempt row is invalid or stale, or supervision settings are invalid.
    WorkerAttemptStoppedError
        After the observed cooperative stop is recorded in the worker system log.
    ConfirmedBoundaryFaultError
        After the fault is recorded and any immediate attempt status is applied.
    OSError, StorageError
        If the staging directory, log, or state cannot be accessed or written.

    Notes
    -----
    The staging directory must be available for a new attempt. The caller
    owns result publication. The session supervisor owns boundary cleanup and
    CPU reservations. Worker-wide lifecycle and resource-exhaustion events are
    recorded under ``sys_logs/``, while confirmed boundary faults remain in
    the attempt-scoped log. Other supervision and evaluation errors propagate.

    Node usage scope: Worker - Owns the staged bundle and confirmed-fault status for one evaluation.
    """
    if state.attempt_status is not AttemptStatus.RUNNING or state.worker_id is None:
        raise ValueError("Worker evaluation requires an assigned RUNNING attempt.")

    parent = build_worker_parent_storage_layout(layout, state.parent_id)
    if state not in await load_execution_state(parent.execution_state_csv):
        raise ValueError("Worker evaluation requires the current execution-state row.")
    bundle = worker_bundle_publication_paths(parent, state.model_id).staging
    await to_thread((bundle / "logs").mkdir, parents=True)
    await to_thread(layout.sys_logs.mkdir, parents=True, exist_ok=True)
    await log_worker_attempt_lifecycle(layout, state.worker_id, "attempt_started")

    # The supervisor handles cleanup before the runner records an escaping fault or stop.
    try:
        result, exhausted = await run_worker_session_attempt(
            control,
            monitor,
            start_attempt,
            partial(evaluate, bundle),
            invoke,
            close_boundary,
            reservations=reservations,
            attempt_id=state.attempt_id,
            requested_cpus=requested_cpus,
            poll_interval_s=poll_interval_s,
            grace_period_s=grace_period_s,
        )
    except WorkerAttemptStoppedError:
        await control.log_observed_stop(layout, state.worker_id)
        raise
    except ConfirmedBoundaryFaultError as fault:
        await _record_confirmed_fault(bundle, parent.execution_state_csv, state, fault)
        raise
    if exhausted:
        await log_worker_resource_exhaustion(layout, state.worker_id, exhausted)
        # Keep disk-full fallback intact if persisting the terminal status fails with ENOSPC.
        try:
            await _persist_attempt_status(parent.execution_state_csv, state, AttemptStatus.ATTEMPT_FAILED)
        except (OSError, StorageError) as state_error:
            cause = state_error.__cause__ if isinstance(state_error, StorageError) else state_error
            if not (isinstance(cause, OSError) and cause.errno == errno.ENOSPC):
                raise
    else:
        await log_worker_attempt_lifecycle(layout, state.worker_id, "attempt_finished")
    return result, exhausted
