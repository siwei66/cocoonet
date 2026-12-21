"""Worker-local supervision of execution attempts."""

from asyncio import FIRST_COMPLETED, Event, Task, create_task, gather, sleep, wait
from collections.abc import Awaitable, Callable
from functools import partial
from math import isfinite
from time import time_ns
from typing import Literal

from cocoonet._contracts.failure import TraceContext
from cocoonet._contracts.identity import AttemptId, WorkerId
from cocoonet._contracts.state import StopDisposition, StopReason, StopStatus
from cocoonet._storage.logging import LogChannel, StructuredLogRecord, append_worker_log
from cocoonet._storage.metadata import NodeRole
from cocoonet._storage.paths import WorkerStorageLayout
from cocoonet._worker_resources import (
    WorkerResourceMonitor,
    enforce_worker_resource_limits,
    reserve_worker_attempt_cpus,
    start_worker_attempt,
)


class WorkerAttemptStoppedError(RuntimeError):
    """Signal that the worker observed a cooperative stop for an attempt.

    Notes
    -----
    Read the controlling WorkerControl's stop disposition for the reason.

    Node usage scope: Worker - Unwinds session requests after an observed cooperative stop.
    """


class WorkerControl:
    """Own cooperative stop state for one worker attempt.

    Notes
    -----
    Use one instance per attempt and call it from the supervisor's event
    loop. The supervisor applies the stop before acknowledging it here.

    Node usage scope: Worker - Tracks one attempt's cooperative stop state.
    """

    def __init__(self) -> None:
        """Initialize the attempt with no cooperative stop request."""
        self._stop = StopDisposition(status=StopStatus.NONE, reason=None)
        self._stop_requested = Event()

    @property
    def stop_disposition(self) -> StopDisposition:
        """Return the current immutable cooperative stop disposition.

        Returns
        -------
        StopDisposition
            Current state and reason, when applicable.

        Notes
        -----
        Node usage scope: Worker - Exposes the current attempt stop state.
        """
        return self._stop

    def request_stop(self, reason: StopReason) -> None:
        """Record the first cooperative stop request for the attempt.

        Parameters
        ----------
        reason : StopReason
            Reason supplied with the authenticated stop request.

        Raises
        ------
        TypeError
            If the reason has an incorrect runtime type.

        Notes
        -----
        Repeated requests preserve the first accepted reason and the
        current status.

        Node usage scope: Worker - Records a request for the supervisor to apply.
        """
        if self._stop.status is StopStatus.NONE:
            self._stop = StopDisposition(status=StopStatus.REQUESTED, reason=reason)
            self._stop_requested.set()

    def acknowledge_stop(self) -> None:
        """Mark the request observed after the supervisor has applied it.

        Raises
        ------
        RuntimeError
            If the attempt has no pending or observed stop request.

        Notes
        -----
        Call after active processing or unnecessary pending handling has
        ended. Repeated acknowledgments preserve the observed disposition.

        Node usage scope: Worker - Records that the cooperative stop has taken effect.
        """
        reason = self._stop.reason
        if reason is None:
            raise RuntimeError("Cannot acknowledge a stop before it is requested.")
        if self._stop.status is StopStatus.REQUESTED:
            self._stop = StopDisposition(status=StopStatus.OBSERVED, reason=reason)

    async def invoke_boundary(self, invoke: Callable[[bytes], Awaitable[bytes]], request: bytes, /) -> bytes:
        """Invoke a boundary operation when the attempt can continue.

        Parameters
        ----------
        invoke : callable
            Operation on the attempt's started execution boundary.
        request : bytes
            Encoded request frame for the operation.

        Returns
        -------
        bytes
            Encoded reply frame from the boundary.

        Raises
        ------
        TypeError
            If an argument has an incorrect runtime type.
        RuntimeError
            If a cooperative stop is pending or observed.

        Notes
        -----
        The supervisor serializes calls. A stop received during an
        invocation is checked before the next invocation. Boundary
        errors propagate to the supervisor.

        Node usage scope: Worker - Gates new boundary invocations on cooperative stop state.
        """
        if self._stop.status is not StopStatus.NONE:
            raise RuntimeError("Worker attempt has a cooperative stop request.")
        return await invoke(request)

    async def apply_pending_stop(self, close_boundary: Callable[[], Awaitable[None]], /) -> bool:
        """Apply and acknowledge a pending cooperative stop.

        Parameters
        ----------
        close_boundary : callable
            Shutdown operation for the attempt's execution boundary.

        Returns
        -------
        bool
            Whether this call applied a pending stop.

        Raises
        ------
        TypeError
            If the shutdown operation has an incorrect runtime type.

        Notes
        -----
        The supervisor calls this between invocations. Shutdown errors
        propagate and leave the request pending. Acknowledgment follows
        successful shutdown.

        Node usage scope: Worker - Applies a stop at a cooperative boundary.
        """
        if self._stop.status is not StopStatus.REQUESTED:
            return False

        await close_boundary()
        self.acknowledge_stop()
        return True

    async def wait_for_stop_request(self) -> StopDisposition:
        """Wait until the attempt receives a cooperative stop request.

        Returns
        -------
        StopDisposition
            Current disposition once a request exists. A request already
            acknowledged is returned with its observed status.

        Notes
        -----
        The notification remains set for this attempt. Waiting does not
        advance the stop disposition.

        Node usage scope: Worker - Wakes the supervisor when a cooperative stop is requested.
        """
        await self._stop_requested.wait()
        return self._stop

    async def apply_stop_after_grace(
        self,
        invocation: Task,
        close_boundary: Callable[[], Awaitable[None]],
        *,
        grace_period_s: float,
    ) -> bool:
        """Allow an in-flight invocation a grace period before applying a stop.

        Parameters
        ----------
        invocation : asyncio.Task
            In-flight boundary invocation that supports cancellation.
        close_boundary : callable
            Shutdown operation for the attempt's execution boundary.
        grace_period_s : float
            Finite, nonnegative time to allow for normal invocation completion.

        Returns
        -------
        bool
            Whether this call applied a pending stop.

        Raises
        ------
        TypeError
            If an argument has an incorrect runtime type.
        ValueError
            If the grace period is negative or nonfinite.

        Notes
        -----
        The supervisor serializes stop handling and owns the invocation
        result. When grace expires, cancel and join the invocation before
        closing its boundary. Shutdown errors propagate.

        Node usage scope: Worker - Applies a pending stop when an invocation is still in flight.
        """
        if not isfinite(grace_period_s) or grace_period_s < 0.0:
            raise ValueError("grace_period_s must be finite and nonnegative.")
        if self._stop.status is not StopStatus.REQUESTED:
            return False

        _, pending = await wait((invocation,), timeout=grace_period_s)
        if pending:
            # Release the invocation's use of the transport before closing it.
            invocation.cancel()
            await gather(invocation, return_exceptions=True)
        return await self.apply_pending_stop(close_boundary)

    async def invoke_until_stop(
        self,
        invoke: Callable[[bytes], Awaitable[bytes]],
        request: bytes,
        close_boundary: Callable[[], Awaitable[None]],
        *,
        grace_period_s: float,
    ) -> bytes | None:
        """Run one invocation while listening for a cooperative stop.

        Parameters
        ----------
        invoke : callable
            Operation on the attempt's started execution boundary.
        request : bytes
            Encoded request frame for the operation.
        close_boundary : callable
            Shutdown operation for the attempt's boundary.
        grace_period_s : float
            Finite, nonnegative time for a pending invocation to finish on stop.

        Returns
        -------
        bytes or None
            Boundary reply, or None when a cooperative stop takes precedence.

        Raises
        ------
        TypeError
            If an argument has an incorrect runtime type.
        ValueError
            If the grace period used for an in-flight stop is invalid.

        Notes
        -----
        The supervisor serializes calls. A stop recorded before selecting
        the outcome takes precedence over a simultaneous reply. Invocation
        and shutdown errors propagate when their respective path is selected.

        Node usage scope: Worker - Coordinates one boundary invocation with cooperative stop.
        """
        if self._stop.status is not StopStatus.NONE:
            await self.apply_pending_stop(close_boundary)
            return None

        invocation = create_task(self.invoke_boundary(invoke, request))
        stop = create_task(self.wait_for_stop_request())
        try:
            await wait((invocation, stop), return_when=FIRST_COMPLETED)
            if self._stop.status is not StopStatus.NONE:
                await self.apply_stop_after_grace(invocation, close_boundary, grace_period_s=grace_period_s)
                return None
            return invocation.result()
        finally:
            # Join both tasks so neither can outlive this invocation.
            for task in (invocation, stop):
                if not task.done():
                    task.cancel()
            await gather(invocation, stop, return_exceptions=True)

    async def invoke_session_request(
        self,
        invoke: Callable[[bytes], Awaitable[bytes]],
        request: bytes,
        close_boundary: Callable[[], Awaitable[None]],
        *,
        grace_period_s: float,
    ) -> bytes:
        """Invoke a session request with cooperative stop handling.

        Parameters
        ----------
        invoke : callable
            Operation on the attempt's started execution boundary.
        request : bytes
            Encoded request frame for the operation.
        close_boundary : callable
            Shutdown operation for the attempt's boundary.
        grace_period_s : float
            Finite, nonnegative time for a pending invocation to finish on stop.

        Returns
        -------
        bytes
            Encoded reply frame from the boundary.

        Raises
        ------
        TypeError
            If an argument has an incorrect runtime type.
        ValueError
            If the grace period used for an in-flight stop is invalid.
        WorkerAttemptStoppedError
            If a cooperative stop has been observed.

        Notes
        -----
        Bind the boundary operations and grace period to use this as a
        bytes-in, bytes-out session callback. The supervisor serializes calls.
        Boundary invocation and shutdown errors propagate to the caller.

        Node usage scope: Worker - Carries cooperative stops through the session request interface.
        """
        reply = await self.invoke_until_stop(invoke, request, close_boundary, grace_period_s=grace_period_s)
        if reply is None:
            raise WorkerAttemptStoppedError("Worker attempt observed a cooperative stop.")
        return reply

    async def log_observed_stop(self, layout: WorkerStorageLayout, worker_id: WorkerId, /) -> bytes | None:
        """Append the observed stop as a worker-wide lifecycle event.

        Parameters
        ----------
        layout : WorkerStorageLayout
            Worker storage layout with an existing system log directory.
        worker_id : WorkerId
            Identity of the worker that applied the stop.

        Returns
        -------
        bytes or None
            Encoded fallback line on disk exhaustion, or None after append.

        Raises
        ------
        TypeError
            If an argument has an incorrect runtime type.
        ValueError
            If the trace context is invalid.
        RuntimeError
            If the cooperative stop has not been observed.
        StorageError
            If the system log cannot be appended for a reason other than disk exhaustion.

        Notes
        -----
        The supervisor calls this once after acknowledgment. The record
        carries the worker identity and stop reason. Modeling diagnostics
        belong to the attempt log.

        Node usage scope: Worker - Records an observed stop in the worker system log.
        """
        disposition = self._stop
        if disposition.status is not StopStatus.OBSERVED or disposition.reason is None:
            raise RuntimeError("The cooperative stop must be observed before logging it.")

        record = StructuredLogRecord(
            timestamp_utc_ns=time_ns(),
            node_role=NodeRole.WORKER,
            channel=LogChannel.RUNNING,
            event="attempt_stopped",
            message="Worker applied a cooperative stop.",
            context=TraceContext(stage="cooperative_stop", worker_id=worker_id),
            failure=None,
            attributes=(("stop_reason", disposition.reason.value),),
        )
        return await append_worker_log(layout, record)


async def log_worker_resource_exhaustion(
    layout: WorkerStorageLayout,
    worker_id: WorkerId,
    exhausted: tuple[Literal["memory", "disk"], ...],
    /,
) -> bytes | None:
    """Append a worker-wide system error for exhausted resource reserves.

    Parameters
    ----------
    layout : WorkerStorageLayout
        Worker storage layout with an existing system log directory.
    worker_id : WorkerId
        Identity of the worker reporting the observed resource exhaustion.
    exhausted : tuple of str
        Memory or disk reserves reported as exhausted by the watchdog.
        An empty tuple means the attempt finished without a reserve breach.

    Returns
    -------
    bytes or None
        Encoded fallback line on disk exhaustion, or None after append
        or when no reserve breach was reported.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the worker trace context is invalid.
    StorageError
        If the system log cannot be appended for a reason other than disk exhaustion.

    Notes
    -----
    Call with the watchdog's result. The record contains worker-wide
    reserve information. Attempt-specific diagnostics belong to the
    attempt log.

    Node usage scope: Worker - Records resource exhaustion in the worker system log.
    """
    if not exhausted:
        return None

    record = StructuredLogRecord(
        timestamp_utc_ns=time_ns(),
        node_role=NodeRole.WORKER,
        channel=LogChannel.ERROR,
        event="worker_resource_exhausted",
        message="Worker resource reserve headroom is exhausted.",
        context=TraceContext(stage="resource_watchdog", worker_id=worker_id),
        failure=None,
        attributes=(("memory_exhausted", "memory" in exhausted), ("disk_exhausted", "disk" in exhausted)),
    )
    return await append_worker_log(layout, record)


async def log_worker_attempt_lifecycle(
    layout: WorkerStorageLayout,
    worker_id: WorkerId,
    event: Literal["attempt_started", "attempt_finished"],
    /,
) -> bytes | None:
    """Append a worker-wide attempt start or finish lifecycle event.

    Parameters
    ----------
    layout : WorkerStorageLayout
        Worker storage layout with an existing system log directory.
    worker_id : WorkerId
        Identity of the worker reporting the attempt lifecycle transition.
    event : {"attempt_started", "attempt_finished"}
        Worker-wide attempt lifecycle event name.

    Returns
    -------
    bytes or None
        Encoded fallback line on disk exhaustion, or None after append.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the event name or worker trace context is invalid.
    StorageError
        If the system log cannot be appended for a reason other than disk exhaustion.

    Notes
    -----
    Writes only worker-wide lifecycle context to ``sys_logs/worker_system_running.log``.
    Attempt-scoped modeling and evaluation diagnostics belong to the per-model
    attempt logs.

    Node usage scope: Worker - Records attempt start and finish events in the worker system log.
    """
    message = (
        "Worker started an evaluation attempt."
        if event == "attempt_started"
        else "Worker finished an evaluation attempt."
    )
    record = StructuredLogRecord(
        timestamp_utc_ns=time_ns(),
        node_role=NodeRole.WORKER,
        channel=LogChannel.RUNNING,
        event=event,
        message=message,
        context=TraceContext(stage="attempt_lifecycle", worker_id=worker_id),
        failure=None,
        attributes=(),
    )
    return await append_worker_log(layout, record)


async def supervise_attempt_resources(
    attempt: Task,
    monitor: WorkerResourceMonitor,
    close_boundary: Callable[[], Awaitable[None]],
    *,
    poll_interval_s: float,
) -> tuple[Literal["memory", "disk"], ...]:
    """Watch a running attempt and shut down its boundary on reserve exhaustion.

    Parameters
    ----------
    attempt : asyncio.Task
        Running attempt task that supports cancellation.
    monitor : WorkerResourceMonitor
        Configuration and reader for fresh worker resource measurements.
    close_boundary : callable
        Shutdown operation for the attempt's execution boundary.
    poll_interval_s : float
        Positive finite delay in seconds between watchdog observations.

    Returns
    -------
    tuple
        Exhausted resources after shutdown, or an empty tuple when the
        attempt completes before a breach is reported.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the watchdog interval, reserves, or measured resource values are invalid.

    Notes
    -----
    The caller owns the attempt result and normal boundary cleanup.
    Measurement and shutdown errors propagate to the caller. On exhaustion
    the attempt task is joined before its boundary is closed.

    Node usage scope: Worker - Connects attempt completion and shutdown to the resource watchdog.
    """
    finished = Event()
    if attempt.done():
        finished.set()
    cancelled_for_exhaustion = False

    def mark_finished(_: Task) -> None:
        """Wake the watchdog when the attempt ends."""
        finished.set()

    async def stop_attempt() -> None:
        """End the attempt's use of the boundary before closing it."""
        nonlocal cancelled_for_exhaustion
        if attempt.done():
            return
        cancelled_for_exhaustion = True
        attempt.cancel()
        await gather(attempt, return_exceptions=True)
        await close_boundary()

    attempt.add_done_callback(mark_finished)
    try:
        exhausted = await enforce_worker_resource_limits(
            monitor, finished, stop_attempt, poll_interval_s=poll_interval_s
        )
        return exhausted if cancelled_for_exhaustion else ()
    finally:
        attempt.remove_done_callback(mark_finished)


async def run_supervised_attempt[Result](
    run_attempt: Callable[[], Awaitable[Result]],
    monitor: WorkerResourceMonitor,
    close_boundary: Callable[[], Awaitable[None]],
    *,
    poll_interval_s: float,
) -> tuple[Result | None, tuple[Literal["memory", "disk"], ...]]:
    """Run an attempt while supervising worker resource reserves.

    Parameters
    ----------
    run_attempt : callable
        Operation on a started boundary that supports cancellation.
    monitor : WorkerResourceMonitor
        Configuration and reader for fresh resource measurements.
    close_boundary : callable
        Boundary shutdown operation used on reserve exhaustion.
    poll_interval_s : float
        Positive finite delay in seconds between watchdog observations.

    Returns
    -------
    tuple
        The attempt result and an empty resource tuple on completion, or
        None and the exhausted resources after reserve-triggered shutdown.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the watchdog interval, reserves, or measured resource values are invalid.

    Notes
    -----
    Attempt, measurement, and shutdown errors propagate to the caller.
    The attempt task is joined before this call exits. The caller owns
    boundary cleanup when shutdown has not completed.

    Node usage scope: Worker - Owns the attempt task during resource supervision.
    """

    async def execute() -> Result:
        """Run the supplied operation as a task."""
        return await run_attempt()

    attempt = create_task(execute())
    try:
        # Let an already-ready attempt take its initial step before watchdog sampling starts.
        await sleep(0)
        exhausted = await supervise_attempt_resources(attempt, monitor, close_boundary, poll_interval_s=poll_interval_s)
        if exhausted:
            return None, exhausted
        return await attempt, ()
    finally:
        if not attempt.done():
            attempt.cancel()
        await gather(attempt, return_exceptions=True)


async def run_worker_attempt[Result](
    monitor: WorkerResourceMonitor,
    start_attempt: Callable[[int], Awaitable[None]],
    run_attempt: Callable[[], Awaitable[Result]],
    close_boundary: Callable[[], Awaitable[None]],
    *,
    reservations: dict[AttemptId, int],
    attempt_id: AttemptId,
    requested_cpus: int,
    poll_interval_s: float,
) -> tuple[Result | None, tuple[Literal["memory", "disk"], ...]]:
    """Admit, run, and close one supervised worker attempt.

    Parameters
    ----------
    monitor : WorkerResourceMonitor
        Configuration and reader for fresh resource measurements.
    start_attempt : callable
        Boundary startup operation that applies the admitted logical CPU quota.
    run_attempt : callable
        Operation on the started boundary that supports cancellation.
    close_boundary : callable
        Boundary shutdown operation that can recover partial startup or shutdown.
    reservations : dict
        Worker-owned map of pending and active CPU reservations.
    attempt_id : AttemptId
        Identifier used to reserve CPUs for this attempt.
    requested_cpus : int
        Positive logical CPU quota for this attempt.
    poll_interval_s : float
        Positive finite delay in seconds between watchdog observations.

    Returns
    -------
    tuple
        The attempt result and an empty resource tuple on completion, or
        None and the exhausted resources after reserve-triggered shutdown.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If an attempt is already reserved or the watchdog interval, reserves,
        CPU quota, or measurements are invalid.
    RuntimeError
        If the worker lacks headroom for the attempt.

    Notes
    -----
    Share one reservation map among attempts on the worker supervisor's
    event loop. This call owns the entry until admission is rejected or
    shutdown succeeds. If shutdown fails, the caller retains the entry
    until it confirms cleanup. Callback errors propagate. Cleanup errors
    during exception handling are attached to the original error.

    Node usage scope: Worker - Owns the execution boundary lifetime for one admitted attempt.
    """
    reserved_cpus = reserve_worker_attempt_cpus(reservations, attempt_id, requested_cpus)
    startup_entered = False

    async def start_accepted_attempt(cpu_limit: int) -> None:
        """Take ownership of cleanup before entering startup."""
        nonlocal startup_entered
        startup_entered = True
        await start_attempt(cpu_limit)

    async def close_attempt_boundary() -> None:
        """Release the reservation after the boundary closes."""
        await close_boundary()
        del reservations[attempt_id]

    # Keep the quota charged until startup is ruled out or shutdown succeeds.
    try:
        await start_worker_attempt(
            monitor, start_accepted_attempt, reserved_cpus=reserved_cpus, requested_cpus=requested_cpus
        )
        result, exhausted = await run_supervised_attempt(
            run_attempt, monitor, close_attempt_boundary, poll_interval_s=poll_interval_s
        )
    except BaseException as attempt_error:
        if not startup_entered:
            del reservations[attempt_id]
        elif attempt_id in reservations:
            try:
                await close_attempt_boundary()
            except Exception as cleanup_error:
                attempt_error.add_note(f"Worker attempt cleanup failed: {cleanup_error!r}")
        raise

    if not exhausted:
        await close_attempt_boundary()
    return result, exhausted


async def run_worker_session_attempt[Result](
    control: WorkerControl,
    monitor: WorkerResourceMonitor,
    start_attempt: Callable[[int], Awaitable[None]],
    run_attempt: Callable[[Callable[[bytes], Awaitable[bytes]]], Awaitable[Result]],
    invoke: Callable[[bytes], Awaitable[bytes]],
    close_boundary: Callable[[], Awaitable[None]],
    *,
    reservations: dict[AttemptId, int],
    attempt_id: AttemptId,
    requested_cpus: int,
    poll_interval_s: float,
    grace_period_s: float,
) -> tuple[Result | None, tuple[Literal["memory", "disk"], ...]]:
    """Run a reserved worker attempt with cooperative session requests.

    Parameters
    ----------
    control : WorkerControl
        Stop state for this attempt.
    monitor : WorkerResourceMonitor
        Configuration and reader for fresh resource measurements.
    start_attempt : callable
        Boundary startup operation that applies the admitted CPU quota.
    run_attempt : callable
        Attempt operation receiving the stop-aware session request callback.
    invoke : callable
        Operation on the attempt's started execution boundary.
    close_boundary : callable
        Boundary shutdown operation that can recover partial startup or shutdown.
    reservations : dict
        Worker-owned map of pending and active CPU reservations.
    attempt_id : AttemptId
        Identifier used to reserve CPUs for this attempt.
    requested_cpus : int
        Positive logical CPU quota for this attempt.
    poll_interval_s : float
        Positive finite delay in seconds between watchdog observations.
    grace_period_s : float
        Finite, nonnegative delay allowed for a pending invocation to finish on stop.

    Returns
    -------
    tuple
        The attempt result and an empty resource tuple on completion, or
        None and the exhausted resources after reserve-triggered shutdown.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If a reservation, resource setting, or interval is invalid.
    RuntimeError
        If the worker lacks headroom for the attempt.
    WorkerAttemptStoppedError
        If a session request observes a cooperative stop.

    Notes
    -----
    Session requests are sequential. Cooperative stop and attempt cleanup
    share the boundary close operation. The attempt supervisor releases
    the CPU reservation after shutdown succeeds.

    Node usage scope: Worker - Connects session requests to cooperative stop and resource supervision.
    """
    boundary_closed = False

    async def close_once() -> None:
        """Share successful closure across cooperative stop and attempt cleanup."""
        nonlocal boundary_closed
        if not boundary_closed:
            await close_boundary()
            boundary_closed = True

    request = partial(control.invoke_session_request, invoke, close_boundary=close_once, grace_period_s=grace_period_s)
    return await run_worker_attempt(
        monitor,
        start_attempt,
        partial(run_attempt, request),
        close_once,
        reservations=reservations,
        attempt_id=attempt_id,
        requested_cpus=requested_cpus,
        poll_interval_s=poll_interval_s,
    )


async def reconcile_worker_attempt_shutdown(
    reservations: dict[AttemptId, int],
    attempt_id: AttemptId,
    close_boundary: Callable[[], Awaitable[None]],
) -> bool:
    """Retry shutdown for an ended attempt with a retained CPU reservation.

    Parameters
    ----------
    reservations : dict
        Worker-owned map of pending and active CPU reservations, including
        entries retained after failed shutdown.
    attempt_id : AttemptId
        Identifier of the ended attempt whose shutdown failed.
    close_boundary : callable
        Shutdown operation for that attempt's boundary.

    Returns
    -------
    bool
        True if shutdown succeeded and the reservation was released.
        False if the attempt has no reservation to reconcile.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.

    Notes
    -----
    Call after the original attempt has exited and serialize retries for
    that attempt. Shutdown errors propagate and the reservation stays
    in the map until shutdown succeeds.

    Node usage scope: Worker - Reclaims reserved CPUs after confirming boundary shutdown.
    """
    if attempt_id not in reservations:
        return False

    await close_boundary()
    del reservations[attempt_id]
    return True
