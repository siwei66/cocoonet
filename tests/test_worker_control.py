"""Tests for worker cooperative stop state."""

import asyncio
from collections.abc import Awaitable, Callable
from io import BytesIO
from pathlib import Path
from typing import Literal

import pytest

from cocoonet import _oci, _worker_control, _worker_resources
from cocoonet._contracts.failure import TraceContext
from cocoonet._contracts.identity import AttemptId, WorkerId
from cocoonet._contracts.state import StopDisposition, StopReason, StopStatus
from cocoonet._storage.logging import LogChannel, decode_structured_log_record
from cocoonet._storage.metadata import NodeRole
from cocoonet._storage.paths import build_worker_storage_layout


def test_worker_control_retains_first_stop_reason_through_acknowledgment() -> None:
    """Keep the request pending until acknowledged and preserve its reason on retries."""
    control = _worker_control.WorkerControl()
    assert control.stop_disposition == StopDisposition(status=StopStatus.NONE, reason=None)

    control.request_stop(StopReason.PARENT_INTERRUPTED)
    control.request_stop(StopReason.DUPLICATE_ACCEPTED)
    assert control.stop_disposition == StopDisposition(
        status=StopStatus.REQUESTED, reason=StopReason.PARENT_INTERRUPTED
    )

    control.acknowledge_stop()
    control.request_stop(StopReason.DUPLICATE_ACCEPTED)
    control.acknowledge_stop()
    assert control.stop_disposition == StopDisposition(status=StopStatus.OBSERVED, reason=StopReason.PARENT_INTERRUPTED)


def test_worker_control_rejects_acknowledgment_without_a_request() -> None:
    """Keep an attempt in its initial state when acknowledgment arrives early."""
    control = _worker_control.WorkerControl()

    with pytest.raises(RuntimeError, match="before it is requested"):
        control.acknowledge_stop()

    assert control.stop_disposition == StopDisposition(status=StopStatus.NONE, reason=None)


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (StopStatus.NONE, "Docker session is unavailable for invocation"),
        (StopStatus.REQUESTED, "Worker attempt has a cooperative stop request"),
        (StopStatus.OBSERVED, "Worker attempt has a cooperative stop request"),
    ],
)
def test_worker_control_gates_boundary_invocations(status: StopStatus, message: str) -> None:
    """Reach a real backend only while the attempt has no stop request."""
    directory = Path(__file__).resolve().parent
    backend = _oci.OCIContainerBackend(
        runtime=directory / "docker",
        image="cocoonet-worker:local",
        seccomp_profile=directory / "unused-seccomp.json",
        seccomp_sha256="a" * 64,
        staging_dir=directory,
        scratch_bytes=8192,
        shm_bytes=4096,
        max_frame_bytes=4096,
        cleanup_timeout_s=10.0,
    )
    control = _worker_control.WorkerControl()
    if status is not StopStatus.NONE:
        control.request_stop(StopReason.PARENT_INTERRUPTED)
    if status is StopStatus.OBSERVED:
        control.acknowledge_stop()

    async def exercise() -> None:
        """Distinguish a stop rejection from the backend's startup guard."""
        with pytest.raises(RuntimeError, match=message):
            await control.invoke_boundary(backend.invoke, b"request")
        assert control.stop_disposition.status is status

    asyncio.run(exercise())


def test_worker_control_applies_pending_stop_with_oci_close() -> None:
    """Apply one stop through the OCI close operation and keep its disposition on retry."""
    directory = Path(__file__).resolve().parent
    backend = _oci.OCIContainerBackend(
        runtime=directory / "docker",
        image="cocoonet-worker:local",
        seccomp_profile=directory / "unused-seccomp.json",
        seccomp_sha256="a" * 64,
        staging_dir=directory,
        scratch_bytes=8192,
        shm_bytes=4096,
        max_frame_bytes=4096,
        cleanup_timeout_s=10.0,
    )
    control = _worker_control.WorkerControl()

    async def exercise() -> None:
        """Check the no-request, pending, and already-observed cases."""
        assert await control.apply_pending_stop(backend.close) is False
        control.request_stop(StopReason.PARENT_INTERRUPTED)
        assert await control.apply_pending_stop(backend.close) is True
        assert control.stop_disposition == StopDisposition(
            status=StopStatus.OBSERVED, reason=StopReason.PARENT_INTERRUPTED
        )
        assert await control.apply_pending_stop(backend.close) is False

    asyncio.run(exercise())


def test_worker_control_waits_for_stop_and_notifies_late_waiters() -> None:
    """Wake a waiting supervisor and expose the disposition to later waiters."""
    control = _worker_control.WorkerControl()

    async def exercise() -> None:
        """Check notifications before and after acknowledgment."""
        waiter = asyncio.create_task(control.wait_for_stop_request())
        await asyncio.sleep(0)
        assert not waiter.done()

        control.request_stop(StopReason.PARENT_INTERRUPTED)
        disposition = await asyncio.wait_for(waiter, timeout=5.0)
        assert disposition == StopDisposition(status=StopStatus.REQUESTED, reason=StopReason.PARENT_INTERRUPTED)

        control.acknowledge_stop()
        observed = await asyncio.wait_for(control.wait_for_stop_request(), timeout=5.0)
        assert observed == StopDisposition(status=StopStatus.OBSERVED, reason=StopReason.PARENT_INTERRUPTED)

    asyncio.run(exercise())


@pytest.mark.parametrize("reply_ready", [True, False])
def test_worker_control_applies_stop_after_invocation_grace(reply_ready: bool) -> None:
    """Preserve a completed reply or cancel a read still pending when grace expires."""
    directory = Path(__file__).resolve().parent
    backend = _oci.OCIContainerBackend(
        runtime=directory / "docker",
        image="cocoonet-worker:local",
        seccomp_profile=directory / "unused-seccomp.json",
        seccomp_sha256="a" * 64,
        staging_dir=directory,
        scratch_bytes=8192,
        shm_bytes=4096,
        max_frame_bytes=4096,
        cleanup_timeout_s=10.0,
    )
    control = _worker_control.WorkerControl()

    async def exercise() -> None:
        """Use a real asynchronous frame read for the active invocation."""
        reader = asyncio.StreamReader()
        invocation = asyncio.create_task(_oci.read_oci_frame(reader, 16))
        await asyncio.sleep(0)
        if reply_ready:
            reader.feed_data(b"\x00\x00\x00\x05reply")

        control.request_stop(StopReason.PARENT_INTERRUPTED)
        grace = 5.0 if reply_ready else 0.0
        assert await control.apply_stop_after_grace(invocation, backend.close, grace_period_s=grace)

        if reply_ready:
            assert invocation.result() == b"reply"
        else:
            assert invocation.cancelled()
        assert control.stop_disposition.status is StopStatus.OBSERVED

    asyncio.run(exercise())


@pytest.mark.parametrize("request_stop", [False, True])
def test_worker_control_invokes_until_reply_or_stop(request_stop: bool) -> None:
    """Return a frame reply or apply a stop while the frame read is pending."""
    directory = Path(__file__).resolve().parent
    backend = _oci.OCIContainerBackend(
        runtime=directory / "docker",
        image="cocoonet-worker:local",
        seccomp_profile=directory / "unused-seccomp.json",
        seccomp_sha256="a" * 64,
        staging_dir=directory,
        scratch_bytes=8192,
        shm_bytes=4096,
        max_frame_bytes=4096,
        cleanup_timeout_s=10.0,
    )
    control = _worker_control.WorkerControl()

    async def exercise() -> None:
        """Drive the invocation with a real, controllable frame stream."""
        reader = asyncio.StreamReader()
        reading = asyncio.Event()

        async def read_reply(request: bytes) -> bytes:
            """Read the next frame with the size bound encoded by the test caller."""
            reading.set()
            return await _oci.read_oci_frame(reader, int.from_bytes(request, "big"))

        operation = asyncio.create_task(
            control.invoke_until_stop(read_reply, b"\x10", backend.close, grace_period_s=0.0)
        )
        await asyncio.wait_for(reading.wait(), timeout=5.0)
        if request_stop:
            control.request_stop(StopReason.PARENT_INTERRUPTED)
        else:
            reader.feed_data(b"\x00\x00\x00\x05reply")

        reply = await asyncio.wait_for(operation, timeout=5.0)
        if request_stop:
            assert reply is None
            assert control.stop_disposition.status is StopStatus.OBSERVED
        else:
            assert reply == b"reply"
            assert control.stop_disposition.status is StopStatus.NONE

    asyncio.run(exercise())


def test_worker_control_logs_observed_stop_to_worker_running_log(tmp_path: Path) -> None:
    """Write the observed stop to the worker-wide running log."""
    layout = build_worker_storage_layout(tmp_path)
    layout.sys_logs.mkdir()
    worker_id = WorkerId("worker")
    control = _worker_control.WorkerControl()
    control.request_stop(StopReason.PARENT_INTERRUPTED)
    control.acknowledge_stop()

    assert asyncio.run(control.log_observed_stop(layout, worker_id)) is None

    destination = layout.sys_logs / "worker_system_running.log"
    record = decode_structured_log_record(destination.read_bytes())
    assert record.node_role is NodeRole.WORKER
    assert record.channel is LogChannel.RUNNING
    assert record.event == "attempt_stopped"
    assert record.context == TraceContext(stage="cooperative_stop", worker_id=worker_id)
    assert record.attributes == (("stop_reason", "parent_interrupted"),)
    assert not (layout.sys_logs / "worker_system_error.log").exists()
    assert not layout.results.exists()


def test_worker_control_rejects_logging_pending_stop() -> None:
    """Keep receipt of a stop request out of the observed-stop log."""
    layout = build_worker_storage_layout(Path(__file__).resolve().parent)
    control = _worker_control.WorkerControl()
    control.request_stop(StopReason.PARENT_INTERRUPTED)

    with pytest.raises(RuntimeError, match="must be observed"):
        asyncio.run(control.log_observed_stop(layout, WorkerId("worker")))


def test_log_worker_resource_exhaustion_routes_to_worker_error_log(tmp_path: Path) -> None:
    """Write observed reserve exhaustion to the worker-wide error log."""
    layout = build_worker_storage_layout(tmp_path)
    layout.sys_logs.mkdir()
    worker_id = WorkerId("worker")

    assert asyncio.run(_worker_control.log_worker_resource_exhaustion(layout, worker_id, ("disk",))) is None

    destination = layout.sys_logs / "worker_system_error.log"
    record = decode_structured_log_record(destination.read_bytes())
    assert record.node_role is NodeRole.WORKER
    assert record.channel is LogChannel.ERROR
    assert record.event == "worker_resource_exhausted"
    assert record.context == TraceContext(stage="resource_watchdog", worker_id=worker_id)
    assert record.attributes == (("memory_exhausted", False), ("disk_exhausted", True))
    assert not (layout.sys_logs / "worker_system_running.log").exists()
    assert not layout.results.exists()


def test_log_worker_resource_exhaustion_ignores_normal_completion() -> None:
    """Leave storage untouched when no resource reserve was exhausted."""
    layout = build_worker_storage_layout(Path(__file__).resolve().parent / "unused-resource-log-layout")

    assert asyncio.run(_worker_control.log_worker_resource_exhaustion(layout, WorkerId("worker"), ())) is None


@pytest.mark.parametrize(
    ("event", "expected_message"),
    [
        ("attempt_started", "Worker started an evaluation attempt."),
        ("attempt_finished", "Worker finished an evaluation attempt."),
    ],
)
def test_log_worker_attempt_lifecycle_routes_to_worker_running_log(
    tmp_path: Path,
    event: Literal["attempt_started", "attempt_finished"],
    expected_message: str,
) -> None:
    """Write attempt start and finish events to the worker-wide running log."""
    layout = build_worker_storage_layout(tmp_path)
    layout.sys_logs.mkdir()
    worker_id = WorkerId("worker")

    assert asyncio.run(_worker_control.log_worker_attempt_lifecycle(layout, worker_id, event)) is None

    destination = layout.sys_logs / "worker_system_running.log"
    record = decode_structured_log_record(destination.read_bytes())
    assert record.node_role is NodeRole.WORKER
    assert record.channel is LogChannel.RUNNING
    assert record.event == event
    assert record.message == expected_message
    assert record.context == TraceContext(stage="attempt_lifecycle", worker_id=worker_id)
    assert record.failure is None
    assert record.attributes == ()
    assert not (layout.sys_logs / "worker_system_error.log").exists()
    assert not layout.results.exists()


@pytest.mark.parametrize("reply_ready", [False, True])
def test_supervise_attempt_resources_handles_exhaustion_or_completion(reply_ready: bool) -> None:
    """Cancel an active frame read on exhaustion and preserve a completed reply."""
    directory = Path(__file__).resolve().parent
    monitor = _worker_resources.WorkerResourceMonitor(
        disk_path=directory, memory_reserve_pct=100.0, disk_reserve_pct=100.0
    )
    backend = _oci.OCIContainerBackend(
        runtime=directory / "docker",
        image="cocoonet-worker:local",
        seccomp_profile=directory / "unused-seccomp.json",
        seccomp_sha256="a" * 64,
        staging_dir=directory,
        scratch_bytes=8192,
        shm_bytes=4096,
        max_frame_bytes=4096,
        cleanup_timeout_s=10.0,
    )

    async def exercise() -> None:
        """Supervise a real frame read against the live resource monitor."""
        reader = asyncio.StreamReader()
        attempt = asyncio.create_task(_oci.read_oci_frame(reader, 16))
        if reply_ready:
            reader.feed_data(b"\x00\x00\x00\x05reply")
            assert await attempt == b"reply"

        exhausted = await asyncio.wait_for(
            _worker_control.supervise_attempt_resources(attempt, monitor, backend.close, poll_interval_s=60.0),
            timeout=5.0,
        )
        if reply_ready:
            assert exhausted == ()
            assert attempt.result() == b"reply"
        else:
            assert exhausted == ("memory", "disk")
            assert attempt.cancelled()

    asyncio.run(exercise())


@pytest.mark.parametrize("reply_ready", [False, True])
def test_run_supervised_attempt_returns_reply_or_exhausted_resources(reply_ready: bool) -> None:
    """Return a completed frame or report the reserves that ended the attempt."""
    directory = Path(__file__).resolve().parent
    reserve_pct = 1.0 if reply_ready else 100.0
    monitor = _worker_resources.WorkerResourceMonitor(
        disk_path=directory, memory_reserve_pct=reserve_pct, disk_reserve_pct=reserve_pct
    )
    backend = _oci.OCIContainerBackend(
        runtime=directory / "docker",
        image="cocoonet-worker:local",
        seccomp_profile=directory / "unused-seccomp.json",
        seccomp_sha256="a" * 64,
        staging_dir=directory,
        scratch_bytes=8192,
        shm_bytes=4096,
        max_frame_bytes=4096,
        cleanup_timeout_s=10.0,
    )

    async def exercise() -> None:
        """Run a real frame read under the live resource monitor."""
        reader = asyncio.StreamReader()
        if reply_ready:
            reader.feed_data(b"\x00\x00\x00\x05reply")

        async def read_reply() -> bytes:
            """Read the attempt result from its framed stream."""
            return await _oci.read_oci_frame(reader, 16)

        result = await asyncio.wait_for(
            _worker_control.run_supervised_attempt(read_reply, monitor, backend.close, poll_interval_s=60.0),
            timeout=5.0,
        )
        expected = (b"reply", ()) if reply_ready else (None, ("memory", "disk"))
        assert result == expected

    asyncio.run(exercise())


def test_run_supervised_attempt_preserves_result_if_attempt_finishes_during_exhausted_sample(tmp_path: Path) -> None:
    """Preserve a completed attempt result when exhaustion is reported only after completion."""
    closed = False

    async def close() -> None:
        """Record whether the watchdog closed the boundary."""
        nonlocal closed
        closed = True

    monitor = _worker_resources.WorkerResourceMonitor(
        disk_path=tmp_path, memory_reserve_pct=100.0, disk_reserve_pct=100.0
    )

    async def exercise() -> None:
        """Complete an immediately ready frame read under an exhausted reserve monitor."""
        reader = asyncio.StreamReader()
        reader.feed_data(b"\x00\x00\x00\x05reply")

        async def read_reply() -> bytes:
            """Read the buffered frame immediately."""
            return await _oci.read_oci_frame(reader, 16)

        result = await asyncio.wait_for(
            _worker_control.run_supervised_attempt(read_reply, monitor, close, poll_interval_s=60.0),
            timeout=5.0,
        )
        assert result == (b"reply", ())
        assert not closed

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("payload", "close_fails"), [(b"reply", False), (b"\xff", False), (None, False), (b"reply", True)]
)
def test_run_worker_attempt_owns_admitted_boundary(payload: bytes | None, close_fails: bool) -> None:
    """Keep CPUs reserved until admission is rejected or the stream closes."""
    monitor = _worker_resources.WorkerResourceMonitor(
        disk_path=Path(__file__).resolve().parent,
        memory_reserve_pct=100.0 if payload is None else 1.0,
        disk_reserve_pct=1.0,
    )
    attempt_id = AttemptId("attempt")
    reservations: dict[AttemptId, int] = {}
    stream: BytesIO | None = None

    async def start(cpu_limit: int) -> None:
        """Open the stream after admission grants the requested CPU quota."""
        nonlocal stream
        assert payload is not None
        assert cpu_limit == 1
        assert reservations == {attempt_id: 1}
        stream = BytesIO(payload)

    async def read() -> str:
        """Decode the result from the open stream."""
        assert stream is not None
        return stream.read().decode("ascii")

    async def close() -> None:
        """Close the stream opened by this attempt."""
        assert stream is not None and not stream.closed
        assert reservations == {attempt_id: 1}
        if close_fails:
            with stream.getbuffer():
                stream.close()
        else:
            stream.close()

    attempt = _worker_control.run_worker_attempt(
        monitor,
        start,
        read,
        close,
        reservations=reservations,
        attempt_id=attempt_id,
        requested_cpus=1,
        poll_interval_s=60.0,
    )
    if payload is None:
        with pytest.raises(RuntimeError, match="Worker RAM reserve leaves no headroom"):
            asyncio.run(attempt)
        assert stream is None
        assert reservations == {}
        return

    if close_fails:
        with pytest.raises(BufferError):
            asyncio.run(attempt)
        assert stream is not None and not stream.closed
        assert reservations == {attempt_id: 1}
        stream.close()
        return

    if payload == b"\xff":
        with pytest.raises(UnicodeDecodeError):
            asyncio.run(attempt)
    else:
        assert asyncio.run(attempt) == ("reply", ())
    assert stream is not None and stream.closed
    assert reservations == {}


@pytest.mark.parametrize("stop_requested", [False, True])
def test_invoke_session_request_returns_bytes_or_signals_stop(stop_requested: bool) -> None:
    """Keep normal replies and surface observed stops to session callers."""
    control = _worker_control.WorkerControl()
    with BytesIO(b"reply") as stream:

        async def invoke(request: bytes) -> bytes:
            """Read the response from the live session stream."""
            assert request == b"request"
            return stream.read()

        async def close_boundary() -> None:
            """Close the live session stream."""
            stream.close()

        if stop_requested:
            control.request_stop(StopReason.PARENT_INTERRUPTED)
            with pytest.raises(_worker_control.WorkerAttemptStoppedError, match="observed a cooperative stop"):
                asyncio.run(control.invoke_session_request(invoke, b"request", close_boundary, grace_period_s=0.0))
            assert control.stop_disposition.status is StopStatus.OBSERVED
            assert stream.closed
        else:
            reply = asyncio.run(control.invoke_session_request(invoke, b"request", close_boundary, grace_period_s=0.0))
            assert reply == b"reply"
            assert control.stop_disposition.status is StopStatus.NONE


@pytest.mark.parametrize("stop_requested", [False, True])
def test_run_worker_session_attempt_closes_boundary_and_releases_cpus(stop_requested: bool) -> None:
    """Close the session once and release its reservation on completion or stop."""
    control = _worker_control.WorkerControl()
    monitor = _worker_resources.WorkerResourceMonitor(
        disk_path=Path(__file__).resolve().parent, memory_reserve_pct=1.0, disk_reserve_pct=1.0
    )
    attempt_id = AttemptId("attempt")
    reservations: dict[AttemptId, int] = {}
    with BytesIO() as stream:

        async def start_attempt(cpu_limit: int) -> None:
            """Prepare a stream reply under the admitted CPU quota."""
            assert cpu_limit == 1
            stream.write(b"reply")
            stream.seek(0)

        async def invoke(request: bytes) -> bytes:
            """Read the session response for the caller's request."""
            assert request == b"request"
            return stream.read()

        async def close_boundary() -> None:
            """Close the stream while its CPU reservation is still present."""
            assert reservations == {attempt_id: 1}
            assert not stream.closed
            stream.close()

        async def run_attempt(request: Callable[[bytes], Awaitable[bytes]]) -> bytes:
            """Send a session request with or without a pending stop."""
            if stop_requested:
                control.request_stop(StopReason.PARENT_INTERRUPTED)
            return await request(b"request")

        attempt = _worker_control.run_worker_session_attempt(
            control,
            monitor,
            start_attempt,
            run_attempt,
            invoke,
            close_boundary,
            reservations=reservations,
            attempt_id=attempt_id,
            requested_cpus=1,
            poll_interval_s=60.0,
            grace_period_s=0.0,
        )
        if stop_requested:
            with pytest.raises(_worker_control.WorkerAttemptStoppedError):
                asyncio.run(attempt)
            assert control.stop_disposition.status is StopStatus.OBSERVED
        else:
            assert asyncio.run(attempt) == (b"reply", ())
        assert stream.closed
        assert reservations == {}


def test_reconcile_worker_attempt_shutdown_keeps_cpus_until_close_succeeds() -> None:
    """Retain a quota on failed closure and release it after a successful retry."""
    attempt_id = AttemptId("attempt")
    reservations = {attempt_id: 1}
    with BytesIO(b"reply") as stream:

        async def close_boundary() -> None:
            """Close the stream while the attempt still has its reservation."""
            assert reservations == {attempt_id: 1}
            assert not stream.closed
            stream.close()

        async def reconcile() -> None:
            """Exercise a failed close, a successful retry, and an absent reservation."""
            with stream.getbuffer(), pytest.raises(BufferError):
                await _worker_control.reconcile_worker_attempt_shutdown(reservations, attempt_id, close_boundary)
            assert reservations == {attempt_id: 1}
            assert not stream.closed

            assert await _worker_control.reconcile_worker_attempt_shutdown(reservations, attempt_id, close_boundary)
            assert stream.closed
            assert reservations == {}
            assert not await _worker_control.reconcile_worker_attempt_shutdown(reservations, attempt_id, close_boundary)

        asyncio.run(reconcile())
