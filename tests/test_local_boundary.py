"""Tests for the trusted local-subprocess execution boundary."""

import asyncio
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal

import psutil
import pytest

from cocoonet import _execution_codec, _execution_data, _local_boundary, _worker_control, _worker_resources
from cocoonet._contracts.execution import (
    BoundaryPolicy,
    ConfirmedBoundaryFaultError,
    ExecutionTrustMode,
    ModelExecutionBoundary,
)
from cocoonet._contracts.identity import AttemptId
from cocoonet._contracts.state import StopReason, StopStatus


def _python_script_command(script: str) -> tuple[str, ...]:
    """Build a direct local Python command running one inline worker script."""
    return (sys.executable, "-B", "-u", "-c", script)


_ECHO_AND_ERROR_WORKER = """
from cocoonet._contracts.execution import ExecutionTrustMode
from cocoonet._execution_worker import serve_execution_stdio


def handler(trust_mode, metadata, buffers):
    if metadata.get("operation") == "fail":
        raise ValueError("Simulated fold fit error.")
    return {"mode": trust_mode.value, "operation": metadata.get("operation")}, buffers


serve_execution_stdio(
    ExecutionTrustMode.PRIVATE,
    handler,
    max_header_bytes=1024,
    max_payload_bytes=4096,
    announce_trust_mode=True,
)
"""


def test_local_subprocess_boundary_rejects_invalid_constructor_settings(tmp_path: Path) -> None:
    """Validate executable path, limits, and optional cwd at construction."""
    valid_cmd = _python_script_command("pass")

    with pytest.raises(ValueError, match="absolute executable"):
        _local_boundary.LocalSubprocessBoundary(command=(), max_frame_bytes=4096, cleanup_timeout_s=5.0)
    with pytest.raises(ValueError, match="absolute executable"):
        _local_boundary.LocalSubprocessBoundary(command=("python",), max_frame_bytes=4096, cleanup_timeout_s=5.0)
    with pytest.raises(ValueError, match="max_frame_bytes"):
        _local_boundary.LocalSubprocessBoundary(command=valid_cmd, max_frame_bytes=0, cleanup_timeout_s=5.0)
    with pytest.raises(ValueError, match="cleanup_timeout_s"):
        _local_boundary.LocalSubprocessBoundary(command=valid_cmd, max_frame_bytes=4096, cleanup_timeout_s=0.0)
    with pytest.raises(ValueError, match="cleanup_timeout_s"):
        _local_boundary.LocalSubprocessBoundary(command=valid_cmd, max_frame_bytes=4096, cleanup_timeout_s=float("inf"))
    with pytest.raises(ValueError, match="cwd must be an absolute path"):
        _local_boundary.LocalSubprocessBoundary(
            command=valid_cmd, max_frame_bytes=4096, cleanup_timeout_s=5.0, cwd=Path("relative")
        )
    assert tmp_path.is_dir()


def test_local_subprocess_boundary_fails_closed_for_declarative_trust_mode() -> None:
    """Reject declarative trust mode before spawning any local subprocess."""
    backend: ModelExecutionBoundary = _local_boundary.LocalSubprocessBoundary(
        command=_python_script_command(_ECHO_AND_ERROR_WORKER),
        max_frame_bytes=4096,
        cleanup_timeout_s=5.0,
    )
    policy = BoundaryPolicy(trust_mode=ExecutionTrustMode.DECLARATIVE, startup_timeout_s=10.0)

    async def exercise() -> None:
        """Verify declarative rejection leaves no started subprocess and close is idempotent."""
        with pytest.raises(ValueError, match="only supports private trust mode"):
            await backend.start(policy)
        await backend.close()
        await backend.close()

    asyncio.run(exercise())


def test_local_subprocess_boundary_serves_frames_and_survives_handler_errors() -> None:
    """Exchange framed requests, surface ExecutionOperationError, and keep the session alive."""
    backend = _local_boundary.LocalSubprocessBoundary(
        command=_python_script_command(_ECHO_AND_ERROR_WORKER),
        max_frame_bytes=4096,
        cleanup_timeout_s=5.0,
    )
    policy = BoundaryPolicy(trust_mode=ExecutionTrustMode.PRIVATE, startup_timeout_s=10.0, invocation_timeout_s=10.0)

    async def exercise() -> None:
        """Run echo, handler error, and follow-up echo in one live subprocess session."""
        with pytest.raises(RuntimeError, match="unavailable for invocation"):
            await backend.invoke(b"early")

        scratch_path: Path | None = None
        try:
            await backend.start(policy)
            assert backend._scratch is not None
            scratch_path = Path(backend._scratch.name)
            assert scratch_path.is_dir()

            with pytest.raises(RuntimeError, match="already owns a subprocess"):
                await backend.start(policy)

            ok_req = _execution_codec.encode_execution_message({"operation": "echo"}, (b"hello",), 1024, 4096)
            ok_reply = await backend.invoke(ok_req)
            ok_meta, ok_buffers = _execution_codec.decode_execution_message(ok_reply, 1024)
            assert ok_meta == {"mode": "private", "operation": "echo"}
            assert tuple(bytes(buf) for buf in ok_buffers) == (b"hello",)

            fail_req = _execution_codec.encode_execution_message({"operation": "fail"}, (), 1024, 4096)
            fail_reply = await backend.invoke(fail_req)
            fail_meta, fail_buffers = _execution_codec.decode_execution_message(fail_reply, 1024)
            assert fail_buffers == ()
            with pytest.raises(_execution_data.ExecutionOperationError, match="Simulated fold fit error"):
                _execution_data._raise_if_execution_error(fail_meta)

            after_req = _execution_codec.encode_execution_message({"operation": "echo"}, (b"still-alive",), 1024, 4096)
            after_reply = await backend.invoke(after_req)
            after_meta, after_buffers = _execution_codec.decode_execution_message(after_reply, 1024)
            assert after_meta == {"mode": "private", "operation": "echo"}
            assert tuple(bytes(buf) for buf in after_buffers) == (b"still-alive",)
        finally:
            await backend.close()

        await backend.close()
        assert scratch_path is not None and not scratch_path.exists()
        with pytest.raises(RuntimeError, match="unavailable for invocation"):
            await backend.invoke(b"after-close")

    asyncio.run(exercise())


def test_local_subprocess_boundary_terminates_grandchild_process_tree(tmp_path: Path) -> None:
    """Terminate spawned child processes and wipe ephemeral scratch on close."""
    pid_file = tmp_path / "grandchild.pid"
    script = f"""
import subprocess
import sys
from pathlib import Path
from cocoonet._contracts.execution import ExecutionTrustMode
from cocoonet._execution_worker import serve_execution_stdio

child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
Path({str(pid_file)!r}).write_text(str(child.pid), encoding="utf-8")


def handler(trust_mode, metadata, buffers):
    return {{"mode": trust_mode.value}}, buffers


serve_execution_stdio(
    ExecutionTrustMode.PRIVATE,
    handler,
    max_header_bytes=1024,
    max_payload_bytes=4096,
    announce_trust_mode=True,
)
"""
    backend = _local_boundary.LocalSubprocessBoundary(
        command=_python_script_command(script),
        max_frame_bytes=4096,
        cleanup_timeout_s=5.0,
    )
    policy = BoundaryPolicy(trust_mode=ExecutionTrustMode.PRIVATE, startup_timeout_s=10.0)

    async def exercise() -> None:
        """Start the session, verify the grandchild is alive, then close and confirm cleanup."""
        try:
            await backend.start(policy)
            grandchild_pid = int(pid_file.read_text(encoding="utf-8"))
            assert psutil.pid_exists(grandchild_pid)
        finally:
            await backend.close()

        # Allow a brief window for OS PID table reclamation after process termination.
        deadline = time.monotonic() + 3.0
        while psutil.pid_exists(grandchild_pid) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert not psutil.pid_exists(grandchild_pid)

    asyncio.run(exercise())


def test_local_subprocess_boundary_cleans_up_after_startup_timeout() -> None:
    """Reap the subprocess and scratch directory when readiness misses startup_timeout_s."""
    backend = _local_boundary.LocalSubprocessBoundary(
        command=_python_script_command("import time; time.sleep(60)"),
        max_frame_bytes=4096,
        cleanup_timeout_s=5.0,
    )
    policy = BoundaryPolicy(trust_mode=ExecutionTrustMode.PRIVATE, startup_timeout_s=0.1)

    async def exercise() -> None:
        """Verify startup timeout leaves no active process or scratch directory."""
        with pytest.raises(TimeoutError):
            await backend.start(policy)
        assert backend._process is None
        assert backend._scratch is None

    asyncio.run(exercise())


def test_local_subprocess_boundary_disables_session_after_invocation_timeout() -> None:
    """Enforce invocation_timeout_s and require closing the desynchronized session."""
    script = """
import time
from cocoonet._contracts.execution import ExecutionTrustMode
from cocoonet._execution_worker import serve_execution_stdio


def slow_handler(trust_mode, metadata, buffers):
    time.sleep(60)
    return {"mode": trust_mode.value}, ()


serve_execution_stdio(
    ExecutionTrustMode.PRIVATE,
    slow_handler,
    max_header_bytes=1024,
    max_payload_bytes=4096,
    announce_trust_mode=True,
)
"""
    backend = _local_boundary.LocalSubprocessBoundary(
        command=_python_script_command(script),
        max_frame_bytes=4096,
        cleanup_timeout_s=5.0,
    )
    policy = BoundaryPolicy(trust_mode=ExecutionTrustMode.PRIVATE, startup_timeout_s=10.0, invocation_timeout_s=0.15)

    async def exercise() -> None:
        """Time out one slow invocation and verify follow-up invocation is rejected."""
        try:
            await backend.start(policy)
            req = _execution_codec.encode_execution_message({"operation": "slow"}, (), 1024, 4096)
            with pytest.raises(TimeoutError):
                await backend.invoke(req)
            with pytest.raises(RuntimeError, match="unavailable for invocation"):
                await backend.invoke(req)
        finally:
            await backend.close()

    asyncio.run(exercise())


@pytest.mark.parametrize(("exit_code", "expect_crash"), [(0, False), (7, True), (159, True)])
def test_local_subprocess_boundary_classifies_nonzero_exit_as_boundary_crash(
    exit_code: int,
    expect_crash: bool,
) -> None:
    """Map any nonzero exit after truncated reply to boundary_crash and never sandbox_violation."""
    script = (
        "import sys; "
        'payload = b\'{"status":"ready","trust_mode":"private"}\'; '
        "sys.stdout.buffer.write(len(payload).to_bytes(4, 'big') + payload); "
        "sys.stdout.buffer.flush(); "
        f"sys.stdin.buffer.read(1); sys.exit({exit_code})"
    )
    backend = _local_boundary.LocalSubprocessBoundary(
        command=_python_script_command(script),
        max_frame_bytes=4096,
        cleanup_timeout_s=5.0,
    )
    policy = BoundaryPolicy(trust_mode=ExecutionTrustMode.PRIVATE, startup_timeout_s=10.0)

    async def exercise() -> None:
        """Confirm exit 0 raises IncompleteReadError and nonzero exits raise boundary_crash."""
        try:
            await backend.start(policy)
            expected: type[BaseException] = ConfirmedBoundaryFaultError if expect_crash else asyncio.IncompleteReadError
            with pytest.raises(expected) as caught:
                await backend.invoke(b"request")
            if isinstance(caught.value, ConfirmedBoundaryFaultError):
                assert caught.value.kind == "boundary_crash"
                assert caught.value.stage == "invocation"
                assert isinstance(caught.value.error, asyncio.IncompleteReadError)
        finally:
            await backend.close()

    asyncio.run(exercise())


@pytest.mark.parametrize(("exit_code", "expect_crash"), [(0, False), (9, True)])
def test_local_subprocess_boundary_classifies_pre_exited_child_before_invoke(
    exit_code: int,
    expect_crash: bool,
) -> None:
    """Raise ConfirmedBoundaryFaultError when a child already exited nonzero before invoke."""
    script = (
        "import sys, time; "
        'payload = b\'{"status":"ready","trust_mode":"private"}\'; '
        "sys.stdout.buffer.write(len(payload).to_bytes(4, 'big') + payload); "
        "sys.stdout.buffer.flush(); "
        f"time.sleep(0.05); sys.exit({exit_code})"
    )
    backend = _local_boundary.LocalSubprocessBoundary(
        command=_python_script_command(script),
        max_frame_bytes=4096,
        cleanup_timeout_s=5.0,
    )
    policy = BoundaryPolicy(trust_mode=ExecutionTrustMode.PRIVATE, startup_timeout_s=10.0)

    async def exercise() -> None:
        """Wait for the child to exit before invoking and verify fault classification."""
        try:
            await backend.start(policy)
            assert backend._process is not None
            await backend._process.wait()
            expected: type[BaseException] = ConfirmedBoundaryFaultError if expect_crash else RuntimeError
            with pytest.raises(expected) as caught:
                await backend.invoke(b"request")
            if isinstance(caught.value, ConfirmedBoundaryFaultError):
                assert caught.value.kind == "boundary_crash"
                assert caught.value.stage == "invocation"
        finally:
            await backend.close()

    asyncio.run(exercise())


def test_local_subprocess_boundary_kills_orphaned_grandchild_after_parent_exits(tmp_path: Path) -> None:
    """Terminate surviving grandchildren and remove scratch even when the direct child already exited."""
    pid_file = tmp_path / "orphan_grandchild.pid"
    script = f"""
import subprocess, sys
grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open({str(pid_file)!r}, "w", encoding="utf-8") as handle:
    handle.write(str(grandchild.pid))
payload = b'{{"status":"ready","trust_mode":"private"}}'
sys.stdout.buffer.write(len(payload).to_bytes(4, "big") + payload)
sys.stdout.buffer.flush()
sys.exit(0)
"""
    backend = _local_boundary.LocalSubprocessBoundary(
        command=_python_script_command(script),
        max_frame_bytes=4096,
        cleanup_timeout_s=5.0,
    )
    policy = BoundaryPolicy(trust_mode=ExecutionTrustMode.PRIVATE, startup_timeout_s=10.0)

    async def exercise() -> tuple[int, Path]:
        """Start child, wait for parent exit leaving grandchild alive, then close boundary."""
        await backend.start(policy)
        assert backend._process is not None
        assert backend._scratch is not None
        scratch_dir = Path(backend._scratch.name)
        await backend._process.wait()
        grandchild_pid = int(pid_file.read_text(encoding="utf-8"))
        assert psutil.pid_exists(grandchild_pid)
        await backend.close()
        return grandchild_pid, scratch_dir

    grandchild_pid, scratch_dir = asyncio.run(exercise())
    assert not psutil.pid_exists(grandchild_pid)
    assert not scratch_dir.exists()


def test_local_subprocess_boundary_retains_ownership_for_close_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retain process and scratch ownership if close fails so a retry terminates and cleans up."""
    backend = _local_boundary.LocalSubprocessBoundary(
        command=_python_script_command(_ECHO_AND_ERROR_WORKER),
        max_frame_bytes=4096,
        cleanup_timeout_s=5.0,
    )
    policy = BoundaryPolicy(trust_mode=ExecutionTrustMode.PRIVATE, startup_timeout_s=10.0)
    real_close = _local_boundary.close_local_subprocess
    fail_once = True

    async def flaky_close(
        process: asyncio.subprocess.Process | None,
        cleanup_timeout_s: float,
        /,
        *,
        job_handle: int | None = None,
    ) -> None:
        """Simulate a first-attempt cleanup TimeoutError before delegating on retry."""
        nonlocal fail_once
        if fail_once:
            fail_once = False
            raise TimeoutError("Simulated shutdown timeout.")
        await real_close(process, cleanup_timeout_s, job_handle=job_handle)

    async def exercise() -> None:
        """Verify first close preserves TimeoutError and ownership, and second close succeeds."""
        await backend.start(policy)
        assert backend._process is not None
        assert backend._scratch is not None
        proc = backend._process
        scratch_dir = Path(backend._scratch.name)
        monkeypatch.setattr(_local_boundary, "close_local_subprocess", flaky_close)

        with pytest.raises(TimeoutError, match="Simulated shutdown timeout"):
            await backend.close()
        assert backend._process is proc
        assert proc.returncode is None
        assert scratch_dir.exists()

        await backend.close()
        assert backend._process is None
        assert backend._job_handle is None
        assert backend._scratch is None
        assert proc.returncode is not None
        assert not scratch_dir.exists()

    asyncio.run(exercise())


@pytest.mark.parametrize("stop_before_request", [False, True])
def test_local_subprocess_boundary_integrates_with_worker_session_supervisor(
    tmp_path: Path,
    stop_before_request: bool,
) -> None:
    """Run LocalSubprocessBoundary through run_worker_session_attempt without supervisor changes."""
    backend = _local_boundary.LocalSubprocessBoundary(
        command=_python_script_command(_ECHO_AND_ERROR_WORKER),
        max_frame_bytes=4096,
        cleanup_timeout_s=5.0,
    )
    control = _worker_control.WorkerControl()
    monitor = _worker_resources.WorkerResourceMonitor(disk_path=tmp_path, memory_reserve_pct=1.0, disk_reserve_pct=1.0)
    reservations: dict[AttemptId, int] = {}
    policy = BoundaryPolicy(trust_mode=ExecutionTrustMode.PRIVATE, startup_timeout_s=10.0)

    async def start_attempt(_: int) -> None:
        """Start the local subprocess boundary with private trust policy."""
        await backend.start(policy)

    async def run_attempt(request: Callable[[bytes], Awaitable[bytes]]) -> bytes:
        """Send one framed request or observe a cooperative stop first."""
        if stop_before_request:
            control.request_stop(StopReason.PARENT_INTERRUPTED)
        frame = _execution_codec.encode_execution_message({"operation": "echo"}, (b"ping",), 1024, 4096)
        return await request(frame)

    async def exercise() -> tuple[bytes | None, tuple[Literal["memory", "disk"], ...]] | None:
        """Execute one supervised local attempt."""
        call = _worker_control.run_worker_session_attempt(
            control,
            monitor,
            start_attempt,
            run_attempt,
            backend.invoke,
            backend.close,
            reservations=reservations,
            attempt_id=AttemptId("1"),
            requested_cpus=1,
            poll_interval_s=60.0,
            grace_period_s=0.5,
        )
        if stop_before_request:
            with pytest.raises(_worker_control.WorkerAttemptStoppedError):
                await call
            return None
        return await call

    result = asyncio.run(exercise())
    assert reservations == {}
    if stop_before_request:
        assert control.stop_disposition.status is StopStatus.OBSERVED
    else:
        assert result is not None
        reply, exhausted = result
        assert exhausted == ()
        assert reply is not None
        meta, buffers = _execution_codec.decode_execution_message(reply, 1024)
        assert meta == {"mode": "private", "operation": "echo"}
        assert tuple(bytes(buf) for buf in buffers) == (b"ping",)
