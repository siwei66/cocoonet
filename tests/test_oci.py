"""Tests for worker OCI executable discovery."""

import asyncio
import json
import os
import re
import shutil
import sys
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

import pytest

from cocoonet import _oci, _worker_resources
from cocoonet._contracts.execution import (
    BoundaryPolicy,
    ConfirmedBoundaryFaultError,
    ExecutionTrustMode,
    ModelExecutionBoundary,
)


@dataclass(frozen=True, slots=True)
class _DockerWorkerEnvironment:
    """Provisioned Docker runtime, image IDs, and seccomp profile for live tests."""

    runtime: Path
    image_id: str
    ready_image_id: str
    seccomp_profile: Path
    seccomp_sha256: str


@pytest.fixture(scope="session")
def docker_worker_environment() -> Iterator[_DockerWorkerEnvironment]:
    """Start Docker and provision the default local worker image when host prerequisites exist."""
    try:
        runtime = _oci.resolve_oci_runtime("docker")
    except FileNotFoundError:
        pytest.skip("Docker executable is not installed on the host search path.")
    if os.name == "nt" and shutil.which("wsl.exe") is None:
        pytest.skip("WSL is not available for Docker on Windows.")

    image_override = os.environ.get("COCOONET_TEST_DOCKER_IMAGE_ID")
    ready_override = os.environ.get("COCOONET_TEST_DOCKER_READY_IMAGE_ID")
    profile_override = os.environ.get("COCOONET_TEST_DOCKER_SECCOMP_PROFILE")
    sha256_override = os.environ.get("COCOONET_TEST_DOCKER_SECCOMP_SHA256")

    async def provision() -> tuple[str, str]:
        """Ensure Docker is running and return pinned image IDs for live tests."""
        loop = asyncio.get_running_loop()
        try:
            await _oci.ensure_docker_runtime_ready(runtime, loop.time() + 60.0)
        except RuntimeError as error:
            if "no user-launchable startup command" in str(error):
                pytest.skip(str(error))
            raise
        if image_override and ready_override:
            return image_override, ready_override
        default_id = await _oci.ensure_docker_worker_image(
            runtime,
            "cocoonet-test-worker:latest",
            _oci.build_default_worker_dockerfile(),
            loop.time() + 180.0,
        )
        return image_override or default_id, ready_override or default_id

    image_id, ready_image_id = asyncio.run(provision())
    # Stage the bundled seccomp profile for the session unless explicit overrides are supplied.
    with TemporaryDirectory(prefix="cocoonet-test-seccomp-") as temp_dir:
        if profile_override and sha256_override:
            seccomp_profile = Path(profile_override)
            seccomp_sha256 = sha256_override
        else:
            profile_bytes, seccomp_sha256 = _oci.default_docker_seccomp_profile()
            seccomp_profile = Path(temp_dir) / "seccomp.json"
            seccomp_profile.write_bytes(profile_bytes)
        yield _DockerWorkerEnvironment(
            runtime=runtime,
            image_id=image_id,
            ready_image_id=ready_image_id,
            seccomp_profile=seccomp_profile,
            seccomp_sha256=seccomp_sha256,
        )


def test_resolve_oci_runtime_finds_selected_executable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve Docker using the host's filename and access rules."""
    filename = "docker.exe" if os.name == "nt" else "docker"
    executable = tmp_path / filename
    executable.touch(mode=0o700)
    monkeypatch.setenv("PATH", str(tmp_path))

    assert _oci.resolve_oci_runtime("docker") == executable


def test_resolve_oci_runtime_ignores_relative_entries_and_other_engines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject the selected engine when it is available only through a relative entry."""
    suffix = ".exe" if os.name == "nt" else ""
    (tmp_path / f"docker{suffix}").touch(mode=0o700)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / f"podman{suffix}").touch(mode=0o700)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", os.pathsep.join((".", str(bin_dir))))

    with pytest.raises(FileNotFoundError, match="docker"):
        _oci.resolve_oci_runtime("docker")


def test_read_oci_frame_reads_one_payload_at_a_time() -> None:
    """Read consecutive frames and accept the configured size limit."""

    async def exercise() -> None:
        """Feed two complete frames to one real stream reader."""
        reader = asyncio.StreamReader()
        reader.feed_data(b"\x00\x00\x00\x03abc\x00\x00\x00\x01d")
        reader.feed_eof()

        assert await _oci.read_oci_frame(reader, 3) == b"abc"
        assert await _oci.read_oci_frame(reader, 3) == b"d"
        assert reader.at_eof()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("size", "limit", "message"),
    [(0, 3, "OCI frame length 0"), (4, 3, "OCI frame length 4"), (1, 0, "max_frame_bytes must be positive")],
)
def test_read_oci_frame_rejects_invalid_size(size: int, limit: int, message: str) -> None:
    """Reject invalid length information before trying to read the payload."""

    async def exercise() -> None:
        """Feed only the header to distinguish size errors from EOF."""
        reader = asyncio.StreamReader()
        reader.feed_data(size.to_bytes(4, "big"))
        reader.feed_eof()

        with pytest.raises(ValueError, match=message):
            await _oci.read_oci_frame(reader, limit)

    asyncio.run(exercise())


@pytest.mark.parametrize("data", [b"\x00\x00", b"\x00\x00\x00\x03ab"])
def test_read_oci_frame_propagates_truncated_stream(data: bytes) -> None:
    """Report partial headers and payloads as incomplete reads."""

    async def exercise() -> None:
        """Close the stream with an incomplete frame buffered."""
        reader = asyncio.StreamReader()
        reader.feed_data(data)
        reader.feed_eof()

        with pytest.raises(asyncio.IncompleteReadError):
            await _oci.read_oci_frame(reader, 3)

    asyncio.run(exercise())


def test_write_oci_frame_validates_size_before_writing() -> None:
    """Reject invalid frames and write valid frames through a real pipe."""

    async def exercise() -> None:
        """Capture exactly the bytes sent to a child process."""
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            assert process.stdin is not None
            with pytest.raises(ValueError, match="OCI frame length 0"):
                await _oci.write_oci_frame(process.stdin, b"", 3)
            with pytest.raises(ValueError, match="OCI frame length 4"):
                await _oci.write_oci_frame(process.stdin, b"abcd", 3)
            with pytest.raises(ValueError, match="max_frame_bytes must be positive"):
                await _oci.write_oci_frame(process.stdin, b"a", 0)

            await _oci.write_oci_frame(process.stdin, b"abc", 3)
            await _oci.write_oci_frame(process.stdin, b"d", 3)
        finally:
            output, _ = await process.communicate()

        assert process.returncode == 0
        assert output == b"\x00\x00\x00\x03abc\x00\x00\x00\x01d"

    asyncio.run(exercise())


def test_await_oci_ready_consumes_only_the_readiness_frame() -> None:
    """Accept the expected marker and leave the next frame unread."""

    async def exercise() -> None:
        """Feed a readiness frame followed by one operation frame."""
        reader = asyncio.StreamReader()
        ready = b'{"status":"ready"}'
        reader.feed_data(len(ready).to_bytes(4, "big") + ready + b"\x00\x00\x00\x01x")

        await _oci.await_oci_ready(reader, asyncio.get_running_loop().time() + 1.0)

        assert await _oci.read_oci_frame(reader, 1) == b"x"

    asyncio.run(exercise())


def test_await_oci_ready_rejects_an_unexpected_marker() -> None:
    """Reject a complete frame with the wrong readiness value."""

    async def exercise() -> None:
        """Send a same-length marker so only the payload check can reject it."""
        reader = asyncio.StreamReader()
        payload = b'{"status":"error"}'
        reader.feed_data(len(payload).to_bytes(4, "big") + payload)

        with pytest.raises(ValueError, match="Unexpected OCI readiness frame"):
            await _oci.await_oci_ready(reader, asyncio.get_running_loop().time() + 1.0)

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("payload", "accepted"),
    [
        (b'{"status":"ready","trust_mode":"declarative"}', True),
        (b'{"status":"ready","trust_mode":"private"}', False),
        (b'{"status":"ready"}', False),
    ],
)
def test_await_oci_ready_checks_configured_trust_mode(payload: bytes, accepted: bool) -> None:
    """Accept the expected session marker and reject a different mode or probe."""

    async def exercise() -> None:
        """Feed one real readiness frame to the host reader."""
        reader = asyncio.StreamReader()
        reader.feed_data(len(payload).to_bytes(4, "big") + payload)
        ready = _oci.await_oci_ready(
            reader, asyncio.get_running_loop().time() + 1.0, expected_trust_mode=ExecutionTrustMode.DECLARATIVE
        )
        if accepted:
            await ready
        else:
            with pytest.raises(ValueError, match="Unexpected OCI readiness frame"):
                await ready

    asyncio.run(exercise())


@pytest.mark.parametrize("expired", [False, True])
def test_await_oci_ready_respects_the_startup_deadline(expired: bool) -> None:
    """Reject readiness after an expired or exhausted startup budget."""

    async def exercise() -> None:
        """Use a stalled stream or an already buffered marker after expiry."""
        reader = asyncio.StreamReader()
        if expired:
            ready = b'{"status":"ready"}'
            reader.feed_data(len(ready).to_bytes(4, "big") + ready)

        deadline = asyncio.get_running_loop().time() + (-1.0 if expired else 0.01)
        with pytest.raises(TimeoutError):
            await _oci.await_oci_ready(reader, deadline)

    asyncio.run(exercise())


def test_await_oci_ready_rejects_a_nonfinite_deadline() -> None:
    """Reject a deadline that cannot bound the startup handshake."""

    async def exercise() -> None:
        """Pass an infinite deadline to the real stream reader."""
        with pytest.raises(ValueError, match="deadline must be finite"):
            await _oci.await_oci_ready(asyncio.StreamReader(), float("inf"))

    asyncio.run(exercise())


@pytest.mark.parametrize("cpu_limit", [None, 2])
@pytest.mark.parametrize("gpu_request", [None, "device=0"])
def test_build_docker_run_command_declares_cpu_isolation_options(
    cpu_limit: int | None,
    gpu_request: str | None,
) -> None:
    """Build separate arguments for the executable, isolation, and optional GPU options."""
    runtime = Path.cwd() / "tool directory" / "docker"
    profile = Path.cwd() / "worker settings" / "seccomp.json"
    cpu_options = () if cpu_limit is None else ("--cpus=2",)
    gpu_options = () if gpu_request is None else ("--gpus=device=0",)

    assert _oci.build_docker_run_command(
        runtime,
        image="cocoonet-worker:local",
        container_name="cocoonet-test",
        seccomp_profile=profile,
        scratch_bytes=8192,
        shm_bytes=4096,
        cpu_limit=cpu_limit,
        gpu_request=gpu_request,
    ) == (
        str(runtime),
        "run",
        "--interactive",
        "--pull=never",
        "--name=cocoonet-test",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--security-opt=seccomp={profile}",
        "--user=65534:65534",
        "--ipc=private",
        *cpu_options,
        *gpu_options,
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,mode=1777,size=8192",
        "--shm-size=4096b",
        "cocoonet-worker:local",
    )


@pytest.mark.parametrize(("memory_bytes", "pids_limit"), [(67108864, 128), (None, 64), (67108864, None)])
def test_build_docker_run_command_declares_memory_and_pids_limits(
    memory_bytes: int | None,
    pids_limit: int | None,
) -> None:
    """Emit --memory and --pids-limit flags when configured."""
    runtime = Path.cwd() / "docker"
    profile = Path.cwd() / "seccomp.json"

    command = _oci.build_docker_run_command(
        runtime,
        image="cocoonet-worker:local",
        container_name="cocoonet-test",
        seccomp_profile=profile,
        scratch_bytes=8192,
        shm_bytes=4096,
        memory_bytes=memory_bytes,
        pids_limit=pids_limit,
    )

    assert (f"--memory={memory_bytes}b" in command) is (memory_bytes is not None)
    assert (f"--pids-limit={pids_limit}" in command) is (pids_limit is not None)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("runtime", Path("docker")),
        ("runtime", Path.cwd() / "podman"),
        ("image", ""),
        ("image", "--privileged"),
        ("container_name", ""),
        ("container_name", "--invalid"),
        ("seccomp_profile", Path("seccomp.json")),
        ("scratch_bytes", 0),
        ("shm_bytes", 0),
        ("cpu_limit", 0),
        ("cpu_limit", -1),
        ("memory_bytes", 0),
        ("memory_bytes", -1),
        ("pids_limit", 0),
        ("pids_limit", -1),
        ("gpu_request", ""),
        ("gpu_request", "--privileged"),
        ("gpu_request", "device=0 --privileged"),
    ],
)
def test_build_docker_run_command_rejects_invalid_settings(field: str, value: object) -> None:
    """Reject invalid worker settings before producing a launch command."""
    settings: dict[str, object] = {
        "runtime": Path.cwd() / "docker.exe",
        "image": "cocoonet-worker:local",
        "container_name": "cocoonet-test",
        "seccomp_profile": Path.cwd() / "seccomp.json",
        "scratch_bytes": 8192,
        "shm_bytes": 4096,
    }
    settings[field] = value
    build_command: Callable[..., tuple[str, ...]] = _oci.build_docker_run_command

    with pytest.raises(ValueError, match=field):
        build_command(**settings)


@pytest.mark.parametrize("config", [{}, {"Volumes": None}, {"Volumes": {}}])
def test_validate_docker_image_inspection_returns_full_id(config: dict[str, object]) -> None:
    """Use the full ID of the inspected Linux image without volumes."""
    image_id = "sha256:" + "a" * 64
    output = json.dumps([{"Id": image_id, "Os": "linux", "Config": config}]).encode("utf-8")

    assert _oci.validate_docker_image_inspection(output) == image_id


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"Os": "windows"}, "Os must be linux"),
        ({"Config": None}, "Config must be an object"),
        ({"Config": {"Volumes": {"/data": {}}}}, "Config.Volumes"),
        ({"Config": {"Volumes": []}}, "Config.Volumes"),
        ({"Id": "cocoonet-worker:local"}, "full lowercase SHA-256"),
    ],
)
def test_validate_docker_image_inspection_rejects_invalid_metadata(changes: dict[str, object], message: str) -> None:
    """Reject metadata that cannot identify a Linux image without volumes."""
    image: dict[str, object] = {"Id": "sha256:" + "a" * 64, "Os": "linux", "Config": {}}
    image.update(changes)
    output = json.dumps([image]).encode("utf-8")

    with pytest.raises(ValueError, match=message):
        _oci.validate_docker_image_inspection(output)


@pytest.mark.parametrize("output", [b"{", b"[]", b"[null]", b"[{},{}]"])
def test_validate_docker_image_inspection_requires_one_image_object(output: bytes) -> None:
    """Reject malformed JSON and results without one image object."""
    with pytest.raises(ValueError, match="Docker image inspection"):
        _oci.validate_docker_image_inspection(output)


def test_run_oci_control_command_returns_stdout() -> None:
    """Capture successful output from a real child process."""

    async def exercise() -> None:
        """Run the child with a finite execution budget."""
        command = (sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'output')")
        deadline = asyncio.get_running_loop().time() + 10.0

        assert await _oci.run_oci_control_command(command, deadline) == b"output"

    asyncio.run(exercise())


def test_run_oci_control_command_preserves_failed_process_output() -> None:
    """Expose the exit status and both output streams from a failed command."""

    async def exercise() -> None:
        """Run a child that emits diagnostics before exiting unsuccessfully."""
        command = (
            sys.executable,
            "-c",
            "import sys; sys.stdout.buffer.write(b'output'); sys.stderr.buffer.write(b'error'); sys.exit(7)",
        )
        deadline = asyncio.get_running_loop().time() + 10.0

        with pytest.raises(CalledProcessError) as captured:
            await _oci.run_oci_control_command(command, deadline)

        assert captured.value.returncode == 7
        assert captured.value.output == b"output"
        assert captured.value.stderr == b"error"

    asyncio.run(exercise())


def test_run_oci_control_command_rejects_an_expired_deadline() -> None:
    """Reject an expired budget before attempting to open a subprocess."""

    async def exercise() -> None:
        """Supply a missing executable to distinguish expiry from launch failure."""
        command = (str(Path(sys.executable) / "missing"),)
        deadline = asyncio.get_running_loop().time() - 1.0

        with pytest.raises(TimeoutError, match="deadline has expired"):
            await _oci.run_oci_control_command(command, deadline)

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("runtime", "deadline_offset", "startup_command", "poll_interval_s", "error", "message"),
    [
        (Path("docker"), 10.0, None, 0.5, ValueError, "absolute Docker executable"),
        (Path.cwd() / "podman", 10.0, None, 0.5, ValueError, "absolute Docker executable"),
        (Path.cwd() / "docker", float("inf"), None, 0.5, ValueError, "deadline must be finite"),
        (Path.cwd() / "docker", -1.0, None, 0.5, TimeoutError, "deadline has expired"),
        (Path.cwd() / "docker", 10.0, (), 0.5, ValueError, "startup_command"),
        (Path.cwd() / "docker", 10.0, ("Docker Desktop.exe",), 0.5, ValueError, "startup_command"),
        (Path.cwd() / "docker", 10.0, None, 0.0, ValueError, "poll_interval_s"),
        (Path.cwd() / "docker", 10.0, None, float("inf"), ValueError, "poll_interval_s"),
    ],
    ids=[
        "relative_runtime",
        "non_docker_runtime",
        "nonfinite_deadline",
        "expired_deadline",
        "empty_startup_command",
        "relative_startup_command",
        "nonpositive_poll_interval",
        "nonfinite_poll_interval",
    ],
)
def test_ensure_docker_runtime_ready_rejects_invalid_arguments(
    runtime: Path,
    deadline_offset: float,
    startup_command: tuple[str, ...] | None,
    poll_interval_s: float,
    error: type[Exception],
    message: str,
) -> None:
    """Reject invalid runtime, deadline, startup command, or poll interval before probing."""

    async def exercise() -> None:
        """Validate inputs against the running event loop's clock."""
        deadline = (
            deadline_offset if deadline_offset == float("inf") else asyncio.get_running_loop().time() + deadline_offset
        )
        with pytest.raises(error, match=message):
            await _oci.ensure_docker_runtime_ready(
                runtime,
                deadline,
                startup_command=startup_command,
                poll_interval_s=poll_interval_s,
            )

    asyncio.run(exercise())


def test_ensure_docker_runtime_ready_reports_server_version_for_running_daemon() -> None:
    """Validate that a local Docker engine starts or responds with a nonempty server version."""
    try:
        runtime = _oci.resolve_oci_runtime("docker")
    except FileNotFoundError:
        pytest.skip("Docker executable is not installed on the host search path.")
    if os.name == "nt" and shutil.which("wsl.exe") is None:
        pytest.skip("WSL is not available for Docker on Windows.")

    async def exercise() -> None:
        """Ensure the local Docker engine is running and reports a version."""
        deadline = asyncio.get_running_loop().time() + 60.0
        try:
            version = await _oci.ensure_docker_runtime_ready(runtime, deadline)
        except RuntimeError as error:
            if "no user-launchable startup command" in str(error):
                pytest.skip(str(error))
            raise
        assert version

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("runtime", "image", "message"),
    [
        (Path("docker"), "cocoonet-worker:local", "absolute Docker executable"),
        (Path.cwd() / "podman", "cocoonet-worker:local", "absolute Docker executable"),
        (Path.cwd() / "docker", "", "image must be nonempty"),
        (Path.cwd() / "docker", "--format=json", "image must be nonempty"),
    ],
)
def test_inspect_docker_image_rejects_invalid_arguments(runtime: Path, image: str, message: str) -> None:
    """Reject invalid inputs before attempting to open a subprocess."""

    async def exercise() -> None:
        """Validate inputs under a startup budget that permits inspection."""
        deadline = asyncio.get_running_loop().time() + 10.0
        with pytest.raises(ValueError, match=message):
            await _oci.inspect_docker_image(runtime, image, deadline)

    asyncio.run(exercise())


def test_inspect_docker_image_returns_the_id_of_a_local_worker_image(
    docker_worker_environment: _DockerWorkerEnvironment,
) -> None:
    """Inspect a real worker image provisioned in the test Docker engine."""
    runtime = docker_worker_environment.runtime
    image_id = docker_worker_environment.image_id

    async def exercise(expected_id: str) -> None:
        """Check the inspected ID against the provisioned image ID."""
        deadline = asyncio.get_running_loop().time() + 10.0
        assert await _oci.inspect_docker_image(runtime, expected_id, deadline) == expected_id

    asyncio.run(exercise(image_id))


def test_default_docker_seccomp_profile_matches_integrity_check(tmp_path: Path) -> None:
    """Return default-deny seccomp JSON killing network-family sockets with a matching SHA-256."""
    profile_bytes, expected_sha256 = _oci.default_docker_seccomp_profile()
    parsed = json.loads(profile_bytes.decode("utf-8"))

    assert parsed["defaultAction"] == "SCMP_ACT_ERRNO"
    assert parsed["defaultErrnoRet"] == 1
    rules = parsed["syscalls"]
    allowed_names = set(rules[0]["names"])
    assert rules[0]["action"] == "SCMP_ACT_ALLOW"
    for blocked in ("unshare", "setns", "keyctl", "io_uring_setup", "userfaultfd", "ptrace", "mount", "bpf"):
        assert blocked not in allowed_names
    assert {"names": ["clone3"], "action": "SCMP_ACT_ERRNO", "errnoRet": 38} in rules
    assert {
        "names": ["clone"],
        "action": "SCMP_ACT_ALLOW",
        "args": [{"index": 0, "value": 2114060288, "valueTwo": 0, "op": "SCMP_CMP_MASKED_EQ"}],
    } in rules
    assert {
        "names": ["socket", "socketpair"],
        "action": "SCMP_ACT_ALLOW",
        "args": [{"index": 0, "value": 1, "op": "SCMP_CMP_EQ"}],
    } in rules
    for domain in (2, 10, 16, 17):
        assert {
            "names": ["socket"],
            "action": "SCMP_ACT_KILL",
            "args": [{"index": 0, "value": domain, "op": "SCMP_CMP_EQ"}],
        } in rules
    assert re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is not None

    profile_path = tmp_path / "seccomp.json"
    profile_path.write_bytes(profile_bytes)
    assert _oci.read_approved_docker_seccomp_profile(profile_path, expected_sha256) == profile_bytes


def test_default_docker_seccomp_profile_blocks_dangerous_syscalls_and_kills_network_sockets(
    docker_worker_environment: _DockerWorkerEnvironment,
) -> None:
    """Enforce default-deny confinement in live Docker while allowing AF_UNIX and killing AF_INET."""
    runtime = docker_worker_environment.runtime

    async def exercise() -> None:
        """Run a live confinement probe and a live AF_INET kill probe under the bundled seccomp profile."""
        deadline = asyncio.get_running_loop().time() + 30.0
        probe = (
            "import ctypes, errno, multiprocessing, socket, threading; "
            "t = threading.Thread(target=lambda: None); t.start(); t.join(); "
            "s1, s2 = socket.socketpair(); s1.send(b'ok'); assert s2.recv(2) == b'ok'; s1.close(); s2.close(); "
            "p = multiprocessing.Process(target=lambda: None); p.start(); p.join(); assert p.exitcode == 0; "
            "libc = ctypes.CDLL(None, use_errno=True); "
            "r1 = libc.unshare(0x10000000); e1 = ctypes.get_errno(); "
            "assert r1 == -1 and e1 == errno.EPERM, (r1, e1); "
            "r2 = libc.syscall(250, 0, 0, 0, 0, 0); e2 = ctypes.get_errno(); "
            "assert r2 == -1 and e2 == errno.EPERM, (r2, e2); "
            "print('confined')"
        )
        output = await _oci.run_oci_control_command(
            (
                str(runtime),
                "run",
                "--rm",
                "--entrypoint",
                "python3",
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                f"--security-opt=seccomp={docker_worker_environment.seccomp_profile}",
                "--user=65534:65534",
                "--ipc=private",
                docker_worker_environment.ready_image_id,
                "-c",
                probe,
            ),
            deadline,
        )
        assert output.strip() == b"confined"

        with pytest.raises(CalledProcessError) as caught:
            await _oci.run_oci_control_command(
                (
                    str(runtime),
                    "run",
                    "--rm",
                    "--entrypoint",
                    "python3",
                    "--network=none",
                    "--read-only",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    f"--security-opt=seccomp={docker_worker_environment.seccomp_profile}",
                    "--user=65534:65534",
                    docker_worker_environment.ready_image_id,
                    "-c",
                    "import socket; socket.socket(socket.AF_INET, socket.SOCK_STREAM)",
                ),
                deadline,
            )
        assert caught.value.returncode == 159

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "base_image",
    ["", "--platform=linux/amd64", "python:3.12-slim\nRUN echo bad", "python 3.12"],
    ids=["empty", "leading_hyphen", "newline", "space"],
)
def test_build_default_worker_dockerfile_rejects_invalid_base_image(base_image: str) -> None:
    """Reject malformed base image references before generating a Dockerfile."""
    with pytest.raises(ValueError, match="base_image"):
        _oci.build_default_worker_dockerfile(base_image)


def test_build_default_worker_dockerfile_emits_ready_entrypoint_without_volumes() -> None:
    """Generate a minimal Linux Dockerfile without VOLUME declarations."""
    dockerfile = _oci.build_default_worker_dockerfile()
    assert dockerfile.startswith("FROM python:3.12-slim\nENTRYPOINT ")
    assert "VOLUME" not in dockerfile
    assert "ready" in dockerfile


def test_build_default_worker_dockerfile_launches_configured_module() -> None:
    """Generate an exec-form command for a module installed in the base image."""
    dockerfile = _oci.build_default_worker_dockerfile("cocoonet-runtime:local", entrypoint_module="worker.launch")
    base, entrypoint = dockerfile.splitlines()

    assert base == "FROM cocoonet-runtime:local"
    assert entrypoint.startswith("ENTRYPOINT ")
    assert json.loads(entrypoint.removeprefix("ENTRYPOINT ")) == ["python3", "-B", "-u", "-m", "worker.launch"]


@pytest.mark.parametrize("entrypoint_module", ["", "-c", "worker..launch", "worker/launch", "worker\nlaunch"])
def test_build_default_worker_dockerfile_rejects_invalid_entrypoint_module(entrypoint_module: str) -> None:
    """Reject module names that cannot identify an installed dotted module."""
    with pytest.raises(ValueError, match="entrypoint_module"):
        _oci.build_default_worker_dockerfile("cocoonet-runtime:local", entrypoint_module=entrypoint_module)


@pytest.mark.parametrize(
    ("runtime", "tag", "dockerfile", "deadline_offset", "error", "message"),
    [
        (Path("docker"), "worker:test", "FROM python:3.12-slim\n", 10.0, ValueError, "absolute Docker"),
        (Path.cwd() / "podman", "worker:test", "FROM python:3.12-slim\n", 10.0, ValueError, "absolute Docker"),
        (Path.cwd() / "docker", "", "FROM python:3.12-slim\n", 10.0, ValueError, "tag"),
        (Path.cwd() / "docker", "--file=bad", "FROM python:3.12-slim\n", 10.0, ValueError, "tag"),
        (Path.cwd() / "docker", "bad tag", "FROM python:3.12-slim\n", 10.0, ValueError, "tag"),
        (Path.cwd() / "docker", "worker:test", "   ", 10.0, ValueError, "dockerfile"),
        (Path.cwd() / "docker", "worker:test", "FROM python:3.12-slim\n", float("inf"), ValueError, "finite"),
        (Path.cwd() / "docker", "worker:test", "FROM python:3.12-slim\n", -1.0, TimeoutError, "expired"),
    ],
    ids=[
        "relative_runtime",
        "non_docker_runtime",
        "empty_tag",
        "flag_tag",
        "whitespace_tag",
        "empty_dockerfile",
        "nonfinite_deadline",
        "expired_deadline",
    ],
)
def test_ensure_docker_worker_image_rejects_invalid_arguments(
    runtime: Path,
    tag: str,
    dockerfile: str,
    deadline_offset: float,
    error: type[Exception],
    message: str,
) -> None:
    """Reject invalid image-provisioning arguments before invoking Docker."""

    async def exercise() -> None:
        """Validate arguments under the running event loop's clock."""
        deadline = (
            deadline_offset if deadline_offset == float("inf") else asyncio.get_running_loop().time() + deadline_offset
        )
        with pytest.raises(error, match=message):
            await _oci.ensure_docker_worker_image(runtime, tag, dockerfile, deadline)

    asyncio.run(exercise())


def test_ensure_docker_worker_image_builds_and_reuses_local_image() -> None:
    """Provision the default local worker image when Docker is available and reuse it."""
    try:
        runtime = _oci.resolve_oci_runtime("docker")
    except FileNotFoundError:
        pytest.skip("Docker executable is not installed on the host search path.")
    if os.name == "nt" and shutil.which("wsl.exe") is None:
        pytest.skip("WSL is not available for Docker on Windows.")

    async def exercise() -> None:
        """Start Docker if needed, build the default worker image, and verify reuse."""
        loop = asyncio.get_running_loop()
        try:
            await _oci.ensure_docker_runtime_ready(runtime, loop.time() + 60.0)
        except RuntimeError as error:
            if "no user-launchable startup command" in str(error):
                pytest.skip(str(error))
            raise

        tag = "cocoonet-test-worker:latest"
        dockerfile = _oci.build_default_worker_dockerfile()
        first_id = await _oci.ensure_docker_worker_image(runtime, tag, dockerfile, loop.time() + 180.0)
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", first_id) is not None

        reused_id = await _oci.ensure_docker_worker_image(runtime, tag, dockerfile, loop.time() + 30.0)
        assert reused_id == first_id

    asyncio.run(exercise())


def test_read_approved_docker_seccomp_profile_checks_exact_bytes(tmp_path: Path) -> None:
    """Return the approved bytes and reject the same file after modification."""
    profile = tmp_path / "seccomp.json"
    approved = b'{"defaultAction":"SCMP_ACT_ERRNO","syscalls":[]}\n'
    expected_sha256 = sha256(approved).hexdigest()
    profile.write_bytes(approved)

    assert _oci.read_approved_docker_seccomp_profile(profile, expected_sha256) == approved

    profile.write_bytes(approved.rstrip(b"\n"))
    with pytest.raises(ValueError, match="does not match the worker-approved digest"):
        _oci.read_approved_docker_seccomp_profile(profile, expected_sha256)


def test_read_approved_docker_seccomp_profile_rejects_bad_inputs() -> None:
    """Reject relative paths and malformed digests before reading a file."""
    with pytest.raises(ValueError, match="path must be absolute"):
        _oci.read_approved_docker_seccomp_profile(Path("seccomp.json"), "a" * 64)

    with pytest.raises(ValueError, match="expected_sha256"):
        _oci.read_approved_docker_seccomp_profile(Path.cwd() / "seccomp.json", "A" * 64)


def test_read_approved_docker_seccomp_profile_rejects_a_directory() -> None:
    """Reject an absolute path that points to a directory."""
    with pytest.raises(ValueError, match="regular file"):
        _oci.read_approved_docker_seccomp_profile(Path.cwd(), "a" * 64)


def test_stage_docker_seccomp_profile_preserves_bytes_and_removes_file(tmp_path: Path) -> None:
    """Expose the exact bytes during launch and remove the staged file on exit."""
    profile_bytes = b'{"defaultAction":"SCMP_ACT_ERRNO","syscalls":[]}\n'

    with _oci.stage_docker_seccomp_profile(profile_bytes, tmp_path) as staged:
        assert staged.parent == tmp_path
        assert staged.read_bytes() == profile_bytes

    assert not staged.exists()


def test_stage_docker_seccomp_profile_removes_file_after_launch_error(tmp_path: Path) -> None:
    """Remove the staged file when the caller fails inside the launch scope."""
    with pytest.raises(RuntimeError, match="launch failed"):
        with _oci.stage_docker_seccomp_profile(b"{}", tmp_path) as staged:
            assert staged.is_file()
            raise RuntimeError("launch failed")

    assert list(tmp_path.iterdir()) == []


def test_stage_docker_seccomp_profile_rejects_relative_directory() -> None:
    """Refuse a location that depends on the current working directory."""
    with pytest.raises(ValueError, match="staging_dir must be an absolute path"):
        with _oci.stage_docker_seccomp_profile(b"{}", Path(".")):
            pytest.fail("A relative staging directory was accepted.")


@pytest.mark.parametrize(
    ("runtime", "container_id", "message"),
    [
        (Path("docker"), "a" * 64, "absolute Docker executable"),
        (Path.cwd() / "podman", "a" * 64, "absolute Docker executable"),
        (Path.cwd() / "docker", "cocoonet-test", "full lowercase Docker container ID"),
        (Path.cwd() / "docker", "a" * 12, "full lowercase Docker container ID"),
        (Path.cwd() / "docker", "--force", "full lowercase Docker container ID"),
    ],
    ids=[
        "relative_runtime",
        "non_docker_runtime",
        "container_name",
        "short_container_id",
        "flag_container_id",
    ],
)
def test_remove_docker_container_rejects_invalid_identifiers(runtime: Path, container_id: str, message: str) -> None:
    """Reject ambiguous targets before opening a subprocess."""

    async def exercise() -> None:
        """Check identifiers with a cleanup deadline in the future."""
        deadline = asyncio.get_running_loop().time() + 10.0
        with pytest.raises(ValueError, match=message):
            await _oci.remove_docker_container(runtime, container_id, deadline)

    asyncio.run(exercise())


def test_remove_docker_container_is_repeatable_for_an_owned_container(
    docker_worker_environment: _DockerWorkerEnvironment,
) -> None:
    """Remove only a disposable container created by this integration test."""
    runtime = docker_worker_environment.runtime
    image_id = docker_worker_environment.image_id

    async def exercise(worker_image_id: str) -> None:
        """Create a stopped container, remove it twice, and verify absence."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10.0
        verified_image_id = await _oci.inspect_docker_image(runtime, worker_image_id, deadline)
        prefix = (str(runtime), "container")
        output = await _oci.run_oci_control_command((*prefix, "create", "--pull=never", verified_image_id), deadline)
        container_id = output.decode("ascii").strip()
        assert re.fullmatch(r"[0-9a-f]{64}", container_id) is not None

        try:
            await _oci.remove_docker_container(runtime, container_id, loop.time() + 10.0)
            await _oci.remove_docker_container(runtime, container_id, loop.time() + 10.0)
        finally:
            remaining = await _oci.run_oci_control_command(
                (*prefix, "ls", "--all", "--quiet", "--no-trunc", f"--filter=id={container_id}"),
                loop.time() + 10.0,
            )
            if remaining.split() == [container_id.encode("ascii")]:
                await _oci.run_oci_control_command((*prefix, "rm", "--force", container_id), loop.time() + 10.0)

        assert not remaining.strip()

    asyncio.run(exercise(image_id))


@pytest.mark.parametrize(
    ("runtime", "owner_token", "message"),
    [
        (Path("docker"), "a" * 32, "absolute Docker executable"),
        (Path.cwd() / "podman", "a" * 32, "absolute Docker executable"),
        (Path.cwd() / "docker", "a" * 31, "owner_token"),
        (Path.cwd() / "docker", "A" * 32, "owner_token"),
    ],
    ids=[
        "relative_runtime",
        "non_docker_runtime",
        "short_owner_token",
        "uppercase_owner_token",
    ],
)
def test_find_docker_container_by_owner_rejects_invalid_inputs(runtime: Path, owner_token: str, message: str) -> None:
    """Reject an invalid runtime or ownership token before running Docker."""

    async def exercise() -> None:
        """Use a deadline that allows a valid lookup to run."""
        deadline = asyncio.get_running_loop().time() + 10.0
        with pytest.raises(ValueError, match=message):
            await _oci.find_docker_container_by_owner(runtime, owner_token, deadline)

    asyncio.run(exercise())


def test_find_docker_container_by_owner_finds_only_the_labeled_container(
    docker_worker_environment: _DockerWorkerEnvironment,
) -> None:
    """Resolve the label of one stopped, disposable container."""
    runtime = docker_worker_environment.runtime
    image_id = docker_worker_environment.image_id

    async def exercise(worker_image_id: str) -> None:
        """Check lookup before and after creating the labeled container."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10.0
        verified_image = await _oci.inspect_docker_image(runtime, worker_image_id, deadline)
        owner_token = uuid4().hex
        assert await _oci.find_docker_container_by_owner(runtime, owner_token, deadline) is None

        output = await _oci.run_oci_control_command(
            (
                str(runtime),
                "container",
                "create",
                "--pull=never",
                f"--label=org.cocoonet.session={owner_token}",
                verified_image,
            ),
            deadline,
        )
        container_id = output.decode("ascii").strip()
        assert re.fullmatch(r"[0-9a-f]{64}", container_id) is not None
        try:
            assert await _oci.find_docker_container_by_owner(runtime, owner_token, loop.time() + 10.0) == container_id
        finally:
            await _oci.remove_docker_container(runtime, container_id, loop.time() + 10.0)

    asyncio.run(exercise(image_id))


@pytest.mark.parametrize(
    ("image_id", "owner_token", "cpu_limit", "gpu_request", "message"),
    [
        ("cocoonet-worker:local", "a" * 32, None, None, "image_id"),
        ("sha256:" + "a" * 64, "a" * 31, None, None, "owner_token"),
        ("sha256:" + "a" * 64, "a" * 32, 0, None, "cpu_limit"),
        ("sha256:" + "a" * 64, "a" * 32, None, "--privileged", "gpu_request"),
    ],
    ids=["unpinned_image_tag", "short_owner_token", "nonpositive_cpu_quota", "option_like_gpu_request"],
)
def test_create_docker_container_rejects_invalid_settings(
    image_id: str,
    owner_token: str,
    cpu_limit: int | None,
    gpu_request: str | None,
    message: str,
) -> None:
    """Reject invalid identity, CPU quota, or GPU request before contacting Docker."""

    async def exercise() -> None:
        """Validate settings while sufficient startup time remains."""
        deadline = asyncio.get_running_loop().time() + 10.0
        with pytest.raises(ValueError, match=message):
            await _oci.create_docker_container(
                Path.cwd() / "docker",
                image_id=image_id,
                container_name="cocoonet-test",
                owner_token=owner_token,
                seccomp_profile=Path.cwd() / "seccomp.json",
                scratch_bytes=8192,
                shm_bytes=4096,
                deadline=deadline,
                cpu_limit=cpu_limit,
                gpu_request=gpu_request,
            )

    asyncio.run(exercise())


def test_create_docker_container_records_ownership_before_start(
    docker_worker_environment: _DockerWorkerEnvironment,
) -> None:
    """Create and remove one stopped, disposable container on a Docker engine."""
    runtime = docker_worker_environment.runtime
    image_id = docker_worker_environment.image_id

    async def exercise(worker_image_id: str) -> None:
        """Verify the created state and recover by label if the create reply fails."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10.0
        verified_image = await _oci.inspect_docker_image(runtime, worker_image_id, deadline)
        owner_token = uuid4().hex
        profile_bytes = b'{"defaultAction":"SCMP_ACT_ERRNO","syscalls":[]}'
        container_id = None
        try:
            with (
                TemporaryDirectory() as work_dir,
                _oci.stage_docker_seccomp_profile(profile_bytes, Path(work_dir)) as profile,
            ):
                container_id = await _oci.create_docker_container(
                    runtime,
                    image_id=verified_image,
                    container_name=f"cocoonet-test-{owner_token}",
                    owner_token=owner_token,
                    seccomp_profile=profile,
                    scratch_bytes=8192,
                    shm_bytes=4096,
                    deadline=deadline,
                    cpu_limit=1,
                )

            assert await _oci.find_docker_container_by_owner(runtime, owner_token, loop.time() + 10.0) == container_id
            details = await _oci.run_oci_control_command(
                (
                    str(runtime),
                    "container",
                    "inspect",
                    "--format={{.State.Status}} {{.HostConfig.NanoCpus}}",
                    container_id,
                ),
                loop.time() + 10.0,
            )
            assert details.strip() == b"created 1000000000"
        finally:
            if container_id is None:
                container_id = await _oci.find_docker_container_by_owner(runtime, owner_token, loop.time() + 10.0)
            if container_id is not None:
                await _oci.remove_docker_container(runtime, container_id, loop.time() + 10.0)

    asyncio.run(exercise(image_id))


@pytest.mark.parametrize(
    ("container_id", "owner_token", "message"),
    [
        ("cocoonet-test", "a" * 32, "container_id"),
        ("a" * 64, "a" * 31, "owner_token"),
    ],
    ids=["container_name", "short_owner_token"],
)
def test_start_docker_container_rejects_invalid_identity(container_id: str, owner_token: str, message: str) -> None:
    """Reject invalid identity before opening a Docker attachment."""

    async def exercise() -> None:
        """Check startup inputs while budget remains."""
        deadline = asyncio.get_running_loop().time() + 10.0
        with pytest.raises(ValueError, match=message):
            await _oci.start_docker_container(Path.cwd() / "docker", container_id, owner_token, deadline)

    asyncio.run(exercise())


def test_start_docker_container_waits_for_ready_worker(
    docker_worker_environment: _DockerWorkerEnvironment,
) -> None:
    """Attach to a worker image that implements the readiness handshake."""
    runtime = docker_worker_environment.runtime
    image_id = docker_worker_environment.ready_image_id
    profile_bytes = _oci.read_approved_docker_seccomp_profile(
        docker_worker_environment.seccomp_profile,
        docker_worker_environment.seccomp_sha256,
    )

    async def exercise(worker_image_id: str) -> None:
        """Create, start, and remove only this test's labeled container."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10.0
        verified_image = await _oci.inspect_docker_image(runtime, worker_image_id, deadline)
        owner_token = uuid4().hex
        container_id = None
        process = None
        try:
            with (
                TemporaryDirectory() as work_dir,
                _oci.stage_docker_seccomp_profile(profile_bytes, Path(work_dir)) as profile,
            ):
                container_id = await _oci.create_docker_container(
                    runtime,
                    image_id=verified_image,
                    container_name=f"cocoonet-test-{owner_token}",
                    owner_token=owner_token,
                    seccomp_profile=profile,
                    scratch_bytes=8192,
                    shm_bytes=4096,
                    deadline=deadline,
                )
                process = await _oci.start_docker_container(runtime, container_id, owner_token, deadline)

            assert process.stdin is not None
            assert process.stdout is not None
            assert process.returncode is None
        finally:
            try:
                if container_id is None:
                    container_id = await _oci.find_docker_container_by_owner(runtime, owner_token, loop.time() + 10.0)
                if container_id is not None:
                    await _oci.remove_docker_container(runtime, container_id, loop.time() + 10.0)
            finally:
                if process is not None:
                    if process.returncode is None:
                        with suppress(ProcessLookupError):
                            process.kill()
                    await process.communicate()

    asyncio.run(exercise(image_id))


@pytest.mark.parametrize("invocation_timeout_s", [None, 10.0])
def test_invoke_docker_container_exchanges_consecutive_frames(invocation_timeout_s: float | None) -> None:
    """Exchange two frames over real pipes with or without a policy timeout."""

    async def exercise() -> None:
        """Use a child process as the peer for two binary exchanges."""
        peer = (
            "import sys\n"
            "for _ in range(2):\n"
            "    header = sys.stdin.buffer.read(4)\n"
            "    payload = sys.stdin.buffer.read(int.from_bytes(header, 'big'))\n"
            "    sys.stdout.buffer.write(header + payload)\n"
            "    sys.stdout.buffer.flush()\n"
        )
        policy = BoundaryPolicy(
            trust_mode=ExecutionTrustMode.DECLARATIVE,
            startup_timeout_s=10.0,
            invocation_timeout_s=invocation_timeout_s,
        )
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-c", peer, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
        )
        try:
            assert await _oci.invoke_docker_container(process, b"abc", 3, policy) == b"abc"
            assert await _oci.invoke_docker_container(process, b"d", 3, policy) == b"d"
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
            await process.communicate()

    asyncio.run(exercise())


def test_invoke_docker_container_times_out_waiting_for_reply() -> None:
    """Apply the invocation deadline while the reply stream is stalled."""

    async def exercise() -> None:
        """Use a child that waits for EOF without sending a reply."""
        policy = BoundaryPolicy(
            trust_mode=ExecutionTrustMode.DECLARATIVE,
            startup_timeout_s=10.0,
            invocation_timeout_s=0.05,
        )
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import sys; sys.stdin.buffer.read()",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            with pytest.raises(TimeoutError):
                await _oci.invoke_docker_container(process, b"a", 1, policy)
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
            await process.communicate()

    asyncio.run(exercise())


def test_close_docker_attachment_accepts_a_missing_process() -> None:
    """Allow cleanup when startup never opened a CLI attachment."""
    asyncio.run(_oci.close_docker_attachment(None))


def test_close_docker_attachment_reaps_the_child_and_allows_repeated_close() -> None:
    """Terminate a real child with open pipes and allow another cleanup call."""

    async def exercise() -> None:
        """Keep the child alive until the attachment is closed."""
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import sys; sys.stdin.buffer.read()",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            assert process.returncode is None
            await _oci.close_docker_attachment(process)
            assert process.returncode is not None
            await _oci.close_docker_attachment(process)
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
            await process.communicate()

    asyncio.run(exercise())


def test_close_docker_session_reaps_attachment_when_removal_times_out() -> None:
    """Close the real local child even when Docker removal cannot begin."""

    async def exercise() -> None:
        """Expire the removal deadline before it can launch Docker."""
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import sys; sys.stdin.buffer.read()",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            with pytest.raises(TimeoutError, match="deadline has expired"):
                await _oci.close_docker_session(
                    Path.cwd() / "docker",
                    owner_token="a" * 32,
                    container_id="b" * 64,
                    attachment=process,
                    deadline=asyncio.get_running_loop().time() - 1.0,
                )

            assert process.returncode is not None
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
            await process.communicate()

    asyncio.run(exercise())


@pytest.mark.parametrize("recorded_id", [False, True])
def test_close_docker_session_removes_owned_container(
    recorded_id: bool,
    docker_worker_environment: _DockerWorkerEnvironment,
) -> None:
    """Remove a disposable stopped container by known ID or ownership lookup."""
    runtime = docker_worker_environment.runtime
    image_id = docker_worker_environment.image_id

    async def exercise(worker_image_id: str) -> None:
        """Create only this test's labeled container and verify its removal."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10.0
        verified_image = await _oci.inspect_docker_image(runtime, worker_image_id, deadline)
        owner_token = uuid4().hex
        output = await _oci.run_oci_control_command(
            (
                str(runtime),
                "container",
                "create",
                "--pull=never",
                f"--label=org.cocoonet.session={owner_token}",
                verified_image,
            ),
            deadline,
        )
        container_id = output.decode("ascii").strip()
        assert re.fullmatch(r"[0-9a-f]{64}", container_id) is not None
        try:
            await _oci.close_docker_session(
                runtime,
                owner_token=owner_token,
                container_id=container_id if recorded_id else None,
                attachment=None,
                deadline=loop.time() + 10.0,
            )
            assert await _oci.find_docker_container_by_owner(runtime, owner_token, loop.time() + 10.0) is None
        finally:
            await _oci.remove_docker_container(runtime, container_id, loop.time() + 10.0)

    asyncio.run(exercise(image_id))


@pytest.mark.parametrize(
    ("startup_offset", "cleanup_timeout", "error", "message"),
    [
        (-1.0, 10.0, TimeoutError, "startup deadline has expired"),
        (10.0, 0.0, ValueError, "cleanup_timeout_s"),
        (10.0, float("inf"), ValueError, "cleanup_timeout_s"),
    ],
)
def test_open_docker_session_rejects_invalid_budgets(
    startup_offset: float, cleanup_timeout: float, error: type[Exception], message: str
) -> None:
    """Reject invalid budgets before the worker contacts Docker."""

    async def exercise() -> None:
        """Check startup with an executable path that need not exist."""
        with pytest.raises(error, match=message):
            await _oci.open_docker_session(
                Path.cwd() / "docker",
                image_id="sha256:" + "a" * 64,
                owner_token="b" * 32,
                seccomp_profile=Path.cwd() / "seccomp.json",
                scratch_bytes=8192,
                shm_bytes=4096,
                startup_deadline=asyncio.get_running_loop().time() + startup_offset,
                cleanup_timeout_s=cleanup_timeout,
            )

    asyncio.run(exercise())


def test_open_docker_session_forwards_gpu_request_validation() -> None:
    """Reject an invalid GPU request forwarded through session startup."""

    async def exercise() -> None:
        """Pass an option-like GPU request and verify the validation error."""
        with pytest.raises(ValueError, match="gpu_request"):
            await _oci.open_docker_session(
                Path.cwd() / "docker",
                image_id="sha256:" + "a" * 64,
                owner_token="b" * 32,
                seccomp_profile=Path.cwd() / "seccomp.json",
                scratch_bytes=8192,
                shm_bytes=4096,
                startup_deadline=asyncio.get_running_loop().time() + 10.0,
                cleanup_timeout_s=10.0,
                gpu_request="--privileged",
            )

    asyncio.run(exercise())


def test_open_docker_session_returns_ready_attachment(
    docker_worker_environment: _DockerWorkerEnvironment,
) -> None:
    """Open and close one session on a Docker engine."""
    runtime = docker_worker_environment.runtime
    image_id = docker_worker_environment.ready_image_id
    profile_bytes = _oci.read_approved_docker_seccomp_profile(
        docker_worker_environment.seccomp_profile,
        docker_worker_environment.seccomp_sha256,
    )

    async def exercise(worker_image_id: str) -> None:
        """Verify that the ready attachment belongs to the created container."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10.0
        verified_image = await _oci.inspect_docker_image(runtime, worker_image_id, deadline)
        owner_token = uuid4().hex
        container_id = None
        attachment = None
        try:
            with (
                TemporaryDirectory() as work_dir,
                _oci.stage_docker_seccomp_profile(profile_bytes, Path(work_dir)) as profile,
            ):
                container_id, attachment = await _oci.open_docker_session(
                    runtime,
                    image_id=verified_image,
                    owner_token=owner_token,
                    seccomp_profile=profile,
                    scratch_bytes=8192,
                    shm_bytes=4096,
                    startup_deadline=deadline,
                    cleanup_timeout_s=10.0,
                    cpu_limit=1,
                )

            assert attachment.returncode is None
            assert await _oci.find_docker_container_by_owner(runtime, owner_token, loop.time() + 10.0) == container_id
            quota = await _oci.run_oci_control_command(
                (str(runtime), "container", "inspect", "--format={{.HostConfig.NanoCpus}}", container_id),
                loop.time() + 10.0,
            )
            assert quota.strip() == b"1000000000"
        finally:
            await _oci.close_docker_session(
                runtime,
                owner_token=owner_token,
                container_id=container_id,
                attachment=attachment,
                deadline=loop.time() + 10.0,
            )

    asyncio.run(exercise(image_id))


def test_open_docker_session_rejects_probe_readiness_when_trust_mode_is_required(
    docker_worker_environment: _DockerWorkerEnvironment,
) -> None:
    """Reject the probe image and remove its container after the failed handshake."""
    runtime = docker_worker_environment.runtime
    profile_bytes = _oci.read_approved_docker_seccomp_profile(
        docker_worker_environment.seccomp_profile,
        docker_worker_environment.seccomp_sha256,
    )

    async def exercise() -> None:
        """Check startup rejection and ownership cleanup on the Docker engine."""
        loop = asyncio.get_running_loop()
        owner_token = uuid4().hex
        container_id = None
        attachment = None
        try:
            with (
                TemporaryDirectory() as work_dir,
                _oci.stage_docker_seccomp_profile(profile_bytes, Path(work_dir)) as profile,
                pytest.raises(ValueError, match="Unexpected OCI readiness frame"),
            ):
                container_id, attachment = await _oci.open_docker_session(
                    runtime,
                    image_id=docker_worker_environment.ready_image_id,
                    owner_token=owner_token,
                    seccomp_profile=profile,
                    scratch_bytes=8192,
                    shm_bytes=4096,
                    startup_deadline=loop.time() + 10.0,
                    cleanup_timeout_s=10.0,
                    expected_trust_mode=ExecutionTrustMode.DECLARATIVE,
                )
            assert await _oci.find_docker_container_by_owner(runtime, owner_token, loop.time() + 10.0) is None
        finally:
            await _oci.close_docker_session(
                runtime,
                owner_token=owner_token,
                container_id=container_id,
                attachment=attachment,
                deadline=loop.time() + 10.0,
            )

    asyncio.run(exercise())


def test_oci_container_backend_rejects_invocation_before_start() -> None:
    """Use the boundary protocol and close an unused backend repeatedly."""
    backend: ModelExecutionBoundary = _oci.OCIContainerBackend(
        runtime=Path.cwd() / "docker",
        image="cocoonet-worker:local",
        seccomp_profile=Path.cwd() / "seccomp.json",
        seccomp_sha256="a" * 64,
        staging_dir=Path.cwd(),
        scratch_bytes=8192,
        shm_bytes=4096,
        max_frame_bytes=4096,
        cleanup_timeout_s=10.0,
    )

    async def exercise() -> None:
        """Check that the backend requires a ready session for invocations."""
        with pytest.raises(RuntimeError, match="unavailable for invocation"):
            await backend.invoke(b"request")
        await backend.close()
        await backend.close()

    asyncio.run(exercise())


def test_oci_container_backend_rejects_nonpositive_cpu_quota() -> None:
    """Reject an invalid worker CPU quota before starting a session."""
    with pytest.raises(ValueError, match="cpu_limit"):
        _oci.OCIContainerBackend(
            runtime=Path.cwd() / "docker",
            image="cocoonet-worker:local",
            seccomp_profile=Path.cwd() / "seccomp.json",
            seccomp_sha256="a" * 64,
            staging_dir=Path.cwd(),
            scratch_bytes=8192,
            shm_bytes=4096,
            max_frame_bytes=4096,
            cleanup_timeout_s=10.0,
            cpu_limit=0,
        )


@pytest.mark.parametrize("gpu_request", ["", "--privileged", "device=0 --privileged"])
def test_oci_container_backend_rejects_invalid_gpu_request(gpu_request: str) -> None:
    """Reject an invalid worker GPU specification before starting a session."""
    with pytest.raises(ValueError, match="gpu_request"):
        _oci.OCIContainerBackend(
            runtime=Path.cwd() / "docker",
            image="cocoonet-worker:local",
            seccomp_profile=Path.cwd() / "seccomp.json",
            seccomp_sha256="a" * 64,
            staging_dir=Path.cwd(),
            scratch_bytes=8192,
            shm_bytes=4096,
            max_frame_bytes=4096,
            cleanup_timeout_s=10.0,
            gpu_request=gpu_request,
        )


def test_oci_container_backend_starts_and_closes_owned_session(
    docker_worker_environment: _DockerWorkerEnvironment,
) -> None:
    """Start and close a single disposable session on a Docker engine."""
    runtime = docker_worker_environment.runtime
    profile_path = docker_worker_environment.seccomp_profile
    expected_sha256 = docker_worker_environment.seccomp_sha256

    async def exercise() -> None:
        """Verify ownership during startup and absence after repeated close."""
        # Run a minimal container that emits the declarative marker and stays attached.
        entrypoint = [
            "python3",
            "-B",
            "-u",
            "-c",
            "import sys; "
            'payload = b\'{"status":"ready","trust_mode":"declarative"}\'; '
            "sys.stdout.buffer.write(len(payload).to_bytes(4, 'big') + payload); "
            "sys.stdout.buffer.flush(); "
            "sys.stdin.buffer.read()",
        ]
        worker_image_id = await _oci.ensure_docker_worker_image(
            runtime,
            "cocoonet-test-declarative-ready:latest",
            f"FROM python:3.12-slim\nENTRYPOINT {json.dumps(entrypoint)}\n",
            asyncio.get_running_loop().time() + 180.0,
        )
        with TemporaryDirectory() as staging_dir:
            backend = _oci.OCIContainerBackend(
                runtime=runtime,
                image=worker_image_id,
                seccomp_profile=profile_path,
                seccomp_sha256=expected_sha256,
                staging_dir=Path(staging_dir),
                scratch_bytes=8192,
                shm_bytes=4096,
                max_frame_bytes=4096,
                cleanup_timeout_s=10.0,
                cpu_limit=1,
            )
            policy = BoundaryPolicy(trust_mode=ExecutionTrustMode.DECLARATIVE, startup_timeout_s=10.0)
            try:
                await backend.start(policy)
                owner_token = backend._owner_token
                container_id = backend._container_id
                assert owner_token is not None
                assert container_id is not None
                deadline = asyncio.get_running_loop().time() + 10.0
                assert await _oci.find_docker_container_by_owner(runtime, owner_token, deadline) == container_id
                quota = await _oci.run_oci_control_command(
                    (str(runtime), "container", "inspect", "--format={{.HostConfig.NanoCpus}}", container_id),
                    deadline,
                )
                assert quota.strip() == b"1000000000"
                monitor = _worker_resources.WorkerResourceMonitor(
                    disk_path=Path(staging_dir), memory_reserve_pct=100.0, disk_reserve_pct=100.0
                )
                exhausted = await _worker_resources.enforce_worker_resource_limits(
                    monitor, asyncio.Event(), backend.close, poll_interval_s=60.0
                )
                assert exhausted == ("memory", "disk")
            finally:
                await backend.close()

            await backend.close()
            deadline = asyncio.get_running_loop().time() + 10.0
            assert await _oci.find_docker_container_by_owner(runtime, owner_token, deadline) is None

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("exit_code", "expected_kind"),
    [(0, None), (7, "boundary_crash"), (159, "sandbox_violation")],
)
def test_oci_container_backend_confirms_crash_only_after_nonzero_exit(
    docker_worker_environment: _DockerWorkerEnvironment,
    exit_code: int,
    expected_kind: Literal["sandbox_violation", "boundary_crash"] | None,
) -> None:
    """Distinguish exit zero, confirmed crashes, and SIGSYS sandbox violations."""
    runtime = docker_worker_environment.runtime

    async def exercise() -> None:
        """Launch a disposable worker that exits after accepting one byte."""
        entrypoint = [
            "python3",
            "-B",
            "-u",
            "-c",
            "import sys; "
            'payload = b\'{"status":"ready","trust_mode":"declarative"}\'; '
            "sys.stdout.buffer.write(len(payload).to_bytes(4, 'big') + payload); "
            "sys.stdout.buffer.flush(); "
            f"sys.stdin.buffer.read(1); sys.exit({exit_code})",
        ]
        image = await _oci.ensure_docker_worker_image(
            runtime,
            f"cocoonet-test-worker-exit-{exit_code}:latest",
            f"FROM python:3.12-slim\nENTRYPOINT {json.dumps(entrypoint)}\n",
            asyncio.get_running_loop().time() + 180.0,
        )
        with TemporaryDirectory() as staging_dir:
            backend = _oci.OCIContainerBackend(
                runtime=runtime,
                image=image,
                seccomp_profile=docker_worker_environment.seccomp_profile,
                seccomp_sha256=docker_worker_environment.seccomp_sha256,
                staging_dir=Path(staging_dir),
                scratch_bytes=8192,
                shm_bytes=4096,
                max_frame_bytes=4096,
                cleanup_timeout_s=10.0,
            )
            policy = BoundaryPolicy(trust_mode=ExecutionTrustMode.DECLARATIVE, startup_timeout_s=10.0)
            try:
                await backend.start(policy)
                expected_error = (
                    ConfirmedBoundaryFaultError if expected_kind is not None else asyncio.IncompleteReadError
                )
                with pytest.raises(expected_error) as caught:
                    await backend.invoke(b"request")
                if isinstance(caught.value, ConfirmedBoundaryFaultError):
                    assert caught.value.kind == expected_kind
                    assert caught.value.stage == "invocation"
                    assert isinstance(caught.value.error, asyncio.IncompleteReadError)
            finally:
                await backend.close()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("exit_code", "expected_kind"),
    [(0, None), (7, "boundary_crash"), (159, "sandbox_violation")],
)
def test_oci_container_backend_classifies_pre_exited_attachment_before_invoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exit_code: int,
    expected_kind: Literal["sandbox_violation", "boundary_crash"] | None,
) -> None:
    """Confirm nonzero Docker container exit when the attachment already exited before invoke."""

    async def exercise() -> None:
        """Inspect a backend whose attachment process already exited prior to invoke."""
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            f"import sys; sys.exit({exit_code})",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        await proc.wait()

        async def fake_wait(command: tuple[str, ...], deadline: float, /) -> bytes:
            """Return the simulated container wait exit status."""
            assert command[-2:] == ("wait", "a" * 64)
            return f"{exit_code}\n".encode("ascii")

        monkeypatch.setattr(_oci, "run_oci_control_command", fake_wait)
        backend = _oci.OCIContainerBackend(
            runtime=tmp_path / ("docker.exe" if os.name == "nt" else "docker"),
            image="cocoonet-worker:local",
            seccomp_profile=tmp_path / "seccomp.json",
            seccomp_sha256="a" * 64,
            staging_dir=tmp_path,
            scratch_bytes=8192,
            shm_bytes=4096,
            max_frame_bytes=4096,
            cleanup_timeout_s=5.0,
        )
        backend._policy = BoundaryPolicy(trust_mode=ExecutionTrustMode.DECLARATIVE, startup_timeout_s=5.0)
        backend._container_id = "a" * 64
        backend._attachment = proc

        expected_error = ConfirmedBoundaryFaultError if expected_kind is not None else RuntimeError
        with pytest.raises(expected_error) as caught:
            await backend.invoke(b"request")
        if isinstance(caught.value, ConfirmedBoundaryFaultError):
            assert caught.value.kind == expected_kind
            assert caught.value.stage == "invocation"

    asyncio.run(exercise())


def test_start_worker_attempt_rejects_exhausted_ram_before_docker_start() -> None:
    """Reject startup on exhausted RAM before touching the configured Docker backend."""
    directory = Path(__file__).resolve().parent
    monitor = _worker_resources.WorkerResourceMonitor(
        disk_path=directory, memory_reserve_pct=100.0, disk_reserve_pct=20.0
    )
    policy = BoundaryPolicy(trust_mode=ExecutionTrustMode.DECLARATIVE, startup_timeout_s=10.0)

    async def start_backend(cpu_limit: int) -> None:
        """Start the actual backend with the supplied CPU quota."""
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
            cpu_limit=cpu_limit,
        )
        try:
            await backend.start(policy)
        finally:
            await backend.close()

    async def exercise() -> None:
        """Check that the admission error precedes OCI preflight."""
        with pytest.raises(RuntimeError, match="Worker RAM reserve"):
            await _worker_resources.start_worker_attempt(monitor, start_backend, reserved_cpus=0, requested_cpus=1)

    asyncio.run(exercise())
