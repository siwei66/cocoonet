"""Host-side discovery for the worker's OCI backend."""

import json
import os
import re
import shutil
import sys
from asyncio import (
    IncompleteReadError,
    StreamReader,
    StreamWriter,
    create_subprocess_exec,
    create_task,
    get_running_loop,
    shield,
    sleep,
    timeout,
    timeout_at,
    to_thread,
)
from asyncio.subprocess import DEVNULL, PIPE, Process
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from hashlib import sha256
from math import isfinite
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Literal
from uuid import uuid4

from cocoonet._contracts.execution import BoundaryPolicy, ConfirmedBoundaryFaultError, ExecutionTrustMode

_FRAME_HEADER_BYTES = 4
_READY_PAYLOAD = b'{"status":"ready"}'
_DOCKER_SESSION_LABEL = "org.cocoonet.session"
# Default-deny unprivileged Linux allowlist modeled on Docker's built-in profile, with
# AF_UNIX-only sockets/socketpair and SIGSYS kill (exit 159) on network-family sockets.
_DEFAULT_DOCKER_SECCOMP_ALLOWED_SYSCALLS: tuple[str, ...] = (
    "_llseek",
    "_newselect",
    "accept",
    "accept4",
    "access",
    "alarm",
    "arch_prctl",
    "bind",
    "brk",
    "capget",
    "chdir",
    "chmod",
    "chown",
    "chown32",
    "clock_getres",
    "clock_getres_time64",
    "clock_gettime",
    "clock_gettime64",
    "clock_nanosleep",
    "clock_nanosleep_time64",
    "close",
    "close_range",
    "connect",
    "copy_file_range",
    "creat",
    "dup",
    "dup2",
    "dup3",
    "epoll_create",
    "epoll_create1",
    "epoll_ctl",
    "epoll_ctl_old",
    "epoll_pwait",
    "epoll_pwait2",
    "epoll_wait",
    "epoll_wait_old",
    "eventfd",
    "eventfd2",
    "execve",
    "execveat",
    "exit",
    "exit_group",
    "faccessat",
    "faccessat2",
    "fadvise64",
    "fadvise64_64",
    "fallocate",
    "fchdir",
    "fchmod",
    "fchmodat",
    "fchmodat2",
    "fchown",
    "fchown32",
    "fchownat",
    "fcntl",
    "fcntl64",
    "fdatasync",
    "fgetxattr",
    "flistxattr",
    "flock",
    "fork",
    "fremovexattr",
    "fsetxattr",
    "fstat",
    "fstat64",
    "fstatat64",
    "fstatfs",
    "fstatfs64",
    "fsync",
    "ftruncate",
    "ftruncate64",
    "futex",
    "futex_time64",
    "futex_waitv",
    "futimesat",
    "get_robust_list",
    "get_thread_area",
    "getcpu",
    "getcwd",
    "getdents",
    "getdents64",
    "getegid",
    "getegid32",
    "geteuid",
    "geteuid32",
    "getgid",
    "getgid32",
    "getgroups",
    "getgroups32",
    "getitimer",
    "getpeername",
    "getpgid",
    "getpgrp",
    "getpid",
    "getppid",
    "getpriority",
    "getrandom",
    "getresgid",
    "getresgid32",
    "getresuid",
    "getresuid32",
    "getrlimit",
    "getrusage",
    "getsid",
    "getsockname",
    "getsockopt",
    "gettid",
    "gettimeofday",
    "getuid",
    "getuid32",
    "getxattr",
    "inotify_add_watch",
    "inotify_init",
    "inotify_init1",
    "inotify_rm_watch",
    "io_cancel",
    "io_destroy",
    "io_getevents",
    "io_pgetevents",
    "io_pgetevents_time64",
    "io_setup",
    "io_submit",
    "ioctl",
    "ioprio_get",
    "ioprio_set",
    "ipc",
    "kill",
    "landlock_add_rule",
    "landlock_create_ruleset",
    "landlock_restrict_self",
    "lchown",
    "lchown32",
    "lgetxattr",
    "link",
    "linkat",
    "listen",
    "listxattr",
    "llistxattr",
    "lremovexattr",
    "lseek",
    "lsetxattr",
    "lstat",
    "lstat64",
    "madvise",
    "membarrier",
    "memfd_create",
    "mincore",
    "mkdir",
    "mkdirat",
    "mlock",
    "mlock2",
    "mlockall",
    "mmap",
    "mmap2",
    "mprotect",
    "mq_getsetattr",
    "mq_notify",
    "mq_open",
    "mq_timedreceive",
    "mq_timedreceive_time64",
    "mq_timedsend",
    "mq_timedsend_time64",
    "mq_unlink",
    "mremap",
    "msgctl",
    "msgget",
    "msgrcv",
    "msgsnd",
    "msync",
    "munlock",
    "munlockall",
    "munmap",
    "nanosleep",
    "newfstatat",
    "open",
    "openat",
    "openat2",
    "pause",
    "pidfd_open",
    "pidfd_send_signal",
    "pipe",
    "pipe2",
    "pkey_alloc",
    "pkey_free",
    "pkey_mprotect",
    "poll",
    "ppoll",
    "ppoll_time64",
    "prctl",
    "pread64",
    "preadv",
    "preadv2",
    "prlimit64",
    "pselect6",
    "pselect6_time64",
    "pwrite64",
    "pwritev",
    "pwritev2",
    "read",
    "readahead",
    "readlink",
    "readlinkat",
    "readv",
    "recv",
    "recvfrom",
    "recvmmsg",
    "recvmmsg_time64",
    "recvmsg",
    "remap_file_pages",
    "removexattr",
    "rename",
    "renameat",
    "renameat2",
    "restart_syscall",
    "rmdir",
    "rseq",
    "rt_sigaction",
    "rt_sigpending",
    "rt_sigprocmask",
    "rt_sigqueueinfo",
    "rt_sigreturn",
    "rt_sigsuspend",
    "rt_sigtimedwait",
    "rt_sigtimedwait_time64",
    "rt_tgsigqueueinfo",
    "sched_get_priority_max",
    "sched_get_priority_min",
    "sched_getaffinity",
    "sched_getattr",
    "sched_getparam",
    "sched_getscheduler",
    "sched_rr_get_interval",
    "sched_rr_get_interval_time64",
    "sched_setaffinity",
    "sched_setattr",
    "sched_setparam",
    "sched_setscheduler",
    "sched_yield",
    "select",
    "semctl",
    "semget",
    "semop",
    "semtimedop",
    "semtimedop_time64",
    "send",
    "sendfile",
    "sendfile64",
    "sendmmsg",
    "sendmsg",
    "sendto",
    "set_robust_list",
    "set_thread_area",
    "set_tid_address",
    "setfsgid",
    "setfsgid32",
    "setfsuid",
    "setfsuid32",
    "setgid",
    "setgid32",
    "setgroups",
    "setgroups32",
    "setitimer",
    "setpgid",
    "setpriority",
    "setregid",
    "setregid32",
    "setresgid",
    "setresgid32",
    "setresuid",
    "setresuid32",
    "setreuid",
    "setreuid32",
    "setrlimit",
    "setsid",
    "setsockopt",
    "setuid",
    "setuid32",
    "setxattr",
    "shmat",
    "shmctl",
    "shmdt",
    "shmget",
    "shutdown",
    "sigaltstack",
    "signalfd",
    "signalfd4",
    "sigprocmask",
    "sigreturn",
    "splice",
    "stat",
    "stat64",
    "statfs",
    "statfs64",
    "statx",
    "symlink",
    "symlinkat",
    "sync",
    "sync_file_range",
    "syncfs",
    "sysinfo",
    "tee",
    "tgkill",
    "time",
    "timer_create",
    "timer_delete",
    "timer_getoverrun",
    "timer_gettime",
    "timer_gettime64",
    "timer_settime",
    "timer_settime64",
    "timerfd_create",
    "timerfd_gettime",
    "timerfd_gettime64",
    "timerfd_settime",
    "timerfd_settime64",
    "times",
    "tkill",
    "truncate",
    "truncate64",
    "ugetrlimit",
    "umask",
    "uname",
    "unlink",
    "unlinkat",
    "utime",
    "utimensat",
    "utimensat_time64",
    "utimes",
    "vfork",
    "vmsplice",
    "wait4",
    "waitid",
    "waitpid",
    "write",
    "writev",
)
_DEFAULT_DOCKER_SECCOMP_BYTES = (
    json.dumps(
        {
            "defaultAction": "SCMP_ACT_ERRNO",
            "defaultErrnoRet": 1,
            "syscalls": [
                {"names": list(_DEFAULT_DOCKER_SECCOMP_ALLOWED_SYSCALLS), "action": "SCMP_ACT_ALLOW"},
                # Return ENOSYS for clone3 so glibc falls back to namespace-filtered clone.
                {"names": ["clone3"], "action": "SCMP_ACT_ERRNO", "errnoRet": 38},
                # Allow clone only when no namespace-creation flags (0x7e020000) are set.
                {
                    "names": ["clone"],
                    "action": "SCMP_ACT_ALLOW",
                    "args": [{"index": 0, "value": 2114060288, "valueTwo": 0, "op": "SCMP_CMP_MASKED_EQ"}],
                },
                # Allow AF_UNIX sockets and socketpair for local IPC (multiprocessing/joblib).
                {
                    "names": ["socket", "socketpair"],
                    "action": "SCMP_ACT_ALLOW",
                    "args": [{"index": 0, "value": 1, "op": "SCMP_CMP_EQ"}],
                },
                # Kill network-family socket creation with SIGSYS (exit 159 -> sandbox_violation).
                {
                    "names": ["socket"],
                    "action": "SCMP_ACT_KILL",
                    "args": [{"index": 0, "value": 2, "op": "SCMP_CMP_EQ"}],
                },
                {
                    "names": ["socket"],
                    "action": "SCMP_ACT_KILL",
                    "args": [{"index": 0, "value": 10, "op": "SCMP_CMP_EQ"}],
                },
                {
                    "names": ["socket"],
                    "action": "SCMP_ACT_KILL",
                    "args": [{"index": 0, "value": 16, "op": "SCMP_CMP_EQ"}],
                },
                {
                    "names": ["socket"],
                    "action": "SCMP_ACT_KILL",
                    "args": [{"index": 0, "value": 17, "op": "SCMP_CMP_EQ"}],
                },
            ],
        },
        separators=(",", ":"),
    ).encode("utf-8")
    + b"\n"
)
_DEFAULT_DOCKER_SECCOMP_SHA256 = sha256(_DEFAULT_DOCKER_SECCOMP_BYTES).hexdigest()


def resolve_oci_runtime(runtime: Literal["docker"], /) -> Path:
    """Locate the worker-selected Docker executable on the host.

    Parameters
    ----------
    runtime : {"docker"}
        Runtime selected by the worker configuration.

    Returns
    -------
    pathlib.Path
        First executable for the selected runtime in an absolute directory
        on the worker's search path.

    Raises
    ------
    ValueError
        If runtime is outside the supported Docker runtime name.
    FileNotFoundError
        If the selected executable cannot be found.

    Notes
    -----
    Discovery assumes a worker-controlled search path. The backend must
    establish isolation and complete the handshake before accepting work.

    Node usage scope: Worker - Locates the configured OCI executable.
    """
    if runtime != "docker":
        raise ValueError(f"Unsupported OCI runtime {runtime!r}; only 'docker' is supported.")
    filename = f"{runtime}.exe" if os.name == "nt" else runtime

    # Ignore working-directory-relative entries when resolving a worker tool.
    for entry in os.get_exec_path():
        directory = Path(entry)
        if not directory.is_absolute():
            continue
        candidate = directory / filename
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    raise FileNotFoundError(f"OCI runtime {runtime!r} was not found on the worker's absolute search path.")


async def read_oci_frame(reader: StreamReader, max_frame_bytes: int, /) -> bytes:
    """Read one bounded frame from the OCI backend's output stream.

    Parameters
    ----------
    reader : StreamReader
        Stream positioned at the start of a frame header.
    max_frame_bytes : int
        Positive worker-controlled limit on payload bytes per frame.

    Returns
    -------
    bytes
        The complete frame payload with its length header removed.

    Raises
    ------
    TypeError
        If either argument has an incorrect runtime type.
    ValueError
        If the configured limit is nonpositive or the frame length is
        zero or above the limit.
    asyncio.IncompleteReadError
        If the stream ends before the complete header or payload arrives.

    Notes
    -----
    The header is a four-byte unsigned big-endian payload length. The
    caller handles exchange deadlines and decodes the returned payload.

    Node usage scope: Worker - Reads a bounded frame from the isolated session.
    """
    if max_frame_bytes < 1:
        raise ValueError("max_frame_bytes must be positive.")

    # Check the announced size before requesting any payload bytes.
    header = await reader.readexactly(_FRAME_HEADER_BYTES)
    size = int.from_bytes(header, "big")
    if not 1 <= size <= max_frame_bytes:
        raise ValueError(f"OCI frame length {size} is outside 1 through {max_frame_bytes} bytes.")

    return await reader.readexactly(size)


async def write_oci_frame(writer: StreamWriter, payload: bytes, max_frame_bytes: int, /) -> None:
    """Write one bounded frame to the OCI backend's input stream.

    Parameters
    ----------
    writer : StreamWriter
        Stream positioned at the start of the next frame.
    payload : bytes
        Nonempty payload already encoded by the caller.
    max_frame_bytes : int
        Positive worker-controlled limit on payload bytes per frame.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the configured limit is nonpositive or the payload is empty,
        above the limit, or too large for the length header.
    OSError
        If the stream reports an I/O failure during the write.

    Notes
    -----
    The caller serializes exchanges and handles deadlines. The header and
    payload are written separately, followed by a drain for backpressure.

    Node usage scope: Worker - Sends one bounded frame to the isolated session.
    """
    if max_frame_bytes < 1:
        raise ValueError("max_frame_bytes must be positive.")

    # Reject sizes that exceed the worker limit or the wire header before writing.
    size = len(payload)
    limit = min(max_frame_bytes, (1 << (8 * _FRAME_HEADER_BYTES)) - 1)
    if not 1 <= size <= limit:
        raise ValueError(f"OCI frame length {size} is outside 1 through {limit} bytes.")

    writer.write(size.to_bytes(_FRAME_HEADER_BYTES, "big"))
    writer.write(payload)
    await writer.drain()


def oci_execution_ready_payload(trust_mode: ExecutionTrustMode, /) -> bytes:
    """Encode the readiness marker for a configured OCI execution session.

    Parameters
    ----------
    trust_mode : ExecutionTrustMode
        Worker-owned admission mode for the session.

    Returns
    -------
    bytes
        Canonical readiness payload before its frame prefix.

    Raises
    ------
    TypeError
        If the admission mode has an incorrect runtime type.

    Notes
    -----
    Use the same marker for the worker reply and the host's expected value.

    Node usage scope: Worker - Encodes the configured session readiness marker.
    """
    return json.dumps({"status": "ready", "trust_mode": trust_mode.value}, separators=(",", ":")).encode("utf-8")


async def await_oci_ready(
    reader: StreamReader, deadline: float, /, *, expected_trust_mode: ExecutionTrustMode | None = None
) -> None:
    """Wait for the OCI entry point's readiness frame.

    Parameters
    ----------
    reader : StreamReader
        Output stream positioned at the first frame from the entry point.
    deadline : float
        Finite absolute deadline on the running event loop's clock,
        established by the caller before launching the container.
    expected_trust_mode : ExecutionTrustMode or None, optional
        Required mode for a configured session. None expects the probe marker.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the deadline is nonfinite or the readiness frame is invalid.
    TimeoutError
        If the startup deadline has expired before readiness is received.
    asyncio.IncompleteReadError
        If the entry point closes the stream before the frame is complete.

    Notes
    -----
    The entry point sends its JSON marker after startup checks. The caller
    supplies the expected mode and owns isolation and cleanup on failure.

    Node usage scope: Worker - Waits for the isolated session to report readiness.
    """
    if not isfinite(deadline):
        raise ValueError("OCI startup deadline must be finite.")
    if deadline <= get_running_loop().time():
        raise TimeoutError("OCI startup deadline has expired.")

    expected = _READY_PAYLOAD if expected_trust_mode is None else oci_execution_ready_payload(expected_trust_mode)
    async with timeout_at(deadline):
        payload = await read_oci_frame(reader, len(expected))

    if payload != expected:
        raise ValueError("Unexpected OCI readiness frame.")


def _validate_positive_optional(value: int | None, field: str) -> None:
    """Reject a nonpositive optional integer container limit."""
    if value is not None and value < 1:
        raise ValueError(f"{field} must be positive.")


def build_docker_run_command(
    runtime: Path,
    *,
    image: str,
    container_name: str,
    seccomp_profile: Path,
    scratch_bytes: int,
    shm_bytes: int,
    cpu_limit: int | None = None,
    memory_bytes: int | None = None,
    pids_limit: int | None = None,
    gpu_request: str | None = None,
) -> tuple[str, ...]:
    """Build the argument vector for a Linux execution container.

    Parameters
    ----------
    runtime : Path
        Absolute path to the worker-selected Docker executable.
    image : str
        Locally provisioned worker image reference. The image must provide
        the trusted entry point and declare no volumes.
    container_name : str
        Worker-assigned name for this attempt's container.
    seccomp_profile : Path
        Absolute path to the worker-approved seccomp profile, which must
        deny network sockets including loopback access.
    scratch_bytes : int
        Positive byte limit for the ephemeral scratch mount at /tmp.
    shm_bytes : int
        Positive byte limit for private shared memory at /dev/shm.
    cpu_limit : int or None, default=None
        Positive CPU quota in logical CPU units, when supplied.
    memory_bytes : int or None, default=None
        Positive container memory limit in bytes, when supplied.
    pids_limit : int or None, default=None
        Positive container process-count limit, when supplied.
    gpu_request : str or None, default=None
        Docker ``--gpus`` device specification for non-CPU workers (for
        example ``"device=0"`` or ``"all"``). ``None`` denies GPU devices.

    Returns
    -------
    tuple of str
        Argument vector for an attached Docker process using binary pipes.

    Raises
    ------
    ValueError
        If an executable or profile path is invalid, an image, container
        name, or GPU request is empty, contains whitespace, or is option-like,
        or a size limit, CPU quota, memory limit, or PID limit is nonpositive.

    Notes
    -----
    The caller verifies the configured image and seccomp profile before
    launch and owns container cleanup. Supply ``gpu_request`` only for
    non-CPU workers.

    Node usage scope: Worker - Prepares an isolated boundary launch command.
    """
    if not runtime.is_absolute() or runtime.name not in ("docker", "docker.exe"):
        raise ValueError("runtime must be an absolute Docker executable path.")
    if not seccomp_profile.is_absolute():
        raise ValueError("seccomp_profile must be an absolute path.")
    if not image.strip() or image.startswith("-"):
        raise ValueError("image must be nonempty and must not start with a hyphen.")
    if not container_name.strip() or container_name.startswith("-"):
        raise ValueError("container_name must be nonempty and must not start with a hyphen.")
    if scratch_bytes < 1:
        raise ValueError("scratch_bytes must be positive.")
    if shm_bytes < 1:
        raise ValueError("shm_bytes must be positive.")
    _validate_positive_optional(cpu_limit, "cpu_limit")
    _validate_positive_optional(memory_bytes, "memory_bytes")
    _validate_positive_optional(pids_limit, "pids_limit")
    if gpu_request is not None and (
        not gpu_request or gpu_request.startswith("-") or any(ch.isspace() for ch in gpu_request)
    ):
        raise ValueError("gpu_request must be nonempty without whitespace or a leading hyphen.")

    cpu_options = () if cpu_limit is None else (f"--cpus={cpu_limit}",)
    memory_options = () if memory_bytes is None else (f"--memory={memory_bytes}b",)
    pids_options = () if pids_limit is None else (f"--pids-limit={pids_limit}",)
    gpu_options = () if gpu_request is None else (f"--gpus={gpu_request}",)
    return (
        str(runtime),
        "run",
        "--interactive",
        "--pull=never",
        f"--name={container_name}",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--security-opt=seccomp={seccomp_profile}",
        "--user=65534:65534",
        "--ipc=private",
        *cpu_options,
        *memory_options,
        *pids_options,
        *gpu_options,
        f"--tmpfs=/tmp:rw,noexec,nosuid,nodev,mode=1777,size={scratch_bytes}",
        f"--shm-size={shm_bytes}b",
        image,
    )


def validate_docker_image_inspection(output: bytes, /) -> str:
    """Validate metadata for one locally inspected Docker worker image.

    Parameters
    ----------
    output : bytes
        Default JSON output from a successful docker image inspect of the
        worker-configured image.

    Returns
    -------
    str
        Full content-addressed image ID to pass to the launch command.

    Raises
    ------
    TypeError
        If output has an incorrect runtime type.
    ValueError
        If the output is malformed, the image is not Linux, the image
        declares volumes, or its full image ID is unavailable.

    Notes
    -----
    The worker supplies the trusted image. Launch uses the returned ID
    so an image tag changing after inspection cannot select another image.

    Node usage scope: Worker - Checks image metadata before Docker launch.
    """
    try:
        images: object = json.loads(output)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Docker image inspection output must be valid JSON.") from error

    if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], dict):
        raise ValueError("Docker image inspection must contain exactly one image object.")

    image = images[0]
    if image.get("Os") != "linux":
        raise ValueError("Docker image Os must be linux.")
    config = image.get("Config")
    if not isinstance(config, dict):
        raise ValueError("Docker image Config must be an object.")

    # Reject image-declared volumes that Docker could mount on a read-only root.
    volumes = config.get("Volumes")
    if volumes is not None and (not isinstance(volumes, dict) or volumes):
        raise ValueError("Docker image Config.Volumes must be absent, null, or empty.")

    image_id = image.get("Id")
    if not isinstance(image_id, str) or re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) is None:
        raise ValueError("Docker image Id must be a full lowercase SHA-256 image ID.")
    return image_id


async def run_oci_control_command(command: tuple[str, ...], deadline: float, /) -> bytes:
    """Run a short-lived worker-owned OCI control command.

    Parameters
    ----------
    command : tuple of str
        Trusted argument vector with an absolute executable path.
    deadline : float
        Finite absolute deadline on the running event loop's clock.

    Returns
    -------
    bytes
        Captured standard output from a successful command.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the executable path is missing or relative, or the deadline
        is nonfinite.
    TimeoutError
        If the command has no remaining execution budget or exceeds it.
    subprocess.CalledProcessError
        If the command exits unsuccessfully, with stdout and stderr attached.
    OSError
        If the process or its pipes cannot be opened.

    Notes
    -----
    The worker supplies control commands such as image inspection.
    Interrupted communication kills and drains the direct CLI process.
    The caller owns container cleanup.

    Node usage scope: Worker - Executes a short-lived OCI management command.
    """
    if not command or not Path(command[0]).is_absolute():
        raise ValueError("OCI control command must start with an absolute executable path.")
    if not isfinite(deadline):
        raise ValueError("OCI control command deadline must be finite.")
    if deadline <= get_running_loop().time():
        raise TimeoutError("OCI control command deadline has expired.")

    async with timeout_at(deadline):
        process = await create_subprocess_exec(*command, stdin=DEVNULL, stdout=PIPE, stderr=PIPE)
        communication = create_task(process.communicate())
        # Keep draining the pipes if the first await is interrupted.
        try:
            stdout, stderr = await shield(communication)
        except BaseException:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
            with suppress(OSError):
                await communication
            raise

    if process.returncode:
        raise CalledProcessError(process.returncode, command, output=stdout, stderr=stderr)
    return stdout


def _resolve_docker_startup_command(runtime: Path, /) -> tuple[str, ...] | None:
    """Return a user-launchable Docker startup command for this host, if available."""
    if os.name == "nt":
        if shutil.which("wsl.exe") is None or len(runtime.parents) < 3:
            return None
        desktop = runtime.parents[2] / "Docker Desktop.exe"
        return (str(desktop),) if desktop.is_file() else None
    if sys.platform == "darwin":
        if Path("/usr/bin/open").is_file() and Path("/Applications/Docker.app").exists():
            return ("/usr/bin/open", "-a", "Docker")
        return None
    if sys.platform.startswith("linux"):
        systemctl = shutil.which("systemctl")
        user_unit = Path.home() / ".config" / "systemd" / "user" / "docker.service"
        if systemctl is not None and user_unit.is_file():
            return (systemctl, "--user", "start", "docker")
    return None


async def _probe_docker_server_version(runtime: Path, deadline: float, /) -> str:
    """Query the local Docker daemon and return its nonempty server version."""
    output = await run_oci_control_command((str(runtime), "info", "--format", "{{.ServerVersion}}"), deadline)
    version = output.decode("utf-8", errors="replace").strip()
    if not version:
        raise RuntimeError("Docker info returned an empty server version.")
    return version


async def ensure_docker_runtime_ready(
    runtime: Path,
    deadline: float,
    /,
    *,
    startup_command: tuple[str, ...] | None = None,
    poll_interval_s: float = 0.5,
) -> str:
    """Verify that the local Docker daemon is running, starting it if configured.

    Parameters
    ----------
    runtime : Path
        Absolute path to the worker-selected Docker executable.
    deadline : float
        Finite absolute deadline on the running event loop's clock.
    startup_command : tuple of str, optional
        Explicit argument vector starting with an absolute executable path
        used to launch the Docker engine if the initial readiness probe fails.
        When omitted, only known unprivileged host launchers (Docker Desktop
        with WSL on Windows, Docker Desktop on macOS, or a user-level systemd
        Docker unit on Linux) are attempted automatically.
    poll_interval_s : float, default=0.5
        Positive finite delay in seconds between readiness probes while
        waiting for a newly launched Docker engine to become responsive.

    Returns
    -------
    str
        Nonempty Docker server version reported by ``docker info``.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the executable path, startup command, deadline, or poll interval
        is invalid.
    TimeoutError
        If the deadline has already expired or is exhausted before the
        daemon reports readiness.
    RuntimeError
        If the daemon is not running and no user-launchable startup command
        is available, or if Docker reports an empty server version.
    OSError
        If the Docker CLI or startup command cannot be launched.

    Notes
    -----
    Call this during worker activation (standalone or local worker startup)
    rather than at module import time. It never pulls images or modifies
    container state; image and seccomp validation remain separate steps.

    Node usage scope: Worker - Ensures the host Docker engine is ready before accepting work.
    """
    if not runtime.is_absolute() or runtime.name not in ("docker", "docker.exe"):
        raise ValueError("runtime must be an absolute Docker executable path.")
    if not isfinite(poll_interval_s) or poll_interval_s <= 0.0:
        raise ValueError("poll_interval_s must be positive and finite.")
    if startup_command is not None and (not startup_command or not Path(startup_command[0]).is_absolute()):
        raise ValueError("startup_command must start with an absolute executable path.")

    try:
        return await _probe_docker_server_version(runtime, deadline)
    except CalledProcessError as initial_error:
        last_error = initial_error

    # Launch the host Docker engine once when stopped, then poll until ready or expired.
    launch_command = _resolve_docker_startup_command(runtime) if startup_command is None else startup_command
    if launch_command is None:
        raise RuntimeError(
            "Docker daemon is not running and no user-launchable startup command is available."
        ) from last_error

    await create_subprocess_exec(*launch_command, stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL)
    while True:
        remaining = deadline - get_running_loop().time()
        if remaining <= 0.0:
            raise TimeoutError("Docker daemon did not become ready before the startup deadline.") from last_error
        await sleep(min(poll_interval_s, remaining))
        try:
            return await _probe_docker_server_version(runtime, deadline)
        except CalledProcessError as probe_error:
            last_error = probe_error


async def inspect_docker_image(runtime: Path, image: str, deadline: float, /) -> str:
    """Inspect a worker-configured local Docker image before launch.

    Parameters
    ----------
    runtime : Path
        Absolute path to the worker-selected Docker executable.
    image : str
        Locally provisioned image reference selected by the worker.
    deadline : float
        Absolute startup deadline on the running event loop's clock.

    Returns
    -------
    str
        Full ID of the inspected Linux image without declared volumes.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the executable path, image reference, deadline, or inspection
        metadata is invalid.
    TimeoutError
        If the inspection command exhausts the startup budget.
    subprocess.CalledProcessError
        If Docker exits unsuccessfully, including when the image is missing.
    OSError
        If the process or its pipes cannot be opened.

    Notes
    -----
    For launch, use the returned image ID in place of the configured tag.

    Node usage scope: Worker - Inspects local Docker images before boundary startup.
    """
    if not runtime.is_absolute() or runtime.name not in ("docker", "docker.exe"):
        raise ValueError("runtime must be an absolute Docker executable path.")
    if not image.strip() or image.startswith("-"):
        raise ValueError("image must be nonempty and must not start with a hyphen.")

    output = await run_oci_control_command((str(runtime), "image", "inspect", image), deadline)
    return validate_docker_image_inspection(output)


def default_docker_seccomp_profile() -> tuple[bytes, str]:
    """Return Cocoonet's built-in worker seccomp profile bytes and SHA-256 digest.

    Returns
    -------
    tuple of (bytes, str)
        Pair ``(profile_bytes, expected_sha256)`` where ``profile_bytes`` is
        the canonical JSON seccomp policy denying network socket creation and
        ``expected_sha256`` is its lowercase hexadecimal SHA-256 digest.

    Notes
    -----
    The bundled profile is default-deny (``SCMP_ACT_ERRNO``) modeled on
    Docker's built-in unprivileged Linux allowlist so replacing Docker's
    default seccomp profile never re-exposes blocked kernel syscalls such as
    ``unshare``, ``keyctl``, or ``io_uring``. It pairs with ``--network=none``
    to kill network-family socket creation with ``SIGSYS`` (exit status 159)
    while keeping ``AF_UNIX`` local IPC available. Operators supplying a
    custom profile continue to verify it through
    ``read_approved_docker_seccomp_profile``.

    Node usage scope: Worker - Supplies the default approved seccomp policy for Docker launches.
    """
    return _DEFAULT_DOCKER_SECCOMP_BYTES, _DEFAULT_DOCKER_SECCOMP_SHA256


def build_default_worker_dockerfile(
    base_image: str = "python:3.12-slim", /, *, entrypoint_module: str | None = None
) -> str:
    """Build a Linux Dockerfile for a readiness probe or a configured worker.

    Parameters
    ----------
    base_image : str, default="python:3.12-slim"
        Linux Python base image reference declaring no volumes. For a
        configured worker, it must already contain the entry module and
        its runtime dependencies.
    entrypoint_module : str or None, optional
        Dotted Python module selected by the worker for execution. None
        selects the readiness probe.

    Returns
    -------
    str
        Dockerfile text with an exec-form Python entrypoint.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the base image reference or entrypoint module name is invalid.

    Notes
    -----
    A configured entry module must start the worker session with its
    trusted configuration. The readiness probe emits the ready frame
    and waits for stdin EOF. Both entrypoints disable bytecode writes.

    Node usage scope: Worker - Selects the startup command for a locally provisioned Docker image.
    """
    if not base_image or base_image.startswith("-") or any(ch.isspace() for ch in base_image):
        raise ValueError("base_image must be a nonempty image reference without whitespace or leading hyphen.")

    if entrypoint_module is None:
        entrypoint = (
            "import sys; "
            'payload = b\'{"status":"ready"}\'; '
            "sys.stdout.buffer.write(len(payload).to_bytes(4, 'big') + payload); "
            "sys.stdout.buffer.flush(); "
            "sys.stdin.buffer.read()"
        )
        entrypoint_args = ["-c", entrypoint]
    else:
        if not all(part.isidentifier() for part in entrypoint_module.split(".")):
            raise ValueError("entrypoint_module must be a dotted Python module name.")
        entrypoint_args = ["-m", entrypoint_module]

    entrypoint_json = json.dumps(["python3", "-B", "-u", *entrypoint_args])
    return f"FROM {base_image}\nENTRYPOINT {entrypoint_json}\n"


async def ensure_docker_worker_image(
    runtime: Path,
    tag: str,
    dockerfile: str,
    deadline: float,
    /,
    *,
    rebuild: bool = False,
) -> str:
    """Return the pinned ID of a local Docker worker image, building it if absent.

    Parameters
    ----------
    runtime : Path
        Absolute path to the worker-selected Docker executable.
    tag : str
        Local image tag (without whitespace or leading hyphen) to inspect or build.
    dockerfile : str
        Nonempty Dockerfile text used when building the local image.
    deadline : float
        Finite absolute deadline on the running event loop's clock.
    rebuild : bool, default=False
        If True, always rebuild ``tag`` instead of reusing a valid local image.

    Returns
    -------
    str
        Full lowercase SHA-256 image ID verified by ``inspect_docker_image``.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the executable path, tag, Dockerfile, deadline, or resulting image
        metadata is invalid.
    TimeoutError
        If inspection or build exhausts ``deadline``.
    subprocess.CalledProcessError
        If ``docker image build`` or post-build inspection exits unsuccessfully.
    OSError
        If the temporary build context or Docker subprocess cannot be opened.

    Notes
    -----
    When ``rebuild`` is False and a valid local Linux image without declared
    volumes already exists at ``tag``, no build runs. Container launches still
    enforce ``--pull=never`` using the returned pinned image ID.

    Node usage scope: Worker - Provisions and validates the local Docker worker image.
    """
    if not runtime.is_absolute() or runtime.name not in ("docker", "docker.exe"):
        raise ValueError("runtime must be an absolute Docker executable path.")
    if not tag or tag.startswith("-") or any(ch.isspace() for ch in tag):
        raise ValueError("tag must be a nonempty image tag without whitespace or leading hyphen.")
    if not dockerfile.strip():
        raise ValueError("dockerfile must be nonempty.")

    if not rebuild:
        try:
            return await inspect_docker_image(runtime, tag, deadline)
        except CalledProcessError:
            pass

    # Stage an isolated build context containing only the Dockerfile, then verify the built image.
    with TemporaryDirectory(prefix="cocoonet-oci-build-") as context_dir:
        (Path(context_dir) / "Dockerfile").write_text(dockerfile, encoding="utf-8")
        await run_oci_control_command((str(runtime), "image", "build", "--tag", tag, context_dir), deadline)
    return await inspect_docker_image(runtime, tag, deadline)


def read_approved_docker_seccomp_profile(profile: Path, expected_sha256: str, /) -> bytes:
    """Read the exact bytes of a worker-approved Docker seccomp profile.

    Parameters
    ----------
    profile : Path
        Absolute path to a profile file in worker-controlled storage.
    expected_sha256 : str
        Lowercase SHA-256 digest recorded when the worker approved the
        profile's syscall policy.

    Returns
    -------
    bytes
        Profile bytes that match the approved digest.

    Raises
    ------
    TypeError
        If either argument has an incorrect runtime type.
    ValueError
        If the path is relative or is not a regular file, the digest
        is malformed, or the file differs from the approved bytes.
    OSError
        If the profile cannot be read.

    Notes
    -----
    The worker supplies the expected digest independently of the profile
    file and approves the syscall policy before use. Launch must use the
    returned bytes when staging the profile for Docker.

    Node usage scope: Worker - Checks profile integrity before boundary startup.
    """
    if not profile.is_absolute():
        raise ValueError("seccomp profile path must be absolute.")
    if re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise ValueError("expected_sha256 must be a lowercase SHA-256 digest.")
    if not profile.is_file():
        raise ValueError("seccomp profile path must refer to a regular file.")

    content = profile.read_bytes()
    if sha256(content).hexdigest() != expected_sha256:
        raise ValueError("seccomp profile SHA-256 does not match the worker-approved digest.")
    return content


@contextmanager
def stage_docker_seccomp_profile(profile_bytes: bytes, staging_dir: Path, /) -> Iterator[Path]:
    """Stage verified profile bytes for Docker to read during launch.

    Parameters
    ----------
    profile_bytes : bytes
        Exact bytes returned by the worker's profile integrity check.
    staging_dir : Path
        Absolute path to an existing worker-controlled directory
        inaccessible to model workloads.

    Yields
    ------
    pathlib.Path
        Temporary profile path available until the context exits.

    Raises
    ------
    TypeError
        If either argument has an incorrect runtime type.
    ValueError
        If the staging directory path is relative.
    OSError
        If the temporary file cannot be created, written, closed, or removed.

    Notes
    -----
    The file handle is closed before Docker opens the path. Keep the
    context active until the runtime has consumed the profile.

    Node usage scope: Worker - Stages the approved profile for boundary launch.
    """
    if not staging_dir.is_absolute():
        raise ValueError("seccomp staging_dir must be an absolute path.")

    with NamedTemporaryFile(
        mode="wb",
        prefix="cocoonet-seccomp-",
        suffix=".json",
        dir=staging_dir,
        delete_on_close=False,
    ) as handle:
        handle.write(profile_bytes)
        handle.close()
        yield Path(handle.name)


async def remove_docker_container(runtime: Path, container_id: str, deadline: float, /) -> None:
    """Remove one Docker container owned by the worker's execution session.

    Parameters
    ----------
    runtime : Path
        Absolute path to the worker-selected Docker executable.
    container_id : str
        Full lowercase hexadecimal ID recorded for this worker's container.
    deadline : float
        Absolute cleanup deadline on the running event loop's clock.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If a path, ID, deadline, or Docker listing is invalid.
    TimeoutError
        If the cleanup deadline expires.
    subprocess.CalledProcessError
        If Docker cannot list or remove the container.
    OSError
        If the Docker process or its pipes cannot be opened.

    Notes
    -----
    The caller owns the recorded ID and serializes cleanup for it.
    If the exact ID is already absent, cleanup completes without removal.

    Node usage scope: Worker - Removes the Docker container owned by one attempt.
    """
    if not runtime.is_absolute() or runtime.name not in ("docker", "docker.exe"):
        raise ValueError("runtime must be an absolute Docker executable path.")
    if re.fullmatch(r"[0-9a-f]{64}", container_id) is None:
        raise ValueError("container_id must be a full lowercase Docker container ID.")

    # Confirm the exact ID before using Docker's removal command, which also accepts names.
    prefix = (str(runtime), "container")
    output = await run_oci_control_command(
        (*prefix, "ls", "--all", "--quiet", "--no-trunc", f"--filter=id={container_id}"), deadline
    )
    listed = output.split()
    if not listed:
        return
    if listed != [container_id.encode("ascii")]:
        raise ValueError("Docker returned an unexpected container listing.")

    await run_oci_control_command((*prefix, "rm", "--force", container_id), deadline)


async def find_docker_container_by_owner(runtime: Path, owner_token: str, deadline: float, /) -> str | None:
    """Find a container by the ownership label assigned before Docker creation.

    Parameters
    ----------
    runtime : Path
        Absolute path to the worker-selected Docker executable.
    owner_token : str
        Unique lowercase 32-character hexadecimal token assigned by the
        worker to this launch and recorded before issuing the create command.
    deadline : float
        Absolute lookup deadline on the running event loop's clock.

    Returns
    -------
    str or None
        Full Docker container ID, or None if no container has the label.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If a path, token, or deadline is invalid, or the listing contains
        multiple matches or an invalid ID.
    TimeoutError
        If the lookup deadline expires.
    subprocess.CalledProcessError
        If Docker cannot list containers.
    OSError
        If the Docker process or its pipes cannot be opened.

    Notes
    -----
    Use the same Docker engine used for creation. A missing result is
    an observation at the time of lookup, including during startup recovery.

    Node usage scope: Worker - Recovers the container ID for an owned launch.
    """
    if not runtime.is_absolute() or runtime.name not in ("docker", "docker.exe"):
        raise ValueError("runtime must be an absolute Docker executable path.")
    if re.fullmatch(r"[0-9a-f]{32}", owner_token) is None:
        raise ValueError("owner_token must contain exactly 32 lowercase hexadecimal characters.")

    output = await run_oci_control_command(
        (
            str(runtime),
            "container",
            "ls",
            "--all",
            "--quiet",
            "--no-trunc",
            f"--filter=label={_DOCKER_SESSION_LABEL}={owner_token}",
        ),
        deadline,
    )
    listed = output.split()
    if not listed:
        return None
    if len(listed) != 1 or re.fullmatch(rb"[0-9a-f]{64}", listed[0]) is None:
        raise ValueError("Docker ownership lookup must return at most one full container ID.")
    return listed[0].decode("ascii")


async def create_docker_container(
    runtime: Path,
    *,
    image_id: str,
    container_name: str,
    owner_token: str,
    seccomp_profile: Path,
    scratch_bytes: int,
    shm_bytes: int,
    deadline: float,
    cpu_limit: int | None = None,
    memory_bytes: int | None = None,
    pids_limit: int | None = None,
    gpu_request: str | None = None,
) -> str:
    """Create an owned Linux execution container without starting it.

    Parameters
    ----------
    runtime : Path
        Absolute path to the worker-selected Docker executable.
    image_id : str
        Full image ID already validated by Docker image inspection.
    container_name : str
        Worker-assigned name for this attempt's container.
    owner_token : str
        Unique lowercase 32-character hexadecimal token already recorded
        by the worker for recovering this launch.
    seccomp_profile : Path
        Absolute path to the staged worker-approved profile.
    scratch_bytes : int
        Positive byte limit for scratch space.
    shm_bytes : int
        Positive byte limit for private shared memory.
    deadline : float
        Absolute startup deadline on the running event loop's clock.
    cpu_limit : int or None, default=None
        Positive CPU quota in logical CPU units, when supplied.
    gpu_request : str or None, default=None
        Docker ``--gpus`` device specification for non-CPU workers.
        ``None`` denies GPU devices.

    Returns
    -------
    str
        Full ID of the created container.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If a launch setting, deadline, or returned container ID is invalid.
    TimeoutError
        If the create command exhausts the startup budget.
    subprocess.CalledProcessError
        If Docker exits unsuccessfully.
    OSError
        If the Docker process or its pipes cannot be opened.

    Notes
    -----
    On interruption or an invalid reply, the caller retains the ownership
    token for recovery because Docker may already have created a container.

    Node usage scope: Worker - Creates the owned container before attached startup.
    """
    if re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) is None:
        raise ValueError("image_id must be a full lowercase SHA-256 image ID.")
    if re.fullmatch(r"[0-9a-f]{32}", owner_token) is None:
        raise ValueError("owner_token must contain exactly 32 lowercase hexadecimal characters.")

    executable, _, *options, pinned_image = build_docker_run_command(
        runtime,
        image=image_id,
        container_name=container_name,
        seccomp_profile=seccomp_profile,
        scratch_bytes=scratch_bytes,
        shm_bytes=shm_bytes,
        cpu_limit=cpu_limit,
        memory_bytes=memory_bytes,
        pids_limit=pids_limit,
        gpu_request=gpu_request,
    )
    # Apply the launch options at creation so the owner label exists before startup.
    command = (
        executable,
        "container",
        "create",
        *options,
        f"--label={_DOCKER_SESSION_LABEL}={owner_token}",
        pinned_image,
    )
    output = await run_oci_control_command(command, deadline)
    container_id = output.strip()
    if re.fullmatch(rb"[0-9a-f]{64}", container_id) is None:
        raise ValueError("Docker create did not return a full lowercase container ID.")
    return container_id.decode("ascii")


async def close_docker_attachment(process: Process | None, /) -> None:
    """Reap a local Docker CLI attachment if one was opened.

    Parameters
    ----------
    process : asyncio.subprocess.Process or None
        Attachment owned by the worker, or None if startup did not open one.

    Raises
    ------
    TypeError
        If process has an incorrect runtime type.
    OSError
        If the operating system cannot terminate or drain the attachment.

    Notes
    -----
    Finish or cancel frame exchanges before closing the attachment. Sequential
    calls may close the same attachment more than once. The caller separately
    removes the Docker container by its recorded identity.

    Node usage scope: Worker - Releases the local CLI process and its pipes.
    """
    if process is None:
        return

    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.kill()
    await process.communicate()


async def start_docker_container(
    runtime: Path,
    container_id: str,
    owner_token: str,
    deadline: float,
    /,
    *,
    expected_trust_mode: ExecutionTrustMode | None = None,
) -> Process:
    """Start an owned Docker container and wait for its readiness frame.

    Parameters
    ----------
    runtime : Path
        Absolute path to the worker-selected Docker executable.
    container_id : str
        Full ID of the created container.
    owner_token : str
        Worker-recorded ownership token for the same container.
    deadline : float
        Absolute startup deadline on the running event loop's clock.
    expected_trust_mode : ExecutionTrustMode or None, default=None
        Admission mode required in the readiness frame. None expects the probe marker.

    Returns
    -------
    asyncio.subprocess.Process
        Live Docker CLI attachment with stdin and stdout pipes.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the container ID, ownership, deadline, or readiness frame is invalid.
    TimeoutError
        If startup or its handshake exhausts the startup budget.
    RuntimeError
        If the attachment lacks the required streams or has already exited.
    asyncio.IncompleteReadError
        If the attachment ends before the complete readiness frame.
    subprocess.CalledProcessError
        If Docker exits unsuccessfully during ownership lookup.
    OSError
        If the Docker process or its pipes cannot be opened.

    Notes
    -----
    Standard error is discarded to keep startup independent of a diagnostic
    pipe. On failure this function reaps the local CLI attachment. The caller
    owns Docker container removal and retains the ID for cleanup.

    Node usage scope: Worker - Starts the owned session and waits for readiness.
    """
    if re.fullmatch(r"[0-9a-f]{64}", container_id) is None:
        raise ValueError("container_id must be a full lowercase Docker container ID.")
    if await find_docker_container_by_owner(runtime, owner_token, deadline) != container_id:
        raise ValueError("Docker ownership label does not resolve to the requested container_id.")
    if deadline <= get_running_loop().time():
        raise TimeoutError("OCI startup deadline has expired.")

    async with timeout_at(deadline):
        process = await create_subprocess_exec(
            str(runtime),
            "container",
            "start",
            "--attach",
            "--interactive",
            container_id,
            stdin=PIPE,
            stdout=PIPE,
            stderr=DEVNULL,
        )

    # Reap the CLI attachment if the handshake fails before ownership transfers.
    try:
        if process.stdin is None or process.stdout is None:
            raise RuntimeError("Docker attachment did not open its input and output pipes.")
        await await_oci_ready(process.stdout, deadline, expected_trust_mode=expected_trust_mode)
        if process.returncode is not None:
            raise RuntimeError("Docker attachment exited during startup.")
    except BaseException:
        await close_docker_attachment(process)
        raise

    return process


async def invoke_docker_container(
    process: Process,
    request: bytes,
    max_frame_bytes: int,
    policy: BoundaryPolicy,
    /,
) -> bytes:
    """Exchange one bounded request and reply over an attached Docker process.

    Parameters
    ----------
    process : asyncio.subprocess.Process
        Live attachment returned after a successful readiness handshake.
    request : bytes
        Request payload encoded by the non-executable codec.
    max_frame_bytes : int
        Positive worker-controlled payload limit for both frames.
    policy : BoundaryPolicy
        Worker policy supplying the optional invocation timeout.

    Returns
    -------
    bytes
        Complete reply payload for codec validation by the caller.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the frame limit or either frame length is invalid.
    RuntimeError
        If the attachment has exited or lacks either stream.
    TimeoutError
        If the exchange exceeds the configured invocation timeout.
    asyncio.IncompleteReadError
        If the attachment ends before a complete reply is read.
    OSError
        If the stream reports an I/O failure.

    Notes
    -----
    The caller serializes exchanges and closes the session after a failed
    or cancelled exchange because the stream may contain a partial frame.

    Node usage scope: Worker - Exchanges one request and reply inside the boundary.
    """
    reader = process.stdout
    writer = process.stdin
    if process.returncode is not None or reader is None or writer is None:
        raise RuntimeError("Docker attachment is unavailable for invocation.")

    async with timeout(policy.invocation_timeout_s):
        await write_oci_frame(writer, request, max_frame_bytes)
        return await read_oci_frame(reader, max_frame_bytes)


async def close_docker_session(
    runtime: Path,
    *,
    owner_token: str,
    container_id: str | None,
    attachment: Process | None,
    deadline: float,
) -> None:
    """Release an owned Docker container and its local CLI attachment.

    Parameters
    ----------
    runtime : Path
        Absolute path to the worker-selected Docker executable.
    owner_token : str
        Recorded ownership token for lookup if creation returned no ID.
    container_id : str or None
        Full ID of the owned container, or None if startup did not record it.
    attachment : asyncio.subprocess.Process or None
        Local CLI attachment owned by the same session, if opened.
    deadline : float
        Absolute deadline for Docker control commands on the running loop.

    Raises
    ------
    TypeError
        If resource handles or control command arguments have incorrect types.
    ValueError
        If a required lookup or removal setting is invalid.
    TimeoutError
        If Docker cleanup exceeds its deadline.
    subprocess.CalledProcessError
        If a Docker lookup or removal fails.
    OSError
        If a local process or pipe operation fails.

    Notes
    -----
    The caller finishes or cancels exchanges before closing and retains
    the owner token if interrupted creation needs later reconciliation.
    Local attachment cleanup runs even when Docker control fails.

    Node usage scope: Worker - Releases resources from one Docker execution session.
    """
    try:
        if container_id is None:
            container_id = await find_docker_container_by_owner(runtime, owner_token, deadline)
        if container_id is not None:
            await remove_docker_container(runtime, container_id, deadline)
    finally:
        await close_docker_attachment(attachment)


async def open_docker_session(
    runtime: Path,
    *,
    image_id: str,
    owner_token: str,
    seccomp_profile: Path,
    scratch_bytes: int,
    shm_bytes: int,
    startup_deadline: float,
    cleanup_timeout_s: float,
    cpu_limit: int | None = None,
    memory_bytes: int | None = None,
    pids_limit: int | None = None,
    gpu_request: str | None = None,
    expected_trust_mode: ExecutionTrustMode | None = None,
) -> tuple[str, Process]:
    """Create and start a worker-owned Docker session.

    Parameters
    ----------
    runtime : Path
        Absolute path to the worker-selected Docker executable.
    image_id : str
        Full image ID already validated by Docker image inspection.
    owner_token : str
        Fresh lowercase 32-character hexadecimal token already recorded
        by the worker for recovering this launch.
    seccomp_profile : Path
        Absolute path to the staged worker-approved profile. The caller
        keeps the staged file available until startup completes.
    scratch_bytes : int
        Positive byte limit for scratch space.
    shm_bytes : int
        Positive byte limit for private shared memory.
    startup_deadline : float
        Finite absolute deadline shared by creation, attachment, and readiness.
    cleanup_timeout_s : float
        Positive finite budget in seconds for Docker control commands
        during failed-startup cleanup.
    cpu_limit : int or None, default=None
        Positive CPU quota in logical CPU units, when supplied.
    gpu_request : str or None, default=None
        Docker ``--gpus`` device specification for non-CPU workers.
        ``None`` denies GPU devices.
    expected_trust_mode : ExecutionTrustMode or None, default=None
        Admission mode required in the readiness frame. None expects the probe marker.

    Returns
    -------
    tuple of str and asyncio.subprocess.Process
        Full Docker container ID and the live attachment after readiness.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If launch settings, deadlines, ownership, or a startup reply is invalid.
    TimeoutError
        If startup exhausts its deadline.
    RuntimeError
        If the attachment lacks the required streams or has already exited.
    asyncio.IncompleteReadError
        If the attachment ends before readiness is received.
    subprocess.CalledProcessError
        If a Docker control command fails.
    OSError
        If a Docker process or pipe cannot be opened.

    Notes
    -----
    A cleanup failure is attached to the original startup exception.
    The caller keeps the owner token for later reconciliation if creation
    was interrupted. After success, the caller owns session shutdown.

    Node usage scope: Worker - Transfers a ready Docker session to its supervisor.
    """
    if re.fullmatch(r"[0-9a-f]{32}", owner_token) is None:
        raise ValueError("owner_token must contain exactly 32 lowercase hexadecimal characters.")
    if not isfinite(cleanup_timeout_s) or cleanup_timeout_s <= 0.0:
        raise ValueError("cleanup_timeout_s must be positive and finite.")
    if not isfinite(startup_deadline):
        raise ValueError("OCI startup deadline must be finite.")
    loop = get_running_loop()
    if startup_deadline <= loop.time():
        raise TimeoutError("OCI startup deadline has expired.")

    # Retain the ID if creation succeeds so a later startup failure can remove it directly.
    container_id = None
    try:
        container_id = await create_docker_container(
            runtime,
            image_id=image_id,
            container_name=f"cocoonet-{owner_token}",
            owner_token=owner_token,
            seccomp_profile=seccomp_profile,
            scratch_bytes=scratch_bytes,
            shm_bytes=shm_bytes,
            deadline=startup_deadline,
            cpu_limit=cpu_limit,
            memory_bytes=memory_bytes,
            pids_limit=pids_limit,
            gpu_request=gpu_request,
        )
        attachment = await start_docker_container(
            runtime, container_id, owner_token, startup_deadline, expected_trust_mode=expected_trust_mode
        )
    except BaseException as startup_error:
        try:
            await close_docker_session(
                runtime,
                owner_token=owner_token,
                container_id=container_id,
                attachment=None,
                deadline=loop.time() + cleanup_timeout_s,
            )
        except Exception as cleanup_error:
            startup_error.add_note(f"Docker startup cleanup failed: {cleanup_error!r}")
        raise
    return container_id, attachment


class OCIContainerBackend:
    """Own the Docker lifecycle for one worker execution boundary.

    Parameters
    ----------
    runtime : Path
        Absolute path to the worker-selected Docker executable.
    image : str
        Locally provisioned worker image reference.
    seccomp_profile : Path
        Worker-approved seccomp profile path.
    seccomp_sha256 : str
        Independently recorded SHA-256 digest of the approved profile.
    staging_dir : Path
        Existing absolute worker-controlled profile staging directory.
    scratch_bytes : int
        Positive byte limit for scratch space.
    shm_bytes : int
        Positive byte limit for shared memory.
    max_frame_bytes : int
        Positive payload limit for request and reply frames.
    cleanup_timeout_s : float
        Positive finite budget for Docker control commands during cleanup.
    cpu_limit : int or None, default=None
        Positive CPU quota in logical CPU units, when supplied.
    gpu_request : str or None, default=None
        Docker ``--gpus`` device specification for non-CPU workers.
        ``None`` denies GPU devices.

    Raises
    ------
    TypeError
        If a configuration argument has an incorrect runtime type.
    ValueError
        If the frame limit, cleanup budget, CPU quota, or GPU request is invalid.

    Notes
    -----
    The worker serializes lifecycle calls and closes after an invocation
    failure or an interrupted start. It uses a fresh backend for a replacement
    session. A started backend retains its ownership token for cleanup.

    Node usage scope: Worker - Owns the lifecycle and transport of one Docker execution session.
    """

    def __init__(
        self,
        *,
        runtime: Path,
        image: str,
        seccomp_profile: Path,
        seccomp_sha256: str,
        staging_dir: Path,
        scratch_bytes: int,
        shm_bytes: int,
        max_frame_bytes: int,
        cleanup_timeout_s: float,
        cpu_limit: int | None = None,
        memory_bytes: int | None = None,
        pids_limit: int | None = None,
        gpu_request: str | None = None,
    ) -> None:
        """Store worker configuration and initialize empty session state."""
        if max_frame_bytes < 1:
            raise ValueError("max_frame_bytes must be positive.")
        if not isfinite(cleanup_timeout_s) or cleanup_timeout_s <= 0.0:
            raise ValueError("cleanup_timeout_s must be positive and finite.")
        _validate_positive_optional(cpu_limit, "cpu_limit")
        _validate_positive_optional(memory_bytes, "memory_bytes")
        _validate_positive_optional(pids_limit, "pids_limit")
        if gpu_request is not None and (
            not gpu_request or gpu_request.startswith("-") or any(ch.isspace() for ch in gpu_request)
        ):
            raise ValueError("gpu_request must be nonempty without whitespace or a leading hyphen.")

        self._runtime = runtime
        self._image = image
        self._seccomp_profile = seccomp_profile
        self._seccomp_sha256 = seccomp_sha256
        self._staging_dir = staging_dir
        self._scratch_bytes = scratch_bytes
        self._shm_bytes = shm_bytes
        self._max_frame_bytes = max_frame_bytes
        self._cleanup_timeout_s = cleanup_timeout_s
        self._cpu_limit = cpu_limit
        self._memory_bytes = memory_bytes
        self._pids_limit = pids_limit
        self._gpu_request = gpu_request
        self._owner_token: str | None = None
        self._container_id: str | None = None
        self._attachment: Process | None = None
        self._policy: BoundaryPolicy | None = None

    async def start(self, policy: BoundaryPolicy, /) -> None:
        """Start the worker session and await readiness.

        Parameters
        ----------
        policy : BoundaryPolicy
            Immutable worker policy for startup and invocation. Its trust mode
            must match the readiness marker.

        Raises
        ------
        TypeError
            If the policy has an incorrect runtime type.
        ValueError
            If preflight validation or the readiness frame fails.
        RuntimeError
            If this backend already owns a launch or its attachment is unusable.
        TimeoutError
            If the startup deadline expires.
        subprocess.CalledProcessError
            If a Docker control command fails.
        OSError
            If a file, process, or pipe operation fails.
        asyncio.IncompleteReadError
            If the startup reply ends prematurely.

        Notes
        -----
        Close the backend after a failed or cancelled launch so recorded
        ownership remains available for reconciliation.

        Node usage scope: Worker - Starts the Docker session for this attempt.
        """
        if self._owner_token is not None:
            raise RuntimeError("This OCI backend already owns a Docker launch.")

        deadline = get_running_loop().time() + policy.startup_timeout_s
        async with timeout_at(deadline):
            profile_bytes = await to_thread(
                read_approved_docker_seccomp_profile, self._seccomp_profile, self._seccomp_sha256
            )
        image_id = await inspect_docker_image(self._runtime, self._image, deadline)

        # Record ownership before creating the container so cleanup can recover it.
        with stage_docker_seccomp_profile(profile_bytes, self._staging_dir) as profile:
            owner_token = uuid4().hex
            self._owner_token = owner_token
            self._container_id, self._attachment = await open_docker_session(
                self._runtime,
                image_id=image_id,
                owner_token=owner_token,
                seccomp_profile=profile,
                scratch_bytes=self._scratch_bytes,
                shm_bytes=self._shm_bytes,
                startup_deadline=deadline,
                cleanup_timeout_s=self._cleanup_timeout_s,
                cpu_limit=self._cpu_limit,
                memory_bytes=self._memory_bytes,
                pids_limit=self._pids_limit,
                gpu_request=self._gpu_request,
                expected_trust_mode=policy.trust_mode,
            )
        self._policy = policy

    async def _raise_confirmed_fault_if_exited(self, error: Exception) -> None:
        """Query Docker container exit status and raise ConfirmedBoundaryFaultError on nonzero exit."""
        container_id = self._container_id
        if container_id is None:
            return
        try:
            status = await run_oci_control_command(
                (str(self._runtime), "container", "wait", container_id),
                get_running_loop().time() + self._cleanup_timeout_s,
            )
        except (OSError, CalledProcessError) as status_error:
            error.add_note(f"Docker exit status unavailable: {status_error!r}")
            return

        exit_code = status.strip()
        if re.fullmatch(rb"[1-9][0-9]*", exit_code):
            error.add_note(f"Docker container exited with status {exit_code.decode('ascii')}.")
            kind: Literal["sandbox_violation", "boundary_crash"] = (
                "sandbox_violation" if exit_code == b"159" else "boundary_crash"
            )
            raise ConfirmedBoundaryFaultError(kind, "invocation", error) from error

    async def invoke(self, request: bytes, /) -> bytes:
        """Exchange one encoded frame in the ready session.

        Parameters
        ----------
        request : bytes
            Request payload encoded by the non-executable codec.

        Returns
        -------
        bytes
            Complete reply payload for codec validation by the caller.

        Raises
        ------
        RuntimeError
            If the session is unavailable for invocation or exited cleanly.
        TypeError, ValueError
            If the request type or a frame length is invalid.
        TimeoutError
            If the exchange exceeds the invocation deadline.
        ConfirmedBoundaryFaultError
            If Docker confirms a nonzero exit before or during an invocation
            (``sandbox_violation`` for Linux ``SIGSYS`` exit status 159,
            ``boundary_crash`` for other nonzero exits).
        asyncio.IncompleteReadError, OSError
            If the reply is incomplete or a stream operation fails.

        Notes
        -----
        A failed or cancelled exchange disables further invocations.
        The caller then closes the session.

        Node usage scope: Worker - Exchanges one request and reply with the boundary.
        """
        attachment = self._attachment
        policy = self._policy
        if attachment is None or policy is None:
            raise RuntimeError("Docker session is unavailable for invocation.")

        # Classify a container that already crashed between invocations instead of raising generic RuntimeError.
        if attachment.returncode is not None:
            self._policy = None
            unavailable = RuntimeError("Docker attachment is unavailable for invocation.")
            await self._raise_confirmed_fault_if_exited(unavailable)
            raise unavailable

        try:
            return await invoke_docker_container(attachment, request, self._max_frame_bytes, policy)
        except IncompleteReadError as error:
            self._policy = None
            await self._raise_confirmed_fault_if_exited(error)
            raise
        except BaseException:
            self._policy = None
            raise

    async def close(self) -> None:
        """Close the CLI attachment and remove the owned container.

        Raises
        ------
        ValueError
            If ownership lookup returns an invalid listing.
        TimeoutError
            If Docker control commands exhaust the cleanup budget.
        subprocess.CalledProcessError, OSError
            If cleanup cannot complete.

        Notes
        -----
        Repeated calls can reconcile an interrupted creation because the
        backend retains the ownership token and any recorded container ID.

        Node usage scope: Worker - Releases this attempt's Docker session.
        """
        self._policy = None
        owner_token = self._owner_token
        if owner_token is None:
            return

        await close_docker_session(
            self._runtime,
            owner_token=owner_token,
            container_id=self._container_id,
            attachment=self._attachment,
            deadline=get_running_loop().time() + self._cleanup_timeout_s,
        )
        self._attachment = None
