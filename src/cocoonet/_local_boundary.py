"""Trusted local-subprocess execution boundary for private workers."""

import ctypes
import os
import signal
import sys
from asyncio import (
    IncompleteReadError,
    create_subprocess_exec,
    get_running_loop,
    timeout,
    timeout_at,
    to_thread,
)
from asyncio.subprocess import DEVNULL, PIPE, Process
from collections.abc import Mapping
from contextlib import suppress
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import psutil

from cocoonet._contracts.execution import (
    BoundaryPolicy,
    ConfirmedBoundaryFaultError,
    ExecutionTrustMode,
)
from cocoonet._oci import await_oci_ready, read_oci_frame, write_oci_frame

if sys.platform == "win32":
    from ctypes import wintypes

    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _JOB_OBJECT_BASIC_PROCESS_ID_LIST = 3
    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_TERMINATE = 0x0001
    _JOB_PID_LIST_CAPACITY = 256

    class _JobObjectBasicLimitInformation(ctypes.Structure):
        """Win32 JOBOBJECT_BASIC_LIMIT_INFORMATION layout."""

        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        """Win32 IO_COUNTERS layout."""

        _fields_ = [(f"counter_{index}", ctypes.c_uint64) for index in range(6)]

    class _JobObjectExtendedLimitInformation(ctypes.Structure):
        """Win32 JOBOBJECT_EXTENDED_LIMIT_INFORMATION layout."""

        _fields_ = [
            ("BasicLimitInformation", _JobObjectBasicLimitInformation),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _JobObjectBasicProcessIdList(ctypes.Structure):
        """Win32 JOBOBJECT_BASIC_PROCESS_ID_LIST fixed-capacity buffer."""

        _fields_ = [
            ("NumberOfAssignedProcesses", wintypes.DWORD),
            ("NumberOfProcessIdsInList", wintypes.DWORD),
            ("ProcessIdList", ctypes.c_size_t * _JOB_PID_LIST_CAPACITY),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.LPDWORD,
    ]
    _kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL


def _create_windows_job() -> int | None:
    """Create a Windows Job Object configured with KILL_ON_JOB_CLOSE, or None on POSIX."""
    if sys.platform != "win32":
        return None
    job_handle = int(_kernel32.CreateJobObjectW(None, None))
    if not job_handle:
        raise ctypes.WinError(ctypes.get_last_error())
    info = _JobObjectExtendedLimitInformation()
    info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not _kernel32.SetInformationJobObject(
        job_handle,
        _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
        ctypes.byref(info),
        ctypes.sizeof(info),
    ):
        error = ctypes.WinError(ctypes.get_last_error())
        _kernel32.CloseHandle(job_handle)
        raise error
    return job_handle


def _assign_process_to_windows_job(job_handle: int, pid: int) -> None:
    """Attach a spawned Windows subprocess to the owned Job Object."""
    if sys.platform != "win32":
        return
    process_handle = int(_kernel32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid))
    if not process_handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not _kernel32.AssignProcessToJobObject(job_handle, process_handle):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        _kernel32.CloseHandle(process_handle)


def _terminate_windows_job(job_handle: int, timeout_s: float) -> None:
    """Terminate all processes in a Windows Job Object, wait for exit, and close the handle."""
    if sys.platform != "win32":
        return
    # Snapshot job members before termination so we can wait for all handles (including scratch cwd locks) to clear.
    job_processes: list[psutil.Process] = []
    pid_list = _JobObjectBasicProcessIdList()
    if _kernel32.QueryInformationJobObject(
        job_handle,
        _JOB_OBJECT_BASIC_PROCESS_ID_LIST,
        ctypes.byref(pid_list),
        ctypes.sizeof(pid_list),
        None,
    ):
        for index in range(min(pid_list.NumberOfProcessIdsInList, _JOB_PID_LIST_CAPACITY)):
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                job_processes.append(psutil.Process(int(pid_list.ProcessIdList[index])))
    try:
        _kernel32.TerminateJobObject(job_handle, 1)
        if job_processes:
            psutil.wait_procs(job_processes, timeout=timeout_s)
    finally:
        _kernel32.CloseHandle(job_handle)


def _build_subprocess_environment(
    base_env: Mapping[str, str] | None,
    scratch_dir: Path | None,
) -> dict[str, str]:
    """Build the subprocess environment while isolating temporary directories to scratch."""
    env = dict(os.environ) if base_env is None else dict(base_env)
    if scratch_dir is not None:
        scratch_text = str(scratch_dir)
        env["TMPDIR"] = scratch_text
        env["TEMP"] = scratch_text
        env["TMP"] = scratch_text
    return env


def _terminate_process_tree(pid: int, timeout_s: float) -> None:
    """Terminate and force-kill a subprocess together with all descendant processes."""
    targets: list[psutil.Process] = []
    with suppress(psutil.NoSuchProcess):
        root = psutil.Process(pid)
        # Snapshot descendants before signaling the parent so child processes cannot be reparented first.
        descendants: list[psutil.Process] = []
        with suppress(psutil.Error):
            descendants = root.children(recursive=True)
        targets = [*descendants, root]

    if sys.platform != "win32":
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGTERM)

    for proc in targets:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            proc.terminate()

    _, alive = psutil.wait_procs(targets, timeout=min(timeout_s, 1.0)) if targets else ([], [])
    if sys.platform != "win32":
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGKILL)
    if not alive:
        return

    for proc in alive:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            proc.kill()
    psutil.wait_procs(alive, timeout=timeout_s)


async def close_local_subprocess(
    process: Process | None,
    cleanup_timeout_s: float,
    /,
    *,
    job_handle: int | None = None,
) -> None:
    """Terminate a local boundary subprocess tree and reap its pipes.

    Parameters
    ----------
    process : asyncio.subprocess.Process or None
        Subprocess owned by the local boundary, or ``None`` if startup did not
        spawn a process.
    cleanup_timeout_s : float
        Positive finite budget in seconds for process-tree termination and
        pipe draining.
    job_handle : int or None, default=None
        Windows Job Object handle containing the subprocess tree, when owned
        by ``LocalSubprocessBoundary``.

    Raises
    ------
    ValueError
        If ``cleanup_timeout_s`` is nonpositive or nonfinite.
    TimeoutError
        If the subprocess does not exit within ``cleanup_timeout_s``.

    Notes
    -----
    Finish or cancel active frame exchanges before calling this function.
    When a Windows Job Object or POSIX process group is active, surviving
    descendants are terminated even if the direct child already exited.
    Repeated calls on an already exited process are safe.

    Node usage scope: Worker - Terminates a trusted local boundary process tree.
    """
    if not isfinite(cleanup_timeout_s) or cleanup_timeout_s <= 0.0:
        raise ValueError("cleanup_timeout_s must be positive and finite.")
    if process is None and job_handle is None:
        return

    if process is not None and process.stdin is not None:
        with suppress(OSError):
            process.stdin.close()

    # Terminate the entire process group / Windows job tree even if the direct child already exited.
    if job_handle is not None:
        await to_thread(_terminate_windows_job, job_handle, cleanup_timeout_s)
    elif process is not None and (process.returncode is None or sys.platform != "win32"):
        await to_thread(_terminate_process_tree, process.pid, cleanup_timeout_s)

    if process is not None:
        async with timeout(cleanup_timeout_s):
            await process.communicate()


class LocalSubprocessBoundary:
    """Own a trusted local Python subprocess implementing ``ModelExecutionBoundary``.

    Parameters
    ----------
    command : tuple of str
        Worker-selected argument vector starting with an absolute executable
        path (for example ``(sys.executable, "-B", "-u", "-m", module)``).
    max_frame_bytes : int
        Positive payload limit for framed request and reply exchanges.
    cleanup_timeout_s : float
        Positive finite budget in seconds for process-tree shutdown and
        exit-status confirmation after an incomplete reply.
    env : mapping of str to str or None, default=None
        Explicit environment mapping for the child process. ``None`` inherits
        the worker's host environment so local packages and CUDA remain usable.
    cwd : pathlib.Path or None, default=None
        Explicit absolute working directory. ``None`` creates an ephemeral
        per-attempt scratch directory wiped automatically on ``close()``.

    Raises
    ------
    ValueError
        If ``command`` is empty or lacks an absolute executable path, ``cwd``
        is relative, or ``max_frame_bytes`` or ``cleanup_timeout_s`` is invalid.

    Notes
    -----
    This backend is restricted strictly to ``ExecutionTrustMode.PRIVATE``
    (root-local and opt-in private workers). It provides process-tree cleanup,
    startup and invocation timeouts, non-executable framed IPC, and ephemeral
    scratch cleanup without OS container sandboxing or seccomp enforcement.
    Use ``OCIContainerBackend`` for ``ExecutionTrustMode.DECLARATIVE`` or
    sandboxed execution.

    A started instance is single-use per attempt; allocate a fresh instance for
    a new attempt.

    Node usage scope: Worker - Supervises a trusted local-subprocess execution session.
    """

    def __init__(
        self,
        *,
        command: tuple[str, ...],
        max_frame_bytes: int,
        cleanup_timeout_s: float,
        env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
    ) -> None:
        """Validate configuration and initialize empty subprocess session state."""
        if not command or not Path(command[0]).is_absolute():
            raise ValueError("command must start with an absolute executable path.")
        if max_frame_bytes < 1:
            raise ValueError("max_frame_bytes must be positive.")
        if not isfinite(cleanup_timeout_s) or cleanup_timeout_s <= 0.0:
            raise ValueError("cleanup_timeout_s must be positive and finite.")
        if cwd is not None and not cwd.is_absolute():
            raise ValueError("cwd must be an absolute path when supplied.")

        self._command = command
        self._max_frame_bytes = max_frame_bytes
        self._cleanup_timeout_s = cleanup_timeout_s
        self._env = None if env is None else dict(env)
        self._cwd = cwd
        self._started = False
        self._scratch: TemporaryDirectory[str] | None = None
        self._process: Process | None = None
        self._job_handle: int | None = None
        self._policy: BoundaryPolicy | None = None

    def _prepare_launch_environment(self) -> tuple[Path, dict[str, str]]:
        """Create an ephemeral scratch directory when cwd is omitted and build child env."""
        if self._cwd is None:
            self._scratch = TemporaryDirectory(prefix="cocoonet-local-boundary-")
            working_dir = Path(self._scratch.name)
            return working_dir, _build_subprocess_environment(self._env, working_dir)
        return self._cwd, _build_subprocess_environment(self._env, None)

    async def start(self, policy: BoundaryPolicy, /) -> None:
        """Start the trusted local subprocess and await its readiness frame.

        Parameters
        ----------
        policy : BoundaryPolicy
            Immutable worker policy for startup and invocation. Its
            ``trust_mode`` must be ``ExecutionTrustMode.PRIVATE`` and must
            match the subprocess readiness marker.

        Raises
        ------
        ValueError
            If ``policy.trust_mode`` is not ``ExecutionTrustMode.PRIVATE`` or
            the readiness frame is invalid.
        RuntimeError
            If this backend was already started or the subprocess lacks its
            required pipes or exits during startup.
        TimeoutError
            If startup and handshake exceed ``policy.startup_timeout_s``.
        asyncio.IncompleteReadError
            If the subprocess ends before sending the complete readiness frame.
        OSError
            If the subprocess or ephemeral scratch directory cannot be created.

        Notes
        -----
        On any startup failure or cancellation, the subprocess tree and
        ephemeral scratch directory are cleaned up before re-raising.

        Node usage scope: Worker - Starts the attempt's trusted local subprocess.
        """
        if policy.trust_mode is not ExecutionTrustMode.PRIVATE:
            raise ValueError(
                "LocalSubprocessBoundary only supports private trust mode; "
                "use OCIContainerBackend for declarative mode."
            )
        if self._started:
            raise RuntimeError("This local boundary already owns a subprocess launch.")
        self._started = True

        deadline = get_running_loop().time() + policy.startup_timeout_s
        # Clean up any created scratch directory or subprocess if startup fails or is cancelled.
        try:
            working_dir, child_env = self._prepare_launch_environment()
            self._job_handle = await to_thread(_create_windows_job)
            async with timeout_at(deadline):
                self._process = await create_subprocess_exec(
                    *self._command,
                    stdin=PIPE,
                    stdout=PIPE,
                    stderr=DEVNULL,
                    cwd=working_dir,
                    env=child_env,
                    start_new_session=(sys.platform != "win32"),
                )
            if self._job_handle is not None and self._process.returncode is None:
                try:
                    await to_thread(_assign_process_to_windows_job, self._job_handle, self._process.pid)
                except OSError:
                    if self._process.returncode is None:
                        raise

            if self._process.stdin is None or self._process.stdout is None:
                raise RuntimeError("Local boundary subprocess did not open its input and output pipes.")
            await await_oci_ready(self._process.stdout, deadline, expected_trust_mode=policy.trust_mode)
            if self._process.returncode is not None:
                raise RuntimeError("Local boundary subprocess exited during startup.")
        except BaseException as startup_error:
            try:
                await self.close()
            except Exception as cleanup_error:
                startup_error.add_note(f"Local boundary startup cleanup failed: {cleanup_error!r}")
            raise

        self._policy = policy

    async def invoke(self, request: bytes, /) -> bytes:
        """Exchange one encoded request and reply frame with the subprocess.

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
            If the session has not started, has been closed, or was disabled
            by an earlier failed exchange.
        ValueError
            If the request or reply frame length is outside ``max_frame_bytes``.
        TimeoutError
            If the exchange exceeds ``policy.invocation_timeout_s``.
        ConfirmedBoundaryFaultError
            If the subprocess confirms a nonzero exit status after an
            incomplete reply (always classified as ``"boundary_crash"`` because
            a trusted local subprocess has no seccomp sandbox).
        asyncio.IncompleteReadError, OSError
            If the subprocess exits cleanly without replying or a pipe fails.

        Notes
        -----
        A failed or cancelled exchange disables further invocations because the
        binary stream may be desynchronized. The caller then calls ``close()``.

        Node usage scope: Worker - Exchanges one framed request and reply locally.
        """
        process = self._process
        policy = self._policy
        if process is None or policy is None or process.stdin is None or process.stdout is None:
            raise RuntimeError("Local boundary session is unavailable for invocation.")
        if process.returncode is not None:
            self._policy = None
            if process.returncode != 0:
                crash = RuntimeError(f"Local boundary subprocess exited with status {process.returncode}.")
                raise ConfirmedBoundaryFaultError("boundary_crash", "invocation", crash) from crash
            raise RuntimeError("Local boundary session is unavailable for invocation.")

        try:
            async with timeout(policy.invocation_timeout_s):
                await write_oci_frame(process.stdin, request, self._max_frame_bytes)
                return await read_oci_frame(process.stdout, self._max_frame_bytes)
        except IncompleteReadError as error:
            self._policy = None
            # Confirm a nonzero subprocess exit before classifying a truncated reply as a crash.
            try:
                async with timeout(self._cleanup_timeout_s):
                    exit_code = await process.wait()
            except TimeoutError as wait_error:
                error.add_note(f"Local boundary exit status unavailable: {wait_error!r}")
            else:
                if exit_code != 0:
                    error.add_note(f"Local boundary subprocess exited with status {exit_code}.")
                    raise ConfirmedBoundaryFaultError("boundary_crash", "invocation", error) from error
            raise
        except BaseException:
            self._policy = None
            raise

    async def close(self) -> None:
        """Terminate the subprocess tree, reap pipes, and wipe ephemeral scratch.

        Raises
        ------
        TimeoutError
            If the subprocess cannot be reaped within ``cleanup_timeout_s``.
        OSError
            If ephemeral scratch cleanup fails after process termination.

        Notes
        -----
        Repeated calls are idempotent and safe before ``start()`` or after a
        failed or cancelled launch. Process and scratch ownership are retained
        if shutdown fails so a reconciliation retry can terminate the process
        and remove the scratch directory cleanly without masking the error.

        Node usage scope: Worker - Releases local subprocess and scratch resources.
        """
        self._policy = None
        if self._process is not None or self._job_handle is not None:
            await close_local_subprocess(
                self._process,
                self._cleanup_timeout_s,
                job_handle=self._job_handle,
            )
            self._process = None
            self._job_handle = None
        if self._scratch is not None:
            await to_thread(self._scratch.cleanup)
            self._scratch = None
