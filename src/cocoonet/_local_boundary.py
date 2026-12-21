"""Trusted local-subprocess execution boundary for private workers."""

import os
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
    try:
        root = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return

    # Snapshot descendants before signaling the parent so child processes cannot be reparented first.
    descendants: list[psutil.Process] = []
    with suppress(psutil.Error):
        descendants = root.children(recursive=True)
    targets = [*descendants, root]

    for proc in targets:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            proc.terminate()

    _, alive = psutil.wait_procs(targets, timeout=min(timeout_s, 1.0))
    if not alive:
        return

    for proc in alive:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            proc.kill()
    psutil.wait_procs(alive, timeout=timeout_s)


async def close_local_subprocess(process: Process | None, cleanup_timeout_s: float, /) -> None:
    """Terminate a local boundary subprocess tree and reap its pipes.

    Parameters
    ----------
    process : asyncio.subprocess.Process or None
        Subprocess owned by the local boundary, or ``None`` if startup did not
        spawn a process.
    cleanup_timeout_s : float
        Positive finite budget in seconds for process-tree termination and
        pipe draining.

    Raises
    ------
    ValueError
        If ``cleanup_timeout_s`` is nonpositive or nonfinite.
    TimeoutError
        If the subprocess does not exit within ``cleanup_timeout_s``.

    Notes
    -----
    Finish or cancel active frame exchanges before calling this function.
    Repeated calls on an already exited process are safe.

    Node usage scope: Worker - Terminates a trusted local boundary process tree.
    """
    if not isfinite(cleanup_timeout_s) or cleanup_timeout_s <= 0.0:
        raise ValueError("cleanup_timeout_s must be positive and finite.")
    if process is None:
        return

    if process.stdin is not None:
        with suppress(OSError):
            process.stdin.close()

    # Kill the entire process tree off the event loop before draining asyncio pipes.
    if process.returncode is None:
        await to_thread(_terminate_process_tree, process.pid, cleanup_timeout_s)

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
        self._policy: BoundaryPolicy | None = None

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
            if self._cwd is None:
                self._scratch = TemporaryDirectory(prefix="cocoonet-local-boundary-")
                working_dir = Path(self._scratch.name)
                child_env = _build_subprocess_environment(self._env, working_dir)
            else:
                working_dir = self._cwd
                child_env = _build_subprocess_environment(self._env, None)

            async with timeout_at(deadline):
                self._process = await create_subprocess_exec(
                    *self._command,
                    stdin=PIPE,
                    stdout=PIPE,
                    stderr=DEVNULL,
                    cwd=working_dir,
                    env=child_env,
                )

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

        Notes
        -----
        Repeated calls are idempotent and safe before ``start()`` or after a
        failed or cancelled launch. Ephemeral scratch cleanup runs even if
        subprocess reaping raises.

        Node usage scope: Worker - Releases local subprocess and scratch resources.
        """
        self._policy = None
        process = self._process
        self._process = None
        scratch = self._scratch
        self._scratch = None
        try:
            await close_local_subprocess(process, self._cleanup_timeout_s)
        finally:
            if scratch is not None:
                await to_thread(scratch.cleanup)
