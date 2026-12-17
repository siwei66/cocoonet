"""Tests for worker-side execution message handling."""

import pickle
import subprocess
import sys
from io import BytesIO

import pytest

from cocoonet import _execution_codec, _execution_worker
from cocoonet._contracts.execution import ExecutionTrustMode, ModelFamily


def _echo_binary(
    trust_mode: ExecutionTrustMode,
    metadata: dict[str, object],
    buffers: tuple[memoryview, ...],
) -> tuple[dict[str, _execution_codec._JsonValue], tuple[memoryview, ...]]:
    """Echo the received binary data for one recognized operation."""
    if metadata != {"operation": "echo"}:
        raise ValueError("Unsupported echo request.")
    return {"operation": "echo", "mode": trust_mode.value}, buffers


@pytest.mark.parametrize("trust_mode", [ExecutionTrustMode.PRIVATE, ExecutionTrustMode.DECLARATIVE])
def test_handle_execution_message_encodes_worker_reply(trust_mode: ExecutionTrustMode) -> None:
    """Dispatch with the configured mode and return a data-only reply."""
    request = _execution_codec.encode_execution_message({"operation": "echo"}, (b"example",), 256, 512)

    reply = _execution_worker.handle_execution_message(
        request, trust_mode, _echo_binary, max_header_bytes=256, max_payload_bytes=512
    )

    metadata, buffers = _execution_codec.decode_execution_message(reply, 256)
    assert metadata == {"operation": "echo", "mode": trust_mode.value}
    assert tuple(bytes(buffer) for buffer in buffers) == (b"example",)


def test_handle_execution_message_rejects_request_owned_trust_mode() -> None:
    """Reject an attempt to place admission policy in request metadata."""
    request = _execution_codec.encode_execution_message({"operation": "echo", "trust_mode": "private"}, (), 256, 512)

    with pytest.raises(ValueError, match="worker-owned trust_mode"):
        _execution_worker.handle_execution_message(
            request, ExecutionTrustMode.DECLARATIVE, _echo_binary, max_header_bytes=256, max_payload_bytes=512
        )


def test_handle_execution_message_rejects_oversized_request() -> None:
    """Reject a request over the worker's limit before dispatch."""
    request = _execution_codec.encode_execution_message({"operation": "echo"}, (b"example",), 256, 512)

    with pytest.raises(ValueError, match="max_payload_bytes"):
        _execution_worker.handle_execution_message(
            request,
            ExecutionTrustMode.DECLARATIVE,
            _echo_binary,
            max_header_bytes=256,
            max_payload_bytes=len(request) - 1,
        )


def test_serve_execution_session_writes_readiness_and_ordered_replies() -> None:
    """Serve two framed requests and return when the input ends between frames."""
    first = _execution_codec.encode_execution_message({"operation": "echo"}, (b"first",), 256, 512)
    second = _execution_codec.encode_execution_message({"operation": "echo"}, (b"second",), 256, 512)
    reader = BytesIO(len(first).to_bytes(4, "big") + first + len(second).to_bytes(4, "big") + second)
    writer = BytesIO()

    _execution_worker.serve_execution_session(
        reader, writer, ExecutionTrustMode.DECLARATIVE, _echo_binary, max_header_bytes=256, max_payload_bytes=512
    )

    writer.seek(0)
    assert writer.read(22) == b'\x00\x00\x00\x12{"status":"ready"}'
    for expected in (b"first", b"second"):
        size = int.from_bytes(writer.read(4), "big")
        metadata, buffers = _execution_codec.decode_execution_message(writer.read(size), 256)
        assert metadata == {"operation": "echo", "mode": "declarative"}
        assert tuple(bytes(buffer) for buffer in buffers) == (expected,)
    assert writer.read() == b""


@pytest.mark.parametrize(
    ("request_bytes", "error", "match"),
    [
        (b"\x00\x00", EOFError, "frame header"),
        (b"\x00\x00\x00\x02a", EOFError, "frame payload"),
        (b"\x00\x00\x00\x00", ValueError, "frame length"),
        (b"\x00\x00\x02\x01", ValueError, "frame length"),
    ],
)
def test_serve_execution_session_rejects_invalid_frames(
    request_bytes: bytes, error: type[Exception], match: str
) -> None:
    """Reject partial frames and reject invalid declared lengths before reading a body."""
    with pytest.raises(error, match=match):
        _execution_worker.serve_execution_session(
            BytesIO(request_bytes),
            BytesIO(),
            ExecutionTrustMode.DECLARATIVE,
            _echo_binary,
            max_header_bytes=256,
            max_payload_bytes=512,
        )


def test_serve_execution_stdio_keeps_diagnostics_out_of_frames() -> None:
    """Carry one reply on stdout and send both kinds of diagnostic to stderr."""
    script = """
import os

from cocoonet._contracts.execution import ExecutionTrustMode
from cocoonet._execution_worker import serve_execution_stdio


def echo(trust_mode, metadata, buffers):
    print("python diagnostic", flush=True)
    os.write(1, b"native diagnostic\\n")
    return {"mode": trust_mode.value}, buffers


serve_execution_stdio(
    ExecutionTrustMode.DECLARATIVE, echo, max_header_bytes=256, max_payload_bytes=512
)
"""
    request = _execution_codec.encode_execution_message({"operation": "echo"}, (b"payload",), 256, 512)
    process = subprocess.run(
        [sys.executable, "-B", "-c", script],
        input=len(request).to_bytes(4, "big") + request,
        capture_output=True,
        check=True,
        timeout=10,
    )

    assert process.stdout.startswith(b'\x00\x00\x00\x12{"status":"ready"}')
    reply_size = int.from_bytes(process.stdout[22:26], "big")
    reply = process.stdout[26:]
    assert len(reply) == reply_size
    metadata, buffers = _execution_codec.decode_execution_message(reply, 256)
    assert metadata == {"mode": "declarative"}
    assert tuple(bytes(buffer) for buffer in buffers) == (b"payload",)
    assert process.stderr.splitlines() == [b"python diagnostic", b"native diagnostic"]


@pytest.mark.parametrize(
    ("family", "extension"),
    [
        (ModelFamily.PYTORCH, ".pt"),
        (ModelFamily.SKLEARN, ".joblib"),
        (ModelFamily.SKLEARN_LIKE, ".joblib"),
        (ModelFamily.SKLEARN_LIKE, ".pkl"),
        (ModelFamily.SKLEARN_LIKE, ".dill"),
    ],
)
def test_validate_executable_model_format_accepts_declared_pairs(family: ModelFamily, extension: str) -> None:
    """Allow each executable format declared for the family in private mode."""
    _execution_worker.validate_executable_model_format(ExecutionTrustMode.PRIVATE, family, extension)


@pytest.mark.parametrize(
    ("trust_mode", "family", "extension", "message"),
    [
        (ExecutionTrustMode.DECLARATIVE, ModelFamily.SKLEARN, ".joblib", "require private"),
        (ExecutionTrustMode.PRIVATE, ModelFamily.PYTORCH, ".pkl", "unsupported for family"),
        (ExecutionTrustMode.PRIVATE, ModelFamily.SKLEARN, ".dill", "unsupported for family"),
        (ExecutionTrustMode.PRIVATE, ModelFamily.SKLEARN_LIKE, ".pt", "unsupported for family"),
        (ExecutionTrustMode.PRIVATE, ModelFamily.SKLEARN_LIKE, ".PKL", "unsupported for family"),
        (ExecutionTrustMode.PRIVATE, ModelFamily.COCOONET, ".pkl", "unsupported for family"),
    ],
)
def test_validate_executable_model_format_rejects_disallowed_inputs(
    trust_mode: ExecutionTrustMode, family: ModelFamily, extension: str, message: str
) -> None:
    """Reject declarative mode, mismatched formats, and undeclared native formats."""
    with pytest.raises(ValueError, match=message):
        _execution_worker.validate_executable_model_format(trust_mode, family, extension)


def test_load_executable_model_in_boundary_uses_exact_loader() -> None:
    """Read an actual pickle artifact through the configured format."""
    artifact = {"offset": 3}
    payload = memoryview(pickle.dumps(artifact))

    assert (
        _execution_worker.load_executable_model_in_boundary(
            ExecutionTrustMode.PRIVATE, ModelFamily.SKLEARN_LIKE, ".pkl", payload, {".pkl": pickle.loads}
        )
        == artifact
    )


@pytest.mark.parametrize(
    ("trust_mode", "family", "extension", "message"),
    [
        (ExecutionTrustMode.DECLARATIVE, ModelFamily.SKLEARN_LIKE, ".pkl", "require private"),
        (ExecutionTrustMode.PRIVATE, ModelFamily.PYTORCH, ".pkl", "unsupported for family"),
        (ExecutionTrustMode.PRIVATE, ModelFamily.SKLEARN_LIKE, ".dill", "No executable model loader"),
    ],
)
def test_load_executable_model_in_boundary_rejects_before_deserializing(
    trust_mode: ExecutionTrustMode, family: ModelFamily, extension: str, message: str
) -> None:
    """Enforce admission and require an exact loader before reading artifact bytes."""
    with pytest.raises(ValueError, match=message):
        _execution_worker.load_executable_model_in_boundary(
            trust_mode, family, extension, memoryview(b"invalid pickle"), {".pkl": pickle.loads}
        )


def test_load_executable_model_in_boundary_propagates_loader_failure() -> None:
    """Surface the original error from the exact loader."""
    with pytest.raises(pickle.UnpicklingError):
        _execution_worker.load_executable_model_in_boundary(
            ExecutionTrustMode.PRIVATE,
            ModelFamily.SKLEARN_LIKE,
            ".pkl",
            memoryview(b"invalid pickle"),
            {".pkl": pickle.loads},
        )
