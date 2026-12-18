"""Tests for worker-side execution message handling."""

import pickle
import subprocess
import sys
from functools import partial
from io import BytesIO
from statistics import linear_regression
from struct import pack, unpack

import dill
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
            ExecutionTrustMode.PRIVATE,
            ModelFamily.SKLEARN_LIKE,
            ".pkl",
            payload,
            _execution_worker._PRIVATE_MODEL_LOADERS,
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


def test_load_private_pytorch_artifact_round_trips_module() -> None:
    """Recover a full PyTorch module and its parameters through the private loader."""
    import torch

    original = torch.nn.Linear(2, 1)
    with BytesIO() as stream:
        torch.save(original, stream)
        payload = memoryview(stream.getvalue())

    loaded = _execution_worker.load_executable_model_in_boundary(
        ExecutionTrustMode.PRIVATE,
        ModelFamily.PYTORCH,
        ".pt",
        payload,
        _execution_worker._PRIVATE_MODEL_LOADERS,
    )

    assert isinstance(loaded, torch.nn.Linear)
    assert loaded.weight.device.type == "cpu"
    torch.testing.assert_close(loaded.weight, original.weight)
    torch.testing.assert_close(loaded.bias, original.bias)


def test_private_model_loaders_loads_dill_closure() -> None:
    """Load a custom callable and its captured state through the registered dill loader."""
    offset = 3

    def add_offset(value: int) -> int:
        """Add the captured offset."""
        return value + offset

    payload = memoryview(dill.dumps(add_offset))
    loaded = _execution_worker.load_executable_model_in_boundary(
        ExecutionTrustMode.PRIVATE,
        ModelFamily.SKLEARN_LIKE,
        ".dill",
        payload,
        _execution_worker._PRIVATE_MODEL_LOADERS,
    )

    assert callable(loaded)
    assert loaded(2) == 5


@pytest.mark.parametrize("compress", [0, 3])
def test_private_model_loaders_loads_joblib_artifact(compress: int) -> None:
    """Round-trip an uncompressed or compressed artifact through the registered Joblib loader."""
    import joblib

    artifact = {"offset": 3}
    with BytesIO() as stream:
        joblib.dump(artifact, stream, compress=compress)
        payload = memoryview(stream.getvalue())

    loaded = _execution_worker.load_executable_model_in_boundary(
        ExecutionTrustMode.PRIVATE,
        ModelFamily.SKLEARN,
        ".joblib",
        payload,
        _execution_worker._PRIVATE_MODEL_LOADERS,
    )

    assert loaded == artifact


def test_admit_declarative_model_envelope_preserves_specification_and_buffers() -> None:
    """Admit decoded JSON and its ordered data buffers without interpreting them."""
    specification: dict[str, _execution_codec._JsonValue] = {
        "component": "linear_regression",
        "parameters": {"fit_intercept": True},
    }
    payload = _execution_codec.encode_execution_message(
        {"family": "sklearn", "specification": specification}, (b"data",), 256, 512
    )
    metadata, buffers = _execution_codec.decode_execution_message(payload, 256)

    family, admitted_specification, admitted_buffers = _execution_worker.admit_declarative_model_envelope(
        metadata, buffers
    )

    assert family is ModelFamily.SKLEARN
    assert admitted_specification == specification
    assert admitted_buffers is buffers
    assert tuple(bytes(buffer) for buffer in admitted_buffers) == (b"data",)


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({"family": "sklearn"}, "only family and specification"),
        ({"family": "sklearn", "specification": {}, "extension": ".pkl"}, "only family and specification"),
        ({"family": 1, "specification": {}}, "family string and a specification object"),
        ({"family": "sklearn", "specification": []}, "family string and a specification object"),
        ({"family": "unknown", "specification": {}}, "not a valid ModelFamily"),
    ],
)
def test_admit_declarative_model_envelope_rejects_invalid_metadata(metadata: dict[str, object], message: str) -> None:
    """Reject invalid envelope fields and types before reconstruction."""
    with pytest.raises(ValueError, match=message):
        _execution_worker.admit_declarative_model_envelope(metadata, ())


def test_load_model_in_boundary_retains_private_artifact() -> None:
    """Load an actual artifact and return a handle to the retained value."""
    artifact = {"offset": 3}
    metadata: dict[str, object] = {"family": "sklearn-like", "extension": ".pkl"}
    buffers = (memoryview(pickle.dumps(artifact)),)
    models: dict[str, object] = {}

    handle = _execution_worker.load_model_in_boundary(ExecutionTrustMode.PRIVATE, metadata, buffers, models)

    assert handle
    assert models == {handle: artifact}


@pytest.mark.parametrize("trust_mode", [ExecutionTrustMode.PRIVATE, ExecutionTrustMode.DECLARATIVE])
def test_load_model_in_boundary_retains_declarative_envelope(trust_mode: ExecutionTrustMode) -> None:
    """Keep the unresolved specification and data available under the returned handle."""
    specification = {"component": "linear_regression"}
    metadata: dict[str, object] = {"family": "sklearn", "specification": specification}
    buffers = (memoryview(b"data"),)
    models: dict[str, object] = {}

    handle = _execution_worker.load_model_in_boundary(trust_mode, metadata, buffers, models)

    assert handle
    assert models == {handle: (ModelFamily.SKLEARN, specification, buffers)}


@pytest.mark.parametrize(
    ("trust_mode", "metadata", "buffers", "message"),
    [
        (
            ExecutionTrustMode.DECLARATIVE,
            {"family": "sklearn-like", "extension": ".pkl"},
            (memoryview(b"invalid pickle"),),
            "require private",
        ),
        (
            ExecutionTrustMode.PRIVATE,
            {"family": "sklearn-like", "extension": ".pkl", "specification": {}},
            (memoryview(b"invalid pickle"),),
            "one artifact buffer",
        ),
        (ExecutionTrustMode.PRIVATE, {"family": "sklearn-like", "extension": ".pkl"}, (), "one artifact buffer"),
        (
            ExecutionTrustMode.PRIVATE,
            {"family": "sklearn-like", "extension": 1},
            (memoryview(b"invalid pickle"),),
            "extension string",
        ),
    ],
)
def test_load_model_in_boundary_leaves_table_empty_on_rejection(
    trust_mode: ExecutionTrustMode,
    metadata: dict[str, object],
    buffers: tuple[memoryview, ...],
    message: str,
) -> None:
    """Reject invalid or disallowed requests before retaining a session entry."""
    models: dict[str, object] = {}
    with pytest.raises(ValueError, match=message):
        _execution_worker.load_model_in_boundary(trust_mode, metadata, buffers, models)
    assert models == {}


def _fit_predict_linear_fold(
    model: object,
    fold: dict[str, object],
    buffers: tuple[memoryview, ...],
) -> tuple[dict[str, _execution_codec._JsonValue], tuple[bytes, ...]]:
    """Fit a linear regression and predict on the supplied test inputs in order."""
    fold_id = fold.get("fold_id")
    if model != {"regression": "linear"} or not isinstance(fold_id, str):
        raise ValueError("Expected a linear model and a fold identifier.")
    train_x, train_y, test_x = buffers
    fit = linear_regression(unpack("<3d", train_x), unpack("<3d", train_y))
    predictions = tuple(fit.slope * value + fit.intercept for value in unpack("<2d", test_x))
    return {"fold_id": fold_id}, (pack("<2d", *predictions),)


def test_invoke_model_in_boundary_fits_and_predicts_using_retained_model() -> None:
    """Load a model, resolve its handle, and return predictions in test input order."""
    models: dict[str, object] = {}
    handle = _execution_worker.load_model_in_boundary(
        ExecutionTrustMode.PRIVATE,
        {"family": "sklearn-like", "extension": ".pkl"},
        (memoryview(pickle.dumps({"regression": "linear"})),),
        models,
    )
    buffers = (
        memoryview(pack("<3d", 0.0, 1.0, 2.0)),
        memoryview(pack("<3d", 1.0, 3.0, 5.0)),
        memoryview(pack("<2d", 4.0, 1.0)),
    )

    metadata, predictions = _execution_worker.invoke_model_in_boundary(
        handle, {"fold_id": "1"}, buffers, models, _fit_predict_linear_fold
    )

    assert metadata == {"fold_id": "1"}
    assert len(predictions) == 1
    assert unpack("<2d", predictions[0]) == pytest.approx((9.0, 3.0))


def test_invoke_model_in_boundary_rejects_unknown_handle() -> None:
    """Reject an unresolved handle before the fold adapter can run."""
    models: dict[str, object] = {"existing": {"regression": "linear"}}
    with pytest.raises(ValueError, match="Unknown execution model handle"):
        _execution_worker.invoke_model_in_boundary("missing", {}, (), models, _fit_predict_linear_fold)


def test_dispatch_execution_operation_loads_and_invokes_through_messages() -> None:
    """Load a model and fit a fold through the same session and message codec."""
    models: dict[str, object] = {}
    handler = partial(
        _execution_worker.dispatch_execution_operation, models=models, fit_predict=_fit_predict_linear_fold
    )
    load_request = _execution_codec.encode_execution_message(
        {"operation": "load_model", "family": "sklearn-like", "extension": ".pkl"},
        (pickle.dumps({"regression": "linear"}),),
        256,
        512,
    )
    load_reply = _execution_worker.handle_execution_message(
        load_request, ExecutionTrustMode.PRIVATE, handler, max_header_bytes=256, max_payload_bytes=512
    )
    load_metadata, load_buffers = _execution_codec.decode_execution_message(load_reply, 256)
    handle = load_metadata["handle"]
    assert isinstance(handle, str)
    assert load_buffers == ()

    fold_request = _execution_codec.encode_execution_message(
        {"operation": "fit_predict", "handle": handle, "fold_id": "1"},
        (pack("<3d", 0.0, 1.0, 2.0), pack("<3d", 1.0, 3.0, 5.0), pack("<2d", 4.0, 1.0)),
        256,
        512,
    )
    fold_reply = _execution_worker.handle_execution_message(
        fold_request, ExecutionTrustMode.PRIVATE, handler, max_header_bytes=256, max_payload_bytes=512
    )
    fold_metadata, predictions = _execution_codec.decode_execution_message(fold_reply, 256)

    assert fold_metadata == {"fold_id": "1"}
    assert len(predictions) == 1
    assert unpack("<2d", predictions[0]) == pytest.approx((9.0, 3.0))


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({}, "Unsupported execution operation"),
        ({"operation": "unknown"}, "Unsupported execution operation"),
        ({"operation": "fit_predict"}, "requires a model handle string"),
        ({"operation": "fit_predict", "handle": 1}, "requires a model handle string"),
    ],
)
def test_dispatch_execution_operation_rejects_invalid_routing_metadata(
    metadata: dict[str, object], message: str
) -> None:
    """Reject invalid routing fields before loading or invoking a model."""
    models: dict[str, object] = {}
    with pytest.raises(ValueError, match=message):
        _execution_worker.dispatch_execution_operation(
            ExecutionTrustMode.PRIVATE, metadata, (), models=models, fit_predict=_fit_predict_linear_fold
        )
    assert models == {}


def test_run_execution_worker_serves_model_load_in_child_process() -> None:
    """Bind the real dispatcher and return a model handle through the stdio protocol."""
    script = """
import runpy
import sys

from cocoonet._contracts.execution import ExecutionTrustMode
from cocoonet._execution_worker import run_execution_worker

fit_predict = runpy.run_path(sys.argv[1])["_fit_predict_linear_fold"]
run_execution_worker(ExecutionTrustMode.PRIVATE, fit_predict, max_header_bytes=256, max_payload_bytes=512)
"""
    request = _execution_codec.encode_execution_message(
        {"operation": "load_model", "family": "sklearn-like", "extension": ".pkl"},
        (pickle.dumps({"regression": "linear"}),),
        256,
        512,
    )
    process = subprocess.run(
        [sys.executable, "-B", "-c", script, __file__],
        input=len(request).to_bytes(4, "big") + request,
        capture_output=True,
        check=True,
        timeout=10,
    )

    output = BytesIO(process.stdout)
    assert output.read(22) == b'\x00\x00\x00\x12{"status":"ready"}'
    size = int.from_bytes(output.read(4), "big")
    metadata, buffers = _execution_codec.decode_execution_message(output.read(size), 256)
    assert metadata.keys() == {"handle"}
    handle = metadata["handle"]
    assert isinstance(handle, str) and handle
    assert buffers == ()
    assert output.read() == b""
