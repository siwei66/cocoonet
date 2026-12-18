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


def test_staged_buffer_allocates_and_appends_chunks_in_place() -> None:
    """Assemble sequential chunks into one pre-allocated writable buffer without reallocation."""
    staged: dict[str, _execution_worker._StagedBuffer] = {}

    handle, received = _execution_worker.begin_staged_buffer({"total_bytes": 6}, (memoryview(b"ab"),), staged)
    assert handle in staged
    assert received == 2
    storage_id = id(staged[handle][0])

    assert (
        _execution_worker.append_staged_buffer_chunk(
            {"buffer_handle": handle, "offset": 2}, (memoryview(b"cd"),), staged
        )
        == 4
    )
    assert (
        _execution_worker.append_staged_buffer_chunk(
            {"buffer_handle": handle, "offset": 4}, (memoryview(b"ef"),), staged
        )
        == 6
    )

    buffer, total = staged[handle]
    assert id(buffer) == storage_id
    assert total == 6
    assert bytes(buffer) == b"abcdef"


@pytest.mark.parametrize(
    ("metadata", "buffers", "message"),
    [
        ({}, (), "only the total_bytes"),
        ({"total_bytes": 0}, (), "positive integer"),
        ({"total_bytes": True}, (), "positive integer"),
        ({"total_bytes": 4}, (memoryview(b"a"), memoryview(b"b")), "at most one initial chunk"),
        ({"total_bytes": 2}, (memoryview(b"abc"),), "exceeds total_bytes"),
    ],
)
def test_begin_staged_buffer_rejects_invalid_requests(
    metadata: dict[str, object], buffers: tuple[memoryview, ...], message: str
) -> None:
    """Reject malformed allocation requests without mutating the staged buffer table."""
    staged: dict[str, _execution_worker._StagedBuffer] = {}
    with pytest.raises(ValueError, match=message):
        _execution_worker.begin_staged_buffer(metadata, buffers, staged)
    assert staged == {}


@pytest.mark.parametrize(
    ("metadata", "buffers", "message"),
    [
        ({"buffer_handle": "h"}, (memoryview(b"a"),), "buffer_handle, offset, and one chunk"),
        ({"buffer_handle": "h", "offset": 0}, (), "buffer_handle, offset, and one chunk"),
        ({"buffer_handle": "h", "offset": True}, (memoryview(b"a"),), "integer offset"),
        ({"buffer_handle": "missing", "offset": 0}, (memoryview(b"a"),), "Unknown staged buffer handle"),
        ({"buffer_handle": "h", "offset": 1}, (memoryview(b"a"),), "does not match expected offset"),
        ({"buffer_handle": "h", "offset": 0}, (memoryview(b""),), "nonempty and fit"),
        ({"buffer_handle": "h", "offset": 0}, (memoryview(b"abcde"),), "nonempty and fit"),
    ],
)
def test_append_staged_buffer_chunk_rejects_invalid_chunks(
    metadata: dict[str, object], buffers: tuple[memoryview, ...], message: str
) -> None:
    """Reject unknown handles, out-of-order offsets, empty chunks, and overflows."""
    staged: dict[str, _execution_worker._StagedBuffer] = {"h": (bytearray(4), 0)}
    with pytest.raises(ValueError, match=message):
        _execution_worker.append_staged_buffer_chunk(metadata, buffers, staged)
    assert staged["h"][1] == 0


def _fit_linear_fold(
    model: object,
    fold: dict[str, object],
    buffers: tuple[memoryview, ...],
) -> tuple[object, dict[str, _execution_codec._JsonValue], tuple[bytes, ...]]:
    """Fit a linear regression using only the supplied training buffers."""
    fold_id = fold.get("fold_id")
    if model != {"regression": "linear"} or not isinstance(fold_id, str):
        raise ValueError("Expected a linear model and a fold identifier.")
    train_x, train_y = buffers
    fitted = linear_regression(unpack("<3d", train_x), unpack("<3d", train_y))
    return fitted, {"fold_id": fold_id}, ()


def _predict_linear_fold(
    fitted: object,
    fold: dict[str, object],
    buffers: tuple[memoryview, ...],
) -> tuple[dict[str, _execution_codec._JsonValue], tuple[bytes, ...]]:
    """Predict on the supplied testing buffer using the fitted linear model."""
    fold_id = fold.get("fold_id")
    if not isinstance(fold_id, str) or not hasattr(fitted, "slope") or not hasattr(fitted, "intercept"):
        raise ValueError("Expected a fitted linear model and a fold identifier.")
    (test_x,) = buffers
    predictions = tuple(fitted.slope * value + fitted.intercept for value in unpack("<2d", test_x))
    return {"fold_id": fold_id}, (pack("<2d", *predictions),)


def test_fit_and_predict_in_boundary_supports_inline_and_staged_buffers_with_cleanup() -> None:
    """Run separate fit and predict calls while releasing staged buffers and fitted fold state."""
    models: dict[str, object] = {}
    fitted_models: dict[str, object] = {}
    staged: dict[str, _execution_worker._StagedBuffer] = {}
    model_handle = _execution_worker.load_model_in_boundary(
        ExecutionTrustMode.PRIVATE,
        {"family": "sklearn-like", "extension": ".pkl"},
        (memoryview(pickle.dumps({"regression": "linear"})),),
        models,
    )

    x_handle, _ = _execution_worker.begin_staged_buffer(
        {"total_bytes": 24}, (memoryview(pack("<3d", 0.0, 1.0, 2.0)),), staged
    )
    y_handle, _ = _execution_worker.begin_staged_buffer(
        {"total_bytes": 24}, (memoryview(pack("<3d", 1.0, 3.0, 5.0)),), staged
    )
    fit_handle, fit_meta, fit_buffers = _execution_worker.fit_model_in_boundary(
        model_handle,
        {"fold_id": "1", "buffer_handles": [x_handle, y_handle]},
        (),
        models,
        fitted_models,
        staged,
        _fit_linear_fold,
    )

    assert fit_meta == {"fold_id": "1"}
    assert fit_buffers == ()
    assert staged == {}
    assert fit_handle in fitted_models

    pred_meta, pred_buffers = _execution_worker.predict_model_in_boundary(
        fit_handle,
        {"fold_id": "1"},
        (memoryview(pack("<2d", 4.0, 1.0)),),
        fitted_models,
        staged,
        _predict_linear_fold,
    )

    assert pred_meta == {"fold_id": "1"}
    assert unpack("<2d", pred_buffers[0]) == pytest.approx((9.0, 3.0))
    assert fitted_models == {}
    assert model_handle in models


def test_fit_and_predict_in_boundary_rejects_invalid_handles_and_incomplete_buffers() -> None:
    """Reject unknown handles, mixed inline/staged inputs, and incomplete staged buffers."""
    models: dict[str, object] = {"m": {"regression": "linear"}}
    fitted_models: dict[str, object] = {"f": linear_regression((0.0, 1.0), (1.0, 3.0))}
    staged: dict[str, _execution_worker._StagedBuffer] = {"partial": (bytearray(8), 4)}

    with pytest.raises(ValueError, match="Unknown execution model handle"):
        _execution_worker.fit_model_in_boundary("missing", {}, (), models, fitted_models, staged, _fit_linear_fold)
    with pytest.raises(ValueError, match="Unknown fitted execution model handle"):
        _execution_worker.predict_model_in_boundary("missing", {}, (), fitted_models, staged, _predict_linear_fold)
    with pytest.raises(ValueError, match="is incomplete"):
        _execution_worker.fit_model_in_boundary(
            "m", {"buffer_handles": ["partial"]}, (), models, fitted_models, staged, _fit_linear_fold
        )
    with pytest.raises(ValueError, match="no inline buffers"):
        _execution_worker.predict_model_in_boundary(
            "f",
            {"buffer_handles": ["partial"]},
            (memoryview(b"x"),),
            fitted_models,
            staged,
            _predict_linear_fold,
        )


def test_dispatch_execution_operation_loads_stages_fits_and_predicts_through_messages() -> None:
    """Load a model, stage chunked training inputs, fit, and predict through the message codec."""
    models: dict[str, object] = {}
    fitted_models: dict[str, object] = {}
    staged_buffers: dict[str, _execution_worker._StagedBuffer] = {}
    handler = partial(
        _execution_worker.dispatch_execution_operation,
        models=models,
        fitted_models=fitted_models,
        staged_buffers=staged_buffers,
        fit=_fit_linear_fold,
        predict=_predict_linear_fold,
    )

    def _call(
        metadata: dict[str, _execution_codec._JsonValue], buffers: tuple[bytes, ...]
    ) -> tuple[dict[str, object], tuple[memoryview, ...]]:
        """Encode one request, run the message handler, and decode its reply."""
        request = _execution_codec.encode_execution_message(metadata, buffers, 256, 512)
        reply = _execution_worker.handle_execution_message(
            request, ExecutionTrustMode.PRIVATE, handler, max_header_bytes=256, max_payload_bytes=512
        )
        return _execution_codec.decode_execution_message(reply, 256)

    load_meta, load_buffers = _call(
        {"operation": "load_model", "family": "sklearn-like", "extension": ".pkl"},
        (pickle.dumps({"regression": "linear"}),),
    )
    model_handle = load_meta["handle"]
    assert isinstance(model_handle, str)
    assert load_buffers == ()

    train_x_bytes = pack("<3d", 0.0, 1.0, 2.0)
    begin_meta, _ = _call({"operation": "begin_buffer", "total_bytes": 24}, (train_x_bytes[:12],))
    x_handle = begin_meta["buffer_handle"]
    assert isinstance(x_handle, str)
    assert begin_meta["received_bytes"] == 12
    append_meta, _ = _call(
        {"operation": "append_buffer_chunk", "buffer_handle": x_handle, "offset": 12}, (train_x_bytes[12:],)
    )
    assert append_meta == {"received_bytes": 24}

    y_meta, _ = _call({"operation": "begin_buffer", "total_bytes": 24}, (pack("<3d", 1.0, 3.0, 5.0),))
    y_handle = y_meta["buffer_handle"]
    assert isinstance(y_handle, str)

    fit_meta, fit_buffers = _call(
        {"operation": "fit", "handle": model_handle, "fold_id": "1", "buffer_handles": [x_handle, y_handle]}, ()
    )
    fit_handle = fit_meta["fit_handle"]
    assert isinstance(fit_handle, str)
    assert fit_meta["fold_id"] == "1"
    assert fit_buffers == ()
    assert staged_buffers == {}
    assert fit_handle in fitted_models

    pred_meta, predictions = _call(
        {"operation": "predict", "fit_handle": fit_handle, "fold_id": "1"}, (pack("<2d", 4.0, 1.0),)
    )
    assert pred_meta == {"fold_id": "1"}
    assert len(predictions) == 1
    assert unpack("<2d", predictions[0]) == pytest.approx((9.0, 3.0))
    assert fitted_models == {}


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({}, "Unsupported execution operation"),
        ({"operation": "unknown"}, "Unsupported execution operation"),
        ({"operation": "fit_predict"}, "Unsupported execution operation"),
        ({"operation": "fit"}, "Fit requires a model handle string"),
        ({"operation": "fit", "handle": 1}, "Fit requires a model handle string"),
        ({"operation": "predict"}, "Predict requires a fit_handle string"),
        ({"operation": "predict", "fit_handle": 1}, "Predict requires a fit_handle string"),
    ],
)
def test_dispatch_execution_operation_rejects_invalid_routing_metadata(
    metadata: dict[str, object], message: str
) -> None:
    """Reject invalid routing fields before loading, staging, fitting, or predicting."""
    models: dict[str, object] = {}
    fitted_models: dict[str, object] = {}
    staged_buffers: dict[str, _execution_worker._StagedBuffer] = {}
    with pytest.raises(ValueError, match=message):
        _execution_worker.dispatch_execution_operation(
            ExecutionTrustMode.PRIVATE,
            metadata,
            (),
            models=models,
            fitted_models=fitted_models,
            staged_buffers=staged_buffers,
            fit=_fit_linear_fold,
            predict=_predict_linear_fold,
        )
    assert models == {}
    assert fitted_models == {}
    assert staged_buffers == {}


def test_run_execution_worker_serves_model_load_in_child_process() -> None:
    """Bind the real dispatcher and return a model handle through the stdio protocol."""
    script = """
import runpy
import sys

from cocoonet._contracts.execution import ExecutionTrustMode
from cocoonet._execution_worker import run_execution_worker

module = runpy.run_path(sys.argv[1])
run_execution_worker(
    ExecutionTrustMode.PRIVATE,
    module["_fit_linear_fold"],
    module["_predict_linear_fold"],
    max_header_bytes=256,
    max_payload_bytes=512,
)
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
