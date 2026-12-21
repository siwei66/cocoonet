"""Tests for worker-side execution message handling."""

import asyncio
import pickle
import subprocess
import sys
from collections.abc import Iterator
from functools import partial
from io import BytesIO
from pathlib import Path
from statistics import linear_regression
from struct import pack, unpack
from threading import get_ident

import dill
import numpy as np
import pytest

from cocoonet import _execution_codec, _execution_data, _execution_worker, _oci
from cocoonet._contracts.data import FoldRecord, SampleRecord
from cocoonet._contracts.execution import ConfirmedBoundaryFaultError, ExecutionTrustMode, ModelFamily, TaskKind
from cocoonet._contracts.identity import DatasetId, FoldId, ModelId, ParentId, SampleId
from cocoonet._contracts.prediction import RegressionPredictions
from cocoonet._storage.paths import (
    build_worker_storage_layout,
    worker_dataset_directory,
    worker_trusted_model_path,
)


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


def test_handle_execution_message_encodes_handler_error_and_keeps_session_alive() -> None:
    """Return a structured error reply on handler failure so subsequent requests still succeed."""

    def failing_then_ok(
        trust_mode: ExecutionTrustMode,
        metadata: dict[str, object],
        buffers: tuple[memoryview, ...],
    ) -> tuple[dict[str, _execution_codec._JsonValue], tuple[memoryview, ...]]:
        """Fail on bad_fit and succeed on echo."""
        if metadata.get("operation") == "bad_fit":
            raise ValueError("Singular matrix in fold fit.")
        return {"mode": trust_mode.value}, buffers

    first = _execution_codec.encode_execution_message({"operation": "bad_fit"}, (), 1024, 2048)
    second = _execution_codec.encode_execution_message({"operation": "echo"}, (b"ok",), 1024, 2048)
    reader = BytesIO(len(first).to_bytes(4, "big") + first + len(second).to_bytes(4, "big") + second)
    writer = BytesIO()

    _execution_worker.serve_execution_session(
        reader, writer, ExecutionTrustMode.DECLARATIVE, failing_then_ok, max_header_bytes=1024, max_payload_bytes=2048
    )

    writer.seek(0)
    assert writer.read(22) == b'\x00\x00\x00\x12{"status":"ready"}'
    err_size = int.from_bytes(writer.read(4), "big")
    err_meta, err_buffers = _execution_codec.decode_execution_message(writer.read(err_size), 1024)
    assert err_buffers == ()
    with pytest.raises(_execution_data.ExecutionOperationError, match="ValueError: Singular matrix") as caught:
        _execution_data._raise_if_execution_error(err_meta)
    assert caught.value.exception_type == "ValueError"
    assert "Singular matrix in fold fit." in caught.value.remote_traceback

    ok_size = int.from_bytes(writer.read(4), "big")
    ok_meta, ok_buffers = _execution_codec.decode_execution_message(writer.read(ok_size), 1024)
    assert ok_meta == {"mode": "declarative"}
    assert tuple(bytes(buf) for buf in ok_buffers) == (b"ok",)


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


def test_run_configured_execution_worker_serves_model_load_in_child_process() -> None:
    """Start the configured stdio session and load a model through its dispatcher."""
    script = """
import numpy as np

from cocoonet._contracts.execution import ExecutionTrustMode, TaskKind
from cocoonet._execution_worker import run_configured_execution_worker


def fit_model(model, features, targets):
    return float(np.mean(targets))


def predict_model(model, features):
    values = np.full(len(features), model, dtype=np.float64)
    return {"floating_precision": "float64"}, (values.tobytes(),)


run_configured_execution_worker(
    ExecutionTrustMode.PRIVATE,
    TaskKind.REGRESSION,
    "float32",
    fit_model,
    predict_model,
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
        [sys.executable, "-B", "-c", script],
        input=len(request).to_bytes(4, "big") + request,
        capture_output=True,
        check=True,
        timeout=10,
    )

    async def read_reply() -> bytes:
        """Read the real worker output with the host's readiness and frame readers."""
        reader = asyncio.StreamReader()
        reader.feed_data(process.stdout)
        reader.feed_eof()
        await _oci.await_oci_ready(
            reader, asyncio.get_running_loop().time() + 1.0, expected_trust_mode=ExecutionTrustMode.PRIVATE
        )
        reply = await _oci.read_oci_frame(reader, 1024)
        assert reader.at_eof()
        return reply

    metadata, buffers = _execution_codec.decode_execution_message(asyncio.run(read_reply()), 256)
    assert metadata.keys() == {"handle"}
    handle = metadata["handle"]
    assert isinstance(handle, str) and handle
    assert buffers == ()


@pytest.mark.parametrize("staged", [False, True])
def test_decode_execution_feature_array_preserves_shape_and_precision(staged: bool) -> None:
    """Reconstruct inline and staged feature arrays without copying or changing precision."""
    features = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    raw = features.tobytes()
    buffer = memoryview(bytearray(raw) if staged else raw)

    result = _execution_worker.decode_execution_feature_array(buffer, features.shape, "float32")

    np.testing.assert_array_equal(result, features)
    assert result.dtype == np.dtype("float32")
    assert result.flags.c_contiguous
    assert not result.flags.writeable
    assert np.shares_memory(result, np.frombuffer(buffer, dtype=np.float32))


@pytest.mark.parametrize("shape", [(), (2, -1), (2, 3)])
def test_decode_execution_feature_array_rejects_invalid_shape(shape: tuple[int, ...]) -> None:
    """Reject missing, negative, and byte-incompatible shapes."""
    buffer = memoryview(np.arange(4, dtype=np.float32))

    with pytest.raises(ValueError, match="shape"):
        _execution_worker.decode_execution_feature_array(buffer, shape, "float32")


def test_decode_execution_training_targets_preserves_dtype_and_label_order() -> None:
    """Decode the binary and JSON training target forms in their original order."""
    values = np.array([3.5, -2.0, 0.25], dtype=np.float64)
    message = _execution_codec.encode_execution_message(
        {"labels": ["second", "first", "second"]}, (memoryview(values),), 256, 512
    )
    metadata, buffers = _execution_codec.decode_execution_message(message, 256)
    decoded_labels = metadata["labels"]
    assert isinstance(decoded_labels, list)

    regression = _execution_worker.decode_execution_training_targets(TaskKind.REGRESSION, buffers[0], 3)
    classification = _execution_worker.decode_execution_training_targets(TaskKind.CLASSIFICATION, decoded_labels, 3)

    assert isinstance(regression, np.ndarray)
    np.testing.assert_array_equal(regression, values)
    assert regression.dtype == np.dtype("float64")
    assert not regression.flags.writeable
    assert classification == ("second", "first", "second")


@pytest.mark.parametrize(
    ("task_kind", "targets", "sample_count", "message"),
    [
        (TaskKind.REGRESSION, ["label"], 1, "float64 buffer"),
        (TaskKind.REGRESSION, memoryview(bytes(8)), 2, "match its shape"),
        (TaskKind.CLASSIFICATION, memoryview(bytes(8)), 1, "one string label"),
        (TaskKind.CLASSIFICATION, ["label"], 2, "one string label"),
        (TaskKind.CLASSIFICATION, [], 0, "positive sample count"),
    ],
)
def test_decode_execution_training_targets_rejects_mismatched_targets(
    task_kind: TaskKind, targets: memoryview | list[str], sample_count: int, message: str
) -> None:
    """Reject the wrong target form or a count that cannot match the features."""
    with pytest.raises(ValueError, match=message):
        _execution_worker.decode_execution_training_targets(task_kind, targets, sample_count)


@pytest.mark.parametrize("task_kind", [TaskKind.REGRESSION, TaskKind.CLASSIFICATION])
def test_decode_execution_fit_inputs_reconstructs_training_population(task_kind: TaskKind) -> None:
    """Decode training features and targets from the same framed request."""
    feature_values = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    target_values = np.array([4.5, 6.25], dtype=np.float64)
    metadata: dict[str, _execution_codec._JsonValue] = {"feature_shape": [2, 2]}
    buffers: tuple[memoryview, ...] = (memoryview(feature_values),)
    if task_kind is TaskKind.REGRESSION:
        buffers += (memoryview(target_values),)
    else:
        metadata["targets"] = ["second", "first"]

    frame = _execution_codec.encode_execution_message(metadata, buffers, 256, 512)
    fold, resolved_buffers = _execution_codec.decode_execution_message(frame, 256)
    features, targets = _execution_worker.decode_execution_fit_inputs(
        fold, resolved_buffers, task_kind=task_kind, floating_precision="float32"
    )

    np.testing.assert_array_equal(features, feature_values)
    assert features.dtype == np.dtype("float32")
    if task_kind is TaskKind.REGRESSION:
        assert isinstance(targets, np.ndarray)
        np.testing.assert_array_equal(targets, target_values)
        assert targets.dtype == np.dtype("float64")
    else:
        assert targets == ("second", "first")


def test_decode_execution_fit_inputs_rejects_classification_target_buffer() -> None:
    """Reject a binary target buffer on the classification fit path."""
    buffer = memoryview(np.array([1.0], dtype=np.float32))

    with pytest.raises(ValueError, match="one feature buffer"):
        _execution_worker.decode_execution_fit_inputs(
            {"feature_shape": [1, 1], "targets": ["label"]},
            (buffer, buffer),
            task_kind=TaskKind.CLASSIFICATION,
            floating_precision="float32",
        )


def test_decode_execution_predict_inputs_preserves_testing_order() -> None:
    """Decode a testing feature frame in its original row order and precision."""
    expected = np.array([[9.0, 3.0], [1.0, 6.0]], dtype=np.float16)
    frame = _execution_codec.encode_execution_message({"feature_shape": [2, 2]}, (memoryview(expected),), 256, 512)
    fold, buffers = _execution_codec.decode_execution_message(frame, 256)

    features = _execution_worker.decode_execution_predict_inputs(fold, buffers, floating_precision="float16")

    np.testing.assert_array_equal(features, expected)
    assert features.dtype == np.dtype("float16")
    assert not features.flags.writeable


@pytest.mark.parametrize(
    ("fold", "buffer_count", "message"),
    [
        ({}, 1, "feature_shape must be a JSON array"),
        ({"feature_shape": [1, 1]}, 0, "one feature buffer"),
        ({"feature_shape": [1, 1]}, 2, "one feature buffer"),
        ({"feature_shape": [1, 1], "targets": ["label"]}, 1, "no targets"),
    ],
)
def test_decode_execution_predict_inputs_rejects_invalid_payload(
    fold: dict[str, object], buffer_count: int, message: str
) -> None:
    """Reject missing features and additional target data before prediction."""
    buffer = memoryview(np.array([1.0], dtype=np.float32))

    with pytest.raises(ValueError, match=message):
        _execution_worker.decode_execution_predict_inputs(fold, (buffer,) * buffer_count, floating_precision="float32")


def test_fit_configured_execution_fold_retains_fitted_model() -> None:
    """Use decoded training data in a real fit and retain its result in the session."""

    def fit_linear_model(
        model: object, features: np.ndarray, targets: np.ndarray | tuple[str, ...]
    ) -> tuple[float, float]:
        """Fit a fresh linear model with the retained intercept setting."""
        assert isinstance(model, dict)
        assert isinstance(targets, np.ndarray)
        fitted = linear_regression(features[:, 0], targets, proportional=model["proportional"])
        return fitted.slope, fitted.intercept

    model = {"proportional": True}
    fitted_models: dict[str, object] = {}
    features = np.array([[1.0], [2.0], [4.0]], dtype=np.float32)
    targets = np.array([3.0, 6.0, 12.0], dtype=np.float64)
    fit = partial(
        _execution_worker.fit_configured_execution_fold,
        task_kind=TaskKind.REGRESSION,
        floating_precision="float32",
        fit_model=fit_linear_model,
    )

    fit_handle, reply, reply_buffers = _execution_worker.fit_model_in_boundary(
        "linear",
        {"feature_shape": [3, 1]},
        (memoryview(features), memoryview(targets)),
        {"linear": model},
        fitted_models,
        {},
        fit,
    )

    assert fitted_models == {fit_handle: (3.0, 0.0)}
    assert model == {"proportional": True}
    assert reply == {}
    assert reply_buffers == ()


def test_predict_configured_execution_fold_releases_fitted_model_and_staged_features() -> None:
    """Predict in testing row order and release the consumed session state."""

    def predict_linear_model(
        fitted_model: object, features: np.ndarray
    ) -> tuple[dict[str, _execution_codec._JsonValue], tuple[bytes, ...]]:
        """Evaluate the retained linear fit on the decoded testing features."""
        assert isinstance(fitted_model, tuple)
        slope, intercept = fitted_model
        values = np.asarray(slope * features[:, 0] + intercept, dtype=np.float64)
        return {"count": len(values)}, (values.tobytes(),)

    fitted_models: dict[str, object] = {"linear": linear_regression([0.0, 1.0, 2.0], [1.0, 3.0, 5.0])}
    staged: dict[str, _execution_worker._StagedBuffer] = {}
    features = np.array([[4.0], [1.0]], dtype=np.float32)
    feature_handle, _ = _execution_worker.begin_staged_buffer(
        {"total_bytes": features.nbytes}, (memoryview(features).cast("B"),), staged
    )
    predict = partial(
        _execution_worker.predict_configured_execution_fold,
        floating_precision="float32",
        predict_model=predict_linear_model,
    )

    reply, buffers = _execution_worker.predict_model_in_boundary(
        "linear",
        {"feature_shape": [2, 1], "buffer_handles": [feature_handle]},
        (),
        fitted_models,
        staged,
        predict,
    )

    assert reply == {"count": 2}
    assert len(buffers) == 1
    np.testing.assert_array_equal(np.frombuffer(buffers[0], dtype=np.float64), [9.0, 3.0])
    assert fitted_models == {}
    assert staged == {}


@pytest.mark.parametrize("total_bytes", [5, 6, 7])
def test_upload_execution_buffer_uses_worker_staging_protocol(total_bytes: int) -> None:
    """Send real staging messages and require the complete declared upload."""
    staged: dict[str, _execution_worker._StagedBuffer] = {}
    dispatch = partial(
        _execution_worker.dispatch_execution_operation,
        models={},
        fitted_models={},
        staged_buffers=staged,
        fit=_fit_linear_fold,
        predict=_predict_linear_fold,
    )

    async def exchange(request: bytes) -> bytes:
        """Process each request with the worker's actual message handler."""
        return _execution_worker.handle_execution_message(
            request, ExecutionTrustMode.PRIVATE, dispatch, max_header_bytes=256, max_payload_bytes=512
        )

    event_loop_thread = get_ident()

    def read_chunks() -> Iterator[memoryview]:
        """Verify where the iterator advances while yielding real upload bytes."""
        for data in (b"ab", b"cdef"):
            assert get_ident() != event_loop_thread
            yield memoryview(data)

    upload = _execution_data.upload_execution_buffer(
        exchange, read_chunks(), total_bytes=total_bytes, max_header_bytes=256, max_payload_bytes=512
    )
    if total_bytes == 5:
        with pytest.raises(ValueError, match="fit within total_bytes"):
            asyncio.run(upload)
    elif total_bytes == 7:
        with pytest.raises(ValueError, match="ended before total_bytes"):
            asyncio.run(upload)
    else:
        handle = asyncio.run(upload)
        assert staged == {handle: (bytearray(b"abcdef"), 6)}


@pytest.mark.parametrize("staged", [False, True])
def test_invoke_execution_fold_fit_returns_fitted_handle(staged: bool) -> None:
    """Fit through the real worker dispatcher with inline or staged training buffers."""

    def fit_linear_model(
        model: object, features: np.ndarray, targets: np.ndarray | tuple[str, ...]
    ) -> tuple[float, float]:
        """Fit a real linear model using the configured training inputs."""
        assert model == "linear"
        assert isinstance(targets, np.ndarray)
        fitted = linear_regression(features[:, 0], targets)
        return fitted.slope, fitted.intercept

    fitted_models: dict[str, object] = {}
    staged_buffers: dict[str, _execution_worker._StagedBuffer] = {}
    fit = partial(
        _execution_worker.fit_configured_execution_fold,
        task_kind=TaskKind.REGRESSION,
        floating_precision="float32",
        fit_model=fit_linear_model,
    )
    dispatch = partial(
        _execution_worker.dispatch_execution_operation,
        models={"model": "linear"},
        fitted_models=fitted_models,
        staged_buffers=staged_buffers,
        fit=fit,
        predict=_predict_linear_fold,
    )

    async def exchange(request: bytes) -> bytes:
        """Process each request with the worker's actual message handler."""
        return _execution_worker.handle_execution_message(
            request, ExecutionTrustMode.PRIVATE, dispatch, max_header_bytes=256, max_payload_bytes=512
        )

    async def fit_fold() -> str:
        """Send the same training inputs through either transport form."""
        features = np.array([[1.0], [2.0], [4.0]], dtype=np.float32)
        targets = np.array([3.0, 5.0, 9.0], dtype=np.float64)
        buffers: tuple[memoryview, ...] = (memoryview(features), memoryview(targets))
        handles: list[str] = []
        if staged:
            for buffer in buffers:
                handle = await _execution_data.upload_execution_buffer(
                    exchange, iter((buffer,)), total_bytes=buffer.nbytes, max_header_bytes=256, max_payload_bytes=512
                )
                handles.append(handle)
            buffers = ()

        return await _execution_data.invoke_execution_fold_fit(
            exchange,
            "model",
            (3, 1),
            max_header_bytes=256,
            max_payload_bytes=512,
            buffers=buffers,
            buffer_handles=tuple(handles),
        )

    fit_handle = asyncio.run(fit_fold())

    assert fitted_models.keys() == {fit_handle}
    assert fitted_models[fit_handle] == pytest.approx((2.0, 1.0))
    assert staged_buffers == {}


@pytest.mark.parametrize("staged", [False, True])
def test_invoke_execution_fold_predict_returns_predictions(staged: bool) -> None:
    """Return predictions in testing row order for both transport forms."""

    def predict_linear_model(
        fitted_model: object, features: np.ndarray
    ) -> tuple[dict[str, _execution_codec._JsonValue], tuple[bytes, ...]]:
        """Evaluate the fitted linear model on the decoded testing rows."""
        assert isinstance(fitted_model, tuple)
        slope, intercept = fitted_model
        values = np.asarray(slope * features[:, 0] + intercept, dtype=np.float64)
        return {"count": len(values)}, (values.tobytes(),)

    fitted_models: dict[str, object] = {"fit": linear_regression([0.0, 1.0, 2.0], [1.0, 3.0, 5.0])}
    staged_buffers: dict[str, _execution_worker._StagedBuffer] = {}
    predict = partial(
        _execution_worker.predict_configured_execution_fold,
        floating_precision="float32",
        predict_model=predict_linear_model,
    )
    dispatch = partial(
        _execution_worker.dispatch_execution_operation,
        models={},
        fitted_models=fitted_models,
        staged_buffers=staged_buffers,
        fit=_fit_linear_fold,
        predict=predict,
    )

    async def exchange(request: bytes) -> bytes:
        """Process each request with the worker's actual message handler."""
        return _execution_worker.handle_execution_message(
            request, ExecutionTrustMode.PRIVATE, dispatch, max_header_bytes=256, max_payload_bytes=512
        )

    async def predict_fold() -> tuple[dict[str, object], tuple[memoryview, ...]]:
        """Send the same testing features through the selected transport."""
        features = np.array([[4.0], [1.0]], dtype=np.float32)
        feature_buffer = memoryview(features)
        buffer: memoryview | None = feature_buffer
        handle = None
        if staged:
            handle = await _execution_data.upload_execution_buffer(
                exchange,
                iter((feature_buffer,)),
                total_bytes=feature_buffer.nbytes,
                max_header_bytes=256,
                max_payload_bytes=512,
            )
            buffer = None

        return await _execution_data.invoke_execution_fold_predict(
            exchange,
            "fit",
            (2, 1),
            max_header_bytes=256,
            max_payload_bytes=512,
            buffer=buffer,
            buffer_handle=handle,
        )

    reply, buffers = asyncio.run(predict_fold())

    assert reply == {"count": 2}
    assert len(buffers) == 1
    np.testing.assert_array_equal(np.frombuffer(buffers[0], dtype=np.float64), [9.0, 3.0])
    assert fitted_models == {}
    assert staged_buffers == {}


@pytest.mark.parametrize("inline_budget_bytes", [5, 6])
def test_prepare_execution_input_buffers_selects_one_transport(inline_budget_bytes: int) -> None:
    """Apply the combined budget to both buffers and preserve their order."""
    staged: dict[str, _execution_worker._StagedBuffer] = {}
    dispatch = partial(
        _execution_worker.dispatch_execution_operation,
        models={},
        fitted_models={},
        staged_buffers=staged,
        fit=_fit_linear_fold,
        predict=_predict_linear_fold,
    )

    async def exchange(request: bytes) -> bytes:
        """Process staged uploads with the worker's actual message handler."""
        return _execution_worker.handle_execution_message(
            request, ExecutionTrustMode.PRIVATE, dispatch, max_header_bytes=256, max_payload_bytes=512
        )

    event_loop_thread = get_ident()

    def read_chunks(*items: bytes) -> Iterator[memoryview]:
        """Yield input bytes and check that iteration is off the event loop."""
        for data in items:
            assert get_ident() != event_loop_thread
            yield memoryview(data)

    inline, handles = asyncio.run(
        _execution_data.prepare_execution_input_buffers(
            exchange,
            ((4, read_chunks(b"ab", b"cd")), (2, read_chunks(b"ef"))),
            inline_budget_bytes=inline_budget_bytes,
            max_header_bytes=256,
            max_payload_bytes=512,
        )
    )

    if inline_budget_bytes == 6:
        assert tuple(bytes(buffer) for buffer in inline) == (b"abcd", b"ef")
        assert handles == ()
        assert staged == {}
    else:
        assert inline == ()
        assert tuple(staged[handle] for handle in handles) == ((bytearray(b"abcd"), 4), (bytearray(b"ef"), 2))


@pytest.mark.parametrize(
    ("inline_budget_bytes", "payload_delta", "first_operation"),
    [(127, None, "begin_buffer"), (128, None, "predict"), (None, -1, "begin_buffer"), (None, 0, "predict")],
)
def test_predict_prepared_execution_fold_uses_feature_stream(
    inline_budget_bytes: int | None, payload_delta: int | None, first_operation: str
) -> None:
    """Predict from a two-chunk testing stream through either transport."""

    def predict_linear_model(
        fitted_model: object, features: np.ndarray
    ) -> tuple[dict[str, _execution_codec._JsonValue], tuple[bytes, ...]]:
        """Evaluate the retained linear fit on the decoded testing rows."""
        assert isinstance(fitted_model, tuple)
        slope, intercept = fitted_model
        values = np.asarray(slope * features[:, 0] + intercept, dtype=np.float64)
        return {"floating_precision": "float64"}, (values.tobytes(),)

    fitted_models: dict[str, object] = {"fit": linear_regression([0.0, 1.0, 2.0], [1.0, 3.0, 5.0])}
    staged_buffers: dict[str, _execution_worker._StagedBuffer] = {}
    predict = partial(
        _execution_worker.predict_configured_execution_fold,
        floating_precision="float32",
        predict_model=predict_linear_model,
    )
    dispatch = partial(
        _execution_worker.dispatch_execution_operation,
        models={},
        fitted_models=fitted_models,
        staged_buffers=staged_buffers,
        fit=_fit_linear_fold,
        predict=predict,
    )

    feature_shape = (2, 16)
    inline_frame = _execution_codec.encode_execution_message(
        {"operation": "predict", "fit_handle": "fit", "feature_shape": list(feature_shape)},
        (bytes(128),),
        256,
        512,
    )
    max_payload_bytes = 512 if payload_delta is None else len(inline_frame) + payload_delta
    operations: list[object] = []

    async def exchange(request: bytes) -> bytes:
        """Process each request with the worker's actual message handler."""
        metadata, _ = _execution_codec.decode_execution_message(request, 256)
        operations.append(metadata["operation"])
        return _execution_worker.handle_execution_message(
            request, ExecutionTrustMode.PRIVATE, dispatch, max_header_bytes=256, max_payload_bytes=max_payload_bytes
        )

    chunks = (memoryview(np.full(8, value, dtype=np.float32)) for value in (4.0, 4.0, 1.0, 1.0))
    reply, buffers = asyncio.run(
        _execution_data.predict_prepared_execution_fold(
            exchange,
            "fit",
            feature_shape,
            chunks,
            floating_precision="float32",
            inline_budget_bytes=inline_budget_bytes,
            max_header_bytes=256,
            max_payload_bytes=max_payload_bytes,
        )
    )

    assert operations[0] == first_operation
    assert reply == {"floating_precision": "float64"}
    assert len(buffers) == 1
    np.testing.assert_array_equal(np.frombuffer(buffers[0], dtype=np.float64), [9.0, 3.0])
    assert fitted_models == {}
    assert staged_buffers == {}


@pytest.mark.parametrize("task_kind", [TaskKind.REGRESSION, TaskKind.CLASSIFICATION])
@pytest.mark.parametrize(
    ("inline_budget_bytes", "payload_delta", "first_operation"),
    [(191, None, "begin_buffer"), (216, None, "fit"), (None, -1, "begin_buffer"), (None, 0, "fit")],
)
def test_fit_prepared_execution_fold_uses_training_stream(
    task_kind: TaskKind, inline_budget_bytes: int | None, payload_delta: int | None, first_operation: str
) -> None:
    """Fit from prepared feature and target streams through either transport."""

    def fit_model(model: object, features: np.ndarray, targets: np.ndarray | tuple[str, ...]) -> object:
        """Fit a real linear regression or compute classification centroids."""
        assert model is task_kind
        if isinstance(targets, np.ndarray):
            fitted = linear_regression(features[:, 0], targets)
            return fitted.slope, fitted.intercept
        return {label: float(np.mean(features[np.asarray(targets) == label, 0])) for label in set(targets)}

    fitted_models: dict[str, object] = {}
    staged_buffers: dict[str, _execution_worker._StagedBuffer] = {}
    fit = partial(
        _execution_worker.fit_configured_execution_fold,
        task_kind=task_kind,
        floating_precision="float32",
        fit_model=fit_model,
    )
    dispatch = partial(
        _execution_worker.dispatch_execution_operation,
        models={"model": task_kind},
        fitted_models=fitted_models,
        staged_buffers=staged_buffers,
        fit=fit,
        predict=_predict_linear_fold,
    )

    feature_shape = (3, 16)
    labels = ("low", "low", "high")
    inline_metadata: dict[str, _execution_codec._JsonValue] = {
        "operation": "fit",
        "handle": "model",
        "feature_shape": list(feature_shape),
    }
    inline_buffers: tuple[bytes, ...] = (bytes(192),)
    if task_kind is TaskKind.REGRESSION:
        inline_buffers = (bytes(192), bytes(24))
    else:
        inline_metadata["targets"] = list(labels)
    inline_frame = _execution_codec.encode_execution_message(inline_metadata, inline_buffers, 256, 512)
    max_payload_bytes = 512 if payload_delta is None else len(inline_frame) + payload_delta
    operations: list[object] = []

    async def exchange(request: bytes) -> bytes:
        """Process each request with the worker's actual message handler."""
        metadata, _ = _execution_codec.decode_execution_message(request, 256)
        operations.append(metadata["operation"])
        return _execution_worker.handle_execution_message(
            request, ExecutionTrustMode.PRIVATE, dispatch, max_header_bytes=256, max_payload_bytes=max_payload_bytes
        )

    chunks = (memoryview(np.full(8, value, dtype=np.float32)) for value in (1.0, 1.0, 2.0, 2.0, 4.0, 4.0))
    targets = np.array([3.0, 5.0, 9.0], dtype=np.float64) if task_kind is TaskKind.REGRESSION else labels
    fit_handle = asyncio.run(
        _execution_data.fit_prepared_execution_fold(
            exchange,
            "model",
            feature_shape,
            chunks,
            targets,
            floating_precision="float32",
            max_chunk_bytes=8,
            inline_budget_bytes=inline_budget_bytes,
            max_header_bytes=256,
            max_payload_bytes=max_payload_bytes,
        )
    )

    assert operations[0] == first_operation
    assert fitted_models.keys() == {fit_handle}
    if task_kind is TaskKind.REGRESSION:
        assert fitted_models[fit_handle] == pytest.approx((2.0, 1.0))
    else:
        assert fitted_models[fit_handle] == {"low": 1.5, "high": 4.0}
    assert staged_buffers == {}


@pytest.mark.parametrize(
    ("fault_operation", "reported_fold"),
    [(None, None), ("fit", None), ("predict", FoldId("7"))],
)
def test_execute_prepared_fold_opens_testing_after_fit(
    fault_operation: str | None, reported_fold: FoldId | None
) -> None:
    """Keep fold execution ordered and preserve confirmed fault context."""
    cause = RuntimeError("Boundary diagnostic.")
    fault = ConfirmedBoundaryFaultError("boundary_crash", "invocation", cause, fold_id=reported_fold)

    def fit_linear_model(
        model: object, features: np.ndarray, targets: np.ndarray | tuple[str, ...]
    ) -> tuple[float, float]:
        """Fit a real linear model using the decoded training inputs."""
        assert model == "linear"
        assert isinstance(targets, np.ndarray)
        fitted = linear_regression(features[:, 0], targets)
        return fitted.slope, fitted.intercept

    def predict_linear_model(
        fitted_model: object, features: np.ndarray
    ) -> tuple[dict[str, _execution_codec._JsonValue], tuple[bytes, ...]]:
        """Evaluate the retained linear fit on the testing rows."""
        assert isinstance(fitted_model, tuple)
        slope, intercept = fitted_model
        values = np.asarray(slope * features[:, 0] + intercept, dtype=np.float64)
        return {"floating_precision": "float64"}, (values.tobytes(),)

    fitted_models: dict[str, object] = {}
    dispatch = partial(
        _execution_worker.dispatch_execution_operation,
        models={"model": "linear"},
        fitted_models=fitted_models,
        staged_buffers={},
        fit=partial(
            _execution_worker.fit_configured_execution_fold,
            task_kind=TaskKind.REGRESSION,
            floating_precision="float32",
            fit_model=fit_linear_model,
        ),
        predict=partial(
            _execution_worker.predict_configured_execution_fold,
            floating_precision="float32",
            predict_model=predict_linear_model,
        ),
    )

    async def exchange(request: bytes) -> bytes:
        """Supply the fault at the selected request, or dispatch normally."""
        metadata, _ = _execution_codec.decode_execution_message(request, 256)
        if metadata["operation"] == fault_operation:
            raise fault from cause
        return _execution_worker.handle_execution_message(
            request, ExecutionTrustMode.PRIVATE, dispatch, max_header_bytes=256, max_payload_bytes=512
        )

    event_loop_thread = get_ident()

    def open_train() -> tuple[tuple[int, ...], Iterator[memoryview]]:
        """Open the rows used to fit the regression."""
        assert get_ident() != event_loop_thread
        return (3, 1), iter((memoryview(np.array([0.0, 1.0, 2.0], dtype=np.float32)),))

    def open_test() -> tuple[tuple[int, ...], Iterator[memoryview]]:
        """Open the saved testing rows after the session retains a fit."""
        assert get_ident() != event_loop_thread
        assert len(fitted_models) == 1
        return (2, 1), iter((memoryview(np.array([4.0, 1.0], dtype=np.float32)),))

    fold = FoldRecord(
        fold_id=FoldId("1"),
        training_sample_ids=(SampleId("1"), SampleId("2"), SampleId("3")),
        testing_sample_ids=(SampleId("5"), SampleId("4")),
    )
    execution = _execution_data.execute_prepared_fold(
        exchange,
        "model",
        fold,
        (open_train, np.array([1.0, 3.0, 5.0], dtype=np.float64)),
        open_test,
        task_kind=TaskKind.REGRESSION,
        floating_precision="float32",
        max_chunk_bytes=16,
        max_header_bytes=256,
        max_payload_bytes=512,
    )
    if fault_operation is not None:
        with pytest.raises(ConfirmedBoundaryFaultError) as caught:
            asyncio.run(execution)
        assert caught.value is fault
        assert caught.value.error is cause
        assert caught.value.__cause__ is cause
        assert caught.value.fold_id == (reported_fold if reported_fold is not None else fold.fold_id)
        return

    predictions = asyncio.run(execution)

    assert isinstance(predictions, RegressionPredictions)
    assert predictions.sample_ids == fold.testing_sample_ids
    assert predictions.values == (9.0, 3.0)
    assert fitted_models == {}


@pytest.mark.parametrize("trust_mode", [ExecutionTrustMode.PRIVATE, ExecutionTrustMode.DECLARATIVE])
def test_invoke_execution_model_load_returns_session_handle(trust_mode: ExecutionTrustMode) -> None:
    """Load a private artifact or admit a declarative envelope through the worker."""
    models: dict[str, object] = {}
    dispatch = partial(
        _execution_worker.dispatch_execution_operation,
        models=models,
        fitted_models={},
        staged_buffers={},
        fit=_fit_linear_fold,
        predict=_predict_linear_fold,
    )

    async def exchange(request: bytes) -> bytes:
        """Process the framed request with the worker's actual message handler."""
        return _execution_worker.handle_execution_message(
            request, trust_mode, dispatch, max_header_bytes=256, max_payload_bytes=512
        )

    metadata: dict[str, _execution_codec._JsonValue] = {"family": "sklearn-like"}
    model = {"regression": "linear"}
    expected: object
    if trust_mode is ExecutionTrustMode.PRIVATE:
        metadata["extension"] = ".pkl"
        buffers = (memoryview(pickle.dumps(model)),)
        expected = model
    else:
        metadata["specification"] = {"regression": "linear"}
        buffers = (memoryview(b"parameters"),)
        expected = (ModelFamily.SKLEARN_LIKE, model, buffers)

    handle = asyncio.run(
        _execution_data.invoke_execution_model_load(
            exchange, metadata, buffers, max_header_bytes=256, max_payload_bytes=512
        )
    )

    assert models == {handle: expected}


@pytest.mark.parametrize("max_payload_bytes", [16, 512])
def test_invoke_trusted_worker_model_load_reads_managed_artifact(tmp_path: Path, max_payload_bytes: int) -> None:
    """Load an artifact from the managed location or reject it before sending."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    parent_id = ParentId("0123456789abcdef")
    model_id = ModelId("1")
    path = worker_trusted_model_path(layout, parent_id, model_id, ".pkl")
    path.parent.mkdir(parents=True)
    model = {"regression": "linear"}
    path.write_bytes(pickle.dumps(model))

    models: dict[str, object] = {}
    dispatch = partial(
        _execution_worker.dispatch_execution_operation,
        models=models,
        fitted_models={},
        staged_buffers={},
        fit=_fit_linear_fold,
        predict=_predict_linear_fold,
    )
    requests: list[bytes] = []

    async def exchange(request: bytes) -> bytes:
        """Process the framed request with the worker's actual message handler."""
        requests.append(request)
        return _execution_worker.handle_execution_message(
            request, ExecutionTrustMode.PRIVATE, dispatch, max_header_bytes=256, max_payload_bytes=max_payload_bytes
        )

    load_model = _execution_data.invoke_trusted_worker_model_load(
        exchange,
        layout,
        parent_id,
        model_id,
        ModelFamily.SKLEARN_LIKE,
        ".pkl",
        max_header_bytes=256,
        max_payload_bytes=max_payload_bytes,
    )
    if max_payload_bytes == 16:
        with pytest.raises(ValueError, match="artifact cannot fit"):
            asyncio.run(load_model)
        assert requests == []
        assert models == {}
    else:
        handle = asyncio.run(load_model)
        assert len(requests) == 1
        assert models == {handle: model}


def test_invoke_trusted_worker_model_load_streams_oversized_artifact_via_staged_buffers(tmp_path: Path) -> None:
    """Upload a model artifact exceeding max_payload_bytes in chunks and release staged storage."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    parent_id = ParentId("0123456789abcdef")
    model_id = ModelId("1")
    path = worker_trusted_model_path(layout, parent_id, model_id, ".pkl")
    path.parent.mkdir(parents=True)
    model = {"weights": list(range(200)), "tag": "multi-chunk-model"}
    payload_bytes = pickle.dumps(model)
    max_payload_bytes = 256
    assert len(payload_bytes) > max_payload_bytes
    path.write_bytes(payload_bytes)

    models: dict[str, object] = {}
    staged_buffers: dict[str, _execution_worker._StagedBuffer] = {}
    dispatch = partial(
        _execution_worker.dispatch_execution_operation,
        models=models,
        fitted_models={},
        staged_buffers=staged_buffers,
        fit=_fit_linear_fold,
        predict=_predict_linear_fold,
    )
    requests: list[bytes] = []

    async def exchange(request: bytes) -> bytes:
        """Process each bounded staged upload and model load request."""
        assert len(request) <= max_payload_bytes
        requests.append(request)
        return _execution_worker.handle_execution_message(
            request, ExecutionTrustMode.PRIVATE, dispatch, max_header_bytes=200, max_payload_bytes=max_payload_bytes
        )

    handle = asyncio.run(
        _execution_data.invoke_trusted_worker_model_load(
            exchange,
            layout,
            parent_id,
            model_id,
            ModelFamily.SKLEARN_LIKE,
            ".pkl",
            max_header_bytes=200,
            max_payload_bytes=max_payload_bytes,
        )
    )

    assert len(requests) > 3
    assert models == {handle: model}
    assert staged_buffers == {}


def test_execute_worker_fold_keeps_testing_targets_in_saved_order(tmp_path: Path) -> None:
    """Read synchronized files and return predictions with the host targets."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    records: dict[SampleId, SampleRecord] = {}
    for value, target in enumerate((1.0, 3.0, 5.0, 30.0, 40.0)):
        sample_id = SampleId(str(value + 1))
        source = f"sample_{sample_id}.npy"
        np.save(dataset / source, np.array([value], dtype=np.float32))
        records[sample_id] = SampleRecord(
            sample_id=sample_id,
            sample_label=str(sample_id),
            group="",
            train_mask=1,
            test_mask=1,
            target=target,
            sources=source,
        )

    def fit_linear_model(
        model: object, features: np.ndarray, targets: np.ndarray | tuple[str, ...]
    ) -> tuple[float, float]:
        """Fit a real linear model using the decoded training inputs."""
        assert model == "linear"
        assert isinstance(targets, np.ndarray)
        fitted = linear_regression(features[:, 0], targets)
        return fitted.slope, fitted.intercept

    def predict_linear_model(
        fitted_model: object, features: np.ndarray
    ) -> tuple[dict[str, _execution_codec._JsonValue], tuple[bytes, ...]]:
        """Evaluate the retained linear fit on the testing rows."""
        assert isinstance(fitted_model, tuple)
        slope, intercept = fitted_model
        values = np.asarray(slope * features[:, 0] + intercept, dtype=np.float64)
        return {"floating_precision": "float64"}, (values.tobytes(),)

    fitted_models: dict[str, object] = {}
    dispatch = partial(
        _execution_worker.dispatch_execution_operation,
        models={"model": "linear"},
        fitted_models=fitted_models,
        staged_buffers={},
        fit=partial(
            _execution_worker.fit_configured_execution_fold,
            task_kind=TaskKind.REGRESSION,
            floating_precision="float32",
            fit_model=fit_linear_model,
        ),
        predict=partial(
            _execution_worker.predict_configured_execution_fold,
            floating_precision="float32",
            predict_model=predict_linear_model,
        ),
    )

    async def exchange(request: bytes) -> bytes:
        """Process each request with the worker's actual message handler."""
        return _execution_worker.handle_execution_message(
            request, ExecutionTrustMode.PRIVATE, dispatch, max_header_bytes=256, max_payload_bytes=512
        )

    fold = FoldRecord(
        fold_id=FoldId("1"),
        training_sample_ids=(SampleId("1"), SampleId("2"), SampleId("3")),
        testing_sample_ids=(SampleId("5"), SampleId("4")),
    )
    predictions, targets = asyncio.run(
        _execution_data.execute_worker_fold(
            exchange,
            "model",
            layout,
            dataset_id,
            fold,
            records,
            task_kind=TaskKind.REGRESSION,
            floating_precision="float32",
            max_chunk_bytes=16,
            max_header_bytes=256,
            max_payload_bytes=512,
            shuffle=True,
            random_state=42,
        )
    )

    assert isinstance(predictions, RegressionPredictions)
    assert predictions.sample_ids == fold.testing_sample_ids
    assert predictions.values == (9.0, 7.0)
    np.testing.assert_array_equal(targets, [40.0, 30.0])
    assert fitted_models == {}
