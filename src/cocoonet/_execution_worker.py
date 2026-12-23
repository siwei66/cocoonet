"""Worker-side processing for framed execution messages."""

import pickle
from collections.abc import Callable, Mapping
from functools import partial
from io import BufferedIOBase, BytesIO
from math import prod
from os import dup, dup2
from traceback import format_exception
from types import MappingProxyType
from typing import Literal
from uuid import uuid4

import dill
import numpy as np
from numpy.typing import NDArray

from cocoonet._contracts.execution import ExecutionTrustMode, ModelFamily, TaskKind
from cocoonet._execution_codec import _JsonValue, decode_execution_message, encode_execution_message
from cocoonet._oci import _FRAME_HEADER_BYTES, _READY_PAYLOAD, oci_execution_ready_payload
from cocoonet._type_validation import validate_args

type _ExecutionMessageHandler = Callable[
    [ExecutionTrustMode, dict[str, object], tuple[memoryview, ...]],
    tuple[dict[str, _JsonValue], tuple[bytes | memoryview, ...]],
]
type _StagedBuffer = tuple[bytearray, int]
type _FitInvocation = Callable[
    [object, dict[str, object], tuple[memoryview, ...]],
    tuple[object, dict[str, _JsonValue], tuple[bytes | memoryview, ...]],
]
type _PredictInvocation = Callable[
    [object, dict[str, object], tuple[memoryview, ...]],
    tuple[dict[str, _JsonValue], tuple[bytes | memoryview, ...]],
]


def _encode_execution_error_reply(error: Exception, max_header_bytes: int, max_payload_bytes: int) -> bytes:
    """Encode a bounded data-only error reply when a session handler raises."""
    exception_type = type(error).__name__
    message = str(error) or exception_type
    traceback_text = "".join(format_exception(error))
    candidates: tuple[dict[str, _JsonValue], ...] = (
        {"error": {"exception_type": exception_type, "message": message, "traceback": traceback_text}},
        {"error": {"exception_type": exception_type, "message": message, "traceback": ""}},
        {"error": {"exception_type": exception_type, "message": exception_type, "traceback": ""}},
        {"error": {"exception_type": exception_type}},
    )
    for payload in candidates:
        try:
            return encode_execution_message(payload, (), max_header_bytes, max_payload_bytes)
        except ValueError:
            continue
    return encode_execution_message({"error": {"exception_type": "Exception"}}, (), max_header_bytes, max_payload_bytes)


def handle_execution_message(
    request: bytes,
    trust_mode: ExecutionTrustMode,
    handler: _ExecutionMessageHandler,
    *,
    max_header_bytes: int,
    max_payload_bytes: int,
) -> bytes:
    """Decode, handle, and encode one message inside the execution boundary.

    Parameters
    ----------
    request : bytes
        One complete request payload from the bounded transport.
    trust_mode : ExecutionTrustMode
        Admission mode supplied by the worker's own configuration.
    handler : callable
        Worker-supplied operation dispatcher. It receives the trust mode,
        decoded metadata, and ordered buffers. It returns reply metadata
        and buffers.
    max_header_bytes : int
        Positive limit on each request or reply JSON header.
    max_payload_bytes : int
        Positive limit on each complete request or reply payload.

    Returns
    -------
    bytes
        Reply encoded as JSON metadata and binary buffers.

    Raises
    ------
    ValueError
        If a size limit, message, reserved trust_mode field, or reserved
        reply error key is invalid.

    Notes
    -----
    Protocol and trust-mode violations propagate to the session driver.
    Exceptions raised inside the operation handler are encoded as bounded
    data-only error replies so the session can remain alive for later folds.

    Node usage scope: Worker - Dispatches one message inside the execution boundary.
    """
    if not 1 <= len(request) <= max_payload_bytes:
        raise ValueError("Execution request length is outside max_payload_bytes.")
    metadata, buffers = decode_execution_message(request, max_header_bytes)
    if "trust_mode" in metadata:
        raise ValueError("Execution request metadata cannot supply the worker-owned trust_mode.")
    try:
        reply_metadata, reply_buffers = handler(trust_mode, metadata, buffers)
    except Exception as error:
        return _encode_execution_error_reply(error, max_header_bytes, max_payload_bytes)
    if "error" in reply_metadata:
        raise ValueError("Execution reply metadata must not set reserved key 'error'.")
    return encode_execution_message(reply_metadata, reply_buffers, max_header_bytes, max_payload_bytes)


def serve_execution_session(
    reader: BufferedIOBase,
    writer: BufferedIOBase,
    trust_mode: ExecutionTrustMode,
    handler: _ExecutionMessageHandler,
    *,
    max_header_bytes: int,
    max_payload_bytes: int,
    announce_trust_mode: bool = False,
) -> None:
    """Serve sequential execution requests on the isolated process's binary channel.

    Parameters
    ----------
    reader : BufferedIOBase
        Blocking buffered binary request stream.
    writer : BufferedIOBase
        Blocking buffered binary reply stream reserved for the protocol.
    trust_mode : ExecutionTrustMode
        Admission mode from the isolated worker's configuration.
    handler : callable
        Worker operation dispatcher passed to each message exchange.
    max_header_bytes : int
        Positive limit on each request or reply JSON header.
    max_payload_bytes : int
        Positive frame payload limit representable in the OCI frame header.
    announce_trust_mode : bool, default=False
        Include the configured admission mode in the readiness marker.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If a configured limit or request is invalid.
    EOFError
        If the input ends partway through a frame.
    OSError
        If the underlying stream reports an I/O failure.

    Notes
    -----
    Call after startup checks. The readiness frame has its own size
    and is sent before reading requests. A clean EOF between frames ends
    the session. The caller owns both streams and any diagnostics channel.
    Operation handler ``Exception`` instances are encoded as bounded
    data-only error replies by ``handle_execution_message`` so the session
    remains alive for later requests, while framing, protocol, and
    trust-mode errors propagate to the caller.

    Node usage scope: Worker - Serves requests inside the isolated process.
    """
    if max_header_bytes < 1:
        raise ValueError("max_header_bytes must be positive.")
    if not 1 <= max_payload_bytes < 1 << (8 * _FRAME_HEADER_BYTES):
        raise ValueError("max_payload_bytes must fit in the OCI frame header.")

    ready_payload = oci_execution_ready_payload(trust_mode) if announce_trust_mode else _READY_PAYLOAD
    writer.write(len(ready_payload).to_bytes(_FRAME_HEADER_BYTES, "big"))
    writer.write(ready_payload)
    writer.flush()

    # Bound each frame before reading its body and finish the reply before accepting another request.
    while header := reader.read(_FRAME_HEADER_BYTES):
        if len(header) != _FRAME_HEADER_BYTES:
            raise EOFError("Incomplete OCI request frame header.")
        size = int.from_bytes(header, "big")
        if not 1 <= size <= max_payload_bytes:
            raise ValueError("OCI request frame length is outside max_payload_bytes.")
        request = reader.read(size)
        if len(request) != size:
            raise EOFError("Incomplete OCI request frame payload.")
        reply = handle_execution_message(
            request, trust_mode, handler, max_header_bytes=max_header_bytes, max_payload_bytes=max_payload_bytes
        )
        writer.write(len(reply).to_bytes(_FRAME_HEADER_BYTES, "big"))
        writer.write(reply)
        writer.flush()


def serve_execution_stdio(
    trust_mode: ExecutionTrustMode,
    handler: _ExecutionMessageHandler,
    *,
    max_header_bytes: int,
    max_payload_bytes: int,
    announce_trust_mode: bool = False,
) -> None:
    """Serve the isolated worker session over its process standard streams.

    Parameters
    ----------
    trust_mode : ExecutionTrustMode
        Admission mode from trusted worker configuration.
    handler : callable
        Operation dispatcher supplied by the isolated worker.
    max_header_bytes : int
        Positive limit on each request or reply JSON header.
    max_payload_bytes : int
        Positive frame payload limit representable in the OCI frame header.
    announce_trust_mode : bool, default=False
        Include the configured admission mode in the readiness marker.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If a configured limit or request is invalid.
    EOFError
        If input ends partway through a frame.
    OSError
        If a standard descriptor or stream operation fails.

    Notes
    -----
    Call once from the dedicated process, after startup checks and before
    anything writes to standard output. This function redirects descriptor
    1 to standard error for the rest of the process lifetime. The session
    writes its frames through a private duplicate of the original descriptor.

    Node usage scope: Worker - Connects the isolated session to the OCI attachment.
    """
    # Preserve the protocol stream before routing Python and native stdout through stderr.
    with open(dup(1), "wb") as writer, open(0, "rb", closefd=False) as reader:
        dup2(2, 1)
        serve_execution_session(
            reader,
            writer,
            trust_mode,
            handler,
            max_header_bytes=max_header_bytes,
            max_payload_bytes=max_payload_bytes,
            announce_trust_mode=announce_trust_mode,
        )


def validate_executable_model_format(
    trust_mode: ExecutionTrustMode,
    family: ModelFamily,
    extension: str,
) -> None:
    """Check executable model admission before selecting a deserializer.

    Parameters
    ----------
    trust_mode : ExecutionTrustMode
        Admission mode from the isolated worker's configuration.
    family : ModelFamily
        Declared model construction family.
    extension : str
        Exact lowercase artifact extension, including the leading dot.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If executable artifacts are disallowed or the family and extension
        are incompatible.

    Notes
    -----
    Families without a declared executable format are rejected. The caller
    selects the deserializer for the admitted extension inside the boundary.

    Node usage scope: Worker - Checks format admission before executable model loading.
    """
    if trust_mode is not ExecutionTrustMode.PRIVATE:
        raise ValueError("Executable model artifacts require private worker trust mode.")
    allowed_extensions: dict[ModelFamily, tuple[str, ...]] = {
        ModelFamily.PYTORCH: (".pt",),
        ModelFamily.SKLEARN: (".joblib",),
        ModelFamily.SKLEARN_LIKE: (".joblib", ".pkl", ".dill"),
    }
    if extension not in allowed_extensions.get(family, ()):
        raise ValueError(f"Executable model extension {extension!r} is unsupported for family {family.value!r}.")


def load_executable_model_in_boundary(
    trust_mode: ExecutionTrustMode,
    family: ModelFamily,
    extension: str,
    payload: memoryview,
    loaders: Mapping[str, Callable[[memoryview], object]],
) -> object:
    """Deserialize one admitted executable model artifact inside the boundary.

    Parameters
    ----------
    trust_mode : ExecutionTrustMode
        Admission mode from the isolated worker's configuration.
    family : ModelFamily
        Declared model construction family.
    extension : str
        Exact lowercase artifact extension, including the leading dot.
    payload : memoryview
        Binary buffer holding the complete artifact.
    loaders : mapping of str to callable
        Worker-owned deserializers keyed by their exact extensions.

    Returns
    -------
    object
        Deserialized artifact for the isolated process to retain.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If policy rejects the artifact or the exact loader is unavailable.

    Notes
    -----
    Call only inside the enforced execution boundary. Exceptions from the
    selected loader propagate to the caller.

    Node usage scope: Worker - Loads an admitted artifact in the isolated process.
    """
    validate_executable_model_format(trust_mode, family, extension)
    loader = loaders.get(extension)
    if loader is None:
        raise ValueError(f"No executable model loader is configured for {extension!r}.")
    return loader(payload)


def load_private_pytorch_artifact(payload: memoryview) -> object:
    """Load an admitted private PyTorch artifact from the boundary buffer.

    Parameters
    ----------
    payload : memoryview
        Complete checkpoint bytes from a private worker request.

    Returns
    -------
    object
        The deserialized checkpoint, with tensor storage mapped to CPU.

    Raises
    ------
    TypeError
        If payload has an incorrect runtime type.

    Notes
    -----
    Register this adapter for .pt inside the enforced boundary. The
    executable loader must check private trust and artifact format before
    calling it. Full checkpoint loading supports trusted Python objects.
    PyTorch loading errors propagate to the caller.

    Node usage scope: Worker - Reads a private PyTorch checkpoint inside the boundary.
    """
    import torch

    with BytesIO(payload) as stream:
        return torch.load(stream, map_location="cpu", weights_only=False)


def load_private_joblib_artifact(payload: memoryview) -> object:
    """Load an admitted private Joblib artifact from the boundary buffer.

    Parameters
    ----------
    payload : memoryview
        Complete artifact bytes from a private worker request.

    Returns
    -------
    object
        The deserialized artifact for the isolated process to retain.

    Raises
    ------
    TypeError
        If payload has an incorrect runtime type.

    Notes
    -----
    The executable loader must check private trust and artifact format
    before calling this adapter inside the enforced boundary. Joblib
    loading errors propagate to the caller.

    Node usage scope: Worker - Reads a private Joblib artifact inside the boundary.
    """
    import joblib

    with BytesIO(payload) as stream:
        return joblib.load(stream)


# Keep the provisioned deserializers fixed and route access through private format admission.
_PRIVATE_MODEL_LOADERS: Mapping[str, Callable[[memoryview], object]] = MappingProxyType(
    {
        ".pt": load_private_pytorch_artifact,
        ".joblib": load_private_joblib_artifact,
        ".pkl": pickle.loads,
        ".dill": dill.loads,
    }
)


def admit_declarative_model_envelope(
    metadata: dict[str, object],
    buffers: tuple[memoryview, ...],
) -> tuple[ModelFamily, dict[str, object], tuple[memoryview, ...]]:
    """Admit a data-only model envelope for a later reconstructor.

    Parameters
    ----------
    metadata : dict of str to object
        Operation-specific JSON metadata from the execution codec. It must
        contain a family name and a specification object.
    buffers : tuple of memoryview
        Ordered data buffers from the same decoded message.

    Returns
    -------
    tuple
        The resolved model family, opaque specification, and ordered
        buffers for the reconstructor.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the envelope has unexpected fields, an unknown family, or an
        invalid family or specification shape.

    Notes
    -----
    The execution codec supplies JSON-only metadata. This function checks
    the envelope shape and passes its data through unchanged. The
    reconstructor validates family-specific contents and interprets buffers.

    Node usage scope: Worker - Admits declarative model data inside the boundary.
    """
    if metadata.keys() != {"family", "specification"}:
        raise ValueError("Declarative model envelope requires only family and specification fields.")
    family_name = metadata["family"]
    specification = metadata["specification"]
    if not isinstance(family_name, str) or not isinstance(specification, dict):
        raise ValueError("Declarative model envelope requires a family string and a specification object.")
    return ModelFamily(family_name), specification, buffers


def load_model_in_boundary(
    trust_mode: ExecutionTrustMode,
    metadata: dict[str, object],
    buffers: tuple[memoryview, ...],
    models: dict[str, object],
    staged_buffers: dict[str, _StagedBuffer] | None = None,
) -> str:
    """Load or admit one model and retain it under a session handle.

    Parameters
    ----------
    trust_mode : ExecutionTrustMode
        Admission mode from the isolated worker's configuration.
    metadata : dict of str to object
        Operation-specific JSON metadata from the execution codec. An
        executable request provides family and extension. A declarative
        request provides family and specification. Either form may reference
        completed staged buffers via ``buffer_handles``.
    buffers : tuple of memoryview
        Ordered buffers from the decoded message. Executable requests
        must resolve to exactly one artifact buffer.
    models : dict of str to object
        Model table owned by the isolated session. A successful load adds
        one entry to this table.
    staged_buffers : dict of str to _StagedBuffer or None, optional
        Session-owned staged buffer table used when ``buffer_handles`` is supplied.

    Returns
    -------
    str
        Opaque handle for the admitted model or declarative envelope.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the request shape, staged buffer reference, or admission policy
        rejects the artifact.

    Notes
    -----
    Call inside the enforced execution boundary. Executable loading
    requires private trust. Both trust modes can retain declarative data
    for later reconstruction. Any consumed staged buffers are released
    unconditionally once loading finishes or fails.

    Node usage scope: Worker - Retains admitted models inside the isolated session.
    """
    consumed: tuple[str, ...] = ()
    if "buffer_handles" in metadata:
        if staged_buffers is None:
            raise ValueError("Staged model load requires a session staged_buffers table.")
        load_metadata, resolved_buffers, consumed = _resolve_invocation_buffers(metadata, buffers, staged_buffers)
    else:
        load_metadata, resolved_buffers = metadata, buffers

    # Release staged model artifact storage unconditionally once deserialization finishes or fails.
    try:
        # Keep executable artifacts on the path that enforces private admission.
        if "extension" in load_metadata:
            if load_metadata.keys() != {"family", "extension"} or len(resolved_buffers) != 1:
                raise ValueError("Executable model load requires only family, extension, and one artifact buffer.")
            family_name = load_metadata["family"]
            extension = load_metadata["extension"]
            if not isinstance(family_name, str) or not isinstance(extension, str):
                raise ValueError("Executable model load requires a family string and an extension string.")
            model = load_executable_model_in_boundary(
                trust_mode, ModelFamily(family_name), extension, resolved_buffers[0], _PRIVATE_MODEL_LOADERS
            )
        else:
            model = admit_declarative_model_envelope(load_metadata, resolved_buffers)
    finally:
        if staged_buffers is not None:
            for buffer_handle in consumed:
                staged_buffers.pop(buffer_handle, None)

    handle = uuid4().hex
    models[handle] = model
    return handle


def begin_staged_buffer(
    metadata: dict[str, object],
    buffers: tuple[memoryview, ...],
    staged_buffers: dict[str, _StagedBuffer],
) -> tuple[str, int]:
    """Allocate one contiguous writable buffer for chunked array upload.

    Parameters
    ----------
    metadata : dict of str to object
        Operation metadata containing positive integer ``total_bytes``.
    buffers : tuple of memoryview
        Optional initial chunk (at most one buffer) written at offset 0.
    staged_buffers : dict of str to _StagedBuffer
        Session-owned table retaining active staged buffers by handle.

    Returns
    -------
    tuple of str and int
        Assigned buffer handle and byte count already written.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If metadata fields, ``total_bytes``, or the optional initial chunk
        are invalid or exceed ``total_bytes``.

    Notes
    -----
    Pre-allocating one ``bytearray`` avoids intermediate concatenation copies
    and lets downstream adapters view the completed buffer without copying.

    Node usage scope: Worker - Allocates one staged input buffer inside the boundary.
    """
    if metadata.keys() != {"total_bytes"}:
        raise ValueError("begin_buffer requires only the total_bytes field.")
    total_bytes = metadata["total_bytes"]
    if isinstance(total_bytes, bool) or not isinstance(total_bytes, int) or total_bytes < 1:
        raise ValueError("total_bytes must be a positive integer.")
    if len(buffers) > 1:
        raise ValueError("begin_buffer accepts at most one initial chunk buffer.")

    # Allocate once so subsequent chunk appends write directly into final contiguous storage.
    storage = bytearray(total_bytes)
    received = 0
    if buffers:
        initial = buffers[0]
        received = len(initial)
        if received > total_bytes:
            raise ValueError("Initial staged buffer chunk exceeds total_bytes.")
        storage[:received] = initial

    handle = uuid4().hex
    staged_buffers[handle] = (storage, received)
    return handle, received


def append_staged_buffer_chunk(
    metadata: dict[str, object],
    buffers: tuple[memoryview, ...],
    staged_buffers: dict[str, _StagedBuffer],
) -> int:
    """Write the next sequential chunk into an active staged buffer.

    Parameters
    ----------
    metadata : dict of str to object
        Operation metadata containing ``buffer_handle`` and sequential ``offset``.
    buffers : tuple of memoryview
        Single nonempty byte chunk to write at ``offset``.
    staged_buffers : dict of str to _StagedBuffer
        Session-owned table retaining active staged buffers by handle.

    Returns
    -------
    int
        Updated cumulative byte count written into the staged buffer.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If metadata, handle, offset, or chunk bounds are invalid.

    Notes
    -----
    Chunks must arrive sequentially with no gaps or overlap so every byte of
    the pre-allocated buffer is initialized before model invocation.

    Node usage scope: Worker - Appends one streamed chunk inside the boundary.
    """
    if metadata.keys() != {"buffer_handle", "offset"} or len(buffers) != 1:
        raise ValueError("append_buffer_chunk requires buffer_handle, offset, and one chunk buffer.")
    handle = metadata["buffer_handle"]
    offset = metadata["offset"]
    if not isinstance(handle, str) or isinstance(offset, bool) or not isinstance(offset, int):
        raise ValueError("append_buffer_chunk requires a string buffer_handle and integer offset.")

    entry = staged_buffers.get(handle)
    if entry is None:
        raise ValueError(f"Unknown staged buffer handle {handle!r}.")
    storage, received = entry
    if offset != received:
        raise ValueError(f"Staged buffer offset {offset} does not match expected offset {received}.")

    chunk = buffers[0]
    end = received + len(chunk)
    if not chunk or end > len(storage):
        raise ValueError("Staged buffer chunk must be nonempty and fit within total_bytes.")
    storage[received:end] = chunk
    staged_buffers[handle] = (storage, end)
    return end


def _resolve_invocation_buffers(
    fold: dict[str, object],
    buffers: tuple[memoryview, ...],
    staged_buffers: dict[str, _StagedBuffer],
) -> tuple[dict[str, object], tuple[memoryview, ...], tuple[str, ...]]:
    """Resolve inline fast-path buffers or completed staged buffer handles for an invocation."""
    arguments = fold.copy()
    if "buffer_handles" not in arguments:
        return arguments, buffers, ()

    raw_handles = arguments.pop("buffer_handles")
    if buffers or not isinstance(raw_handles, list) or not raw_handles:
        raise ValueError("Staged invocation requires nonempty buffer_handles and no inline buffers.")

    resolved: list[memoryview] = []
    consumed: list[str] = []
    seen: set[str] = set()
    for item in raw_handles:
        if not isinstance(item, str) or item in seen:
            raise ValueError("buffer_handles must contain unique staged buffer handle strings.")
        entry = staged_buffers.get(item)
        if entry is None:
            raise ValueError(f"Unknown staged buffer handle {item!r}.")
        storage, received = entry
        if received != len(storage):
            raise ValueError(f"Staged buffer {item!r} is incomplete ({received} of {len(storage)} bytes).")
        seen.add(item)
        consumed.append(item)
        resolved.append(memoryview(storage))
    return arguments, tuple(resolved), tuple(consumed)


def fit_model_in_boundary(
    handle: str,
    fold: dict[str, object],
    buffers: tuple[memoryview, ...],
    models: dict[str, object],
    fitted_models: dict[str, object],
    staged_buffers: dict[str, _StagedBuffer],
    fit: _FitInvocation,
) -> tuple[str, dict[str, _JsonValue], tuple[bytes | memoryview, ...]]:
    """Fit one fold on a retained model and release consumed training buffers.

    Parameters
    ----------
    handle : str
        Opaque model handle returned by a successful session load.
    fold : dict of str to object
        Operation-specific fold metadata, optionally containing ``buffer_handles``.
    buffers : tuple of memoryview
        Inline training buffers when using the single-frame fast path.
    models : dict of str to object
        Pristine model table owned by the isolated session.
    fitted_models : dict of str to object
        Session table retaining fitted fold models until prediction completes.
    staged_buffers : dict of str to _StagedBuffer
        Session table holding completed staged buffers.
    fit : callable
        Worker-supplied fold fit adapter receiving only training inputs.

    Returns
    -------
    tuple
        Assigned fitted-model handle, reply metadata, and reply buffers.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the model handle or staged buffer references are invalid or incomplete.

    Notes
    -----
    Consumed staged training buffers are released immediately in a ``finally``
    block so training memory is freed before prediction inputs arrive.

    Node usage scope: Worker - Fits one fold inside the isolated session.
    """
    if handle not in models:
        raise ValueError(f"Unknown execution model handle {handle!r}.")
    fold_args, input_buffers, consumed = _resolve_invocation_buffers(fold, buffers, staged_buffers)
    # Release staged training storage unconditionally once fit finishes or fails.
    try:
        fitted_model, reply_metadata, reply_buffers = fit(models[handle], fold_args, input_buffers)
    finally:
        for buffer_handle in consumed:
            staged_buffers.pop(buffer_handle, None)

    fit_handle = uuid4().hex
    fitted_models[fit_handle] = fitted_model
    return fit_handle, reply_metadata, reply_buffers


def predict_model_in_boundary(
    fit_handle: str,
    fold: dict[str, object],
    buffers: tuple[memoryview, ...],
    fitted_models: dict[str, object],
    staged_buffers: dict[str, _StagedBuffer],
    predict: _PredictInvocation,
) -> tuple[dict[str, _JsonValue], tuple[bytes | memoryview, ...]]:
    """Predict one fold with a retained fitted model and release fold resources.

    Parameters
    ----------
    fit_handle : str
        Opaque fitted-model handle returned by ``fit_model_in_boundary``.
    fold : dict of str to object
        Operation-specific fold metadata, optionally containing ``buffer_handles``.
    buffers : tuple of memoryview
        Inline testing buffers when using the single-frame fast path.
    fitted_models : dict of str to object
        Session table retaining fitted fold models until prediction completes.
    staged_buffers : dict of str to _StagedBuffer
        Session table holding completed staged buffers.
    predict : callable
        Worker-supplied fold prediction adapter receiving only testing inputs.

    Returns
    -------
    tuple
        Prediction metadata and buffers for the execution codec.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the fitted-model handle or staged buffer references are invalid or incomplete.

    Notes
    -----
    Both the fitted fold handle and any consumed staged testing buffers are
    released in a ``finally`` block, leaving only the pristine model handle.

    Node usage scope: Worker - Predicts one fold inside the isolated session.
    """
    if fit_handle not in fitted_models:
        raise ValueError(f"Unknown fitted execution model handle {fit_handle!r}.")
    fold_args, input_buffers, consumed = _resolve_invocation_buffers(fold, buffers, staged_buffers)
    # Release both the fold's fitted model and staged testing storage after prediction.
    try:
        return predict(fitted_models[fit_handle], fold_args, input_buffers)
    finally:
        fitted_models.pop(fit_handle, None)
        for buffer_handle in consumed:
            staged_buffers.pop(buffer_handle, None)


def dispatch_execution_operation(
    trust_mode: ExecutionTrustMode,
    metadata: dict[str, object],
    buffers: tuple[memoryview, ...],
    *,
    models: dict[str, object],
    fitted_models: dict[str, object],
    staged_buffers: dict[str, _StagedBuffer],
    fit: _FitInvocation,
    predict: _PredictInvocation,
) -> tuple[dict[str, _JsonValue], tuple[bytes | memoryview, ...]]:
    """Route one decoded request to a worker session operation.

    Parameters
    ----------
    trust_mode : ExecutionTrustMode
        Admission mode from the isolated worker's configuration.
    metadata : dict of str to object
        Decoded request metadata containing an operation name and operation
        fields.
    buffers : tuple of memoryview
        Ordered buffers from the decoded request.
    models : dict of str to object
        Pristine model table owned by the isolated session.
    fitted_models : dict of str to object
        Fitted fold-model table owned by the isolated session.
    staged_buffers : dict of str to _StagedBuffer
        Staged upload-buffer table owned by the isolated session.
    fit : callable
        Worker-supplied adapter that fits one fold on training inputs.
    predict : callable
        Worker-supplied adapter that predicts one fold on testing inputs.

    Returns
    -------
    tuple
        Reply metadata and buffers for the execution codec.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the operation is unsupported or required request data is invalid.

    Notes
    -----
    Bind the session tables and fold adapters before passing this function to
    the message handler. Operation errors propagate to the session driver.

    Node usage scope: Worker - Dispatches load, staging, fit, and predict requests inside the isolated session.
    """
    arguments = metadata.copy()
    operation = arguments.pop("operation", None)
    if operation == "load_model":
        handle = load_model_in_boundary(trust_mode, arguments, buffers, models, staged_buffers=staged_buffers)
        return {"handle": handle}, ()
    if operation == "begin_buffer":
        buffer_handle, received = begin_staged_buffer(arguments, buffers, staged_buffers)
        return {"buffer_handle": buffer_handle, "received_bytes": received}, ()
    if operation == "append_buffer_chunk":
        received = append_staged_buffer_chunk(arguments, buffers, staged_buffers)
        return {"received_bytes": received}, ()
    if operation == "fit":
        requested_handle = arguments.pop("handle", None)
        if not isinstance(requested_handle, str):
            raise ValueError("Fit requires a model handle string.")
        fit_handle, reply_metadata, reply_buffers = fit_model_in_boundary(
            requested_handle, arguments, buffers, models, fitted_models, staged_buffers, fit
        )
        if "fit_handle" in reply_metadata:
            raise ValueError("Fit reply metadata must not set reserved key 'fit_handle'.")
        return {"fit_handle": fit_handle, **reply_metadata}, reply_buffers
    if operation == "predict":
        requested_handle = arguments.pop("fit_handle", None)
        if not isinstance(requested_handle, str):
            raise ValueError("Predict requires a fit_handle string.")
        return predict_model_in_boundary(requested_handle, arguments, buffers, fitted_models, staged_buffers, predict)
    raise ValueError(f"Unsupported execution operation {operation!r}.")


def run_execution_worker(
    trust_mode: ExecutionTrustMode,
    fit: _FitInvocation,
    predict: _PredictInvocation,
    *,
    max_header_bytes: int,
    max_payload_bytes: int,
    announce_trust_mode: bool = False,
) -> None:
    """Run one isolated worker session with its own session tables.

    Parameters
    ----------
    trust_mode : ExecutionTrustMode
        Admission mode from trusted worker configuration.
    fit : callable
        Worker-supplied adapter that fits one fold on training inputs.
    predict : callable
        Worker-supplied adapter that predicts one fold on testing inputs.
    max_header_bytes : int
        Positive limit on each request or reply JSON header.
    max_payload_bytes : int
        Positive frame payload limit representable in the OCI frame header.
    announce_trust_mode : bool, default=False
        Include the configured admission mode in the readiness marker.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If a configured limit or request is invalid.
    EOFError
        If input ends partway through a frame.
    OSError
        If a standard descriptor or stream operation fails.

    Notes
    -----
    Call once from the dedicated process, after startup checks and before
    anything writes to standard output. The model, fitted-model, and staged-
    buffer tables belong to this session and remain local to the isolated
    process. Session errors propagate to the process entry point.

    Node usage scope: Worker - Owns session tables and serves the isolated stdio session.
    """
    models: dict[str, object] = {}
    fitted_models: dict[str, object] = {}
    staged_buffers: dict[str, _StagedBuffer] = {}
    handler = partial(
        dispatch_execution_operation,
        models=models,
        fitted_models=fitted_models,
        staged_buffers=staged_buffers,
        fit=fit,
        predict=predict,
    )
    serve_execution_stdio(
        trust_mode,
        handler,
        max_header_bytes=max_header_bytes,
        max_payload_bytes=max_payload_bytes,
        announce_trust_mode=announce_trust_mode,
    )


@validate_args
def decode_execution_feature_array(
    buffer: memoryview,
    shape: tuple[int, ...],
    floating_precision: Literal["float16", "float32", "float64"],
) -> NDArray[np.floating]:
    """View one received execution feature buffer as a NumPy array.

    Parameters
    ----------
    buffer : memoryview
        C-contiguous data from an inline or completed staged buffer.
    shape : tuple of int
        Population shape, including the leading sample dimension.
    floating_precision : {"float16", "float32", "float64"}
        Floating-point precision used by the sender.

    Returns
    -------
    numpy.ndarray
        C-order array sharing the received storage.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the shape is empty, a dimension is negative, or the buffer
        does not match the shape and precision.

    Notes
    -----
    Treat the returned view as read-only. The sender and receiver use
    the same native byte order, as with a host and its local container.

    Node usage scope: Worker - Reconstructs feature arrays inside the execution boundary.
    """
    if not shape or any(dimension < 0 for dimension in shape):
        raise ValueError("Execution features require a shape with nonnegative dimensions.")
    dtype = np.dtype(floating_precision)
    if not buffer.c_contiguous or buffer.nbytes != prod(shape) * dtype.itemsize:
        raise ValueError("Execution feature buffer must be C-contiguous and match its shape and precision.")
    return np.frombuffer(buffer.toreadonly(), dtype=dtype).reshape(shape)


@validate_args
def decode_execution_training_targets(
    task_kind: TaskKind,
    targets: memoryview | list[str],
    sample_count: int,
) -> NDArray[np.floating] | tuple[str, ...]:
    """Decode the training targets for one isolated fold fit.

    Parameters
    ----------
    task_kind : TaskKind
        Registered task kind supplied by the worker.
    targets : memoryview or list of str
        Regression target bytes or classification labels from JSON metadata.
    sample_count : int
        Positive number of rows in the decoded training feature array.

    Returns
    -------
    numpy.ndarray or tuple of str
        Read-only float64 regression values or classification labels in
        training row order.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the target representation or count does not match the fold.

    Notes
    -----
    Supply the sample count from the feature array so target validation
    uses the same row count as the fit adapter.

    Node usage scope: Worker - Aligns training targets with features inside the execution boundary.
    """
    if sample_count < 1:
        raise ValueError("An execution fit requires a positive sample count.")
    if task_kind is TaskKind.REGRESSION:
        if not isinstance(targets, memoryview):
            raise ValueError("Regression targets require a float64 buffer.")
        return decode_execution_feature_array(targets, (sample_count,), "float64")
    if not isinstance(targets, list) or len(targets) != sample_count:
        raise ValueError("Classification targets require one string label per training sample.")
    return tuple(targets)


def decode_execution_fit_inputs(
    fold: dict[str, object],
    buffers: tuple[memoryview, ...],
    *,
    task_kind: TaskKind,
    floating_precision: Literal["float16", "float32", "float64"],
) -> tuple[NDArray[np.floating], NDArray[np.floating] | tuple[str, ...]]:
    """Reconstruct the training features and targets for one isolated fold.

    Parameters
    ----------
    fold : dict
        Decoded fit metadata. The feature_shape field is a JSON array
        of dimensions. Classification supplies a targets label array.
    buffers : tuple of memoryview
        Resolved training feature buffer followed by a regression target
        buffer when the task is regression.
    task_kind : TaskKind
        Registered task kind supplied by the worker.
    floating_precision : {"float16", "float32", "float64"}
        Configured floating-point precision of the feature population.

    Returns
    -------
    tuple
        Feature array and aligned regression values or classification labels.

    Raises
    ------
    TypeError
        If an argument or decoded element has an incorrect runtime type.
    ValueError
        If the fit metadata or buffers do not describe aligned training data.

    Notes
    -----
    Call after inline or staged buffers have been resolved. Both arrays
    share their received storage. Training inputs stay inside the boundary.

    Node usage scope: Worker - Prepares resolved training inputs for the isolated fit adapter.
    """
    shape = fold.get("feature_shape")
    if not isinstance(shape, list):
        raise ValueError("Fit feature_shape must be a JSON array.")

    # Regression targets travel in a second buffer. Classification targets
    # travel as labels in the metadata.
    targets: memoryview | list[str]
    if task_kind is TaskKind.REGRESSION:
        if len(buffers) != 2 or "targets" in fold:
            raise ValueError("Regression fit requires feature and target buffers.")
        targets = buffers[1]
    else:
        labels = fold.get("targets")
        if len(buffers) != 1 or not isinstance(labels, list):
            raise ValueError("Classification fit requires one feature buffer and a target label array.")
        targets = labels

    features = decode_execution_feature_array(buffers[0], tuple(shape), floating_precision)
    return features, decode_execution_training_targets(task_kind, targets, features.shape[0])


def decode_execution_predict_inputs(
    fold: dict[str, object],
    buffers: tuple[memoryview, ...],
    *,
    floating_precision: Literal["float16", "float32", "float64"],
) -> NDArray[np.floating]:
    """Reconstruct testing features for one isolated fold prediction.

    Parameters
    ----------
    fold : dict
        Decoded prediction metadata with a feature_shape JSON array
        describing the testing population.
    buffers : tuple of memoryview
        Exactly one resolved testing feature buffer.
    floating_precision : {"float16", "float32", "float64"}
        Configured floating-point precision of the feature population.

    Returns
    -------
    numpy.ndarray
        Read-only testing features in their received row order.

    Raises
    ------
    TypeError
        If an argument or decoded element has an incorrect runtime type.
    ValueError
        If feature_shape is invalid, the buffer does not match the features,
        or the prediction inputs include target data.

    Notes
    -----
    Call after inline or staged buffers have been resolved. Testing targets
    remain with the host for evaluation.

    Node usage scope: Worker - Prepares resolved testing features for the isolated prediction adapter.
    """
    shape = fold.get("feature_shape")
    if not isinstance(shape, list):
        raise ValueError("Prediction feature_shape must be a JSON array.")
    if len(buffers) != 1 or "targets" in fold:
        raise ValueError("Prediction requires one feature buffer and no targets.")
    return decode_execution_feature_array(buffers[0], tuple(shape), floating_precision)


def fit_configured_execution_fold(
    model: object,
    fold: dict[str, object],
    buffers: tuple[memoryview, ...],
    *,
    task_kind: TaskKind,
    floating_precision: Literal["float16", "float32", "float64"],
    fit_model: Callable[[object, NDArray[np.floating], NDArray[np.floating] | tuple[str, ...]], object],
) -> tuple[object, dict[str, _JsonValue], tuple[bytes | memoryview, ...]]:
    """Fit one isolated fold using worker-configured training inputs.

    Parameters
    ----------
    model : object
        Pristine model or model specification retained by the session.
    fold : dict
        Decoded fit metadata carrying the shape and any target labels.
    buffers : tuple of memoryview
        Resolved feature and optional regression target buffers.
    task_kind : TaskKind
        Registered task kind supplied by the worker.
    floating_precision : {"float16", "float32", "float64"}
        Configured precision of the training features.
    fit_model : callable
        Framework operation that creates and fits a fresh fold model from
        the pristine model, feature array, and training targets.

    Returns
    -------
    tuple
        Fitted fold model, empty reply metadata, and no reply buffers.

    Raises
    ------
    TypeError
        If an argument or decoded element has an incorrect runtime type.
    ValueError
        If the fit metadata or buffers do not describe aligned training data.

    Notes
    -----
    Bind the worker configuration and framework operation before using
    this as a session fit adapter. Framework errors propagate unchanged.
    The session retains the fitted model and gives the host its handle.

    Node usage scope: Worker - Fits decoded training data inside the execution boundary.
    """
    features, targets = decode_execution_fit_inputs(
        fold, buffers, task_kind=task_kind, floating_precision=floating_precision
    )
    return fit_model(model, features, targets), {}, ()


def predict_configured_execution_fold(
    fitted_model: object,
    fold: dict[str, object],
    buffers: tuple[memoryview, ...],
    *,
    floating_precision: Literal["float16", "float32", "float64"],
    predict_model: Callable[
        [object, NDArray[np.floating]], tuple[dict[str, _JsonValue], tuple[bytes | memoryview, ...]]
    ],
) -> tuple[dict[str, _JsonValue], tuple[bytes | memoryview, ...]]:
    """Predict one isolated fold using worker-configured testing features.

    Parameters
    ----------
    fitted_model : object
        Fitted fold model retained by the session.
    fold : dict
        Decoded prediction metadata carrying the testing feature shape.
    buffers : tuple of memoryview
        Resolved testing feature buffer.
    floating_precision : {"float16", "float32", "float64"}
        Configured precision of the testing features.
    predict_model : callable
        Framework operation that uses the fitted model and testing features
        to produce data-only prediction metadata and buffers.

    Returns
    -------
    tuple
        Prediction metadata and buffers for the execution codec.

    Raises
    ------
    TypeError
        If an argument or decoded element has an incorrect runtime type.
    ValueError
        If the prediction metadata or buffer does not describe valid testing features.

    Notes
    -----
    Bind the worker configuration and framework operation before using
    this as a session prediction adapter. Framework errors propagate
    unchanged. The session owns cleanup of the fitted fold model.

    Node usage scope: Worker - Predicts from decoded testing features inside the execution boundary.
    """
    features = decode_execution_predict_inputs(fold, buffers, floating_precision=floating_precision)
    return predict_model(fitted_model, features)


def run_configured_execution_worker(
    trust_mode: ExecutionTrustMode,
    task_kind: TaskKind,
    floating_precision: Literal["float16", "float32", "float64"],
    fit_model: Callable[[object, NDArray[np.floating], NDArray[np.floating] | tuple[str, ...]], object],
    predict_model: Callable[
        [object, NDArray[np.floating]], tuple[dict[str, _JsonValue], tuple[bytes | memoryview, ...]]
    ],
    *,
    max_header_bytes: int,
    max_payload_bytes: int,
) -> None:
    """Serve one isolated session with configured framework operations.

    Parameters
    ----------
    trust_mode : ExecutionTrustMode
        Admission mode from trusted worker configuration.
    task_kind : TaskKind
        Registered prediction task kind for the session.
    floating_precision : {"float16", "float32", "float64"}
        Configured precision of training and testing features.
    fit_model : callable
        Framework operation that creates and fits a fresh fold model from
        the pristine model, training features, and targets.
    predict_model : callable
        Framework operation that returns data-only prediction metadata
        and buffers from a fitted model and testing features.
    max_header_bytes : int
        Positive limit on each request or reply JSON header.
    max_payload_bytes : int
        Positive frame payload limit representable in the OCI frame header.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If a configured limit or request is invalid.
    EOFError
        If input ends partway through a frame.
    OSError
        If a standard descriptor or stream operation fails.

    Notes
    -----
    Call once in the isolated process before writing to standard output.
    The existing session driver owns framing, dispatch, and session tables.

    Node usage scope: Worker - Binds trusted framework configuration to the isolated session entry point.
    """
    fit = partial(
        fit_configured_execution_fold,
        task_kind=task_kind,
        floating_precision=floating_precision,
        fit_model=fit_model,
    )
    predict = partial(
        predict_configured_execution_fold,
        floating_precision=floating_precision,
        predict_model=predict_model,
    )
    run_execution_worker(
        trust_mode,
        fit,
        predict,
        max_header_bytes=max_header_bytes,
        max_payload_bytes=max_payload_bytes,
        announce_trust_mode=True,
    )
