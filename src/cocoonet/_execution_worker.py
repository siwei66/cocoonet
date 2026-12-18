"""Worker-side processing for framed execution messages."""

import pickle
from collections.abc import Callable, Mapping
from functools import partial
from io import BufferedIOBase, BytesIO
from os import dup, dup2
from types import MappingProxyType
from uuid import uuid4

import dill

from cocoonet._contracts.execution import ExecutionTrustMode, ModelFamily
from cocoonet._execution_codec import _JsonValue, decode_execution_message, encode_execution_message
from cocoonet._oci import _FRAME_HEADER_BYTES, _READY_PAYLOAD
from cocoonet._type_validation import validate_args

type _ExecutionMessageHandler = Callable[
    [ExecutionTrustMode, dict[str, object], tuple[memoryview, ...]],
    tuple[dict[str, _JsonValue], tuple[bytes | memoryview, ...]],
]
type _FoldInvocation = Callable[
    [object, dict[str, object], tuple[memoryview, ...]],
    tuple[dict[str, _JsonValue], tuple[bytes | memoryview, ...]],
]


@validate_args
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
    TypeError
        If input arguments or reply values have incorrect runtime types.
    ValueError
        If a size limit, message, or reserved trust_mode field is invalid.

    Notes
    -----
    The handler owns operation-specific validation and admission. Its
    exceptions propagate to the session driver.

    Node usage scope: Worker - Dispatches one message inside the execution boundary.
    """
    if not 1 <= len(request) <= max_payload_bytes:
        raise ValueError("Execution request length is outside max_payload_bytes.")
    metadata, buffers = decode_execution_message(request, max_header_bytes)
    if "trust_mode" in metadata:
        raise ValueError("Execution request metadata cannot supply the worker-owned trust_mode.")
    reply_metadata, reply_buffers = handler(trust_mode, metadata, buffers)
    return encode_execution_message(reply_metadata, reply_buffers, max_header_bytes, max_payload_bytes)


@validate_args
def serve_execution_session(
    reader: BufferedIOBase,
    writer: BufferedIOBase,
    trust_mode: ExecutionTrustMode,
    handler: _ExecutionMessageHandler,
    *,
    max_header_bytes: int,
    max_payload_bytes: int,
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
    Call after startup checks. The fixed readiness frame has its own size
    and is sent before reading requests. A clean EOF between frames ends
    the session. The caller owns both streams and any diagnostics channel.
    Handler exceptions propagate to the caller.

    Node usage scope: Worker - Serves requests inside the isolated process.
    """
    if max_header_bytes < 1:
        raise ValueError("max_header_bytes must be positive.")
    if not 1 <= max_payload_bytes < 1 << (8 * _FRAME_HEADER_BYTES):
        raise ValueError("max_payload_bytes must fit in the OCI frame header.")

    writer.write(len(_READY_PAYLOAD).to_bytes(_FRAME_HEADER_BYTES, "big"))
    writer.write(_READY_PAYLOAD)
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


@validate_args
def serve_execution_stdio(
    trust_mode: ExecutionTrustMode,
    handler: _ExecutionMessageHandler,
    *,
    max_header_bytes: int,
    max_payload_bytes: int,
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
            reader, writer, trust_mode, handler, max_header_bytes=max_header_bytes, max_payload_bytes=max_payload_bytes
        )


@validate_args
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


@validate_args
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


@validate_args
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


@validate_args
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


@validate_args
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


@validate_args
def load_model_in_boundary(
    trust_mode: ExecutionTrustMode,
    metadata: dict[str, object],
    buffers: tuple[memoryview, ...],
    models: dict[str, object],
) -> str:
    """Load or admit one model and retain it under a session handle.

    Parameters
    ----------
    trust_mode : ExecutionTrustMode
        Admission mode from the isolated worker's configuration.
    metadata : dict of str to object
        Operation-specific JSON metadata from the execution codec. An
        executable request provides family and extension. A declarative
        request provides family and specification.
    buffers : tuple of memoryview
        Ordered buffers from the decoded message. Executable requests
        must contain exactly one artifact buffer.
    models : dict of str to object
        Model table owned by the isolated session. A successful load adds
        one entry to this table.

    Returns
    -------
    str
        Opaque handle for the admitted model or declarative envelope.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the request shape or admission policy rejects the artifact.

    Notes
    -----
    Call inside the enforced execution boundary. Executable loading
    requires private trust. Both trust modes can retain declarative data
    for later reconstruction. Loader errors propagate to the caller.

    Node usage scope: Worker - Retains admitted models inside the isolated session.
    """
    # Keep executable artifacts on the path that enforces private admission.
    if "extension" in metadata:
        if metadata.keys() != {"family", "extension"} or len(buffers) != 1:
            raise ValueError("Executable model load requires only family, extension, and one artifact buffer.")
        family_name = metadata["family"]
        extension = metadata["extension"]
        if not isinstance(family_name, str) or not isinstance(extension, str):
            raise ValueError("Executable model load requires a family string and an extension string.")
        model = load_executable_model_in_boundary(
            trust_mode, ModelFamily(family_name), extension, buffers[0], _PRIVATE_MODEL_LOADERS
        )
    else:
        model = admit_declarative_model_envelope(metadata, buffers)

    handle = uuid4().hex
    models[handle] = model
    return handle


@validate_args
def invoke_model_in_boundary(
    handle: str,
    fold: dict[str, object],
    buffers: tuple[memoryview, ...],
    models: dict[str, object],
    fit_predict: _FoldInvocation,
) -> tuple[dict[str, _JsonValue], tuple[bytes | memoryview, ...]]:
    """Run one combined fold fit and prediction on a retained model.

    Parameters
    ----------
    handle : str
        Opaque model handle returned by a successful session load.
    fold : dict of str to object
        Operation-specific fold metadata from the execution codec.
    buffers : tuple of memoryview
        Ordered training and testing input buffers for the fold.
    models : dict of str to object
        Model table owned by the isolated session.
    fit_predict : callable
        Worker-supplied adapter that receives the retained model, fold
        metadata, and buffers and returns data-only prediction metadata
        and buffers.

    Returns
    -------
    tuple
        Prediction metadata and buffers for the execution codec.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the handle is unknown to the session.

    Notes
    -----
    The adapter owns reconstruction and fitting for the current fold,
    interpretation of the supplied buffers, and preservation of testing
    order. Adapter errors propagate to the caller.

    Node usage scope: Worker - Invokes one fold inside the isolated session.
    """
    if handle not in models:
        raise ValueError(f"Unknown execution model handle {handle!r}.")
    return fit_predict(models[handle], fold, buffers)


@validate_args
def dispatch_execution_operation(
    trust_mode: ExecutionTrustMode,
    metadata: dict[str, object],
    buffers: tuple[memoryview, ...],
    *,
    models: dict[str, object],
    fit_predict: _FoldInvocation,
) -> tuple[dict[str, _JsonValue], tuple[bytes | memoryview, ...]]:
    """Route one decoded request to a worker session operation.

    Parameters
    ----------
    trust_mode : ExecutionTrustMode
        Admission mode from the isolated worker's configuration.
    metadata : dict of str to object
        Decoded request metadata containing an operation name. A model
        load includes admission fields. A fit-and-predict request includes
        a model handle and fold metadata.
    buffers : tuple of memoryview
        Ordered buffers from the decoded request.
    models : dict of str to object
        Model table owned by the isolated session.
    fit_predict : callable
        Worker-supplied adapter that performs one combined fold invocation.

    Returns
    -------
    tuple
        Reply metadata and buffers for the execution codec. A model load
        returns its handle in metadata and has no reply buffers.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the operation is unsupported or required request data is invalid.

    Notes
    -----
    Bind the session's model table and fold adapter before passing this
    function to the message handler. Operation errors propagate to the
    session driver.

    Node usage scope: Worker - Dispatches load and fold requests inside the isolated session.
    """
    arguments = metadata.copy()
    operation = arguments.pop("operation", None)
    if operation == "load_model":
        handle = load_model_in_boundary(trust_mode, arguments, buffers, models)
        return {"handle": handle}, ()
    if operation == "fit_predict":
        requested_handle = arguments.pop("handle", None)
        if not isinstance(requested_handle, str):
            raise ValueError("Fit-and-predict requires a model handle string.")
        return invoke_model_in_boundary(requested_handle, arguments, buffers, models, fit_predict)
    raise ValueError(f"Unsupported execution operation {operation!r}.")


@validate_args
def run_execution_worker(
    trust_mode: ExecutionTrustMode,
    fit_predict: _FoldInvocation,
    *,
    max_header_bytes: int,
    max_payload_bytes: int,
) -> None:
    """Run one isolated worker session with its own model table.

    Parameters
    ----------
    trust_mode : ExecutionTrustMode
        Admission mode from trusted worker configuration.
    fit_predict : callable
        Worker-supplied adapter that performs one combined fold invocation.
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
    Call once from the dedicated process, after startup checks and before
    anything writes to standard output. The model table belongs to this
    session and remains local to the isolated process. Session errors
    propagate to the process entry point.

    Node usage scope: Worker - Owns the model table and serves the isolated stdio session.
    """
    models: dict[str, object] = {}
    handler = partial(dispatch_execution_operation, models=models, fit_predict=fit_predict)
    serve_execution_stdio(trust_mode, handler, max_header_bytes=max_header_bytes, max_payload_bytes=max_payload_bytes)
