"""Worker-side processing for framed execution messages."""

from collections.abc import Callable, Mapping
from io import BufferedIOBase
from os import dup, dup2

from cocoonet._contracts.execution import ExecutionTrustMode, ModelFamily
from cocoonet._execution_codec import _JsonValue, decode_execution_message, encode_execution_message
from cocoonet._oci import _FRAME_HEADER_BYTES, _READY_PAYLOAD
from cocoonet._type_validation import validate_args

type _ExecutionMessageHandler = Callable[
    [ExecutionTrustMode, dict[str, object], tuple[memoryview, ...]],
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
