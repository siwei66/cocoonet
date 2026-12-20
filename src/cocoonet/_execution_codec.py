"""Data-only message encoding for the model execution boundary."""

import json
from math import isfinite

from cocoonet._type_validation import validate_args

_HEADER_LENGTH_BYTES = 4

type _JsonValue = str | int | float | bool | None | list[_JsonValue] | dict[str, _JsonValue]


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate keys in JSON objects."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Execution message has a duplicate JSON key: {key!r}.")
        result[key] = value
    return result


def _finite_json_float(token: str) -> float:
    """Reject nonstandard constants and finite-range overflow."""
    value = float(token)
    if not isfinite(value):
        raise ValueError(f"Execution message has a non-finite JSON number: {token!r}.")
    return value


@validate_args
def decode_execution_message(
    payload: bytes, max_header_bytes: int, /
) -> tuple[dict[str, object], tuple[memoryview, ...]]:
    """Decode a bounded JSON header and ordered binary buffers.

    Parameters
    ----------
    payload : bytes
        Complete payload from the bounded transport. It starts with a
        four-byte unsigned big-endian header length, followed by a UTF-8
        JSON object with metadata and buffer_sizes fields, then buffer data.
    max_header_bytes : int
        Positive worker-controlled limit on the JSON header length.

    Returns
    -------
    tuple
        Metadata object and ordered read-only buffer views into the payload.
        Operation-specific validation belongs to the caller.

    Raises
    ------
    TypeError
        If either argument has an incorrect runtime type.
    ValueError
        If the header limit, JSON, or buffer layout is invalid.

    Notes
    -----
    Validate the entire buffer layout before exposing any views.

    Node usage scope: Shared - Decodes data-only messages on either side of the execution boundary.
    """

    if max_header_bytes < 1:
        raise ValueError("max_header_bytes must be positive.")
    header_length = int.from_bytes(payload[:_HEADER_LENGTH_BYTES], "big")
    available = len(payload) - _HEADER_LENGTH_BYTES
    if not 1 <= header_length <= min(max_header_bytes, available):
        raise ValueError("Execution message header length is invalid.")
    offset = _HEADER_LENGTH_BYTES + header_length

    try:
        header: object = json.loads(
            payload[_HEADER_LENGTH_BYTES:offset].decode("utf-8"),
            object_pairs_hook=_unique_json_object,
            parse_constant=_finite_json_float,
            parse_float=_finite_json_float,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError("Execution message header must be valid UTF-8 JSON.") from error

    if not isinstance(header, dict) or set(header) != {"metadata", "buffer_sizes"}:
        raise ValueError("Execution message header must contain only metadata and buffer_sizes.")
    metadata: object = header["metadata"]
    sizes: object = header["buffer_sizes"]
    if not isinstance(metadata, dict) or not isinstance(sizes, list):
        raise ValueError("Execution message metadata must be an object and buffer_sizes must be a list.")
    if any(type(size) is not int or size < 0 for size in sizes):
        raise ValueError("Execution message buffer sizes must be nonnegative integers.")

    # Reject truncated or surplus data before slicing any individual buffer.
    if sum(sizes) != len(payload) - offset:
        raise ValueError("Execution message buffer sizes do not match the payload.")
    view = memoryview(payload)
    buffers: list[memoryview] = []
    for size in sizes:
        buffers.append(view[offset : offset + size])
        offset += size
    return metadata, tuple(buffers)


@validate_args
def encode_execution_message(
    metadata: dict[str, _JsonValue],
    buffers: tuple[bytes | memoryview, ...],
    max_header_bytes: int,
    max_payload_bytes: int,
    /,
) -> bytes:
    """Encode JSON metadata and ordered binary buffers for transport.

    Parameters
    ----------
    metadata : dict
        JSON object with string keys and data-only JSON values.
    buffers : tuple of bytes or memoryview
        Ordered buffers. Memory views must be C-contiguous. The caller
        keeps their contents stable while encoding.
    max_header_bytes : int
        Positive worker-controlled limit on the UTF-8 header length.
    max_payload_bytes : int
        Positive worker-controlled limit on the complete encoded message.

    Returns
    -------
    bytes
        Four-byte big-endian header length, UTF-8 JSON header, and
        concatenated buffer data.

    Raises
    ------
    TypeError
        If an argument or metadata value has an unsupported runtime type.
    ValueError
        If a size limit is invalid or exceeded, metadata cannot be encoded
        as finite UTF-8 JSON, or a buffer view is invalid.
    RecursionError
        If metadata exceeds the interpreter's nesting limit.

    Notes
    -----
    Validate both lengths before allocating the combined payload.

    Node usage scope: Shared - Encodes data-only messages on either side of the execution boundary.
    """
    if max_header_bytes < 1:
        raise ValueError("max_header_bytes must be positive.")
    if max_payload_bytes < 1:
        raise ValueError("max_payload_bytes must be positive.")

    sizes: list[int] = []
    for buffer in buffers:
        if isinstance(buffer, memoryview):
            if not buffer.c_contiguous:
                raise ValueError("Execution message buffer views must be C-contiguous.")
            sizes.append(buffer.nbytes)
        else:
            sizes.append(len(buffer))

    header = _encode_execution_message_header(metadata, tuple(sizes))
    header_length = len(header)
    if header_length > min(max_header_bytes, (1 << (8 * _HEADER_LENGTH_BYTES)) - 1):
        raise ValueError("Execution message header length exceeds the limit.")
    if _HEADER_LENGTH_BYTES + header_length + sum(sizes) > max_payload_bytes:
        raise ValueError("Execution message payload length exceeds the limit.")

    return b"".join((header_length.to_bytes(_HEADER_LENGTH_BYTES, "big"), header, *buffers))


def _encode_execution_message_header(metadata: dict[str, _JsonValue], sizes: tuple[int, ...]) -> bytes:
    """Encode the shared JSON header for sizing and frame construction."""
    return json.dumps(
        {"metadata": metadata, "buffer_sizes": sizes},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


@validate_args
def execution_inline_buffer_budget(
    metadata: dict[str, _JsonValue],
    buffer_sizes: tuple[int, ...],
    max_header_bytes: int,
    max_payload_bytes: int,
    /,
) -> int:
    """Measure the available inline buffer bytes for a proposed frame.

    Parameters
    ----------
    metadata : dict
        Data-only operation metadata that would be sent inline.
    buffer_sizes : tuple of int
        Nonnegative byte lengths for the inline buffers in request order.
    max_header_bytes : int
        Positive limit on the UTF-8 header length.
    max_payload_bytes : int
        Positive limit on the complete encoded message.

    Returns
    -------
    int
        Bytes available for inline buffers after framing and metadata.
        Zero means there is no room for a positive-length buffer.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If a size is invalid or the metadata cannot be encoded as finite UTF-8 JSON.
    RecursionError
        If metadata exceeds the interpreter's nesting limit.

    Notes
    -----
    Compare the combined declared buffer length with the returned budget.
    Use the same metadata and buffer lengths when encoding the request.

    Node usage scope: Worker - Selects inline transport before reading feature bytes.
    """
    if max_header_bytes < 1:
        raise ValueError("max_header_bytes must be positive.")
    if max_payload_bytes < 1:
        raise ValueError("max_payload_bytes must be positive.")
    if any(size < 0 for size in buffer_sizes):
        raise ValueError("Execution message buffer sizes must be nonnegative.")

    header_length = len(_encode_execution_message_header(metadata, buffer_sizes))
    if header_length > min(max_header_bytes, (1 << (8 * _HEADER_LENGTH_BYTES)) - 1):
        return 0
    return max(0, max_payload_bytes - _HEADER_LENGTH_BYTES - header_length)
