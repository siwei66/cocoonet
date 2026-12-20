"""Tests for the data-only execution message codec."""

import json
from collections.abc import Callable

import pytest

from cocoonet import _execution_codec


def test_decode_execution_message_returns_metadata_and_buffer_views() -> None:
    """Preserve buffer order and avoid copying buffer data."""
    expected = {"operation": "predict", "options": {"labels": ["a", "b"], "score": 0.25}}
    header = json.dumps({"metadata": expected, "buffer_sizes": [3, 0, 2]}).encode("utf-8")
    payload = len(header).to_bytes(4, "big") + header + b"abcde"

    metadata, buffers = _execution_codec.decode_execution_message(payload, len(header))

    assert metadata == expected
    assert tuple(bytes(buffer) for buffer in buffers) == (b"abc", b"", b"de")
    assert all(buffer.readonly and buffer.obj is payload for buffer in buffers)


@pytest.mark.parametrize(
    ("payload", "max_header_bytes", "message"),
    [
        (b"", 1024, "header length"),
        (b"\x00\x00\x00\x00", 1024, "header length"),
        (b"\x00\x00\x00\x08{}", 1024, "header length"),
        (b"\x00\x00\x00\x02{}", 1, "header length"),
        (b"\x00\x00\x00\x02{}", 0, "max_header_bytes"),
    ],
)
def test_decode_execution_message_rejects_invalid_header_length(
    payload: bytes, max_header_bytes: int, message: str
) -> None:
    """Reject missing, incomplete, or oversized headers before parsing."""
    with pytest.raises(ValueError, match=message):
        _execution_codec.decode_execution_message(payload, max_header_bytes)


@pytest.mark.parametrize(
    ("header", "data", "message"),
    [
        (b"\xff", b"", "UTF-8 JSON"),
        (b"{", b"", "UTF-8 JSON"),
        (b"{}", b"", "only metadata and buffer_sizes"),
        (b'{"metadata":[],"buffer_sizes":[]}', b"", "metadata must be an object"),
        (b'{"metadata":{},"buffer_sizes":{}}', b"", "buffer_sizes must be a list"),
        (b'{"metadata":{"x":1,"x":2},"buffer_sizes":[]}', b"", "duplicate JSON key"),
        (b'{"metadata":{"x":NaN},"buffer_sizes":[]}', b"", "non-finite JSON number"),
        (b'{"metadata":{"x":1e999},"buffer_sizes":[]}', b"", "non-finite JSON number"),
        (b'{"metadata":{},"buffer_sizes":[true]}', b"x", "nonnegative integers"),
        (b'{"metadata":{},"buffer_sizes":[-1]}', b"", "nonnegative integers"),
        (b'{"metadata":{},"buffer_sizes":[2]}', b"x", "do not match"),
        (b'{"metadata":{},"buffer_sizes":[1]}', b"xy", "do not match"),
    ],
)
def test_decode_execution_message_rejects_invalid_header_or_buffers(header: bytes, data: bytes, message: str) -> None:
    """Reject ambiguous JSON, invalid lengths, and unmatched binary data."""
    payload = len(header).to_bytes(4, "big") + header + data

    with pytest.raises(ValueError, match=message):
        _execution_codec.decode_execution_message(payload, 1024)


def test_encode_execution_message_round_trips_metadata_and_binary_buffers() -> None:
    """Encode a contiguous view using its byte length and preserve order."""
    expected: dict[str, _execution_codec._JsonValue] = {"operation": "predict", "options": {"labels": ["é", "b"]}}
    matrix = memoryview(b"abcd").cast("H")
    payload = _execution_codec.encode_execution_message(expected, (b"xy", matrix, b""), 1024, 1024)

    header_length = int.from_bytes(payload[:4], "big")
    header = json.loads(payload[4 : 4 + header_length])
    assert header["buffer_sizes"] == [2, 4, 0]
    assert b"\xc3\xa9" in payload[: 4 + header_length]
    metadata, buffers = _execution_codec.decode_execution_message(payload, header_length)
    assert metadata == expected
    assert tuple(bytes(buffer) for buffer in buffers) == (b"xy", b"abcd", b"")
    assert (
        _execution_codec.encode_execution_message(expected, (b"xy", matrix, b""), header_length, len(payload))
        == payload
    )


@pytest.mark.parametrize(
    ("max_header_bytes", "max_payload_bytes", "message"),
    [
        (0, 1024, "max_header_bytes"),
        (1024, 0, "max_payload_bytes"),
        (1, 1024, "header length exceeds"),
        (1024, 1, "payload length exceeds"),
    ],
)
def test_encode_execution_message_rejects_invalid_size_limits(
    max_header_bytes: int, max_payload_bytes: int, message: str
) -> None:
    """Reject invalid limits and messages that exceed either bound."""
    with pytest.raises(ValueError, match=message):
        _execution_codec.encode_execution_message({}, (b"ab",), max_header_bytes, max_payload_bytes)


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_encode_execution_message_rejects_nonfinite_metadata(value: float) -> None:
    """Prevent nonstandard numeric values from being written as JSON."""
    with pytest.raises(ValueError, match="Out of range float"):
        _execution_codec.encode_execution_message({"score": value}, (), 1024, 1024)


def test_encode_execution_message_rejects_a_non_string_nested_key() -> None:
    """Reject keys that the JSON encoder would otherwise coerce to strings."""
    encode: Callable[..., bytes] = _execution_codec.encode_execution_message
    with pytest.raises(TypeError, match="metadata"):
        encode({"options": {1: "not a string key"}}, (), 1024, 1024)


def test_encode_execution_message_rejects_strided_buffer_views() -> None:
    """Require contiguous binary data for transport."""
    with pytest.raises(ValueError, match="C-contiguous"):
        _execution_codec.encode_execution_message({}, (memoryview(b"abcd")[::2],), 1024, 1024)


def test_execution_inline_buffer_budget_matches_encoded_frame() -> None:
    """Account for UTF-8 metadata, buffer sizes, and the framing prefix."""
    metadata: dict[str, _execution_codec._JsonValue] = {"operation": "fit", "targets": ["café"]}
    buffers = (b"abc", b"1234567890")
    sizes = tuple(len(buffer) for buffer in buffers)
    encoded = _execution_codec.encode_execution_message(metadata, buffers, 256, 512)
    header_length = int.from_bytes(encoded[:4], "big")

    assert _execution_codec.execution_inline_buffer_budget(metadata, sizes, header_length, len(encoded)) == sum(sizes)
    assert (
        _execution_codec.execution_inline_buffer_budget(metadata, sizes, header_length, len(encoded) - 1)
        == sum(sizes) - 1
    )
    assert _execution_codec.execution_inline_buffer_budget(metadata, sizes, header_length - 1, len(encoded)) == 0
    assert _execution_codec.execution_inline_buffer_budget(metadata, sizes, header_length, 4) == 0
