"""Tests for structured storage log records and their one-line codec."""

import asyncio
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

import cocoonet._storage.logging as storage_logging
from cocoonet._contracts.failure import (
    FailureRecord,
    FailureScope,
    TraceContext,
)
from cocoonet._contracts.identity import (
    AttemptId,
    FailureId,
    ModelId,
    ParentId,
    WorkerId,
)
from cocoonet._storage.logging import (
    LogChannel,
    StructuredLogRecord,
    append_root_log,
    append_worker_attempt_error,
    append_worker_log,
    decode_structured_log_record,
    encode_structured_log_record,
    validate_structured_log_record,
)
from cocoonet._storage.metadata import NodeRole
from cocoonet._storage.paths import build_root_storage_layout, build_worker_storage_layout
from cocoonet._storage.publication import StorageError, staged_file_path

_CONTEXT = TraceContext(
    stage="validation",
    parent_id=ParentId("parent-1"),
    model_id=ModelId("1"),
    attempt_id=AttemptId("attempt-1"),
    worker_id=WorkerId("worker-1"),
)

_FAILURE = FailureRecord(
    failure_id=FailureId("failure-1"),
    scope=FailureScope.FIT_PREDICTION,
    context=_CONTEXT,
    exception_type="builtins.RuntimeError",
    message="Model evaluation failed.",
    traceback="Traceback content",
)


def _record(
    *,
    timestamp_utc_ns: int = 1,
    node_role: NodeRole = NodeRole.ROOT,
    channel: LogChannel = LogChannel.RUNNING,
    event: str = "attempt_started",
    message: str = "Attempt started.",
    context: TraceContext | None = None,
    failure: FailureRecord | None = None,
    attributes: tuple[
        tuple[str, None | bool | int | float | str],
        ...,
    ] = (),
) -> StructuredLogRecord:
    """Build one structured log record."""
    return StructuredLogRecord(
        timestamp_utc_ns=timestamp_utc_ns,
        node_role=node_role,
        channel=channel,
        event=event,
        message=message,
        context=context,
        failure=failure,
        attributes=attributes,
    )


def test_structured_log_record_preserves_fields_and_is_immutable() -> None:
    """Preserve supplied values and prevent record reassignment."""
    record = _record(
        attributes=(("attempt", 1),),
    )

    assert record.timestamp_utc_ns == 1
    assert record.node_role is NodeRole.ROOT
    assert record.channel is LogChannel.RUNNING
    assert record.event == "attempt_started"
    assert record.message == "Attempt started."
    assert record.context is None
    assert record.failure is None
    assert record.attributes == (("attempt", 1),)

    with pytest.raises(FrozenInstanceError):
        record.__setattr__("event", "changed")


def test_validate_structured_log_record_accepts_context_and_failure() -> None:
    """Accept one traceable structured error record."""
    validate_structured_log_record(
        _record(
            node_role=NodeRole.WORKER,
            channel=LogChannel.ERROR,
            event="validation_failed",
            message="Evaluation failed — details retained.",
            context=_CONTEXT,
            failure=_FAILURE,
            attributes=(
                ("retryable", False),
                ("attempt_number", 2),
                ("duration", 1.25),
                ("detail", None),
            ),
        )
    )


@pytest.mark.parametrize(
    "attributes",
    (
        (("", 1),),
        (("duplicate", 1), ("duplicate", 2)),
        (("value", float("nan")),),
        (("value", float("inf")),),
        (("value", float("-inf")),),
    ),
)
def test_validate_structured_log_record_rejects_invalid_attributes(
    attributes: tuple[
        tuple[str, None | bool | int | float | str],
        ...,
    ],
) -> None:
    """Reject empty, duplicate, or nonfinite attributes."""
    with pytest.raises(ValueError):
        validate_structured_log_record(_record(attributes=attributes))


def test_validate_structured_log_record_rejects_context_disagreement() -> None:
    """Reject contradictory top-level and failure trace coordinates."""
    conflicting = replace(
        _CONTEXT,
        model_id=ModelId("2"),
    )

    with pytest.raises(ValueError, match=r"context\.model_id"):
        validate_structured_log_record(
            _record(
                channel=LogChannel.ERROR,
                context=conflicting,
                failure=_FAILURE,
            )
        )


def test_encode_structured_log_record_is_deterministic() -> None:
    """Encode one compact object with fixed keys and attribute order."""
    record = _record(
        attributes=(
            ("attempt", 1),
            ("ready", True),
        ),
    )

    expected = (
        '{"timestamp_utc_ns":1,"node_role":"root","channel":"running",'
        '"event":"attempt_started","message":"Attempt started.",'
        '"context":null,"failure":null,'
        '"attributes":{"attempt":1,"ready":true}}\n'
    ).encode("utf-8")

    assert encode_structured_log_record(record) == expected


def test_structured_log_codec_round_trips_non_ascii_failure() -> None:
    """Round-trip structured context, failure, and non-ASCII text."""
    record = _record(
        timestamp_utc_ns=123456789,
        node_role=NodeRole.WORKER,
        channel=LogChannel.ERROR,
        event="validation_failed",
        message="Evaluation failed — result retained.",
        context=_CONTEXT,
        failure=_FAILURE,
        attributes=(
            ("folds_completed", 2),
            ("retryable", False),
            ("detail", None),
        ),
    )

    encoded = encode_structured_log_record(record)

    assert b"\\u2014" not in encoded
    assert decode_structured_log_record(encoded) == record


def test_structured_log_codec_preserves_attribute_order() -> None:
    """Preserve supplied attribute order through JSON encoding and decoding."""
    record = _record(
        attributes=(
            ("third", 3),
            ("first", 1),
            ("second", 2),
        ),
    )

    decoded = decode_structured_log_record(encode_structured_log_record(record))

    assert decoded.attributes == record.attributes


@pytest.mark.parametrize(
    "data",
    (
        b"",
        b"{}\n{}\n",
        b"{}",
        b"{}\r\n",
        b"\xef\xbb\xbf{}\n",
        b"\xff\n",
        b'{"event":"first","event":"second"}\n',
        b'{"value":NaN}\n',
    ),
)
def test_decode_structured_log_record_rejects_invalid_line(
    data: bytes,
) -> None:
    """Reject incomplete, multiple, malformed, or nonstandard JSON lines."""
    with pytest.raises(ValueError):
        decode_structured_log_record(data)


def test_decode_structured_log_record_accepts_reordered_schema_keys() -> None:
    """Decode an exact schema independently of physical object key order."""
    encoded = (
        '{"node_role":"root","timestamp_utc_ns":1,"channel":"running",'
        '"event":"attempt_started","message":"Attempt started.",'
        '"context":null,"failure":null,"attributes":{}}\n'
    ).encode("utf-8")

    assert decode_structured_log_record(encoded) == _record()


def test_decode_structured_log_record_accepts_reordered_nested_keys() -> None:
    """Decode exact context and failure schemas independently of key order."""
    context = (
        '{"worker_id":"worker-1","attempt_id":"attempt-1",'
        '"model_id":"1","parent_id":"parent-1","stage":"validation",'
        '"fold_id":null,"sample_id":null,"class_label":null,'
        '"report_name":null,"operation_id":null}'
    )
    failure = (
        '{"scope":"fit_prediction","failure_id":"failure-1",'
        f'"context":{context},"message":"Model evaluation failed.",'
        '"exception_type":"builtins.RuntimeError",'
        '"traceback":"Traceback content","origin_failure_id":null}'
    )
    encoded = (
        '{"failure":'
        f'{failure},"context":{context},"attributes":{{}},'
        '"message":"Attempt started.","event":"attempt_started",'
        '"channel":"error","node_role":"worker","timestamp_utc_ns":1}\n'
    ).encode("utf-8")

    assert decode_structured_log_record(encoded) == _record(
        node_role=NodeRole.WORKER,
        channel=LogChannel.ERROR,
        context=_CONTEXT,
        failure=_FAILURE,
    )


@pytest.mark.parametrize(
    "encoded",
    (
        (
            '{"timestamp_utc_ns":1,"node_role":"root","channel":"running",'
            '"event":"attempt_started","context":null,"failure":null,'
            '"attributes":{}}\n'
        ).encode("utf-8"),
        (
            '{"timestamp_utc_ns":1,"node_role":"root","channel":"running",'
            '"event":"attempt_started","message":"Attempt started.",'
            '"context":null,"failure":null,"attributes":{},"extra":null}\n'
        ).encode("utf-8"),
    ),
)
def test_decode_structured_log_record_rejects_inexact_schema_keys(
    encoded: bytes,
) -> None:
    """Reject a schema-controlled object with a missing or additional key."""
    with pytest.raises(ValueError, match="exactly keys"):
        decode_structured_log_record(encoded)


def test_decode_structured_log_record_rejects_nonfinite_attribute() -> None:
    """Reject nonfinite attribute values during decoding."""
    encoded = (
        '{"timestamp_utc_ns":1,"node_role":"root","channel":"running",'
        '"event":"attempt_started","message":"Attempt started.",'
        '"context":null,"failure":null,'
        '"attributes":{"duration":Infinity}}\n'
    ).encode("utf-8")

    with pytest.raises(ValueError, match="nonfinite"):
        decode_structured_log_record(encoded)


def test_append_root_log_routes_running_and_error_records(
    tmp_path: Path,
) -> None:
    """Route complete records to their exact root channel files."""

    async def exercise() -> None:
        layout = build_root_storage_layout(tmp_path)
        layout.logs.mkdir(parents=True)

        running = _record(
            event="root_started",
            message="Root started.",
        )
        error = _record(
            timestamp_utc_ns=2,
            channel=LogChannel.ERROR,
            event="root_error",
            message="Root operation failed.",
        )

        await append_root_log(layout, running)
        await append_root_log(layout, error)

        assert decode_structured_log_record(layout.root_running_log.read_bytes()) == running
        assert decode_structured_log_record(layout.root_error_log.read_bytes()) == error
        assert not staged_file_path(layout.root_running_log).exists()
        assert not staged_file_path(layout.root_error_log).exists()

    asyncio.run(exercise())


def test_append_root_log_rejects_worker_record(
    tmp_path: Path,
) -> None:
    """Reject worker-owned records without creating a root log."""

    async def exercise() -> None:
        layout = build_root_storage_layout(tmp_path)
        layout.logs.mkdir(parents=True)
        record = _record(node_role=NodeRole.WORKER)

        with pytest.raises(ValueError, match="node_role='root'"):
            await append_root_log(layout, record)

        assert not layout.root_running_log.exists()
        assert not layout.root_error_log.exists()

    asyncio.run(exercise())


def test_append_root_log_preserves_concurrent_complete_lines(
    tmp_path: Path,
) -> None:
    """Append concurrent records without interleaving their encoded lines."""

    async def exercise() -> None:
        layout = build_root_storage_layout(tmp_path)
        layout.logs.mkdir(parents=True)
        records = tuple(
            _record(
                timestamp_utc_ns=index,
                event=f"event-{index}",
                message=f"Message {index}.",
            )
            for index in range(20)
        )

        await asyncio.gather(*(append_root_log(layout, record) for record in records))

        lines = layout.root_running_log.read_bytes().splitlines(keepends=True)
        decoded = tuple(decode_structured_log_record(line) for line in lines)

        assert len(lines) == len(records)
        assert set(decoded) == set(records)
        assert all(line.endswith(b"\n") for line in lines)

    asyncio.run(exercise())


def test_log_append_lock_prevents_overlapping_writes(
    tmp_path: Path,
) -> None:
    """Serialize same-path write sections without allowing overlap."""
    active_writes = 0
    maximum_active_writes = 0

    async def write_once(path: Path) -> None:
        nonlocal active_writes, maximum_active_writes

        async with storage_logging._log_append_lock(path):
            active_writes += 1
            maximum_active_writes = max(
                maximum_active_writes,
                active_writes,
            )
            await asyncio.sleep(0)
            active_writes -= 1

    async def exercise() -> None:
        layout = build_root_storage_layout(tmp_path)

        await asyncio.gather(*(write_once(layout.root_running_log) for _ in range(20)))

    asyncio.run(exercise())

    assert maximum_active_writes == 1


def test_root_log_paths_and_functions_are_os_independent(
    tmp_path: Path,
) -> None:
    """Use platform-native paths for routing, appending, and decoding."""

    async def exercise() -> None:
        root = tmp_path / "portable root"
        layout = build_root_storage_layout(root)
        layout.logs.mkdir(parents=True)

        running = _record(
            event="portable_running_event",
            message="Portable running message.",
        )
        error = _record(
            timestamp_utc_ns=2,
            channel=LogChannel.ERROR,
            event="portable_error_event",
            message="Portable error message.",
        )

        await append_root_log(layout, running)
        await append_root_log(layout, error)

        assert layout.logs == root.resolve() / "logs"
        assert layout.root_running_log == (layout.logs / "root_running.log")
        assert layout.root_error_log == (layout.logs / "root_error.log")
        assert layout.root_running_log.name == "root_running.log"
        assert layout.root_error_log.name == "root_error.log"

        assert decode_structured_log_record(layout.root_running_log.read_bytes()) == running
        assert decode_structured_log_record(layout.root_error_log.read_bytes()) == error

    asyncio.run(exercise())


def test_append_root_log_leaves_incomplete_final_content_untouched(
    tmp_path: Path,
) -> None:
    """Leave a crash-like incomplete final line present without repair."""

    async def exercise() -> None:
        layout = build_root_storage_layout(tmp_path)
        layout.logs.mkdir(parents=True)
        record = _record()
        encoded = encode_structured_log_record(record)

        await append_root_log(layout, record)
        incomplete = b'{"timestamp_utc_ns":'
        with layout.root_running_log.open("ab") as log_handle:
            log_handle.write(incomplete)

        content = layout.root_running_log.read_bytes()

        assert content == encoded + incomplete
        assert decode_structured_log_record(content[: len(encoded)]) == record
        with pytest.raises(ValueError):
            decode_structured_log_record(content[len(encoded) :])

    asyncio.run(exercise())


def test_append_root_log_wraps_operational_failure(
    tmp_path: Path,
) -> None:
    """Wrap a failed append with its exact destination path."""

    async def exercise() -> None:
        layout = build_root_storage_layout(tmp_path)
        record = _record()

        with pytest.raises(
            StorageError,
            match="Failed to append root log",
        ) as captured:
            await append_root_log(layout, record)

        assert repr(str(layout.root_running_log)) in str(captured.value)
        assert isinstance(captured.value.__cause__, OSError)

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("channel", "event", "filename"),
    [
        (LogChannel.RUNNING, "worker_started", "worker_system_running.log"),
        (LogChannel.ERROR, "worker_memory_exhausted", "worker_system_error.log"),
    ],
)
def test_append_worker_log_routes_system_records(
    tmp_path: Path, channel: LogChannel, event: str, filename: str
) -> None:
    """Append complete records to the selected worker system file."""
    layout = build_worker_storage_layout(tmp_path)
    layout.sys_logs.mkdir()
    record = _record(node_role=NodeRole.WORKER, channel=channel, event=event, message=event)

    assert asyncio.run(append_worker_log(layout, record)) is None
    assert asyncio.run(append_worker_log(layout, record)) is None

    destination = layout.sys_logs / filename
    assert list(layout.sys_logs.iterdir()) == [destination]
    lines = destination.read_bytes().splitlines(keepends=True)
    assert [decode_structured_log_record(line) for line in lines] == [record, record]
    assert not layout.results.exists()


def test_append_worker_log_rejects_root_record(tmp_path: Path) -> None:
    """Reject a root record before opening the worker log."""
    layout = build_worker_storage_layout(tmp_path)

    with pytest.raises(ValueError, match="node_role='worker'"):
        asyncio.run(append_worker_log(layout, _record()))

    assert not layout.sys_logs.exists()


def test_append_worker_log_wraps_operational_failure(tmp_path: Path) -> None:
    """Report a missing system log directory as a storage error."""
    layout = build_worker_storage_layout(tmp_path)
    record = _record(node_role=NodeRole.WORKER)

    with pytest.raises(StorageError, match="worker_system_running.log") as captured:
        asyncio.run(append_worker_log(layout, record))

    assert isinstance(captured.value.__cause__, FileNotFoundError)


def test_append_worker_log_falls_back_on_enospc(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Preserve the complete line when the operating system reports ENOSPC."""
    full_device = Path("/dev/full")
    if not full_device.is_char_device():
        pytest.skip("This platform has no /dev/full device.")

    layout = build_worker_storage_layout(tmp_path)
    layout.sys_logs.mkdir()
    destination = layout.sys_logs / "worker_system_error.log"
    destination.symlink_to(full_device)
    record = _record(
        node_role=NodeRole.WORKER,
        channel=LogChannel.ERROR,
        event="worker_disk_exhausted",
        message="Worker disk reserve exhausted.",
    )

    assert asyncio.run(append_worker_log(layout, record)) == encode_structured_log_record(record)
    assert decode_structured_log_record(capsys.readouterr().err.encode("utf-8")) == record


def test_append_worker_attempt_error_preserves_failure_in_bundle(tmp_path: Path) -> None:
    """Append complete failure records to the staged bundle's error log."""
    bundle = tmp_path / "model_1.staging"
    logs = bundle / "logs"
    logs.mkdir(parents=True)
    record = _record(
        node_role=NodeRole.WORKER,
        channel=LogChannel.ERROR,
        event="execution_failed",
        context=_CONTEXT,
        failure=_FAILURE,
    )

    async def append_records() -> None:
        """Write two records to the same attempt log."""
        await append_worker_attempt_error(bundle, record)
        await append_worker_attempt_error(bundle, record)

    asyncio.run(append_records())

    error_log = logs / "worker_error.log"
    assert tuple(logs.iterdir()) == (error_log,)
    lines = error_log.read_bytes().splitlines(keepends=True)
    assert [decode_structured_log_record(line) for line in lines] == [record, record]


@pytest.mark.parametrize(
    ("node_role", "channel", "failure", "message"),
    [
        (NodeRole.ROOT, LogChannel.ERROR, _FAILURE, "requires a worker error record"),
        (NodeRole.WORKER, LogChannel.RUNNING, _FAILURE, "requires a worker error record"),
        (NodeRole.WORKER, LogChannel.ERROR, None, "requires a failure with an attempt identity"),
    ],
)
def test_append_worker_attempt_error_rejects_non_attempt_errors(
    tmp_path: Path,
    node_role: NodeRole,
    channel: LogChannel,
    failure: FailureRecord | None,
    message: str,
) -> None:
    """Reject invalid routing before opening an error log."""
    record = _record(node_role=node_role, channel=channel, failure=failure)

    with pytest.raises(ValueError, match=message):
        asyncio.run(append_worker_attempt_error(tmp_path, record))

    assert list(tmp_path.iterdir()) == []
