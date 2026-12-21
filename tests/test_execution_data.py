"""Tests for reading synchronized execution samples."""

import asyncio
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from random import Random
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cocoonet import _execution_codec, _execution_data
from cocoonet._contracts.data import FoldRecord, SampleRecord
from cocoonet._contracts.execution import TaskKind
from cocoonet._contracts.failure import FailureScope, TraceContext
from cocoonet._contracts.identity import AttemptId, DatasetId, FailureId, FoldId, ModelId, ParentId, SampleId, WorkerId
from cocoonet._contracts.state import AttemptStatus
from cocoonet._storage.logging import decode_structured_log_record
from cocoonet._storage.paths import build_worker_storage_layout, worker_dataset_directory


@pytest.mark.parametrize("suffix", [".npy", ".npz"])
def test_read_file_backed_execution_sample_preserves_stored_array(tmp_path: Path, suffix: str) -> None:
    """Read a standalone array or select the requested member of a real archive."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    source = f"sample{suffix}"
    expected = np.array([[1, 2], [3, 4]], dtype=np.int16)
    if suffix == ".npy":
        np.save(dataset / source, expected)
    else:
        np.savez(dataset / source, other=np.zeros((1,)), selected=expected)

    sample = _execution_data.read_file_backed_execution_sample(layout, dataset_id, source, "selected")

    np.testing.assert_array_equal(sample, expected)
    assert sample.dtype == expected.dtype


def test_read_file_backed_execution_sample_rejects_missing_archive_key(tmp_path: Path) -> None:
    """Reject a missing label instead of selecting another array."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    np.savez(dataset / "sample.npz", other=np.array([1]))

    with pytest.raises(ValueError, match="has no array key"):
        _execution_data.read_file_backed_execution_sample(layout, dataset_id, "sample.npz", "missing")


def test_read_file_backed_execution_sample_rejects_pickled_array(tmp_path: Path) -> None:
    """Reject an object array that requires pickle during loading."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    np.save(dataset / "sample.npy", np.array(["object"], dtype=object))

    with pytest.raises(ValueError, match="allow_pickle=False"):
        _execution_data.read_file_backed_execution_sample(layout, dataset_id, "sample.npy", "sample")


def test_read_inline_execution_samples_preserves_requested_orders(tmp_path: Path) -> None:
    """Select samples by identity and emit features in the requested order."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    table = pa.table({"sample_id": ["3", "1", "2"], "x1": [30.0, 10.0, 20.0], "x2": [31.0, 11.0, 21.0]})
    pq.write_table(table, dataset / "shard.parquet")

    rows = _execution_data.read_inline_execution_samples(
        layout, dataset_id, "shard.parquet", (SampleId("2"), SampleId("1")), ("x2", "x1")
    )

    assert rows == ((21.0, 20.0), (11.0, 10.0))


@pytest.mark.parametrize(
    ("stored_ids", "stored_values", "message"),
    [
        (["2"], [2.0], "missing requested samples"),
        (["1", "1"], [1.0, 2.0], "duplicate sample"),
        (["1"], [None], "invalid feature values"),
    ],
)
def test_read_inline_execution_samples_rejects_invalid_rows(
    tmp_path: Path, stored_ids: list[str], stored_values: list[float | None], message: str
) -> None:
    """Reject missing, ambiguous, or invalid requested rows in a real shard."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    table = pa.table({"sample_id": stored_ids, "x1": pa.array(stored_values, type=pa.float32())})
    pq.write_table(table, dataset / "shard.parquet")

    with pytest.raises(ValueError, match=message):
        _execution_data.read_inline_execution_samples(layout, dataset_id, "shard.parquet", (SampleId("1"),), ("x1",))


def _worker_sample(sample_id: str, source: str) -> SampleRecord:
    """Build a synchronized sample record with a file reference."""
    return SampleRecord(
        sample_id=SampleId(sample_id),
        sample_label=f"sample_{sample_id}",
        group="group",
        train_mask=1,
        test_mask=1,
        target=0.0,
        sources=source,
    )


def test_read_execution_feature_matrix_preserves_order_across_shards(tmp_path: Path) -> None:
    """Batch each shard and assemble rows in the supplied population order."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    pq.write_table(pa.table({"sample_id": ["1", "3"], "x1": [10.0, 30.0]}), dataset / "a.parquet")
    pq.write_table(pa.table({"sample_id": ["2"], "x1": [20.0]}), dataset / "b.parquet")
    samples = (
        _worker_sample("3", "a.parquet"),
        _worker_sample("2", "b.parquet"),
        _worker_sample("1", "a.parquet"),
    )

    features = _execution_data.read_execution_feature_matrix(
        layout, dataset_id, samples, floating_precision="float32", feature_columns=("x1",)
    )

    np.testing.assert_array_equal(features, [[30.0], [20.0], [10.0]])
    assert features.dtype == np.dtype("float32")
    assert features.flags.c_contiguous


def test_read_execution_feature_matrix_stacks_numpy_samples(tmp_path: Path) -> None:
    """Keep sample dimensions when stacking file-backed arrays at the configured precision."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    np.save(dataset / "first.npy", np.array([[1], [2]]))
    np.savez(dataset / "second.npz", sample_2=np.array([[3], [4]]))
    samples = (_worker_sample("2", "second.npz"), _worker_sample("1", "first.npy"))

    features = _execution_data.read_execution_feature_matrix(layout, dataset_id, samples, floating_precision="float64")

    np.testing.assert_array_equal(features, [[[3.0], [4.0]], [[1.0], [2.0]]])
    assert features.dtype == np.dtype("float64")
    assert features.flags.c_contiguous


@pytest.mark.parametrize("max_chunk_bytes", [4, 8, 1024])
def test_iter_execution_feature_chunks_streams_inline_samples_with_exact_bytes(
    tmp_path: Path, max_chunk_bytes: int
) -> None:
    """Pack small inline samples or split larger spans while matching full matrix bytes."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    pq.write_table(
        pa.table({"sample_id": ["1", "2", "3"], "x1": [10.0, 20.0, 30.0], "x2": [11.0, 21.0, 31.0]}),
        dataset / "shard.parquet",
    )
    samples = (
        _worker_sample("3", "shard.parquet"),
        _worker_sample("1", "shard.parquet"),
        _worker_sample("2", "shard.parquet"),
    )
    expected = _execution_data.read_execution_feature_matrix(
        layout, dataset_id, samples, floating_precision="float32", feature_columns=("x1", "x2")
    )

    chunks = list(
        _execution_data.iter_execution_feature_chunks(
            layout,
            dataset_id,
            samples,
            floating_precision="float32",
            max_chunk_bytes=max_chunk_bytes,
            feature_columns=("x1", "x2"),
        )
    )

    assert all(isinstance(chunk, memoryview) and chunk.c_contiguous for chunk in chunks)
    assert all(1 <= len(chunk) <= max_chunk_bytes for chunk in chunks)
    if max_chunk_bytes == 1024:
        assert len(chunks) == 1
    assert b"".join(chunks) == expected.tobytes(order="C")


@pytest.mark.parametrize("max_chunk_bytes", [10, 16, 1024])
def test_iter_execution_feature_chunks_streams_file_backed_and_oversized_samples(
    tmp_path: Path, max_chunk_bytes: int
) -> None:
    """Pack small NumPy samples and slice oversized samples without exceeding the chunk budget."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    np.save(dataset / "a.npy", np.array([[1, 2], [3, 4]], dtype=np.int16))
    np.save(dataset / "b.npy", np.array([[5, 6], [7, 8]], dtype=np.int16))
    np.savez(dataset / "c.npz", sample_3=np.array([[9, 10], [11, 12]], dtype=np.int16))
    samples = (
        _worker_sample("3", "c.npz"),
        _worker_sample("1", "a.npy"),
        _worker_sample("2", "b.npy"),
    )
    expected = _execution_data.read_execution_feature_matrix(layout, dataset_id, samples, floating_precision="float32")

    chunks = list(
        _execution_data.iter_execution_feature_chunks(
            layout, dataset_id, samples, floating_precision="float32", max_chunk_bytes=max_chunk_bytes
        )
    )

    assert all(isinstance(chunk, memoryview) and chunk.c_contiguous for chunk in chunks)
    assert all(1 <= len(chunk) <= max_chunk_bytes for chunk in chunks)
    if max_chunk_bytes == 1024:
        assert len(chunks) == 1
    assert b"".join(chunks) == expected.tobytes(order="C")


def test_iter_execution_feature_chunks_validates_inputs_eagerly_and_checks_shapes(tmp_path: Path) -> None:
    """Reject invalid inputs before iteration and shape mismatches across file-backed batches."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    np.save(dataset / "a.npy", np.array([[1, 2]], dtype=np.float32))
    np.save(dataset / "b.npy", np.array([[1, 2, 3]], dtype=np.float32))
    sample_a = _worker_sample("1", "a.npy")
    sample_b = _worker_sample("2", "b.npy")

    with pytest.raises(ValueError, match="must contain samples"):
        _execution_data.iter_execution_feature_chunks(
            layout, dataset_id, (), floating_precision="float32", max_chunk_bytes=16
        )
    with pytest.raises(ValueError, match="max_chunk_bytes must be positive"):
        _execution_data.iter_execution_feature_chunks(
            layout, dataset_id, (sample_a,), floating_precision="float32", max_chunk_bytes=0
        )
    with pytest.raises(ValueError, match="synchronized file reference"):
        _execution_data.iter_execution_feature_chunks(
            layout,
            dataset_id,
            (replace(sample_a, sources=(np.float32(1.0),)),),
            floating_precision="float32",
            max_chunk_bytes=16,
        )

    stream = _execution_data.iter_execution_feature_chunks(
        layout, dataset_id, (sample_a, sample_b), floating_precision="float32", max_chunk_bytes=8
    )
    with pytest.raises(ValueError, match="shapes must match"):
        list(stream)


@pytest.mark.parametrize("task_kind", [TaskKind.REGRESSION, TaskKind.CLASSIFICATION])
@pytest.mark.parametrize("shuffle", [False, True])
def test_prepare_execution_inputs_shuffles_only_training(tmp_path: Path, task_kind: TaskKind, shuffle: bool) -> None:
    """Match EvaluationTask.get_sample_order when shuffling and preserve saved order when unshuffled."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    records: dict[SampleId, SampleRecord] = {}
    for value in range(1, 6):
        source = f"sample_{value}.npy"
        np.save(dataset / source, np.array([value]))
        record = _worker_sample(str(value), source)
        target = f"label_{value}" if task_kind is TaskKind.CLASSIFICATION else float(value * 10)
        records[record.sample_id] = replace(record, target=target)
    fold = FoldRecord(
        fold_id=FoldId("1"),
        training_sample_ids=(SampleId("1"), SampleId("2"), SampleId("3")),
        testing_sample_ids=(SampleId("5"), SampleId("4")),
    )

    (train_chunks, train_y), (test_chunks, test_y) = _execution_data.prepare_execution_inputs(
        layout,
        dataset_id,
        fold,
        records,
        task_kind=task_kind,
        floating_precision="float32",
        max_chunk_bytes=8,
        shuffle=shuffle,
        random_state=42 if shuffle else None,
    )

    train_parts = list(train_chunks)
    test_parts = list(test_chunks)
    assert all(1 <= len(chunk) <= 8 for chunk in (*train_parts, *test_parts))
    train_x = np.frombuffer(b"".join(train_parts), dtype=np.float32)
    test_x = np.frombuffer(b"".join(test_parts), dtype=np.float32)
    expected_train = [1, 2, 3]
    if shuffle:
        Random(42).shuffle(expected_train)
    np.testing.assert_array_equal(train_x, expected_train)
    np.testing.assert_array_equal(test_x, [5, 4])
    if task_kind is TaskKind.CLASSIFICATION:
        assert train_y == tuple(f"label_{value}" for value in expected_train)
        assert test_y == ("label_5", "label_4")
    else:
        assert isinstance(train_y, np.ndarray) and isinstance(test_y, np.ndarray)
        assert train_y.dtype == test_y.dtype == np.dtype("float64")
        np.testing.assert_array_equal(train_y, [value * 10.0 for value in expected_train])
        np.testing.assert_array_equal(test_y, [50.0, 40.0])


def test_prepare_execution_inputs_rejects_invalid_shuffle_seed(tmp_path: Path) -> None:
    """Require a nonnegative integer seed whenever training shuffling is requested."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    records = {
        SampleId("1"): _worker_sample("1", "train.npy"),
        SampleId("2"): _worker_sample("2", "test.npy"),
    }
    fold = FoldRecord(
        fold_id=FoldId("1"),
        training_sample_ids=(SampleId("1"),),
        testing_sample_ids=(SampleId("2"),),
    )

    for shuffle, seed in ((True, None), (True, -1), (False, -1)):
        with pytest.raises(ValueError, match="random_state"):
            _execution_data.prepare_execution_inputs(
                layout,
                dataset_id,
                fold,
                records,
                task_kind=TaskKind.REGRESSION,
                floating_precision="float32",
                max_chunk_bytes=16,
                shuffle=shuffle,
                random_state=seed,
            )


def test_prepare_execution_inputs_defers_feature_reads_until_consumed(tmp_path: Path) -> None:
    """Keep training and testing reads independent so testing files stay unread during training."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    np.save(dataset / "train.npy", np.array([1.0], dtype=np.float32))
    records = {
        SampleId("1"): _worker_sample("1", "train.npy"),
        SampleId("2"): _worker_sample("2", "missing_test.npy"),
    }
    fold = FoldRecord(
        fold_id=FoldId("1"),
        training_sample_ids=(SampleId("1"),),
        testing_sample_ids=(SampleId("2"),),
    )

    (train_chunks, _), (test_chunks, _) = _execution_data.prepare_execution_inputs(
        layout,
        dataset_id,
        fold,
        records,
        task_kind=TaskKind.REGRESSION,
        floating_precision="float32",
        max_chunk_bytes=16,
        shuffle=True,
        random_state=0,
    )

    np.testing.assert_array_equal(np.frombuffer(b"".join(train_chunks), dtype=np.float32), [1.0])
    with pytest.raises(FileNotFoundError):
        list(test_chunks)


def test_validate_regression_execution_outputs_preserves_order_and_precision() -> None:
    """Keep predictions aligned to the saved testing order at their supplied precision."""
    testing_ids = (SampleId("3"), SampleId("2"))
    fold = FoldRecord(fold_id=FoldId("1"), training_sample_ids=(SampleId("1"),), testing_sample_ids=testing_ids)
    values = np.array([3.5, 2.5], dtype=np.float32)

    predictions = _execution_data.validate_regression_execution_outputs(values, testing_ids, fold=fold)

    assert predictions.fold_id == fold.fold_id
    assert predictions.sample_ids == testing_ids
    assert predictions.values == (np.float32(3.5), np.float32(2.5))
    assert all(isinstance(value, np.float32) for value in predictions.values)
    assert predictions.failure_ids == ((), ())


@pytest.mark.parametrize(
    ("values", "sample_ids", "message"),
    [
        (np.array([[3.5, 2.5]]), (SampleId("3"), SampleId("2")), "one-dimensional"),
        (np.array([3.5]), (SampleId("3"), SampleId("2")), "values must contain 2 entries"),
        (np.array([2.5, 3.5]), (SampleId("2"), SampleId("3")), "must equal fold.testing_sample_ids"),
        (np.array([3.5, np.inf]), (SampleId("3"), SampleId("2")), "must be finite"),
    ],
)
def test_validate_regression_execution_outputs_rejects_invalid_reply(
    values: np.ndarray, sample_ids: tuple[SampleId, ...], message: str
) -> None:
    """Reject malformed vectors, reordered samples, and nonfinite predictions."""
    fold = FoldRecord(
        fold_id=FoldId("1"),
        training_sample_ids=(SampleId("1"),),
        testing_sample_ids=(SampleId("3"), SampleId("2")),
    )

    with pytest.raises(ValueError, match=message):
        _execution_data.validate_regression_execution_outputs(values, sample_ids, fold=fold)


def test_validate_classification_execution_outputs_preserves_axes_and_precision() -> None:
    """Keep predictions in saved sample and class order at their supplied precision."""
    testing_ids = (SampleId("3"), SampleId("2"))
    fold = FoldRecord(fold_id=FoldId("1"), training_sample_ids=(SampleId("1"),), testing_sample_ids=testing_ids)
    classes = ("dog", "cat")
    probabilities = np.array([[0.75, 0.25], [0.125, 0.875]], dtype=np.float32)

    predictions = _execution_data.validate_classification_execution_outputs(
        ("dog", "cat"), probabilities, testing_ids, classes, fold=fold, class_labels=classes
    )

    assert predictions.fold_id == fold.fold_id
    assert predictions.sample_ids == testing_ids
    assert predictions.class_labels == classes
    assert predictions.predicted_labels == ("dog", "cat")
    assert predictions.probabilities == ((0.75, 0.25), (0.125, 0.875))
    assert all(isinstance(value, np.float32) for row in predictions.probabilities for value in row)
    assert predictions.label_failure_ids == ((), ())
    assert predictions.probability_failure_ids == (((), ()), ((), ()))


@pytest.mark.parametrize(
    ("probabilities", "sample_ids", "reply_classes", "error", "message"),
    [
        (np.array([0.75, 0.25]), ("3", "2"), ("dog", "cat"), ValueError, "two-dimensional"),
        (np.array([[0.75], [0.25]]), ("3", "2"), ("dog", "cat"), ValueError, "2 class entries"),
        (np.ones((2, 2), dtype=np.int64), ("3", "2"), ("dog", "cat"), TypeError, r"probabilities\.dtype"),
        (np.full((2, 2), 0.5), ("2", "3"), ("dog", "cat"), ValueError, "must equal fold.testing_sample_ids"),
        (np.full((2, 2), 0.5), ("3", "2"), ("cat", "dog"), ValueError, "must equal class_labels"),
        (np.array([[1.25, 0.25], [0.25, 0.75]]), ("3", "2"), ("dog", "cat"), ValueError, r"within \[0, 1\]"),
    ],
)
def test_validate_classification_execution_outputs_rejects_invalid_reply(
    probabilities: np.ndarray,
    sample_ids: tuple[str, str],
    reply_classes: tuple[str, str],
    error: type[Exception],
    message: str,
) -> None:
    """Reject invalid probability matrices and mismatched reply coordinates."""
    fold = FoldRecord(
        fold_id=FoldId("1"), training_sample_ids=(SampleId("1"),), testing_sample_ids=(SampleId("3"), SampleId("2"))
    )

    with pytest.raises(error, match=message):
        _execution_data.validate_classification_execution_outputs(
            ("dog", "cat"),
            probabilities,
            tuple(SampleId(sample_id) for sample_id in sample_ids),
            reply_classes,
            fold=fold,
            class_labels=("dog", "cat"),
        )


def test_classify_execution_failure_keeps_sandbox_violation_scientific() -> None:
    """Record a sandbox violation as a fit or prediction failure."""
    assert _execution_data.classify_execution_failure("sandbox_violation") == (FailureScope.FIT_PREDICTION, None)


def test_classify_execution_failure_marks_boundary_crash_as_attempt_failed() -> None:
    """Mark unexpected loss of the boundary as an operational attempt failure."""
    assert _execution_data.classify_execution_failure("boundary_crash") == (
        FailureScope.WORKER_PROCESS,
        AttemptStatus.ATTEMPT_FAILED,
    )


@pytest.mark.parametrize(
    ("kind", "scope", "status"),
    [
        ("sandbox_violation", FailureScope.FIT_PREDICTION, None),
        ("boundary_crash", FailureScope.WORKER_PROCESS, AttemptStatus.ATTEMPT_FAILED),
    ],
)
def test_build_execution_failure_record_preserves_context_and_diagnostics(
    kind: Literal["sandbox_violation", "boundary_crash"], scope: FailureScope, status: AttemptStatus | None
) -> None:
    """Build a traceable record for each confirmed failure kind."""
    context = TraceContext(
        stage="prediction",
        parent_id=ParentId("0123456789abcdef"),
        model_id=ModelId("1"),
        attempt_id=AttemptId("1"),
        worker_id=WorkerId("worker"),
        fold_id=FoldId("2"),
    )

    record, attempt_status = _execution_data.build_execution_failure_record(
        kind,
        failure_id=FailureId("failure-1"),
        context=context,
        exception_type="RuntimeError",
        message="Execution stopped.",
        traceback="Captured traceback",
    )

    assert record.scope is scope
    assert record.failure_id == FailureId("failure-1")
    assert record.context == context
    assert record.exception_type == "RuntimeError"
    assert record.message == "Execution stopped."
    assert record.traceback == "Captured traceback"
    assert attempt_status is status


def test_build_execution_failure_record_rejects_missing_attempt_context() -> None:
    """Require attempt identity for a scientific failure record."""
    with pytest.raises(ValueError, match=r"requires context\.attempt_id"):
        _execution_data.build_execution_failure_record(
            "sandbox_violation",
            failure_id=FailureId("failure-1"),
            context=TraceContext(stage="prediction"),
            exception_type="SandboxViolation",
            message="Execution violated the sandbox policy.",
        )


def test_decode_regression_execution_reply_uses_saved_order_and_reply_precision() -> None:
    """Decode one framed prediction vector and attach the host's testing identities."""
    testing_ids = (SampleId("3"), SampleId("2"))
    fold = FoldRecord(fold_id=FoldId("1"), training_sample_ids=(SampleId("1"),), testing_sample_ids=testing_ids)
    values = np.array([3.5, 2.5], dtype=np.float32)
    frame = _execution_codec.encode_execution_message(
        {"floating_precision": "float32"}, (memoryview(values),), 256, 512
    )
    metadata, buffers = _execution_codec.decode_execution_message(frame, 256)

    predictions = _execution_data.decode_regression_execution_reply(metadata, buffers, fold=fold)

    assert predictions.fold_id == fold.fold_id
    assert predictions.sample_ids == testing_ids
    assert predictions.values == (np.float32(3.5), np.float32(2.5))
    assert all(isinstance(value, np.float32) for value in predictions.values)


@pytest.mark.parametrize(
    ("precision", "values", "message"),
    [
        ("object", [3.5, 2.5], "supported floating_precision"),
        ("float32", [3.5], "values must contain 2 entries"),
        ("float32", [3.5, np.inf], "must be finite"),
    ],
)
def test_decode_regression_execution_reply_rejects_invalid_values(
    precision: str, values: list[float], message: str
) -> None:
    """Reject unsupported types and predictions that fail the saved fold contract."""
    fold = FoldRecord(
        fold_id=FoldId("1"), training_sample_ids=(SampleId("1"),), testing_sample_ids=(SampleId("3"), SampleId("2"))
    )
    buffer = memoryview(np.array(values, dtype=np.float32))

    with pytest.raises(ValueError, match=message):
        _execution_data.decode_regression_execution_reply({"floating_precision": precision}, (buffer,), fold=fold)


def test_decode_classification_execution_reply_preserves_axes_and_precision() -> None:
    """Decode framed labels and probabilities in the saved test and class order."""
    testing_ids = (SampleId("3"), SampleId("2"))
    fold = FoldRecord(fold_id=FoldId("1"), training_sample_ids=(SampleId("1"),), testing_sample_ids=testing_ids)
    classes = ("dog", "cat")
    probabilities = np.array([[0.75, 0.25], [0.125, 0.875]], dtype=np.float32)
    frame = _execution_codec.encode_execution_message(
        {"floating_precision": "float32", "predicted_labels": ["dog", "cat"], "class_labels": ["dog", "cat"]},
        (memoryview(probabilities),),
        256,
        512,
    )
    metadata, buffers = _execution_codec.decode_execution_message(frame, 256)

    predictions = _execution_data.decode_classification_execution_reply(
        metadata, buffers, fold=fold, class_labels=classes
    )

    assert predictions.fold_id == fold.fold_id
    assert predictions.sample_ids == testing_ids
    assert predictions.class_labels == classes
    assert predictions.predicted_labels == ("dog", "cat")
    assert predictions.probabilities == ((0.75, 0.25), (0.125, 0.875))
    assert all(isinstance(value, np.float32) for row in predictions.probabilities for value in row)


@pytest.mark.parametrize(
    ("reply_classes", "probabilities", "message"),
    [
        (["cat", "dog"], [[0.75, 0.25], [0.125, 0.875]], "must equal class_labels"),
        (["dog", "cat"], [[0.75, 0.25]], "reshape"),
    ],
)
def test_decode_classification_execution_reply_rejects_invalid_probabilities(
    reply_classes: list[str], probabilities: list[list[float]], message: str
) -> None:
    """Reject reordered probability columns and a buffer with missing rows."""
    fold = FoldRecord(
        fold_id=FoldId("1"), training_sample_ids=(SampleId("1"),), testing_sample_ids=(SampleId("3"), SampleId("2"))
    )
    metadata: dict[str, object] = {
        "floating_precision": "float32",
        "predicted_labels": ["dog", "cat"],
        "class_labels": reply_classes,
    }
    buffer = memoryview(np.array(probabilities, dtype=np.float32))

    with pytest.raises(ValueError, match=message):
        _execution_data.decode_classification_execution_reply(
            metadata, (buffer,), fold=fold, class_labels=("dog", "cat")
        )


def test_iter_execution_feature_batches_preserves_shape_and_lazy_reads(tmp_path: Path) -> None:
    """Expose sample dimensions while reading each file-backed batch on demand."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    records = (_worker_sample("1", "first.npy"), _worker_sample("2", "second.npy"))
    batches = _execution_data._iter_execution_feature_batches(
        layout,
        dataset_id,
        records,
        floating_precision="float32",
        max_chunk_bytes=16,
        feature_columns=(),
    )

    first_expected = np.array([[1, 2], [3, 4]], dtype=np.int16)
    np.save(dataset / "first.npy", first_expected)
    first = next(batches)
    assert first.shape == (1, 2, 2)
    assert first.dtype == np.dtype("float32")
    np.testing.assert_array_equal(first[0], first_expected)

    second_expected = np.array([[5, 6], [7, 8]], dtype=np.int16)
    np.save(dataset / "second.npy", second_expected)
    np.testing.assert_array_equal(next(batches)[0], second_expected)
    assert list(batches) == []


def test_open_execution_feature_chunks_preserves_first_batch_and_laziness() -> None:
    """Discover the full shape while leaving the second batch unread."""
    first = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    second = np.arange(8, 12, dtype=np.float32).reshape(1, 2, 2)
    batches_read: list[int] = []

    def read_batches() -> Iterator[np.ndarray]:
        """Yield two ordered batches and record when each is read."""
        batches_read.append(1)
        yield first
        batches_read.append(2)
        yield second

    shape, chunks = _execution_data.open_execution_feature_chunks(read_batches(), sample_count=3, max_chunk_bytes=12)

    assert shape == (3, 2, 2)
    assert batches_read == [1]
    initial = next(chunks)
    assert batches_read == [1]

    remainder = tuple(chunks)
    assert batches_read == [1, 2]
    assert all(1 <= chunk.nbytes <= 12 for chunk in (initial, *remainder))
    assert b"".join((initial, *remainder)) == first.tobytes() + second.tobytes()


def test_open_execution_feature_population_keeps_later_files_lazy(tmp_path: Path) -> None:
    """Read the first synchronized file for shape and leave the second file deferred."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    records = (_worker_sample("1", "first.npy"), _worker_sample("2", "second.npy"))
    first = np.arange(4, dtype=np.float32).reshape(2, 2)
    second = np.arange(4, 8, dtype=np.float32).reshape(2, 2)
    np.save(dataset / "first.npy", first)

    shape, chunks = _execution_data.open_execution_feature_population(
        layout, dataset_id, records, floating_precision="float32", max_chunk_bytes=12
    )
    assert shape == (2, 2, 2)
    initial = next(chunks)
    assert bytes(initial) == first.tobytes()[:12]

    np.save(dataset / "second.npy", second)
    remainder = tuple(chunks)
    assert all(1 <= chunk.nbytes <= 12 for chunk in (initial, *remainder))
    assert b"".join((initial, *remainder)) == first.tobytes() + second.tobytes()


def test_open_execution_feature_population_reshapes_inline_features_to_configured_shape(tmp_path: Path) -> None:
    """Reshape inline Parquet features to configured tensor dimensions and reject mismatches."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "sample_id": ["1", "2"],
                "x1": [1.0, 5.0],
                "x2": [2.0, 6.0],
                "x3": [3.0, 7.0],
                "x4": [4.0, 8.0],
            }
        ),
        dataset / "shard.parquet",
    )
    records = (_worker_sample("1", "shard.parquet"), _worker_sample("2", "shard.parquet"))
    columns = ("x1", "x2", "x3", "x4")

    pop_shape, chunks = _execution_data.open_execution_feature_population(
        layout,
        dataset_id,
        records,
        floating_precision="float32",
        max_chunk_bytes=16,
        feature_columns=columns,
        shape=(2, 2),
    )

    assert pop_shape == (2, 2, 2)
    restored = np.frombuffer(b"".join(chunks), dtype=np.float32).reshape(pop_shape)
    np.testing.assert_array_equal(restored, [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])

    with pytest.raises(ValueError, match="Product of configured shape"):
        _execution_data.open_execution_feature_population(
            layout,
            dataset_id,
            records,
            floating_precision="float32",
            max_chunk_bytes=16,
            feature_columns=columns,
            shape=(3, 2),
        )


def test_prepare_execution_fold_populations_opens_training_and_testing_separately(tmp_path: Path) -> None:
    """Open each feature shape on demand and preserve feature-target alignment."""
    layout = build_worker_storage_layout(tmp_path / "worker")
    dataset_id = DatasetId("0123456789ab")
    dataset = worker_dataset_directory(layout, dataset_id)
    dataset.mkdir(parents=True)
    records = {
        SampleId("1"): replace(_worker_sample("1", "one.npy"), target=10.0),
        SampleId("2"): replace(_worker_sample("2", "two.npy"), target=20.0),
        SampleId("3"): replace(_worker_sample("3", "three.npy"), target=30.0),
    }
    fold = FoldRecord(
        fold_id=FoldId("1"),
        training_sample_ids=(SampleId("1"), SampleId("2")),
        testing_sample_ids=(SampleId("3"),),
    )
    (open_train, train_y), (open_test, test_y) = _execution_data.prepare_execution_fold_populations(
        layout,
        dataset_id,
        fold,
        records,
        task_kind=TaskKind.REGRESSION,
        floating_precision="float32",
        max_chunk_bytes=4,
        shuffle=True,
        random_state=42,
    )

    np.save(dataset / "one.npy", np.array([1.0], dtype=np.float32))
    np.save(dataset / "two.npy", np.array([2.0], dtype=np.float32))
    train_shape, train_chunks = open_train()
    train_values = [1.0, 2.0]
    Random(42).shuffle(train_values)
    assert train_shape == (2, 1)
    np.testing.assert_array_equal(np.frombuffer(b"".join(train_chunks), dtype=np.float32), train_values)
    np.testing.assert_array_equal(train_y, [value * 10.0 for value in train_values])

    np.save(dataset / "three.npy", np.array([3.0], dtype=np.float32))
    test_shape, test_chunks = open_test()
    assert test_shape == (1, 1)
    np.testing.assert_array_equal(np.frombuffer(b"".join(test_chunks), dtype=np.float32), [3.0])
    np.testing.assert_array_equal(test_y, [30.0])


@pytest.mark.parametrize("message", ["Boundary ended before replying.", ""])
def test_capture_execution_failure_record_preserves_chained_traceback(message: str) -> None:
    """Preserve exception evidence and provide a message for an empty exception."""
    context = TraceContext(stage="prediction", worker_id=WorkerId("worker"))
    with pytest.raises(EOFError) as caught:
        try:
            raise OSError("Session stream closed.")
        except OSError as cause:
            raise EOFError(message) from cause

    record, status = _execution_data.capture_execution_failure_record(
        "boundary_crash", caught.value, failure_id=FailureId("failure-1"), context=context
    )

    assert record.context == context
    assert record.scope is FailureScope.WORKER_PROCESS
    assert record.exception_type == "EOFError"
    assert record.message == (message or "EOFError")
    assert "Traceback (most recent call last):" in record.traceback
    assert "OSError: Session stream closed." in record.traceback
    assert "direct cause" in record.traceback
    assert record.traceback.rstrip().endswith(f"EOFError: {message}" if message else "EOFError")
    assert status is AttemptStatus.ATTEMPT_FAILED


@pytest.mark.parametrize(
    ("kind", "scope", "expected_status"),
    [
        ("sandbox_violation", FailureScope.FIT_PREDICTION, None),
        ("boundary_crash", FailureScope.WORKER_PROCESS, AttemptStatus.ATTEMPT_FAILED),
    ],
)
def test_log_execution_failure_records_confirmed_failure_in_attempt_bundle(
    tmp_path: Path,
    kind: Literal["sandbox_violation", "boundary_crash"],
    scope: FailureScope,
    expected_status: AttemptStatus | None,
) -> None:
    """Persist the captured failure and return its classified status."""
    bundle = tmp_path / "model_1.staging"
    logs = bundle / "logs"
    logs.mkdir(parents=True)
    context = TraceContext(
        stage="prediction",
        parent_id=ParentId("0123456789abcdef"),
        model_id=ModelId("1"),
        attempt_id=AttemptId("1"),
        worker_id=WorkerId("worker"),
        fold_id=FoldId("2"),
    )
    with pytest.raises(RuntimeError, match="Execution stopped") as caught:
        raise RuntimeError("Execution stopped.")

    failure, status = asyncio.run(
        _execution_data.log_execution_failure(
            bundle, kind, caught.value, failure_id=FailureId("failure-1"), context=context
        )
    )

    assert failure.scope is scope
    assert failure.context == context
    assert "RuntimeError: Execution stopped." in failure.traceback
    assert status is expected_status
    record = decode_structured_log_record((logs / "worker_error.log").read_bytes())
    assert record.event == "execution_failed"
    assert record.failure == failure
    assert record.context == context
    assert record.attributes == (("failure_kind", kind),)


def test_fit_prepared_execution_fold_accepts_numpy_str_classification_labels() -> None:
    """Normalize np.str_ ScalarLabel targets to plain strings before JSON codec encoding."""
    captured_targets: list[object] = []

    async def exchange(request: bytes) -> bytes:
        """Capture decoded classification targets from the encoded fit request."""
        metadata, _ = _execution_codec.decode_execution_message(request, 256)
        captured_targets.append(metadata["targets"])
        return _execution_codec.encode_execution_message({"fit_handle": "fit-1"}, (), 256, 512)

    features = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    labels = (np.str_("cat"), np.str_("dog"))
    fit_handle = asyncio.run(
        _execution_data.fit_prepared_execution_fold(
            exchange,
            "model-1",
            features.shape,
            iter((memoryview(features).cast("B"),)),
            labels,
            floating_precision="float32",
            max_chunk_bytes=64,
            max_header_bytes=256,
            max_payload_bytes=512,
        )
    )

    assert fit_handle == "fit-1"
    assert captured_targets == [["cat", "dog"]]
    first_targets = captured_targets[0]
    assert isinstance(first_targets, list)
    assert all(type(item) is str for item in first_targets)
