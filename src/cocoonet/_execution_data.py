"""Host-side reads of synchronized data for model execution."""

from asyncio import to_thread
from collections.abc import Awaitable, Callable, Generator, Iterator, Mapping
from functools import partial
from itertools import chain, islice
from math import prod
from pathlib import Path
from random import Random
from time import time_ns
from traceback import format_exception
from typing import Literal

import numpy as np
import pyarrow.parquet as pq
from numpy.lib.npyio import NpzFile
from numpy.typing import NDArray

from cocoonet._contracts.data import FoldRecord, SampleRecord
from cocoonet._contracts.execution import ConfirmedBoundaryFaultError, ModelFamily, TaskKind
from cocoonet._contracts.failure import FailureRecord, FailureScope, TraceContext, validate_failure_record
from cocoonet._contracts.identity import DatasetId, FailureId, ModelId, ParentId, SampleId, ScalarLabel
from cocoonet._contracts.prediction import (
    ClassificationPredictions,
    RegressionPredictions,
    validate_classification_predictions,
    validate_regression_predictions,
)
from cocoonet._contracts.state import AttemptStatus
from cocoonet._dataset import FloatingPrecision
from cocoonet._execution_codec import (
    _JsonValue,
    decode_execution_message,
    encode_execution_message,
    execution_inline_buffer_budget,
)
from cocoonet._storage.logging import LogChannel, StructuredLogRecord, append_worker_attempt_error
from cocoonet._storage.metadata import NodeRole
from cocoonet._storage.paths import WorkerStorageLayout, resolve_worker_dataset_source, worker_trusted_model_path
from cocoonet._type_validation import validate_args

type _ExecutionTargets = NDArray[np.float64] | tuple[ScalarLabel, ...]
type _ExecutionPopulation = tuple[Iterator[memoryview], _ExecutionTargets]
type _DeferredExecutionPopulation = tuple[Callable[[], tuple[tuple[int, ...], Iterator[memoryview]]], _ExecutionTargets]


class ExecutionOperationError(RuntimeError):
    """Carry a structured operation exception returned by the isolated boundary.

    Parameters
    ----------
    exception_type : str
        Remote exception class name reported by the isolated session.
    message : str
        Remote exception message reported by the isolated session.
    remote_traceback : str, default=""
        Formatted traceback captured inside the isolated session, when available.

    Notes
    -----
    Distinguishes structured model or operation errors inside a live session
    from confirmed container crashes and sandbox violations.

    Node usage scope: Worker - Surfaces in-boundary operation failures on the host.
    """

    def __init__(self, exception_type: str, message: str, remote_traceback: str = "") -> None:
        """Store structured remote exception diagnostics."""
        super().__init__(f"{exception_type}: {message}")
        self.exception_type = exception_type
        self.remote_message = message
        self.remote_traceback = remote_traceback


def _raise_if_execution_error(metadata: dict[str, object]) -> None:
    """Raise ExecutionOperationError if a boundary reply carries a structured error."""
    if set(metadata) != {"error"}:
        return
    detail = metadata["error"]
    if not isinstance(detail, dict):
        raise ValueError("Execution error reply must contain an error object.")
    exception_type = detail.get("exception_type")
    message = detail.get("message", exception_type)
    remote_traceback = detail.get("traceback", "")
    if (
        not isinstance(exception_type, str)
        or not exception_type
        or not isinstance(message, str)
        or not isinstance(remote_traceback, str)
    ):
        raise ValueError("Execution error reply fields must be strings.")
    raise ExecutionOperationError(exception_type, message, remote_traceback)


def _validate_execution_feature_shape(feature_columns: tuple[str, ...], shape: tuple[int, ...] | None) -> None:
    """Validate an optional per-sample feature shape against inline columns."""
    if shape is None:
        return
    if not shape or any(dimension < 1 for dimension in shape):
        raise ValueError("Execution feature shape must be a nonempty tuple of positive dimensions.")
    if feature_columns and prod(shape) != len(feature_columns):
        raise ValueError(
            f"Product of configured shape {shape!r} must equal feature_columns length {len(feature_columns)}."
        )


def read_file_backed_execution_sample(
    layout: WorkerStorageLayout,
    dataset_id: DatasetId,
    source: str,
    sample_label: str,
    /,
) -> NDArray[np.generic]:
    """Read one synchronized NumPy sample for model execution.

    Parameters
    ----------
    layout : WorkerStorageLayout
        Worker storage layout containing the synchronized dataset.
    dataset_id : DatasetId
        Identifier of the dataset containing the sample.
    source : str
        Relative path to the sample's .npy file or .npz archive.
    sample_label : str
        Array key for an .npz sample. An .npy file contains one array.

    Returns
    -------
    numpy.ndarray
        Selected sample in its stored shape and dtype.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If source resolution or NumPy loading rejects the input, the
        format differs from the extension, or the archive key is invalid.
    StorageError
        If the operating system cannot resolve the managed source path.
    OSError
        If the resolved file cannot be opened or read.

    Notes
    -----
    Load with pickling disabled. Fold assembly owns feature shape checks
    and conversion to the configured execution precision.

    Node usage scope: Worker - Reads synchronized samples on the worker host.
    """
    path = resolve_worker_dataset_source(layout, dataset_id, source)
    suffix = Path(source).suffix.lower()
    if suffix not in (".npy", ".npz"):
        raise ValueError(f"Unsupported NumPy sample extension {suffix!r}.")

    # Keep an archive open only while resolving and reading its selected array.
    loaded: object = np.load(path, allow_pickle=False)
    if isinstance(loaded, NpzFile):
        with loaded:
            if suffix != ".npz":
                raise ValueError(f"Expected a NumPy .npy array: {source!r}.")
            if sample_label not in loaded.files:
                raise ValueError(f"NumPy archive {source!r} has no array key {sample_label!r}.")
            sample = loaded[sample_label]
            if not isinstance(sample, np.ndarray):
                raise ValueError(f"NumPy archive key {sample_label!r} in {source!r} is not an array.")
            return sample

    if suffix == ".npy" and isinstance(loaded, np.ndarray):
        return loaded
    raise ValueError(f"Expected a NumPy {suffix} sample: {source!r}.")


def read_inline_execution_samples(
    layout: WorkerStorageLayout,
    dataset_id: DatasetId,
    source: str,
    sample_ids: tuple[SampleId, ...],
    feature_columns: tuple[str, ...],
    /,
) -> tuple[tuple[float, ...], ...]:
    """Read selected feature rows from one synchronized inline Parquet shard.

    Parameters
    ----------
    layout : WorkerStorageLayout
        Worker storage layout containing the synchronized dataset.
    dataset_id : DatasetId
        Identifier of the dataset containing the shard.
    source : str
        Relative path to the synchronized Parquet shard.
    sample_ids : tuple of SampleId
        Requested sample identifiers in the desired output order.
    feature_columns : tuple of str
        Feature column names in the configured feature order.

    Returns
    -------
    tuple of tuple of float
        Feature rows in the requested sample and column order.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If source resolution rejects the input or a requested sample
        is missing, duplicated in the shard, or has invalid feature values.
    StorageError
        If the operating system cannot resolve the managed source path.
    OSError
        If the resolved file cannot be opened or read.

    Notes
    -----
    Read the requested rows together so each shard can serve several
    samples in one call. Fold assembly owns conversion to the configured
    execution precision. Parquet read errors propagate to the caller.

    Node usage scope: Worker - Reads inline feature rows on the worker host.
    """
    if not sample_ids:
        return ()

    path = resolve_worker_dataset_source(layout, dataset_id, source)
    table = pq.read_table(
        path, columns=["sample_id", *feature_columns], filters=[("sample_id", "in", list(sample_ids))]
    )

    # Index the filtered rows by identity because shard order may differ from fold order.
    features_by_id: dict[str, tuple[float, ...]] = {}
    for row in table.to_pylist():
        sample_id = row["sample_id"]
        if sample_id in features_by_id:
            raise ValueError(f"Inline shard {source!r} contains duplicate sample {sample_id!r}.")
        values = tuple(row[column] for column in feature_columns)
        if not all(isinstance(value, float) for value in values):
            raise ValueError(f"Inline shard {source!r} has invalid feature values for sample {sample_id!r}.")
        features_by_id[sample_id] = values

    missing = tuple(sample_id for sample_id in sample_ids if sample_id not in features_by_id)
    if missing:
        raise ValueError(f"Inline shard {source!r} is missing requested samples {missing!r}.")
    return tuple(features_by_id[sample_id] for sample_id in sample_ids)


def read_execution_feature_matrix(
    layout: WorkerStorageLayout,
    dataset_id: DatasetId,
    samples: tuple[SampleRecord, ...],
    *,
    floating_precision: FloatingPrecision,
    feature_columns: tuple[str, ...] = (),
    shape: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    """Read one ordered population into a contiguous execution feature array.

    Parameters
    ----------
    layout : WorkerStorageLayout
        Worker storage layout containing the synchronized dataset.
    dataset_id : DatasetId
        Identifier of the dataset containing the samples.
    samples : tuple of SampleRecord
        Nonempty ordered worker sample records with synchronized file references.
    floating_precision : FloatingPrecision
        Floating-point dtype for the output array.
    feature_columns : tuple of str, default=()
        Ordered feature columns for inline Parquet samples. An empty tuple
        selects file-backed NumPy samples.
    shape : tuple of int or None, default=None
        Target per-sample shape. Reshapes inline feature rows when supplied
        and verifies file-backed sample shapes.

    Returns
    -------
    numpy.ndarray
        C-contiguous array with samples on the first axis in input order.

    Raises
    ------
    ValueError
        If samples are empty, ``shape`` is invalid or mismatched, a source is
        not a synchronized file reference, or features cannot be stacked at
        the requested precision.

    Notes
    -----
    Read each selected inline shard once per population. Source-read
    errors propagate to the caller. The caller chooses the population
    and its order before invoking this function.

    Node usage scope: Worker - Assembles a population's features on the worker host.
    """
    if not samples:
        raise ValueError("An execution feature population must contain samples.")
    _validate_execution_feature_shape(feature_columns, shape)

    rows: dict[int, NDArray[np.generic] | tuple[float, ...]] = {}
    shards: dict[str, list[tuple[int, SampleId]]] = {}
    # Record original positions so batching by shard cannot reorder samples.
    for index, sample in enumerate(samples):
        source = sample.sources
        if not isinstance(source, str):
            raise ValueError(f"Execution sample {sample.sample_id!r} requires a synchronized file reference.")
        if feature_columns:
            shards.setdefault(source, []).append((index, sample.sample_id))
        else:
            rows[index] = read_file_backed_execution_sample(layout, dataset_id, source, str(sample.sample_label))

    for source, members in shards.items():
        sample_ids = tuple(sample_id for _, sample_id in members)
        shard_rows = read_inline_execution_samples(layout, dataset_id, source, sample_ids, feature_columns)
        for (index, _), row in zip(members, shard_rows, strict=True):
            rows[index] = row

    matrix = np.asarray([rows[index] for index in range(len(samples))], dtype=floating_precision, order="C")
    if shape is not None:
        if feature_columns:
            return matrix.reshape((len(samples), *shape))
        if matrix.shape[1:] != shape:
            raise ValueError(f"Execution sample shapes {matrix.shape[1:]!r} do not match configured shape {shape!r}.")
    return matrix


def iter_execution_feature_chunks(
    layout: WorkerStorageLayout,
    dataset_id: DatasetId,
    samples: tuple[SampleRecord, ...],
    *,
    floating_precision: FloatingPrecision,
    max_chunk_bytes: int,
    feature_columns: tuple[str, ...] = (),
    shape: tuple[int, ...] | None = None,
) -> Iterator[memoryview]:
    """Lazily yield byte-bounded contiguous feature chunks for one population.

    Parameters
    ----------
    layout : WorkerStorageLayout
        Worker storage layout containing the synchronized dataset.
    dataset_id : DatasetId
        Identifier of the dataset containing the samples.
    samples : tuple of SampleRecord
        Nonempty ordered worker sample records with synchronized file references.
    floating_precision : FloatingPrecision
        Floating-point dtype for the streamed feature bytes.
    max_chunk_bytes : int
        Positive byte upper bound for each yielded chunk.
    feature_columns : tuple of str, default=()
        Ordered feature columns for inline Parquet samples. An empty tuple
        selects file-backed NumPy samples.
    shape : tuple of int or None, default=None
        Target per-sample shape. Reshapes inline feature rows when supplied
        and verifies file-backed sample shapes.

    Returns
    -------
    Iterator of memoryview
        One-dimensional C-contiguous byte views whose concatenation matches
        the population's contiguous feature matrix in input order.

    Raises
    ------
    ValueError
        If samples are empty, ``max_chunk_bytes`` is nonpositive, ``shape``
        is invalid, a source is not a synchronized file reference, or sample
        shapes disagree.

    Notes
    -----
    Argument and source-reference checks run eagerly before returning the
    iterator; sample files are read lazily as chunks are consumed. Small
    samples are packed into chunks up to ``max_chunk_bytes``, and any single
    sample larger than ``max_chunk_bytes`` is sliced into bounded byte chunks.

    Node usage scope: Worker - Streams a population's features in bounded chunks on the host.
    """
    batches = _iter_execution_feature_batches(
        layout,
        dataset_id,
        samples,
        floating_precision=floating_precision,
        max_chunk_bytes=max_chunk_bytes,
        feature_columns=feature_columns,
        shape=shape,
    )
    return _chunk_execution_feature_batches(batches, max_chunk_bytes)


def _chunk_execution_feature_batches(
    batches: Iterator[NDArray[np.floating]], max_chunk_bytes: int
) -> Iterator[memoryview]:
    """Split each array into bounded contiguous byte views."""
    for batch in batches:
        raw = memoryview(batch).cast("B")
        for offset in range(0, len(raw), max_chunk_bytes):
            yield raw[offset : offset + max_chunk_bytes]


def open_execution_feature_chunks(
    batches: Iterator[NDArray[np.floating]],
    *,
    sample_count: int,
    max_chunk_bytes: int,
) -> tuple[tuple[int, ...], Iterator[memoryview]]:
    """Read the population shape and open its byte stream.

    Parameters
    ----------
    batches : iterator of numpy.ndarray
        Ordered contiguous feature batches with a leading sample axis
        and matching per-sample dimensions.
    sample_count : int
        Positive number of samples in the whole population.
    max_chunk_bytes : int
        Positive byte upper bound for each yielded chunk.

    Returns
    -------
    tuple
        Population shape and an iterator of contiguous feature bytes in
        the original batch order.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If a size is nonpositive or no first batch with a sample axis is available.

    Notes
    -----
    Only the first batch is read when this function opens the stream.
    Its bytes are yielded before any remaining batch is read.

    Node usage scope: Worker - Supplies the shape and byte stream needed for host-side execution transport.
    """
    if sample_count < 1 or max_chunk_bytes < 1:
        raise ValueError("sample_count and max_chunk_bytes must be positive.")

    first = next(batches, None)
    if first is None or not first.shape or first.shape[0] == 0:
        raise ValueError("An execution feature stream requires a nonempty first batch with a sample axis.")

    shape = (sample_count, *first.shape[1:])
    return shape, _chunk_execution_feature_batches(chain((first,), batches), max_chunk_bytes)


def open_execution_feature_population(
    layout: WorkerStorageLayout,
    dataset_id: DatasetId,
    samples: tuple[SampleRecord, ...],
    *,
    floating_precision: FloatingPrecision,
    max_chunk_bytes: int,
    feature_columns: tuple[str, ...] = (),
    shape: tuple[int, ...] | None = None,
) -> tuple[tuple[int, ...], Iterator[memoryview]]:
    """Open one synchronized feature population for execution transport.

    Parameters
    ----------
    layout : WorkerStorageLayout
        Worker layout containing the synchronized dataset.
    dataset_id : DatasetId
        Identifier of the dataset containing the samples.
    samples : tuple of SampleRecord
        Nonempty worker sample records in the intended execution order.
    floating_precision : FloatingPrecision
        Precision used to read the feature arrays.
    max_chunk_bytes : int
        Positive byte upper bound for each emitted chunk.
    feature_columns : tuple of str, optional
        Ordered inline Parquet columns. Empty selects file-backed samples.
    shape : tuple of int or None, default=None
        Target per-sample shape. Reshapes inline feature rows when supplied
        and verifies file-backed sample shapes.

    Returns
    -------
    tuple
        Full population shape and a lazy iterator of contiguous feature bytes.

    Raises
    ------
    ValueError
        If the population is empty, the chunk limit or shape is invalid, or
        the sample references or shapes are invalid.

    Notes
    -----
    Read the first batch to determine the sample dimensions. Open training
    and testing populations in sequence so their feature batches need not
    be held together.

    Node usage scope: Worker - Opens a sized feature stream on the worker host.
    """
    batches = _iter_execution_feature_batches(
        layout,
        dataset_id,
        samples,
        floating_precision=floating_precision,
        max_chunk_bytes=max_chunk_bytes,
        feature_columns=feature_columns,
        shape=shape,
    )
    return open_execution_feature_chunks(batches, sample_count=len(samples), max_chunk_bytes=max_chunk_bytes)


def _execution_feature_first_source(samples: tuple[SampleRecord, ...], max_chunk_bytes: int) -> str:
    """Validate population inputs before any feature read and return the first source."""
    if not samples:
        raise ValueError("An execution feature population must contain samples.")
    if max_chunk_bytes < 1:
        raise ValueError("max_chunk_bytes must be positive.")

    sources: list[str] = []
    for sample in samples:
        source = sample.sources
        if not isinstance(source, str):
            raise ValueError(f"Execution sample {sample.sample_id!r} requires a synchronized file reference.")
        sources.append(source)
    return sources[0]


def _iter_execution_feature_batches(
    layout: WorkerStorageLayout,
    dataset_id: DatasetId,
    samples: tuple[SampleRecord, ...],
    *,
    floating_precision: FloatingPrecision,
    max_chunk_bytes: int,
    feature_columns: tuple[str, ...],
    shape: tuple[int, ...] | None = None,
) -> Iterator[NDArray[np.floating]]:
    """Read ordered feature batches lazily while preserving their sample dimensions."""
    first_source = _execution_feature_first_source(samples, max_chunk_bytes)
    _validate_execution_feature_shape(feature_columns, shape)

    # Size batches by byte budget while keeping every sample intact.
    def _stream() -> Iterator[NDArray[np.floating]]:
        """Read one array batch at a time in input order."""
        dtype = np.dtype(floating_precision)
        if feature_columns:
            sample_bytes = len(feature_columns) * dtype.itemsize
            samples_per_chunk = max(1, max_chunk_bytes // max(1, sample_bytes))
            batches: Iterator[NDArray[np.floating]] = (
                read_execution_feature_matrix(
                    layout,
                    dataset_id,
                    samples[start : start + samples_per_chunk],
                    floating_precision=floating_precision,
                    feature_columns=feature_columns,
                    shape=shape,
                )
                for start in range(0, len(samples), samples_per_chunk)
            )
        else:
            first = np.asarray(
                read_file_backed_execution_sample(layout, dataset_id, first_source, str(samples[0].sample_label)),
                dtype=dtype,
                order="C",
            )
            if shape is not None and first.shape != shape:
                raise ValueError(f"Execution sample shapes {first.shape!r} do not match configured shape {shape!r}.")
            samples_per_chunk = max(1, max_chunk_bytes // max(1, first.nbytes))

            def _file_batches() -> Iterator[NDArray[np.floating]]:
                """Yield file-backed sample batches without re-reading the first sample."""
                tail_samples = samples[1:samples_per_chunk]
                if tail_samples:
                    tail = read_execution_feature_matrix(
                        layout, dataset_id, tail_samples, floating_precision=floating_precision, shape=shape
                    )
                    if tail.shape[1:] != first.shape:
                        raise ValueError("Execution sample shapes must match across the population.")
                    yield np.concatenate((first[np.newaxis], tail), axis=0)
                else:
                    yield first[np.newaxis]

                for start in range(samples_per_chunk, len(samples), samples_per_chunk):
                    batch = read_execution_feature_matrix(
                        layout,
                        dataset_id,
                        samples[start : start + samples_per_chunk],
                        floating_precision=floating_precision,
                        shape=shape,
                    )
                    if batch.shape[1:] != first.shape:
                        raise ValueError("Execution sample shapes must match across the population.")
                    yield batch

            batches = _file_batches()

        yield from batches

    return _stream()


def prepare_execution_inputs(
    layout: WorkerStorageLayout,
    dataset_id: DatasetId,
    fold: FoldRecord,
    samples: Mapping[SampleId, SampleRecord],
    *,
    task_kind: TaskKind,
    floating_precision: FloatingPrecision,
    max_chunk_bytes: int,
    shuffle: bool = False,
    random_state: int | None = None,
    feature_columns: tuple[str, ...] = (),
    shape: tuple[int, ...] | None = None,
) -> tuple[_ExecutionPopulation, _ExecutionPopulation]:
    """Prepare aligned training and testing streams for one fold.

    Parameters
    ----------
    layout : WorkerStorageLayout
        Worker storage layout containing the synchronized dataset.
    dataset_id : DatasetId
        Identifier of the dataset containing the fold's samples.
    fold : FoldRecord
        Saved training and testing memberships in their recorded order.
    samples : mapping of SampleId to SampleRecord
        Standardized worker records indexed by sample identity.
    task_kind : TaskKind
        Regression or classification target representation.
    floating_precision : FloatingPrecision
        Floating-point dtype for both streamed feature populations.
    max_chunk_bytes : int
        Positive byte upper bound for each yielded feature chunk.
    shuffle : bool, default=False
        Whether to deterministically shuffle training sample order.
    random_state : int or None, default=None
        Nonnegative seed for training order when ``shuffle`` is True.
    feature_columns : tuple of str, default=()
        Ordered columns for inline Parquet samples. Empty selects NumPy files.
    shape : tuple of int or None, default=None
        Target per-sample feature shape. Reshapes inline rows when supplied
        and verifies file-backed sample shapes.

    Returns
    -------
    tuple
        Training and testing populations, each as a pair of a lazy byte-chunk
        feature iterator and aligned targets. Regression targets are float64
        arrays. Classification targets are tuples of labels.

    Raises
    ------
    KeyError
        If a saved sample identity has no worker record.
    ValueError
        If a population is empty, ``max_chunk_bytes`` is nonpositive, shuffle
        seed settings are invalid, a target type disagrees with the task,
        ``shape`` is incompatible, or a source reference is invalid.

    Notes
    -----
    Use the same ordered records for features and targets. Only training
    membership is shuffled, using the same ``random.Random(random_state)``
    order as ``EvaluationTask.get_sample_order``. Feature files are read
    lazily as each population's iterator is consumed so training and testing
    arrays are not materialized simultaneously on the host.

    Node usage scope: Worker - Prepares lazy fold input streams on the worker host.
    """
    (training, train_y), (testing, test_y) = _prepare_execution_fold_targets(
        fold, samples, task_kind, shuffle=shuffle, random_state=random_state
    )

    train_x = iter_execution_feature_chunks(
        layout,
        dataset_id,
        training,
        floating_precision=floating_precision,
        max_chunk_bytes=max_chunk_bytes,
        feature_columns=feature_columns,
        shape=shape,
    )
    test_x = iter_execution_feature_chunks(
        layout,
        dataset_id,
        testing,
        floating_precision=floating_precision,
        max_chunk_bytes=max_chunk_bytes,
        feature_columns=feature_columns,
        shape=shape,
    )
    return (train_x, train_y), (test_x, test_y)


def prepare_execution_fold_populations(
    layout: WorkerStorageLayout,
    dataset_id: DatasetId,
    fold: FoldRecord,
    samples: Mapping[SampleId, SampleRecord],
    *,
    task_kind: TaskKind,
    floating_precision: FloatingPrecision,
    max_chunk_bytes: int,
    shuffle: bool = False,
    random_state: int | None = None,
    feature_columns: tuple[str, ...] = (),
    shape: tuple[int, ...] | None = None,
) -> tuple[_DeferredExecutionPopulation, _DeferredExecutionPopulation]:
    """Prepare aligned fold targets and deferred feature population openers.

    Parameters
    ----------
    layout : WorkerStorageLayout
        Worker storage layout containing the synchronized dataset.
    dataset_id : DatasetId
        Identifier of the dataset containing the fold's samples.
    fold : FoldRecord
        Saved training and testing memberships.
    samples : mapping of SampleId to SampleRecord
        Worker records indexed by sample identity.
    task_kind : TaskKind
        Regression or classification target representation.
    floating_precision : FloatingPrecision
        Precision used to read both feature populations.
    max_chunk_bytes : int
        Positive byte upper bound for each emitted chunk.
    shuffle : bool, default=False
        Whether to deterministically shuffle training sample order.
    random_state : int or None, default=None
        Nonnegative seed for training order when ``shuffle`` is True.
    feature_columns : tuple of str, optional
        Ordered inline Parquet columns. Empty selects file-backed samples.
    shape : tuple of int or None, default=None
        Target per-sample feature shape. Reshapes inline rows when supplied
        and verifies file-backed sample shapes.

    Returns
    -------
    tuple
        Training and testing populations. Each contains a callable that opens
        its shape and byte iterator, and the targets in the corresponding order.

    Raises
    ------
    KeyError
        If a saved sample identity has no worker record.
    ValueError
        If a population is empty, the chunk limit or shuffle seed is invalid,
        ``shape`` is incompatible, or the target type disagrees with the task.

    Notes
    -----
    Feature source validation and the first batch read occur when the
    corresponding opener is called. Consume training before opening testing.

    Node usage scope: Worker - Prepares independently opened fold populations on the worker host.
    """
    if max_chunk_bytes < 1:
        raise ValueError("max_chunk_bytes must be positive.")
    _validate_execution_feature_shape(feature_columns, shape)
    (training, train_y), (testing, test_y) = _prepare_execution_fold_targets(
        fold, samples, task_kind, shuffle=shuffle, random_state=random_state
    )
    open_population = partial(
        open_execution_feature_population,
        layout,
        dataset_id,
        floating_precision=floating_precision,
        max_chunk_bytes=max_chunk_bytes,
        feature_columns=feature_columns,
        shape=shape,
    )
    return (partial(open_population, training), train_y), (partial(open_population, testing), test_y)


def _prepare_execution_fold_targets(
    fold: FoldRecord,
    samples: Mapping[SampleId, SampleRecord],
    task_kind: TaskKind,
    *,
    shuffle: bool,
    random_state: int | None,
) -> tuple[tuple[tuple[SampleRecord, ...], _ExecutionTargets], tuple[tuple[SampleRecord, ...], _ExecutionTargets]]:
    """Select ordered fold records and prepare their aligned targets."""
    training_list = [samples[sample_id] for sample_id in fold.training_sample_ids]
    testing = tuple(samples[sample_id] for sample_id in fold.testing_sample_ids)
    if not training_list or not testing:
        raise ValueError("An execution fold requires training and testing samples.")

    # Match EvaluationTask.get_sample_order so root and worker training order agree identically.
    if shuffle:
        if random_state is None or random_state < 0:
            raise ValueError("Shuffled fold execution requires a nonnegative random_state.")
        Random(random_state).shuffle(training_list)
    elif random_state is not None and random_state < 0:
        raise ValueError("random_state must be nonnegative.")

    training = tuple(training_list)
    train_targets = tuple(sample.target for sample in training)
    test_targets = tuple(sample.target for sample in testing)
    train_y: _ExecutionTargets
    test_y: _ExecutionTargets

    # Preserve label scalars for classification and use float64 for regression.
    if task_kind is TaskKind.CLASSIFICATION:
        train_y = tuple(target for target in train_targets if isinstance(target, str))
        test_y = tuple(target for target in test_targets if isinstance(target, str))
        if len(train_y) != len(training) or len(test_y) != len(testing):
            raise ValueError("Classification targets must be string labels.")
    else:
        if not all(isinstance(target, (float, np.floating)) for target in (*train_targets, *test_targets)):
            raise ValueError("Regression targets must be floating-point values.")
        train_y = np.asarray(train_targets, dtype=np.float64)
        test_y = np.asarray(test_targets, dtype=np.float64)

    return (training, train_y), (testing, test_y)


@validate_args
def validate_regression_execution_outputs(
    values: NDArray[np.floating],
    sample_ids: tuple[SampleId, ...],
    *,
    fold: FoldRecord,
) -> RegressionPredictions:
    """Validate successful regression outputs against the saved testing population.

    Parameters
    ----------
    values : numpy.ndarray
        One-dimensional floating-point predictions in reply order.
    sample_ids : tuple of SampleId
        Sample identities in the same order as the returned values.
    fold : FoldRecord
        Saved fold supplying the authoritative testing population and order.

    Returns
    -------
    RegressionPredictions
        Standardized predictions with the supplied scalar precision preserved.

    Raises
    ------
    TypeError
        If an argument or prediction has an incorrect runtime type.
    ValueError
        If values is not one-dimensional or the prediction contract rejects
        the sample identities, length, order, or numerical values.

    Notes
    -----
    This function handles successful replies. The execution supervisor
    owns failure mapping and the resulting failure records.

    Node usage scope: Worker - Checks decoded regression outputs on the worker host.
    """
    if values.ndim != 1:
        raise ValueError("Regression execution outputs must be one-dimensional.")

    predictions = RegressionPredictions(
        fold_id=fold.fold_id,
        sample_ids=sample_ids,
        values=tuple(values),
        failure_ids=((),) * len(values),
    )
    validate_regression_predictions(predictions, fold=fold)
    return predictions


@validate_args
def validate_classification_execution_outputs(
    predicted_labels: tuple[ScalarLabel, ...],
    probabilities: NDArray[np.floating],
    sample_ids: tuple[SampleId, ...],
    reply_class_labels: tuple[ScalarLabel, ...],
    *,
    fold: FoldRecord,
    class_labels: tuple[ScalarLabel, ...],
) -> ClassificationPredictions:
    """Validate successful classification outputs against the saved fold and class order.

    Parameters
    ----------
    predicted_labels : tuple of ScalarLabel
        Predicted labels in reply sample order.
    probabilities : numpy.ndarray
        Two-dimensional floating-point matrix in reply sample and class order.
    sample_ids : tuple of SampleId
        Sample identities in the order reported by the reply.
    reply_class_labels : tuple of ScalarLabel
        Class identities in the probability column order reported by the reply.
    fold : FoldRecord
        Saved fold supplying the authoritative testing population and order.
    class_labels : tuple of ScalarLabel
        Parent-defined vocabulary in the required probability column order.

    Returns
    -------
    ClassificationPredictions
        Standardized predictions with the supplied probability precision preserved.

    Raises
    ------
    TypeError
        If an argument, label, or probability has an incorrect runtime type.
    ValueError
        If the matrix is not two-dimensional or the prediction contract
        rejects the coordinates, dimensions, labels, or probabilities.

    Notes
    -----
    The adapter supplies the reply coordinates. This function validates
    them against the saved coordinates. The supervisor owns failure mapping.

    Node usage scope: Worker - Checks decoded classification outputs on the worker host.
    """
    if probabilities.ndim != 2:
        raise ValueError("Classification execution probabilities must be two-dimensional.")

    predictions = ClassificationPredictions(
        fold_id=fold.fold_id,
        sample_ids=sample_ids,
        class_labels=reply_class_labels,
        predicted_labels=predicted_labels,
        label_failure_ids=((),) * len(predicted_labels),
        probabilities=tuple(tuple(row) for row in probabilities),
        probability_failure_ids=(((),) * probabilities.shape[1],) * probabilities.shape[0],
    )
    validate_classification_predictions(predictions, fold=fold, class_labels=class_labels)
    return predictions


def classify_execution_failure(
    kind: Literal["sandbox_violation", "boundary_crash"],
) -> tuple[FailureScope, AttemptStatus | None]:
    """Map a confirmed boundary failure to its scope and attempt status.

    Parameters
    ----------
    kind : {"sandbox_violation", "boundary_crash"}
        Failure kind established by the worker supervisor.

    Returns
    -------
    tuple
        Failure scope and any immediate attempt status. A sandbox violation
        has no immediate attempt status change.

    Raises
    ------
    TypeError
        If kind is outside the supported failure kinds.

    Notes
    -----
    The supervisor owns fault detection, failure records, and state updates.
    Call with a confirmed failure kind from worker-side evidence.

    Node usage scope: Worker - Classifies failures observed by the execution supervisor.
    """
    if kind == "sandbox_violation":
        return FailureScope.FIT_PREDICTION, None
    return FailureScope.WORKER_PROCESS, AttemptStatus.ATTEMPT_FAILED


def build_execution_failure_record(
    kind: Literal["sandbox_violation", "boundary_crash"],
    *,
    failure_id: FailureId,
    context: TraceContext,
    exception_type: str,
    message: str,
    traceback: str = "",
) -> tuple[FailureRecord, AttemptStatus | None]:
    """Build a validated record and status for a confirmed execution failure.

    Parameters
    ----------
    kind : {"sandbox_violation", "boundary_crash"}
        Failure kind established by the worker supervisor.
    failure_id : FailureId
        Failure identifier assigned by the caller.
    context : TraceContext
        Stage and identities associated with the failure.
    exception_type : str
        Exception type or descriptive name supplied by the supervisor.
    message : str
        Diagnostic message describing the failure.
    traceback : str, default=""
        Complete captured traceback, or empty for a detected failure.

    Returns
    -------
    tuple
        Validated failure record and any immediate attempt status.

    Raises
    ------
    TypeError
        If an argument or record field has an incorrect runtime type.
    ValueError
        If the context or diagnostics violate the failure record contract.

    Notes
    -----
    The supervisor supplies the diagnostics and owns persistence and any
    resulting attempt state transition.

    Node usage scope: Worker - Builds failure records from confirmed execution faults.
    """
    scope, status = classify_execution_failure(kind)
    record = FailureRecord(
        failure_id=failure_id,
        scope=scope,
        context=context,
        exception_type=exception_type,
        message=message,
        traceback=traceback,
    )
    validate_failure_record(record)
    return record, status


def capture_execution_failure_record(
    kind: Literal["sandbox_violation", "boundary_crash"],
    error: Exception,
    *,
    failure_id: FailureId,
    context: TraceContext,
) -> tuple[FailureRecord, AttemptStatus | None]:
    """Capture diagnostics for a confirmed execution failure.

    Parameters
    ----------
    kind : {"sandbox_violation", "boundary_crash"}
        Failure kind established by the worker supervisor.
    error : Exception
        Exception caught during execution.
    failure_id : FailureId
        Failure identifier assigned by the caller.
    context : TraceContext
        Stage and identities associated with the failure.

    Returns
    -------
    tuple
        Validated failure record and any immediate attempt status.

    Raises
    ------
    TypeError
        If an argument or record field has an incorrect runtime type.
    ValueError
        If the context violates the failure record contract.

    Notes
    -----
    Preserve the exception traceback and its cause. The supervisor
    establishes the failure kind and owns persistence and state changes.

    Node usage scope: Worker - Captures diagnostics for a confirmed execution fault.
    """
    exception_type = type(error).__name__
    return build_execution_failure_record(
        kind,
        failure_id=failure_id,
        context=context,
        exception_type=exception_type,
        message=str(error) or exception_type,
        traceback="".join(format_exception(error)),
    )


async def log_execution_failure(
    bundle_directory: Path,
    kind: Literal["sandbox_violation", "boundary_crash"],
    error: Exception,
    *,
    failure_id: FailureId,
    context: TraceContext,
) -> tuple[FailureRecord, AttemptStatus | None]:
    """Record a confirmed execution failure in its worker attempt bundle.

    Parameters
    ----------
    bundle_directory : Path
        Worker-owned attempt bundle being assembled, with an existing logs directory.
    kind : {"sandbox_violation", "boundary_crash"}
        Failure kind established by the worker supervisor.
    error : Exception
        Exception caught during execution.
    failure_id : FailureId
        Failure identifier assigned by the caller.
    context : TraceContext
        Stage and identities associated with the failure, including the attempt ID.

    Returns
    -------
    tuple
        Logged failure record and any immediate attempt status.

    Raises
    ------
    TypeError
        If an argument or record field has an incorrect runtime type.
    ValueError
        If the context or diagnostics violate the failure record contract.
    StorageError
        If the worker attempt error log cannot be appended.

    Notes
    -----
    The caller owns classification evidence, result publication, and any
    resulting attempt state transition.

    Node usage scope: Worker - Connects confirmed boundary failures to attempt diagnostics.
    """
    failure, status = capture_execution_failure_record(kind, error, failure_id=failure_id, context=context)
    record = StructuredLogRecord(
        timestamp_utc_ns=time_ns(),
        node_role=NodeRole.WORKER,
        channel=LogChannel.ERROR,
        event="execution_failed",
        message=failure.message,
        context=failure.context,
        failure=failure,
        attributes=(("failure_kind", kind),),
    )
    await append_worker_attempt_error(bundle_directory, record)
    return failure, status


async def upload_execution_buffer(
    invoke: Callable[[bytes], Awaitable[bytes]],
    chunks: Iterator[memoryview],
    *,
    total_bytes: int,
    max_header_bytes: int,
    max_payload_bytes: int,
) -> str:
    """Upload one staged input buffer to an isolated execution session.

    Parameters
    ----------
    invoke : callable
        Operation on the attempt's started boundary that returns a framed reply.
    chunks : iterator of memoryview
        Nonempty input chunks in byte order. Each encoded request must fit
        within the configured message bounds.
    total_bytes : int
        Positive byte length of the complete staged buffer.
    max_header_bytes : int
        Maximum JSON header length in bytes.
    max_payload_bytes : int
        Maximum complete request or reply payload length in bytes.

    Returns
    -------
    str
        Session buffer handle after the worker acknowledges every byte.

    Raises
    ------
    TypeError
        If an argument or frame field has an incorrect runtime type.
    ValueError
        If a size is invalid, an upload is incomplete, or a reply
        contradicts the request.

    Notes
    -----
    The caller serializes boundary operations. Chunk reads run off the
    event loop. After cancellation, the current read may still finish,
    so discard the iterator. Partial buffers remain owned by the session,
    so an upload error must end the attempt and close it.

    Node usage scope: Worker - Streams a host-side input buffer to the isolated session.
    """
    if total_bytes < 1:
        raise ValueError("total_bytes must be positive.")

    async def exchange(metadata: dict[str, _JsonValue], buffers: tuple[memoryview, ...]) -> dict[str, object]:
        """Send a bounded request and decode its metadata-only acknowledgement."""
        request = encode_execution_message(metadata, buffers, max_header_bytes, max_payload_bytes)
        reply = await invoke(request)
        if len(reply) > max_payload_bytes:
            raise ValueError("Staged buffer reply exceeds max_payload_bytes.")
        reply_metadata, reply_buffers = decode_execution_message(reply, max_header_bytes)
        if reply_buffers:
            raise ValueError("Staged buffer acknowledgement must not contain buffers.")
        _raise_if_execution_error(reply_metadata)
        return reply_metadata

    started = await exchange({"operation": "begin_buffer", "total_bytes": total_bytes}, ())
    handle = started.get("buffer_handle")
    received = started.get("received_bytes")
    if not isinstance(handle, str) or not handle or type(received) is not int or received != 0:
        raise ValueError("Invalid staged buffer allocation acknowledgement.")

    # Read each chunk off the event loop after the previous write is acknowledged.
    offset = 0
    while next_chunks := await to_thread(tuple, islice(chunks, 1)):
        (chunk,) = next_chunks
        end = offset + chunk.nbytes
        if end == offset or end > total_bytes:
            raise ValueError("Staged buffer chunk must be nonempty and fit within total_bytes.")
        metadata = await exchange(
            {"operation": "append_buffer_chunk", "buffer_handle": handle, "offset": offset}, (chunk,)
        )
        received = metadata.get("received_bytes")
        if type(received) is not int or received != end:
            raise ValueError("Staged buffer acknowledgement does not match the uploaded byte count.")
        offset = end

    if offset != total_bytes:
        raise ValueError("Staged buffer upload ended before total_bytes.")
    return handle


async def invoke_execution_fold_fit(
    invoke: Callable[[bytes], Awaitable[bytes]],
    model_handle: str,
    feature_shape: tuple[int, ...],
    *,
    max_header_bytes: int,
    max_payload_bytes: int,
    buffers: tuple[memoryview, ...] = (),
    buffer_handles: tuple[str, ...] = (),
    labels: tuple[ScalarLabel, ...] | None = None,
) -> str:
    """Send training inputs to the configured isolated fold fit operation.

    Parameters
    ----------
    invoke : callable
        Operation on the attempt's started execution boundary.
    model_handle : str
        Pristine model handle returned by the same execution session.
    feature_shape : tuple of int
        Shape of the training features, including the sample dimension.
    max_header_bytes : int
        Maximum JSON header length in bytes.
    max_payload_bytes : int
        Maximum complete request or reply payload length in bytes.
    buffers : tuple of memoryview, optional
        Inline training feature and optional regression target buffers.
    buffer_handles : tuple of str, optional
        Handles for completed staged buffers in the same order as inline buffers.
    labels : tuple of ScalarLabel or None, optional
        Classification labels in training row order. Regression uses a binary target buffer.

    Returns
    -------
    str
        Fitted model handle for the subsequent prediction request.

    Raises
    ------
    TypeError
        If an argument or frame field has an incorrect runtime type.
    ValueError
        If buffers are missing or ambiguous, a frame is invalid, or the
        configured fit reply does not contain only a fitted handle.

    Notes
    -----
    Select the inline or staged form before calling. The caller serializes
    boundary operations. The isolated session owns the fitted model.

    Node usage scope: Worker - Sends one fold's training inputs from the host to the isolated session.
    """
    if bool(buffers) == bool(buffer_handles):
        raise ValueError("Fit requires either inline buffers or staged buffer handles.")

    metadata = _execution_fit_metadata(model_handle, feature_shape, labels, buffer_handles)

    request = encode_execution_message(metadata, buffers, max_header_bytes, max_payload_bytes)
    reply = await invoke(request)
    if len(reply) > max_payload_bytes:
        raise ValueError("Fit reply exceeds max_payload_bytes.")
    reply_metadata, reply_buffers = decode_execution_message(reply, max_header_bytes)
    _raise_if_execution_error(reply_metadata)
    fit_handle = reply_metadata.get("fit_handle")
    if reply_metadata.keys() != {"fit_handle"} or reply_buffers or not isinstance(fit_handle, str) or not fit_handle:
        raise ValueError("Configured fit reply must contain only a fitted handle.")
    return fit_handle


def _execution_fit_metadata(
    model_handle: str,
    feature_shape: tuple[int, ...],
    labels: tuple[ScalarLabel, ...] | None,
    buffer_handles: tuple[str, ...] = (),
) -> dict[str, _JsonValue]:
    """Build the fit metadata shared by frame sizing and sending."""
    metadata: dict[str, _JsonValue] = {
        "operation": "fit",
        "handle": model_handle,
        "feature_shape": list(feature_shape),
    }
    if buffer_handles:
        metadata["buffer_handles"] = list(buffer_handles)
    if labels is not None:
        # Normalize NumPy scalar strings (np.str_) to plain str at the JSON boundary.
        metadata["targets"] = [str(label) for label in labels]
    return metadata


async def invoke_execution_fold_predict(
    invoke: Callable[[bytes], Awaitable[bytes]],
    fit_handle: str,
    feature_shape: tuple[int, ...],
    *,
    max_header_bytes: int,
    max_payload_bytes: int,
    buffer: memoryview | None = None,
    buffer_handle: str | None = None,
) -> tuple[dict[str, object], tuple[memoryview, ...]]:
    """Send testing features to the configured isolated fold prediction.

    Parameters
    ----------
    invoke : callable
        Operation on the attempt's started execution boundary.
    fit_handle : str
        Fitted model handle returned by the same execution session.
    feature_shape : tuple of int
        Shape of the testing features, including the sample dimension.
    max_header_bytes : int
        Maximum JSON header length in bytes.
    max_payload_bytes : int
        Maximum complete request or reply payload length in bytes.
    buffer : memoryview or None, optional
        Inline testing feature buffer.
    buffer_handle : str or None, optional
        Handle of the completed staged testing feature buffer.

    Returns
    -------
    tuple
        Decoded prediction metadata and binary buffers for host-side validation.

    Raises
    ------
    TypeError
        If an argument or frame field has an incorrect runtime type.
    ValueError
        If the input buffer selection or a request or reply frame is invalid.

    Notes
    -----
    Select the inline or staged form before calling. The caller serializes
    boundary operations and keeps testing targets for local evaluation.

    Node usage scope: Worker - Sends testing inputs and receives data-only predictions on the host.
    """
    if (buffer is None) == (buffer_handle is None):
        raise ValueError("Prediction requires either an inline buffer or a staged buffer handle.")

    metadata = _execution_predict_metadata(fit_handle, feature_shape)
    buffers = () if buffer is None else (buffer,)
    if buffer_handle is not None:
        metadata["buffer_handles"] = [buffer_handle]

    request = encode_execution_message(metadata, buffers, max_header_bytes, max_payload_bytes)
    reply = await invoke(request)
    if len(reply) > max_payload_bytes:
        raise ValueError("Prediction reply exceeds max_payload_bytes.")
    reply_metadata, reply_buffers = decode_execution_message(reply, max_header_bytes)
    _raise_if_execution_error(reply_metadata)
    return reply_metadata, reply_buffers


def _execution_predict_metadata(fit_handle: str, feature_shape: tuple[int, ...]) -> dict[str, _JsonValue]:
    """Build the prediction metadata shared by frame sizing and sending."""
    return {"operation": "predict", "fit_handle": fit_handle, "feature_shape": list(feature_shape)}


@validate_args
def decode_regression_execution_reply(
    metadata: dict[str, object],
    buffers: tuple[memoryview, ...],
    *,
    fold: FoldRecord,
) -> RegressionPredictions:
    """Decode and validate predictions from an isolated regression fold.

    Parameters
    ----------
    metadata : dict
        Decoded prediction metadata declaring the floating_precision of
        the returned vector.
    buffers : tuple of memoryview
        One contiguous buffer containing predictions in testing row order.
    fold : FoldRecord
        Saved fold supplying the testing sample identities and order.

    Returns
    -------
    RegressionPredictions
        Standardized predictions in the saved testing order with their
        supplied floating-point precision preserved.

    Raises
    ------
    TypeError
        If an argument or decoded value has an incorrect runtime type.
    ValueError
        If the reply is malformed or the values violate the regression
        prediction contract.

    Notes
    -----
    Prediction adapters return values in testing row order. Test sample
    identities come from the host fold rather than the isolated reply.

    Node usage scope: Worker - Converts regression reply bytes into validated host-side predictions.
    """
    precision = metadata.get("floating_precision")
    if not isinstance(precision, str) or precision not in ("float16", "float32", "float64"):
        raise ValueError("Regression reply requires a supported floating_precision.")
    if len(buffers) != 1 or not buffers[0].c_contiguous:
        raise ValueError("Regression reply requires one contiguous prediction buffer.")

    values = np.frombuffer(buffers[0], dtype=np.dtype(precision))
    return validate_regression_execution_outputs(values, fold.testing_sample_ids, fold=fold)


@validate_args
def decode_classification_execution_reply(
    metadata: dict[str, object],
    buffers: tuple[memoryview, ...],
    *,
    fold: FoldRecord,
    class_labels: tuple[ScalarLabel, ...],
) -> ClassificationPredictions:
    """Decode and validate predictions from an isolated classification fold.

    Parameters
    ----------
    metadata : dict
        Decoded prediction metadata declaring floating_precision,
        predicted_labels in testing row order, and class_labels in
        probability column order.
    buffers : tuple of memoryview
        One contiguous buffer containing the row-major probability matrix.
    fold : FoldRecord
        Saved fold supplying the testing sample identities and order.
    class_labels : tuple of ScalarLabel
        Authoritative class vocabulary in the required column order.

    Returns
    -------
    ClassificationPredictions
        Standardized predictions in saved sample and class order with
        their supplied probability precision preserved.

    Raises
    ------
    TypeError
        If an argument or decoded value has an incorrect runtime type.
    ValueError
        If the reply is malformed or the labels or probabilities violate
        the classification prediction contract.

    Notes
    -----
    Prediction adapters return rows in testing order. The reply identifies
    probability columns so their order can be checked against the vocabulary.

    Node usage scope: Worker - Converts classification reply bytes into validated host-side predictions.
    """
    precision = metadata.get("floating_precision")
    if not isinstance(precision, str) or precision not in ("float16", "float32", "float64"):
        raise ValueError("Classification reply requires a supported floating_precision.")
    predicted_labels = metadata.get("predicted_labels")
    reply_classes = metadata.get("class_labels")
    if not isinstance(predicted_labels, list) or not isinstance(reply_classes, list):
        raise ValueError("Classification reply requires predicted_labels and class_labels arrays.")
    if len(buffers) != 1 or not buffers[0].c_contiguous:
        raise ValueError("Classification reply requires one contiguous probability buffer.")

    shape = (len(fold.testing_sample_ids), len(class_labels))
    probabilities = np.frombuffer(buffers[0], dtype=np.dtype(precision)).reshape(shape)
    return validate_classification_execution_outputs(
        tuple(predicted_labels),
        probabilities,
        fold.testing_sample_ids,
        tuple(reply_classes),
        fold=fold,
        class_labels=class_labels,
    )


async def prepare_execution_input_buffers(
    invoke: Callable[[bytes], Awaitable[bytes]],
    sources: tuple[tuple[int, Iterator[memoryview]], ...],
    *,
    inline_budget_bytes: int,
    max_header_bytes: int,
    max_payload_bytes: int,
) -> tuple[tuple[memoryview, ...], tuple[str, ...]]:
    """Prepare a population's input buffers in one transport form.

    Parameters
    ----------
    invoke : callable
        Operation on the attempt's started execution boundary.
    sources : tuple
        Ordered pairs of positive byte lengths and lazy chunk iterators.
        Supply the feature buffer first, followed by any binary targets.
    inline_budget_bytes : int
        Maximum combined raw buffer length after reserving space for the
        inline request metadata and framing. Zero forces staged upload.
    max_header_bytes : int
        Maximum JSON header length in bytes for staged requests and replies.
    max_payload_bytes : int
        Maximum complete request or reply payload length in bytes.

    Returns
    -------
    tuple
        Inline buffers and staged handles. Exactly one tuple is populated.

    Raises
    ------
    TypeError
        If an argument or chunk has an incorrect runtime type.
    ValueError
        If a size is invalid or a stream differs from its declared length.

    Notes
    -----
    The caller computes the inline budget for the operation. Only a
    population that fits that budget is collected into host memory, off
    the event loop. Inline collection may finish after cancellation, so
    discard the iterators. The caller closes the session if a staged
    upload fails.

    Node usage scope: Worker - Selects inline or staged transport for one host-side input population.
    """
    if not sources or any(length < 1 for length, _ in sources):
        raise ValueError("Execution input buffers require positive byte lengths.")
    if not 0 <= inline_budget_bytes < max_payload_bytes:
        raise ValueError("inline_budget_bytes must be nonnegative and below max_payload_bytes.")

    # Use one transport form for the entire invocation, including any targets.
    if sum(length for length, _ in sources) > inline_budget_bytes:
        handles: list[str] = []
        for length, chunks in sources:
            handle = await upload_execution_buffer(
                invoke,
                chunks,
                total_bytes=length,
                max_header_bytes=max_header_bytes,
                max_payload_bytes=max_payload_bytes,
            )
            handles.append(handle)
        return (), tuple(handles)

    def collect_inline_buffers() -> tuple[memoryview, ...]:
        """Collect the bounded inline population off the event loop."""
        buffers: list[memoryview] = []
        for length, chunks in sources:
            data = bytearray()
            for chunk in chunks:
                if not chunk.nbytes or len(data) + chunk.nbytes > length:
                    raise ValueError("Inline chunk must be nonempty and fit within its declared byte length.")
                data.extend(chunk.cast("B"))
            if len(data) != length:
                raise ValueError("Inline buffer ended before its declared byte length.")
            buffers.append(memoryview(data).toreadonly())
        return tuple(buffers)

    return await to_thread(collect_inline_buffers), ()


async def predict_prepared_execution_fold(
    invoke: Callable[[bytes], Awaitable[bytes]],
    fit_handle: str,
    feature_shape: tuple[int, ...],
    feature_chunks: Iterator[memoryview],
    *,
    floating_precision: FloatingPrecision,
    inline_budget_bytes: int | None = None,
    max_header_bytes: int,
    max_payload_bytes: int,
) -> tuple[dict[str, object], tuple[memoryview, ...]]:
    """Send a prepared testing feature stream and receive the prediction reply.

    Parameters
    ----------
    invoke : callable
        Operation on the attempt's started execution boundary.
    fit_handle : str
        Handle of the fitted fold model in the same execution session.
    feature_shape : tuple of int
        Shape of the testing feature population, including its sample dimension.
    feature_chunks : iterator of memoryview
        Lazy contiguous feature chunks in testing row order.
    floating_precision : FloatingPrecision
        Precision used to produce the streamed feature bytes.
    inline_budget_bytes : int or None, optional
        Explicit raw feature budget. With None, derive it from the encoded
        prediction header and payload limits.
    max_header_bytes : int
        Maximum JSON header length in bytes.
    max_payload_bytes : int
        Maximum complete request or reply payload length in bytes.

    Returns
    -------
    tuple
        Decoded prediction metadata and buffers for host-side validation.

    Raises
    ------
    TypeError
        If an argument or frame field has an incorrect runtime type.
    ValueError
        If a size, feature shape, input stream, or reply frame is invalid.

    Notes
    -----
    The caller supplies the population shape. The feature stream is
    consumed once. Testing targets stay with the host.

    Node usage scope: Worker - Sends a prepared testing population for isolated prediction.
    """
    if not feature_shape or any(dimension < 1 for dimension in feature_shape):
        raise ValueError("Prediction feature_shape requires positive dimensions.")

    feature_bytes = prod(feature_shape) * np.dtype(floating_precision).itemsize
    if inline_budget_bytes is None:
        inline_budget_bytes = execution_inline_buffer_budget(
            _execution_predict_metadata(fit_handle, feature_shape),
            (feature_bytes,),
            max_header_bytes,
            max_payload_bytes,
        )
    buffers, handles = await prepare_execution_input_buffers(
        invoke,
        ((feature_bytes, feature_chunks),),
        inline_budget_bytes=inline_budget_bytes,
        max_header_bytes=max_header_bytes,
        max_payload_bytes=max_payload_bytes,
    )
    return await invoke_execution_fold_predict(
        invoke,
        fit_handle,
        feature_shape,
        max_header_bytes=max_header_bytes,
        max_payload_bytes=max_payload_bytes,
        buffer=buffers[0] if buffers else None,
        buffer_handle=handles[0] if handles else None,
    )


async def fit_prepared_execution_fold(
    invoke: Callable[[bytes], Awaitable[bytes]],
    model_handle: str,
    feature_shape: tuple[int, ...],
    feature_chunks: Iterator[memoryview],
    training_targets: NDArray[np.float64] | tuple[ScalarLabel, ...],
    *,
    floating_precision: FloatingPrecision,
    max_chunk_bytes: int,
    inline_budget_bytes: int | None = None,
    max_header_bytes: int,
    max_payload_bytes: int,
) -> str:
    """Send a prepared training population and return its fitted handle.

    Parameters
    ----------
    invoke : callable
        Operation on the attempt's started execution boundary.
    model_handle : str
        Pristine model handle from the same execution session.
    feature_shape : tuple of int
        Shape of the training features, including their sample dimension.
    feature_chunks : iterator of memoryview
        Lazy contiguous feature chunks in training row order.
    training_targets : numpy.ndarray or tuple of ScalarLabel
        Contiguous one-dimensional float64 regression values or classification
        labels in the same row order as the training features.
    floating_precision : FloatingPrecision
        Precision used to produce the streamed feature bytes.
    max_chunk_bytes : int
        Positive byte upper bound for a staged regression target chunk.
    inline_budget_bytes : int or None, optional
        Explicit raw input budget. With None, derive it from the encoded
        fit header and payload limits.
    max_header_bytes : int
        Maximum JSON header length in bytes.
    max_payload_bytes : int
        Maximum complete request or reply payload length in bytes.

    Returns
    -------
    str
        Fitted fold handle for a subsequent prediction request.

    Raises
    ------
    TypeError
        If an argument or frame field has an incorrect runtime type.
    ValueError
        If the shapes, sizes, target layout, or protocol reply are invalid.

    Notes
    -----
    The caller supplies the population shape. Feature chunks must fit the
    staged frame bounds. Only training data is sent.

    Node usage scope: Worker - Sends a prepared training population for isolated fitting.
    """
    if not feature_shape or any(dimension < 1 for dimension in feature_shape):
        raise ValueError("Fit feature_shape requires positive dimensions.")
    if max_chunk_bytes < 1:
        raise ValueError("max_chunk_bytes must be positive.")

    feature_bytes = prod(feature_shape) * np.dtype(floating_precision).itemsize
    sources: tuple[tuple[int, Iterator[memoryview]], ...] = ((feature_bytes, feature_chunks),)
    labels = None
    if isinstance(training_targets, np.ndarray):
        if training_targets.ndim != 1 or not training_targets.flags.c_contiguous:
            raise ValueError("Regression targets must be one-dimensional and C-contiguous.")
        raw = memoryview(training_targets).cast("B")
        target_chunks = (raw[offset : offset + max_chunk_bytes] for offset in range(0, raw.nbytes, max_chunk_bytes))
        sources += ((raw.nbytes, target_chunks),)
    else:
        labels = training_targets
    if len(training_targets) != feature_shape[0]:
        raise ValueError("Training targets must match the feature row count.")

    if inline_budget_bytes is None:
        inline_budget_bytes = execution_inline_buffer_budget(
            _execution_fit_metadata(model_handle, feature_shape, labels),
            tuple(length for length, _ in sources),
            max_header_bytes,
            max_payload_bytes,
        )

    buffers, handles = await prepare_execution_input_buffers(
        invoke,
        sources,
        inline_budget_bytes=inline_budget_bytes,
        max_header_bytes=max_header_bytes,
        max_payload_bytes=max_payload_bytes,
    )
    return await invoke_execution_fold_fit(
        invoke,
        model_handle,
        feature_shape,
        max_header_bytes=max_header_bytes,
        max_payload_bytes=max_payload_bytes,
        buffers=buffers,
        buffer_handles=handles,
        labels=labels,
    )


async def execute_prepared_fold(
    invoke: Callable[[bytes], Awaitable[bytes]],
    model_handle: str,
    fold: FoldRecord,
    training: _DeferredExecutionPopulation,
    open_test: Callable[[], tuple[tuple[int, ...], Iterator[memoryview]]],
    *,
    task_kind: TaskKind,
    floating_precision: FloatingPrecision,
    max_chunk_bytes: int,
    max_header_bytes: int,
    max_payload_bytes: int,
    class_labels: tuple[ScalarLabel, ...] = (),
) -> RegressionPredictions | ClassificationPredictions:
    """Fit and predict one prepared fold in the same execution session.

    Parameters
    ----------
    invoke : callable
        Operation on the attempt's started execution boundary.
    model_handle : str
        Pristine model handle retained by that session.
    fold : FoldRecord
        Saved fold supplying the testing sample identities and order.
    training : tuple
        Deferred training feature opener and its aligned targets.
    open_test : callable
        Deferred testing feature opener. Testing targets stay with the caller.
    task_kind : TaskKind
        Registered prediction task kind.
    floating_precision : FloatingPrecision
        Precision of both prepared feature streams.
    max_chunk_bytes : int
        Positive byte limit for staged regression target chunks.
    max_header_bytes : int
        Maximum JSON header length in bytes.
    max_payload_bytes : int
        Maximum complete request or reply payload length in bytes.
    class_labels : tuple of ScalarLabel, optional
        Authoritative class order, required for classification.

    Returns
    -------
    RegressionPredictions or ClassificationPredictions
        Validated predictions in the saved testing order.

    Raises
    ------
    TypeError
        If an argument or frame field has an incorrect runtime type.
    ValueError
        If a classification vocabulary is missing or input or reply validation fails.

    ConfirmedBoundaryFaultError
        If the boundary confirms a fault during this fold.

    Notes
    -----
    Open each population off the event loop, and finish fitting before
    opening testing features. An in-progress open may finish after
    cancellation. The caller owns the session lifetime and handles errors
    from the boundary or feature readers. Confirmed faults inherit the fold
    identity when the boundary has not supplied one.

    Node usage scope: Worker - Executes a prepared fold and validates its predictions on the host.
    """
    if task_kind is TaskKind.CLASSIFICATION and not class_labels:
        raise ValueError("Classification fold execution requires class_labels.")

    open_train, training_targets = training
    train_shape, train_chunks = await to_thread(open_train)
    try:
        fit_handle = await fit_prepared_execution_fold(
            invoke,
            model_handle,
            train_shape,
            train_chunks,
            training_targets,
            floating_precision=floating_precision,
            max_chunk_bytes=max_chunk_bytes,
            max_header_bytes=max_header_bytes,
            max_payload_bytes=max_payload_bytes,
        )
        test_shape, test_chunks = await to_thread(open_test)
        metadata, buffers = await predict_prepared_execution_fold(
            invoke,
            fit_handle,
            test_shape,
            test_chunks,
            floating_precision=floating_precision,
            max_header_bytes=max_header_bytes,
            max_payload_bytes=max_payload_bytes,
        )
    except ConfirmedBoundaryFaultError as fault:
        if fault.fold_id is None:
            fault.fold_id = fold.fold_id
        raise
    if task_kind is TaskKind.CLASSIFICATION:
        return decode_classification_execution_reply(metadata, buffers, fold=fold, class_labels=class_labels)
    return decode_regression_execution_reply(metadata, buffers, fold=fold)


async def invoke_execution_model_load(
    invoke: Callable[[bytes], Awaitable[bytes]],
    metadata: dict[str, _JsonValue],
    buffers: tuple[memoryview, ...],
    *,
    max_header_bytes: int,
    max_payload_bytes: int,
) -> str:
    """Send a model load request to a started execution session.

    Parameters
    ----------
    invoke : callable
        Operation on the attempt's started execution boundary.
    metadata : dict
        Model family and extension for an executable artifact, or model
        family and specification for a declarative envelope.
    buffers : tuple of memoryview
        Artifact or data buffers that fit in one request frame.
    max_header_bytes : int
        Maximum JSON header length in bytes.
    max_payload_bytes : int
        Maximum complete request or reply payload length in bytes.

    Returns
    -------
    str
        Model handle owned by the execution session.

    Raises
    ------
    TypeError
        If an argument or frame field has an incorrect runtime type.
    ValueError
        If the input contains reserved fields, a frame is invalid, or the
        reply does not contain only a model handle.

    Notes
    -----
    The isolated worker owns admission and any artifact deserialization.
    Use the returned handle only with the session that issued it.

    Node usage scope: Worker - Sends model inputs from the host to the isolated session.
    """
    if "operation" in metadata or "trust_mode" in metadata:
        raise ValueError("Model load metadata cannot supply operation or trust_mode.")

    request = encode_execution_message(
        {"operation": "load_model", **metadata}, buffers, max_header_bytes, max_payload_bytes
    )
    reply = await invoke(request)
    if len(reply) > max_payload_bytes:
        raise ValueError("Model load reply exceeds max_payload_bytes.")
    reply_metadata, reply_buffers = decode_execution_message(reply, max_header_bytes)
    _raise_if_execution_error(reply_metadata)
    handle = reply_metadata.get("handle")
    if reply_metadata.keys() != {"handle"} or reply_buffers or not isinstance(handle, str) or not handle:
        raise ValueError("Model load reply must contain only a model handle.")
    return handle


async def invoke_trusted_worker_model_load(
    invoke: Callable[[bytes], Awaitable[bytes]],
    layout: WorkerStorageLayout,
    parent_id: ParentId,
    model_id: ModelId,
    family: ModelFamily,
    extension: str,
    *,
    max_header_bytes: int,
    max_payload_bytes: int,
) -> str:
    """Load a managed private model artifact in an isolated session.

    Parameters
    ----------
    invoke : callable
        Operation on the attempt's started private execution boundary.
    layout : WorkerStorageLayout
        Worker layout containing the synchronized model.
    parent_id : ParentId
        Parent owning the managed artifact.
    model_id : ModelId
        Identifier of the model within that parent.
    family : ModelFamily
        Registered model family.
    extension : str
        Selected artifact extension, including the leading dot.
    max_header_bytes : int
        Maximum JSON header length in bytes.
    max_payload_bytes : int
        Positive limit on the complete request or reply payload in bytes.

    Returns
    -------
    str
        Model handle owned by the execution session.

    Raises
    ------
    TypeError
        If an argument or frame field has an incorrect runtime type.
    ValueError
        If the selected path or frame size is invalid.
    StorageError
        If the managed path cannot be physically resolved.
    OSError
        If the artifact cannot be opened or read.

    Notes
    -----
    Small artifacts are sent inline in one frame; artifacts exceeding the
    inline frame budget are streamed lazily through the session's staged
    buffer upload protocol so moderate checkpoints load without inflating
    ``max_payload_bytes``. The isolated worker owns private admission,
    family-specific loading, and the lifetime of the model.

    Node usage scope: Worker - Sends a managed artifact to the private execution session.
    """
    if max_payload_bytes < 1:
        raise ValueError("max_payload_bytes must be positive.")

    def resolve_and_stat() -> tuple[Path, int]:
        """Resolve the managed model path and inspect its byte size."""
        artifact_path = worker_trusted_model_path(layout, parent_id, model_id, extension)
        return artifact_path, artifact_path.stat().st_size

    path, artifact_bytes = await to_thread(resolve_and_stat)
    load_metadata: dict[str, _JsonValue] = {"family": family.value, "extension": extension}
    inline_budget = execution_inline_buffer_budget(
        {"operation": "load_model", **load_metadata},
        (artifact_bytes,),
        max_header_bytes,
        max_payload_bytes,
    )

    if artifact_bytes <= inline_budget:
        artifact = await to_thread(path.read_bytes)
        return await invoke_execution_model_load(
            invoke,
            load_metadata,
            (memoryview(artifact),),
            max_header_bytes=max_header_bytes,
            max_payload_bytes=max_payload_bytes,
        )

    # Stream oversized model artifacts through staged buffers when framing permits chunked upload.
    chunk_budget = execution_inline_buffer_budget(
        {"operation": "append_buffer_chunk", "buffer_handle": "0" * 32, "offset": artifact_bytes},
        (artifact_bytes,),
        max_header_bytes,
        max_payload_bytes,
    )
    if chunk_budget < 1 or artifact_bytes < 1:
        raise ValueError("Trusted model artifact cannot fit within max_payload_bytes.")

    def iter_artifact_chunks() -> Generator[memoryview, None, None]:
        """Lazily yield bounded binary chunks from the managed model artifact."""
        with path.open("rb") as stream:
            while chunk := stream.read(chunk_budget):
                yield memoryview(chunk)

    chunks = iter_artifact_chunks()
    try:
        buffer_handle = await upload_execution_buffer(
            invoke,
            chunks,
            total_bytes=artifact_bytes,
            max_header_bytes=max_header_bytes,
            max_payload_bytes=max_payload_bytes,
        )
    finally:
        chunks.close()

    return await invoke_execution_model_load(
        invoke,
        {**load_metadata, "buffer_handles": [buffer_handle]},
        (),
        max_header_bytes=max_header_bytes,
        max_payload_bytes=max_payload_bytes,
    )


async def execute_worker_fold(
    invoke: Callable[[bytes], Awaitable[bytes]],
    model_handle: str,
    layout: WorkerStorageLayout,
    dataset_id: DatasetId,
    fold: FoldRecord,
    samples: Mapping[SampleId, SampleRecord],
    *,
    task_kind: TaskKind,
    floating_precision: FloatingPrecision,
    max_chunk_bytes: int,
    max_header_bytes: int,
    max_payload_bytes: int,
    shuffle: bool = False,
    random_state: int | None = None,
    feature_columns: tuple[str, ...] = (),
    shape: tuple[int, ...] | None = None,
    class_labels: tuple[ScalarLabel, ...] = (),
) -> tuple[RegressionPredictions | ClassificationPredictions, _ExecutionTargets]:
    """Evaluate one synchronized fold in an already started session.

    Parameters
    ----------
    invoke : callable
        Operation on the attempt's started execution boundary.
    model_handle : str
        Pristine model handle retained by that session.
    layout : WorkerStorageLayout
        Worker layout containing the synchronized dataset.
    dataset_id : DatasetId
        Identifier of the dataset containing the fold's samples.
    fold : FoldRecord
        Saved training and testing memberships.
    samples : mapping of SampleId to SampleRecord
        Worker sample records indexed by identity.
    task_kind : TaskKind
        Registered prediction task kind.
    floating_precision : FloatingPrecision
        Precision used to read both feature populations.
    max_chunk_bytes : int
        Positive byte limit for staged feature and regression target chunks.
    max_header_bytes : int
        Maximum JSON header length in bytes.
    max_payload_bytes : int
        Maximum complete request or reply payload length in bytes.
    shuffle : bool, default=False
        Whether to deterministically shuffle training sample order.
    random_state : int or None, default=None
        Nonnegative seed for training order when ``shuffle`` is True.
    feature_columns : tuple of str, optional
        Ordered inline Parquet columns. Empty selects file-backed samples.
    shape : tuple of int or None, default=None
        Target per-sample feature shape. Reshapes inline rows when supplied
        and verifies file-backed sample shapes.
    class_labels : tuple of ScalarLabel, optional
        Authoritative class order, required for classification.

    Returns
    -------
    tuple
        Validated predictions and testing targets in the saved testing order.

    Raises
    ------
    KeyError
        If a saved sample identity has no worker record.
    ValueError
        If the input, reply, or fold does not satisfy the execution contract.
    OSError
        If a synchronized feature file cannot be opened or read.

    Notes
    -----
    Fit before opening testing features. Testing targets stay on the host
    for scientific evaluation. The caller owns the session lifetime.

    Node usage scope: Worker - Connects synchronized fold preparation to isolated fit and prediction.
    """
    training, (open_test, testing_targets) = prepare_execution_fold_populations(
        layout,
        dataset_id,
        fold,
        samples,
        task_kind=task_kind,
        floating_precision=floating_precision,
        max_chunk_bytes=max_chunk_bytes,
        shuffle=shuffle,
        random_state=random_state,
        feature_columns=feature_columns,
        shape=shape,
    )
    predictions = await execute_prepared_fold(
        invoke,
        model_handle,
        fold,
        training,
        open_test,
        task_kind=task_kind,
        floating_precision=floating_precision,
        max_chunk_bytes=max_chunk_bytes,
        max_header_bytes=max_header_bytes,
        max_payload_bytes=max_payload_bytes,
        class_labels=class_labels,
    )
    return predictions, testing_targets
