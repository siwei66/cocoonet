"""Host-side reads of synchronized data for model execution."""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow.parquet as pq
from numpy.lib.npyio import NpzFile
from numpy.typing import NDArray

from cocoonet._contracts.data import FoldRecord, SampleRecord
from cocoonet._contracts.execution import TaskKind
from cocoonet._contracts.failure import FailureRecord, FailureScope, TraceContext, validate_failure_record
from cocoonet._contracts.identity import DatasetId, FailureId, SampleId, ScalarLabel
from cocoonet._contracts.prediction import (
    ClassificationPredictions,
    RegressionPredictions,
    validate_classification_predictions,
    validate_regression_predictions,
)
from cocoonet._contracts.state import AttemptStatus
from cocoonet._dataset import FloatingPrecision
from cocoonet._storage.paths import WorkerStorageLayout, resolve_worker_dataset_source
from cocoonet._type_validation import validate_args

type _ExecutionPopulation = tuple[Iterator[memoryview], NDArray[np.float64] | tuple[ScalarLabel, ...]]


@validate_args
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


@validate_args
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


@validate_args
def read_execution_feature_matrix(
    layout: WorkerStorageLayout,
    dataset_id: DatasetId,
    samples: tuple[SampleRecord, ...],
    *,
    floating_precision: FloatingPrecision,
    feature_columns: tuple[str, ...] = (),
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

    Returns
    -------
    numpy.ndarray
        C-contiguous array with samples on the first axis in input order.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If samples are empty, a source is not a synchronized file reference,
        or features cannot be stacked at the requested precision.

    Notes
    -----
    Read each selected inline shard once per population. Source-read
    errors propagate to the caller. The caller chooses the population
    and its order before invoking this function.

    Node usage scope: Worker - Assembles a population's features on the worker host.
    """
    if not samples:
        raise ValueError("An execution feature population must contain samples.")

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

    return np.asarray([rows[index] for index in range(len(samples))], dtype=floating_precision, order="C")


@validate_args
def iter_execution_feature_chunks(  # noqa: C901
    layout: WorkerStorageLayout,
    dataset_id: DatasetId,
    samples: tuple[SampleRecord, ...],
    *,
    floating_precision: FloatingPrecision,
    max_chunk_bytes: int,
    feature_columns: tuple[str, ...] = (),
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

    Returns
    -------
    Iterator of memoryview
        One-dimensional C-contiguous byte views whose concatenation matches
        the population's contiguous feature matrix in input order.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If samples are empty, ``max_chunk_bytes`` is nonpositive, a source is
        not a synchronized file reference, or sample shapes disagree.

    Notes
    -----
    Argument and source-reference checks run eagerly before returning the
    iterator; sample files are read lazily as chunks are consumed. Small
    samples are packed into chunks up to ``max_chunk_bytes``, and any single
    sample larger than ``max_chunk_bytes`` is sliced into bounded byte chunks.

    Node usage scope: Worker - Streams a population's features in bounded chunks on the host.
    """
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

    # Size each batch by byte budget so small samples pack together and oversized samples slice cleanly.
    def _stream() -> Iterator[memoryview]:
        """Read and yield bounded C-contiguous byte slices for each batch."""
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
                )
                for start in range(0, len(samples), samples_per_chunk)
            )
        else:
            first = np.asarray(
                read_file_backed_execution_sample(layout, dataset_id, sources[0], str(samples[0].sample_label)),
                dtype=dtype,
                order="C",
            )
            samples_per_chunk = max(1, max_chunk_bytes // max(1, first.nbytes))

            def _file_batches() -> Iterator[NDArray[np.floating]]:
                """Yield file-backed sample batches without re-reading the first sample."""
                tail_samples = samples[1:samples_per_chunk]
                if tail_samples:
                    tail = read_execution_feature_matrix(
                        layout, dataset_id, tail_samples, floating_precision=floating_precision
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
                    )
                    if batch.shape[1:] != first.shape:
                        raise ValueError("Execution sample shapes must match across the population.")
                    yield batch

            batches = _file_batches()

        for batch in batches:
            raw = memoryview(batch).cast("B")
            for offset in range(0, len(raw), max_chunk_bytes):
                yield raw[offset : offset + max_chunk_bytes]

    return _stream()


@validate_args
def prepare_execution_inputs(
    layout: WorkerStorageLayout,
    dataset_id: DatasetId,
    fold: FoldRecord,
    samples: Mapping[SampleId, SampleRecord],
    *,
    task_kind: TaskKind,
    floating_precision: FloatingPrecision,
    max_chunk_bytes: int,
    rng: np.random.Generator,
    feature_columns: tuple[str, ...] = (),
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
    rng : numpy.random.Generator
        Caller-owned generator advanced by the training shuffle.
    feature_columns : tuple of str, default=()
        Ordered columns for inline Parquet samples. Empty selects NumPy files.

    Returns
    -------
    tuple
        Training and testing populations, each as a pair of a lazy byte-chunk
        feature iterator and aligned targets. Regression targets are float64
        arrays. Classification targets are tuples of labels.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    KeyError
        If a saved sample identity has no worker record.
    ValueError
        If a population is empty, ``max_chunk_bytes`` is nonpositive, a
        target type disagrees with the task, or a source reference is invalid.

    Notes
    -----
    Use the same ordered records for features and targets. Only training
    membership is shuffled. Feature files are read lazily as each population's
    iterator is consumed so training and testing arrays are not materialized
    simultaneously on the host.

    Node usage scope: Worker - Prepares lazy fold input streams on the worker host.
    """
    training = tuple(samples[sample_id] for sample_id in fold.training_sample_ids)
    testing = tuple(samples[sample_id] for sample_id in fold.testing_sample_ids)
    if not training or not testing:
        raise ValueError("An execution fold requires training and testing samples.")

    training = tuple(training[index] for index in rng.permutation(len(training)))
    train_targets = tuple(sample.target for sample in training)
    test_targets = tuple(sample.target for sample in testing)
    train_y: NDArray[np.float64] | tuple[ScalarLabel, ...]
    test_y: NDArray[np.float64] | tuple[ScalarLabel, ...]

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

    train_x = iter_execution_feature_chunks(
        layout,
        dataset_id,
        training,
        floating_precision=floating_precision,
        max_chunk_bytes=max_chunk_bytes,
        feature_columns=feature_columns,
    )
    test_x = iter_execution_feature_chunks(
        layout,
        dataset_id,
        testing,
        floating_precision=floating_precision,
        max_chunk_bytes=max_chunk_bytes,
        feature_columns=feature_columns,
    )
    return (train_x, train_y), (test_x, test_y)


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


@validate_args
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


@validate_args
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
