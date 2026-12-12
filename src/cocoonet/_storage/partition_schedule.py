"""Decode persisted partition schedule data."""

from dataclasses import replace
from datetime import UTC, datetime
from json import dumps
from pathlib import Path
from re import fullmatch
from typing import BinaryIO

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from cocoonet._contracts.data import (
    PartitionConfiguration,
    PartitionReference,
    PartitionSchedule,
    SampleRecord,
)
from cocoonet._contracts.identity import DatasetId, FoldId, PartitionId, SampleId
from cocoonet._partition import _decode_partition_configuration, validate_realized_partition_schedule
from cocoonet._storage.metadata import current_compatibility_metadata
from cocoonet._storage.publication import discard_staged_file, publish_staged_file, staged_file_path
from cocoonet._type_validation import validate_declared_types

_PARTITION_ID_PATTERN = r"[a-z0-9]{8}|[1-9][0-9]*"


def _decode_partition_metadata(
    header: tuple[object, ...],
    rows: tuple[tuple[object, ...], ...],
    /,
    *,
    dataset_id: DatasetId,
    expected_version: str,
) -> tuple[PartitionReference, str, str]:
    """Check persisted partition provenance and return the reference and raw method settings."""
    required = {
        "partition_id",
        "storage_schema_version",
        "cocoonet_version",
        "last_modified_datetime",
        "dataset_id",
        "validation_method",
        "validation_method_params",
    }
    if header != ("field", "value") or len(rows) != len(required):
        raise ValueError("Partition metadata must have field,value headers and exactly seven fields.")

    # Reject duplicate or unknown fields so later values cannot replace earlier provenance.
    values: dict[str, str] = {}
    for row_number, row in enumerate(rows, start=2):
        match row:
            case ("validation_method_params", None) if "validation_method_params" not in values:
                values["validation_method_params"] = ""
            case (str(field), str(value)) if field in required and field not in values:
                values[field] = value
            case _:
                raise ValueError(
                    f"Partition metadata row {row_number} must contain a unique known text field and value."
                )

    if values["storage_schema_version"] != "1":
        raise ValueError("Partition metadata storage_schema_version must be '1'.")
    if values["cocoonet_version"] != expected_version:
        raise ValueError("Partition metadata cocoonet_version does not match the expected version.")
    if values["dataset_id"] != dataset_id:
        raise ValueError("Partition metadata dataset_id does not match the active dataset.")

    partition_id = values["partition_id"]
    if fullmatch(_PARTITION_ID_PATTERN, partition_id) is None:
        raise ValueError(
            "Partition metadata partition_id must be eight lowercase ASCII letters or digits, or legacy decimal text."
        )

    modified = datetime.fromisoformat(values["last_modified_datetime"])
    if modified.utcoffset() is None:
        raise ValueError("Partition metadata last_modified_datetime must include a timezone.")

    reference = PartitionReference(partition_id=PartitionId(partition_id), dataset_id=dataset_id)
    return reference, values["validation_method"], values["validation_method_params"]


def load_partition_schedule(
    path: Path,
    /,
    *,
    dataset_id: DatasetId,
    samples: tuple[SampleRecord, ...],
) -> PartitionSchedule:
    """Load an authoritative Parquet partition for the active root dataset.

    Parameters
    ----------
    path : pathlib.Path
        Saved partition schedule file.
    dataset_id : DatasetId
        Identity of the active dataset.
    samples : tuple[SampleRecord, ...]
        Active dataset records in normalized row order.

    Returns
    -------
    PartitionSchedule
        Boolean membership masks with rows in dataset order and columns in
        saved fold order, together with the saved identities and settings.

    Raises
    ------
    OSError
        If storage cannot open or read the file.
    ValueError
        If the file format, metadata, membership layout, or populations are
        invalid for the active dataset.
    TypeError
        If a supplied sample record or one of its fields has an invalid type.

    Notes
    -----
    Read failures from the Parquet engine propagate to the caller.
    Loading preserves the saved selections without mutating the workspace.
    Node usage scope: Root - Loads and validates a candidate schedule before registration.
    """
    with pq.ParquetFile(path) as parquet:
        schema = parquet.schema_arrow
        metadata_rows = tuple(
            (key.decode("utf-8"), value.decode("utf-8")) for key, value in (schema.metadata or {}).items()
        )
        reference, method_text, params_text = _decode_partition_metadata(
            ("field", "value"),
            metadata_rows,
            dataset_id=dataset_id,
            expected_version=current_compatibility_metadata().cocoonet_version,
        )
        configuration = _decode_partition_configuration(method_text, params_text)

        # Verify the schema before reading or converting membership data.
        if schema.names != ["sample_id", "train", "test"] or schema.field("sample_id").type != pa.string():
            raise ValueError("Partition Parquet table must contain sample_id text followed by train and test.")
        train_type = schema.field("train").type
        test_type = schema.field("test").type
        if not pa.types.is_struct(train_type) or not pa.types.is_struct(test_type):
            raise ValueError("Partition train and test columns must be structs.")

        fold_ids = tuple(FoldId(field.name) for field in train_type)
        if not fold_ids or fold_ids != tuple(FoldId(str(number)) for number in range(1, len(fold_ids) + 1)):
            raise ValueError("Partition membership columns require consecutive fold IDs starting at 1.")
        expected_type = pa.struct([pa.field(fold_id, pa.bool_(), nullable=False) for fold_id in fold_ids])
        if train_type != expected_type or test_type != expected_type:
            raise ValueError("Partition train and test structs must have identical non-null Boolean fold fields.")
        table = parquet.read()

    sample_column = table["sample_id"]
    if sample_column.null_count:
        raise ValueError("Partition sample_id values must not be null.")

    # Flatten in fold order and stack the Boolean arrays along the column axis.
    masks: list[NDArray[np.bool_]] = []
    for name in ("train", "test"):
        membership = table[name].combine_chunks()
        fold_columns = membership.flatten()
        if membership.null_count or any(column.null_count for column in fold_columns):
            raise ValueError(f"Partition {name} membership values must not be null.")
        masks.append(np.column_stack([column.to_numpy(zero_copy_only=False) for column in fold_columns]))

    training_sample_mask, testing_sample_mask = masks
    schedule = PartitionSchedule(
        reference=reference,
        configuration=configuration,
        sample_id_map=tuple(SampleId(sample_id) for sample_id in sample_column.to_pylist()),
        fold_id_map=fold_ids,
        training_sample_mask=training_sample_mask,
        testing_sample_mask=testing_sample_mask,
    )
    validate_realized_partition_schedule(schedule, samples=samples)
    return schedule


def _encode_partition_metadata(
    reference: PartitionReference,
    configuration: PartitionConfiguration,
    /,
    *,
    version: str,
    modified_at: datetime,
) -> tuple[tuple[str, str], ...]:
    """Encode partition provenance, split parameters, and worker shuffle settings."""
    if fullmatch(_PARTITION_ID_PATTERN, reference.partition_id) is None:
        raise ValueError(
            "Partition metadata partition_id must be eight lowercase ASCII letters or digits, or legacy decimal text."
        )
    if modified_at.utcoffset() is None:
        raise ValueError("Partition metadata last_modified_datetime must include a timezone.")

    # Keep the existing text forms when there are no worker shuffle settings to save.
    params_text = ""
    if configuration.shuffle or configuration.random_state is not None:
        params_text = dumps(
            {
                "n_splits": configuration.n_splits,
                "train_size": configuration.train_size,
                "test_size": configuration.test_size,
                "shuffle": configuration.shuffle,
                "random_state": configuration.random_state,
            },
            separators=(",", ":"),
        )
    elif configuration.n_splits is not None:
        params_text = str(configuration.n_splits)
    elif configuration.train_size is not None or configuration.test_size is not None:
        params_text = repr((configuration.train_size, configuration.test_size))

    try:
        decoded = _decode_partition_configuration(configuration.method, params_text)
    except ValueError as error:
        raise ValueError("Partition configuration cannot be represented in partition metadata.") from error
    if decoded != configuration:
        raise ValueError("Partition configuration cannot be represented in partition metadata.")

    return (
        ("field", "value"),
        ("partition_id", str(reference.partition_id)),
        ("storage_schema_version", "1"),
        ("cocoonet_version", version),
        ("last_modified_datetime", modified_at.astimezone(UTC).isoformat()),
        ("dataset_id", str(reference.dataset_id)),
        ("validation_method", configuration.method),
        ("validation_method_params", params_text),
    )


def _write_partition_schedule_parquet(
    destination: BinaryIO,
    schedule: PartitionSchedule,
    /,
    *,
    samples: tuple[SampleRecord, ...],
    version: str,
    modified_at: datetime,
) -> None:
    """Write validated masks and metadata, filling an omitted holdout size from its realized mask."""
    validate_realized_partition_schedule(schedule, samples=samples)
    fold_ids = tuple(str(fold_id) for fold_id in schedule.fold_id_map)
    if fold_ids != tuple(str(number) for number in range(1, len(fold_ids) + 1)):
        raise ValueError("Partition membership columns require consecutive fold IDs starting at 1.")

    configuration = schedule.configuration
    train_size, test_size = configuration.train_size, configuration.test_size
    if configuration.method == "train-test-split" and (train_size is None) != (test_size is None):
        if len(fold_ids) != 1:
            raise ValueError("A one-sided train-test split must contain exactly one fold.")

        # Save the selected count only for the side inferred during realization.
        configuration = replace(
            configuration,
            train_size=int(schedule.training_sample_mask[:, 0].sum()) if train_size is None else train_size,
            test_size=int(schedule.testing_sample_mask[:, 0].sum()) if test_size is None else test_size,
        )

    metadata_rows = _encode_partition_metadata(
        schedule.reference,
        configuration,
        version=version,
        modified_at=modified_at,
    )
    fold_fields = [pa.field(fold_id, pa.bool_(), nullable=False) for fold_id in fold_ids]
    membership_type = pa.struct(fold_fields)
    schema = pa.schema(
        [
            pa.field("sample_id", pa.string(), nullable=False),
            pa.field("train", membership_type, nullable=False),
            pa.field("test", membership_type, nullable=False),
        ],
        metadata=dict(metadata_rows[1:]),
    )

    # Each mask column becomes one Boolean field without reordering dataset rows.
    columns = [pa.array([str(sample_id) for sample_id in schedule.sample_id_map], type=pa.string())]
    for mask in (schedule.training_sample_mask, schedule.testing_sample_mask):
        fold_arrays = [pa.array(mask[:, column], type=pa.bool_()) for column in range(len(fold_ids))]
        columns.append(pa.StructArray.from_arrays(fold_arrays, fields=fold_fields))

    pq.write_table(pa.Table.from_arrays(columns, schema=schema), destination)


def persist_partition_schedule(
    path: Path,
    schedule: PartitionSchedule,
    /,
    *,
    samples: tuple[SampleRecord, ...],
    replace: bool = False,
) -> None:
    """Atomically publish a root partition schedule as Parquet.

    Parameters
    ----------
    path : pathlib.Path
        Final Parquet path in an existing directory.
    schedule : PartitionSchedule
        Realized schedule to persist.
    samples : tuple[SampleRecord, ...]
        Active dataset records in normalized row order.
    replace : bool, default False
        Allow the completed file to replace an existing managed
        ``partition_schedules.parquet``.

    Raises
    ------
    TypeError
        If ``replace`` or a schedule field has an invalid runtime type.
    ValueError
        If the destination, schedule, or metadata is invalid, or the
        destination already exists and replacement is disabled.
    OSError
        If the staging file cannot be created or written.
    StorageError
        If the completed file cannot be published or staging cleanup fails.

    Notes
    -----
    The writer claims the exact sibling staging path before writing and cleans
    it up on failure. Replacement occurs only after the staging file is complete.

    Node usage scope: Root - Publishes a validated partition schedule.
    """
    validate_declared_types(replace, expected_type=bool, field="replace")
    if path.suffix.casefold() != ".parquet":
        raise ValueError("Partition schedule paths must use the '.parquet' suffix.")
    if path.is_symlink() or (path.exists() and not replace):
        raise ValueError(f"Partition schedule already exists: {str(path)!r}.")

    version = current_compatibility_metadata().cocoonet_version
    # Acquire staging exclusively so cleanup can only remove this invocation's file.
    staging_handle = staged_file_path(path).open("xb")
    try:
        with staging_handle:
            _write_partition_schedule_parquet(
                staging_handle,
                schedule,
                samples=samples,
                version=version,
                modified_at=datetime.now(UTC),
            )
        publish_staged_file(path, replace=replace)
    except BaseException:
        discard_staged_file(path)
        raise
