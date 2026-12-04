"""Decode persisted partition schedule data."""

from datetime import datetime
from pathlib import Path
from re import fullmatch

from openpyxl import load_workbook

from cocoonet._contracts.data import FoldRecord, PartitionReference, PartitionSchedule, SampleRecord
from cocoonet._contracts.identity import DatasetId, FoldId, PartitionId, SampleId
from cocoonet._partition import _decode_partition_configuration, validate_realized_partition_schedule
from cocoonet._storage.metadata import current_compatibility_metadata


def _decode_partition_memberships(
    header: tuple[object, ...],
    rows: tuple[tuple[object, ...], ...],
    /,
    *,
    sample_ids: tuple[SampleId, ...],
) -> dict[FoldId, tuple[SampleId, ...]]:
    """Decode one membership sheet against the active dataset's ordered sample IDs."""
    fold_ids = tuple(FoldId(str(number)) for number in range(1, len(header)))
    if not fold_ids or header != ("sample_id", *fold_ids):
        raise ValueError("Membership headers must be sample_id followed by consecutive text fold IDs.")
    if len(rows) != len(sample_ids):
        raise ValueError("The membership sheet must contain one row per dataset sample.")

    # Collect saved positions separately from the dataset row order.
    memberships: dict[FoldId, list[tuple[int, SampleId]]] = {fold_id: [] for fold_id in fold_ids}
    for row_number, (row, sample_id) in enumerate(zip(rows, sample_ids, strict=True), start=2):
        if len(row) != len(header) or row[0] != sample_id:
            raise ValueError(f"Membership row {row_number} must match dataset sample {sample_id!r}.")
        for fold_id, position in zip(fold_ids, row[1:], strict=True):
            if position is None:
                continue
            if type(position) is not int or position < 1:
                raise ValueError(f"Membership row {row_number}, fold {fold_id!r} must contain a positive integer.")
            memberships[fold_id].append((position, sample_id))

    # Sorting by stored position recovers population order and exposes gaps and duplicates.
    decoded: dict[FoldId, tuple[SampleId, ...]] = {}
    for fold_id, entries in memberships.items():
        ordered = sorted(entries, key=lambda entry: entry[0])
        if not ordered or any(position != index for index, (position, _) in enumerate(ordered, start=1)):
            raise ValueError(f"Fold {fold_id!r} must contain consecutive membership positions starting at 1.")
        decoded[fold_id] = tuple(sample_id for _, sample_id in ordered)
    return decoded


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
    if fullmatch(r"[1-9][0-9]*", partition_id) is None:
        raise ValueError("Partition metadata partition_id must be one-based decimal text.")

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
    """Load an authoritative partition schedule for the active root dataset.

    Parameters
    ----------
    path : pathlib.Path
        User-selected partition schedule workbook.
    dataset_id : DatasetId
        Identity of the active dataset.
    samples : tuple[SampleRecord, ...]
        Active dataset records in normalized row order.

    Returns
    -------
    PartitionSchedule
        Schedule preserving saved fold order and each population's order.

    Raises
    ------
    OSError
        If the workbook cannot be opened from storage.
    ValueError
        If workbook metadata, memberships, or fold populations are invalid.

    Notes
    -----
    Workbook read errors from the Excel engine propagate to the caller.
    Loading preserves saved memberships and performs no workspace mutation.

    Node usage scope: Root - Loads and validates a candidate schedule before registration.
    """
    workbook = load_workbook(path, read_only=True, keep_links=False)
    try:
        if workbook.sheetnames != ["train", "test", "meta"]:
            raise ValueError("Partition workbook must contain the train, test, and meta sheets in that order.")

        # Check provenance before decoding the larger membership sheets.
        meta_rows = workbook["meta"].iter_rows(values_only=True)
        reference, method_text, params_text = _decode_partition_metadata(
            next(meta_rows, ()),
            tuple(meta_rows),
            dataset_id=dataset_id,
            expected_version=current_compatibility_metadata().cocoonet_version,
        )
        configuration = _decode_partition_configuration(method_text, params_text)
        sample_ids = tuple(sample.sample_id for sample in samples)

        train_rows = workbook["train"].iter_rows(values_only=True)
        training = _decode_partition_memberships(next(train_rows, ()), tuple(train_rows), sample_ids=sample_ids)
        test_rows = workbook["test"].iter_rows(values_only=True)
        testing = _decode_partition_memberships(next(test_rows, ()), tuple(test_rows), sample_ids=sample_ids)
    finally:
        workbook.close()

    if training.keys() != testing.keys():
        raise ValueError("The train and test sheets must contain identical fold IDs.")

    # The validated text headers establish fold order; saved positions establish population order.
    folds = tuple(
        FoldRecord(fold_id=fold_id, training_sample_ids=members, testing_sample_ids=testing[fold_id])
        for fold_id, members in training.items()
    )
    schedule = PartitionSchedule(reference=reference, configuration=configuration, folds=folds)
    validate_realized_partition_schedule(schedule, samples=samples)
    return schedule
