"""Test decoding of persisted partition memberships."""

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from openpyxl import Workbook, load_workbook

from cocoonet._contracts.data import PartitionConfiguration, PartitionReference, SampleRecord
from cocoonet._contracts.identity import DatasetId, FoldId, PartitionId, SampleId
from cocoonet._storage.metadata import current_compatibility_metadata
from cocoonet._storage.partition_schedule import (
    _decode_partition_memberships,
    _decode_partition_metadata,
    _encode_partition_memberships,
    _encode_partition_metadata,
    load_partition_schedule,
    persist_partition_schedule,
)


def test_decode_partition_memberships_recovers_order_independently_per_fold() -> None:
    """Use stored positions to restore each fold's population order."""
    sample_ids = (SampleId("1"), SampleId("2"), SampleId("3"))
    rows = (("1", 2, None), ("2", None, 2), ("3", 1, 1))

    decoded = _decode_partition_memberships(("sample_id", "1", "2"), rows, sample_ids=sample_ids)

    assert list(decoded.items()) == [
        (FoldId("1"), (sample_ids[2], sample_ids[0])),
        (FoldId("2"), (sample_ids[2], sample_ids[1])),
    ]


@pytest.mark.parametrize(
    ("header", "rows", "expected_error"),
    [
        (("sample_id", 1), (("1", 1), ("2", 2)), "consecutive text fold IDs"),
        (("sample_id", "2"), (("1", 1), ("2", 2)), "consecutive text fold IDs"),
        (("sample_id", "1"), (("1", 1),), "one row per dataset sample"),
        (("sample_id", "1"), (("2", 1), ("1", 2)), "row 2 must match dataset sample '1'"),
        (("sample_id", "1"), (("1", True), ("2", 2)), "must contain a positive integer"),
        (("sample_id", "1"), (("1", "1"), ("2", 2)), "must contain a positive integer"),
        (("sample_id", "1"), (("1", 1), ("2", 1)), "consecutive membership positions"),
        (("sample_id", "1"), (("1", 1), ("2", 3)), "consecutive membership positions"),
        (("sample_id", "1"), (("1", None), ("2", None)), "consecutive membership positions"),
    ],
)
def test_decode_partition_memberships_rejects_malformed_sheet(
    header: tuple[object, ...],
    rows: tuple[tuple[object, ...], ...],
    expected_error: str,
) -> None:
    """Reject invalid layout, sample order, and population positions."""
    with pytest.raises(ValueError, match=expected_error):
        _decode_partition_memberships(header, rows, sample_ids=(SampleId("1"), SampleId("2")))


@pytest.fixture
def partition_metadata_rows() -> tuple[tuple[object, ...], ...]:
    """Provide one metadata sheet for an active dataset."""
    return (
        ("partition_id", "3"),
        ("storage_schema_version", "1"),
        ("cocoonet_version", "0.3.0"),
        ("last_modified_datetime", "2026-12-05T00:00:00+00:00"),
        ("dataset_id", "0123456789ab"),
        ("validation_method", "leave-one-out"),
        ("validation_method_params", None),
    )


def test_decode_partition_metadata_preserves_reference_and_blank_params(
    partition_metadata_rows: tuple[tuple[object, ...], ...],
) -> None:
    """Decode identity independently of metadata row order."""
    dataset_id = DatasetId("0123456789ab")

    decoded = _decode_partition_metadata(
        ("field", "value"),
        partition_metadata_rows[::-1],
        dataset_id=dataset_id,
        expected_version="0.3.0",
    )

    assert decoded == (PartitionReference(partition_id=PartitionId("3"), dataset_id=dataset_id), "leave-one-out", "")


@pytest.mark.parametrize(
    ("field", "replacement", "expected_error"),
    [
        ("storage_schema_version", "2", "storage_schema_version"),
        ("cocoonet_version", "0.3.1", "cocoonet_version"),
        ("dataset_id", "ffffffffffff", "dataset_id"),
        ("partition_id", "03", "partition_id"),
        ("last_modified_datetime", "2026-12-05T00:00:00", "must include a timezone"),
        ("validation_method", None, "unique known text field and value"),
    ],
)
def test_decode_partition_metadata_rejects_invalid_provenance(
    partition_metadata_rows: tuple[tuple[object, ...], ...],
    field: str,
    replacement: object,
    expected_error: str,
) -> None:
    """Reject metadata that cannot identify a compatible active-dataset partition."""
    rows = tuple((name, replacement if name == field else value) for name, value in partition_metadata_rows)

    with pytest.raises(ValueError, match=expected_error):
        _decode_partition_metadata(
            ("field", "value"), rows, dataset_id=DatasetId("0123456789ab"), expected_version="0.3.0"
        )


def test_decode_partition_metadata_rejects_duplicate_fields(
    partition_metadata_rows: tuple[tuple[object, ...], ...],
) -> None:
    """Reject duplicate fields even when the sheet has the expected row count."""
    rows = (*partition_metadata_rows[:-1], partition_metadata_rows[0])

    with pytest.raises(ValueError, match="unique known text field and value"):
        _decode_partition_metadata(
            ("field", "value"), rows, dataset_id=DatasetId("0123456789ab"), expected_version="0.3.0"
        )


@pytest.fixture
def saved_partition_workbook(tmp_path: Path, partition_metadata_rows: tuple[tuple[object, ...], ...]) -> Path:
    """Write a real workbook with population orders reversed from dataset order."""
    path = tmp_path / "partition_schedules.xlsx"
    workbook = Workbook()
    workbook.remove(workbook["Sheet"])
    train = workbook.create_sheet("train")
    test = workbook.create_sheet("test")
    meta = workbook.create_sheet("meta")

    for sheet, positions in ((train, (2, 1, None, None)), (test, (None, None, 2, 1))):
        sheet.append(("sample_id", "1"))
        for index, position in enumerate(positions, start=1):
            sheet.append((str(index), position))

    meta.append(("field", "value"))
    overrides = {
        "cocoonet_version": current_compatibility_metadata().cocoonet_version,
        "validation_method": "train-test-split",
        "validation_method_params": "(2, 2)",
    }
    for field, value in partition_metadata_rows:
        meta.append((field, overrides.get(str(field), value)))

    workbook.save(path)
    workbook.close()
    return path


@pytest.fixture
def workbook_partition_samples() -> tuple[SampleRecord, ...]:
    """Supply active dataset samples in workbook row order."""
    return tuple(
        SampleRecord(
            sample_id=SampleId(str(number)),
            sample_label=str(number),
            group=str(number),
            train_mask=1,
            test_mask=1,
            target=1.0,
            sources="sample.csv",
        )
        for number in range(1, 5)
    )


def test_load_partition_schedule_preserves_saved_membership_order(
    saved_partition_workbook: Path,
    workbook_partition_samples: tuple[SampleRecord, ...],
) -> None:
    """Load saved positions and configuration from the actual workbook."""
    dataset_id = DatasetId("0123456789ab")

    schedule = load_partition_schedule(
        saved_partition_workbook, dataset_id=dataset_id, samples=workbook_partition_samples
    )

    assert schedule.reference == PartitionReference(partition_id=PartitionId("3"), dataset_id=dataset_id)
    assert schedule.configuration == PartitionConfiguration(method="train-test-split", train_size=2, test_size=2)
    (fold,) = schedule.folds
    assert fold.fold_id == "1"
    assert fold.training_sample_ids == ("2", "1")
    assert fold.testing_sample_ids == ("4", "3")


@pytest.mark.parametrize(
    ("change", "expected_error"),
    [
        ("extra-sheet", "must contain the train, test, and meta sheets"),
        ("different-folds", "must contain identical fold IDs"),
        ("undersized-training", "must have at least two training samples"),
    ],
)
def test_load_partition_schedule_rejects_invalid_workbook(
    saved_partition_workbook: Path,
    workbook_partition_samples: tuple[SampleRecord, ...],
    change: str,
    expected_error: str,
) -> None:
    """Reject invalid sheet layout, fold alignment, and final populations."""
    workbook = load_workbook(saved_partition_workbook)
    if change == "extra-sheet":
        workbook.create_sheet("unexpected")
    elif change == "different-folds":
        workbook["test"]["C1"] = "2"
        workbook["test"]["C4"] = 1
    else:
        workbook["train"]["B2"] = None
    workbook.save(saved_partition_workbook)
    workbook.close()

    with pytest.raises(ValueError, match=expected_error):
        load_partition_schedule(
            saved_partition_workbook,
            dataset_id=DatasetId("0123456789ab"),
            samples=workbook_partition_samples,
        )


def test_load_partition_schedule_rejects_membership_beyond_header(
    tmp_path: Path,
    saved_partition_workbook: Path,
    workbook_partition_samples: tuple[SampleRecord, ...],
) -> None:
    """Reject an extra membership cell in a worksheet without stored dimensions."""
    source = load_workbook(saved_partition_workbook, read_only=True)
    workbook = Workbook(write_only=True)
    for name in source.sheetnames:
        sheet = workbook.create_sheet(name)
        for row_number, row in enumerate(source[name].iter_rows(values_only=True), start=1):
            sheet.append((*row, 1) if name == "train" and row_number == 2 else row)
    source.close()

    path = tmp_path / "extra_membership.xlsx"
    workbook.save(path)
    workbook.close()

    with pytest.raises(ValueError, match="Membership row 2 must match dataset sample '1'"):
        load_partition_schedule(
            path,
            dataset_id=DatasetId("0123456789ab"),
            samples=workbook_partition_samples,
        )


@pytest.mark.parametrize(
    ("configuration", "expected_params"),
    [
        (PartitionConfiguration(method="leave-one-out"), ""),
        (PartitionConfiguration(method="stratified-group-k-fold", n_splits=3), "3"),
        (PartitionConfiguration(method="train-test-split", train_size=2, test_size=1), "(2, 1)"),
    ],
)
def test_encode_partition_metadata_round_trips_supported_settings(
    configuration: PartitionConfiguration, expected_params: str
) -> None:
    """Write reader-compatible metadata with UTC modification time."""
    dataset_id = DatasetId("0123456789ab")
    reference = PartitionReference(partition_id=PartitionId("3"), dataset_id=dataset_id)
    modified_at = datetime(2026, 12, 5, 8, tzinfo=timezone(timedelta(hours=8)))

    header, *rows = _encode_partition_metadata(reference, configuration, version="0.3.0", modified_at=modified_at)

    assert ("last_modified_datetime", "2026-12-05T00:00:00+00:00") in rows
    assert _decode_partition_metadata(header, tuple(rows), dataset_id=dataset_id, expected_version="0.3.0") == (
        reference,
        configuration.method,
        expected_params,
    )


@pytest.mark.parametrize(
    "configuration",
    [
        PartitionConfiguration(method="k-fold", n_splits=3, shuffle=True, random_state=7),
        PartitionConfiguration(method="train-test-split", train_size=2),
    ],
)
def test_encode_partition_metadata_rejects_lossy_configuration(
    configuration: PartitionConfiguration,
) -> None:
    """Reject configurations the loader could not recover faithfully."""
    reference = PartitionReference(partition_id=PartitionId("3"), dataset_id=DatasetId("0123456789ab"))

    with pytest.raises(ValueError, match="cannot be represented"):
        _encode_partition_metadata(
            reference, configuration, version="0.3.0", modified_at=datetime(2026, 12, 5, tzinfo=UTC)
        )


def test_encode_partition_memberships_round_trips_population_order() -> None:
    """Encode dataset-ordered rows with independent positions for each fold."""
    sample_ids = (SampleId("1"), SampleId("2"), SampleId("3"))
    first, second, third = sample_ids
    memberships: dict[FoldId, tuple[SampleId, ...]] = {
        FoldId("1"): (third, first),
        FoldId("2"): (second, third),
    }

    header, *rows = _encode_partition_memberships(memberships, sample_ids=sample_ids)

    assert header == ("sample_id", "1", "2")
    assert rows == [("1", 2, None), ("2", None, 1), ("3", 1, 2)]
    assert _decode_partition_memberships(header, tuple(rows), sample_ids=sample_ids) == memberships


@pytest.mark.parametrize("fold_ids", [(), ("2",), ("1", "3")])
def test_encode_partition_memberships_rejects_noncanonical_fold_ids(fold_ids: tuple[str, ...]) -> None:
    """Reject headers that the membership reader cannot accept."""
    sample_id = SampleId("1")
    memberships: dict[FoldId, tuple[SampleId, ...]] = dict.fromkeys(
        (FoldId(fold_id) for fold_id in fold_ids), (sample_id,)
    )

    with pytest.raises(ValueError, match="require consecutive fold IDs"):
        next(_encode_partition_memberships(memberships, sample_ids=(sample_id,)))


def test_encode_partition_memberships_rejects_excess_fold_columns() -> None:
    """Reserve one worksheet column for the sample ID."""
    sample_id = SampleId("1")
    memberships: dict[FoldId, tuple[SampleId, ...]] = dict.fromkeys(
        (FoldId(str(number)) for number in range(1, 16_385)), (sample_id,)
    )

    with pytest.raises(ValueError, match="exceeds Excel row or column limits"):
        next(_encode_partition_memberships(memberships, sample_ids=(sample_id,)))


def test_persist_partition_schedule_round_trips_workbook(
    tmp_path: Path,
    saved_partition_workbook: Path,
    workbook_partition_samples: tuple[SampleRecord, ...],
) -> None:
    """Publish a complete workbook preserving the loaded schedule exactly."""
    dataset_id = DatasetId("0123456789ab")
    samples = workbook_partition_samples
    schedule = load_partition_schedule(saved_partition_workbook, dataset_id=dataset_id, samples=samples)
    destination = tmp_path / "export.xlsx"

    persist_partition_schedule(destination, schedule, samples=samples)

    assert load_partition_schedule(destination, dataset_id=dataset_id, samples=samples) == schedule
    assert not destination.with_suffix(".xlsx.partial").exists()


@pytest.mark.parametrize("replace", [False, True])
def test_persist_partition_schedule_handles_existing_managed_workbook(
    tmp_path: Path,
    saved_partition_workbook: Path,
    workbook_partition_samples: tuple[SampleRecord, ...],
    replace: bool,
) -> None:
    """Preserve the existing file or publish the current schedule as requested."""
    dataset_id = DatasetId("0123456789ab")
    samples = workbook_partition_samples
    schedule = load_partition_schedule(saved_partition_workbook, dataset_id=dataset_id, samples=samples)
    destination = tmp_path / "managed" / "partition_schedules.xlsx"
    destination.parent.mkdir()
    existing_bytes = saved_partition_workbook.read_bytes()
    destination.write_bytes(existing_bytes)

    if replace:
        persist_partition_schedule(destination, schedule, samples=samples, replace=True)
        assert destination.read_bytes() != existing_bytes
        assert load_partition_schedule(destination, dataset_id=dataset_id, samples=samples) == schedule
    else:
        with pytest.raises(ValueError, match="already exists"):
            persist_partition_schedule(destination, schedule, samples=samples, replace=False)
        assert destination.read_bytes() == existing_bytes

    assert not destination.with_suffix(".xlsx.partial").exists()


@pytest.mark.parametrize("occupied_stage", [False, True])
def test_persist_partition_schedule_preserves_existing_files(
    tmp_path: Path,
    saved_partition_workbook: Path,
    workbook_partition_samples: tuple[SampleRecord, ...],
    occupied_stage: bool,
) -> None:
    """Reject an occupied destination or staging path and preserve its bytes."""
    samples = workbook_partition_samples
    schedule = load_partition_schedule(saved_partition_workbook, dataset_id=DatasetId("0123456789ab"), samples=samples)
    destination = tmp_path / "export.xlsx"
    staging = destination.with_suffix(".xlsx.partial")
    occupied = staging if occupied_stage else destination
    occupied.write_bytes(b"existing content")

    if occupied_stage:
        with pytest.raises(FileExistsError):
            persist_partition_schedule(destination, schedule, samples=samples)
        assert not destination.exists()
    else:
        with pytest.raises(ValueError, match="already exists"):
            persist_partition_schedule(destination, schedule, samples=samples)
        assert not staging.exists()

    assert occupied.read_bytes() == b"existing content"
