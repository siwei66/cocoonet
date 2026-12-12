"""Test decoding of persisted partition memberships."""

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cocoonet._contracts.data import PartitionConfiguration, PartitionReference, PartitionSchedule, SampleRecord
from cocoonet._contracts.identity import DatasetId, FoldId, PartitionId, SampleId
from cocoonet._partition import _decode_partition_configuration, realize_partition_schedule
from cocoonet._storage.metadata import current_compatibility_metadata
from cocoonet._storage.partition_schedule import (
    _decode_partition_metadata,
    _encode_partition_metadata,
    _write_partition_schedule_parquet,
    load_partition_schedule,
    persist_partition_schedule,
)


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
        ("partition_id", "Ab12cd34", "partition_id"),
        ("partition_id", "ab12cd345", "partition_id"),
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
def partition_samples() -> tuple[SampleRecord, ...]:
    """Supply active dataset samples in normalized row order."""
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


@pytest.mark.parametrize(
    ("configuration", "expected_params"),
    [
        (PartitionConfiguration(method="leave-one-out"), ""),
        (PartitionConfiguration(method="stratified-group-k-fold", n_splits=3), "3"),
        (PartitionConfiguration(method="train-test-split", train_size=2, test_size=1), "(2, 1)"),
        (
            PartitionConfiguration(method="k-fold", n_splits=3, shuffle=True, random_state=7),
            '{"n_splits":3,"train_size":null,"test_size":null,"shuffle":true,"random_state":7}',
        ),
        (
            PartitionConfiguration(method="train-test-split", test_size=0.25, shuffle=True),
            '{"n_splits":null,"train_size":null,"test_size":0.25,"shuffle":true,"random_state":null}',
        ),
        (
            PartitionConfiguration(method="leave-one-out", random_state=0),
            '{"n_splits":null,"train_size":null,"test_size":null,"shuffle":false,"random_state":0}',
        ),
    ],
)
def test_encode_partition_metadata_round_trips_supported_settings(
    configuration: PartitionConfiguration, expected_params: str
) -> None:
    """Write reader-compatible metadata with UTC modification time."""
    dataset_id = DatasetId("0123456789ab")
    reference = PartitionReference(partition_id=PartitionId("ab12cd34"), dataset_id=dataset_id)
    modified_at = datetime(2026, 12, 5, 8, tzinfo=timezone(timedelta(hours=8)))

    header, *rows = _encode_partition_metadata(reference, configuration, version="0.3.0", modified_at=modified_at)

    assert ("last_modified_datetime", "2026-12-05T00:00:00+00:00") in rows
    saved_reference, method, params = _decode_partition_metadata(
        header, tuple(rows), dataset_id=dataset_id, expected_version="0.3.0"
    )
    assert (saved_reference, method, params) == (reference, configuration.method, expected_params)
    assert _decode_partition_configuration(method, params) == configuration


@pytest.mark.parametrize(
    "configuration",
    [
        PartitionConfiguration(method="leave-one-out", n_splits=3, shuffle=True, random_state=7),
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


def test_write_partition_schedule_parquet(
    tmp_path: Path,
    partition_samples: tuple[SampleRecord, ...],
) -> None:
    """Write ordered, non-null Boolean fold fields and the seven metadata values."""
    samples = partition_samples
    schedule = PartitionSchedule(
        reference=PartitionReference(partition_id=PartitionId("3"), dataset_id=DatasetId("0123456789ab")),
        configuration=PartitionConfiguration(method="k-fold", n_splits=2),
        sample_id_map=tuple(sample.sample_id for sample in samples),
        fold_id_map=(FoldId("1"), FoldId("2")),
        training_sample_mask=np.array([[True, False], [False, True], [True, False], [False, True]], dtype=np.bool_),
        testing_sample_mask=np.array([[False, True], [True, False], [False, True], [True, False]], dtype=np.bool_),
    )
    path = tmp_path / "partition_schedules.parquet"
    with path.open("wb") as stream:
        _write_partition_schedule_parquet(
            stream,
            schedule,
            samples=samples,
            version="0.3.0",
            modified_at=datetime(2026, 12, 5, tzinfo=UTC),
        )

    with pq.ParquetFile(path) as parquet:
        table = parquet.read()

    membership_type = pa.struct([pa.field("1", pa.bool_(), nullable=False), pa.field("2", pa.bool_(), nullable=False)])
    assert table.schema.remove_metadata() == pa.schema(
        [
            pa.field("sample_id", pa.string(), nullable=False),
            pa.field("train", membership_type, nullable=False),
            pa.field("test", membership_type, nullable=False),
        ]
    )
    assert table.schema.metadata == {
        b"partition_id": b"3",
        b"storage_schema_version": b"1",
        b"cocoonet_version": b"0.3.0",
        b"last_modified_datetime": b"2026-12-05T00:00:00+00:00",
        b"dataset_id": b"0123456789ab",
        b"validation_method": b"k-fold",
        b"validation_method_params": b"2",
    }
    assert table["sample_id"].to_pylist() == ["1", "2", "3", "4"]
    assert table["train"].to_pylist() == [
        {"1": True, "2": False},
        {"1": False, "2": True},
        {"1": True, "2": False},
        {"1": False, "2": True},
    ]
    assert table["test"].to_pylist() == [
        {"1": False, "2": True},
        {"1": True, "2": False},
        {"1": False, "2": True},
        {"1": True, "2": False},
    ]


@pytest.mark.parametrize(
    ("invalid", "expected_error"),
    [
        (None, None),
        ("metadata", "exactly seven fields"),
        ("row_order", "sample IDs in dataset record order"),
        ("missing_sample", "sample IDs in dataset record order"),
        ("nonconsecutive_folds", "require consecutive fold IDs starting at 1"),
        ("fold_order", "identical non-null Boolean fold fields"),
        ("integer_membership", "identical non-null Boolean fold fields"),
        ("null_struct", "train membership values must not be null"),
        ("extra_column", "must contain sample_id text followed by train and test"),
        ("undersized_training", "Fold '1' must have at least two training samples"),
    ],
)
def test_load_partition_schedule_parquet(  # noqa: C901
    tmp_path: Path,
    partition_samples: tuple[SampleRecord, ...],
    invalid: str | None,
    expected_error: str | None,
) -> None:
    """Recover both masks and reject malformed partition tables."""
    samples = partition_samples
    dataset_id = DatasetId("0123456789ab")
    schedule = realize_partition_schedule(
        PartitionReference(partition_id=PartitionId("3"), dataset_id=dataset_id),
        PartitionConfiguration(method="k-fold", n_splits=2),
        samples=samples,
    )
    path = tmp_path / "partition_schedules.parquet"
    with path.open("wb") as stream:
        _write_partition_schedule_parquet(
            stream,
            schedule,
            samples=samples,
            version=current_compatibility_metadata().cocoonet_version,
            modified_at=datetime(2026, 12, 5, tzinfo=UTC),
        )

    if expected_error is None:
        loaded = load_partition_schedule(path, dataset_id=dataset_id, samples=samples)
        assert loaded == schedule
        assert loaded.training_sample_mask.dtype == loaded.testing_sample_mask.dtype == np.dtype(np.bool_)
        return

    with pq.ParquetFile(path) as parquet:
        table = parquet.read()

    match invalid:
        case "metadata":
            table = table.replace_schema_metadata(None)
        case "row_order":
            table = table.take(pa.array([1, 0, 2, 3]))
        case "missing_sample":
            table = table.slice(0, table.num_rows - 1)
        case "nonconsecutive_folds":
            fold_type = pa.struct(
                [pa.field("1", pa.bool_(), nullable=False), pa.field("3", pa.bool_(), nullable=False)]
            )
            train_rows = [{"1": row["1"], "3": row["2"]} for row in table["train"].to_pylist()]
            table = table.set_column(1, "train", pa.array(train_rows, type=fold_type))
        case "fold_order":
            fold_type = pa.struct(list(reversed(list(table.schema.field("test").type))))
            values = pa.array(table["test"].to_pylist(), type=fold_type)
            table = table.set_column(2, "test", values)
        case "integer_membership":
            fold_type = pa.struct([pa.field("1", pa.int8(), nullable=False), pa.field("2", pa.bool_(), nullable=False)])
            values = pa.array([{"1": 1, "2": False}] * len(samples), type=fold_type)
            table = table.set_column(1, "train", values)
        case "null_struct":
            train_rows = table["train"].to_pylist()
            train_rows[0] = None
            values = pa.array(train_rows, type=table.schema.field("train").type)
            table = table.set_column(1, "train", values)
        case "extra_column":
            table = table.append_column("unexpected", pa.array([False] * table.num_rows))
        case "undersized_training":
            train_rows = table["train"].to_pylist()
            train_rows[-1]["1"] = False
            values = pa.array(train_rows, type=table.schema.field("train").type)
            table = table.set_column(1, "train", values)

    pq.write_table(table, path)
    with pytest.raises(ValueError, match=expected_error):
        load_partition_schedule(path, dataset_id=dataset_id, samples=samples)


@pytest.fixture
def partition_schedule_for_publication(
    partition_samples: tuple[SampleRecord, ...],
) -> PartitionSchedule:
    """Realize a schedule whose saved configuration includes worker shuffle settings."""
    return realize_partition_schedule(
        PartitionReference(partition_id=PartitionId("3"), dataset_id=DatasetId("0123456789ab")),
        PartitionConfiguration(method="k-fold", n_splits=2, shuffle=True, random_state=7),
        samples=partition_samples,
    )


@pytest.mark.parametrize(
    ("configuration", "expected_sizes"),
    [
        (PartitionConfiguration(method="train-test-split", test_size=0.25), (3, 0.25)),
        (PartitionConfiguration(method="train-test-split", train_size=2), (2, 2)),
    ],
)
def test_persist_partition_schedule_fills_omitted_holdout_size(
    tmp_path: Path,
    partition_samples: tuple[SampleRecord, ...],
    configuration: PartitionConfiguration,
    expected_sizes: tuple[int | float, int | float],
) -> None:
    """Save both holdout sizes while preserving the original schedule and its masks."""
    reference = PartitionReference(partition_id=PartitionId("1"), dataset_id=DatasetId("0123456789ab"))
    schedule = realize_partition_schedule(reference, configuration, samples=partition_samples)
    path = tmp_path / "partition_schedules.parquet"

    persist_partition_schedule(path, schedule, samples=partition_samples)
    loaded = load_partition_schedule(path, dataset_id=reference.dataset_id, samples=partition_samples)

    assert schedule.configuration == configuration
    assert (loaded.configuration.train_size, loaded.configuration.test_size) == expected_sizes
    assert loaded.reference == schedule.reference
    assert loaded.sample_id_map == schedule.sample_id_map
    assert loaded.fold_id_map == schedule.fold_id_map
    np.testing.assert_array_equal(loaded.training_sample_mask, schedule.training_sample_mask)
    np.testing.assert_array_equal(loaded.testing_sample_mask, schedule.testing_sample_mask)


def test_persist_partition_schedule_round_trips_parquet(
    tmp_path: Path,
    partition_samples: tuple[SampleRecord, ...],
    partition_schedule_for_publication: PartitionSchedule,
) -> None:
    """Publish a complete file and recover its masks and shuffle settings."""
    samples = partition_samples
    schedule = partition_schedule_for_publication
    destination = tmp_path / "export.parquet"

    persist_partition_schedule(destination, schedule, samples=samples)

    assert load_partition_schedule(destination, dataset_id=schedule.reference.dataset_id, samples=samples) == schedule
    assert not destination.with_suffix(".parquet.partial").exists()


@pytest.mark.parametrize("replace", [False, True])
def test_persist_partition_schedule_handles_existing_managed_parquet(
    tmp_path: Path,
    partition_samples: tuple[SampleRecord, ...],
    partition_schedule_for_publication: PartitionSchedule,
    replace: bool,
) -> None:
    """Preserve the existing file or publish the current schedule as requested."""
    samples = partition_samples
    schedule = partition_schedule_for_publication
    destination = tmp_path / "partition_schedules.parquet"
    existing_bytes = b"existing content"
    destination.write_bytes(existing_bytes)

    if replace:
        persist_partition_schedule(destination, schedule, samples=samples, replace=True)
        assert (
            load_partition_schedule(destination, dataset_id=schedule.reference.dataset_id, samples=samples) == schedule
        )
    else:
        with pytest.raises(ValueError, match="already exists"):
            persist_partition_schedule(destination, schedule, samples=samples, replace=False)
        assert destination.read_bytes() == existing_bytes

    assert not destination.with_suffix(".parquet.partial").exists()


@pytest.mark.parametrize("occupied_stage", [False, True])
def test_persist_partition_schedule_preserves_existing_files(
    tmp_path: Path,
    partition_samples: tuple[SampleRecord, ...],
    partition_schedule_for_publication: PartitionSchedule,
    occupied_stage: bool,
) -> None:
    """Reject an occupied destination or staging path and preserve its bytes."""
    samples = partition_samples
    schedule = partition_schedule_for_publication
    destination = tmp_path / "export.parquet"
    staging = destination.with_suffix(".parquet.partial")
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


def test_persist_partition_schedule_preserves_final_on_validation_failure(
    tmp_path: Path,
    partition_samples: tuple[SampleRecord, ...],
    partition_schedule_for_publication: PartitionSchedule,
) -> None:
    """Discard the claimed stage and preserve the final file on validation failure."""
    samples = partition_samples
    schedule = partition_schedule_for_publication
    destination = tmp_path / "partition_schedules.parquet"
    persist_partition_schedule(destination, schedule, samples=samples)
    original_bytes = destination.read_bytes()

    with pytest.raises(ValueError, match="sample IDs in dataset record order"):
        persist_partition_schedule(destination, schedule, samples=samples[::-1], replace=True)

    assert destination.read_bytes() == original_bytes
    assert not destination.with_suffix(".parquet.partial").exists()
