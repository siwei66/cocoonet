"""Tests for root-side partition preparation."""

import pytest

from cocoonet._contracts.data import (
    FoldRecord,
    PartitionConfiguration,
    PartitionReference,
    PartitionSchedule,
    SampleRecord,
)
from cocoonet._contracts.identity import DatasetId, FoldId, PartitionId, SampleId
from cocoonet._partition import validate_partition_configuration, validate_realized_partition_schedule


@pytest.mark.parametrize(
    "configuration",
    [
        PartitionConfiguration(method="leave-one-out"),
        PartitionConfiguration(method="group-k-fold", n_splits=2),
        PartitionConfiguration(method="train-test-split", train_size=2, test_size=1),
        PartitionConfiguration(method="group-train-test-split", train_size=0.75, test_size=0.25),
        PartitionConfiguration(method="stratified-k-fold", n_splits=3, shuffle=True, random_state=0),
    ],
)
def test_validate_partition_configuration_accepts_applicable_parameters(
    configuration: PartitionConfiguration,
) -> None:
    """Accept omitted parameters and counts, fractions, and seeds in their valid domains."""
    validate_partition_configuration(configuration)


@pytest.mark.parametrize(
    ("configuration", "expected_error"),
    [
        (PartitionConfiguration(method="leave-one-group-out", n_splits=2), "does not accept n_splits"),
        (PartitionConfiguration(method="k-fold", n_splits=1), "n_splits must be at least two"),
        (PartitionConfiguration(method="k-fold", test_size=1), "does not accept test_size"),
        (PartitionConfiguration(method="train-test-split", train_size=0), "train_size must be a positive count"),
        (PartitionConfiguration(method="train-test-split", test_size=1.0), "test_size must be a fraction"),
        (PartitionConfiguration(method="train-test-split", test_size=float("nan")), "test_size must be a fraction"),
        (PartitionConfiguration(method="k-fold", random_state=-1), "random_state must be nonnegative"),
    ],
)
def test_validate_partition_configuration_rejects_invalid_parameters(
    configuration: PartitionConfiguration,
    expected_error: str,
) -> None:
    """Reject inapplicable options and out-of-range values before splitting."""
    with pytest.raises(ValueError, match=expected_error):
        validate_partition_configuration(configuration)


@pytest.mark.parametrize(
    ("training_ids", "testing_ids", "expected_error"),
    [
        (("1", "2"), ("3",), None),
        (("1",), ("3",), r"folds\[0\] must have at least two training samples"),
        ((), ("3",), r"folds\[0\] must have at least two training samples"),
        (("1", "2"), (), r"folds\[0\] must have at least one testing sample"),
    ],
)
def test_validate_realized_partition_schedule_enforces_minimum_populations(
    training_ids: tuple[str, ...],
    testing_ids: tuple[str, ...],
    expected_error: str | None,
) -> None:
    """Accept the exact minimum and reject each insufficient population."""
    samples = tuple(
        SampleRecord(
            sample_id=SampleId(label),
            sample_label=label,
            group=label,
            train_mask=1,
            test_mask=1,
            target=1.0,
            sources="sample.csv",
        )
        for label in ("1", "2", "3")
    )
    schedule = PartitionSchedule(
        reference=PartitionReference(partition_id=PartitionId("1"), dataset_id=DatasetId("0123456789ab")),
        configuration=PartitionConfiguration(method="train-test-split", train_size=2, test_size=1),
        folds=(
            FoldRecord(
                fold_id=FoldId("1"),
                training_sample_ids=tuple(SampleId(sample_id) for sample_id in training_ids),
                testing_sample_ids=tuple(SampleId(sample_id) for sample_id in testing_ids),
            ),
        ),
    )

    if expected_error is None:
        validate_realized_partition_schedule(schedule, samples=samples)
    else:
        with pytest.raises(ValueError, match=expected_error):
            validate_realized_partition_schedule(schedule, samples=samples)
