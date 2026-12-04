"""Tests for root-side partition preparation."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from cocoonet._contracts.data import (
    FoldRecord,
    PartitionConfiguration,
    PartitionReference,
    PartitionSchedule,
    SampleRecord,
)
from cocoonet._contracts.identity import DatasetId, FoldId, PartitionId, SampleId
from cocoonet._partition import (
    _decode_partition_configuration,
    _recover_stratified_group_test_blocks,
    realize_partition_schedule,
    validate_partition_configuration,
    validate_realized_partition_schedule,
)


@pytest.mark.parametrize(
    ("method", "params", "expected"),
    [
        ("leave-one-out", "", PartitionConfiguration(method="leave-one-out")),
        ("k-fold", "None", PartitionConfiguration(method="k-fold")),
        ("stratified-group-k-fold", "3", PartitionConfiguration(method="stratified-group-k-fold", n_splits=3)),
        (
            "group-train-test-split",
            "(0.75, 0.25)",
            PartitionConfiguration(method="group-train-test-split", train_size=0.75, test_size=0.25),
        ),
        ("train-test-split", "(2, 1)", PartitionConfiguration(method="train-test-split", train_size=2, test_size=1)),
    ],
)
def test_decode_partition_configuration_accepts_saved_parameter_forms(
    method: str, params: str, expected: PartitionConfiguration
) -> None:
    """Decode omitted settings, fold counts, and both forms of holdout size."""
    assert _decode_partition_configuration(method, params) == expected


@pytest.mark.parametrize(
    ("method", "params", "expected_error"),
    [
        ("unknown", "", "Unknown partition validation method"),
        ("train-test-split", "(2,", "Invalid validation_method_params literal"),
        ("train-test-split", "[2, 1]", "numeric size tuple"),
        ("train-test-split", "(True, 1)", "numeric size tuple"),
        ("k-fold", "True", "must be omitted, an integer"),
        ("k-fold", "1", "n_splits must be at least two"),
        ("leave-one-out", "3", "does not accept n_splits"),
        ("k-fold", "(2, 1)", "does not accept train_size"),
    ],
)
def test_decode_partition_configuration_rejects_malformed_or_inapplicable_settings(
    method: str, params: str, expected_error: str
) -> None:
    """Reject invalid cell values and settings that do not apply to the method."""
    with pytest.raises(ValueError, match=expected_error):
        _decode_partition_configuration(method, params)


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


def _split_samples(count: int) -> tuple[SampleRecord, ...]:
    """Build ordered samples with alternating classes and independent groups."""
    return tuple(
        SampleRecord(
            sample_id=SampleId(str(number)),
            sample_label=str(number),
            group=str(number),
            train_mask=1,
            test_mask=1,
            target="a" if number % 2 else "b",
            sources="sample.csv",
        )
        for number in range(1, count + 1)
    )


@pytest.fixture
def split_reference() -> PartitionReference:
    """Provide the root-assigned partition reference."""
    return PartitionReference(partition_id=PartitionId("3"), dataset_id=DatasetId("0123456789ab"))


@pytest.mark.parametrize(
    ("configuration", "grouped", "expected_testing"),
    [
        (PartitionConfiguration(method="train-test-split"), False, (("5", "6"),)),
        (PartitionConfiguration(method="k-fold", n_splits=3), False, (("1", "2"), ("3", "4"), ("5", "6"))),
        (PartitionConfiguration(method="stratified-k-fold", n_splits=3), False, (("1", "2"), ("3", "4"), ("5", "6"))),
        (PartitionConfiguration(method="leave-one-out"), False, (("1",), ("2",), ("3",), ("4",), ("5",), ("6",))),
        (PartitionConfiguration(method="group-train-test-split", train_size=2, test_size=1), True, (("5", "6"),)),
        (PartitionConfiguration(method="group-k-fold", n_splits=3), True, (("1", "2"), ("3", "4"), ("5", "6"))),
        (PartitionConfiguration(method="leave-one-group-out"), True, (("1", "2"), ("3", "4"), ("5", "6"))),
    ],
)
def test_realize_partition_schedule_supports_each_method(
    split_reference: PartitionReference,
    configuration: PartitionConfiguration,
    grouped: bool,
    expected_testing: tuple[tuple[str, ...], ...],
) -> None:
    """Realize each method and preserve the root reference and fold order."""
    samples = _split_samples(6)
    if grouped:
        samples = tuple(replace(sample, group=str(index // 2)) for index, sample in enumerate(samples))

    schedule = realize_partition_schedule(split_reference, configuration, samples=samples)

    assert schedule.reference is split_reference
    assert tuple(fold.fold_id for fold in schedule.folds) == tuple(str(n) for n in range(1, len(expected_testing) + 1))
    assert tuple(fold.testing_sample_ids for fold in schedule.folds) == expected_testing
    for fold in schedule.folds:
        assert fold.training_sample_ids == tuple(
            sample.sample_id for sample in samples if sample.sample_id not in fold.testing_sample_ids
        )


@pytest.mark.parametrize(
    ("train_size", "test_size", "expected"),
    [(0.72, 0.28, (72, 28)), (0.86, 0.14, (86, 14)), (None, 0.28, (72, 28)), (0.57, None, (57, 43))],
)
def test_realize_partition_schedule_rounds_decimal_sizes_exactly(
    split_reference: PartitionReference,
    train_size: float | None,
    test_size: float | None,
    expected: tuple[int, int],
) -> None:
    """Round holdout fractions without binary overshoot at integer boundaries."""
    configuration = PartitionConfiguration(method="train-test-split", train_size=train_size, test_size=test_size)

    (fold,) = realize_partition_schedule(split_reference, configuration, samples=_split_samples(100)).folds

    assert (len(fold.training_sample_ids), len(fold.testing_sample_ids)) == expected


def test_partition_configuration_rejects_train_size_for_k_fold() -> None:
    """Reject explicit holdout sizes while allowing omitted sizes for cross-validation."""
    validate_partition_configuration(PartitionConfiguration(method="k-fold", n_splits=2))
    with pytest.raises(ValueError, match="k-fold does not accept train_size"):
        validate_partition_configuration(PartitionConfiguration(method="k-fold", n_splits=2, train_size=2))


@pytest.mark.parametrize(
    ("targets", "expected_error"),
    [(("a", "a", "a", "a", "a", "b"), "has 1 test-eligible samples"), (("a",) * 6, "two or more eligible classes")],
)
def test_realize_partition_schedule_rejects_insufficient_stratification(
    split_reference: PartitionReference, targets: tuple[str, ...], expected_error: str
) -> None:
    """Reject a rare class or single-class dataset under strict stratification."""
    samples = tuple(replace(sample, target=target) for sample, target in zip(_split_samples(6), targets, strict=True))
    configuration = PartitionConfiguration(method="stratified-k-fold", n_splits=3)

    with pytest.raises(ValueError, match=expected_error):
        realize_partition_schedule(split_reference, configuration, samples=samples)


def test_realize_partition_schedule_checks_stratified_training_eligibility(
    split_reference: PartitionReference,
) -> None:
    """Reject a fold that holds out the only train-eligible sample of a class."""
    samples = tuple(
        replace(sample, train_mask=int(index not in (2, 4))) for index, sample in enumerate(_split_samples(6))
    )
    configuration = PartitionConfiguration(method="stratified-k-fold", n_splits=3)

    with pytest.raises(ValueError, match="fold 1 has no eligible training sample for class 'a'"):
        realize_partition_schedule(split_reference, configuration, samples=samples)


@pytest.mark.parametrize(
    "configuration",
    [
        PartitionConfiguration(method="leave-one-out"),
        PartitionConfiguration(method="leave-one-group-out"),
        PartitionConfiguration(method="group-k-fold", n_splits=2),
    ],
)
def test_realize_partition_schedule_excludes_training_only_units_from_testing(
    split_reference: PartitionReference, configuration: PartitionConfiguration
) -> None:
    """Keep training-only units available without allocating empty testing folds."""
    first, second, third, fourth, *_ = _split_samples(6)
    samples = (replace(first, test_mask=0), replace(second, test_mask=0), third, fourth)

    schedule = realize_partition_schedule(split_reference, configuration, samples=samples)

    assert tuple(fold.testing_sample_ids for fold in schedule.folds) == (("3",), ("4",))
    assert all(fold.training_sample_ids[:2] == ("1", "2") for fold in schedule.folds)


def test_realize_partition_schedule_excludes_entire_held_out_group_from_training(
    split_reference: PartitionReference,
) -> None:
    """Exclude a training-only member when another member of its group is held out."""
    samples = tuple(
        replace(sample, group=str(index // 2), test_mask=int(index != 1))
        for index, sample in enumerate(_split_samples(6))
    )
    configuration = PartitionConfiguration(method="leave-one-group-out")

    first_fold = realize_partition_schedule(split_reference, configuration, samples=samples).folds[0]

    assert first_fold.training_sample_ids == ("3", "4", "5", "6")
    assert first_fold.testing_sample_ids == ("1",)


def test_realize_partition_schedule_reserves_test_only_units_for_holdout(
    split_reference: PartitionReference,
) -> None:
    """Preserve the only two training candidates when selecting the testing unit."""
    first, second, third, *_ = _split_samples(6)
    samples = (replace(first, train_mask=0), second, third)
    configuration = PartitionConfiguration(method="train-test-split", train_size=2, test_size=1)

    (fold,) = realize_partition_schedule(split_reference, configuration, samples=samples).folds

    assert fold.training_sample_ids == ("2", "3")
    assert fold.testing_sample_ids == ("1",)


def test_realize_partition_schedule_reports_undersized_training_fold(split_reference: PartitionReference) -> None:
    """Report the final training minimum when no eligible assignment can reach it."""
    first, second, third, *_ = _split_samples(6)
    samples = (first, replace(second, train_mask=0), replace(third, train_mask=0))
    configuration = PartitionConfiguration(method="leave-one-out")

    with pytest.raises(ValueError, match=r"folds\[0\] must have at least two training samples"):
        realize_partition_schedule(split_reference, configuration, samples=samples)


def test_realize_partition_schedule_preserves_numpy_string_fields(split_reference: PartitionReference) -> None:
    """Use the existing string-family validation for nested identifiers and sample metadata."""
    reference = replace(split_reference, dataset_id=DatasetId(np.str_("0123456789ab")))
    samples = tuple(
        replace(sample, sample_id=SampleId(np.str_(sample.sample_id)), sources=np.str_("sample.csv"))
        for sample in _split_samples(6)
    )
    configuration = PartitionConfiguration(method="stratified-k-fold", n_splits=2)

    schedule = realize_partition_schedule(reference, configuration, samples=samples)

    assert isinstance(schedule.reference.dataset_id, np.str_)
    assert isinstance(schedule.folds[0].testing_sample_ids[0], np.str_)


def test_realize_partition_schedule_stratifies_whole_eligible_groups(
    split_reference: PartitionReference,
) -> None:
    """Combine class-specific groups and keep training-only groups out of testing."""
    targets = ("a", "a", "b", "b", "a", "a", "b", "b", "a", "b")
    samples = tuple(
        replace(sample, target=np.str_(target), group=str(index // 2), test_mask=int(index < 8))
        for index, (sample, target) in enumerate(zip(_split_samples(10), targets, strict=True))
    )
    configuration = PartitionConfiguration(method="stratified-group-k-fold", n_splits=2)

    schedule = realize_partition_schedule(split_reference, configuration, samples=samples)

    assert tuple(fold.testing_sample_ids for fold in schedule.folds) == (
        ("1", "2", "7", "8"),
        ("3", "4", "5", "6"),
    )
    for fold in schedule.folds:
        assert fold.training_sample_ids[-2:] == ("9", "10")
        for group in ("0", "1", "2", "3", "4"):
            group_ids = {sample.sample_id for sample in samples if sample.group == group}
            in_training = group_ids.intersection(fold.training_sample_ids)
            in_testing = group_ids.intersection(fold.testing_sample_ids)
            assert not (in_training and in_testing)


def test_realize_partition_schedule_counts_distinct_test_eligible_groups_per_class(
    split_reference: PartitionReference,
) -> None:
    """Reject a class concentrated in one group despite having enough samples."""
    samples = tuple(
        replace(sample, group="class-a" if sample.target == "a" else sample.group) for sample in _split_samples(6)
    )
    configuration = PartitionConfiguration(method="stratified-group-k-fold", n_splits=2)

    with pytest.raises(ValueError, match="Class 'a' has 1 test-eligible groups"):
        realize_partition_schedule(split_reference, configuration, samples=samples)


def test_realize_partition_schedule_rejects_stratified_group_that_exhausts_training(
    split_reference: PartitionReference,
) -> None:
    """Reject holding out the group that contains all train-eligible samples."""
    samples = tuple(
        replace(sample, group=str(index // 2), train_mask=int(index < 2))
        for index, sample in enumerate(_split_samples(6))
    )
    configuration = PartitionConfiguration(method="stratified-group-k-fold", n_splits=2)

    with pytest.raises(ValueError, match="Cannot place test-eligible group '0'.*at least two training samples"):
        realize_partition_schedule(split_reference, configuration, samples=samples)


@pytest.mark.parametrize(
    "group_counts",
    [
        ((10, 0, 0), (10, 0, 0), (1, 1, 0), (0, 10, 0), (0, 10, 0)),
        ((1, 0, 1), (0, 0, 2), (2, 0, 2), (0, 1, 1), (0, 2, 1), (1, 1, 0)),
    ],
    ids=["mixed-group-priority", "exact-reassignment"],
)
def test_realize_partition_schedule_recovers_valid_grouped_stratification(
    split_reference: PartitionReference,
    group_counts: tuple[tuple[int, int, int], ...],
) -> None:
    """Admit both the ordering counterexample and a case requiring exact reassignment."""
    rows = [
        (str(group), label)
        for group, counts in enumerate(group_counts)
        for label, count in zip(("A", "B", "C"), counts, strict=True)
        for _ in range(count)
    ]
    samples = tuple(
        replace(sample, group=group, target=label)
        for sample, (group, label) in zip(_split_samples(len(rows)), rows, strict=True)
    )
    configuration = PartitionConfiguration(method="stratified-group-k-fold", n_splits=3)

    schedule = realize_partition_schedule(split_reference, configuration, samples=samples)

    expected_classes = {label for _, label in rows}
    seen: set[SampleId] = set()
    assert len(schedule.folds) == 3
    for fold in schedule.folds:
        training_ids = set(fold.training_sample_ids)
        testing_ids = set(fold.testing_sample_ids)
        assert len(training_ids) >= 2
        assert {sample.target for sample in samples if sample.sample_id in training_ids} == expected_classes
        assert {sample.target for sample in samples if sample.sample_id in testing_ids} == expected_classes
        assert {sample.group for sample in samples if sample.sample_id in training_ids}.isdisjoint(
            sample.group for sample in samples if sample.sample_id in testing_ids
        )
        assert seen.isdisjoint(testing_ids)
        seen.update(testing_ids)

    assert seen == {sample.sample_id for sample in samples}


@pytest.mark.parametrize(
    ("fold_count", "group_count", "expected_sizes"),
    [(2, 10, [50, 50]), (3, 6, [20, 20, 20])],
)
def test_recover_stratified_group_test_blocks_balances_equal_groups(
    fold_count: int,
    group_count: int,
    expected_sizes: list[int],
) -> None:
    """Choose balanced testing blocks even when a skewed assignment is admissible first."""
    groups = list(range(group_count))
    testing_counts = {index: Counter[str]({"A": 5, "B": 5}) for index in groups}
    training_sizes = dict.fromkeys(groups, 10)

    blocks = _recover_stratified_group_test_blocks(
        groups,
        testing_counts,
        {"A": set(groups), "B": set(groups)},
        training_sizes,
        fold_count,
        "Greedy allocation failed.",
        search_limit=fold_count ** (group_count - 1),
    )

    assert [sum(testing_counts[index].total() for index in block) for block in blocks] == expected_sizes


@pytest.mark.parametrize(
    ("search_limit", "expected_error"),
    [
        (243, None),
        (242, "Exact reassignment exceeds the 242-assignment search limit"),
        (0, "Exact reassignment is disabled"),
        (-1, "search_limit must be nonnegative"),
    ],
)
def test_realize_partition_schedule_enforces_grouped_search_budget(
    split_reference: PartitionReference, search_limit: int, expected_error: str | None
) -> None:
    """Allow an exact-fit budget and reject insufficient, disabled, or invalid limits."""
    group_counts = ((1, 0, 1), (0, 0, 2), (2, 0, 2), (0, 1, 1), (0, 2, 1), (1, 1, 0))
    rows = [
        (str(group), label)
        for group, counts in enumerate(group_counts)
        for label, count in zip(("A", "B", "C"), counts, strict=True)
        for _ in range(count)
    ]
    samples = tuple(
        replace(sample, group=group, target=label)
        for sample, (group, label) in zip(_split_samples(len(rows)), rows, strict=True)
    )
    configuration = PartitionConfiguration(method="stratified-group-k-fold", n_splits=3)

    if expected_error is not None:
        with pytest.raises(ValueError, match=expected_error):
            realize_partition_schedule(split_reference, configuration, samples=samples, search_limit=search_limit)
        return

    schedule = realize_partition_schedule(split_reference, configuration, samples=samples, search_limit=search_limit)

    assert len(schedule.folds) == 3


def test_realize_partition_schedule_accepts_greedy_success_with_search_disabled(
    split_reference: PartitionReference,
) -> None:
    """Permit valid greedy grouped folds when exact reassignment is disabled."""
    samples = tuple(replace(sample, group=str(index // 2)) for index, sample in enumerate(_split_samples(6)))
    configuration = PartitionConfiguration(method="stratified-group-k-fold", n_splits=3)

    schedule = realize_partition_schedule(split_reference, configuration, samples=samples, search_limit=0)

    assert tuple(fold.testing_sample_ids for fold in schedule.folds) == (("1", "2"), ("3", "4"), ("5", "6"))
