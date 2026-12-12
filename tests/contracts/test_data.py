"""Tests for dataset and partition contracts."""

from collections.abc import Callable, Hashable
from dataclasses import FrozenInstanceError, replace
from typing import cast

import numpy as np
import pytest

from cocoonet._contracts.data import (
    FoldRecord,
    PartitionConfiguration,
    PartitionReference,
    PartitionSchedule,
    SampleRecord,
    SourceReference,
    validate_partition_schedule,
    validate_sample_record,
    validate_source_reference,
)
from cocoonet._contracts.identity import DatasetId, FoldId, PartitionId, SampleId, TargetValue


def test_source_reference_preserves_exact_path_identity() -> None:
    """Preserve path spelling and distinguish different logical references."""
    reference = "Samples/source.csv"
    same = "Samples/source.csv"
    different_case = "samples/source.csv"
    different_file = "Samples/other.csv"

    for candidate in (reference, same, different_case, different_file):
        validate_source_reference(candidate)

    assert reference == "Samples/source.csv"
    assert reference == same
    assert reference != different_case
    assert reference != different_file


@pytest.mark.parametrize(
    "relative_path",
    [
        "source.csv",
        "Samples/source.csv",
        "tables/source file.csv",
        "dataset/feature:name.csv",
        "measurements/样本.csv",
    ],
)
def test_validate_source_reference_accepts_logical_relative_paths(
    relative_path: str,
) -> None:
    """Accept nonempty slash-separated logical references without normalization."""
    reference = relative_path

    validate_source_reference(reference)

    assert reference == relative_path


@pytest.mark.parametrize(
    ("relative_path", "expected_message"),
    [
        ("", "nonempty string"),
        (
            "/dataset/source.csv",
            "leading '/'",
        ),
        (
            "C:/dataset/source.csv",
            "no drive prefix",
        ),
        (
            "c:dataset/source.csv",
            "no drive prefix",
        ),
        (
            r"dataset\source.csv",
            "backslash",
        ),
        (
            ".",
            "must not be empty, '.', or '..'",
        ),
        (
            "..",
            "must not be empty, '.', or '..'",
        ),
        (
            "dataset/./source.csv",
            "must not be empty, '.', or '..'",
        ),
        (
            "dataset/../source.csv",
            "must not be empty, '.', or '..'",
        ),
        (
            "dataset//source.csv",
            "must not be empty, '.', or '..'",
        ),
        (
            "dataset/",
            "must not be empty, '.', or '..'",
        ),
    ],
)
def test_validate_source_reference_rejects_invalid_logical_paths(
    relative_path: str,
    expected_message: str,
) -> None:
    """Reject logical paths that are empty, platform-specific, or ambiguous."""
    reference = relative_path

    with pytest.raises(ValueError) as error:
        validate_source_reference(reference)

    assert expected_message in str(error.value)


@pytest.mark.parametrize(
    "value",
    [None, 1, True, b"source.csv", {"relative_path": "source.csv"}, object()],
)
def test_validate_source_reference_rejects_other_objects(value: object) -> None:
    """Reject values that are not logical path strings."""
    with pytest.raises(TypeError) as error:
        validate_source_reference(cast(SourceReference, value))

    message = str(error.value)
    assert "path: source" in message
    assert "expected: builtins.str" in message
    assert f"got type: {type(value).__module__}.{type(value).__qualname__}" in message


def test_validate_source_reference_rejects_non_string_path() -> None:
    """Reject a source reference whose logical path is not text."""
    reference = cast(str, 1)

    with pytest.raises(TypeError) as error:
        validate_source_reference(reference)

    message = str(error.value)
    assert "path: source" in message
    assert "expected: builtins.str" in message
    assert "got type: builtins.int" in message
    assert "got value: 1" in message


def test_validate_source_reference_does_not_require_physical_file() -> None:
    """Validate a logical reference without checking host filesystem state."""
    reference = "not-created/feature:name.csv"

    validate_source_reference(reference)

    assert reference == "not-created/feature:name.csv"


@pytest.mark.parametrize("target", ["positive", 2.5])
def test_sample_record_preserves_metadata_association(target: TargetValue) -> None:
    """Preserve distinct sample identifiers, eligibility, target, and sources.

    Parameters
    ----------
    target : TargetValue
        Classification or regression target associated with the sample.
    """
    sources = "measurements/specimen-a.csv"
    sample = SampleRecord(
        sample_id=SampleId("sample-7"),
        sample_label="specimen-a",
        group="batch-2",
        train_mask=1,
        test_mask=0,
        target=target,
        sources=sources,
    )

    assert (
        sample.sample_id,
        sample.sample_label,
        sample.group,
        sample.train_mask,
        sample.test_mask,
        sample.target,
        sample.sources,
    ) == (SampleId("sample-7"), "specimen-a", "batch-2", 1, 0, target, sources)


@pytest.mark.parametrize(
    "field",
    ["sample_id", "sample_label", "group", "train_mask", "test_mask", "target", "sources"],
)
def test_sample_record_rejects_metadata_mutation(field: str) -> None:
    """Prevent reassignment of the sample's recorded metadata.

    Parameters
    ----------
    field : str
        Metadata field whose reassignment must fail.
    """
    sample = SampleRecord(
        sample_id=SampleId("sample-7"),
        sample_label="specimen-a",
        group="batch-2",
        train_mask=1,
        test_mask=0,
        target="positive",
        sources="tables/samples.csv",
    )

    # Exercise runtime mutation rejection without a statically invalid assignment.
    with pytest.raises(FrozenInstanceError):
        sample.__setattr__(field, object())


@pytest.fixture
def valid_sample_record() -> SampleRecord:
    """Provide a valid normalized sample record for focused validator tests."""
    return SampleRecord(
        sample_id=SampleId("sample-7"),
        sample_label="specimen-a",
        group="batch-2",
        train_mask=1,
        test_mask=1,
        target="positive",
        sources="tables/samples.csv",
    )


@pytest.mark.parametrize(
    ("train_mask", "test_mask"),
    [(0, 0), (0, 1), (1, 0), (1, 1)],
)
def test_validate_sample_record_accepts_normalized_masks_and_file_path(
    valid_sample_record: SampleRecord,
    train_mask: int,
    test_mask: int,
) -> None:
    """Accept every normalized mask combination with a logical file path."""
    sources = "measurements/specimen-a.csv"
    sample = replace(
        valid_sample_record,
        train_mask=train_mask,
        test_mask=test_mask,
        target=2.5,
        sources=sources,
    )

    validate_sample_record(sample)

    assert sample.train_mask == train_mask
    assert sample.test_mask == test_mask
    assert sample.target == 2.5
    assert sample.sources == sources


def test_validate_sample_record_rejects_other_objects() -> None:
    """Reject values that are not sample records."""
    value = object()

    with pytest.raises(TypeError) as error:
        validate_sample_record(cast(SampleRecord, value))

    message = str(error.value)
    assert "path: value" in message
    assert "expected: cocoonet._contracts.data.SampleRecord" in message
    assert "got type: builtins.object" in message


@pytest.mark.parametrize(
    ("field", "train_mask", "test_mask"),
    [
        ("train_mask", -1, 1),
        ("train_mask", 2, 1),
        ("test_mask", 1, -1),
        ("test_mask", 1, 2),
    ],
)
def test_validate_sample_record_rejects_masks_outside_binary_domain(
    valid_sample_record: SampleRecord,
    field: str,
    train_mask: int,
    test_mask: int,
) -> None:
    """Reject integer eligibility masks other than exactly zero or one."""
    sample = replace(
        valid_sample_record,
        train_mask=train_mask,
        test_mask=test_mask,
    )

    with pytest.raises(ValueError, match=rf"{field} must be exactly 0 or 1"):
        validate_sample_record(sample)


@pytest.mark.parametrize(
    ("field", "train_mask", "test_mask"),
    [
        ("train_mask", True, 1),
        ("test_mask", 1, False),
    ],
)
def test_validate_sample_record_rejects_boolean_masks(
    valid_sample_record: SampleRecord,
    field: str,
    train_mask: object,
    test_mask: object,
) -> None:
    """Reject booleans even though bool is a subclass of int."""
    sample = replace(
        valid_sample_record,
        train_mask=cast(int, train_mask),
        test_mask=cast(int, test_mask),
    )

    with pytest.raises(TypeError) as error:
        validate_sample_record(sample)

    message = str(error.value)
    assert f"path: {field}" in message
    assert "expected: builtins.int" in message
    assert "got type: builtins.bool" in message


def test_validate_sample_record_validates_identity_and_labels(
    valid_sample_record: SampleRecord,
) -> None:
    """Apply the established identifier and scalar-label value contracts."""
    invalid_records = (
        (replace(valid_sample_record, sample_id=SampleId("")), "sample_id"),
        (replace(valid_sample_record, sample_label=cast(str, float("nan"))), "sample_label"),
        (replace(valid_sample_record, group=cast(str, float("inf"))), "group"),
    )

    for sample, expected_field in invalid_records:
        error_type = ValueError if expected_field == "sample_id" else TypeError
        with pytest.raises(error_type) as error:
            validate_sample_record(sample)

        assert expected_field in str(error.value)


def test_validate_sample_record_rejects_non_scalar_target(
    valid_sample_record: SampleRecord,
) -> None:
    """Reject a target outside the declared scalar target vocabulary."""
    sample = replace(
        valid_sample_record,
        target=cast(TargetValue, ["positive"]),
    )

    with pytest.raises(TypeError) as error:
        validate_sample_record(sample)

    message = str(error.value)
    assert "path: target" in message
    assert "got type: builtins.list" in message


def test_validate_sample_record_accepts_inline_features(
    valid_sample_record: SampleRecord,
) -> None:
    """Preserve inline features at the supplied precision."""
    features = (np.float32(1), np.float32(2))
    sample = replace(valid_sample_record, sources=features)
    validate_sample_record(sample)
    assert sample.sources is features


@pytest.mark.parametrize(
    "sources",
    [("tables/samples.csv", np.float32(1)), (np.float16(1), np.float32(2))],
)
def test_validate_sample_record_rejects_mixed_inline_payloads(
    valid_sample_record: SampleRecord,
    sources: object,
) -> None:
    """Require one supported float precision throughout an inline tuple."""
    sample = cast(Callable[..., SampleRecord], replace)(valid_sample_record, sources=sources)
    with pytest.raises(TypeError, match="sources"):
        validate_sample_record(sample)


def test_validate_sample_record_validates_file_reference(
    valid_sample_record: SampleRecord,
) -> None:
    """Report an invalid logical source reference."""
    sample = replace(
        valid_sample_record,
        sources="../samples.csv",
    )

    with pytest.raises(ValueError) as error:
        validate_sample_record(sample)

    message = str(error.value)
    assert "sources is invalid" in message
    assert "must not be empty, '.', or '..'" in message


def test_validate_sample_record_allows_sources_shared_by_samples(
    valid_sample_record: SampleRecord,
) -> None:
    """Allow distinct samples to reference the same underlying source file."""
    shared_source = "tables/samples.csv"
    first = replace(valid_sample_record, sources=shared_source)
    second = replace(
        valid_sample_record,
        sample_id=SampleId("sample-8"),
        sample_label="specimen-b",
        sources=shared_source,
    )

    validate_sample_record(first)
    validate_sample_record(second)


def test_partition_reference_equality_uses_both_identities() -> None:
    """Distinguish references when either partition or dataset identity differs."""
    reference = PartitionReference(
        partition_id=PartitionId("partition-a"),
        dataset_id=DatasetId("dataset-a"),
    )
    same = PartitionReference(
        partition_id=PartitionId("partition-a"),
        dataset_id=DatasetId("dataset-a"),
    )
    other_partition = PartitionReference(
        partition_id=PartitionId("partition-b"),
        dataset_id=DatasetId("dataset-a"),
    )
    other_dataset = PartitionReference(
        partition_id=PartitionId("partition-a"),
        dataset_id=DatasetId("dataset-b"),
    )

    assert reference == same
    assert reference != other_partition
    assert reference != other_dataset


@pytest.mark.parametrize("field", ["partition_id", "dataset_id"])
def test_partition_reference_rejects_identity_mutation(field: str) -> None:
    """Prevent reassignment of either recorded identity.

    Parameters
    ----------
    field : str
        Identity field whose reassignment must fail.
    """
    reference = PartitionReference(
        partition_id=PartitionId("partition-a"),
        dataset_id=DatasetId("dataset-a"),
    )

    # Exercise runtime mutation rejection without a statically invalid assignment.
    with pytest.raises(FrozenInstanceError):
        reference.__setattr__(field, "replacement")


def test_fold_record_preserves_identity_and_membership_order() -> None:
    """Preserve the fold identity and distinct ordered population memberships."""
    fold = FoldRecord(
        fold_id=FoldId("fold-2"),
        training_sample_ids=(SampleId("sample-7"), SampleId("sample-3")),
        testing_sample_ids=(SampleId("sample-9"), SampleId("sample-1")),
    )

    assert fold.fold_id == FoldId("fold-2")
    assert fold.training_sample_ids == (SampleId("sample-7"), SampleId("sample-3"))
    assert fold.testing_sample_ids == (SampleId("sample-9"), SampleId("sample-1"))


@pytest.mark.parametrize(
    "field",
    ["fold_id", "training_sample_ids", "testing_sample_ids"],
)
def test_fold_record_rejects_identity_or_membership_mutation(field: str) -> None:
    """Prevent reassignment of the fold identity or recorded memberships.

    Parameters
    ----------
    field : str
        Identity or membership field whose reassignment must fail.
    """
    fold = FoldRecord(
        fold_id=FoldId("fold-2"),
        training_sample_ids=(SampleId("sample-7"),),
        testing_sample_ids=(SampleId("sample-9"),),
    )

    # Exercise runtime mutation rejection without a statically invalid assignment.
    with pytest.raises(FrozenInstanceError):
        fold.__setattr__(field, object())


@pytest.fixture
def candidate_partition_schedule() -> PartitionSchedule:
    """Provide an ordered schedule with distinct training and testing masks."""
    return PartitionSchedule(
        reference=PartitionReference(
            partition_id=PartitionId("partition-a"),
            dataset_id=DatasetId("dataset-a"),
        ),
        configuration=PartitionConfiguration(method="k-fold", n_splits=2),
        sample_id_map=(SampleId("sample-7"), SampleId("sample-3"), SampleId("sample-9")),
        fold_id_map=(FoldId("fold-2"), FoldId("fold-1")),
        training_sample_mask=np.array([[True, False], [False, True], [True, True]], dtype=np.bool_),
        testing_sample_mask=np.array([[False, True], [True, False], [False, False]], dtype=np.bool_),
    )


def test_partition_schedule_preserves_association_and_order(
    candidate_partition_schedule: PartitionSchedule,
) -> None:
    """Preserve the reference, configuration, and both mask axes."""
    schedule = candidate_partition_schedule

    assert schedule.reference == PartitionReference(
        partition_id=PartitionId("partition-a"),
        dataset_id=DatasetId("dataset-a"),
    )
    assert schedule.configuration == PartitionConfiguration(method="k-fold", n_splits=2)
    assert schedule.sample_id_map == (SampleId("sample-7"), SampleId("sample-3"), SampleId("sample-9"))
    assert schedule.fold_id_map == (FoldId("fold-2"), FoldId("fold-1"))
    np.testing.assert_array_equal(schedule.training_sample_mask, [[True, False], [False, True], [True, True]])
    np.testing.assert_array_equal(schedule.testing_sample_mask, [[False, True], [True, False], [False, False]])


def test_partition_schedule_compares_mask_values(
    candidate_partition_schedule: PartitionSchedule,
) -> None:
    """Compare separately allocated masks by value and detect a changed bit."""
    schedule = candidate_partition_schedule
    training = schedule.training_sample_mask.copy()
    testing = schedule.testing_sample_mask.copy()

    assert schedule == replace(schedule, training_sample_mask=training, testing_sample_mask=testing)

    training[0, 0] = False
    assert schedule != replace(schedule, training_sample_mask=training)

    testing[0, 1] = False
    assert schedule != replace(schedule, testing_sample_mask=testing)


def test_partition_schedule_is_unhashable(
    candidate_partition_schedule: PartitionSchedule,
) -> None:
    """Keep schedules with mutable mask arrays out of hash-based collections."""
    assert not isinstance(candidate_partition_schedule, Hashable)


@pytest.mark.parametrize(
    "field",
    [
        "reference",
        "configuration",
        "sample_id_map",
        "fold_id_map",
        "training_sample_mask",
        "testing_sample_mask",
    ],
)
def test_partition_schedule_rejects_field_mutation(
    candidate_partition_schedule: PartitionSchedule,
    field: str,
) -> None:
    """Prevent reassignment of the candidate schedule's recorded fields."""
    with pytest.raises(FrozenInstanceError):
        candidate_partition_schedule.__setattr__(field, object())


@pytest.fixture
def valid_partition_samples(
    valid_sample_record: SampleRecord,
) -> tuple[SampleRecord, ...]:
    """Provide samples in dataset order with a shared source and distinct groups."""
    shared_source = "tables/samples.csv"
    first = replace(
        valid_sample_record,
        sample_id=SampleId("sample-1"),
        sample_label="specimen-a",
        group="group-a",
        sources=shared_source,
    )
    second = replace(
        valid_sample_record,
        sample_id=SampleId("sample-2"),
        sample_label="specimen-b",
        group="group-b",
        sources=shared_source,
    )
    return second, first


@pytest.fixture
def valid_partition_schedule(valid_partition_samples: tuple[SampleRecord, ...]) -> PartitionSchedule:
    """Provide a valid schedule with masks aligned to the dataset rows."""
    return PartitionSchedule(
        reference=PartitionReference(
            partition_id=PartitionId("partition-a"),
            dataset_id=DatasetId("dataset-a"),
        ),
        configuration=PartitionConfiguration(method="k-fold", n_splits=2),
        sample_id_map=tuple(sample.sample_id for sample in valid_partition_samples),
        fold_id_map=(FoldId("fold-1"),),
        training_sample_mask=np.array([[False], [True]], dtype=np.bool_),
        testing_sample_mask=np.array([[True], [False]], dtype=np.bool_),
    )


def test_validate_partition_schedule_accepts_valid_associations(
    valid_partition_schedule: PartitionSchedule,
    valid_partition_samples: tuple[SampleRecord, ...],
) -> None:
    """Accept aligned selections even when the populations share a source file."""
    validate_partition_schedule(valid_partition_schedule, samples=valid_partition_samples)


def test_validate_partition_schedule_allows_empty_populations_and_cross_fold_reuse(
    valid_partition_schedule: PartitionSchedule,
    valid_partition_samples: tuple[SampleRecord, ...],
) -> None:
    """Allow empty columns and the same sample in different folds."""
    schedule = replace(
        valid_partition_schedule,
        fold_id_map=(FoldId("fold-1"), FoldId("fold-2"), FoldId("fold-3")),
        training_sample_mask=np.array([[False, True, False], [True, False, False]]),
        testing_sample_mask=np.array([[True, False, False], [False, True, False]]),
    )

    validate_partition_schedule(schedule, samples=valid_partition_samples)


def test_validate_partition_schedule_allows_repeated_groups_within_population(
    valid_partition_schedule: PartitionSchedule,
    valid_partition_samples: tuple[SampleRecord, ...],
) -> None:
    """Allow a group to repeat within one population."""
    testing, training = valid_partition_samples
    additional = replace(training, sample_id=SampleId("sample-3"), sample_label="specimen-c")
    samples = (testing, training, additional)
    schedule = replace(
        valid_partition_schedule,
        sample_id_map=tuple(sample.sample_id for sample in samples),
        training_sample_mask=np.array([[False], [True], [True]]),
        testing_sample_mask=np.array([[True], [False], [False]]),
    )

    validate_partition_schedule(schedule, samples=samples)


def test_validate_partition_schedule_rejects_other_objects() -> None:
    """Reject values that are not partition schedules."""
    with pytest.raises(TypeError, match="PartitionSchedule"):
        validate_partition_schedule(cast(PartitionSchedule, object()), samples=())


def test_validate_partition_schedule_requires_records(
    valid_partition_schedule: PartitionSchedule,
    valid_partition_samples: tuple[SampleRecord, ...],
) -> None:
    """Require at least one dataset record and one fold ID."""
    with pytest.raises(ValueError, match="samples must contain at least one"):
        validate_partition_schedule(valid_partition_schedule, samples=())

    with pytest.raises(ValueError, match="fold_id_map must contain at least one"):
        validate_partition_schedule(replace(valid_partition_schedule, fold_id_map=()), samples=valid_partition_samples)


def test_validate_partition_schedule_validates_nested_records(
    valid_partition_schedule: PartitionSchedule,
    valid_partition_samples: tuple[SampleRecord, ...],
) -> None:
    """Identify invalid partition, sample, and fold records."""
    first, second = valid_partition_samples
    invalid_reference = replace(valid_partition_schedule.reference, partition_id=PartitionId(""))

    with pytest.raises(ValueError, match=r"reference\.partition_id"):
        validate_partition_schedule(
            replace(valid_partition_schedule, reference=invalid_reference), samples=valid_partition_samples
        )

    with pytest.raises(ValueError, match=r"samples\[0\]"):
        validate_partition_schedule(
            valid_partition_schedule, samples=(replace(first, sources="../samples.csv"), second)
        )

    with pytest.raises(ValueError, match=r"fold_id_map\[0\]"):
        validate_partition_schedule(
            replace(valid_partition_schedule, fold_id_map=(FoldId(""),)), samples=valid_partition_samples
        )


def test_validate_partition_schedule_rejects_duplicate_scoped_values(
    valid_partition_schedule: PartitionSchedule,
    valid_partition_samples: tuple[SampleRecord, ...],
) -> None:
    """Reject duplicate dataset IDs, sample labels, and fold IDs."""
    first, second = valid_partition_samples

    with pytest.raises(ValueError, match="sample_id must be unique"):
        validate_partition_schedule(
            valid_partition_schedule, samples=(first, replace(second, sample_id=first.sample_id))
        )

    with pytest.raises(ValueError, match="sample_label must be unique"):
        validate_partition_schedule(
            valid_partition_schedule, samples=(first, replace(second, sample_label=first.sample_label))
        )

    fold_id = valid_partition_schedule.fold_id_map[0]
    with pytest.raises(ValueError, match=r"fold_id_map\[1\] must be unique"):
        validate_partition_schedule(
            replace(valid_partition_schedule, fold_id_map=(fold_id, fold_id)), samples=valid_partition_samples
        )


@pytest.mark.parametrize(
    "sample_id_map",
    [
        (SampleId("sample-1"), SampleId("sample-2")),
        (SampleId("sample-2"), SampleId("unknown")),
        (SampleId("sample-2"), SampleId("sample-2")),
        (SampleId("sample-2"),),
    ],
)
def test_validate_partition_schedule_rejects_misaligned_sample_axis(
    valid_partition_schedule: PartitionSchedule,
    valid_partition_samples: tuple[SampleRecord, ...],
    sample_id_map: tuple[SampleId, ...],
) -> None:
    """Reject reordered, unknown, repeated, and missing sample IDs."""
    schedule = replace(valid_partition_schedule, sample_id_map=sample_id_map)

    with pytest.raises(ValueError, match="sample_id_map must match"):
        validate_partition_schedule(schedule, samples=valid_partition_samples)


def test_validate_partition_schedule_rejects_overlap(
    valid_partition_schedule: PartitionSchedule,
    valid_partition_samples: tuple[SampleRecord, ...],
) -> None:
    """Reject a sample selected on both sides of one fold."""
    schedule = replace(valid_partition_schedule, testing_sample_mask=np.array([[False], [True]]))

    with pytest.raises(ValueError, match="selected for both training and testing"):
        validate_partition_schedule(schedule, samples=valid_partition_samples)


@pytest.mark.parametrize(("index", "field"), [(1, "train_mask"), (0, "test_mask")])
def test_validate_partition_schedule_enforces_membership_masks(
    valid_partition_schedule: PartitionSchedule,
    valid_partition_samples: tuple[SampleRecord, ...],
    index: int,
    field: str,
) -> None:
    """Enforce the corresponding eligibility flag for each population."""
    first, second = valid_partition_samples
    if index == 1:
        samples = (first, replace(second, train_mask=0))
    else:
        samples = (replace(first, test_mask=0), second)

    with pytest.raises(ValueError, match=rf"requires {field} == 1"):
        validate_partition_schedule(valid_partition_schedule, samples=samples)


def test_validate_partition_schedule_rejects_group_leakage(
    valid_partition_schedule: PartitionSchedule,
    valid_partition_samples: tuple[SampleRecord, ...],
) -> None:
    """Reject a group shared by distinct training and testing samples."""
    first, second = valid_partition_samples

    with pytest.raises(ValueError, match="disjoint training and testing groups"):
        validate_partition_schedule(valid_partition_schedule, samples=(first, replace(second, group=first.group)))


@pytest.mark.parametrize(
    "target",
    [
        np.str_("positive"),
        0.0,
        -0.0,
        np.float16(0.5),
        np.float32(0.5),
        np.float64(0.5),
        np.longdouble("1.00000000000000001"),
        np.finfo(np.longdouble).max,
        np.nextafter(np.longdouble(0), np.longdouble(1)),
    ],
)
def test_sample_target_preserves_scalar_precision(valid_sample_record: SampleRecord, target: TargetValue) -> None:
    """Preserve standardized text and finite floats, including dtype limits."""
    sample = replace(valid_sample_record, target=target)
    validate_sample_record(sample)
    assert sample.target is target


@pytest.mark.parametrize(
    "target", [float("nan"), float("inf"), float("-inf"), np.float32("nan"), np.float64("inf"), np.longdouble("-inf")]
)
def test_sample_rejects_nonfinite_target(valid_sample_record: SampleRecord, target: TargetValue) -> None:
    """Reject nonfinite input targets without treating them as report NaN."""
    with pytest.raises(ValueError) as error:
        validate_sample_record(replace(valid_sample_record, target=target))
    assert "target" in str(error.value) and "finite" in str(error.value)
    assert repr(target) in str(error.value)


@pytest.mark.parametrize("target", [0, True, np.int64(1), np.bool_(False), 1j, np.array(1.0)])
def test_sample_rejects_unstandardized_target(valid_sample_record: SampleRecord, target: object) -> None:
    """Reject integers, booleans, complex values, and arrays without coercion."""
    with pytest.raises(TypeError) as error:
        validate_sample_record(replace(valid_sample_record, target=cast(TargetValue, target)))
    assert "path: target" in str(error.value)
    assert "expected:" in str(error.value) and "got type:" in str(error.value)


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("sources", ["samples.csv"]),
        ("sources", (1,)),
        ("sample_label", 1),
        ("group", True),
        ("train_mask", 1.0),
        ("test_mask", np.int64(1)),
    ],
)
def test_sample_rejects_invalid_field_types(valid_sample_record: SampleRecord, field: str, invalid: object) -> None:
    """Validate standardized field types before indexing or hashing values."""
    # Widen only test construction so runtime validators receive the invalid candidate.
    sample = cast(Callable[..., SampleRecord], replace)(valid_sample_record, **{field: invalid})
    with pytest.raises(TypeError) as error:
        validate_sample_record(sample)
    assert field in str(error.value)
    assert "expected:" in str(error.value) and "got type:" in str(error.value)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("reference", None),
        ("configuration", None),
        ("samples", []),
        ("samples", (None,)),
        ("sample_id_map", []),
        ("sample_id_map", (1, "sample-1")),
        ("fold_id_map", []),
        ("fold_id_map", (1,)),
        ("training_sample_mask", [[False], [True]]),
        ("testing_sample_mask", [[True], [False]]),
    ],
)
def test_schedule_rejects_invalid_record_and_container_types(
    valid_partition_schedule: PartitionSchedule,
    valid_partition_samples: tuple[SampleRecord, ...],
    field: str,
    invalid: object,
) -> None:
    """Reject invalid inputs at their corresponding validation paths."""
    schedule = valid_partition_schedule
    samples = valid_partition_samples
    if field == "samples":
        samples = cast(tuple[SampleRecord, ...], invalid)
    else:
        schedule = cast(Callable[..., PartitionSchedule], replace)(schedule, **{field: invalid})

    with pytest.raises(TypeError, match=field):
        validate_partition_schedule(schedule, samples=samples)


@pytest.mark.parametrize("field", ["training_sample_mask", "testing_sample_mask"])
@pytest.mark.parametrize(
    ("invalid", "error_type", "message"),
    [
        (np.array([[0], [1]], dtype=np.int64), TypeError, "must have Boolean dtype"),
        (np.array([[True], [False]], dtype=object), TypeError, "must have Boolean dtype"),
        (np.array([True, False]), ValueError, "must have shape"),
        (np.array([[True, False]]), ValueError, "must have shape"),
        (np.zeros((2, 1, 1), dtype=np.bool_), ValueError, "must have shape"),
    ],
)
def test_schedule_rejects_invalid_membership_masks(
    valid_partition_schedule: PartitionSchedule,
    valid_partition_samples: tuple[SampleRecord, ...],
    field: str,
    invalid: object,
    error_type: type[Exception],
    message: str,
) -> None:
    """Reject non-Boolean matrices and matrices with the wrong axes."""
    schedule = cast(Callable[..., PartitionSchedule], replace)(valid_partition_schedule, **{field: invalid})

    with pytest.raises(error_type, match=rf"{field} {message}"):
        validate_partition_schedule(schedule, samples=valid_partition_samples)


@pytest.mark.parametrize("source", ["Samples/source.csv", "samples/source.csv", "Samples/other.csv"])
def test_sample_paths_keep_case_distinctions(valid_sample_record: SampleRecord, source: str) -> None:
    """Preserve logical path spelling without filesystem normalization."""
    sample = replace(valid_sample_record, sources=source)
    validate_sample_record(sample)
    assert sample.sources is source
