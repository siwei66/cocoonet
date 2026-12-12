"""Dataset and partition records for internal component contracts."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from cocoonet._contracts.identity import (
    DatasetId,
    FoldId,
    PartitionId,
    SampleId,
    ScalarLabel,
    TargetValue,
    validate_identifier,
    validate_label,
)
from cocoonet._type_validation import validate_declared_types

# Logical paths carry no row locator or filesystem behavior.
type SourceReference = str
type FeatureValues = tuple[np.float16, ...] | tuple[np.float32, ...] | tuple[np.float64, ...]


def validate_source_reference(value: SourceReference) -> None:
    """Validate a logical dataset-relative source path without conversion.

    Parameters
    ----------
    value : SourceReference
        Nonempty slash-separated standardized dataset-relative logical file path string.

    Raises
    ------
    TypeError
        If the source reference is not a string.
    ValueError
        If the path is empty, absolute, drive-prefixed, contains a backslash,
        or contains an empty, current-directory, or parent-directory segment.

    Notes
    -----
    Validation preserves spelling and case. It does not access files,
    resolve symlinks, establish physical containment, or normalize paths.
    Physical-path resolution belongs to the dataset I/O boundary.
    Node usage scope: Shared - Used by both root and worker nodes.
    """
    # Validate the string once without narrowing supported string subclasses.
    validate_identifier(value, field="source")

    # Reject absolute and drive-qualified syntax without interpreting OS paths.
    if value.startswith("/"):
        raise ValueError("source must be relative; got a leading '/'.")
    if len(value) >= 2 and value[0].isalpha() and value[1] == ":":
        raise ValueError(f"source must have no drive prefix; got {value[:2]!r}.")

    # Logical references have one separator convention on every platform.
    if "\\" in value:
        raise ValueError("source must use '/' separators; got a backslash.")

    # Report only the offending segment, never the complete potentially long path.
    for index, segment in enumerate(value.split("/")):
        if segment in ("", ".", ".."):
            raise ValueError(f"source segment {index} must not be empty, '.', or '..'; got {segment!r}.")


@dataclass(frozen=True, kw_only=True, slots=True)
class SampleRecord:
    """Associate a sample's identity, metadata, target, and feature payload.

    Parameters
    ----------
    sample_id : SampleId
        Internal identity scoped to the dataset.
    sample_label : ScalarLabel
        User-facing sample identifier, distinct from the target.
    group : ScalarLabel
        Group identity used by applicable splitting strategies.
    train_mask : int
        Training eligibility: 1 permits selection and 0 excludes it.
    test_mask : int
        Testing eligibility, independently specified from training eligibility.
    target : TargetValue
        Standardized string classification target or finite floating-point
        regression target, preserving its scalar type and value.
    sources : SourceReference | FeatureValues
        One dataset-relative logical file path or a tuple of inline features
        of one supported NumPy float precision.

    Notes
    -----
    Training and testing populations use this same record structure.
    Construction does not normalize or validate candidate field values.
    Inline source provenance belongs to the dataset reference.
    Computed predictions are represented separately.
    Node usage scope: Shared - Used by both root and worker nodes.
    """

    sample_id: SampleId
    sample_label: ScalarLabel
    group: ScalarLabel
    train_mask: int
    test_mask: int
    target: TargetValue
    sources: SourceReference | FeatureValues


def validate_sample_record(value: SampleRecord) -> None:
    """Validate standardized sample metadata without converting its values.

    Parameters
    ----------
    value : SampleRecord
        Candidate identity, labels, masks, target, and file or inline payload.

    Raises
    ------
    TypeError
        If the record or a field has an incorrect runtime type.
    ValueError
        If the identity is empty, a mask is not 0 or 1, a floating target
        is nonfinite, or the logical file reference is invalid.

    Notes
    -----
    This validator does not normalize input, modify targets, access source
    files, or enforce dataset-wide sample-ID or sample-label uniqueness.
    It accepts standardized string or finite floating-point targets without
    conversion. Consumers with evaluation context enforce task compatibility
    and classification class membership.
    Node usage scope: Shared - Used by both root and worker nodes.
    """
    # Check the outer record; field validity belongs to the checks below.
    if not isinstance(value, SampleRecord):
        validate_declared_types(value, expected_type=SampleRecord)

    # Validate identity and string families without exact-built-in restrictions.
    validate_identifier(value.sample_id, field="sample_id")
    validate_label(value.sample_label, field="sample_label")
    validate_label(value.group, field="group")

    # Validate target families before checking finiteness at their own precision.
    if not isinstance(value.target, (str, np.str_, float, np.floating)):
        validate_declared_types(value.target, expected_type=TargetValue, field="target")
    if isinstance(value.target, (float, np.floating)) and not np.isfinite(value.target):
        raise ValueError(f"target must be finite; got {value.target!r}.")

    # Masks use exact integer semantics, including explicit rejection of bool.
    for field, mask in (
        ("train_mask", value.train_mask),
        ("test_mask", value.test_mask),
    ):
        validate_declared_types(mask, expected_type=int, field=field)
        if mask not in (0, 1):
            raise ValueError(f"{field} must be exactly 0 or 1; got {mask!r}.")

    # Paths and inline values follow separate validation rules.
    if isinstance(value.sources, str):
        try:
            validate_source_reference(value.sources)
        except ValueError as error:
            raise ValueError(f"sources is invalid: {error}") from error
    else:
        validate_declared_types(value.sources, expected_type=FeatureValues, field="sources")


@dataclass(frozen=True, kw_only=True, slots=True)
class PartitionReference:
    """Reference a realized partition schedule and its associated dataset.

    Parameters
    ----------
    partition_id : PartitionId
        Identity assigned to the complete realized partition schedule.
    dataset_id : DatasetId
        Identity of the dataset representation associated with the schedule.

    Notes
    -----
    Construction stores candidate identities without validating their association.
    This reference neither stores partition memberships nor accesses an artifact.
    Node usage scope: Shared - Used by both root and worker nodes.
    """

    partition_id: PartitionId
    dataset_id: DatasetId


@dataclass(frozen=True, kw_only=True, slots=True)
class FoldRecord:
    """Record a fold's identity and realized sample memberships.

    Parameters
    ----------
    fold_id : FoldId
        Identity scoped to the partition schedule.
    training_sample_ids : tuple[SampleId, ...]
        Ordered internal sample identities in the training population.
    testing_sample_ids : tuple[SampleId, ...]
        Ordered internal sample identities in the testing population.

    Notes
    -----
    Construction preserves candidate memberships without validating them.
    Empty populations are structurally representable.
    This record does not generate or alter a split.
    Node usage scope: Shared - Used by both root and worker nodes.
    """

    fold_id: FoldId
    training_sample_ids: tuple[SampleId, ...]
    testing_sample_ids: tuple[SampleId, ...]


type ValidationMethod = Literal[
    "train-test-split",
    "k-fold",
    "stratified-k-fold",
    "leave-one-out",
    "group-train-test-split",
    "group-k-fold",
    "stratified-group-k-fold",
    "leave-one-group-out",
]


@dataclass(frozen=True, kw_only=True, slots=True)
class PartitionConfiguration:
    """Describe the configuration associated with a realized partition.

    Parameters
    ----------
    method : ValidationMethod
        Validation strategy used to realize the partition.
    n_splits : int or None, default=None
        Requested fold count for an applicable strategy.
    train_size : int, float or None, default=None
        Requested training size as a count or fraction.
    test_size : int, float or None, default=None
        Requested testing size as a count or fraction.
    shuffle : bool, default=False
        Whether shuffling was requested.
    random_state : int or None, default=None
        Seed for ordering the selected samples when consuming a fold.

    Notes
    -----
    Node usage scope: Shared - Carries split provenance with the schedule.
    """

    method: ValidationMethod
    n_splits: int | None = None
    train_size: int | float | None = None
    test_size: int | float | None = None
    shuffle: bool = False
    random_state: int | None = None


@dataclass(eq=False, frozen=True, kw_only=True, slots=True)
class PartitionSchedule:
    """Record the realized training and testing memberships for a dataset.

    Parameters
    ----------
    reference : PartitionReference
        Identities of the partition schedule and its associated dataset.
    configuration : PartitionConfiguration
        Configuration associated with the realized folds.
    sample_id_map : tuple[SampleId, ...]
        Sample IDs in dataset record order, one per mask row.
    fold_id_map : tuple[FoldId, ...]
        Fold IDs in realized fold order, one per mask column.
    training_sample_mask : NDArray[np.bool_]
        Training membership of shape ``(samples, folds)``. A true entry
        selects the sample for training in that fold.
    testing_sample_mask : NDArray[np.bool_]
        Testing membership of shape ``(samples, folds)``. A true entry
        selects the sample for testing in that fold.

    Notes
    -----
    Construction retains the supplied arrays without copying or validating
    them. Field bindings are frozen. Equality compares mask contents.
    Node usage scope: Shared - Carries realized fold memberships between root and worker nodes.
    """

    reference: PartitionReference
    configuration: PartitionConfiguration
    sample_id_map: tuple[SampleId, ...]
    fold_id_map: tuple[FoldId, ...]
    training_sample_mask: NDArray[np.bool_]
    testing_sample_mask: NDArray[np.bool_]

    def __eq__(self, other: object) -> bool:
        """Compare partition identity, configuration, axes, and mask contents."""
        if not isinstance(other, PartitionSchedule):
            return NotImplemented

        return (
            self.reference == other.reference
            and self.configuration == other.configuration
            and self.sample_id_map == other.sample_id_map
            and self.fold_id_map == other.fold_id_map
            and np.array_equal(self.training_sample_mask, other.training_sample_mask)
            and np.array_equal(self.testing_sample_mask, other.testing_sample_mask)
        )


def _validate_partition_sample_axis(
    sample_id_map: tuple[SampleId, ...],
    samples: tuple[SampleRecord, ...],
) -> None:
    """Check that the mask row axis identifies the validated dataset in order."""
    validate_declared_types(samples, expected_type=tuple, field="samples")
    validate_declared_types(sample_id_map, expected_type=tuple, field="sample_id_map")
    if not samples:
        raise ValueError("samples must contain at least one record.")

    # Check dataset identities before comparing them with the saved row axis.
    sample_ids: set[SampleId] = set()
    sample_labels: set[ScalarLabel] = set()
    for index, sample in enumerate(samples):
        try:
            validate_sample_record(sample)
        except (TypeError, ValueError) as error:
            raise type(error)(f"samples[{index}] is invalid: {error}") from error

        if sample.sample_id in sample_ids:
            raise ValueError(f"samples[{index}].sample_id must be unique; got {sample.sample_id!r}.")
        if sample.sample_label in sample_labels:
            raise ValueError(f"samples[{index}].sample_label must be unique; got {sample.sample_label!r}.")
        sample_ids.add(sample.sample_id)
        sample_labels.add(sample.sample_label)

    for index, sample_id in enumerate(sample_id_map):
        validate_identifier(sample_id, field=f"sample_id_map[{index}]")
    if sample_id_map != tuple(sample.sample_id for sample in samples):
        raise ValueError("sample_id_map must match the sample IDs in dataset record order.")


def _validate_partition_fold(
    fold_id: FoldId,
    samples: tuple[SampleRecord, ...],
    training: NDArray[np.bool_],
    testing: NDArray[np.bool_],
) -> None:
    """Check sample eligibility and separation for one mask column."""
    training_groups: set[ScalarLabel] = set()
    testing_groups: set[ScalarLabel] = set()

    # Each row belongs to at most one population, and each selection needs its own permission.
    for index, (sample, train, test) in enumerate(zip(samples, training, testing, strict=True)):
        if train and test:
            raise ValueError(f"Fold {fold_id!r}: samples[{index}] is selected for both training and testing.")
        if train:
            if sample.train_mask != 1:
                raise ValueError(f"Fold {fold_id!r}: samples[{index}] requires train_mask == 1.")
            training_groups.add(sample.group)
        if test:
            if sample.test_mask != 1:
                raise ValueError(f"Fold {fold_id!r}: samples[{index}] requires test_mask == 1.")
            testing_groups.add(sample.group)

    if not training_groups.isdisjoint(testing_groups):
        raise ValueError(f"Fold {fold_id!r} must have disjoint training and testing groups.")


def validate_partition_schedule(
    value: PartitionSchedule,
    *,
    samples: tuple[SampleRecord, ...],
) -> None:
    """Validate a realized schedule against the dataset records it identifies.

    Parameters
    ----------
    value : PartitionSchedule
        Candidate partition reference, configuration, and membership masks.
    samples : tuple[SampleRecord, ...]
        Standardized dataset records in the order used by the mask rows.

    Raises
    ------
    TypeError
        If a record, container, identifier, or mask dtype is invalid.
    ValueError
        If sample or fold identities are invalid or duplicated, the sample
        axis does not match the dataset, a mask has the wrong shape, or
        fold membership violates eligibility or separation.

    Notes
    -----
    Mask columns follow ``fold_id_map``. Validation preserves the supplied
    order and membership and permits empty populations. Root admission
    checks minimum population sizes separately.
    Node usage scope: Shared - Checks saved fold memberships against dataset records.
    """
    if not isinstance(value, PartitionSchedule):
        validate_declared_types(value, expected_type=PartitionSchedule)
    validate_declared_types(value.reference, expected_type=PartitionReference, field="reference")
    validate_identifier(value.reference.partition_id, field="reference.partition_id")
    validate_identifier(value.reference.dataset_id, field="reference.dataset_id")
    validate_declared_types(value.configuration, expected_type=PartitionConfiguration, field="configuration")
    _validate_partition_sample_axis(value.sample_id_map, samples)

    validate_declared_types(value.fold_id_map, expected_type=tuple, field="fold_id_map")
    if not value.fold_id_map:
        raise ValueError("fold_id_map must contain at least one fold ID.")

    fold_ids: set[FoldId] = set()
    for index, fold_id in enumerate(value.fold_id_map):
        validate_identifier(fold_id, field=f"fold_id_map[{index}]")
        if fold_id in fold_ids:
            raise ValueError(f"fold_id_map[{index}] must be unique; got {fold_id!r}.")
        fold_ids.add(fold_id)

    # Check both axes and the Boolean representation before indexing either matrix.
    expected_shape = (len(samples), len(value.fold_id_map))
    for field, mask in (
        ("training_sample_mask", value.training_sample_mask),
        ("testing_sample_mask", value.testing_sample_mask),
    ):
        validate_declared_types(mask, expected_type=np.ndarray, field=field)
        if mask.dtype != np.dtype(np.bool_):
            raise TypeError(f"{field} must have Boolean dtype; got {mask.dtype}.")
        if mask.shape != expected_shape:
            raise ValueError(f"{field} must have shape {expected_shape}; got {mask.shape}.")

    for column, fold_id in enumerate(value.fold_id_map):
        _validate_partition_fold(
            fold_id,
            samples,
            value.training_sample_mask[:, column],
            value.testing_sample_mask[:, column],
        )
