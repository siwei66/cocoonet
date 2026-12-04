"""Root-side partition preparation."""

from cocoonet._contracts.data import (
    PartitionConfiguration,
    PartitionSchedule,
    SampleRecord,
    ValidationMethod,
    validate_partition_schedule,
)
from cocoonet._type_validation import validate_args, validate_declared_types


@validate_args
def validate_partition_configuration(configuration: PartitionConfiguration, /) -> None:
    """Validate split parameters before realizing or loading a root partition.

    Parameters
    ----------
    configuration : PartitionConfiguration
        Configured split method and its optional parameters.

    Raises
    ------
    TypeError
        If the configuration or one of its fields has an invalid runtime type.
    ValueError
        If a parameter is inapplicable to the method or outside its allowed range.

    Notes
    -----
    A supplied fold count must be at least two. A supplied size must be a
    positive integer count or a fraction strictly between zero and one.
    A supplied random seed must be nonnegative. Omitted values remain
    unspecified for the caller to interpret when realizing a split.

    Node usage scope: Root - Validates split parameters before using them to prepare a schedule.
    """
    # Check types first so malformed fields receive a parameter-specific diagnostic.
    for field, value, expected_type in (
        ("method", configuration.method, ValidationMethod),
        ("n_splits", configuration.n_splits, int | None),
        ("train_size", configuration.train_size, int | float | None),
        ("test_size", configuration.test_size, int | float | None),
        ("shuffle", configuration.shuffle, bool),
        ("random_state", configuration.random_state, int | None),
    ):
        validate_declared_types(value, expected_type=expected_type, field=field)

    method = configuration.method
    n_splits = configuration.n_splits
    if n_splits is not None:
        if method not in ("k-fold", "stratified-k-fold", "group-k-fold"):
            raise ValueError(f"{method} does not accept n_splits.")
        if n_splits < 2:
            raise ValueError("n_splits must be at least two.")

    # Counts and fractions describe different units and share only the applicability check.
    for field, size in (("train_size", configuration.train_size), ("test_size", configuration.test_size)):
        if size is None and method not in ("train-test-split", "group-train-test-split"):
            raise ValueError(f"{method} does not accept {field}.")
        if isinstance(size, int) and size < 1:
            raise ValueError(f"{field} must be a positive count.")
        if isinstance(size, float) and not 0 < size < 1:
            raise ValueError(f"{field} must be a fraction strictly between zero and one.")

    if configuration.random_state is not None and configuration.random_state < 0:
        raise ValueError("random_state must be nonnegative.")


def validate_realized_partition_schedule(
    schedule: PartitionSchedule,
    /,
    *,
    samples: tuple[SampleRecord, ...],
) -> None:
    """Validate a schedule for admission as the active dataset's partition.

    Parameters
    ----------
    schedule : PartitionSchedule
        Candidate schedule produced by realization or read from storage.
    samples : tuple[SampleRecord, ...]
        Standardized sample records for the active dataset.

    Raises
    ------
    TypeError
        If a schedule or sample field has an invalid runtime type.
    ValueError
        If structural or membership validation fails, or a fold has fewer
        than two training samples or fewer than one testing sample.

    Notes
    -----
    The minimums apply to the final saved memberships for every split method.

    Node usage scope: Root - Checks fold populations before accepting a realized or loaded schedule.
    """
    validate_partition_schedule(schedule, samples=samples)

    for index, fold in enumerate(schedule.folds):
        if len(fold.training_sample_ids) < 2:
            raise ValueError(f"folds[{index}] must have at least two training samples.")
        if not fold.testing_sample_ids:
            raise ValueError(f"folds[{index}] must have at least one testing sample.")
