"""Root-side partition preparation."""

from ast import literal_eval
from collections import Counter
from fractions import Fraction
from itertools import product
from json import loads
from math import ceil, floor, fsum
from random import Random
from typing import get_args

import numpy as np

from cocoonet._contracts.data import (
    PartitionConfiguration,
    PartitionReference,
    PartitionSchedule,
    SampleRecord,
    ValidationMethod,
    validate_partition_schedule,
    validate_sample_record,
)
from cocoonet._contracts.identity import FoldId, ScalarLabel
from cocoonet._type_validation import validate_args, validate_declared_types

type _EligibleUnits = dict[int, tuple[SampleRecord, ...]]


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
        if method not in ("k-fold", "stratified-k-fold", "group-k-fold", "stratified-group-k-fold"):
            raise ValueError(f"{method} does not accept n_splits.")
        if n_splits < 2:
            raise ValueError("n_splits must be at least two.")

    # Counts and fractions describe different units and share only the applicability check.
    for field, size in (("train_size", configuration.train_size), ("test_size", configuration.test_size)):
        if size is not None and method not in ("train-test-split", "group-train-test-split"):
            raise ValueError(f"{method} does not accept {field}.")
        if isinstance(size, int) and size < 1:
            raise ValueError(f"{field} must be a positive count.")
        if isinstance(size, float) and not 0 < size < 1:
            raise ValueError(f"{field} must be a fraction strictly between zero and one.")

    if configuration.random_state is not None and configuration.random_state < 0:
        raise ValueError("random_state must be nonnegative.")


@validate_args
def _decode_partition_configuration(method_text: str, params_text: str, /) -> PartitionConfiguration:
    """Decode saved split parameters and worker shuffle settings."""
    methods: tuple[ValidationMethod, ...] = get_args(ValidationMethod.__value__)
    method = next((name for name in methods if name == method_text), None)
    if method is None:
        raise ValueError(f"Unknown partition validation method: {method_text!r}.")

    # Keep the existing literal forms and use JSON objects for extended settings.
    structured = params_text.lstrip().startswith("{")
    try:
        params: object = loads(params_text) if structured else literal_eval(params_text) if params_text else None
    except (SyntaxError, ValueError) as error:
        raise ValueError("Invalid validation_method_params literal or JSON object.") from error

    match params:
        case None:
            configuration = PartitionConfiguration(method=method)
        case int() as n_splits if type(n_splits) is int:
            configuration = PartitionConfiguration(method=method, n_splits=n_splits)
        case (int() | float() as train_size, int() | float() as test_size) if (
            isinstance(params, tuple) and type(train_size) is not bool and type(test_size) is not bool
        ):
            configuration = PartitionConfiguration(method=method, train_size=train_size, test_size=test_size)
        case {
            "n_splits": (int() | None) as saved_n_splits,
            "train_size": (int() | float() | None) as saved_train_size,
            "test_size": (int() | float() | None) as saved_test_size,
            "shuffle": bool() as shuffle,
            "random_state": (int() | None) as random_state,
            **extra_fields,
        } if (
            structured and not extra_fields
        ):
            configuration = PartitionConfiguration(
                method=method,
                n_splits=saved_n_splits,
                train_size=saved_train_size,
                test_size=saved_test_size,
                shuffle=shuffle,
                random_state=random_state,
            )
        case _:
            raise ValueError(
                "validation_method_params must be omitted, an integer, a numeric size tuple, "
                "or a JSON object with the declared split and shuffle fields."
            )

    validate_partition_configuration(configuration)
    return configuration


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
        Standardized sample records in the order used by the mask rows.

    Raises
    ------
    TypeError
        If a schedule or sample field has an invalid runtime type.
    ValueError
        If structural or membership validation fails, or a fold has fewer
        than two training samples or fewer than one testing sample.

    Notes
    -----
    Count true entries in each training and testing mask column after shared
    validation. The minimums apply to every realized or loaded fold.
    Node usage scope: Root - Checks fold populations before accepting a realized or loaded schedule.
    """
    validate_partition_schedule(schedule, samples=samples)

    # Count selected rows independently in each fold column.
    training_counts = schedule.training_sample_mask.sum(axis=0)
    testing_counts = schedule.testing_sample_mask.sum(axis=0)
    for fold_id, training_count, testing_count in zip(
        schedule.fold_id_map, training_counts, testing_counts, strict=True
    ):
        if training_count < 2:
            raise ValueError(f"Fold {fold_id!r} must have at least two training samples.")
        if testing_count < 1:
            raise ValueError(f"Fold {fold_id!r} must have at least one testing sample.")


def _holdout_indices(
    training: _EligibleUnits,
    testing: _EligibleUnits,
    configuration: PartitionConfiguration,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Select eligible holdout units and preserve their order within each population."""
    unit_count = len(training.keys() | testing.keys())
    train_size, test_size = configuration.train_size, configuration.test_size

    # Interpret decimal fractions exactly before rounding to whole split units.
    train_count = floor(Fraction(str(train_size)) * unit_count) if isinstance(train_size, float) else train_size
    test_count = ceil(Fraction(str(test_size)) * unit_count) if isinstance(test_size, float) else test_size
    if test_count is None:
        available = ceil(Fraction(unit_count, 4)) if train_count is None else unit_count - train_count
        test_count = min(len(testing), available)
    if not 1 <= test_count <= len(testing):
        raise ValueError(f"Holdout requests {test_count} testing units, but {len(testing)} are eligible.")

    # Reserve test-only units first to preserve as many training options as possible.
    testing_preference = sorted(testing, key=lambda index: (index in training, -index))
    held_out = set(testing_preference[:test_count])
    training_candidates = tuple(index for index in training if index not in held_out)
    if train_count is None:
        train_count = len(training_candidates)
    if not 1 <= train_count <= len(training_candidates):
        raise ValueError(
            f"Holdout requests {train_count} training units, but {len(training_candidates)} "
            "remain eligible after reserving the testing units."
        )

    return training_candidates[:train_count], tuple(index for index in testing if index in held_out)


def _stratified_test_blocks(  # noqa: C901
    training: _EligibleUnits,
    testing: _EligibleUnits,
    fold_count: int,
) -> list[set[int]]:
    """Allocate stratified testing blocks and check class coverage on both sides."""
    train_classes: dict[ScalarLabel, list[int]] = {}
    test_classes: dict[ScalarLabel, list[int]] = {}

    # Use each side's eligible samples because the two masks can differ.
    for pool, classes in ((training, train_classes), (testing, test_classes)):
        for index, (sample,) in pool.items():
            if not isinstance(sample.target, str):
                raise ValueError("stratified-k-fold requires classification targets.")
            classes.setdefault(sample.target, []).append(index)

    if len(test_classes) < 2 or train_classes.keys() != test_classes.keys():
        raise ValueError("stratified-k-fold requires the same two or more eligible classes on both sides.")

    # Continue across class boundaries so total testing sizes also differ by at most one.
    blocks: list[set[int]] = [set() for _ in range(fold_count)]
    cursor = 0
    for label, indices in test_classes.items():
        if len(indices) < fold_count:
            raise ValueError(
                f"Class {label!r} has {len(indices)} test-eligible samples for {fold_count} stratified folds."
            )
        for index in indices:
            blocks[cursor % fold_count].add(index)
            cursor += 1

    for fold_number, held_out in enumerate(blocks, start=1):
        for label, indices in train_classes.items():
            if all(index in held_out for index in indices):
                raise ValueError(f"Stratified fold {fold_number} has no eligible training sample for class {label!r}.")
    return blocks


def _group_class_counts(samples: tuple[SampleRecord, ...]) -> Counter[ScalarLabel]:
    """Count eligible classification targets in one group."""
    counts: Counter[ScalarLabel] = Counter()
    for sample in samples:
        if not isinstance(sample.target, str):
            raise ValueError("stratified-group-k-fold requires classification targets.")
        counts[sample.target] += 1
    return counts


def _recover_stratified_group_test_blocks(
    ordered: list[int],
    testing_counts: dict[int, Counter[ScalarLabel]],
    training_groups: dict[ScalarLabel, set[int]],
    training_sizes: dict[int, int],
    fold_count: int,
    failure: str,
    *,
    search_limit: int,
) -> list[set[int]]:
    """Search grouped allocations exactly when the configured budget permits."""
    if search_limit == 0:
        raise ValueError(f"{failure} Exact reassignment is disabled (search_limit=0).")

    # Count assignments with one group fixed without growing the count beyond the budget.
    assignment_count = 1
    for _ in range(len(ordered) - 1):
        if assignment_count > search_limit // fold_count:
            raise ValueError(f"{failure} Exact reassignment exceeds the {search_limit:,}-assignment search limit.")
        assignment_count *= fold_count

    training_total = sum(training_sizes.values())
    class_totals = {label: sum(counts[label] for counts in testing_counts.values()) for label in training_groups}
    best_score: tuple[float, int] | None = None
    best_blocks: list[set[int]] | None = None

    # Fold labels are interchangeable, so fix the first testing group in fold 1.
    for suffix in product(range(fold_count), repeat=len(ordered) - 1):
        blocks: list[set[int]] = [set() for _ in range(fold_count)]
        for index, fold_index in zip(ordered, (0, *suffix), strict=True):
            blocks[fold_index].add(index)

        class_shares_squared: list[float] = []
        test_size_squares = 0
        # A testing group removes all its train-eligible members from that fold.
        for block in blocks:
            counts = {label: sum(testing_counts[index][label] for index in block) for label in class_totals}
            remaining = training_total - sum(training_sizes.get(index, 0) for index in block)
            if (
                not all(counts.values())
                or remaining < 2
                or any(group_ids <= block for group_ids in training_groups.values())
            ):
                break

            # With fixed totals, minimizing squared shares also minimizes class-share variance.
            class_shares_squared.extend((count / class_totals[label]) ** 2 for label, count in counts.items())
            test_size_squares += sum(counts.values()) ** 2
        else:
            score = (fsum(class_shares_squared), test_size_squares)
            if best_score is None or score < best_score:
                best_score, best_blocks = score, blocks

    if best_blocks is None:
        raise ValueError(f"{failure} No admissible stratified grouped assignment exists.")
    return best_blocks


def _stratified_group_test_blocks(
    training: _EligibleUnits,
    testing: _EligibleUnits,
    fold_count: int,
    *,
    search_limit: int,
) -> list[set[int]]:
    """Allocate whole testing groups while checking both sides' class coverage."""
    training_groups: dict[ScalarLabel, set[int]] = {}
    for index, samples in training.items():
        for label in _group_class_counts(samples):
            training_groups.setdefault(label, set()).add(index)

    testing_counts = {index: _group_class_counts(samples) for index, samples in testing.items()}

    # A class can cover at most as many folds as it has distinct eligible testing groups.
    group_counts = Counter(label for counts in testing_counts.values() for label in counts)
    if len(group_counts) < 2 or training_groups.keys() != group_counts.keys():
        raise ValueError("stratified-group-k-fold requires the same two or more eligible classes on both sides.")

    rare = next(((label, count) for label, count in group_counts.items() if count < fold_count), None)
    if rare is not None:
        label, count = rare
        raise ValueError(f"Class {label!r} has {count} test-eligible groups for {fold_count} stratified grouped folds.")

    # Place groups covering equally rare classes in order of decreasing class coverage.
    totals = {label: sum(counts[label] for counts in testing_counts.values()) for label in group_counts}
    ordered = sorted(
        testing,
        key=lambda index: (
            min(group_counts[label] for label in testing_counts[index]),
            -len(testing_counts[index]),
            -len(testing[index]),
        ),
    )
    blocks: list[set[int]] = [set() for _ in range(fold_count)]
    fold_counts: list[Counter[ScalarLabel]] = [Counter() for _ in range(fold_count)]
    training_sizes = {index: len(samples) for index, samples in training.items()}
    training_total = sum(training_sizes.values())
    held_out_training = [0] * fold_count
    failure: str | None = None

    # Favor new class coverage, then balance class shares and total testing sizes.
    for index in ordered:
        counts = testing_counts[index]
        training_loss = training_sizes.get(index, 0)
        candidates: list[tuple[int, float, int, int]] = []
        for fold_index, block in enumerate(blocks):
            proposed = block | {index}
            remaining = training_total - held_out_training[fold_index] - training_loss
            if remaining < 2 or any(group_ids <= proposed for group_ids in training_groups.values()):
                continue

            current = fold_counts[fold_index]
            missing_classes = sum(label not in current for label in counts)
            imbalance = sum(
                ((2 * current[label] + count) * count) / totals[label] ** 2 for label, count in counts.items()
            )
            candidates.append((-missing_classes, imbalance, current.total(), fold_index))

        if not candidates:
            group = testing[index][0].group
            failure = (
                f"Cannot place test-eligible group {group!r} in the stratified grouped allocation "
                "while retaining at least two training samples and every eligible training class."
            )
            break

        _, _, _, fold_index = min(candidates)
        blocks[fold_index].add(index)
        fold_counts[fold_index].update(counts)
        held_out_training[fold_index] += training_loss

    if failure is None and all(counts.keys() == group_counts.keys() for counts in fold_counts):
        return blocks

    return _recover_stratified_group_test_blocks(
        ordered,
        testing_counts,
        training_groups,
        training_sizes,
        fold_count,
        failure or "Greedy stratified grouped allocation left a fold without every eligible testing class.",
        search_limit=search_limit,
    )


def _cross_validation_test_blocks(
    training: _EligibleUnits,
    testing: _EligibleUnits,
    configuration: PartitionConfiguration,
    *,
    search_limit: int,
) -> list[set[int]]:
    """Allocate held-out units exclusively from the test-eligible pool."""
    method = configuration.method
    leave_one_out = method in ("leave-one-out", "leave-one-group-out")
    fold_count = len(testing) if leave_one_out else (configuration.n_splits or 5)
    if not 2 <= fold_count <= len(testing):
        raise ValueError(f"Cannot realize {fold_count} folds from {len(testing)} test-eligible units.")

    if method == "stratified-k-fold":
        return _stratified_test_blocks(training, testing, fold_count)
    if method == "stratified-group-k-fold":
        return _stratified_group_test_blocks(training, testing, fold_count, search_limit=search_limit)

    blocks: list[set[int]] = [set() for _ in range(fold_count)]
    if method == "group-k-fold":
        # Balance eligible testing sample counts, keeping equal-load ties in fold order.
        loads = [0] * fold_count
        for index in sorted(testing, key=lambda index: -len(testing[index])):
            fold_index = min(range(fold_count), key=loads.__getitem__)
            blocks[fold_index].add(index)
            loads[fold_index] += len(testing[index])
        return blocks

    # Ordinary K-fold and leave-one-out use contiguous blocks of eligible units.
    ordered = tuple(testing)
    width, extra = divmod(len(ordered), fold_count)
    start = 0
    for index in range(fold_count):
        stop = start + width + int(index < extra)
        blocks[index].update(ordered[start:stop])
        start = stop
    return blocks


def realize_partition_schedule(
    reference: PartitionReference,
    configuration: PartitionConfiguration,
    /,
    *,
    samples: tuple[SampleRecord, ...],
    random_state_split: int | None = None,
    search_limit: int = 10000,
) -> PartitionSchedule:
    """Realize training and testing membership masks for a root dataset.

    Parameters
    ----------
    reference : PartitionReference
        Dataset and partition identities assigned by the root.
    configuration : PartitionConfiguration
        Split method, optional sizes or fold count, and worker shuffle settings.
    samples : tuple[SampleRecord, ...]
        Standardized samples in dataset row order.
    random_state_split : int or None, default=None
        Nonnegative seed for shuffling allocation units before assigning
        fold memberships. ``None`` uses their first appearance in the
        dataset. For grouped methods, each unit is a whole group.
    search_limit : int, default=10000
        Maximum assignment count for exact stratified grouped reassignment
        after greedy allocation fails. Zero disables reassignment. The
        value must be nonnegative.

    Returns
    -------
    PartitionSchedule
        Validated Boolean masks with dataset records on the row axis and
        one-based fold IDs in realization order on the column axis.

    Raises
    ------
    TypeError
        If an argument or record field has an invalid runtime type.
    ValueError
        If the configuration or eligibility cannot produce admissible folds.

    Notes
    -----
    A split unit is one sample for ordinary methods and one whole group
    for group methods. Training and testing eligibility are established
    separately before allocation. A held-out unit is excluded from all
    training membership for that fold. Realized folds must have at least
    two training samples and one testing sample. The worker applies
    configured shuffling when consuming the selected populations.
    Node usage scope: Root - Realizes authoritative fold memberships before persistence.
    """
    validate_declared_types(random_state_split, expected_type=int | None, field="random_state_split")
    if random_state_split is not None and random_state_split < 0:
        raise ValueError("random_state_split must be nonnegative.")
    validate_declared_types(search_limit, expected_type=int, field="search_limit")
    if search_limit < 0:
        raise ValueError("search_limit must be nonnegative.")
    validate_partition_configuration(configuration)
    validate_declared_types(samples, expected_type=tuple, field="samples")
    method = configuration.method
    grouped = method in ("group-train-test-split", "group-k-fold", "stratified-group-k-fold", "leave-one-group-out")

    # Preserve the first appearance of each unit and the sample order within it.
    units: dict[int | ScalarLabel, list[SampleRecord]] = {}
    for index, sample in enumerate(samples):
        validate_sample_record(sample)
        units.setdefault(sample.group if grouped else index, []).append(sample)

    # Shuffle whole units before sharing their identities across the two eligible pools.
    ordered_units = list(units.values())
    if random_state_split is not None:
        Random(random_state_split).shuffle(ordered_units)

    training: _EligibleUnits = {}
    testing: _EligibleUnits = {}
    for index, unit in enumerate(ordered_units):
        train_samples = tuple(sample for sample in unit if sample.train_mask == 1)
        test_samples = tuple(sample for sample in unit if sample.test_mask == 1)
        if train_samples:
            training[index] = train_samples
        if test_samples:
            testing[index] = test_samples

    pairs: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    if method in ("train-test-split", "group-train-test-split"):
        pairs = (_holdout_indices(training, testing, configuration),)
    else:
        blocks = _cross_validation_test_blocks(training, testing, configuration, search_limit=search_limit)
        pairs = tuple(
            (tuple(index for index in training if index not in block), tuple(sorted(block))) for block in blocks
        )

    # Write unit selections back to the original dataset rows, including interleaved groups.
    sample_id_map = tuple(sample.sample_id for sample in samples)
    sample_rows = {sample_id: row for row, sample_id in enumerate(sample_id_map)}
    training_sample_mask = np.zeros((len(samples), len(pairs)), dtype=np.bool_)
    testing_sample_mask = np.zeros_like(training_sample_mask)
    for column, (train_indices, test_indices) in enumerate(pairs):
        train_rows = [sample_rows[sample.sample_id] for index in train_indices for sample in training[index]]
        test_rows = [sample_rows[sample.sample_id] for index in test_indices for sample in testing[index]]
        training_sample_mask[train_rows, column] = True
        testing_sample_mask[test_rows, column] = True

    schedule = PartitionSchedule(
        reference=reference,
        configuration=configuration,
        sample_id_map=sample_id_map,
        fold_id_map=tuple(FoldId(str(number)) for number in range(1, len(pairs) + 1)),
        training_sample_mask=training_sample_mask,
        testing_sample_mask=testing_sample_mask,
    )
    validate_realized_partition_schedule(schedule, samples=samples)
    return schedule
