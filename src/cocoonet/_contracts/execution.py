"""Configuration and fixed-execution records for internal contracts."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from types import MappingProxyType
from typing import Literal, Protocol

from cocoonet._contracts.data import PartitionReference
from cocoonet._contracts.identity import (
    AttemptId,
    EvaluationConfigId,
    FoldId,
    ModelId,
    ParentId,
    ScalarLabel,
    WorkerId,
    validate_identifier,
    validate_label,
)
from cocoonet._type_validation import validate_args, validate_declared_types


class TaskKind(StrEnum):
    """Identify the scientific prediction task performed by an evaluation.

    Attributes
    ----------
    REGRESSION : str
        Evaluation predicts a numeric target.
    CLASSIFICATION : str
        Evaluation predicts membership in a declared class vocabulary.

    Notes
    -----
    Node usage scope: Shared - Used by both root and worker nodes.
    """

    REGRESSION = "regression"
    CLASSIFICATION = "classification"


class ModelFamily(StrEnum):
    """Identify the supported construction family of a model input.

    Attributes
    ----------
    SKLEARN : str
        Standard supported scikit-learn model, including standard
        scikit-learn ensemble and composition mechanisms.
    SKLEARN_LIKE : str
        Custom model implementing the required scikit-learn-like interface.
    PYTORCH : str
        PyTorch model reconstructed from its supplied training information.
    COCOONET : str
        Model constructed through Cocoonet's native model-composition tools,
        including native ensembles and other supported composite models.

    Notes
    -----
    A Cocoonet-native composition has the ``COCOONET`` family. Each constituent
    model retains its own family identity, including ``COCOONET`` for nested
    native compositions. Standard scikit-learn ensembles remain ``SKLEARN``.
    Node usage scope: Shared - Used by both root and worker nodes.
    """

    SKLEARN = "sklearn"
    SKLEARN_LIKE = "sklearn-like"
    PYTORCH = "pytorch"
    COCOONET = "cocoonet"


class ExecutionTrustMode(StrEnum):
    """Identify the worker-owned model admission mode.

    Attributes
    ----------
    PRIVATE : str
        Root-local and private online workers may admit trusted executable
        model artifacts for deserialization inside the execution boundary.
    DECLARATIVE : str
        Public online workers admit only declarative model specifications
        and non-executable model data.

    Notes
    -----
    Node usage scope: Worker - Identifies the worker's model admission policy.
    """

    PRIVATE = "private"
    DECLARATIVE = "declarative"


@dataclass(frozen=True, kw_only=True, slots=True)
class BoundaryPolicy:
    """Hold worker-owned settings for a model execution boundary.

    Parameters
    ----------
    trust_mode : ExecutionTrustMode
        Admission mode selected in worker configuration.
    startup_timeout_s : float
        Positive finite timeout in seconds for startup and handshake together.
    invocation_timeout_s : float or None, default=None
        Positive finite timeout in seconds for one invocation. None leaves
        the invocation without a policy-level timeout.

    Raises
    ------
    TypeError
        If a field has an incorrect runtime type.
    ValueError
        If a supplied timeout is nonpositive or nonfinite.

    Notes
    -----
    Node usage scope: Worker - Supplies immutable settings to boundary supervision.
    """

    trust_mode: ExecutionTrustMode
    startup_timeout_s: float
    invocation_timeout_s: float | None = None

    def __post_init__(self) -> None:
        """Validate the trust mode and supplied timeouts at construction."""
        validate_declared_types(self.trust_mode, expected_type=ExecutionTrustMode, field="trust_mode")
        validate_declared_types(self.startup_timeout_s, expected_type=float, field="startup_timeout_s")
        validate_declared_types(self.invocation_timeout_s, expected_type=float | None, field="invocation_timeout_s")

        if not isfinite(self.startup_timeout_s) or self.startup_timeout_s <= 0.0:
            raise ValueError("startup_timeout_s must be positive and finite.")
        if self.invocation_timeout_s is not None and (
            not isfinite(self.invocation_timeout_s) or self.invocation_timeout_s <= 0.0
        ):
            raise ValueError("invocation_timeout_s must be positive and finite.")


class ConfirmedBoundaryFaultError(RuntimeError):
    """Carry a diagnosed execution fault to the attempt runner.

    Parameters
    ----------
    kind : {"sandbox_violation", "boundary_crash"}
        Fault established by the boundary or supervisor.
    stage : str
        Execution stage that observed the fault.
    error : Exception
        Original exception carrying the diagnostic traceback.
    fold_id : FoldId or None, optional
        Fold affected by the fault, when known.

    Notes
    -----
    Signal this only after confirming the fault from boundary evidence.

    Node usage scope: Worker - Carries explicit fault evidence to evaluation supervision.
    """

    @validate_args
    def __init__(
        self,
        kind: Literal["sandbox_violation", "boundary_crash"],
        stage: str,
        error: Exception,
        *,
        fold_id: FoldId | None = None,
    ) -> None:
        """Store the evidence and its original exception."""
        super().__init__(str(error))
        self.kind = kind
        self.stage = stage
        self.error = error
        self.fold_id = fold_id


class ModelExecutionBoundary(Protocol):
    """Define the worker-facing interface to one isolated execution session.

    Notes
    -----
    A worker uses one session per attempt and calls invoke sequentially
    after startup. Requests and replies are frames from the non-executable
    JSON-and-buffer codec. Implementations own process and scratch cleanup.

    Node usage scope: Worker - Supervises an isolated model execution session.
    """

    async def start(self, policy: BoundaryPolicy, /) -> None:
        """Start the session and await its readiness handshake.

        Parameters
        ----------
        policy : BoundaryPolicy
            Immutable settings supplied by the worker.

        Raises
        ------
        TimeoutError
            If startup and handshake exceed the policy's startup timeout.

        Notes
        -----
        Return only after isolation and the readiness handshake are established.

        Node usage scope: Worker - Starts the attempt's isolated session.
        """
        ...

    async def invoke(self, request: bytes, /) -> bytes:
        """Exchange one encoded request and reply in the started session.

        Parameters
        ----------
        request : bytes
            One request frame encoded by the non-executable codec.

        Returns
        -------
        bytes
            One encoded reply frame for validation and decoding by the caller.

        Raises
        ------
        TimeoutError
            If the exchange exceeds a configured invocation timeout.

        Notes
        -----
        Node usage scope: Worker - Invokes one operation inside the boundary.
        """
        ...

    async def close(self) -> None:
        """Shut down the session and release its resources.

        Notes
        -----
        Cleanup covers the complete process tree and ephemeral scratch.
        Implementations must allow repeated close calls and close after
        failed or cancelled startup.

        Node usage scope: Worker - Cleans up the attempt's execution session.
        """
        ...


class ConsolidationState(StrEnum):
    """Track whether evaluation configuration is committed to a parent task.

    Attributes
    ----------
    INITIALIZED : str
        A fresh working directory is ready, but the current evaluation
        configuration has not been committed to a parent task. Configuration
        edits retain this state. Successful ``run()`` creates a parent task
        and changes the state to ``CONSOLIDATED``.
    CONSOLIDATED : str
        The current evaluation configuration matches an existing parent task.
        Unchanged starts resume that parent task, and worker-only changes
        retain this state. An evaluation-configuration edit changes the state
        to ``UNCONSOLIDATED``.
    UNCONSOLIDATED : str
        The prospective evaluation configuration differs from the previous
        parent task, which remains fixed. ``run()`` is rejected. Explicit
        fresh initialization changes the state to ``INITIALIZED``.

    Notes
    -----
    Changed evaluation configuration follows ``CONSOLIDATED`` to
    ``UNCONSOLIDATED`` to ``INITIALIZED`` to ``CONSOLIDATED``. Copying an
    instance preserves its state. Execution and worker status are separate.
    Node usage scope: Root only - Used exclusively by the root node.
    """

    INITIALIZED = "initialized"
    CONSOLIDATED = "consolidated"
    UNCONSOLIDATED = "unconsolidated"


@dataclass(frozen=True, kw_only=True, slots=True)
class ModelReference:
    """Reference one fixed supplied model input.

    Parameters
    ----------
    model_id : ModelId
        Cocoonet-assigned identity of the fixed model input.
    model_label : ScalarLabel
        User-provided model label, unique within its parent task.
    family : ModelFamily
        Construction family used to interpret the model input: ``sklearn``,
        ``sklearn-like``, ``pytorch``, or ``cocoonet``.
    task_kind : TaskKind
        Regression or classification task performed by the model.

    Notes
    -----
    This record contains identifying metadata only. The configuration owner
    retains the fixed model input, including supplied model/framework
    parallelism settings, and later prepares its payload. Worker attempt
    capacity is separate from this scientific input.
    Construction does not inspect, store, or execute a model object.
    Node usage scope: Shared - Used by both root and worker nodes.
    """

    model_id: ModelId
    model_label: ScalarLabel
    family: ModelFamily
    task_kind: TaskKind


def validate_model_reference(value: ModelReference) -> None:
    """Validate one model's identity, text label, family, and task kind.

    Parameters
    ----------
    value : ModelReference
        Candidate reference to a fixed supplied model input.

    Raises
    ------
    TypeError
        If the record, identity, label, family, or task kind has an
        incorrect runtime type.
    ValueError
        If the model identity is empty.

    Notes
    -----
    String values retain their representation. Family and task kind must
    be members of their declared enums. This function does not inspect,
    load, execute, or derive metadata from the referenced model.
    Node usage scope: Shared - Used by both root and worker nodes.
    """
    # Check the outer record without recursively checking its fields.
    if not isinstance(value, ModelReference):
        validate_declared_types(value, expected_type=ModelReference)

    # Delegate identity and label acceptance to their owning validators.
    validate_identifier(value.model_id, field="model_id")
    validate_label(value.model_label, field="model_label")

    # Enum membership is structural; model/framework behavior is not inspected.
    validate_declared_types(value.family, expected_type=ModelFamily, field="family")
    validate_declared_types(value.task_kind, expected_type=TaskKind, field="task_kind")


@dataclass(frozen=True, kw_only=True, slots=True)
class EvaluationReference:
    """Reference one fixed task-wide evaluation configuration.

    Parameters
    ----------
    configuration_id : EvaluationConfigId
        Identity of the complete fixed evaluation-settings snapshot.
    task_kind : TaskKind
        Regression or classification task shared by every model in the
        parent task.
    class_labels : tuple[ScalarLabel, ...]
        Authoritative ordered class vocabulary. Regression uses an empty
        tuple.
    influence_requested : bool
        Whether the parent task requests optional sample-influence analysis.

    Notes
    -----
    This record identifies settings owned by the configuration component; it
    does not contain their complete implementation-specific payload. The same
    identity must not be reused for changed settings. Construction preserves
    candidate values without validating task-kind or class-label consistency.
    Node usage scope: Shared - Used by both root and worker nodes.
    """

    configuration_id: EvaluationConfigId
    task_kind: TaskKind
    class_labels: tuple[ScalarLabel, ...]
    influence_requested: bool


def validate_evaluation_reference(value: EvaluationReference) -> None:
    """Validate fixed evaluation metadata and its ordered class vocabulary.

    Parameters
    ----------
    value : EvaluationReference
        Candidate settings identity, task kind, classes, and influence flag.

    Raises
    ------
    TypeError
        If the record or a field has an incorrect runtime type.
    ValueError
        If the settings identity is empty, class labels are duplicated,
        regression has classes, or classification has no classes.

    Notes
    -----
    Classification permits a single class. The local set checks uniqueness
    without sorting or converting the authoritative class tuple.
    Validation does not inspect the settings payload or mutate input.
    Node usage scope: Shared - Used by both root and worker nodes.
    """
    # Check the record and scalar tags without traversing class labels twice.
    if not isinstance(value, EvaluationReference):
        validate_declared_types(value, expected_type=EvaluationReference)
    validate_identifier(value.configuration_id, field="configuration_id")
    validate_declared_types(value.task_kind, expected_type=TaskKind, field="task_kind")
    validate_declared_types(value.influence_requested, expected_type=bool, field="influence_requested")
    validate_declared_types(value.class_labels, expected_type=tuple, field="class_labels")

    # Validate each class string once; bound duplicate-label diagnostics.
    seen_labels: set[ScalarLabel] = set()
    for index, label in enumerate(value.class_labels):
        validate_label(label, field=f"class_labels[{index}]")
        if label in seen_labels:
            raise ValueError(f"class_labels[{index}] must be unique; duplicate label prefix: {label!r}.")
        seen_labels.add(label)

    # Task kind determines whether an authoritative class vocabulary is required.
    if value.task_kind is TaskKind.REGRESSION:
        if value.class_labels:
            raise ValueError(f"Regression requires zero class labels; got {len(value.class_labels)}.")
    elif not value.class_labels:
        raise ValueError("Classification requires at least one class label; got zero.")


@dataclass(frozen=True, kw_only=True, slots=True)
class ModelingSnapshot:
    """Describe the current root-side modeling configuration.

    Parameters
    ----------
    work_dir : str
        User-selected Cocoonet-managed working directory.
    consolidation_state : ConsolidationState
        Relationship between the prospective evaluation configuration and
        its committed parent task.
    data_partition : PartitionReference | None
        Active dataset and realized-partition identities, or ``None`` when
        no dataset and partition are currently configured.
    evaluation_config : EvaluationReference | None
        Active evaluation-settings reference, or ``None`` when evaluation
        settings are not currently configured.
    models : Mapping[ScalarLabel, ModelReference]
        Immutable ordered mapping from user-facing model labels to model
        references in the prospective configuration.
    worker_ids : Mapping[WorkerId, ScalarLabel]
        Immutable ordered mapping from authoritative worker identities to
        descriptive worker labels. Labels may be duplicated.
    parent_id : ParentId | None
        Existing committed parent-task identity. Initialized state uses
        ``None``; consolidated and unconsolidated states retain the existing
        parent identity.

    Notes
    -----
    This immutable record describes configuration state only. Construction
    preserves candidate values without validating paths, identities,
    uniqueness, consolidation relationships, or configuration completeness.
    It does not initialize storage, create a parent task, or own runtime
    worker resources.
    Node usage scope: Root only - Used exclusively by the root node.
    """

    work_dir: str
    consolidation_state: ConsolidationState
    data_partition: PartitionReference | None
    evaluation_config: EvaluationReference | None
    models: Mapping[ScalarLabel, ModelReference]
    worker_ids: Mapping[WorkerId, ScalarLabel]
    parent_id: ParentId | None


def validate_modeling_snapshot(value: ModelingSnapshot) -> None:  # noqa: C901
    """Validate root modeling metadata without applying start prerequisites.

    Parameters
    ----------
    value : ModelingSnapshot
        Candidate prospective configuration and consolidation state.

    Raises
    ------
    TypeError
        If a record, container, or field has an incorrect runtime type.
    ValueError
        If a path, label, or identity is empty, a nested reference is invalid,
        a model key disagrees with its reference, model IDs are duplicated, or
        parent presence conflicts with consolidation state.

    Notes
    -----
    Incomplete configuration remains representable. Initialized state has
    no parent; consolidated and unconsolidated states retain a parent ID.
    Mapping keys preserve registration order. Model labels index model
    references, while worker identities index descriptive worker labels.
    Worker labels may be duplicated. This validator does not compare
    snapshots, enforce model/evaluation readiness, inspect files, calculate
    capacity, or perform transitions.
    Node usage scope: Root only - Used exclusively by the root node.
    """
    # Validate the outer record and its own fields without a recursive traversal.
    if not isinstance(value, ModelingSnapshot):
        validate_declared_types(value, expected_type=ModelingSnapshot)
    validate_identifier(value.work_dir, field="work_dir")
    validate_declared_types(
        value.consolidation_state,
        expected_type=ConsolidationState,
        field="consolidation_state",
    )
    validate_declared_types(value.models, expected_type=MappingProxyType, field="models")
    validate_declared_types(value.worker_ids, expected_type=MappingProxyType, field="worker_ids")

    # A configured partition reference owns two opaque identities, not file access.
    if value.data_partition is not None:
        if not isinstance(value.data_partition, PartitionReference):
            validate_declared_types(
                value.data_partition,
                expected_type=PartitionReference,
                field="data_partition",
            )
        validate_identifier(
            value.data_partition.partition_id,
            field="data_partition.partition_id",
        )
        validate_identifier(
            value.data_partition.dataset_id,
            field="data_partition.dataset_id",
        )

    # Delegate optional evaluation validity and retain its configuration field path.
    if value.evaluation_config is not None:
        try:
            validate_evaluation_reference(value.evaluation_config)
        except (TypeError, ValueError) as error:
            raise type(error)(f"evaluation_config is invalid: {error}") from error

    # Mapping keys are the public labels; referenced IDs remain independently unique.
    model_ids: set[ModelId] = set()
    for index, (model_label, model) in enumerate(value.models.items()):
        validate_label(model_label, field=f"models.keys[{index}]")
        if not model_label:
            raise ValueError(f"models.keys[{index}] must be a nonempty string; got an empty string.")
        try:
            validate_model_reference(model)
        except (TypeError, ValueError) as error:
            raise type(error)(f"models[{index}] is invalid: {error}") from error
        if model_label != model.model_label:
            raise ValueError(
                f"models.keys[{index}] must equal models[{index}].model_label; "
                f"got key {model_label!r} and reference label {model.model_label!r}."
            )
        if model.model_id in model_ids:
            raise ValueError(f"models[{index}].model_id must be unique; duplicate ID prefix: {model.model_id!r}.")
        model_ids.add(model.model_id)

    # Worker IDs are authoritative keys; labels remain non-unique properties.
    for index, (worker_id, worker_label) in enumerate(value.worker_ids.items()):
        validate_identifier(
            worker_id,
            field=f"worker_ids.keys[{index}]",
        )
        validate_label(
            worker_label,
            field=f"worker_ids[{index}]",
        )

    # Validate a supplied identity before checking its lifecycle relationship.
    if value.parent_id is not None:
        validate_identifier(value.parent_id, field="parent_id")
    if value.consolidation_state is ConsolidationState.INITIALIZED:
        if value.parent_id is not None:
            raise ValueError(f"Initialized snapshots require parent_id=None; got ID prefix: {value.parent_id!r}.")
    elif value.parent_id is None:
        raise ValueError(f"{value.consolidation_state.value} snapshots require a parent_id; got None.")


@dataclass(frozen=True, kw_only=True, slots=True)
class ParentEvaluation:
    """Describe one parent's fixed scientific context and ordered models.

    Parameters
    ----------
    parent_id : ParentId
        Identity of the committed parent task.
    partition : PartitionReference
        Fixed dataset and realized-partition identity pair.
    evaluation : EvaluationReference
        Fixed task-wide evaluation-settings reference.
    models : tuple[ModelReference, ...]
        Nonempty ordered model references defining the parent's logical units.

    Notes
    -----
    Each model defines one unit through the parent/model identity pair.
    Independently consumed records carry parent_id and model_id directly.
    Model inputs remain fixed, including supplied framework parallelism.
    Worker attempt limits and reservations belong to worker control.
    Construction stores candidate metadata without validation, model loading,
    partition access, or ownership of runtime resources.
    Node usage scope: Shared - Used by both root and worker nodes.
    """

    parent_id: ParentId
    partition: PartitionReference
    evaluation: EvaluationReference
    models: tuple[ModelReference, ...]


def validate_parent_evaluation(value: ParentEvaluation) -> None:
    """Validate a parent's fixed context and directly stored model references.

    Parameters
    ----------
    value : ParentEvaluation
        Candidate parent identity, partition, evaluation, and models.

    Raises
    ------
    TypeError
        If a record, container, or field has an incorrect runtime type.
    ValueError
        If an identity or reference is invalid, models are empty,
        model IDs/labels are duplicated, or a model has another task kind.

    Notes
    -----
    Evaluation and model validators own their records' validity.
    Local sets enforce parent-scoped uniqueness without mutating input.
    Model families may differ, but every model shares the evaluation task.
    Validation does not load scientific payloads, allocate attempts,
    inspect worker capacity, or change model/framework settings.
    Node usage scope: Shared - Used by both root and worker nodes.
    """
    # Check outer records without recursively traversing their fields.
    if not isinstance(value, ParentEvaluation):
        validate_declared_types(value, expected_type=ParentEvaluation)
    if not isinstance(value.partition, PartitionReference):
        validate_declared_types(value.partition, expected_type=PartitionReference, field="partition")

    # Validate the fixed identity binding without loading a partition artifact.
    validate_identifier(value.parent_id, field="parent_id")
    validate_identifier(value.partition.partition_id, field="partition.partition_id")
    validate_identifier(value.partition.dataset_id, field="partition.dataset_id")

    # Evaluation validity is owned by its dedicated validator.
    try:
        validate_evaluation_reference(value.evaluation)
    except (TypeError, ValueError) as error:
        raise type(error)(f"evaluation is invalid: {error}") from error

    # A committed parent requires models; prospective configuration may be empty.
    validate_declared_types(value.models, expected_type=tuple, field="models")
    if not value.models:
        raise ValueError("models must contain at least one model reference; got an empty tuple.")

    # Validate each model once and enforce task agreement and scoped uniqueness.
    model_ids: set[ModelId] = set()
    model_labels: set[ScalarLabel] = set()
    for index, model in enumerate(value.models):
        try:
            validate_model_reference(model)
        except (TypeError, ValueError) as error:
            raise type(error)(f"models[{index}] is invalid: {error}") from error
        if model.task_kind is not value.evaluation.task_kind:
            raise ValueError(
                f"models[{index}].task_kind must equal {value.evaluation.task_kind.value!r}; "
                f"got {model.task_kind.value!r}."
            )
        if model.model_id in model_ids:
            raise ValueError(f"models[{index}].model_id must be unique; duplicate ID prefix: {model.model_id!r}.")
        if model.model_label in model_labels:
            raise ValueError(
                f"models[{index}].model_label must be unique; duplicate label prefix: {model.model_label!r}."
            )
        model_ids.add(model.model_id)
        model_labels.add(model.model_label)


@dataclass(frozen=True, kw_only=True, slots=True)
class AttemptInputs:
    """Identify one worker execution attempt through direct routing fields.

    Parameters
    ----------
    attempt_id : AttemptId
        Identity of this execution attempt.
    parent_id : ParentId
        Fixed parent supplying the dataset, partition, and evaluation settings.
    model_id : ModelId
        Fixed model reference within that parent.
    worker_id : WorkerId
        Execution target assigned to the attempt.

    Notes
    -----
    The parent/model pair identifies the logical unit. Different attempts
    may share that pair and worker while retaining distinct attempt identities.
    This record stores no independent scientific overrides or duplicate
    composite key. Construction preserves candidate identities without
    validating membership, allocating work, or reserving worker capacity.
    Node usage scope: Shared - Used by both root and worker nodes.
    """

    attempt_id: AttemptId
    parent_id: ParentId
    model_id: ModelId
    worker_id: WorkerId


def validate_attempt_inputs(
    value: AttemptInputs,
    *,
    parent: ParentEvaluation,
) -> None:
    """Validate direct attempt identities and resolve the fixed parent/model pair.

    Parameters
    ----------
    value : AttemptInputs
        Candidate attempt, parent, model, and assigned-worker identities.
    parent : ParentEvaluation
        Fixed parent context, fully validated by this boundary.

    Raises
    ------
    TypeError
        If a record or field has an incorrect runtime type.
    ValueError
        If an identity or parent is invalid, parent_id names another parent,
        or model_id is absent from that parent's model references.

    Notes
    -----
    Parent validation occurs once in this independent boundary call.
    Different attempts may share a parent/model pair and worker. This
    function does not enforce collection-wide attempt uniqueness, inspect
    worker readiness, reserve capacity, or mutate scientific inputs.
    Node usage scope: Shared - Used by both root and worker nodes.
    """
    # Check the outer record without recursively traversing its fields.
    if not isinstance(value, AttemptInputs):
        validate_declared_types(value, expected_type=AttemptInputs)

    # Validate each routing identity directly without constructing a composite key.
    validate_identifier(value.attempt_id, field="attempt_id")
    validate_identifier(value.parent_id, field="parent_id")
    validate_identifier(value.model_id, field="model_id")
    validate_identifier(value.worker_id, field="worker_id")

    # Resolve membership only after the parent has passed its complete contract.
    try:
        validate_parent_evaluation(parent)
    except (TypeError, ValueError) as error:
        raise type(error)(f"parent is invalid: {error}") from error

    # The parent identity establishes the model-ID scope of this allocation.
    if value.parent_id != parent.parent_id:
        raise ValueError(
            "parent_id must equal parent.parent_id; "
            f"expected ID prefix: {parent.parent_id!r}; "
            f"got ID prefix: {value.parent_id!r}."
        )

    # Compare model IDs directly; one lookup needs no auxiliary key collection.
    if not any(model.model_id == value.model_id for model in parent.models):
        raise ValueError("model_id must identify a parent model; " f"unknown ID prefix: {value.model_id!r}.")
