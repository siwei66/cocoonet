# Cocoonet development roadmap

## General phase map

1. Shared identities, records, and component contracts
2. Filesystem ownership and durable persistence foundations
3. Reusable EvaluationTask configuration and lifecycle foundations
4. Dataset normalization and authoritative realized partitions
5. Technically enforced model execution boundary
6. Scikit-learn and custom-model preparation and execution
7. Baseline fold evaluation and validation results
8. Ordinary reports and visualization data
9. Optional sample influence
10. PyTorch reconstruction and evaluation integration
11. Bounded parallel evaluation and attempt scheduling
12. Complete attempt result bundles and worker persistence
13. Local coordinator, worker control, and result acceptance
14. Bounded operations, delivery waits, and result retention
15. Cooperative interruption, local reconciliation, and reuse
16. Private online-worker connection and control
17. Online synchronization, execution, and delivery
18. Mixed scheduling and duplicate-attempt arbitration
19. Explicit worker data management and cleanup
20. External public-worker service integration
21. Complete compatibility and lifecycle verification

## 1. Shared identities, records, and component contracts

### Intention

Establish a shared vocabulary for dataset, sample, model, parent, attempt,
prediction, report, failure, and runtime observations before their producers and
consumers diverge. Configuration, scientific outcomes, operational progress, and
worker availability remain distinct. This foundation is recorded as implemented
and verified in the existing development documents.

### Technical route

Small immutable records and pure validators represent identity scopes, exact
sample/class alignment, fixed parent inputs, and failure provenance. Scientific
value meaning follows the value and its failure associations, while evaluation
outcome is derived from the complete result. Runtime records describe
observations rather than performing scheduling or establishing acceptance.
Compatibility is decided from plain release metadata. Internal record layouts
and validation mechanics are documented in their audited source.

### Unit component map

| Unit | Component names | Intention | Technical tip |
| --- | --- | --- | --- |
| Identity vocabulary | `ReportName`, `validate_identifier`, `validate_label` | Distinguish scoped identities from user-facing labels and report categories. | Separate identity and label checks preserve their different domains. |
| Samples and partitions | `SampleRecord`, `PartitionReference`, `FoldRecord`, `PartitionSchedule`, `validate_source_reference`, `validate_sample_record`, `validate_partition_schedule` | Describe shared sample metadata and the complete ordered partition association. | Source syntax, sample validity, and cross-fold associations have separate validation owners. |
| Configuration references | `TaskKind`, `ModelFamily`, `ConsolidationState`, `ModelReference`, `EvaluationReference`, `ModelingSnapshot`, `validate_model_reference`, `validate_evaluation_reference`, `validate_modeling_snapshot` | Describe incomplete or committed root-side scientific configuration without executing it. | Container validation and cross-reference validation address different facts. |
| Fixed execution inputs | `ParentEvaluation`, `AttemptInputs`, `validate_parent_evaluation`, `validate_attempt_inputs` | Bind attempts to a fixed parent's model units. | Parent/model association supplies unit identity without another stored key. |
| Failures | `FailureScope`, `TraceContext`, `FailureRecord`, `validate_trace_context`, `validate_failure_record`, `validate_failure_links` | Preserve scoped errors and traceable prerequisite failures. | Shared origins avoid copying the same failure into dependent reports. |
| Predictions | `RegressionPredictions`, `ClassificationPredictions`, `validate_regression_predictions`, `validate_classification_predictions` | Associate model outputs and unavailable values with exact samples and classes. | Alignment and availability remain independently checkable. |
| Complete results | `ReportStatus`, `ReportOutcome`, `EvaluationOutcome`, `AttemptResult`, `validate_report_outcome`, `validate_attempt_result`, `derive_evaluation_outcome` | Represent complete scientific outcomes while preserving independent report failures. | Outcome derivation consumes validated evidence rather than maintaining another status. |
| Execution observations | `ExecutionStatus`, `AttemptStatus`, `StopStatus`, `StopReason`, `ParentProgress`, `StopDisposition`, `AttemptProgress`, `validate_parent_progress`, `validate_stop_disposition`, `validate_attempt_progress` | Describe parent execution, assigned attempts, and cooperative stop observations. | Stop disposition and attempt status describe different lifecycle facts. |
| Worker observations | `WorkerAvailability`, `WorkerProcessStatus`, `OwnershipStatus`, `CompatibilityStatus`, `ParentContextReadiness`, `WorkerObservation`, `validate_worker_observation` | Describe usability, parent readiness, and occupied attempt capacity separately. | Free capacity is derived from reservations rather than another maintained counter. |
| Operation observations | `OperationKind`, `OperationStatus`, `BoundedOperation`, `ReceiptStatus`, `PersistenceStatus`, `validate_bounded_operation` | Describe bounded operational work without selecting an accepted result. | A later connection round has its own operation identity. |
| Compatibility | `CompatibilityMetadata`, `validate_compatibility_metadata`, `require_compatible` | Establish release compatibility before executable payload access. | Metadata validation and cross-node comparison remain separate. |

## 2. Filesystem ownership and durable persistence foundations

### Intention

Establish visible managed storage, user-source ownership, safe fresh
preparation, and reliable publication before configuration or execution can
create persistent artifacts. Existing development records mark this foundation
implemented and verified. State files support inspection; complete final result
bundles remain the evidence of scientific completion.

### Technical route

Canonical physical paths provide the boundary for protected locations and
bidirectional source ownership checks. Semantic path builders locate the
contracted root and worker layouts. Focused file and directory publication
operations distinguish complete artifacts from staging. Deterministic CSV codecs
and serialized asynchronous writers preserve metadata and attempt-row identity;
structured logs retain operational context. Existing-directory opening is
separate from fresh preparation, and domain schemas remain with their producing
phases.

### Unit component map

| Unit | Component names | Intention | Technical tip |
| --- | --- | --- | --- |
| Storage declarations | `StorageError`, `RootStorageLayout`, `WorkerStorageLayout`, `WorkerParentStorageLayout`, `BundlePublicationPaths` | Describe storage locations and scoped operational failure. | — |
| Physical paths | `resolve_physical_path`, `_normalized_path_parts`, `_paths_equal`, `_is_path_within` | Resolve aliases and compare physical filesystem boundaries. | Component comparisons avoid lexical-prefix ambiguity. |
| Protected roots | `discover_protected_locations`, `_validate_managed_work_dir_against`, `validate_managed_work_dir` | Identify locations unsuitable for managed root storage. | Discovery and pure comparison keep environmental evidence separate from decisions. |
| Source ownership | `_validate_canonical_dataset_source_ownership`, `validate_dataset_source_ownership`, `validate_work_dir_ownership` | Check proposed storage against all configured user sources before mutation. | Aggregate validation covers retained source paths as well as new ones. |
| Path identifiers | `_validate_dataset_id`, `_validate_parent_id`, `_validate_positive_decimal_identifier` | Check the semantic identifier forms used by managed paths. | Path-specific checks are narrower than general identity validation. |
| Root and worker layouts | `build_root_storage_layout`, `build_worker_storage_layout`, `build_worker_parent_storage_layout` | Locate contracted root, worker, and parent storage scopes. | Layout construction describes paths without preparing artifacts. |
| Dataset and model locations | `worker_dataset_directory`, `root_trusted_model_dill_path`, `worker_trusted_model_dill_path` | Locate dataset copies and the existing trusted-model path boundary. | Legacy dill-named helpers remain distinct from later family-specific serialization. |
| Bundle locations | `root_bundle_publication_paths`, `worker_bundle_publication_paths` | Locate sibling staging and final result directories. | Both node roles share publication naming while retaining separate ownership. |
| File publication | `staged_file_path`, `publish_staged_file`, `discard_staged_file` | Publish or discard one exact staged file. | Staging location and final authority remain separate facts. |
| Bundle publication | `publish_staged_bundle`, `discard_staged_bundle` | Publish or discard one complete staged result directory. | One directory boundary keeps bundle members in a common lifecycle. |
| Metadata | `NodeRole`, `CocoonetMetadata`, `current_compatibility_metadata`, `validate_cocoonet_metadata`, `encode_cocoonet_metadata_csv`, `decode_cocoonet_metadata_csv` | Capture and round-trip plain node metadata. | Encoding and decoding share the persistence layout in contracts. |
| Root preparation and opening | `prepare_work_directory`, `open_work_directory` | Separate fresh managed-directory preparation from non-destructive opening. | Existing metadata is evidence for opening rather than permission to initialize. |
| Attempt-state persistence | `ExecutionStateRecord`, `validate_execution_state_records`, `encode_execution_state_csv`, `decode_execution_state_csv`, `_execution_state_lock`, `_merge_execution_state_records`, `replace_execution_state`, `load_execution_state` | Preserve observed attempt rows through serialized complete-file updates. | Exact prior observations distinguish stale revisions from append-only additions. |
| Structured logs | `LogChannel`, `StructuredLogRecord`, `validate_structured_log_record`, `encode_structured_log_record`, `decode_structured_log_record`, `append_root_log` | Persist inspectable operational events and scoped failures. | The event codec and node-specific routing serve separate boundaries. |

## 3. Reusable EvaluationTask configuration and lifecycle foundations

### Intention

Provide reusable prospective root configuration without starting an evaluation.
Incomplete configuration, ordered model and worker registries, safe fresh
initialization, and read-only inspection form the public foundation.
Model-evaluation edits and worker-only edits have different effects on parent
reuse. Explicit configuration and progress cloning provide independently owned
destinations, while ambiguous generic copying is rejected. The package root
exposes only the primary task entry point and version inspection; optional
output-record imports are isolated in `cocoonet.types` and are not required by
ordinary task workflows.

### Technical route

Configuration records and pure lifecycle helpers precede the mutable
configuration interface. Existing storage preparation supplies its filesystem
boundary. Model inputs remain opaque candidates or canonical file references
until isolated adapters are available. Validation and staging precede bounded
registry commits, and inspection derives detached presentations. Worker
registration describes configuration rather than runtime readiness. Generic
copying fails explicitly. Configuration cloning prepares fresh storage, retains
prospective configuration, and resets lifecycle progress. Progress cloning
copies an inactive managed work directory and its lifecycle state into an
independent destination, rebasing managed path references while retaining
user-owned dataset references. Public release keeps the package root minimal.
`EvaluationTask` owns record construction, while `cocoonet.types` provides an
optional stable import path for output-record annotation and inspection.

### Unit component map

| Unit | Component names | Intention | Technical tip |
| --- | --- | --- | --- |
| Configuration records | `WorkerKind`, `ModelRegistration`, `WorkerConfiguration`, `validate_model_registration`, `validate_worker_configuration` | Describe prospective model and worker configuration. | Record validity and registry-wide agreement are different checks. |
| Registered model association | `_RegisteredModel`, `_RegisteredModel.model_id`, `_RegisteredModel.model_label` | Keep opaque model input associated with one immutable reference. | Derived properties avoid duplicated identity state. |
| Model staging | `_normalize_model_family`, `_normalize_task_kind`, `_stage_model_registration` | Prepare a validated prospective registration without committing it. | Shared staging preserves singular and bulk validation agreement. |
| Edit lifecycle | `_consolidation_after_evaluation_edit`, `_require_configuration_editable` | Separate configuration-edit admission from consolidation changes. | Worker-only edits bypass the scientific edit transition. |
| Parent preparation | `prepare_parent_evaluation` | Derive a fixed scientific parent description from complete prospective configuration. | — |
| Construction and initialization | `EvaluationTask`, `EvaluationTask.__init__`, `EvaluationTask.initialize` | Prepare fresh root storage and empty task configuration. | Construction and initialization share the same state defaults. Initialization clears task-owned configuration after storage preparation succeeds. |
| Inspection | `EvaluationTask.work_dir`, `EvaluationTask.state`, `EvaluationTask.parent_id`, `EvaluationTask.snapshot` | Expose root configuration without sharing mutable registries. | Snapshots derive their views from the owned records. |
| Model presentation | `_model_input_display`, `_filter_registered_models`, `_models_to_dataframe`, `EvaluationTask.list_models` | Present matching model metadata without invoking model behavior. | Presentation limits remain separate from registry mutation scope. |
| Model mutations | `EvaluationTask.add_model`, `EvaluationTask.remove_model`, `EvaluationTask.add_models`, `EvaluationTask.remove_models` | Apply singular or atomic bulk model configuration changes. | Singular semantics and shared staging support consistent batch commits. |
| Worker availability, network phase deferred | `EvaluationTask.list_available_workers` | Present worker-reported availability independently of task allocation membership. | Workers initiate root-directed connections. The future network implementation initializes the availability snapshot, replaces it after completed heartbeat and handshake rounds, and refreshes it before `run` allocates attempts. |
| Worker registry | `EvaluationTask.add_worker`, `EvaluationTask.add_workers`, `EvaluationTask.list_workers`, `EvaluationTask.remove_worker`, `EvaluationTask.remove_workers` | Maintain task-allocation membership independently of current worker availability. | Worker addition later retrieves worker-owned properties from the available snapshot. Runtime allocation requires a worker ID to occur in both the available snapshot and task registry. |
| Copy rejection | `EvaluationTask.__copy__` | Reject shallow copying that cannot express independent persistence and lifecycle ownership. | Direct users to the explicit configuration or progress cloning operation. |
| Configuration cloning | `EvaluationTask.clone_configuration` | Reuse prospective configuration in a freshly prepared work directory without execution progress. | Retain independently editable registry containers and authoritative prospective-configuration persistence, retain original model and dataset inputs, ignore rather than copy files under `models_for_transfer/` and `dataset_for_transfer/`, and reset parent identity, transient worker availability, and execution progress. |
| Progress cloning | `EvaluationTask.clone`, `_clone_work_directory` | Duplicate inactive persisted progress and corresponding in-memory state into an independent work directory. | Reject active execution; rebase references to managed paths while retaining external dataset references. Future persistence schemas should use owner-relative managed paths where possible and must add codec-owned rebasing for any absolute managed paths. |
| Public release surface | `get_version`, `EvaluationTask` and the public declarations listed in contracts | Expose the primary task interface while keeping output-record imports optional and separate from ordinary workflows. | The package root exports only `EvaluationTask` and `get_version`. `cocoonet.types` exposes output records for optional annotation and inspection; users normally call task methods without importing or constructing these records. Lifecycle and selection enums and staging-oriented records remain internal. `get_version` is a public convenience only and must never be used internally. |

## 4. Dataset normalization and authoritative realized partitions

### Intention

Load and validate one active dataset, then realize or load one authoritative
partition schedule for it. Inline features, reconstructible tensors, and
file-backed samples share sample identity, labels, grouping, and independent
training/testing eligibility. User-owned sources remain outside managed root
storage, and every model of a parent shares the same saved memberships.

### Technical route

Source adapters standardize supported tables one source at a time and preserve
exact sample associations through reference generation. Root-side partition
preparation either realizes configured splitting or validates an existing
artifact. Build separate training and testing eligibility pools before
allocating folds. Keep groups together in grouped methods, enforce group
separation in every saved fold, and require every eligible class on both sides
of stratified folds. If greedy stratified grouped allocation fails, attempt
exact reassignment only when the full search fits the user-configured assignment
limit. A limit of zero disables exact reassignment. Transfer preparation
produces reusable compressed or sharded representations from stored source
sizes, with metadata-based cross-execution reuse. Each dataset uses one input
kind. Validate the configured dataset-wide shape against every file-backed
sample before accepting the dataset. Every realized or loaded fold must contain
at least two training samples and at least one testing sample. Dataset-reference
metadata and realized partition persistence are prospective-configuration
artifacts carried by configuration cloning; files under `dataset_for_transfer/`
are ignored and regenerated from the retained original dataset sources when
transfer preparation is next required. Dataset identity metadata is retained for
validation before and after every later synchronization; a mismatch is dataset
drift rather than reusable preparation.

### Unit component map

| Unit | Component names (planned) | Intention | Technical tip |
| --- | --- | --- | --- |
| Source reading and standardization | `read_dataset_source`, `standardize_dataset_source`, `parse_tensor_shape` | Translate user tables into the common sample-oriented representation. | Initial label matching and later internal identity alignment serve different stages. |
| Dataset association | `prepare_dataset_reference`, `validate_dataset_association` | Bind standardized samples to their actual source files and dataset identity. | Logical references remain independent of machine storage paths. |
| Partition preparation | `EvaluationTask.split_data`, `EvaluationTask.load_split`, `realize_partition_schedule`, `load_partition_schedule`, `persist_partition_schedule` | Realize or load one authoritative ordered schedule for the active dataset. | Root and worker dataset references and the shared partition schedule use Parquet. If the active schedule already exists, `replace=False` raises an error and preserves it, while `replace=True` atomically replaces it. New schedules receive a random partition ID. Loading preserves the saved ID. The root can seed fold membership allocation independently of within-fold ordering. Loading restores the saved memberships and the seed used to reconstruct sample order. |
| Transfer preparation | `prepare_tabular_transfer`, `load_transfer_preparation_state`, `persist_transfer_preparation_state` | Prepare reusable source-wise representations without changing original data. | Per-source sizing and dataset-wide shard naming address different scopes. |
| Dataset loading | `EvaluationTask.load_dataset` | Validate and register the active dataset. | Use the existing scientific-configuration edit lifecycle. |
| Dataset and split management | `EvaluationTask.list_dataset`, `EvaluationTask.remove_dataset`, `EvaluationTask.list_split`, `EvaluationTask.remove_split`, `EvaluationTask.validation_method`, `EvaluationTask.data_split_config`, `EvaluationTask.get_sample_order` | Inspect or clear the active dataset and split. | Split properties read the active in-memory configuration. `list_split` validates the persisted schedule. Removing the dataset also removes its dependent split. `get_sample_order` reconstructs the specified fold’s training order from the saved schedule. |

## 5. Technically enforced model execution boundary

### Intention

Establish an internal worker-side boundary that contains executable loading,
reconstruction, and model operations while keeping asynchronous worker
supervision responsive and protecting host resources through enforced OCI
attempt budgets and worker-wide reserve supervision. A worker-owned immutable
trust policy separates `private` mode (root-local and private online workers
with trusted custom-model deserialization) from `declarative` mode (public
online workers admitting only declarative specifications and non-executable
model data). Phase 5 introduces no public APIs, and the coordinator remains
outside model execution.

### Technical route

A pluggable backend protocol separates trusted private execution from sandboxed
execution: `LocalSubprocessBoundary` serves trusted `private` root-local and
opt-in private workers in an isolated local Python subprocess sharing the host
environment with recursive process-tree cleanup and ephemeral scratch wiping,
while `OCIContainerBackend` serves `declarative` (and opt-in sandboxed) workers
in Docker OCI containers and fails closed whenever Docker prerequisites or
approved seccomp/image checks are unavailable. Inside the Docker boundary,
access is limited to read-only runtime and system libraries (plus GPU devices
for non-CPU workers) and a wiped ephemeral scratch/shared-memory area with size
caps, denying user files, managed storage, and all networking including loopback
via `SCMP_ACT_KILL` on network-family sockets. Before OCI launch, admission
reserves the CPU quota and a RAM budget from current worker headroom after
accounting for outstanding attempt commitments. Docker applies the admitted CPU
and RAM caps and the configured PID cap. Each attempt reuses one boundary across
folds with startup/handshake and optional invocation timeouts; ordinary handler
exceptions return bounded data-only error replies so the session survives
independent folds, while confirmed boundary crashes transition the attempt to
`ATTEMPT_FAILED` without mid-attempt respawn. Models remain behind plain handles
over a non-executable JSON-and-buffer IPC codec forbidding `pickle` or `dill` on
boundary-to-host replies. Host-side data access resolves containment-checked
paths, applies configured inline tensor reshaping, honors `shuffle` using the
root's deterministic `random.Random` order for training only, and preserves
testing order. The supervisor enforces reserves and closes boundaries.
`WorkerControl` handles cooperative stops. The attempt runner logs lifecycle
events and attempts to persist `ATTEMPT_FAILED` after reserve exhaustion.

### Unit component map

| Unit | Component names (planned) | Intention | Technical tip |
| --- | --- | --- | --- |
| Worker storage and reserve prerequisites | `worker_trusted_model_path`, `WorkerStorageLayout` (`sys_logs`), `append_worker_log`, `validate_worker_configuration` | Provide format-aware worker model paths, `sys_logs/` routing, and strictly positive reserve validation required by Phase 5. | Keep legacy `.dill` helpers isolated. Route worker-wide system logs to `sys_logs/`. On `ENOSPC`, `append_worker_log` emits the record to stderr when available. Enforce a strictly positive minimum `memory_reserve_pct` (`>= 1%`). |
| Execution boundary | `ExecutionTrustMode`, `BoundaryPolicy`, `ModelExecutionBoundary`, `LocalSubprocessBoundary`, `ensure_docker_runtime_ready`, `OCIContainerBackend` | Own the pluggable enforcement backends, worker-owned trust profile, runtime readiness preflight, non-executable IPC channel, and attempt-scoped boundary lifetime. | Restrict `LocalSubprocessBoundary` strictly to `private` mode with recursive process-tree and ephemeral scratch cleanup. Use `OCIContainerBackend` (Docker) for `declarative` and opt-in sandboxed workers, failing closed when prerequisites are unavailable, allowing only read-only runtime/library mounts (plus GPU devices when non-CPU) and capped scratch/memory/PIDs, and denying all networking including loopback via `--network=none` and `SCMP_ACT_KILL` on network-family sockets. Enforce startup/handshake timeouts and optional invocation timeouts; forbid `pickle`/`dill` on boundary-to-host replies. |
| Framework data access | `iter_execution_feature_chunks`, `prepare_execution_inputs`, `validate_regression_execution_outputs`, `validate_classification_execution_outputs` | Mediate host-side dataset reading into chunked streamed inputs and validate raw outputs into standardized predictions or scoped failures. | Resolve relative paths contained within `datasets/dataset_<dataset_id>/` (matching inline Parquet shards by `sample_id` with optional configured tensor reshaping and file-backed `.npy`/`.npz` samples). Honor `shuffle` on training samples only using the root's deterministic `random.Random` order, preserve saved testing order, and lazily yield byte-bounded contiguous configured-precision `X` chunks per population (packing small samples together and slicing oversized single samples without materializing train and test together), with `float64` regression `y` and `ScalarLabel` tuples for classification `y`. Map sandbox violations to scientific `FIT_PREDICTION` failures and unexpected boundary crashes to operational `ATTEMPT_FAILED`. |
| Isolated invocation | `load_model_in_boundary`, `begin_staged_buffer`, `append_staged_buffer_chunk`, `fit_model_in_boundary`, `predict_model_in_boundary` | Contain executable deserialization, declarative admission, and handle-based fold execution strictly inside the boundary. | Never deserialize on the host. Enforce `private` family-to-extension dispatch (`.pt`, `.joblib`, `.pkl`, `.dill`, no cross-format fallback) via a minimal internal loader registry, and strictly reject executable payloads in `declarative` mode in favor of an opaque declarative envelope for Phase 6/10 reconstructors. Reuse one boundary per attempt with separate fold fit and predict calls and chunked array uploads sent as sequential bounded messages over the existing framed invoke transport, returning bounded data-only error replies for handler exceptions so the session survives independent folds, pre-allocating one contiguous writable buffer per staged array with a single-frame inline fast path for small folds, keeping test inputs out of fit, releasing training buffers after fit, and releasing fitted fold state and test buffers after predict. |
| Worker resource protection | `WorkerResourceMonitor`, `enforce_worker_resource_limits` | Detect worker CPU, RAM, and disk headroom dynamically and prevent supervised processes from exhausting reserved worker resources. | Absorbs worker-level resource detection and limit enforcement dynamically by reserved totals rather than static `N - 1`. Combine Docker container CPU, memory, PID, and scratch caps with an async watchdog enforcing strictly positive minimum RAM and disk reserves (`>= 1%`); For worker-wide reserve breaches, stop supervised attempts one at a time and recheck headroom after each shutdown. Worker-wide measurements do not attribute the breach to a process. Report CPU errors only on enforcement failure or insufficient host CPUs. Trusted local execution uses CPU admission accounting, a polling RAM and disk watchdog, and process-tree cleanup. Hard startup protection for local execution requires OS-enforced process-tree CPU and memory limits and quota-backed storage covering writable paths, installed before model code runs. |
| Responsive control | `WorkerControl` | Own cooperative-stop state and provide stop-aware boundary requests. | Expose the current stop disposition. Apply cooperative stops between invocations, with grace-period termination for an in-flight invocation. Transition `StopStatus` to `OBSERVED` once the stop is applied and log the acknowledgment as a worker-wide lifecycle event. |
| Worker attempt runner | `run_worker_evaluation_attempt`, `run_worker_session_attempt`, `log_execution_failure` | Own the staged worker result bundle, failure IDs, and attempt status for one evaluation attempt. | Run the attempt through the existing session supervisor. When the boundary or supervisor supplies confirmed fault evidence, log the failure in the staged bundle with its attempt and applicable fold context. Record attempt lifecycle events under `sys_logs/`. Apply `ATTEMPT_FAILED` for a confirmed boundary crash and attempt to persist it after watchdog reserve exhaustion. The session does not respawn the boundary mid-attempt. Record a confirmed sandbox violation as `FIT_PREDICTION` with no immediate status change. A timeout alone does not establish either fault. The session supervisor retains boundary cleanup and CPU reservation ownership. |

## 6. Scikit-learn and custom-model preparation and execution

### Intention

Support serial model reconstruction, fitting, and prediction for standard
scikit-learn and custom scikit-learn-like inputs without adding new public
APIs. The same standardized prediction boundary serves later evaluation and
reporting. Trusted `private` local and private-online inputs remain strictly
separated from isolated `declarative` adapters, optional framework dependencies
stay lazily imported per family, and Phase 20 multi-tenant public-worker
service policies do not shape Phase 6 workflows.

### Technical route

File-backed executable inputs (`.joblib` for `sklearn`; `.joblib`, `.pkl`, or
`.dill` for `sklearn-like`, preserving compound suffixes) are read as raw bytes
and validated, reset, and re-serialized inside a Phase 5 boundary so the root
never deserializes user files directly; already-live in-memory objects are
validated and serialized directly on the root, and declarative `.json` files
are validated as non-executable UTF-8 JSON. Separate trusted and declarative
managed path helpers publish `.joblib` for `sklearn`, `.dill` for
`sklearn-like`, and standalone `.json` for declarative `sklearn` models via
atomic staging. Inside the boundary, a reconstructor hook validates and builds
pristine state during `load_model` before fold 1, while a thin
`python -m cocoonet._execution_worker` CLI dispatches lazily by family without
top-level `sklearn` or `torch` imports or CLI `class_labels`. Fresh folds use
`clone` with `deepcopy` fallback and preserve user hyperparameters
(`random_state`, `n_jobs`) verbatim. Execution passes configured shapes
verbatim to `sklearn-like` (rejecting unsupported `X.ndim >= 3` for native
`sklearn`), accepts string classification targets directly, treats absent
`predict_proba` or unseen fold classes as unavailable `None` cells with failure
provenance, aligns class columns inside the boundary using IPC-supplied
`class_labels`, squeezes `(n, 1)` and widens non-boolean integer regression
outputs to `float64`, and clips probabilities only within dtype-aware tolerance
without row renormalization. Declarative `sklearn` reconstruction admits only
standard estimators plus `Pipeline`, `ColumnTransformer`, soft-voting
`Voting*`, and `Bagging*`, rejecting callables and arbitrary objects.

### Unit component map

| Unit | Component names (planned) | Intention | Technical tip |
| --- | --- | --- | --- |
| Managed model paths and persistence | `root_trusted_model_path`, `root_declarative_model_path`, `worker_declarative_model_path`, `serialize_managed_model`, `load_managed_model` | Locate and atomically persist separated trusted and declarative model artifacts for reuse. | Keep trusted (`.pt`, `.joblib`, `.pkl`, `.dill`) and declarative (`.json`) path builders separate with containment and symlink checks, leave legacy `root_trusted_model_dill_path` isolated, publish via `staged_file_path` and `publish_staged_file`, and standardize managed outputs to `.joblib` (`sklearn`), `.dill` (`sklearn-like`), and `.json` (declarative). |
| Input preparation | `load_user_model_input`, `validate_model_candidate`, `prepare_fixed_model_input` | Resolve opaque registrations into validated fixed trusted or declarative inputs without exposing the root to untrusted deserialization. | Route file-backed executable inputs (`.joblib` for `sklearn`; `.joblib`/`.pkl`/`.dill` for `sklearn-like`, preserving compound suffixes) through a Phase 5 boundary; validate live in-memory models directly on the root and `.json` files via the non-executable schema validator. Enforce standard `sklearn` membership for `sklearn`, and for `sklearn-like` require `fit`/`predict` (plus optional `predict_proba` and post-fit `classes_` for classification). |
| Initialization | `initialize_sklearn_model`, `initialize_sklearn_like_model`, `create_fold_model` | Establish pristine construction state and produce independent untrained fold models. | Reconstruct hyperparameter-only `sklearn-like` models from defaults plus supplied parameters (raising loudly on missing required parameters), retain weights when required, use `clone` with `deepcopy` fallback per fold, and preserve model-level `random_state` and `n_jobs` verbatim without cross-fold state mutation. |
| Execution adapters | `fit_model`, `predict_model`, `align_model_predictions` | Fit fold models and return standardized regression or boundary-aligned classification outputs. | Pass shaped `X` verbatim to `sklearn-like` and raise a clear `ValueError` for unsupported `X.ndim >= 3` on native `sklearn`. Accept string classification targets directly. Squeeze `(n, 1)` and widen non-boolean integer regression outputs to `float64`. Align probabilities inside the boundary against IPC-supplied `class_labels`, marking absent `predict_proba` or unseen fold classes as unavailable `None` with failure provenance, and clip only within dtype-aware tolerance (`1e-12`/`1e-6`/`1e-3`) without row renormalization. |
| Declarative input | `prepare_declarative_model`, `reconstruct_declarative_model` | Encode and reconstruct standalone declarative `sklearn` `.json` specifications for Phase 5's opaque declarative envelope. | Restrict Phase 6 declarative support to `sklearn` only (standard estimators plus `Pipeline`, `ColumnTransformer`, soft-voting `Voting*`, and `Bagging*`; reject `Stacking*`, `CalibratedClassifierCV`, `*CV`/`*SearchCV`, callables, and arbitrary objects). Carry the exact UTF-8 `.json` bytes directly in `buffers[0]` over Phase 5 IPC. |
| Boundary integration and CLI | `reconstruct_loaded_model`, `_execution_worker` CLI entrypoint | Wire validation, reconstruction, and alignment into Phase 5's `load_model` and worker subprocess/container entrypoint. | Run validation and pristine reconstruction during `load_model` before fold 1 (`stage="reconstruction"`), extend Phase 5 classification IPC to carry `class_labels` and unavailable probability cells, and expose `python -m cocoonet._execution_worker` with bounded CLI flags and lazy per-family imports (no top-level `sklearn`/`torch` imports and no `class_labels` on CLI). |

## 7. Baseline fold evaluation and validation results

### Intention

Evaluate one complete model attempt over the saved parent schedule and retain
its primary held-out predictions. Reconstruction failure and primary-validation
failure remain distinct scientific outcomes, and successful independent folds
survive later fold failures. Fold computations remain within the attempt rather
than becoming distributed tasks.

### Technical route

Initial reconstruction establishes pristine construction state. Each realized
fold receives a fresh model, its saved training population, and its unchanged
testing population. Standardized predictions and provenance form the validation
payload and the later influence baseline. Independent folds continue after
scoped model exceptions returned as bounded data-only error replies when
construction remains usable, whereas confirmed boundary crashes terminate the
attempt operationally as `ATTEMPT_FAILED`. Calling code must not assume a
confirmed sandbox violation is reachable under non-sandboxed
`LocalSubprocessBoundary`, where nonzero unexpected exits classify as confirmed
boundary crashes; confirmed sandbox violations remain specific to sandboxed
container backends. Initial reconstruction failure yields a failure-only
outcome; incomplete primary validation blocks branches requiring a complete
baseline.

### Unit component map

| Unit | Component names (planned) | Intention | Technical tip |
| --- | --- | --- | --- |
| Fold data access | `resolve_fold_populations`, `collect_fold_sources` | Resolve saved memberships and their sample/source associations. | Read membership from the saved partition schedule and resolve sources from the dataset reference by sample ID. Persist the schedule as the sole fold membership artifact. |
| Primary fold | `evaluate_primary_fold` | Fit and predict one fold with independent learned state. | — |
| Attempt validation | `evaluate_primary_validation`, `build_validation_result` | Collect aligned fold results and their complete-stage outcome. | Stored baseline predictions provide a stable downstream comparison. |
| Scientific failure boundary | `build_reconstruction_failure_result`, `record_primary_fold_failure` | Preserve the distinct reconstruction and primary-fold failure scopes. | Failure provenance identifies unavailable values without replacing successful folds; treat structured model errors as scoped fold failures, confirmed boundary crashes as operational attempt failures, and confirmed sandbox violations as container-only rather than assuming them on `LocalSubprocessBoundary`. |

## 8. Ordinary reports and visualization data

### Intention

Produce independent performance, residual, and visualization data from
primary-validation results. Reports preserve explicit sample and class identity,
actual scientific values, and scoped failures. Standard metrics retain
conventional definitions, while agreed project-specific variations remain
identifiable in their owning source documentation.

### Technical route

Report producers consume the shared validation evidence rather than retraining
models. Classification follows the agreed classwise, micro-average, and
macro-average measures and signed probability-residual analysis; regression
follows its agreed performance and residual conventions. Shared intermediates
support independent report branches. Scientific undefinedness, permitted
infinities, computational unavailability, and non-applicability remain distinct.
Visualization producers return rendering data. Contracts define the CSV
performance and Parquet residual layouts. Audited source documents detailed
formulas, edge behavior, and approved missing-value choices.

### Unit component map

| Unit | Component names (planned) | Intention | Technical tip |
| --- | --- | --- | --- |
| Classification performance | `compute_classification_performance` | Produce classwise and aggregate classification measures. | — |
| Classification residuals | `compute_probability_residuals`, `compute_residual_z_scores`, `compute_residual_summaries`, `compute_residual_mahalanobis` | Describe signed class-probability errors and their sample-level structure. | Class order and shared residual populations connect the calculations. |
| Regression reports | `compute_regression_performance`, `compute_regression_residuals` | Produce regression measures and aligned residual analysis. | Sign and population conventions belong beside the owning calculation. |
| Visualization data | `build_roc_data`, `build_scatter_data`, `build_residual_plot_data` | Produce standardized rendering inputs associated with report evidence. | Reusing report evidence avoids a competing numeric summary. |
| Independent report orchestration | `evaluate_ordinary_reports` | Collect report outcomes without extending one failure into an independent branch. | — |

## 9. Optional sample influence

### Intention

Describe the normalized effect of removing a training sample on held-out
predictions. Influence is optional within a complete attempt and depends on
successful primary validation, while remaining independent of ordinary report
computation afterward. Only folds in which the sample trains contribute to that
sample's influence.

### Technical route

Fresh removal models reuse the parent's schedule and the stored primary
predictions as a fixed baseline. Class-specific probability comparisons and
single-target regression comparisons follow the approved generalized Cook-like
measure. Baseline held-out error and actual predictor count determine
normalization; aggregation follows exact held-out comparison counts, including
repeated and zero-change comparisons. Removal failures remain local to sample,
fold, and class, preserving independent contributions. Detailed formulas and
numerical edge behavior belong in the audited calculation source.

### Unit component map

| Unit | Component names (planned) | Intention | Technical tip |
| --- | --- | --- | --- |
| Removal evaluation | `evaluate_sample_removal` | Refit without one eligible training sample and predict unchanged held-out rows. | — |
| Influence contributions | `compute_classification_influence`, `compute_regression_influence` | Quantify normalized prediction change against the stored baseline. | Baseline error and removal prediction change describe different comparisons. |
| Aggregation | `aggregate_sample_influence`, `count_prediction_comparisons` | Associate each sample's contributions with its exact comparison population. | Comparison count follows schedule membership rather than successful numeric contributions. |
| Influence report | `evaluate_sample_influence`, `build_influence_report` | Preserve requested influence values, coverage, and scoped failure provenance. | Ordinary reports and influence share a baseline without sharing failure ownership. |

## 10. PyTorch reconstruction and evaluation integration

### Intention

Extend the established evaluation and report path to supplied PyTorch
reconstruction and training information. Worker-owned device selection and
user-selected initialization remain visible execution inputs. Trusted `private`
root-local and private-online workers retain full custom-model capabilities in
their host Python/CUDA environment, while isolated `declarative` component and
Parquet weight adapters remain strictly separate from trusted paths and free of
Phase 20 public-worker service coupling.

### Technical route

Reconstruction resolves model definition, architecture, data interpretation,
training procedure, loss, optimizer, scheduler, initialization, and supplied
randomness settings. Fresh fold and removal state feeds the existing validation
and reporting components. Under `LocalSubprocessBoundary`, trusted local and
private workers inherit the host Python/CUDA environment directly, while
containerized or remote workers require matching CUDA/PyTorch packages and user
module availability. Self-contained declarative PyTorch reconstruction and
non-executable Parquet weight artifacts with exact tensor reconstruction
metadata plug into Phase 5's opaque declarative envelope without letting Phase
20 public-worker service policies shape trusted `private` training. Framework
loading/training settings determine accounted CPU demand for the next phase, and
device-specific failures remain scoped outcomes rather than reasons for model
substitution. All PyTorch folds use host-driven mini-batch streaming over Phase
5's sequential single-request/single-reply boundary transport (shared by both
`LocalSubprocessBoundary` and `OCIContainerBackend`) so large tensor folds avoid
full-fold CPU RAM materialization while keeping host files outside the boundary.
The host resolves batch memberships and deterministic per-epoch training
shuffling from the saved fold schedule, streams only training batches across
epochs until training finishes, then streams testing batches in saved order;
this reuses Phase 5's per-invocation timeouts and between-invocation cooperative
stops without bidirectional pipe RPC or boundary-side file-reading DataLoader
workers.

### Unit component map

| Unit | Component names (planned) | Intention | Technical tip |
| --- | --- | --- | --- |
| Reconstruction | `initialize_pytorch_model`, `initialize_pytorch_training_state` | Reconstruct the model and its supplied training state. | Pristine state covers optimizer and initialization as well as model structure. |
| Training and prediction | `fit_pytorch_model`, `predict_pytorch_model`, `align_pytorch_predictions` | Adapt PyTorch execution to the existing prediction boundary. | Output interpretation and class alignment connect framework outputs to shared reports. Execute boundary-side training and prediction (across both `LocalSubprocessBoundary` and `OCIContainerBackend`) as host-driven mini-batch steps over Phase 5's sequential boundary transport, applying optimizer and scheduler updates across streamed training batches without reading host files or running boundary-side file-reading DataLoader workers. |
| Public weights | `prepare_public_weight_artifacts`, `load_public_weight_artifacts` | Preserve supplied tensor values in non-executable model-specific Parquet artifacts. | Weight identity remains separate from dataset identity and isolated from trusted `private` PyTorch persistence and Phase 20 service policies. |
| Public components | `prepare_declarative_pytorch_model`, `reconstruct_declarative_pytorch_model` | Resolve declarative PyTorch models through controlled supported components for Phase 5's opaque declarative envelope. | Declarative component restrictions remain isolated from trusted `private` reconstruction and do not introduce Phase 20 multi-tenant service coupling. |
| Evaluation and demand | `evaluate_pytorch_attempt`, `resolve_pytorch_cpu_demand` | Integrate scientific evaluation with framework-aware resource accounting. | Outer attempt concurrency and framework-managed parallelism have separate owners. Host-side attempt orchestration drives epoch and mini-batch scheduling via Phase 5 host data readers, streaming training batches before testing batches so per-batch timeouts and cooperative stops operate between invocations. |

## 11. Bounded parallel evaluation and attempt scheduling

### Intention

Allow concurrent complete CPU attempts while preserving responsive worker
control, fixed model/framework settings, and Phase 5's dynamic worker-wide
resource reserves. Requested concurrency, dynamically admitted capacity, and
active slot reservations remain distinct. GPU execution retains a single
Cocoonet attempt slot.

### Technical route

Attempt admission consumes live CPU, RAM, and disk headroom from Phase 5's
worker resource monitor together with configured concurrency limits and
per-model framework demand rather than static `N - 1` arithmetic. Admission
either grants a new concurrent attempt slot, defers it until reserved headroom
recovers, or rejects incompatible model demand. Slot reservations cover whole
attempt lifetimes, including pending delivery, and changing headroom triggers
admission revalidation without rewriting active reservations. Cocoonet
concurrency remains across attempts, reusing Phase 5's pluggable execution
boundaries, resource enforcement, and asynchronous supervision rather than
reimplementing process or resource ownership. Active OS enforcement reflects the
configured boundary backend: `OCIContainerBackend` combines Docker cgroup CPU,
memory, PID, and scratch caps with Phase 5's async RAM/disk reserve watchdog,
whereas `LocalSubprocessBoundary` has no kernel cgroup hard caps and relies on
Phase 5's async RAM/disk reserve watchdog together with
`LocalSubprocessBoundary`'s recursive process-tree termination across Windows
and Linux so child processes spawned by `joblib` or `multiprocessing` are not
orphaned on shutdown or grace timeout.

### Unit component map

| Unit | Component names (planned) | Intention | Technical tip |
| --- | --- | --- | --- |
| Model demand | `resolve_model_cpu_demand` | Resolve fixed-input per-model framework CPU demand for admission decisions. | Keep user-configured model/framework parallelism fixed; account for duplicates of high-demand models during concurrent admission. |
| Dynamic concurrency admission | `evaluate_attempt_admission`, `derive_effective_attempt_capacity` | Combine Phase 5's live worker resource headroom with configured concurrency limits and model demand to admit, defer, or reject new attempts. | Base admission on dynamic remaining headroom above Phase 5's configured reserves rather than static `N - 1` counts; enforce a single slot for GPU workers. |
| Slot reservations | `reserve_attempt_slot`, `release_attempt_slot` | Associate occupied concurrency slots with complete attempt lifetimes. | Pending result delivery continues to occupy its producing slot until acceptance or terminal settlement. |
| Capacity inspection and revalidation | `inspect_worker_capacity`, `revalidate_worker_capacity` | Expose current concurrency admission evidence and refresh prospective admission after worker headroom changes. | Reduced headroom narrows prospective admission without rewriting existing reservations; active-process enforcement remains in Phase 5 (async RAM/disk reserve watchdog plus `LocalSubprocessBoundary` recursive process-tree cleanup without kernel cgroup caps, or `OCIContainerBackend` Docker cgroup caps plus watchdog). |

## 12. Complete attempt result bundles and worker persistence

### Intention

Turn every complete scientific attempt outcome into one immutable worker result
bundle. Successful values, unavailable values, and failures remain associated
with the same producing attempt. Reconstruction failure and validation failure
can produce complete bundles without being mistaken for failed persistence.

### Technical route

Result assembly collects applicable reports, provenance, visualization data,
references, and logs into a manifest-governed inventory. Root and worker bundles
use Parquet for attempt metadata, validation results, residual analysis, and
sample influence. They use CSV for the bundle manifest, classification or
regression performance, and failures. The attempt metadata file carries the
metadata for each result CSV. Serialization preserves the contracted scientific
value distinctions. Complete staging content passes bundle validation before
directory publication through the storage foundation. Bundle identity and
completeness supply the later delivery boundary; individual members have no
independent acceptance lifecycle. Model-keyed worker paths retain the producing
attempt association inside their metadata.

### Unit component map

| Unit | Component names (planned) | Intention | Technical tip |
| --- | --- | --- | --- |
| Result tables | `encode_result_table`, `decode_result_table` | Round-trip the contracted Parquet and CSV result tables and their metadata. | Value representations distinguish scientific undefinedness from unavailability. |
| Bundle assembly | `build_attempt_bundle`, `build_bundle_manifest` | Collect one attempt's complete artifact inventory and associations. | Conditional artifacts are explicit inventory members rather than missing-file guesses. |
| Bundle validation | `validate_attempt_bundle` | Establish complete schemas, identities, and inventory before publication. | — |
| Worker publication | `publish_worker_bundle`, `publish_staged_bundle` | Publish a validated complete attempt outcome in worker storage. | Scientific outcome and publication success describe separate facts. |

## 13. Local coordinator, worker control, and result acceptance

### Intention

Deliver the first complete normal evaluation through an explicitly configured
root-local worker. The root commits a fixed parent, coordinates attempts, and
accepts durable model results. Startup prerequisite failures remain distinct
from scientific evaluation outcomes, and root coordination itself supplies no
implicit execution target.

### Technical route

Local process control uses the established spawn and duplex-pipe boundary with
explicit bounded message serialization. Local-worker activation defaults to
`LocalSubprocessBoundary` for trusted `private` root-local execution (sharing
the local Python/CUDA environment without requiring Docker, with the documented
trade-off that local user-defined classes are not automatically portable to
containerized or remote workers lacking those packages) and validates the
configured Docker OCI runtime only when container isolation is explicitly
selected. Parent commitment consumes fixed prepared model inputs and the saved
partition, persisting execution configuration and initial attempt observations.
Worker-parent readiness precedes assignment. A validated worker bundle travels
through direct managed-storage handoff; successful root publication establishes
acceptance and its acknowledgement. The root adds its own reference and
inventory without recomputing scientific outputs or repeating worker-side result
validation. Exact runtime declarations remain deferred to their conversation
contracts.

### Unit component map

| Unit | Component names (planned except reused foundations) | Intention | Technical tip |
| --- | --- | --- | --- |
| Run entry | `EvaluationTask.run`, `validate_run_prerequisites`, `run_preflight` | Begin evaluation only with prepared scientific inputs and an explicit usable target. | A temporary preflight worker has a separate lifetime from normal target configuration. |
| Parent commitment | `commit_parent_evaluation`, `persist_execution_configuration`, `create_initial_attempts` | Bind one fixed parent and its initial attempt identities durably. | Commitment and attempt observations retain different persistence roles. |
| Local process control | `start_local_worker`, `send_local_control`, `receive_local_control`, `shutdown_local_worker` | Own the root-local worker's process and bounded control boundary. | Default trusted root-local execution to `LocalSubprocessBoundary` (validating Docker OCI readiness only when containerized isolation is configured); keep bulk artifacts in managed storage rather than control messages. |
| Readiness and assignment | `prepare_worker_parent_context`, `assign_attempt`, `replace_execution_state` | Associate ready worker capacity with the parent's attempt work. | Parent context is established before attempt allocation; dataset metadata is validated before and after every local data synchronization, and drift stops the running parent explicitly. |
| Root acceptance | `accept_local_bundle`, `publish_root_bundle`, `acknowledge_result_publication` | Make a durably published root model bundle the accepted attempt result. | Publication supplies completion evidence even across an interrupted acknowledgement. |

## 14. Bounded operations, delivery waits, and result retention

### Intention

Bound operational retries while keeping scientific completion, result
acceptance, worker availability, and cleanup independently observable. A
completed bundle remains reusable throughout its delivery operation. Retry
exhaustion terminates the relevant operation or attempt without changing the
already computed scientific result.

### Technical route

Operation-owned budgets and observations surround persistence or delivery of the
same completed artifact. Terminal attempt failures remain terminal; any
user-configured later model retry has a new attempt identity. Worker retention
follows confirmed acceptance, applicable task completion, or explicit retention
choices, with a separate parent-transition option. Pending delivery retains both
its bundle and attempt reservation. Connection rounds introduced later have
independent identities and do not reset these budgets.

### Unit component map

| Unit | Component names (planned) | Intention | Technical tip |
| --- | --- | --- | --- |
| Bounded operation | `run_bounded_operation` | Apply an operation-owned attempt budget and retain final failure evidence. | — |
| Result synchronization | `synchronize_completed_result`, `retry_result_synchronization` | Reuse one completed candidate until publication or terminal synchronization failure. | Artifact reuse separates delivery recovery from scientific recomputation. |
| New attempts | `create_retry_attempt` | Represent an explicitly permitted model retry with a new execution identity. | — |
| Retention | `apply_bundle_retention`, `cleanup_previous_parent_results` | Apply bundle-level retention and parent-transition cleanup. | Acceptance, terminal delivery, and deletion remain separate observations. |

## 15. Cooperative interruption, local reconciliation, and reuse

### Intention

Support parent interruption, prospective reconfiguration, and continuation of an
existing execution without losing its scientific identity. Unchanged evaluation
resumes the same parent, including after worker changes. Changed evaluation
requires fresh preparation for a new parent, while late outcomes remain attached
to their original execution.

### Technical route

Cooperative stop observations separate root configuration unlocking from actual
worker inactivity. Recovery reconstructs fixed execution context and validates
final root bundles before reconciling informational attempt rows. Terminal
attempts remain historical, and unfinished model units receive new attempts
under the configured policies. Root-process termination recreates the local
worker rather than reconnecting it. Exact recovery declarations and coordination
between copied configurations remain decisions for this phase, preserving
publication authority across crash and acknowledgement windows.

### Unit component map

| Unit | Component names (planned) | Intention | Technical tip |
| --- | --- | --- | --- |
| Interruption | `EvaluationTask.interrupt`, `request_parent_stop`, `observe_attempt_stop` | Record parent interruption and cooperative worker stopping. | Permission for prospective edits does not establish inactivity. |
| Existing context | `load_fixed_parent_context`, `inspect_published_root_bundles` | Reconstruct execution inputs and authoritative model completion evidence. | A state claim and a validated final bundle provide different evidence. |
| Reconciliation | `reconcile_execution_state`, `resume_existing_parent` | Continue unfinished units while preserving accepted results and parent identity. | Publication-before-acknowledgement is reconciled from the final bundle. |
| Runtime reuse | `attach_existing_execution`, `recreate_local_worker` | Reestablish owned runtime resources for a retained execution. | Configuration copying and runtime ownership are distinct operations. |

## 16. Private online-worker connection and control

### Intention

Extend the stable local lifecycle to authenticated private online workers
without changing root coordination authority. Connection direction, configured
membership, runtime usability, parent readiness, and occupied slots remain
independently observable. A disconnected worker stays configured while
independent connection management continues.

### Technical route

One versioned TLS-protected bidirectional protocol carries control and later
artifact traffic through asynchronous I/O. The selected direction policy governs
both initial establishment and reconnection, with exact Cocoonet release
compatibility checked before normal operation; release compatibility does not
substitute for matching worker Python, CUDA, or third-party package environments
required by custom user-defined models. Private online workers may run either
`LocalSubprocessBoundary` on trusted private hosts or opt-in
`OCIContainerBackend` when operator-configured container isolation is desired.
Root-initiated reconciliation restores eligibility from observed ownership,
context, and capacity. Per-worker periodic connection rounds have independent
budgets and failure scopes. Framing, authentication, heartbeat detection, timer
mechanics, and control acknowledgements remain explicit protocol decisions for
this phase.

### Unit component map

| Unit | Component names (planned) | Intention | Technical tip |
| --- | --- | --- | --- |
| Connection establishment | `connect_private_worker`, `accept_private_worker_connection`, `authenticate_worker_connection` | Establish one authenticated compatible connection under the chosen direction policy. | Direction changes connection establishment rather than coordination ownership. |
| Connection rounds | `run_worker_connection_round`, `schedule_worker_connection_rounds` | Keep per-worker retries independent across periodic connection opportunities. | Distinct rounds do not replenish result-delivery budgets. |
| Control protocol | `encode_control_message`, `decode_control_message`, `exchange_worker_status` | Carry bounded task and lifecycle communication over the established connection. | Message framing and lifecycle evidence have separate responsibilities. |
| Health and reconnection | `monitor_worker_heartbeat`, `reconcile_connected_worker` | Observe lost contact and restore readiness after a usable connection returns. | Unknown process state after lost contact is not proof of process failure. |

## 17. Online synchronization, execution, and delivery

### Intention

Complete private online evaluation by preparing worker-local parent context,
synchronizing fixed model inputs, and delivering immutable attempt results.
Online transport retains the scientific and acceptance semantics established by
the local path. Reusable data readiness remains separate from parent-specific
partition readiness.

### Technical route

Synchronization consumes the fixed prepared representations and establishes
worker-local references before assignment. Synchronizing fixed trusted model
artifacts does not bundle or repair a remote worker's host or container Python
environment; missing remote packages or user-defined class modules surface as
scoped reconstruction failures rather than silent substitution. Completed result
bundles are packaged once and reused through bounded delivery. Package length,
digest, and private authentication metadata precede safe extraction and schema
validation outside the active network loop. Atomic root publication remains
acceptance. Archive selection, tiling, compression settings, canonical
authentication bytes, and acknowledgements remain phase-owned protocol
decisions; public authentication remains tied to the supplied service interface.

### Unit component map

| Unit | Component names (planned except reused foundations) | Intention | Technical tip |
| --- | --- | --- | --- |
| Dataset readiness | `synchronize_dataset`, `prepare_online_parent_context`, `build_worker_data_reference` | Establish exact data and saved partition context on the worker. | Validate dataset metadata before and after every synchronization, including reuse; drift denies readiness and stops the running parent explicitly. |
| Model readiness | `synchronize_model`, `validate_synchronized_model_artifacts` | Make the unit's fixed reconstruction artifacts locally available. | Artifact readiness is separate from model semantic reconstruction and does not guarantee matching remote Python/container packages for custom user-defined classes. |
| Package production | `package_completed_bundle`, `authenticate_result_package` | Produce one reusable result package with integrity and private-origin evidence. | Authentication metadata describes the same immutable package on every retry. |
| Receipt and validation | `receive_result_package`, `verify_result_package`, `extract_result_package_safely`, `validate_attempt_bundle` | Establish a complete valid online candidate without blocking active communication. | Receipt and extraction remain transient stages rather than acceptance. |
| Online acceptance | `accept_online_bundle`, `publish_root_bundle`, `acknowledge_result_publication` | Reuse the root's durable publication boundary for online attempts. | Both topologies converge on the same model-level completion evidence. |

## 18. Mixed scheduling and duplicate-attempt arbitration

### Intention

Coordinate explicit local and online targets through one model-unit lifecycle.
Spare eligible capacity may reduce completion latency through configured
duplicate attempts, while only one bundle can become authoritative for a model.
Connection-loss replacements and reconnected original attempts retain their
shared parent identity.

### Technical route

Root scheduling combines current eligibility, parent readiness, effective
capacity, and reservations. Online response speed is an allocation-time
observation rather than permanent priority. Late duplicate eligibility follows
the agreed idle-capacity conditions and oldest unfinished running unit;
completed results awaiting delivery are a different situation. Per-model
publication serialization arbitrates all candidates, and reconnection reconciles
existing attempt identity against final bundle evidence. Scientific failures in
a complete valid bundle do not remove its publication eligibility.

### Unit component map

| Unit | Component names (planned) | Intention | Technical tip |
| --- | --- | --- | --- |
| Allocation | `select_eligible_worker`, `allocate_ready_attempts` | Match ready work to currently available reserved capacity. | Availability, readiness, and free slots are separate eligibility inputs. |
| Late duplicates | `select_duplicate_candidate`, `create_duplicate_attempt` | Fill otherwise unused eligible capacity under the agreed duplicate conditions. | Execution age differs from time spent awaiting result delivery. |
| Publication competition | `serialize_model_publication`, `abort_competing_attempts` | Preserve first-successful-publication acceptance across concurrent candidates. | Arbitration follows durable publication rather than a preselected attempt. |
| Lost connections | `record_connection_loss`, `create_replacement_attempts`, `reconcile_reconnected_attempt` | Preserve disconnected identities while replacing unfinished work where permitted. | A returning original competes only while its model lacks an accepted bundle. |

## 19. Explicit worker data management and cleanup

### Intention

Provide explicit retained-dataset and user-data cleanup without conflating
configuration removal, connection loss, scientific failure, or resource release.
User-owned sources remain outside worker cleanup ownership. Cleanup eligibility
reflects actual targeted worker activity rather than the root's interruption
status.

### Technical route

Selection and activity evidence establish all-target admission before dataset
deletion begins. Cleanup operates only on managed worker copies, verifies
operational results, and invalidates readiness after successful deletion. A
rejected active-target request has no partial or queued execution. Private
runtime lifecycle remains user-controlled; stronger public release behavior is
integrated through the next phase's supplied interface. Selection declarations,
deletion mechanisms, and verification details remain phase-owned decisions.

### Unit component map

| Unit | Component names (planned) | Intention | Technical tip |
| --- | --- | --- | --- |
| Cleanup selection | `select_cleanup_targets`, `validate_cleanup_inactivity` | Establish the complete selected set and its admission evidence. | Admission failure differs from an operational failure after admitted deletion. |
| Dataset cleanup | `cleanup_dataset`, `verify_dataset_cleanup`, `invalidate_dataset_readiness` | Remove selected retained dataset copies and reflect the loss of readiness. | Successful deletion and readiness invalidation refer to the same worker copy. |
| User-data cleanup | `cleanup`, `verify_user_data_cleanup` | Remove retained managed user artifacts within explicit ownership boundaries. | Source references do not transfer ownership of original data. |
| Retained-data inspection | `inspect_retained_worker_data` | Expose cleanup-relevant managed data and activity observations. | — |

## 20. External public-worker service integration

### Intention

Integrate externally allocated public workers as a strictly additive layer on
top of `OCIContainerBackend` in `declarative` trust mode without reproducing the
service's pool ownership or availability policy and without letting multi-tenant
service constraints shape Phases 6–19. Public execution uses controlled
declarative models and non-executable model data, and confirmed cleanup prevents
one user's work or artifacts from crossing into another allocation.

### Technical route

Multi-tenant public-worker support builds strictly on Phase 5's
`OCIContainerBackend` in `declarative` trust mode, Phase 6/10's isolated
declarative and Parquet-weight adapters, and Phase 16–17's direct root-worker
protocol, keeping Phases 6–19 free of speculative public-service abstractions.
The separately supplied service interface provides allocation, connection
information, authentication, and lifecycle notifications. Public admission
validates supported declarative specifications and resolves permitted local
components while rejecting arbitrary executable payloads and leaving trusted
`private` execution unchanged. Public parent transitions enforce mandatory
earlier-result cleanup after applicable delivery settlement, and allocation
release coordinates stopping, verified managed-data cleanup, and service
notification under the stronger user-isolation boundary. Service endpoints,
credentials, pool timers, and operator provisioning remain external dependencies
rather than inferred Cocoonet contracts.

### Unit component map

| Unit | Component names (planned; service adapter names remain provisional) | Intention | Technical tip |
| --- | --- | --- | --- |
| Allocation integration | `request_public_worker`, `connect_allocated_public_worker` | Consume a service allocation and establish its root-owned connection. | Allocation ownership and task-slot availability remain separate. |
| Public model admission | `validate_public_model_specification`, `resolve_public_model_components` | Admit supported declarative reconstruction inputs and non-executable data strictly inside `OCIContainerBackend` (`declarative` mode) using the isolated Phase 6/10 declarative adapters. | Public service restrictions stay additive in Phase 20 without shaping or narrowing Phases 6–19 trusted `private` models. |
| Parent-transition cleanup | `cleanup_public_previous_parent_results` | Apply mandatory earlier-parent result cleanup at public parent transitions. | — |
| Allocation release | `release`, `stop_public_user_execution`, `verify_public_release_cleanup`, `notify_public_worker_release` | Complete verified user isolation before external resource release. | Cleanup confirmation and the service's pool state have different owners. |
| Failed-cleanup containment | `mark_public_worker_unavailable` | Keep an unconfirmed worker unavailable to a new user under the supplied lifecycle. | — |

## 21. Complete compatibility and lifecycle verification

### Intention

Demonstrate the complete supported workflow across model families, declared
Python versions, and local-only, online-only, and mixed execution. This phase
closes integration coverage while preserving the unit-level verification already
associated with each capability. Public examples describe actual implemented
behavior.

### Technical route

Integration scenarios combine real scientific execution with persistence round
trips, resource limits, interruption windows, delivery exhaustion, reconnection,
duplicate arbitration, reuse, and cleanup across both trust-tiered Phase 5
boundaries: `LocalSubprocessBoundary` for trusted `private` local and
private-online workflows, and `OCIContainerBackend` for opt-in sandboxed and
`declarative` public workflows. Verification explicitly exercises
backend-specific contracts—recursive process-tree cleanup and RAM/disk watchdog
enforcement without kernel cgroup caps on `LocalSubprocessBoundary` versus
Docker cgroup caps and confirmed sandbox-violation classification on
`OCIContainerBackend`—alongside the documented environment-reproducibility
boundary between inherited host environments and containerized or remote
runtimes. Cross-runtime coverage follows declared release support and exact
Cocoonet version compatibility. Final bundle evidence and unchanged scientific
associations provide the common audit trail. Documentation examples follow the
completed public surface; any source fixes remain bounded development units
rather than a redesign of established scientific or lifecycle semantics.

### Unit component map

| Unit | Component names (planned verification functions) | Intention | Technical tip |
| --- | --- | --- | --- |
| Runtime compatibility | `test_supported_runtime_compatibility`, `test_cross_runtime_artifact_roundtrip` | Exercise declared runtime combinations and persisted artifact interoperability. | Plain metadata compatibility, inherited local host environments, and remote/containerized package environments need distinct evidence. |
| Topology workflows | `test_local_evaluation_workflow`, `test_online_evaluation_workflow`, `test_mixed_evaluation_workflow` | Demonstrate complete evaluations under every supported topology. | The same scientific inputs allow topology-independent association checks. |
| Lifecycle recovery | `test_publication_acknowledgement_recovery`, `test_interruption_and_resume`, `test_reconnection_and_duplicate_arbitration` | Exercise identity and acceptance across interruption and concurrent attempts. | Final bundles remain the common authority across crash windows. |
| Capacity and retention | `test_attempt_capacity_and_responsiveness`, `test_delivery_exhaustion_and_retention`, `test_dataset_reuse_and_cleanup` | Verify operational limits without altering scientific outcomes. | Capacity, acceptance, and cleanup observations remain independent; verify both `LocalSubprocessBoundary` (recursive process-tree cleanup, watchdog, and confirmed boundary crashes) and `OCIContainerBackend` (Docker cgroups, watchdog, and confirmed sandbox violations). |
| Public service lifecycle | `test_public_worker_release_isolation` | Verify release and reuse through the supplied service integration. | — |
| Public examples | `test_public_workflow_examples` | Keep documented public workflows aligned with implemented behavior. | — |
