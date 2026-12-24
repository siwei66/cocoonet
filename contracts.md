# Cocoonet public APIs and persistence layouts

FOR AGENTS: DO NOT MODIFY THIS FILE WITHOUT EXPLICIT USER APPROVAL. DO NOT
AUTOMATICALLY APPROVE THE MODIFICATION OF THIS FILE.



## 1 Public APIs

### 1.1 Declaration set

The declarations below are typed API excerpts rather than standalone executable
modules. Referenced record, enum, path, typing, and pandas names use their
audited runtime definitions; imports are for interpretation only.

```python
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, NewType, Sequence

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from numpy.typing import ArrayLike

from cocoonet._contracts.execution import ConsolidationState, ModelingSnapshot
from cocoonet._storage.paths import PathInput


type ScalarLabel = str | np.str_


# Identity values accept built-in and NumPy strings without conversion.
DatasetId = NewType("DatasetId", str)
SampleId = NewType("SampleId", str)
ModelId = NewType("ModelId", str)
ParentId = NewType("ParentId", str)
AttemptId = NewType("AttemptId", str)
FoldId = NewType("FoldId", str)
WorkerId = NewType("WorkerId", str)
PartitionId = NewType("PartitionId", str)
EvaluationConfigId = NewType("EvaluationConfigId", str)
FailureId = NewType("FailureId", str)
OperationId = NewType("OperationId", str)
ArtifactId = NewType("ArtifactId", str)


class ModelFamily(StrEnum):
    SKLEARN = "sklearn"
    SKLEARN_LIKE = "sklearn-like"
    PYTORCH = "pytorch"
    COCOONET = "cocoonet"


class TaskKind(StrEnum):
    REGRESSION = "regression"
    CLASSIFICATION = "classification"


@dataclass(frozen=True, kw_only=True, slots=True)
class ModelReference:
    model_id: ModelId
    model_label: ScalarLabel
    family: ModelFamily
    task_kind: TaskKind


class WorkerKind(StrEnum):
    ROOT_LOCAL = "root-local"
    ONLINE = "online"


@dataclass(frozen=True, kw_only=True, slots=True)
class WorkerConfiguration:
    worker_id: WorkerId
    worker_label: ScalarLabel
    kind: WorkerKind
    device: str = "cpu"
    cpu_capacity: int | None = None
    n_attempt: int = 1
    n_cpu_per_attempt: int = 1
    memory_reserve_pct: float = 20.0  # strictly positive RAM reserve percentage (minimum 1.0; 0.0 is disallowed)


type DatasetInputKind = Literal["inline", "file"]
type FloatingPrecision = Literal["float16", "float32", "float64"]
type SourceReference = str
type TargetValue = ScalarLabel | float | np.floating
type FeatureValues = tuple[np.float16, ...] | tuple[np.float32, ...] | tuple[np.float64, ...]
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


# Sample data storage classes

@dataclass(frozen=True, kw_only=True, slots=True)
class SampleRecord:
    sample_id: SampleId
    sample_label: ScalarLabel
    group: ScalarLabel
    train_mask: int  # positive mask for training permission in all folds
    test_mask: int  # positive mask for testing permission in all folds
    target: TargetValue
    sources: SourceReference | FeatureValues


@dataclass(frozen=True, kw_only=True, slots=True)
class InlineDatasetSchema:  # Fixed schema for inline input kind dataset configuration table
    sample_label_column: str = "sample_label"
    target_column: str = "target_value"
    group_column: str | None = "group"
    train_mask_column: str | None = "train_mask"
    test_mask_column: str | None = "test_mask"
    feature_columns: tuple[str, ...] = ()  # For the rest of the columns following test_mask column in the table, whose column names starting with `"x"` i.e. from `"x1"` to `xn`, n is the total feature number, which should be validated and clarified in docstring.


@dataclass(frozen=True, kw_only=True, slots=True)
class FileDatasetSchema:  # Fixed schema for file input kind dataset configuration table
    sample_label_column: str = "sample_label"
    target_column: str = "target_value"
    group_column: str | None = "group"
    train_mask_column: str | None = "train_mask"
    test_mask_column: str | None = "test_mask"
    file_source_column: str = "path"


@dataclass(frozen=True, kw_only=True, slots=True)
class DatasetConfiguration:
    dataset_id: DatasetId
    input_kind: DatasetInputKind
    task_kind: Literal["regression", "classification"]
    shape: tuple[int, ...] | None
    schema: InlineDatasetSchema | FileDatasetSchema  # Decided according to input_kind
    configuration_source: Path | None
    floating_precision: FloatingPrecision
    records: tuple[SampleRecord, ...]  # Content of the dataset configuration table of the used `schema`


# Partition configuration classes

@dataclass(frozen=True, kw_only=True, slots=True)
class PartitionReference:
    partition_id: PartitionId
    dataset_id: DatasetId


@dataclass(frozen=True, kw_only=True, slots=True)
class PartitionConfiguration:
    method: ValidationMethod
    n_splits: int | None = None
    train_size: int | float | None = None
    test_size: int | float | None = None
    shuffle: bool = False
    random_state: int | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class PartitionSchedule:
    reference: PartitionReference
    configuration: PartitionConfiguration
    sample_id_map: tuple[SampleId, ...]
    fold_id_map: tuple[FoldId, ...]
    training_sample_mask: NDArray[np.bool_]  # positive mask for sample selection in the folds
    testing_sample_mask: NDArray[np.bool_]  # positive mask for sample selection in the folds
```


#### Sample data storage notes

Every inline sample must have exactly len(schema.feature_columns) feature
values. When shape is configured, product(shape) must equal
len(schema.feature_columns).

- Dataset configuration table layout for tabular X stored in configuration table
  directly i.e. `DatasetInputKind="inline"`:

| Column order | Column | dtype |
| --- | --- | --- |
| 1 | `sample_label` | str |
| 2 | `target_value` | str or float |
| 3 | `group` | str |
| 4 | `train_mask` | int |
| 5 | `test_mask` | int |
| 6 | `x1` | float |
| ... | ... | ... |
| n+5 | `xn` | float |

- Dataset configuration table layout for tensor X stored in configuration table
  directly i.e. `DatasetInputKind="file"`:

| Column order | Column | dtype |
| --- | --- | --- |
| 1 | `sample_label` | str |
| 2 | `target_value` | str or float |
| 3 | `group` | str |
| 4 | `train_mask` | int |
| 5 | `test_mask` | int |
| 6 | `path` | str |

`path` contains one nonempty path to a NumPy `.npy` or `.npz` file per sample. A
`.npy` path is unique across rows and its array is the sample. A `.npz` path may
occur in multiple rows. Each row's `sample_label` must match an array key in
that archive, and the selected array is the sample.

#### Partition configuration notes

`training_sample_mask` and `testing_sample_mask` are positive sample masks with
shape (samples, folds) for sample selection in the folds of data splitting. All
folds share the one set of sample IDs with fixed order. Use exactly the same
sample order as in the dataset configuration table i.e. the order of
tuple[SampleRecord, ...] of `DatasetConfiguration.records`. Shuffle is applied
on worker nodes only when consuming the training samples identified from
`training_sample_mask`, using `random_state` to make the shuffling
deterministic. Testing samples identified from `testing_sample_mask` preserve
the saved dataset order.


### 1.2 Root node evaluation task

```python
class EvaluationTask:
    def __init__(
        self,
        work_dir: PathInput,
        *,
        overwrite: bool = False,
    ) -> None: ...

    @property
    def work_dir(self) -> Path: ...

    @property
    def state(self) -> ConsolidationState: ...

    @property
    def parent_id(self) -> ParentId | None: ...

    @property
    def dataset_id(self) -> DatasetId | None: ...

    @property
    def dataset_source(self) -> Path | None: ...

    @property
    def feature_float_precision(self) -> FloatingPrecision | None: ...

    @property
    def validation_method(self) -> ValidationMethod | None: ...

    @property
    def data_split_config(self) -> PartitionConfiguration | None: ...

    def initialize(
        self,
        work_dir: Path | str,
        *,
        overwrite: bool = False,
    ) -> None: ...

    # Dataset management APIs
    def load_dataset(
        self,
        source: PathInput | pd.DataFrame | ArrayLike,
        input_kind: Literal["inline", "file"],
        task_kind: Literal["regression", "classification"],
        *,
        shape: tuple[int, ...] | None = None,  # None for one-dimensional feature variable vector i.e. (some_var_num_k, ) for k-feature X of a sample, must be provided for file input kind, and used for reshaping target shape for inline input kind if not None
        feature_float_precision: Literal["float16", "float32", "float64"] = "float32",  # feature X float precision for dataset transfer preparation and model training
        suppress_return: bool = True,
        replace: bool = False,  # if True, replace existing set dataset, if False, raise error loudly when dataset is already set
    ) -> DatasetConfiguration | None: ...

    def list_dataset(
        self,
        tabular_return: bool = False,
        limit: int = 1000,
    ) -> pd.DataFrame | tuple[SampleRecord, ...] | None: ...

    def remove_dataset(
        self,
    ) -> None: ...

    def split_data(
        self,
        validation_method: ValidationMethod,
        validation_method_params: tuple[float | int, float | int] | int | None = None,
        *,
        random_state_split: int | None = None,  # random state for data splitting
        random_state_order: int | None = None,  # random state for sample order of the folds
        search_limit: int = 10000,
        save_as: Path | str | None = None,  # Optional external backup destination.
        suppress_return: bool = False,
        replace: bool = False,  # if True, replace existing set partition, if False, raise error loudly when partition is already set
    ) -> PartitionSchedule | None: ...

    # `random_state=None` of `split_data` means choose one random state randomly on the root node, and use that state to keep sample order deterministic and identical on workers, instead of passing None to workers and splitting data with random different order on workers.

    def load_split(  # Load from a saved partition schedule table with metadata validated
        self,
        path: Path | str,
        *,
        suppress_return: bool = True,
        replace: bool = False,  # if True, replace existing set partition, if False, raise error loudly when partition is already set
    ) -> PartitionSchedule | None: ...

    def list_split(
        self,
    ) -> PartitionSchedule | None: ...

    # Retrieve the training sample order in sample ID for a fold fixed by random_state_order
    def get_sample_order(
        self,
        fold_id,
    ) -> tuple[SampleId, ...]: ...

    def remove_split(
        self,
    ) -> None: ...

    # Model management APIs
    def add_model(
        self,
        model_input: object,
        model_label: str,
        family: Literal["sklearn", "sklearn-like", "pytorch", "cocoonet"],
        task_kind: Literal["regression", "classification"],
    ) -> ModelReference: ...

    def add_models(
        self,
        models: dict[str, object],
        family: Literal["sklearn", "sklearn-like", "pytorch", "cocoonet"] | dict[str, Literal["sklearn", "sklearn-like", "pytorch", "cocoonet"]],
        task_kind: Literal["regression", "classification"],
        *,
        suppress_return: bool = False,
        tabular_return: bool = False,
        limit: int = 1000,
    ) -> tuple[ModelReference, ...] | pd.DataFrame | None: ...

    def list_models(
        self,
        label: str | None = None,
        family: str | None = None,
        model_input: str | None = None,
        *,
        use_regex: bool = True,
        tabular_return: bool = False,
        limit: int = 1000,
    ) -> tuple[ModelReference, ...] | pd.DataFrame | None: ...

    def remove_model(
        self,
        model_label: str,
    ) -> ModelReference | None: ...

    def remove_models(
        self,
        label: str | None = None,
        family: str | None = None,
        model_input: str | None = None,
        *,
        use_regex: bool = True,
        suppress_return: bool = False,
        tabular_return: bool = False,
        limit: int = 1000,
    ) -> tuple[ModelReference, ...] | pd.DataFrame | None: ...

    def snapshot(self) -> ModelingSnapshot: ...

    # Worker management APIs
    def add_worker(
        self,
        worker_id: str | None = None,
        kind: Literal['root-local', 'online'] = 'root-local',
        *,
        n_attempt: int | None = None,
        n_cpu_per_attempt: int = 1,
        memory_reserve_pct: float = 20.0,
        ) -> WorkerConfiguration: ...

    def add_workers(
        self,
        worker_id: str | Sequence[str] | None = None,
        worker_label: str | None = None,
        cpu_capacity: int | str | None = None,
        kind: str | None = None,
        device: str | None = None,
        *,
        n_attempt: int | dict[str, int] | None = None,
        n_cpu_per_attempt: int | dict[str, int] = 1,
        memory_reserve_pct: float | dict[str, float] = 20.0,
        use_regex: bool = True,
        suppress_return: bool = False,
        tabular_return: bool = False,
        limit: int = 1000,
        ) -> tuple[WorkerConfiguration, ...] | pd.DataFrame | None: ...

    def list_available_workers(
        self,
        worker_id: str | None = None,
        worker_label: str | None = None,
        cpu_capacity: int | str | None = None,
        kind: str | None = None,
        device: str | None = None,
        *,
        use_regex: bool = True,
        tabular_return: bool = False,
        limit: int = 1000,
    ) -> tuple[WorkerConfiguration, ...] | pd.DataFrame | None: ...

    def list_workers(
        self,
        worker_id: str | None = None,
        worker_label: str | None = None,
        cpu_capacity: int | str | None = None,
        kind: str | None = None,
        device: str | None = None,
        *,
        use_regex: bool = True,
        tabular_return: bool = False,
        limit: int = 1000,
    ) -> tuple[WorkerConfiguration, ...] | pd.DataFrame | None: ...

    def remove_worker(
        self,
        worker_id: str | None = None,
    ) -> WorkerConfiguration | None: ...

    def remove_workers(
        self,
        worker_id: str | None = None,
        worker_label: str | None = None,
        cpu_capacity: int | str | None = None,
        kind: str | None = None,
        device: str | None = None,
        *,
        use_regex: bool = True,
        suppress_return: bool = False,
        tabular_return: bool = False,
        limit: int = 1000,
    ) -> tuple[WorkerConfiguration, ...] | pd.DataFrame | None: ...

    def __copy__(self) -> EvaluationTask: ...

    def clone_configuration(
        self,
        new_work_dir: PathInput,
    ) -> EvaluationTask: ...

    def clone(
        self,
        new_work_dir: PathInput,
    ) -> EvaluationTask: ...
```

Public model-table return layout:

| Column order | Column | dtype |
| --- | --- | --- |
| 1 | `model_id` | str |
| 2 | `model_label` | str |
| 3 | `family` | str |
| 4 | `task_kind` | str |
| 5 | `model_input` | str |

Public worker-table return layout:

| Column order | Column | dtype |
| --- | --- | --- |
| 1 | `worker_id` | str |
| 2 | `worker_label` | str |
| 3 | `kind` | str |
| 4 | `device` | str |
| 5 | `cpu_capacity` | str |
| 6 | `n_attempt` | str |
| 7 | `n_cpu_per_attempt` | str |
| 8 | `memory_reserve_pct` | str |


### 1.3 Public API declarations still deferred

| Public capability | Declaration status |
| --- | --- |
| Evaluation settings and PyTorch reconstruction/training inputs | Exact signatures deferred. |
| Execution, optional preflight, interruption, and recovery | Exact signatures deferred. |
| Worker service startup, connection configuration, runtime inspection, cleanup, and release | Exact signatures deferred. |
| Delivery, retry, retention, compression, and runtime authentication settings | Exact signatures deferred. |
| Additional copy modes and independent-directory copying | Declarations unresolved in the current phase notes. |



## 2 Managed persistence layouts

### 2.1 Root working directory

```text
<work_dir>/
  cocoonet_metadata.csv
  root_data_reference.parquet
  partition_schedules.parquet
  execution_configuration.csv
  execution_state.csv
  models_for_transfer/
    model_<model_id>.<selected_model_extension>
    models_parent_<parent_id>.<archive_extension>
    models_parent_<parent_id>_<tile_id>.<archive_extension>
  attempt_results/
    model_<model_id>/
      root_model_<model_id>_reference.csv
      worker_model_<model_id>_reference.csv
      bundle_manifest.csv
      attempt_metadata.parquet
      validation_result.parquet
      classification_performance.csv | regression_performance.csv
      residual_analysis.parquet
      sample_influence.parquet
      failures.csv
      visualizations/
        roc_curve.parquet
        scatter_plot.parquet
        residual_plot.parquet
        rendered_plots/
      worker_error.log
  logs/
    root_running.log
    root_error.log
```

`root_data_reference.parquet` represents the active dataset.
`partition_schedules.parquet` represents its active split.
Each file is present only while its corresponding configuration is set.


### 2.2 Worker working directory

```text
<worker_work_dir>/
  datasets/
    dataset_<dataset_id>/
      <source_stem>_compressed.parquet | cocoonet_dataset_shard_<zero-padded-one-based-number>.parquet  # Deleted after decompression
      <relative_sample_path>.npy | <relative_sample_path>.npz  # Decompressed dataset
  models/
    parent_<parent_id>/
      model_<model_id>.<selected_model_extension>
  results/
    parent_<parent_id>/
      cocoonet_metadata.csv
      worker_data_reference.parquet
      partition_schedules.parquet
      execution_configuration.csv
      execution_state.csv
      attempt_results/
        model_<model_id>/
          worker_model_<model_id>_reference.csv
          bundle_manifest.csv
          attempt_metadata.parquet
          validation_result.parquet
          classification_performance.csv | regression_performance.csv
          residual_analysis.parquet
          sample_influence.parquet
          failures.csv
          visualizations/
            roc_curve.parquet
            scatter_plot.parquet
            residual_plot.parquet
          logs/
            worker_running.log
            worker_error.log
  sys_logs/
    worker_system_running.log
    worker_system_error.log
```

`sys_logs/worker_system_running.log` records only worker-wide system lifecycle
events (such as starting, finishing, or stopping an attempt), and
`sys_logs/worker_system_error.log` records only worker-wide system errors (such
as worker-wide resource exhaustion). Attempt-scoped modeling and
model-evaluation running and error events are recorded only in
<code>results/parent_&lt;parent_id&gt;/<!--
-->attempt_results/model_&lt;model_id&gt;/logs/worker_running.log</code>
and `worker_error.log`.

Worker default location: `<worker_service_console_work_dir>/cocoonet/`.


### 2.3 Dataset transfer preparation beside source data

```text
<source_dataset_root_dir>/
  <original_source_files>
  dataset_for_transfer/
    dataset_<dataset_id>/
      transfer_manifest.csv
    <source_stem>_compressed.parquet
    cocoonet_dataset_shard_<zero-padded-one-based-number>.parquet
    dataset_<dataset_id>.<archive_extension>
    dataset_<dataset_id>_<tile_id>.<archive_extension>
```


### 2.4 Path and format variants

- Identifier format/ownership contracts:

| Identifier | Creation owner and event | Persisted form and scope |
| --- | --- | --- |
| `DatasetId` | Root assigns it when accepting a dataset configuration. | The first 12 lowercase hexadecimal characters of the SHA-256 of the original file count, sizes, and modification timestamps for file-based configuration tables, or of `original_dataset_sha256` for Python-table inputs. The assigned value is preserved on clone and reload. |
| `SampleId` | Root assigns it according to normalized configuration-table row order. | One-based decimal text without leading zeros, unique within and preserved for its `DatasetId`. |
| `PartitionId` | Root assigns it when realizing a new partition. | Eight random lowercase ASCII letters or digits. Collisions within a `DatasetId` are possible. IDs are preserved when loaded or cloned. Existing schedules with one-based decimal IDs without leading zeros remain supported. |
| `FoldId` | Root assigns it according to realized fold order. | One-based decimal text without leading zeros, unique within and preserved for its `PartitionId`. |
| `ModelId` | Root assigns it when registering a model. | One-based decimal text without leading zeros, unique within the task model registry. |
| `ParentId` | Root creates it when fixing an execution configuration. | 16 random lowercase hexadecimal characters preserved throughout the parent lifecycle. |
| `AttemptId` | Root coordinator assigns it when creating an attempt. | One-based decimal text without leading zeros, allocated monotonically within its `ParentId`, including retries. |
| `WorkerId` | Worker creates it when initializing its persistent identity. | Exactly six lowercase ASCII letters or decimal digits preserved across restarts and reconnections. |

- Persistence identifier format/ownership contracts:

| Entry | Layout variant |
| --- | --- |
| Dataset directory identifier | `dataset_<dataset_id>`, where `<dataset_id>` is the associated `DatasetId`. |
| Worker parent directory identifier | `parent_<parent_id>`, where `<parent_id>` is the associated `ParentId`. |
| Model and archive tile identifiers | One-based decimal text without leading zeros. |
| Trusted PyTorch model extension | `.pt`. |
| Trusted standard scikit-learn model extension | `.joblib`. |
| Trusted scikit-learn-like model extension | One selected extension from `.joblib`, `.pkl`, or `.dill`. |
| Declarative model specification extension | `.json` (`model_<model_id>.json`). |
| Dataset/model archive | An untiled archive or numbered tiled archives with a deferred archive extension. |
| Public model specification and supplied-weight files | Declarative specifications and Parquet model-data artifacts with deferred names and layouts. |
| Result package for online delivery | `.tar.zst` with a deferred temporary package pathname. |
| Conditional bundle members | Task-specific performance CSV with optional influence, visualization, rendered-plot, and error-log artifacts. |
| File staging entry | `<filename>.partial` beside its final file. |
| Bundle staging entry | `model_<model_id>.staging` beside `model_<model_id>/`. |
| Transfer preparation reuse-state artifact | `dataset_for_transfer/dataset_<dataset_id>/transfer_manifest.csv` |


### 2.5 Persisted file structures

#### 2.5.1 Metadata, configuration, execution CSV tables

| File | Physical columns |
| --- | --- |
| `cocoonet_metadata.csv` | `field,value` |
| `execution_configuration.csv` | `field,value`; exact field inventory deferred |
| `root_model_<model_id>_reference.csv` | `field,value`; includes `model_id`, `model_label`, `model_path` |
| `worker_model_<model_id>_reference.csv` | `field,value`; includes `model_id`, `model_label`, `model_path` |
| `execution_state.csv` | `parent_id,worker_id,model_label,model_id,attempt_id,attempt_status` |
| `transfer_manifest.csv` | `dataset_id,original_dataset_sha256,artifact_reference,artifact_size_bytes,artifact_sha256` |

CSV representation: UTF-8 without BOM, comma delimiter, CSV quoting, LF line
endings; undefined fields are empty. Metadata collections occupy hierarchical
`field` keys with explicit counts and zero-based indices. Model paths are
owner-relative logical paths.

Each manifest row describes one prepared transfer file. `artifact_reference` is
relative to `dataset_for_transfer/`. `artifact_sha256` is the SHA-256 of that
file’s bytes. SHA-256 values are stored as 64 lowercase hexadecimal characters.

`cocoonet_metadata.csv` row layout:

```csv
field,value
storage_schema_version,1
node_role,<root|worker>
cocoonet_version,<complete version>
python_major,<nonnegative integer>
python_minor,<nonnegative integer>
python_micro,<nonnegative integer>
python_release_level,<alpha|beta|candidate|final>
```

`execution_state.csv` status values:

```text
not_allocated
allocation_failed
model_synchronizing
model_synchronized
model_synchronizing_failed
running
attempt_finished_without_error
attempt_finished_with_error
attempt_failed
result_synchronizing
result_synchronized
result_synchronization_failed
interrupted
connection_loss
aborted
```

#### 2.5.2 Dataset and partition Parquet tables

`root_data_reference.parquet` and `worker_data_reference.parquet` contain one
row per sample in dataset order.

| Columns in order | Usage and layout |
| --- | --- |
| `sample_id`, `sample_label`, `target`, `group`, `train_mask`, `test_mask`, `source` | Root and worker sample columns |
| `original_sources` | Root-only nullable struct with fields `source`, `size_bytes`, `modified_time`, `sha256`. Null when the sample has no original file source. |
| `inline_features` | Root-only struct for inline Python tables, with fields `x1`, …, `xn` in feature order |

Sample IDs, labels, groups, and source references are text. Targets are text
for classification and numeric for regression. Masks are integers `0` or `1`.

In the root table, `source` is the resolved configuration-table path for
inline file input, the resolved sample file path for file-backed input, or
null for inline Python-table input. In the worker table, source is a relative
path contained within datasets/dataset_<dataset_id>/, naming the synchronized
Parquet file for inline datasets (matched by sample_id) or the synchronized
.npy or .npz file for file-backed datasets. modified_time is UTC ISO 8601
text of datetime preserving the available filesystem precision. `sha256` is
the digest of the file `size_bytes` and `modified_time`. The `inline_features`
struct stores feature values as round-trip decimal text at the configured
precision.

Parquet file metadata stores UTF-8 field names and values. Dataset metadata
fields are `dataset_id`, `storage_schema_version`, `cocoonet_version`,
`last_modified_datetime`, `input_kind`, `task_kind`, `feature_float_precision`,
and `shape`. The `shape` value contains tuple text such as `(3, 224, 224)` or is
empty for `None`.

Root metadata also includes `original_dataset_sha256`, the fingerprint of
the original inputs, including each file’s size, modification timestamp, and
byte digest. For a Python table, canonical table values replace the
configuration-table file entry in the fingerprint.

`partition_schedules.parquet` contains one row per sample in dataset order.

| Column in order | Type and layout |
| --- | --- |
| `sample_id` | Text |
| `train` | Struct of non-null Boolean fields named by fold ID in schedule order |
| `test` | Struct of non-null Boolean fields named by fold ID in schedule order |

The `train` and `test` structs have identical fold fields. True selects the
sample for that fold’s population. False excludes it. Each population is
nonempty.

Partition file metadata fields are
`partition_id`, `storage_schema_version`, `cocoonet_version`,
`last_modified_datetime`, `dataset_id`, `validation_method`, and
`validation_method_params`.

#### 2.5.3 Result Parquet and CSV tables

Each result file contains one data table. Parquet result files store their
metadata as UTF-8 key-value pairs in the file metadata. Result CSV files use the
CSV representation in §2.5.1. Metadata for each result CSV is stored in
`attempt_metadata.parquet` file metadata under keys of the form
`csv/<filename>/<field>`. Common metadata fields include `creation_datetime`,
`parent_id`, `attempt_id`, `model_id`, `model_label`, and `worker_id`, with
applicable dataset, partition, fold, artifact, schema, integrity, and ordered
class-to-column associations.

In the following column layouts, `<class>_*` denotes a column group in the exact
class order recorded in the corresponding file metadata.

| File / task | Data column layout |
| --- | --- |
| `validation_result.parquet` / classification | `sample_id`, `sample_label`, `y_true`, `y_pred`, `<class>_probability` |
| `validation_result.parquet` / regression | `sample_id`, `sample_label`, `fold_id`, `y_true`, `y_pred` |
| `classification_performance.csv` | `class`, `TP`, `TN`, `FP`, `FN`, `precision`, `recall`, `f1_score`, `accuracy`, `AUC` |
| `regression_performance.csv` | `mean_error`, `std_of_error`, `MAE`, `normalized_MAE`, `MSE`, `RMSE`, `normalized_RMSE`, `CV_RMSE`, `RPD`, `R2` |
| `residual_analysis.parquet` / classification | `sample_id`, `sample_label`, `y_true`, `<class>_probability`, `<class>_residual`, `<class>_z_score`, `sum_of_absolute_residual`, `root_sum_of_squared_residual`, `Shannon_entropy_of_absolute_residual`, `Mahalanobis_distance_of_residual` |
| `residual_analysis.parquet` / regression | `sample_id`, `sample_label`, `y_true`, `y_pred`, `residual`, `standardized_residual` |
| `sample_influence.parquet` / classification | `sample_id`, `sample_label`, `prediction_comparison_count`, `<class>_influence`, `sum_of_influence`, `root_sum_of_squared_influence` |
| `sample_influence.parquet` / regression | `sample_id`, `sample_label`, `influence`, `prediction_comparison_count` |
| `bundle_manifest.csv` | Complete bundle inventory; exact data schema deferred. |
| `attempt_metadata.parquet` | Attempt and scientific outcome metadata; exact data schema deferred. |
| `failures.csv` | Failure provenance and applicable value-level failure associations; exact data schema deferred. |

Classification performance row order: class rows in metadata order, then
`micro-average`, then `macro-average`. Aggregate confusion-count cells contain
`NA`. Regression performance contains one data row.

| Scientific value | Parquet value | CSV field |
| --- | --- | --- |
| Finite measure | Numeric value | Decimal text |
| Permitted positive infinity | Floating-point positive infinity | `Inf` |
| Permitted negative infinity | Floating-point negative infinity | `-Inf` |
| Mathematically undefined | Floating-point NaN | `NaN` |
| Computationally unavailable, with failure associations | Null | `NA` |
| Schema-defined non-applicable value | Null | `NA` |

#### 2.5.4 Logs and visualization files

| File family | Stored representation |
| --- | --- |
| Running and error `.log` files | UTF-8 JSON Lines; one structured event per line. |
| `roc_curve.parquet` | Standardized ROC/AUC rendering data; exact payload schema deferred. |
| `scatter_plot.parquet` | Standardized true/predicted-target rendering data; exact payload schema deferred. |
| `residual_plot.parquet` | Standardized prediction/residual rendering data; exact payload schema deferred. |
| `rendered_plots/` | Requested root-rendered files; exact image names/formats deferred. |

#### 2.5.5 Declarative model specification JSON

Each single declarative model specification is stored as one standalone UTF-8
JSON file without BOM (`model_<model_id>.json`) using LF line endings, finite
JSON numbers only (no `NaN` or `Infinity`), and unique object keys.

```json
{
  "schema_version": "<complete cocoonet version>",
  "component": "sklearn.ensemble.RandomForestClassifier",
  "params": {
    "<arg_name>": "<arg_value>"
  }
}
```

| Field | JSON type and layout |
| --- | --- |
| `schema_version` | String containing the complete Cocoonet version (for example `"0.0.1"`). |
| `component` | Nonempty qualified component identifier string for the reconstructed model class. |
| `params` | JSON object mapping each constructor argument name (`<arg_name>`) to its declarative value (`<arg_value>`). |

Scalar parameter values use native JSON `null`, boolean, integer, finite
floating-point number, and string representations. Lists and string-keyed
dictionaries use native JSON arrays and objects. Additional non-JSON Python
parameter values use tagged objects: `{"__tuple__": [...]}` for tuples,
`{"__dict__": [[k, v], ...]}` for dictionaries with non-string keys, and inline
`{"component": "...", "params": {...}}` objects for nested sub-estimators.



## 3 Computational specifications

### 3.1 Mathematical formulas

#### 3.1.1 Classification accuracy

Let `N` be the evaluated sample count and `C` the number of classes. For each
class `c`, confusion counts are one-versus-rest counts:

```text
accuracy_c = (TP_c + TN_c) / (TP_c + TN_c + FP_c + FN_c)
micro_accuracy = number_of_correct_predicted_class_labels / N
macro_accuracy = (1/C) * sum_c accuracy_c
```

These are three distinct accuracy scopes. Undefined results remain `NaN`; macro
aggregation does not skip undefined class values.

#### 3.1.2 Classification probability residuals and z-scores

For evaluated sample `i` and class `c`, let `q_{i,c}` be its predicted
probability and `t_{i,c}` its one-hot true-class indicator. Class order is fixed
and aligned.

```text
r_{i,c} = t_{i,c} - q_{i,c}
mu_c = (1/N) * sum_{i=1}^N r_{i,c}
sigma_c = sqrt((1/N) * sum_{i=1}^N (r_{i,c} - mu_c)^2)
z_{i,c} = (r_{i,c} - mu_c) / sigma_c
```

Z-scores are computed across evaluated samples separately for each class, with
population standard deviation (`ddof=0`). A zero standard deviation produces
`NaN`. Insufficient valid values or a resulting zero standard deviation produce
`NaN`.

#### 3.1.3 Sample-level classification residual summaries

These summaries operate across classes for each sample:

```text
sum_of_absolute_residual_i = sum_{c=1}^C abs(r_{i,c})
root_sum_of_squared_residual_i = sqrt(sum_{c=1}^C r_{i,c}^2)
```

Both propagate `NaN`.

#### 3.1.4 Normalized Shannon entropy of absolute residuals

```text
p_{i,c} = abs(r_{i,c}) / sum_{k=1}^C abs(r_{i,k})
H_norm_i = -(1 / log_b(C)) * sum_{c=1}^C p_{i,c} * log_b(p_{i,c})
```

The zero term has the convention `0 * log_b(0) = 0`.
Consistent logarithm bases produce the same normalized result.
The project-specific all-zero-residual case is explicitly `H_norm_i = 1`.
Any required `NaN` residual produces `NaN` entropy.

#### 3.1.5 Mahalanobis distance of signed probability residuals

Let `r_i` be sample `i`'s signed residual vector over all classes, and let `N`
be the complete evaluated population in the residual report.

```text
r_bar = (1/N) * sum_{j=1}^N r_j
S = (1/(N-1)) * sum_{j=1}^N (r_j - r_bar) * (r_j - r_bar)^T
d_M(r_i) = sqrt((r_i - r_bar)^T * S^+ * (r_i - r_bar))
```

`S` is sample covariance (`ddof=1`), and `S^+` is the Moore–Penrose
pseudoinverse. Singular covariance alone is not a failure. When `N < 2`, all
distances are `NaN`. A sample with any `NaN` residual receives `NaN` distance.
Fewer than two remaining complete vectors produce `NaN` for every distance.
Covariance or pseudoinverse computation failure makes all distances
computationally unavailable, with failure provenance.

#### 3.1.6 Optional generalized Cook-like sample influence

Let `T_f` and `V_f` be the saved training and held-out populations of fold `f`.
For removed training sample `i`, `F_i` contains exactly the folds in which
`i` belongs to `T_f`. Baseline predictions are the stored successful
primary-validation predictions; removal predictions come from a fresh model
fitted on `T_f` without `i`, evaluated on the unchanged `V_f`.

`p` is the actual number of predictors in the input supplied for fitting,
not a model-parameter count. For classification, let `q_{f,j,c}` and
`q_{f,-i,j,c}` be baseline and removal probabilities for held-out sample `j`
and class `c`, with one-hot truth `t_{j,c}`:

```text
MSE_{f,c} = sum_{j in V_f} (t_{j,c} - q_{f,j,c})^2 / |V_f|
D_{f,i,c} = sum_{j in V_f} (q_{f,j,c} - q_{f,-i,j,c})^2 / (p * MSE_{f,c})
```

For single-target regression, with true held-out target `y_j`, baseline
prediction `y_hat_{f,j}`, and removal prediction `y_hat_{f,-i,j}`:

```text
MSE_f = sum_{j in V_f} (y_j - y_hat_{f,j})^2 / |V_f|
D_{f,i} = sum_{j in V_f} (y_hat_{f,j} - y_hat_{f,-i,j})^2 / (p * MSE_f)
```

The baseline MSE is against truth and remains fixed for the fold. Aggregation
is:

```text
M_i = sum_{f in F_i} |V_f|
D_bar_{i,c} = sum_{f in F_i} D_{f,i,c} / M_i
D_bar_i = sum_{f in F_i} D_{f,i} / M_i
```

`M_i` counts every held-out prediction comparison, including zero changes and
repeated comparisons. It is not the fold count or training size minus one;
fold-specific MSE is not replaced by pooled MSE. A sample never used in training
has no influence metric, rather than an observed zero. A held-out sample has no
removal evaluation in that fold.


### 3.2 External dependency methods

| Measure or intermediate | Specified dependency method/expression |
| --- | --- |
| Signed residual matrix | NumPy array subtraction: `R = y_true_proba - y_pred_proba` |
| Per-class residual mean | `numpy.mean(R[:, c])` |
| Per-class population residual standard deviation | `numpy.std(R[:, c], ddof=0)` |
| Per-class residual z-score | `(R[:, c] - numpy.mean(R[:, c])) / numpy.std(R[:, c], ddof=0)` |
| Sum of absolute residuals | `numpy.sum(numpy.abs(R), axis=1)` |
| Root sum of squared residuals | `numpy.sqrt(numpy.sum(R**2, axis=1))` |
| Normalized entropy | `scipy.stats.entropy(numpy.abs(r_i), base=2) / numpy.log2(C)` |
| All-zero entropy override | `1.0` when `numpy.all(r_i == 0)` |
| Mean vector for Mahalanobis distance | `numpy.mean(R, axis=0)` |
| Sample residual covariance | `numpy.cov(R, rowvar=False, ddof=1)` |
| Moore–Penrose pseudoinverse | `numpy.linalg.pinv(covariance)` |
| Centered Mahalanobis distance | `scipy.spatial.distance.mahalanobis(r_i, mean_residual, inverse_covariance)` |

Here `R` has shape `(samples, classes)` and contains signed probability
residuals; `r_i` is one row. These expressions describe its default propagation
path.
