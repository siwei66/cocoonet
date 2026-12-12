"""Tests for reusable evaluation-task configuration."""

import copy
import os
import re
from dataclasses import is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, get_type_hints

import pandas as pd
import pytest

from cocoonet._contracts.data import PartitionConfiguration, PartitionReference
from cocoonet._contracts.execution import (
    ConsolidationState,
    EvaluationReference,
    ModelFamily,
    ModelReference,
    TaskKind,
)
from cocoonet._contracts.identity import (
    DatasetId,
    EvaluationConfigId,
    FoldId,
    ModelId,
    ParentId,
    PartitionId,
    SampleId,
    WorkerId,
)
from cocoonet._contracts.state import ExecutionStatus
from cocoonet._dataset import DatasetConfiguration
from cocoonet._storage.dataset_reference import (
    _load_root_dataset_reference,
    _prepare_root_dataset_registration,
    _publish_root_dataset_reference,
)
from cocoonet._storage.partition_schedule import load_partition_schedule
from cocoonet.configuration import (
    WorkerConfiguration,
    WorkerKind,
)
from cocoonet.evaluation_task import (
    EvaluationTask,
    _RegisteredModel,
)


def test_evaluation_task_declares_exact_owned_fields() -> None:
    """Declare the complete root configuration ownership boundary."""
    assert get_type_hints(EvaluationTask) == {
        "_work_dir": Path,
        "_consolidation_state": ConsolidationState,
        "_parent_id": ParentId | None,
        "_execution_status": ExecutionStatus,
        "_data_partition": PartitionReference | None,
        "_data_split_configuration": PartitionConfiguration | None,
        "_evaluation_config": EvaluationReference | None,
        "_dataset_configuration": DatasetConfiguration | None,
        "_dataset_sources": tuple[Path, ...],
        "_models": list[_RegisteredModel],
        "_available_workers": list[WorkerConfiguration],
        "_workers": list[WorkerConfiguration],
        "_next_model_number": int,
    }


def test_evaluation_task_is_an_ordinary_mutable_class() -> None:
    """Avoid dataclass and slots constraints on the evolving public API."""
    assert not is_dataclass(EvaluationTask)
    assert "__slots__" not in EvaluationTask.__dict__


def test_evaluation_task_constructs_missing_work_dir_with_empty_configuration(
    tmp_path: Path,
) -> None:
    """Prepare a missing root node working directory and empty state."""
    work_dir = tmp_path / "work-dir"

    task = EvaluationTask(work_dir)

    assert task._work_dir == work_dir.resolve()
    assert task._consolidation_state is ConsolidationState.INITIALIZED
    assert task._parent_id is None
    assert task._execution_status is ExecutionStatus.NOT_STARTED
    assert task._data_partition is None
    assert task._evaluation_config is None
    assert task._dataset_configuration is None
    assert task._dataset_sources == ()
    assert task._models == []
    assert task._workers == []
    assert task._next_model_number == 1
    assert {entry.name for entry in work_dir.iterdir()} == {
        "cocoonet_metadata.csv",
        "models_for_transfer",
        "attempt_results",
        "logs",
    }
    assert not (work_dir / "root_data_reference.parquet").exists()
    assert not (work_dir / "partition_schedules.parquet").exists()
    assert not (work_dir / "execution_configuration.csv").exists()
    assert not (work_dir / "execution_state.csv").exists()


def test_evaluation_task_work_directory_arguments_accept_keywords(
    tmp_path: Path,
) -> None:
    """Accept explicit working directories by keyword in public APIs."""
    task = EvaluationTask(work_dir=tmp_path / "first-work-dir")

    task.initialize(work_dir=tmp_path / "second-work-dir")

    assert task.work_dir == (tmp_path / "second-work-dir").resolve()


def test_evaluation_task_constructs_existing_empty_work_dir(
    tmp_path: Path,
) -> None:
    """Prepare an existing empty user-selected directory."""
    work_dir = tmp_path / "work-dir"
    work_dir.mkdir()

    task = EvaluationTask(work_dir)

    assert task._work_dir == work_dir.resolve()
    assert (work_dir / "cocoonet_metadata.csv").is_file()


def test_evaluation_task_rejects_nonempty_work_dir_without_overwrite(
    tmp_path: Path,
) -> None:
    """Reject recovery-like construction and preserve existing contents."""
    work_dir = tmp_path / "work-dir"
    work_dir.mkdir()
    retained = work_dir / "retained.txt"
    retained.write_text("retained", encoding="utf-8")

    with pytest.raises(ValueError, match=r"must be empty when overwrite=False"):
        EvaluationTask(work_dir)

    assert retained.read_text(encoding="utf-8") == "retained"
    assert {entry.name for entry in work_dir.iterdir()} == {"retained.txt"}


def test_evaluation_task_overwrite_prepares_fresh_work_dir(
    tmp_path: Path,
) -> None:
    """Clear an authorized root node working directory before construction."""
    work_dir = tmp_path / "work-dir"
    work_dir.mkdir()
    stale = work_dir / "stale.txt"
    stale.write_text("stale", encoding="utf-8")

    task = EvaluationTask(work_dir, overwrite=True)

    assert task._work_dir == work_dir.resolve()
    assert not stale.exists()
    assert {entry.name for entry in work_dir.iterdir()} == {
        "cocoonet_metadata.csv",
        "models_for_transfer",
        "attempt_results",
        "logs",
    }


def test_evaluation_task_resolves_relative_work_dir_from_console_directory(
    tmp_path: Path,
) -> None:
    """Resolve a relative work directory from the console working directory."""
    previous_directory = Path.cwd()
    os.chdir(tmp_path)
    try:
        task = EvaluationTask(Path("relative-work-dir"))
    finally:
        os.chdir(previous_directory)

    assert task._work_dir == (tmp_path / "relative-work-dir").resolve()


def test_evaluation_task_inspection_properties_return_owned_values(
    tmp_path: Path,
) -> None:
    """Expose the canonical work directory and lifecycle facts without I/O."""
    task = EvaluationTask(tmp_path / "work-dir")
    entries_before = tuple(sorted(entry.name for entry in task._work_dir.iterdir()))

    assert task.work_dir == task._work_dir
    assert task.state is ConsolidationState.INITIALIZED
    assert task.parent_id is None
    assert tuple(sorted(entry.name for entry in task._work_dir.iterdir())) == entries_before


@pytest.mark.parametrize(
    ("name", "replacement"),
    [
        ("work_dir", Path("replacement")),
        ("state", ConsolidationState.CONSOLIDATED),
        ("parent_id", ParentId("replacement")),
    ],
)
def test_evaluation_task_inspection_properties_are_read_only(
    tmp_path: Path,
    name: str,
    replacement: object,
) -> None:
    """Reject assignment through every public inspection property."""
    task = EvaluationTask(tmp_path / "work-dir")

    with pytest.raises(AttributeError):
        task.__setattr__(name, replacement)

    assert task.work_dir == task._work_dir
    assert task.state is ConsolidationState.INITIALIZED
    assert task.parent_id is None


def test_evaluation_task_snapshot_returns_fresh_valid_empty_view(
    tmp_path: Path,
) -> None:
    """Return independent immutable mappings without storage changes."""
    task = EvaluationTask(tmp_path / "work-dir")
    entries_before = tuple(sorted(entry.name for entry in task.work_dir.iterdir()))

    first = task.snapshot()
    second = task.snapshot()

    assert first is not second
    assert first.work_dir == str(task.work_dir)
    assert first.consolidation_state is ConsolidationState.INITIALIZED
    assert first.data_partition is None
    assert first.evaluation_config is None
    assert first.parent_id is None
    assert type(first.models) is MappingProxyType
    assert type(first.worker_ids) is MappingProxyType
    assert first.models is not second.models
    assert first.worker_ids is not second.worker_ids
    assert not first.models
    assert not first.worker_ids
    assert tuple(sorted(entry.name for entry in task.work_dir.iterdir())) == entries_before


def test_evaluation_task_snapshot_preserves_registry_order_and_associations(
    tmp_path: Path,
) -> None:
    """Map labels to immutable identities in registration order."""
    task = EvaluationTask(tmp_path / "work-dir")
    first = _RegisteredModel(
        reference=ModelReference(
            model_id=ModelId("1"),
            model_label="first",
            family=ModelFamily.SKLEARN,
            task_kind=TaskKind.REGRESSION,
        ),
        model_input=object(),
    )
    second = _RegisteredModel(
        reference=ModelReference(
            model_id=ModelId("2"),
            model_label="second",
            family=ModelFamily.PYTORCH,
            task_kind=TaskKind.REGRESSION,
        ),
        model_input=object(),
    )
    worker = WorkerConfiguration(
        worker_id=WorkerId("abc123"),
        worker_label="local",
        kind=WorkerKind.ROOT_LOCAL,
    )
    task._models.extend((first, second))
    task._workers.append(worker)

    snapshot = task.snapshot()

    assert tuple(snapshot.models) == ("first", "second")
    assert snapshot.models["first"] is first.reference
    assert snapshot.models["second"] is second.reference
    assert tuple(snapshot.worker_ids) == (WorkerId("abc123"),)
    assert snapshot.worker_ids[WorkerId("abc123")] == "local"

    models: Any = snapshot.models
    worker_ids: Any = snapshot.worker_ids
    with pytest.raises(TypeError):
        models["replacement"] = first.reference
    with pytest.raises(TypeError):
        worker_ids[WorkerId("xyz789")] = "replacement"


def test_evaluation_task_snapshot_validates_owned_state(
    tmp_path: Path,
) -> None:
    """Reject an invalid relationship among authoritative fields."""
    task = EvaluationTask(tmp_path / "work-dir")
    task._parent_id = ParentId("unexpected-parent")

    with pytest.raises(
        ValueError,
        match=r"Initialized snapshots require parent_id=None",
    ):
        task.snapshot()


def test_evaluation_task_initialize_clears_prospective_configuration(tmp_path: Path) -> None:
    """Reset loaded and lazy task state when preparing a fresh work directory."""
    first_work_dir = tmp_path / "first-work-dir"
    second_work_dir = tmp_path / "second-work-dir"
    source = tmp_path / "dataset-source.csv"
    source_text = "sample_label,target_value,x1\noak,1,0.25\npine,2,0.5\nbirch,3,0.75\n"
    source.write_text(source_text, encoding="utf-8")

    task = EvaluationTask(first_work_dir)
    task.load_dataset(source, "inline", "regression")
    task.split_data("train-test-split", (2, 1))
    task._evaluation_config = EvaluationReference(
        configuration_id=EvaluationConfigId("evaluation-a"),
        task_kind=TaskKind.REGRESSION,
        class_labels=(),
        influence_requested=False,
    )
    task._models.append(
        _RegisteredModel(
            reference=ModelReference(
                model_id=ModelId("1"),
                model_label="baseline",
                family=ModelFamily.SKLEARN,
                task_kind=TaskKind.REGRESSION,
            ),
            model_input=object(),
        )
    )
    worker = WorkerConfiguration(
        worker_label="local",
        worker_id=WorkerId("worker-local"),
        kind=WorkerKind.ROOT_LOCAL,
    )

    task._workers.append(worker)
    task._available_workers = [worker]
    task._next_model_number = 2
    task._consolidation_state = ConsolidationState.CONSOLIDATED
    task._parent_id = ParentId("existing-parent")
    task._execution_status = ExecutionStatus.SETTLED

    dataset_reference = first_work_dir / "root_data_reference.parquet"
    partition_schedule = first_work_dir / "partition_schedules.parquet"
    dataset_bytes = dataset_reference.read_bytes()
    partition_bytes = partition_schedule.read_bytes()

    task.initialize(second_work_dir)

    fresh = EvaluationTask(tmp_path / "fresh-work-dir")
    assert task.work_dir == second_work_dir.resolve()
    assert vars(task) == {**vars(fresh), "_work_dir": task.work_dir}
    assert task.list_dataset() is None
    assert task.list_split() is None
    assert source.read_text(encoding="utf-8") == source_text
    assert dataset_reference.read_bytes() == dataset_bytes
    assert partition_schedule.read_bytes() == partition_bytes
    assert {entry.name for entry in second_work_dir.iterdir()} == {
        "cocoonet_metadata.csv",
        "models_for_transfer",
        "attempt_results",
        "logs",
    }


def test_evaluation_task_initialize_failure_preserves_all_fields(
    tmp_path: Path,
) -> None:
    """Leave task state unchanged when fresh preparation is rejected."""
    task = EvaluationTask(tmp_path / "current-work-dir")
    task._consolidation_state = ConsolidationState.UNCONSOLIDATED
    task._parent_id = ParentId("existing-parent")
    task._execution_status = ExecutionStatus.INTERRUPTED
    task._next_model_number = 4
    before = task.__dict__.copy()

    target = tmp_path / "nonempty-target"
    target.mkdir()
    retained = target / "retained.txt"
    retained.write_text("retained", encoding="utf-8")

    with pytest.raises(ValueError, match=r"must be empty when overwrite=False"):
        task.initialize(target)

    assert task.__dict__ == before
    assert retained.read_text(encoding="utf-8") == "retained"


def test_evaluation_task_initialize_rejects_running_before_filesystem_work(
    tmp_path: Path,
) -> None:
    """Apply the active-execution guard before preparing the target work directory."""
    task = EvaluationTask(tmp_path / "current-work-dir")
    task._execution_status = ExecutionStatus.RUNNING
    target = tmp_path / "unused-target"

    with pytest.raises(
        RuntimeError,
        match=r"Configuration cannot be changed while execution is running",
    ):
        task.initialize(target)

    assert task.work_dir == (tmp_path / "current-work-dir").resolve()
    assert not target.exists()


def test_evaluation_task_rejects_shallow_copy_without_mutation(
    tmp_path: Path,
) -> None:
    """Reject shallow copying without changing task state or storage."""
    task = EvaluationTask(tmp_path / "work-dir")
    fields_before = task.__dict__.copy()
    entries_before = tuple(sorted(task.work_dir.iterdir()))

    with pytest.raises(TypeError) as error:
        copy.copy(task)

    assert str(error.value) == (
        "EvaluationTask does not support shallow copying; use "
        "clone_configuration(new_work_dir) for a new independent execution "
        "using cloned configuration or clone(new_work_dir) for a new "
        "independent execution using cloned configuration and persisted files"
    )
    assert task.__dict__ == fields_before
    assert tuple(sorted(task.work_dir.iterdir())) == entries_before


def test_clone_configuration_reuses_configuration_in_fresh_storage(
    tmp_path: Path,
) -> None:
    """Clone prospective configuration without persisted execution progress."""
    dataset_root = tmp_path / "dataset"
    dataset_root.mkdir()
    source = dataset_root / "dataset-source.csv"
    source.write_text("sample_label,y\nsample,1\n", encoding="utf-8")
    dataset_transfer = dataset_root / "dataset_for_transfer"
    dataset_transfer.mkdir()
    dataset_transfer_file = dataset_transfer / "dataset-a.parquet"
    dataset_transfer_file.write_bytes(b"generated dataset")

    original_model = tmp_path / "original-model.pkl"
    original_model.write_bytes(b"original model")

    task = EvaluationTask(tmp_path / "source-work-dir")
    transferred_model = task.work_dir / "models_for_transfer" / "model.pkl"
    transferred_model.write_bytes(b"generated model")
    (task.work_dir / "execution_state.csv").write_text(
        "execution progress",
        encoding="utf-8",
    )
    (task.work_dir / "attempt_results" / "result.txt").write_text(
        "result",
        encoding="utf-8",
    )
    (task.work_dir / "logs" / "root_running.log").write_text(
        "log",
        encoding="utf-8",
    )
    partition = PartitionReference(
        partition_id=PartitionId("partition-a"),
        dataset_id=DatasetId("dataset-a"),
    )
    evaluation = EvaluationReference(
        configuration_id=EvaluationConfigId("evaluation-a"),
        task_kind=TaskKind.REGRESSION,
        class_labels=(),
        influence_requested=False,
    )
    registered = _RegisteredModel(
        reference=ModelReference(
            model_id=ModelId("1"),
            model_label="baseline",
            family=ModelFamily.SKLEARN,
            task_kind=TaskKind.REGRESSION,
        ),
        model_input=original_model,
    )
    worker = WorkerConfiguration(
        worker_id=WorkerId("abc123"),
        worker_label="local",
        kind=WorkerKind.ROOT_LOCAL,
    )

    task._data_partition = partition
    task._evaluation_config = evaluation
    task._dataset_sources = (source,)
    task._models.append(registered)
    task._workers.append(worker)
    task._available_workers = [worker]
    task._next_model_number = 2
    task._consolidation_state = ConsolidationState.CONSOLIDATED
    task._parent_id = ParentId("parent-a")
    task._execution_status = ExecutionStatus.RUNNING

    cloned = task.clone_configuration(tmp_path / "cloned-work-dir")

    assert cloned is not task
    assert cloned.work_dir == (tmp_path / "cloned-work-dir").resolve()
    assert cloned.state is ConsolidationState.INITIALIZED
    assert cloned.parent_id is None
    assert cloned._execution_status is ExecutionStatus.NOT_STARTED
    assert cloned._data_partition is partition
    assert cloned._evaluation_config is evaluation
    assert cloned._dataset_sources == (source,)
    assert cloned._models == [registered]
    assert cloned._models is not task._models
    assert cloned._workers == [worker]
    assert cloned._workers is not task._workers
    assert cloned._next_model_number == 2
    cloned_model_input = cloned._models[0].model_input
    assert cloned_model_input == original_model
    assert original_model.read_bytes() == b"original model"
    assert not any((cloned.work_dir / "models_for_transfer").iterdir())
    assert cloned.list_available_workers(tabular_return=False) is None
    assert not (cloned.work_dir / "execution_state.csv").exists()
    assert not (cloned.work_dir / "attempt_results" / "result.txt").exists()
    assert not (cloned.work_dir / "logs" / "root_running.log").exists()
    assert {entry.name for entry in cloned.work_dir.iterdir()} == {
        "cocoonet_metadata.csv",
        "models_for_transfer",
        "attempt_results",
        "logs",
    }
    assert list(tmp_path.rglob("dataset_for_transfer")) == [dataset_transfer]
    assert dataset_transfer_file.read_bytes() == b"generated dataset"

    cloned._models.clear()
    cloned._workers.clear()
    assert task._models == [registered]
    assert task._workers == [worker]
    assert task._execution_status is ExecutionStatus.RUNNING
    assert transferred_model.read_bytes() == b"generated model"


def test_clone_configuration_failure_preserves_source_and_destination(
    tmp_path: Path,
) -> None:
    """Preserve both tasks when fresh destination preparation is rejected."""
    task = EvaluationTask(tmp_path / "source-work-dir")
    source_fields = task.__dict__.copy()

    destination = tmp_path / "nonempty-destination"
    destination.mkdir()
    retained = destination / "retained.txt"
    retained.write_text("retained", encoding="utf-8")

    with pytest.raises(ValueError, match=r"Clone destination must be empty"):
        task.clone_configuration(destination)

    assert task.__dict__ == source_fields
    assert retained.read_text(encoding="utf-8") == "retained"
    assert {entry.name for entry in destination.iterdir()} == {"retained.txt"}


def test_clone_copies_inactive_progress_and_rebases_managed_model_paths(
    tmp_path: Path,
) -> None:
    """Copy persisted progress and rebase only root-managed model paths."""
    dataset_source = tmp_path / "dataset-source.csv"
    dataset_source.write_text("sample_label,y\nsample,1\n", encoding="utf-8")
    external_model = tmp_path / "external-model.pkl"
    external_model.write_bytes(b"external")

    task = EvaluationTask(tmp_path / "source-work-dir")
    managed_model = task.work_dir / "models_for_transfer" / "managed.pkl"
    managed_model.write_bytes(b"managed")
    execution_state = task.work_dir / "execution_state.csv"
    execution_state.write_bytes(b"execution-progress")
    partial_log = task.work_dir / "logs" / "root_running.log.partial"
    partial_log.write_bytes(b"partial-log")
    attempt_directory = task.work_dir / "attempt_results" / "attempt-1"
    attempt_directory.mkdir()
    (attempt_directory / "result.bin").write_bytes(b"result")

    managed_registration = _RegisteredModel(
        reference=ModelReference(
            model_id=ModelId("1"),
            model_label="managed",
            family=ModelFamily.SKLEARN,
            task_kind=TaskKind.REGRESSION,
        ),
        model_input=managed_model,
    )
    external_registration = _RegisteredModel(
        reference=ModelReference(
            model_id=ModelId("2"),
            model_label="external",
            family=ModelFamily.SKLEARN,
            task_kind=TaskKind.REGRESSION,
        ),
        model_input=external_model,
    )
    worker = WorkerConfiguration(
        worker_id=WorkerId("abc123"),
        worker_label="local",
        kind=WorkerKind.ROOT_LOCAL,
    )
    task._dataset_sources = (dataset_source,)
    task._models.extend((managed_registration, external_registration))
    task._workers.append(worker)
    task._available_workers = [worker]
    task._next_model_number = 3
    task._consolidation_state = ConsolidationState.CONSOLIDATED
    task._parent_id = ParentId("parent-a")
    task._execution_status = ExecutionStatus.SETTLED

    source_files = {
        path.relative_to(task.work_dir): path.read_bytes() for path in task.work_dir.rglob("*") if path.is_file()
    }
    destination = tmp_path / "cloned-work-dir"
    destination.mkdir()

    cloned = task.clone(destination)

    cloned_files = {
        path.relative_to(cloned.work_dir): path.read_bytes() for path in cloned.work_dir.rglob("*") if path.is_file()
    }
    assert cloned_files == source_files
    assert cloned.work_dir == destination.resolve()
    assert cloned.state is ConsolidationState.CONSOLIDATED
    assert cloned.parent_id == ParentId("parent-a")
    assert cloned._execution_status is ExecutionStatus.SETTLED
    assert cloned._dataset_sources == (dataset_source,)
    assert cloned._models is not task._models
    assert cloned._workers is not task._workers
    assert cloned._workers == [worker]
    assert cloned._next_model_number == 3
    assert cloned._models[0].model_input == (cloned.work_dir / "models_for_transfer" / "managed.pkl")
    assert cloned._models[1].model_input == external_model
    assert cloned.list_available_workers(tabular_return=False) is None

    cloned._models.clear()
    cloned._workers.clear()
    assert task._models == [managed_registration, external_registration]
    assert task._workers == [worker]


def test_clone_rejects_running_before_destination_mutation(
    tmp_path: Path,
) -> None:
    """Reject cloning while persisted execution state can still change."""
    task = EvaluationTask(tmp_path / "source-work-dir")
    task._execution_status = ExecutionStatus.RUNNING
    destination = tmp_path / "unused-destination"

    with pytest.raises(
        RuntimeError,
        match=r"cannot be cloned while execution is running",
    ):
        task.clone(destination)

    assert not destination.exists()


@pytest.mark.parametrize("with_progress", [False, True])
def test_clone_retains_active_dataset_configuration(tmp_path: Path, with_progress: bool) -> None:
    """Retain the accepted dataset and its Parquet reference in both clone modes."""
    task = EvaluationTask(tmp_path / "source-work-dir")
    table = pd.DataFrame({"sample_label": ["oak"], "target_value": [1.5], "x1": [0.25]})
    configuration, sources, metadata, fingerprint = _prepare_root_dataset_registration(
        table,
        work_dir=task.work_dir,
        input_kind="inline",
        task_kind="regression",
        shape=(1,),
        floating_precision="float32",
    )
    dataset_reference = task.work_dir / "root_data_reference.parquet"
    _publish_root_dataset_reference(
        dataset_reference,
        configuration,
        sources=sources,
        source_metadata=metadata,
        original_dataset_sha256=fingerprint,
    )
    task._dataset_configuration = configuration

    destination = tmp_path / "clone"
    destination.mkdir()
    cloned = task.clone(destination) if with_progress else task.clone_configuration(destination)

    assert cloned._dataset_configuration is configuration
    assert (cloned.work_dir / dataset_reference.name).read_bytes() == dataset_reference.read_bytes()
    cloned._dataset_configuration = None
    assert task._dataset_configuration is configuration


def test_load_dataset_registers_csv_source_and_preserves_existing_dataset_by_default(tmp_path: Path) -> None:
    """Publish a dataset and reject a second load unless replacement is enabled."""
    source = tmp_path / "source.csv"
    source.write_text("sample_label,target_value,x1\noak,1.5,0.25\n", encoding="utf-8")
    task = EvaluationTask(tmp_path / "managed")
    dataset_reference = task.work_dir / "root_data_reference.parquet"

    assert task.load_dataset(source, "inline", "regression") is None
    original = task._dataset_configuration
    assert original is not None
    assert original.configuration_source == source.resolve()
    assert task._dataset_sources == (source.resolve(),)
    assert _load_root_dataset_reference(dataset_reference).dataset_id == original.dataset_id
    original_bytes = dataset_reference.read_bytes()
    replacement = pd.DataFrame({"sample_label": ["pine"], "target_value": [2.5], "x1": [0.5]})

    with pytest.raises(ValueError, match="An active dataset already exists"):
        task.load_dataset(replacement, "inline", "regression")

    assert task._dataset_configuration is original
    assert dataset_reference.read_bytes() == original_bytes


def test_load_dataset_replacement_updates_state_only_after_publication(tmp_path: Path) -> None:
    """Keep the original dataset and split reference until replacement succeeds."""
    task = EvaluationTask(tmp_path / "managed")
    table = pd.DataFrame({"sample_label": ["oak"], "target_value": [1.5], "x1": [0.25]})
    original = task.load_dataset(table, "inline", "regression", suppress_return=False)
    assert original is not None
    split = PartitionReference(partition_id=PartitionId("1"), dataset_id=original.dataset_id)
    task._data_partition = split
    task._consolidation_state = ConsolidationState.CONSOLIDATED
    dataset_reference = task.work_dir / "root_data_reference.parquet"
    original_bytes = dataset_reference.read_bytes()
    staging = dataset_reference.with_suffix(".parquet.partial")
    staging.write_bytes(b"occupied")
    replacement = table.assign(x1=[0.5])

    with pytest.raises(FileExistsError):
        task.load_dataset(replacement, "inline", "regression", replace=True)

    assert task._dataset_configuration is original
    assert task._data_partition is split
    assert task.state is ConsolidationState.CONSOLIDATED
    assert dataset_reference.read_bytes() == original_bytes
    assert staging.read_bytes() == b"occupied"

    staging.unlink()
    accepted = task.load_dataset(replacement, "inline", "regression", replace=True, suppress_return=False)

    assert accepted is not None
    assert accepted.dataset_id != original.dataset_id
    assert task._dataset_configuration is accepted
    assert task._data_partition is None
    assert task.state is ConsolidationState.UNCONSOLIDATED
    assert _load_root_dataset_reference(dataset_reference).dataset_id == accepted.dataset_id


def test_load_dataset_rejects_running_execution(tmp_path: Path) -> None:
    """Reject dataset publication while execution is running."""
    task = EvaluationTask(tmp_path / "managed")
    task._execution_status = ExecutionStatus.RUNNING
    table = pd.DataFrame({"sample_label": ["oak"], "target_value": [1.5], "x1": [0.25]})

    with pytest.raises(RuntimeError, match="Configuration cannot be changed while execution is running"):
        task.load_dataset(table, "inline", "regression")

    assert task._dataset_configuration is None
    assert not (task.work_dir / "root_data_reference.parquet").exists()


def test_split_data_persists_schedule_and_replaces_active_partition(tmp_path: Path) -> None:
    """Save both Parquet copies and assign a new ID only on explicit replacement."""
    task = EvaluationTask(tmp_path / "managed")
    table = pd.DataFrame(
        {
            "sample_label": ["oak", "pine", "birch", "fir"],
            "target_value": [1.0, 2.0, 3.0, 4.0],
            "x1": [0.25, 0.5, 0.75, 1.0],
        }
    )
    dataset = task.load_dataset(table, "inline", "regression", suppress_return=False)
    assert dataset is not None
    managed = task.work_dir / "partition_schedules.parquet"
    backup = tmp_path / "backup.parquet"

    with pytest.raises(ValueError, match="random_state must be nonnegative"):
        task.split_data("k-fold", 2, random_state_order=-1, save_as=backup)
    assert not managed.exists()
    assert not backup.exists()

    first = task.split_data("k-fold", 2, random_state_order=0, save_as=backup)

    assert first is not None
    assert first.configuration.shuffle is True
    assert first.configuration.random_state == 0
    assert first.sample_id_map == tuple(record.sample_id for record in dataset.records)
    assert first.reference.dataset_id == dataset.dataset_id
    assert re.fullmatch(r"[a-z0-9]{8}", first.reference.partition_id) is not None
    assert task._data_partition == first.reference
    assert load_partition_schedule(managed, dataset_id=dataset.dataset_id, samples=dataset.records) == first
    assert load_partition_schedule(backup, dataset_id=dataset.dataset_id, samples=dataset.records) == first

    with pytest.raises(ValueError, match="An active partition already exists"):
        task.split_data("train-test-split", (3, 1))

    assert load_partition_schedule(managed, dataset_id=dataset.dataset_id, samples=dataset.records) == first
    assert task.split_data("train-test-split", (3, 1), replace=True, suppress_return=True) is None

    second = load_partition_schedule(managed, dataset_id=dataset.dataset_id, samples=dataset.records)
    assert second.configuration.shuffle is True
    seed = second.configuration.random_state
    assert seed is not None
    assert 0 <= seed < 2**32
    assert second.reference.dataset_id == dataset.dataset_id
    assert re.fullmatch(r"[a-z0-9]{8}", second.reference.partition_id) is not None
    assert second.reference.partition_id != first.reference.partition_id
    assert task._data_partition == second.reference
    assert second.training_sample_mask[:, 0].sum() == 3
    assert second.testing_sample_mask[:, 0].sum() == 1
    assert load_partition_schedule(backup, dataset_id=dataset.dataset_id, samples=dataset.records) == first


def test_split_data_reconstructs_seeded_fold_memberships(tmp_path: Path) -> None:
    """Recreate fold memberships with a split seed and recover them from Parquet."""
    task = EvaluationTask(tmp_path / "managed")
    table = pd.DataFrame(
        {
            "sample_label": [str(number) for number in range(1, 9)],
            "target_value": range(1, 9),
            "x1": range(1, 9),
        }
    )
    task.load_dataset(table, "inline", "regression")
    backup = tmp_path / "split.parquet"

    with pytest.raises(ValueError, match="random_state_split must be nonnegative"):
        task.split_data("train-test-split", (6, 2), random_state_split=-1)

    first = task.split_data("train-test-split", (6, 2), random_state_split=7, random_state_order=0, save_as=backup)
    repeated = task.split_data("train-test-split", (6, 2), random_state_split=7, random_state_order=11, replace=True)
    changed = task.split_data("train-test-split", (6, 2), random_state_split=19, random_state_order=11, replace=True)

    assert first is not None
    assert repeated is not None
    assert changed is not None
    assert first.sample_id_map == repeated.sample_id_map == changed.sample_id_map
    assert (first.training_sample_mask == repeated.training_sample_mask).all()
    assert (first.testing_sample_mask == repeated.testing_sample_mask).all()
    assert not (first.testing_sample_mask == changed.testing_sample_mask).all()

    reconstructed = task.load_split(backup, replace=True, suppress_return=False)
    assert reconstructed == first


def test_split_data_reconstructs_seeded_training_sample_order(tmp_path: Path) -> None:
    """Recover the same training order from a saved seed and unchanged memberships."""
    task = EvaluationTask(tmp_path / "managed")
    table = pd.DataFrame(
        {
            "sample_label": [str(number) for number in range(1, 9)],
            "target_value": range(1, 9),
            "x1": range(1, 9),
        }
    )
    task.load_dataset(table, "inline", "regression")
    backup = tmp_path / "split.parquet"
    fold_id = FoldId("1")

    first = task.split_data("train-test-split", (6, 2), random_state_split=7, random_state_order=7, save_as=backup)
    assert first is not None
    order = task.get_sample_order(fold_id)
    assert order == tuple(map(SampleId, ("7", "1", "8", "5", "3", "4")))

    changed = task.split_data("train-test-split", (6, 2), random_state_split=7, random_state_order=11, replace=True)
    assert changed is not None
    assert (first.training_sample_mask == changed.training_sample_mask).all()
    assert task.get_sample_order(fold_id) == tuple(map(SampleId, ("4", "1", "3", "8", "7", "5")))

    task.remove_split()
    task.load_split(backup)
    assert task.get_sample_order(fold_id) == order


def test_get_sample_order_uses_the_requested_training_fold(tmp_path: Path) -> None:
    """Select the requested training mask and reject an unknown fold."""
    task = EvaluationTask(tmp_path / "managed")
    table = pd.DataFrame(
        {
            "sample_label": [str(number) for number in range(1, 7)],
            "target_value": range(1, 7),
            "x1": range(1, 7),
        }
    )
    task.load_dataset(table, "inline", "regression")
    task.split_data("k-fold", 2, random_state_split=0, random_state_order=7)

    assert task.get_sample_order(FoldId("1")) == (SampleId("6"), SampleId("1"), SampleId("4"))
    assert task.get_sample_order(FoldId("2")) == (SampleId("5"), SampleId("2"), SampleId("3"))

    with pytest.raises(ValueError, match="Unknown fold ID '3'"):
        task.get_sample_order(FoldId("3"))


def test_split_data_preserves_active_partition_if_backup_is_occupied(tmp_path: Path) -> None:
    """Preserve the current schedule when its replacement backup cannot be written."""
    task = EvaluationTask(tmp_path / "managed")
    table = pd.DataFrame(
        {
            "sample_label": ["oak", "pine", "birch", "fir"],
            "target_value": [1.0, 2.0, 3.0, 4.0],
            "x1": [0.25, 0.5, 0.75, 1.0],
        }
    )
    task.load_dataset(table, "inline", "regression")
    first = task.split_data("k-fold", 2)
    assert first is not None
    managed = task.work_dir / "partition_schedules.parquet"
    original_bytes = managed.read_bytes()
    backup = tmp_path / "occupied.parquet"
    backup.write_bytes(b"existing backup")

    with pytest.raises(ValueError, match="Partition schedule already exists"):
        task.split_data("train-test-split", (3, 1), replace=True, save_as=backup)

    assert task._data_partition == first.reference
    assert task.data_split_config is first.configuration
    assert managed.read_bytes() == original_bytes
    assert backup.read_bytes() == b"existing backup"


@pytest.mark.parametrize("operation", ["split_data", "load_split"])
@pytest.mark.parametrize("replace", [False, True])
def test_split_writes_reject_dangling_managed_symlink(tmp_path: Path, operation: str, replace: bool) -> None:
    """Reject the managed path before inspecting a source or writing a backup."""
    task = EvaluationTask(tmp_path / "managed")
    table = pd.DataFrame({"sample_label": ["oak", "pine", "birch"], "target_value": [1, 2, 3], "x1": [1, 2, 3]})
    task.load_dataset(table, "inline", "regression")
    managed = task.work_dir / "partition_schedules.parquet"
    target = tmp_path / "missing-target.parquet"
    backup = tmp_path / "backup.parquet"
    try:
        managed.symlink_to(target)
    except OSError as error:
        pytest.skip(f"file symlinks are unavailable: {error}")

    with pytest.raises(ValueError, match="Active partition schedule must not be a symlink"):
        if operation == "split_data":
            task.split_data("train-test-split", (2, 1), save_as=backup, replace=replace)
        else:
            task.load_split(tmp_path / "missing-source.parquet", replace=replace)

    assert managed.is_symlink()
    assert not target.exists()
    assert not backup.exists()
    assert task.list_split() is None


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("inside", "working directory"),
        ("suffix", "must use the '.parquet' suffix"),
        ("occupied", "Partition schedule already exists"),
        ("symlink", "Partition backup must not be a symlink"),
    ],
)
def test_split_data_checks_backup_before_realization(tmp_path: Path, case: str, message: str) -> None:
    """Report an invalid backup before evaluating an impossible split."""
    task = EvaluationTask(tmp_path / "managed")
    table = pd.DataFrame({"sample_label": ["oak", "pine", "birch"], "target_value": [1, 2, 3], "x1": [1, 2, 3]})
    task.load_dataset(table, "inline", "regression")
    backup = tmp_path / "backup.parquet"
    if case == "inside":
        backup = task.work_dir / backup.name
    elif case == "suffix":
        backup = backup.with_suffix(".csv")
    elif case == "occupied":
        backup.write_bytes(b"existing backup")
    else:
        try:
            backup.symlink_to(tmp_path / "missing-target.parquet")
        except OSError as error:
            pytest.skip(f"file symlinks are unavailable: {error}")

    with pytest.raises(ValueError, match=message):
        task.split_data("k-fold", 5, save_as=backup)

    assert task.list_split() is None
    assert not (task.work_dir / "partition_schedules.parquet").exists()


def test_split_data_requires_an_active_dataset(tmp_path: Path) -> None:
    """Reject split creation before a dataset is registered."""
    task = EvaluationTask(tmp_path / "managed")

    with pytest.raises(ValueError, match="An active dataset is required"):
        task.split_data("k-fold", 2)

    assert not (task.work_dir / "partition_schedules.parquet").exists()


def test_load_split_preserves_saved_schedule_and_requires_explicit_replacement(tmp_path: Path) -> None:
    """Import the saved memberships and preserve the backup through replacement."""
    table = pd.DataFrame(
        {
            "sample_label": ["oak", "pine", "birch", "fir"],
            "target_value": [1.0, 2.0, 3.0, 4.0],
            "x1": [0.25, 0.5, 0.75, 1.0],
        }
    )
    source_task = EvaluationTask(tmp_path / "source")
    source_task.load_dataset(table, "inline", "regression")
    backup = tmp_path / "backup.parquet"
    saved = source_task.split_data("leave-one-out", random_state_order=None, save_as=backup)
    assert saved is not None
    assert saved.configuration.shuffle is True
    assert saved.configuration.random_state is not None
    original_backup = backup.read_bytes()

    task = EvaluationTask(tmp_path / "target")
    dataset = task.load_dataset(table, "inline", "regression", suppress_return=False)
    assert dataset is not None
    managed = task.work_dir / "partition_schedules.parquet"

    assert task.load_split(backup) is None
    assert task._data_partition == saved.reference
    assert load_partition_schedule(managed, dataset_id=dataset.dataset_id, samples=dataset.records) == saved

    current = task.split_data("train-test-split", (3, 1), replace=True)
    assert current is not None

    with pytest.raises(ValueError, match="An active partition already exists"):
        task.load_split(backup)

    assert task._data_partition == current.reference
    assert load_partition_schedule(managed, dataset_id=dataset.dataset_id, samples=dataset.records) == current
    assert task.load_split(str(backup), replace=True, suppress_return=False) == saved
    assert task._data_partition == saved.reference
    assert load_partition_schedule(managed, dataset_id=dataset.dataset_id, samples=dataset.records) == saved
    assert backup.read_bytes() == original_backup


def test_load_split_rejects_another_dataset_without_changing_active_split(tmp_path: Path) -> None:
    """Keep the active partition when the saved schedule belongs to another dataset."""
    table = pd.DataFrame(
        {
            "sample_label": ["oak", "pine", "birch", "fir"],
            "target_value": [1.0, 2.0, 3.0, 4.0],
            "x1": [0.25, 0.5, 0.75, 1.0],
        }
    )
    source_task = EvaluationTask(tmp_path / "source")
    source_task.load_dataset(table, "inline", "regression")
    backup = tmp_path / "foreign.parquet"
    source_task.split_data("k-fold", 2, save_as=backup)

    task = EvaluationTask(tmp_path / "target")
    task.load_dataset(table.assign(x1=[2.0, 3.0, 4.0, 5.0]), "inline", "regression")
    current = task.split_data("train-test-split", (3, 1))
    assert current is not None
    managed = task.work_dir / "partition_schedules.parquet"
    original_bytes = managed.read_bytes()

    with pytest.raises(ValueError, match="dataset_id does not match the active dataset"):
        task.load_split(backup, replace=True)

    assert task._data_partition == current.reference
    assert managed.read_bytes() == original_bytes


def test_list_split_returns_the_saved_partition(tmp_path: Path) -> None:
    """Return no split before registration and preserve the saved schedule on inspection."""
    task = EvaluationTask(tmp_path / "managed")
    assert task.list_split() is None

    table = pd.DataFrame(
        {
            "sample_label": ["oak", "pine", "birch"],
            "target_value": [1.0, 2.0, 3.0],
            "x1": [0.25, 0.5, 0.75],
        }
    )
    task.load_dataset(table, "inline", "regression")
    assert task.list_split() is None

    schedule = task.split_data("train-test-split", (2, 1))
    assert schedule is not None
    managed = task.work_dir / "partition_schedules.parquet"
    original_bytes = managed.read_bytes()

    assert task.list_split() == schedule
    assert managed.read_bytes() == original_bytes
    assert task._data_partition == schedule.reference


def test_list_split_rejects_a_different_managed_partition_reference(tmp_path: Path) -> None:
    """Reject an older schedule that belongs to the same dataset."""
    task = EvaluationTask(tmp_path / "managed")
    table = pd.DataFrame(
        {
            "sample_label": ["oak", "pine", "birch"],
            "target_value": [1.0, 2.0, 3.0],
            "x1": [0.25, 0.5, 0.75],
        }
    )
    task.load_dataset(table, "inline", "regression")
    backup = tmp_path / "older.parquet"
    task.split_data("train-test-split", (2, 1), save_as=backup)
    active = task.split_data("train-test-split", (2, 1), replace=True)
    assert active is not None

    managed = task.work_dir / "partition_schedules.parquet"
    older_bytes = backup.read_bytes()
    managed.write_bytes(older_bytes)

    with pytest.raises(ValueError, match="does not match the active partition reference"):
        task.list_split()

    assert task._data_partition == active.reference
    assert managed.read_bytes() == older_bytes


def test_remove_split_preserves_dataset_and_external_backup(tmp_path: Path) -> None:
    """Remove only the managed split and allow repeated removal."""
    task = EvaluationTask(tmp_path / "managed")
    table = pd.DataFrame(
        {
            "sample_label": ["oak", "pine", "birch"],
            "target_value": [1.0, 2.0, 3.0],
            "x1": [0.25, 0.5, 0.75],
        }
    )
    dataset = task.load_dataset(table, "inline", "regression", suppress_return=False)
    assert dataset is not None
    dataset_reference = task.work_dir / "root_data_reference.parquet"
    original_dataset = dataset_reference.read_bytes()
    backup = tmp_path / "backup.parquet"
    first = task.split_data("train-test-split", (2, 1), save_as=backup)
    assert first is not None
    original_backup = backup.read_bytes()
    task._consolidation_state = ConsolidationState.CONSOLIDATED

    task.remove_split()

    assert task.list_split() is None
    assert task._data_partition is None
    assert not (task.work_dir / "partition_schedules.parquet").exists()
    assert task._dataset_configuration is dataset
    assert dataset_reference.read_bytes() == original_dataset
    assert backup.read_bytes() == original_backup
    assert task.state is ConsolidationState.UNCONSOLIDATED

    task._consolidation_state = ConsolidationState.CONSOLIDATED
    task.remove_split()
    assert task.state is ConsolidationState.CONSOLIDATED

    second = task.split_data("train-test-split", (2, 1))
    assert second is not None
    assert second.reference.dataset_id == first.reference.dataset_id == dataset.dataset_id
    assert re.fullmatch(r"[a-z0-9]{8}", second.reference.partition_id) is not None
    assert second.reference.partition_id != first.reference.partition_id


def test_remove_split_rejects_running_execution(tmp_path: Path) -> None:
    """Preserve the active split and its file while execution is running."""
    task = EvaluationTask(tmp_path / "managed")
    table = pd.DataFrame(
        {
            "sample_label": ["oak", "pine", "birch"],
            "target_value": [1.0, 2.0, 3.0],
            "x1": [0.25, 0.5, 0.75],
        }
    )
    task.load_dataset(table, "inline", "regression")
    schedule = task.split_data("train-test-split", (2, 1))
    assert schedule is not None
    managed = task.work_dir / "partition_schedules.parquet"
    original_bytes = managed.read_bytes()
    task._execution_status = ExecutionStatus.RUNNING

    with pytest.raises(RuntimeError, match="Configuration cannot be changed while execution is running"):
        task.remove_split()

    assert task._data_partition == schedule.reference
    assert managed.read_bytes() == original_bytes


def test_list_dataset_returns_ordered_records_and_detached_table(tmp_path: Path) -> None:
    """Limit tabular output while preserving all registered records."""
    task = EvaluationTask(tmp_path / "managed")
    table = pd.DataFrame(
        {
            "sample_label": ["pine", "oak"],
            "target_value": [2.5, 1.5],
            "x1": [0.5, 0.25],
        },
        index=[12, 4],
    )
    dataset = task.load_dataset(table, "inline", "regression", suppress_return=False)
    assert dataset is not None

    assert task.list_dataset(limit=1) == dataset.records

    with pytest.warns(UserWarning, match="Dataset listing truncated to 1 of 2 samples"):
        result = task.list_dataset(tabular_return=True, limit=1)

    assert isinstance(result, pd.DataFrame)
    assert tuple(result.columns) == (
        "sample_id",
        "sample_label",
        "group",
        "train_mask",
        "test_mask",
        "target",
        "sources",
    )
    assert result.to_dict(orient="records") == [
        {
            "sample_id": "1",
            "sample_label": "pine",
            "group": "pine",
            "train_mask": 1,
            "test_mask": 1,
            "target": 2.5,
            "sources": dataset.records[0].sources,
        }
    ]
    result.at[0, "sample_label"] = "changed"
    assert dataset.records[0].sample_label == "pine"


def test_list_dataset_handles_empty_task_and_validates_limit(tmp_path: Path) -> None:
    """Return no result for a fresh task and reject a nonpositive limit."""
    task = EvaluationTask(tmp_path / "managed")

    assert task.list_dataset() is None
    assert task.list_dataset(tabular_return=True) is None
    with pytest.raises(ValueError, match="limit must be positive"):
        task.list_dataset(limit=0)


def test_dataset_id_tracks_the_active_configuration(tmp_path: Path) -> None:
    """Expose the ID from registration through dataset replacement."""
    task = EvaluationTask(tmp_path / "managed")
    assert task.dataset_id is None

    table = pd.DataFrame({"sample_label": ["oak"], "target_value": [1.5], "x1": [0.25]})
    original = task.load_dataset(table, "inline", "regression", suppress_return=False)
    assert original is not None
    assert task.dataset_id == original.dataset_id

    replacement = task.load_dataset(table.assign(x1=[0.5]), "inline", "regression", replace=True, suppress_return=False)
    assert replacement is not None
    assert replacement.dataset_id != original.dataset_id
    assert task.dataset_id == replacement.dataset_id


def test_dataset_source_tracks_the_active_configuration_table(tmp_path: Path) -> None:
    """Expose the resolved CSV path and clear it after in-memory replacement."""
    task = EvaluationTask(tmp_path / "managed")
    assert task.dataset_source is None

    source = tmp_path / "dataset.csv"
    source.write_text("sample_label,target_value,x1\noak,1.5,0.25\n", encoding="utf-8")
    task.load_dataset(source, "inline", "regression")

    assert task.dataset_source == source.resolve()

    table = pd.DataFrame({"sample_label": ["pine"], "target_value": [2.5], "x1": [0.5]})
    task.load_dataset(table, "inline", "regression", replace=True)

    assert task.dataset_source is None


def test_feature_float_precision_tracks_the_active_configuration(tmp_path: Path) -> None:
    """Expose the default precision and the precision selected on replacement."""
    task = EvaluationTask(tmp_path / "managed")
    assert task.feature_float_precision is None

    table = pd.DataFrame({"sample_label": ["oak"], "target_value": [1.5], "x1": [0.25]})
    task.load_dataset(table, "inline", "regression")

    assert task.feature_float_precision == "float32"

    task.load_dataset(table, "inline", "regression", feature_float_precision="float64", replace=True)

    assert task.feature_float_precision == "float64"


def test_data_split_config_tracks_in_memory_split_configuration(tmp_path: Path) -> None:
    """Read split settings from memory through registration, cloning, and removal."""
    task = EvaluationTask(tmp_path / "managed")
    assert task.data_split_config is None
    assert task.validation_method is None

    table = pd.DataFrame(
        {
            "sample_label": ["oak", "pine", "birch", "fir"],
            "target_value": [1.0, 2.0, 3.0, 4.0],
            "x1": [0.25, 0.5, 0.75, 1.0],
        }
    )
    task.load_dataset(table, "inline", "regression")
    assert task.data_split_config is None
    assert task.validation_method is None

    backup = tmp_path / "backup.parquet"
    original = task.split_data("k-fold", 2, save_as=backup)
    assert original is not None
    (task.work_dir / "partition_schedules.parquet").unlink()

    assert task.data_split_config is original.configuration
    assert task.validation_method == "k-fold"
    with pytest.raises(FileNotFoundError):
        task.list_split()

    replacement = task.split_data("train-test-split", (3, 1), replace=True)
    assert replacement is not None
    assert task.data_split_config is replacement.configuration
    assert task.validation_method == "train-test-split"

    loaded = task.load_split(backup, replace=True, suppress_return=False)
    assert loaded is not None
    assert task.data_split_config is loaded.configuration
    assert task.validation_method == "k-fold"

    configuration_clone = task.clone_configuration(tmp_path / "configuration-clone")
    progress_clone = task.clone(tmp_path / "progress-clone")
    assert configuration_clone.data_split_config is loaded.configuration
    assert progress_clone.data_split_config is loaded.configuration

    task.remove_split()
    assert task.data_split_config is None
    assert task.validation_method is None


@pytest.mark.parametrize(
    "file_in_use",
    [
        False,
        pytest.param(True, marks=pytest.mark.skipif(os.name != "nt", reason="requires Windows file sharing")),
    ],
)
def test_remove_dataset_clears_files_or_restores_split_on_failure(tmp_path: Path, file_in_use: bool) -> None:
    """Remove managed files and preserve them if dataset removal fails."""
    source = tmp_path / "dataset.csv"
    source.write_text(
        "sample_label,target_value,x1\noak,1.0,0.25\npine,2.0,0.5\nbirch,3.0,0.75\n",
        encoding="utf-8",
    )
    task = EvaluationTask(tmp_path / "managed")
    configuration = task.load_dataset(source, "inline", "regression", suppress_return=False)
    assert configuration is not None
    backup = tmp_path / "backup.parquet"
    schedule = task.split_data("train-test-split", (2, 1), save_as=backup)
    assert schedule is not None
    task._consolidation_state = ConsolidationState.CONSOLIDATED

    dataset = task.work_dir / "root_data_reference.parquet"
    split = task.work_dir / "partition_schedules.parquet"
    original_source = source.read_bytes()
    original_backup = backup.read_bytes()
    original_dataset = dataset.read_bytes()
    original_split = split.read_bytes()

    if file_in_use:
        with dataset.open("rb"), pytest.raises(PermissionError):
            task.remove_dataset()

        assert dataset.read_bytes() == original_dataset
        assert split.read_bytes() == original_split
        assert task._dataset_configuration is configuration
        assert task._dataset_sources == (source.resolve(),)
        assert task._data_partition == schedule.reference
        assert task.data_split_config is schedule.configuration
        assert task.state is ConsolidationState.CONSOLIDATED
    else:
        task.remove_dataset()

        assert not dataset.exists()
        assert not split.exists()
        assert task.list_dataset() is None
        assert task.list_split() is None
        assert task._dataset_sources == ()
        assert task._data_partition is None
        assert task.data_split_config is None
        assert task.validation_method is None
        assert task.state is ConsolidationState.UNCONSOLIDATED

        task._consolidation_state = ConsolidationState.CONSOLIDATED
        task.remove_dataset()
        assert task.state is ConsolidationState.CONSOLIDATED

    assert source.read_bytes() == original_source
    assert backup.read_bytes() == original_backup
    assert not list(task.work_dir.glob(".dataset-removal-*"))
