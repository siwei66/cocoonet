"""Tests for persisted dataset transfer preparation state."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pyarrow.parquet import read_metadata

from cocoonet._contracts.identity import DatasetId
from cocoonet._storage.dataset_reference import _prepare_root_dataset_registration
from cocoonet._storage.transfer_preparation import (
    _build_inline_transfer_table,
    _find_reusable_transfer_artifacts,
    _plan_tabular_transfer_artifacts,
    _publish_tabular_transfer_artifact,
    load_transfer_preparation_state,
    persist_transfer_preparation_state,
    prepare_tabular_transfer,
)

_HEADER = "dataset_id,original_dataset_sha256,artifact_reference,artifact_size_bytes,artifact_sha256\n"
_DATASET_ID = "0123456789ab"
_FINGERPRINT = "a" * 64
_ARTIFACT_DIGEST = "b" * 64


def test_load_transfer_preparation_state_reads_ordered_artifacts(tmp_path: Path) -> None:
    """Read quoted references and preserve manifest row order."""
    path = tmp_path / "transfer_manifest.csv"
    path.write_text(
        _HEADER
        + f'{_DATASET_ID},{_FINGERPRINT},"first,part.parquet",12,{_ARTIFACT_DIGEST}\n'
        + f"{_DATASET_ID},{_FINGERPRINT},second.parquet,24,{'c' * 64}\n",
        encoding="utf-8",
        newline="",
    )

    state = load_transfer_preparation_state(path)

    assert state is not None
    dataset_id, fingerprint, artifacts = state
    assert dataset_id == DatasetId(_DATASET_ID)
    assert fingerprint == _FINGERPRINT
    assert list(artifacts.items()) == [
        ("first,part.parquet", (12, _ARTIFACT_DIGEST)),
        ("second.parquet", (24, "c" * 64)),
    ]


def test_load_transfer_preparation_state_returns_none_for_missing_manifest(tmp_path: Path) -> None:
    """Treat an absent manifest as having no saved preparation state."""
    assert load_transfer_preparation_state(tmp_path / "transfer_manifest.csv") is None


@pytest.mark.parametrize(
    ("second_row", "message"),
    [
        (f"{_DATASET_ID},{'c' * 64},second.parquet,24,{_ARTIFACT_DIGEST}", "inconsistent dataset provenance"),
        (f"{_DATASET_ID},{_FINGERPRINT},../outside.parquet,24,{_ARTIFACT_DIGEST}", "source segment"),
        (f"{_DATASET_ID},{_FINGERPRINT},first.parquet,24,{_ARTIFACT_DIGEST}", "repeats artifact"),
        (f"{_DATASET_ID},{_FINGERPRINT},second.parquet,-1,{_ARTIFACT_DIGEST}", "invalid artifact size or SHA-256"),
        (f"{_DATASET_ID},{_FINGERPRINT},second.parquet,24,invalid", "invalid artifact size or SHA-256"),
    ],
)
def test_load_transfer_preparation_state_rejects_invalid_rows(
    tmp_path: Path,
    second_row: str,
    message: str,
) -> None:
    """Reject inconsistent provenance, invalid references, and invalid metadata."""
    path = tmp_path / "transfer_manifest.csv"
    path.write_text(
        _HEADER + f"{_DATASET_ID},{_FINGERPRINT},first.parquet,12,{_ARTIFACT_DIGEST}\n{second_row}\n",
        encoding="utf-8",
        newline="",
    )

    with pytest.raises(ValueError, match=message):
        load_transfer_preparation_state(path)


def test_persist_transfer_preparation_state_round_trips_and_replaces(tmp_path: Path) -> None:
    """Publish ordered CSV metadata and require explicit replacement."""
    path = tmp_path / "transfer_manifest.csv"
    dataset_id = DatasetId(_DATASET_ID)
    initial = {"first,part.parquet": (12, _ARTIFACT_DIGEST), "second.parquet": (24, "c" * 64)}
    replacement = {"third.parquet": (36, "d" * 64)}

    persist_transfer_preparation_state(
        path, dataset_id=dataset_id, original_dataset_sha256=_FINGERPRINT, artifacts=initial
    )

    state = load_transfer_preparation_state(path)
    assert state is not None
    assert state[:2] == (dataset_id, _FINGERPRINT)
    assert list(state[2].items()) == list(initial.items())
    original_bytes = path.read_bytes()
    assert original_bytes.startswith(_HEADER.encode("utf-8"))
    assert b"\r" not in original_bytes

    with pytest.raises(ValueError, match="Immutable final file already exists"):
        persist_transfer_preparation_state(
            path, dataset_id=dataset_id, original_dataset_sha256=_FINGERPRINT, artifacts=replacement
        )

    assert path.read_bytes() == original_bytes
    assert not path.with_suffix(".csv.partial").exists()

    persist_transfer_preparation_state(
        path,
        dataset_id=dataset_id,
        original_dataset_sha256="e" * 64,
        artifacts=replacement,
        replace=True,
    )

    assert load_transfer_preparation_state(path) == (dataset_id, "e" * 64, replacement)
    assert not path.with_suffix(".csv.partial").exists()


def test_persist_transfer_preparation_state_preserves_manifest_on_invalid_replacement(tmp_path: Path) -> None:
    """Clean up an invalid staged manifest and retain the prior final bytes."""
    path = tmp_path / "transfer_manifest.csv"
    dataset_id = DatasetId(_DATASET_ID)
    persist_transfer_preparation_state(
        path,
        dataset_id=dataset_id,
        original_dataset_sha256=_FINGERPRINT,
        artifacts={"first.parquet": (12, _ARTIFACT_DIGEST)},
    )
    original_bytes = path.read_bytes()

    with pytest.raises(ValueError, match="invalid artifact size or SHA-256"):
        persist_transfer_preparation_state(
            path,
            dataset_id=dataset_id,
            original_dataset_sha256=_FINGERPRINT,
            artifacts={"first.parquet": (-1, _ARTIFACT_DIGEST)},
            replace=True,
        )

    assert path.read_bytes() == original_bytes
    assert not path.with_suffix(".csv.partial").exists()


@pytest.fixture
def saved_transfer_root(tmp_path: Path) -> Path:
    """Create two real artifacts and the manifest recording their bytes."""
    root = tmp_path / "dataset_for_transfer"
    manifest_dir = root / f"dataset_{_DATASET_ID}"
    manifest_dir.mkdir(parents=True)
    (root / "second.parquet").write_bytes(b"second")
    (root / "first.parquet").write_bytes(b"first")
    persist_transfer_preparation_state(
        manifest_dir / "transfer_manifest.csv",
        dataset_id=DatasetId(_DATASET_ID),
        original_dataset_sha256=_FINGERPRINT,
        artifacts={
            "second.parquet": (6, sha256(b"second").hexdigest()),
            "first.parquet": (5, sha256(b"first").hexdigest()),
        },
    )
    return root


def test_find_reusable_transfer_artifacts_preserves_manifest_order(saved_transfer_root: Path) -> None:
    """Return resolved paths and metadata in manifest order when all files match."""
    verified = _find_reusable_transfer_artifacts(
        saved_transfer_root,
        dataset_id=DatasetId(_DATASET_ID),
        original_dataset_sha256=_FINGERPRINT,
        references=("second.parquet", "first.parquet"),
    )

    assert verified is not None
    assert list(verified.items()) == [
        ("second.parquet", ((saved_transfer_root / "second.parquet").resolve(), 6, sha256(b"second").hexdigest())),
        ("first.parquet", ((saved_transfer_root / "first.parquet").resolve(), 5, sha256(b"first").hexdigest())),
    ]


@pytest.mark.parametrize("change", ["fingerprint", "plan", "size", "digest"])
def test_find_reusable_transfer_artifacts_rejects_stale_state(saved_transfer_root: Path, change: str) -> None:
    """Require matching provenance, artifact order, size, and content."""
    artifact = saved_transfer_root / "first.parquet"
    fingerprint = _FINGERPRINT
    references = ("second.parquet", "first.parquet")
    if change == "fingerprint":
        fingerprint = "e" * 64
    elif change == "plan":
        references = ("first.parquet", "second.parquet")
    elif change == "size":
        artifact.write_bytes(b"longer")
    else:
        artifact.write_bytes(b"other")

    assert (
        _find_reusable_transfer_artifacts(
            saved_transfer_root,
            dataset_id=DatasetId(_DATASET_ID),
            original_dataset_sha256=fingerprint,
            references=references,
        )
        is None
    )


def test_build_inline_transfer_table_preserves_order_and_feature_precision(tmp_path: Path) -> None:
    """Keep row identity, metadata, and the original float16 feature bytes."""
    source = pd.DataFrame(
        {
            "sample_label": ["pine", "oak"],
            "target_value": [2.5, 1.5],
            "group": ["woods", "field"],
            "train_mask": [1, 0],
            "test_mask": [0, 1],
            "x1": [0.1, 0.5],
            "x2": [-0.0, 0.25],
        },
        index=[12, 4],
    )
    configuration, _, _, _ = _prepare_root_dataset_registration(
        source,
        work_dir=tmp_path / "managed",
        input_kind="inline",
        task_kind="regression",
        shape=(2,),
        floating_precision="float16",
    )

    table = _build_inline_transfer_table(configuration)

    assert tuple(table.columns) == (
        "sample_id",
        "sample_label",
        "target_value",
        "group",
        "train_mask",
        "test_mask",
        "x1",
        "x2",
    )
    assert list(table.iloc[:, :6].itertuples(index=False, name=None)) == [
        ("1", "pine", 2.5, "woods", 1, 0),
        ("2", "oak", 1.5, "field", 0, 1),
    ]
    features = table[["x1", "x2"]].to_numpy()
    expected = np.array([[0.1, -0.0], [0.5, 0.25]], dtype=np.float16)
    assert features.dtype == expected.dtype
    assert features.tobytes() == expected.tobytes()


def test_publish_tabular_transfer_artifact_preserves_precision_and_reports_file_metadata(tmp_path: Path) -> None:
    """Write compressed Parquet and preserve ordered half-precision values."""
    path = tmp_path / "source_compressed.parquet"
    feature_values = np.array([0.0, -0.0, 0.1], dtype=np.float16)
    table = pd.DataFrame(
        {"sample_id": ["1", "2", "3"], "x1": feature_values},
        index=[12, 4, 8],
    )

    size_bytes, digest = _publish_tabular_transfer_artifact(path, table)

    saved = path.read_bytes()
    assert size_bytes == len(saved)
    assert digest == sha256(saved).hexdigest()
    assert read_metadata(path).row_group(0).column(1).compression == "ZSTD"
    restored = pd.read_parquet(path, engine="pyarrow")
    assert tuple(restored.columns) == ("sample_id", "x1")
    assert restored["sample_id"].tolist() == ["1", "2", "3"]
    assert restored["x1"].dtype == feature_values.dtype
    assert restored["x1"].to_numpy().tobytes() == feature_values.tobytes()
    assert not path.with_suffix(".parquet.partial").exists()


def test_publish_tabular_transfer_artifact_preserves_existing_destination(tmp_path: Path) -> None:
    """Reject an occupied destination and preserve its bytes."""
    path = tmp_path / "source_compressed.parquet"
    path.write_bytes(b"existing artifact")

    with pytest.raises(ValueError, match="Transfer artifact already exists"):
        _publish_tabular_transfer_artifact(path, pd.DataFrame({"x1": [0.25]}))

    assert path.read_bytes() == b"existing artifact"
    assert not path.with_suffix(".parquet.partial").exists()


def test_plan_tabular_transfer_artifacts_compresses_source_at_threshold() -> None:
    """Keep the original stem and all rows in a single compressed artifact."""
    assert _plan_tabular_transfer_artifacts(
        "samples", row_count=5, source_size_bytes=100, target_shard_bytes=100, first_shard_number=1
    ) == {"samples_compressed.parquet": slice(0, 5)}


def test_plan_tabular_transfer_artifacts_continues_numbering_across_sources() -> None:
    """Preserve row order and keep the dataset-wide sequence across source boundaries."""
    first = _plan_tabular_transfer_artifacts(
        "first", row_count=7, source_size_bytes=201, target_shard_bytes=100, first_shard_number=1
    )
    second = _plan_tabular_transfer_artifacts(
        "second", row_count=2, source_size_bytes=1000, target_shard_bytes=100, first_shard_number=1 + len(first)
    )

    assert list(first.items()) == [
        ("cocoonet_dataset_shard_000001.parquet", slice(0, 3)),
        ("cocoonet_dataset_shard_000002.parquet", slice(3, 5)),
        ("cocoonet_dataset_shard_000003.parquet", slice(5, 7)),
    ]
    assert list(second.items()) == [
        ("cocoonet_dataset_shard_000004.parquet", slice(0, 1)),
        ("cocoonet_dataset_shard_000005.parquet", slice(1, 2)),
    ]


def test_plan_tabular_transfer_artifacts_keeps_one_row_intact() -> None:
    """Keep an oversized indivisible row in one artifact."""
    assert _plan_tabular_transfer_artifacts(
        "samples", row_count=1, source_size_bytes=201, target_shard_bytes=100, first_shard_number=1
    ) == {"samples_compressed.parquet": slice(0, 1)}


def test_prepare_tabular_transfer_publishes_and_reuses_shards(tmp_path: Path) -> None:
    """Publish ordered rows and reuse files with verified manifest metadata."""
    source = pd.DataFrame({"sample_label": ["a", "b", "c"], "target_value": [1.0, 2.0, 3.0], "x1": [2.0, 4.0, 6.0]})
    configuration, _, _, fingerprint = _prepare_root_dataset_registration(
        source,
        work_dir=tmp_path / "managed",
        input_kind="inline",
        task_kind="regression",
        shape=None,
        floating_precision="float32",
    )
    root = tmp_path / "dataset_for_transfer"
    paths = prepare_tabular_transfer(
        root, configuration, original_dataset_sha256=fingerprint, source_size_bytes=150, target_shard_bytes=100
    )

    assert list(paths) == ["cocoonet_dataset_shard_000001.parquet", "cocoonet_dataset_shard_000002.parquet"]
    assert [pd.read_parquet(path)["sample_label"].tolist() for path in paths.values()] == [["a", "b"], ["c"]]
    manifest = root / f"dataset_{configuration.dataset_id}" / "transfer_manifest.csv"
    assert load_transfer_preparation_state(manifest) == (
        configuration.dataset_id,
        fingerprint,
        {name: (path.stat().st_size, sha256(path.read_bytes()).hexdigest()) for name, path in paths.items()},
    )
    assert (
        prepare_tabular_transfer(
            root, configuration, original_dataset_sha256=fingerprint, source_size_bytes=150, target_shard_bytes=100
        )
        == paths
    )

    first, second = paths.values()
    first_bytes = first.read_bytes()
    first_mtime_ns = first.stat().st_mtime_ns
    second.unlink()

    restored = prepare_tabular_transfer(
        root, configuration, original_dataset_sha256=fingerprint, source_size_bytes=150, target_shard_bytes=100
    )

    assert list(restored.items()) == list(paths.items())
    assert first.read_bytes() == first_bytes
    assert first.stat().st_mtime_ns == first_mtime_ns
    assert pd.read_parquet(second)["sample_label"].tolist() == ["c"]
    assert load_transfer_preparation_state(manifest) == (
        configuration.dataset_id,
        fingerprint,
        {name: (path.stat().st_size, sha256(path.read_bytes()).hexdigest()) for name, path in paths.items()},
    )


def test_prepare_tabular_transfer_rolls_back_after_occupied_shard(tmp_path: Path) -> None:
    """Keep existing artifact bytes and remove only the newly published shard."""
    source = pd.DataFrame({"sample_label": ["a", "b"], "target_value": [1.0, 2.0], "x1": [2.0, 4.0]})
    configuration, _, _, fingerprint = _prepare_root_dataset_registration(
        source,
        work_dir=tmp_path / "managed",
        input_kind="inline",
        task_kind="regression",
        shape=None,
        floating_precision="float32",
    )
    root = tmp_path / "dataset_for_transfer"
    root.mkdir()
    occupied = root / "cocoonet_dataset_shard_000002.parquet"
    occupied.write_bytes(b"existing artifact")

    with pytest.raises(ValueError, match="Transfer artifact already exists"):
        prepare_tabular_transfer(
            root, configuration, original_dataset_sha256=fingerprint, source_size_bytes=150, target_shard_bytes=100
        )

    assert occupied.read_bytes() == b"existing artifact"
    assert not (root / "cocoonet_dataset_shard_000001.parquet").exists()
    assert not (root / f"dataset_{configuration.dataset_id}" / "transfer_manifest.csv").exists()
