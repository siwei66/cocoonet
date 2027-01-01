"""Tests for managed model serialization and immutable publication."""

from pathlib import Path

import dill
import joblib
import pytest
from sklearn.tree import DecisionTreeClassifier

from cocoonet._contracts.execution import ModelFamily
from cocoonet._contracts.identity import ModelId
from cocoonet._storage.managed_models import load_managed_model, load_user_model_input, serialize_managed_model
from cocoonet._storage.paths import (
    build_root_storage_layout,
    root_declarative_model_path,
    root_trusted_model_path,
)
from cocoonet._storage.publication import StorageError, staged_file_path


def test_serialize_managed_model_publishes_joblib(tmp_path: Path) -> None:
    """Read the published estimator with the standard joblib loader."""
    layout = build_root_storage_layout(tmp_path / "root")
    path = root_trusted_model_path(layout, ModelId("1"), ".joblib")
    model = DecisionTreeClassifier(max_depth=3, random_state=17)

    serialize_managed_model(model, ModelFamily.SKLEARN, path)

    restored = joblib.load(path)
    assert isinstance(restored, DecisionTreeClassifier)
    assert restored.get_params() == model.get_params()
    assert not staged_file_path(path).exists()


def test_serialize_managed_model_publishes_dill(tmp_path: Path) -> None:
    """Preserve a locally defined estimator through dill serialization."""
    layout = build_root_storage_layout(tmp_path / "root")
    path = root_trusted_model_path(layout, ModelId("2"), ".dill")

    class ConstantModel:
        """Return the same prediction for each input row."""

        def fit(self, features: list[int], targets: list[int]) -> None:
            """Retain the first training target."""
            self.value = targets[0]

        def predict(self, features: list[int]) -> list[int]:
            """Repeat the retained target for each row."""
            return [self.value] * len(features)

    model = ConstantModel()
    model.fit([1, 2], [7, 8])

    serialize_managed_model(model, ModelFamily.SKLEARN_LIKE, path)

    with path.open("rb") as stream:
        restored = dill.load(stream)
    assert restored.predict([3, 4]) == [7, 7]
    assert not staged_file_path(path).exists()


def test_serialize_managed_model_preserves_json_bytes(tmp_path: Path) -> None:
    """Preserve the exact prepared UTF-8 bytes and line endings."""
    layout = build_root_storage_layout(tmp_path / "root")
    path = root_declarative_model_path(layout, ModelId("3"))
    payload = b'{\n  "params": {}\n}\n'

    serialize_managed_model(payload, None, path)

    assert path.read_bytes() == payload
    assert not staged_file_path(path).exists()


@pytest.mark.parametrize(
    ("family", "extension"),
    [
        (ModelFamily.SKLEARN, ".json"),
        (ModelFamily.SKLEARN_LIKE, ".joblib"),
        (None, ".dill"),
    ],
)
def test_serialize_managed_model_rejects_mismatched_formats(
    tmp_path: Path, family: ModelFamily | None, extension: str
) -> None:
    """Reject incompatible destinations before creating storage."""
    path = tmp_path / "models_for_transfer" / f"model_1{extension}"

    with pytest.raises(ValueError, match="Managed model path must end in"):
        serialize_managed_model(b"{}", family, path)

    assert not path.parent.exists()


def test_serialize_managed_model_rejects_unsupported_family(tmp_path: Path) -> None:
    """Keep PyTorch serialization outside the Phase 6 writer."""
    path = tmp_path / "models_for_transfer" / "model_1.pt"

    with pytest.raises(ValueError, match="Unsupported managed model family"):
        serialize_managed_model(object(), ModelFamily.PYTORCH, path)

    assert not path.parent.exists()


def test_serialize_managed_model_requires_declarative_bytes(tmp_path: Path) -> None:
    """Reject a live object at the declarative persistence boundary."""
    path = tmp_path / "models_for_transfer" / "model_1.json"

    with pytest.raises(TypeError, match="must be bytes"):
        serialize_managed_model({"params": {}}, None, path)

    assert not path.parent.exists()


def test_serialize_managed_model_preserves_existing_artifact(tmp_path: Path) -> None:
    """Keep the original immutable specification when publication conflicts."""
    path = tmp_path / "model_1.json"
    path.write_bytes(b"{}\n")

    with pytest.raises(ValueError):
        serialize_managed_model(b'{"params": {}}\n', None, path)

    assert path.read_bytes() == b"{}\n"
    assert not staged_file_path(path).exists()


def test_serialize_managed_model_preserves_existing_staging_file(tmp_path: Path) -> None:
    """Leave a staging file owned by another writer intact."""
    path = tmp_path / "model_1.json"
    staging = staged_file_path(path)
    staging.write_bytes(b"pending")

    with pytest.raises(StorageError, match="Cannot create managed model staging file"):
        serialize_managed_model(b"{}\n", None, path)

    assert staging.read_bytes() == b"pending"
    assert not path.exists()


@pytest.mark.parametrize(
    ("extension", "payload"),
    [
        (".joblib", b"\x80\x05\x00\xff\n"),
        (".dill", b"\x80\x04\x00\xfe\r\n"),
        (".json", b'{\n  "params": {}\n}\n'),
    ],
)
def test_load_managed_model_preserves_artifact_bytes(tmp_path: Path, extension: str, payload: bytes) -> None:
    """Read exact bytes without decoding or executing the artifact."""
    layout = build_root_storage_layout(tmp_path / "root")
    if extension == ".json":
        path = root_declarative_model_path(layout, ModelId("1"))
    else:
        path = root_trusted_model_path(layout, ModelId("1"), extension)
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)

    assert load_managed_model(path) == payload


@pytest.mark.parametrize("extension", [".pkl", ".pt", ".JSON", ".json.partial", ""])
def test_load_managed_model_rejects_unsupported_extensions(tmp_path: Path, extension: str) -> None:
    """Reject input-only formats and unfinished artifacts before opening them."""
    path = tmp_path / f"model_1{extension}"

    with pytest.raises(ValueError, match="Unsupported managed model extension"):
        load_managed_model(path)


def test_load_managed_model_reports_missing_artifact(tmp_path: Path) -> None:
    """Preserve the filesystem error and leave missing storage untouched."""
    layout = build_root_storage_layout(tmp_path / "root")
    path = root_declarative_model_path(layout, ModelId("1"))

    with pytest.raises(FileNotFoundError):
        load_managed_model(path)

    assert not layout.work_dir.exists()


@pytest.mark.parametrize(
    ("family", "suffixes", "payload"),
    [
        (ModelFamily.SKLEARN, ".joblib", b"\x80\x05\xff"),
        (ModelFamily.SKLEARN, ".v2.json", b'{\n  "params": {}\n}\n'),
        (ModelFamily.SKLEARN_LIKE, ".v2.joblib", b"\x80\x05\x00"),
        (ModelFamily.SKLEARN_LIKE, ".pkl", b"\x80\x04\xfe"),
        (ModelFamily.SKLEARN_LIKE, ".custom.dill", b"\x80\x04\x00\xff"),
    ],
)
def test_load_user_model_input_preserves_suffixes_and_bytes(
    tmp_path: Path, family: ModelFamily, suffixes: str, payload: bytes
) -> None:
    """Preserve the complete filename suffix chain and opaque file contents."""
    path = tmp_path / f"model{suffixes}"
    path.write_bytes(payload)

    assert load_user_model_input(path, family) == (suffixes, payload)


@pytest.mark.parametrize(
    ("family", "filename"),
    [
        (ModelFamily.SKLEARN, "model.pkl"),
        (ModelFamily.SKLEARN, "model.dill"),
        (ModelFamily.SKLEARN, "model.joblib.partial"),
        (ModelFamily.SKLEARN, "model.JOBLIB"),
        (ModelFamily.SKLEARN_LIKE, "model.json"),
        (ModelFamily.SKLEARN_LIKE, "model"),
    ],
)
def test_load_user_model_input_rejects_incompatible_extensions(
    tmp_path: Path, family: ModelFamily, filename: str
) -> None:
    """Reject incompatible formats before attempting to open a file."""
    with pytest.raises(ValueError, match="Unsupported model input extension"):
        load_user_model_input(tmp_path / filename, family)


@pytest.mark.parametrize("family", [ModelFamily.PYTORCH, ModelFamily.COCOONET])
def test_load_user_model_input_rejects_unsupported_families(tmp_path: Path, family: ModelFamily) -> None:
    """Reject families outside Phase 6 before reading the registered path."""
    with pytest.raises(ValueError, match="Unsupported Phase 6 model family"):
        load_user_model_input(tmp_path / "model.joblib", family)


def test_load_user_model_input_reports_missing_registered_file(tmp_path: Path) -> None:
    """Preserve the read error when a registered file disappears."""
    path = tmp_path / "model.joblib"
    path.touch()
    path.unlink()

    with pytest.raises(FileNotFoundError):
        load_user_model_input(path, ModelFamily.SKLEARN)
