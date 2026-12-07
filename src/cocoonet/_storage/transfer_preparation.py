"""Persisted dataset transfer preparation state."""

from collections.abc import Mapping
from csv import reader, writer
from hashlib import file_digest
from itertools import chain
from os import SEEK_END
from pathlib import Path
from re import fullmatch

import numpy as np
import pandas as pd

from cocoonet._contracts.data import FeatureValues, validate_source_reference
from cocoonet._contracts.identity import DatasetId
from cocoonet._dataset import DatasetConfiguration, InlineDatasetSchema
from cocoonet._storage.paths import _validate_dataset_id, resolve_physical_path
from cocoonet._storage.publication import discard_staged_file, publish_staged_file, staged_file_path

_TRANSFER_MANIFEST_COLUMNS = (
    "dataset_id",
    "original_dataset_sha256",
    "artifact_reference",
    "artifact_size_bytes",
    "artifact_sha256",
)


def load_transfer_preparation_state(
    path: Path,
    /,
) -> tuple[DatasetId, str, dict[str, tuple[int, str]]] | None:
    """Load saved dataset provenance and transfer artifact metadata.

    Parameters
    ----------
    path : pathlib.Path
        Path to the dataset's transfer manifest.

    Returns
    -------
    tuple or None
        Dataset ID, original-input SHA-256, and an insertion-ordered mapping
        from artifact reference to ``(size_bytes, sha256)``. Return ``None``
        if the manifest is absent.

    Raises
    ------
    ValueError
        If the manifest has an invalid header, row, identity, or artifact.
    csv.Error
        If the manifest contains malformed CSV.
    OSError
        If the manifest cannot be opened or read.

    Notes
    -----
    Artifact references are relative to ``dataset_for_transfer/``.
    Loading reads only the manifest. The caller verifies the artifact files
    before reuse.
    Node usage scope: Root - Reads saved transfer preparation state.
    """
    try:
        stream = path.open("r", encoding="utf-8", newline="")
    except FileNotFoundError:
        return None

    with stream:
        rows = reader(stream, strict=True)
        if tuple(next(rows, ())) != _TRANSFER_MANIFEST_COLUMNS:
            raise ValueError("Invalid transfer manifest header.")
        first_row = next(rows, [])
        if len(first_row) != len(_TRANSFER_MANIFEST_COLUMNS):
            raise ValueError("Transfer manifest row 2 must contain five fields.")

        dataset_id, fingerprint = first_row[:2]
        _validate_dataset_id(dataset_id)
        if fullmatch(r"[0-9a-f]{64}", fingerprint) is None:
            raise ValueError("Transfer manifest original_dataset_sha256 must contain 64 lowercase hex digits.")

        # A manifest describes one dataset and lists each artifact exactly once.
        artifacts: dict[str, tuple[int, str]] = {}
        for row_number, row in enumerate(chain((first_row,), rows), start=2):
            if len(row) != len(_TRANSFER_MANIFEST_COLUMNS):
                raise ValueError(f"Transfer manifest row {row_number} must contain five fields.")
            saved_id, saved_fingerprint, reference, size, digest = row
            if (saved_id, saved_fingerprint) != (dataset_id, fingerprint):
                raise ValueError(f"Transfer manifest row {row_number} has inconsistent dataset provenance.")
            validate_source_reference(reference)
            if reference in artifacts:
                raise ValueError(f"Transfer manifest row {row_number} repeats artifact {reference!r}.")
            if fullmatch(r"[0-9]+", size) is None or fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError(f"Transfer manifest row {row_number} has an invalid artifact size or SHA-256.")
            artifacts[reference] = (int(size), digest)

    return DatasetId(dataset_id), fingerprint, artifacts


def persist_transfer_preparation_state(
    path: Path,
    /,
    *,
    dataset_id: DatasetId,
    original_dataset_sha256: str,
    artifacts: Mapping[str, tuple[int, str]],
    replace: bool = False,
) -> None:
    """Atomically publish a transfer manifest for prepared artifacts.

    Parameters
    ----------
    path : pathlib.Path
        Final ``transfer_manifest.csv`` path in an existing directory.
    dataset_id : DatasetId
        ID of the dataset used to prepare the artifacts.
    original_dataset_sha256 : str
        SHA-256 fingerprint of the original dataset inputs.
    artifacts : mapping
        Ordered artifact references relative to ``dataset_for_transfer/``.
        Each value contains the artifact's size in bytes and SHA-256.
    replace : bool, default=False
        Whether to replace an existing manifest.

    Raises
    ------
    TypeError
        If ``replace`` is not a boolean.
    ValueError
        If the path or manifest contents are invalid, or the destination
        is occupied and replacement is disabled.
    OSError
        If staging cannot be created, written, or read.
    StorageError
        If publication or staging cleanup fails.

    Notes
    -----
    The caller supplies metadata for completed artifacts. Only the manifest
    is written by this operation.
    Node usage scope: Root - Publishes dataset transfer reuse metadata.
    """
    if path.name != "transfer_manifest.csv":
        raise ValueError("The transfer manifest path must end in 'transfer_manifest.csv'.")

    stage_path = staged_file_path(path)
    # Claim the stage before cleanup ownership begins.
    stream = stage_path.open("x", encoding="utf-8", newline="")
    try:
        with stream:
            csv_writer = writer(stream, lineterminator="\n")
            csv_writer.writerow(_TRANSFER_MANIFEST_COLUMNS)
            csv_writer.writerows(
                (dataset_id, original_dataset_sha256, reference, size, digest)
                for reference, (size, digest) in artifacts.items()
            )
        load_transfer_preparation_state(stage_path)
        publish_staged_file(path, replace=replace)
    except BaseException:
        discard_staged_file(path)
        raise


def _find_reusable_transfer_artifacts(
    transfer_root: Path,
    /,
    *,
    dataset_id: DatasetId,
    original_dataset_sha256: str,
) -> dict[str, Path] | None:
    """Return all verified transfer artifact paths, or None when regeneration is needed."""
    _validate_dataset_id(dataset_id)
    root = resolve_physical_path(transfer_root)
    manifest = resolve_physical_path(root / f"dataset_{dataset_id}" / "transfer_manifest.csv")
    if not manifest.is_relative_to(root):
        raise ValueError(f"Transfer manifest resolves outside the transfer directory: {str(manifest)!r}.")

    state = load_transfer_preparation_state(manifest)
    if state is None:
        return None
    saved_id, saved_fingerprint, artifacts = state
    if (saved_id, saved_fingerprint) != (dataset_id, original_dataset_sha256):
        return None

    # Reuse the set only if every artifact matches its saved metadata.
    verified: dict[str, Path] = {}
    for reference, (size_bytes, digest) in artifacts.items():
        path = resolve_physical_path(root / reference)
        if not path.is_relative_to(root):
            raise ValueError(f"Transfer artifact resolves outside the transfer directory: {reference!r}.")
        if not path.is_file() or path.stat().st_size != size_bytes:
            return None
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                return None
        verified[reference] = path

    return verified


def _build_inline_transfer_table(configuration: DatasetConfiguration, /) -> pd.DataFrame:
    """Build an ordered transfer table at the accepted inline feature precision."""
    schema = configuration.schema
    if configuration.input_kind != "inline" or not isinstance(schema, InlineDatasetSchema):
        raise ValueError("An inline transfer table requires an inline dataset configuration.")

    feature_rows: list[FeatureValues] = []
    for sample in configuration.records:
        if isinstance(sample.sources, str):
            raise ValueError(f"Inline transfer sample {sample.sample_id!r} must contain feature values.")
        feature_rows.append(sample.sources)

    metadata = pd.DataFrame.from_records(
        (
            (sample.sample_id, sample.sample_label, sample.target, sample.group, sample.train_mask, sample.test_mask)
            for sample in configuration.records
        ),
        columns=("sample_id", "sample_label", "target_value", "group", "train_mask", "test_mask"),
    )
    # Construct feature columns separately so mixed metadata cannot promote their dtype.
    features = pd.DataFrame(
        np.asarray(feature_rows, dtype=configuration.floating_precision),
        columns=list(schema.feature_columns),
    )
    return pd.concat((metadata, features), axis=1)


def _publish_tabular_transfer_artifact(path: Path, table: pd.DataFrame, /) -> tuple[int, str]:
    """Publish a new compressed Parquet artifact and return its byte size and SHA-256."""
    if path.suffix.casefold() != ".parquet":
        raise ValueError("Transfer artifacts must use the '.parquet' suffix.")
    if path.exists() or path.is_symlink():
        raise ValueError(f"Transfer artifact already exists: {str(path)!r}.")

    # Claim staging exclusively so failure cleanup only removes this invocation's file.
    stream = staged_file_path(path).open("x+b")
    try:
        with stream:
            table.to_parquet(
                stream,
                engine="pyarrow",
                compression="zstd",
                index=False,
                use_dictionary=False,
            )
            size_bytes = stream.seek(0, SEEK_END)
            stream.seek(0)
            digest = file_digest(stream, "sha256").hexdigest()
        publish_staged_file(path)
    except BaseException:
        discard_staged_file(path)
        raise

    return size_bytes, digest
