"""Persisted dataset transfer preparation state."""

from collections.abc import Mapping
from contextlib import ExitStack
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
    references: tuple[str, ...],
) -> dict[str, tuple[Path, int, str]] | None:
    """Return verified artifacts from a matching plan, omitting missing files."""
    _validate_dataset_id(dataset_id)
    root = resolve_physical_path(transfer_root)
    manifest = resolve_physical_path(root / f"dataset_{dataset_id}" / "transfer_manifest.csv")
    if not manifest.is_relative_to(root):
        raise ValueError(f"Transfer manifest resolves outside the transfer directory: {str(manifest)!r}.")

    state = load_transfer_preparation_state(manifest)
    if state is None:
        return None
    saved_id, saved_fingerprint, artifacts = state
    if (saved_id, saved_fingerprint) != (dataset_id, original_dataset_sha256) or tuple(artifacts) != references:
        return None

    # Only missing files can be regenerated alongside verified immutable artifacts.
    verified: dict[str, tuple[Path, int, str]] = {}
    for reference, (size_bytes, digest) in artifacts.items():
        candidate = root / reference
        path = resolve_physical_path(candidate)
        if not path.is_relative_to(root):
            raise ValueError(f"Transfer artifact resolves outside the transfer directory: {reference!r}.")
        if not path.exists() and not candidate.is_symlink():
            continue
        if not path.is_file() or path.stat().st_size != size_bytes:
            return None
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                return None
        verified[reference] = (path, size_bytes, digest)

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


def _plan_tabular_transfer_artifacts(
    source_stem: str,
    /,
    *,
    row_count: int,
    source_size_bytes: int,
    target_shard_bytes: int,
    first_shard_number: int,
) -> dict[str, slice]:
    """Plan ordered Parquet file names and row slices for one tabular source.

    Parameters
    ----------
    source_stem : str
        File stem used when the source is written as one compressed artifact.
    row_count : int
        Number of rows to include from this source.
    source_size_bytes : int
        Stored source size used to estimate the shard count.
    target_shard_bytes : int
        Positive sizing target for estimating the shard count.
    first_shard_number : int
        One-based number for the first shard of this source.
    """
    if row_count < 1:
        raise ValueError("A tabular transfer source must have at least one row.")
    if source_size_bytes < 0 or target_shard_bytes < 1:
        raise ValueError("Source size must be nonnegative and target shard size must be positive.")
    if first_shard_number < 1:
        raise ValueError("Transfer shard numbering must start at one or higher.")

    if source_size_bytes <= target_shard_bytes or row_count == 1:
        return {f"{source_stem}_compressed.parquet": slice(0, row_count)}

    # Estimate shard count from source bytes and divide rows evenly without empty shards.
    estimated_count = (source_size_bytes + target_shard_bytes - 1) // target_shard_bytes
    shard_count = min(row_count, estimated_count)
    rows_per_shard, extra_rows = divmod(row_count, shard_count)
    artifacts: dict[str, slice] = {}
    start = 0
    for offset in range(shard_count):
        stop = start + rows_per_shard + (1 if offset < extra_rows else 0)
        number = first_shard_number + offset
        artifacts[f"cocoonet_dataset_shard_{number:06d}.parquet"] = slice(start, stop)
        start = stop
    return artifacts


def prepare_tabular_transfer(
    transfer_root: Path,
    configuration: DatasetConfiguration,
    /,
    *,
    original_dataset_sha256: str,
    source_size_bytes: int,
    target_shard_bytes: int,
) -> dict[str, Path]:
    """Publish or reuse the Parquet artifacts for one accepted inline dataset.

    Parameters
    ----------
    transfer_root : pathlib.Path
        Directory for prepared dataset transfer files.
    configuration : DatasetConfiguration
        Accepted inline dataset and its ordered sample records.
    original_dataset_sha256 : str
        Persisted SHA-256 fingerprint of the original dataset inputs.
    source_size_bytes : int
        Source byte count used to estimate the number of shards.
    target_shard_bytes : int
        Positive sizing target for the shard estimate.

    Returns
    -------
    dict
        Artifact references and resolved paths in sample order.

    Raises
    ------
    ValueError
        If the configuration or transfer metadata is invalid or a required
        artifact path is already occupied and cannot be reused.
    OSError
        If transfer files or directories cannot be read, created, or removed.
    StorageError
        If atomic publication or staging cleanup fails.

    Notes
    -----
    The root owns preparation. If publication fails, remove the Parquet
    files published by this invocation. Existing Parquet files are immutable.
    Node usage scope: Root - Prepares and records inline dataset transfer files.
    """
    dataset_id = configuration.dataset_id
    _validate_dataset_id(dataset_id)
    if configuration.input_kind != "inline" or not isinstance(configuration.schema, InlineDatasetSchema):
        raise ValueError("Tabular transfer requires an inline dataset configuration.")
    if fullmatch(r"[0-9a-f]{64}", original_dataset_sha256) is None:
        raise ValueError("Original dataset SHA-256 must contain 64 lowercase hex digits.")

    source = configuration.configuration_source
    plan = _plan_tabular_transfer_artifacts(
        source.stem if source is not None else f"dataset_{dataset_id}",
        row_count=len(configuration.records),
        source_size_bytes=source_size_bytes,
        target_shard_bytes=target_shard_bytes,
        first_shard_number=1,
    )
    root = resolve_physical_path(transfer_root)
    manifest_dir = root / f"dataset_{dataset_id}"
    if resolve_physical_path(manifest_dir) != manifest_dir:
        raise ValueError(f"Transfer manifest directory must resolve to itself: {str(manifest_dir)!r}.")

    reusable = (
        _find_reusable_transfer_artifacts(
            root,
            dataset_id=dataset_id,
            original_dataset_sha256=original_dataset_sha256,
            references=tuple(plan),
        )
        or {}
    )
    if len(reusable) == len(plan):
        return {reference: path for reference, (path, _, _) in reusable.items()}

    table = _build_inline_transfer_table(configuration)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest_dir / "transfer_manifest.csv"
    paths: dict[str, Path] = {}
    # Publish the manifest last and roll back only files created by this invocation.
    with ExitStack() as rollback:
        artifacts: dict[str, tuple[int, str]] = {}
        for reference, rows in plan.items():
            if reference in reusable:
                path, size_bytes, digest = reusable[reference]
                artifacts[reference] = (size_bytes, digest)
            else:
                path = root / reference
                artifacts[reference] = _publish_tabular_transfer_artifact(path, table.iloc[rows])
                rollback.callback(path.unlink, missing_ok=True)
            paths[reference] = path

        persist_transfer_preparation_state(
            manifest,
            dataset_id=dataset_id,
            original_dataset_sha256=original_dataset_sha256,
            artifacts=artifacts,
            replace=manifest.exists(),
        )
        rollback.pop_all()

    return paths
