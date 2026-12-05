"""Encode root dataset reference workbook rows."""

from collections.abc import Iterable, Iterator, Mapping
from contextlib import ExitStack
from datetime import UTC, datetime
from hashlib import file_digest, sha256
from json import dumps
from os import fstat
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell

from cocoonet._contracts.data import SampleRecord
from cocoonet._contracts.identity import DatasetId, SampleId
from cocoonet._dataset import DatasetConfiguration, InlineDatasetSchema
from cocoonet._storage.metadata import current_compatibility_metadata
from cocoonet._storage.paths import resolve_physical_path
from cocoonet._storage.publication import discard_staged_file, publish_staged_file, staged_file_path
from cocoonet._type_validation import validate_declared_types


def _encode_root_dataset_samples(
    samples: tuple[SampleRecord, ...],
    /,
    *,
    sources: Mapping[SampleId, Path],
) -> Iterator[tuple[str | float | int | None, ...]]:
    """Yield the root samples header and ordered rows from validated associations."""
    yield ("sample_id", "sample_label", "target", "group", "train_mask", "test_mask", "source")
    for sample in samples:
        source = sources.get(sample.sample_id)
        yield (
            sample.sample_id,
            str(sample.sample_label),
            str(sample.target) if isinstance(sample.target, str) else float(sample.target),
            str(sample.group),
            sample.train_mask,
            sample.test_mask,
            str(source) if source is not None else None,
        )


def _encode_root_dataset_metadata(
    configuration: DatasetConfiguration,
    /,
    *,
    version: str,
    modified_at: datetime,
    original_dataset_sha256: str,
) -> tuple[tuple[str, str | None], ...]:
    """Encode root dataset configuration and provenance as workbook metadata rows."""
    if modified_at.utcoffset() is None:
        raise ValueError("Dataset metadata last_modified_datetime must include a timezone.")

    return (
        ("field", "value"),
        ("dataset_id", configuration.dataset_id),
        ("storage_schema_version", "1"),
        ("cocoonet_version", version),
        ("last_modified_datetime", modified_at.astimezone(UTC).isoformat()),
        ("input_kind", configuration.input_kind),
        ("task_kind", configuration.task_kind),
        ("feature_float_precision", configuration.floating_precision),
        ("shape", str(configuration.shape) if configuration.shape is not None else None),
        ("original_dataset_sha256", original_dataset_sha256),
    )


def _encode_root_inline_features(
    samples: tuple[SampleRecord, ...],
    /,
    *,
    feature_columns: tuple[str, ...],
) -> Iterator[tuple[str, ...]]:
    """Yield the header and round-trip decimal feature rows for inline Python input."""
    yield ("sample_id", *feature_columns)
    for sample in samples:
        features = sample.sources
        if isinstance(features, str) or len(features) != len(feature_columns):
            raise ValueError(f"Inline features for sample {sample.sample_id!r} must match the feature columns.")
        yield (
            sample.sample_id,
            *(np.format_float_scientific(value, unique=True, trim="-") for value in features),
        )


def _encode_root_original_sources(
    sources: Mapping[SampleId, Path],
    /,
    *,
    source_metadata: Mapping[Path, tuple[int, int, str]],
) -> Iterator[tuple[str | int, ...]]:
    """Yield original-source rows from ordered paths and precomputed file metadata."""
    yield ("sample_id", "source", "size_bytes", "modified_time", "sha256")
    for sample_id, path in sources.items():
        size_bytes, modified_time_ns, digest = source_metadata[path]
        # Keep nanoseconds separate because datetime stores only microseconds.
        seconds, nanoseconds = divmod(modified_time_ns, 1_000_000_000)
        whole_seconds = datetime.fromtimestamp(seconds, UTC).isoformat(timespec="seconds")
        modified_time = f"{whole_seconds.removesuffix('+00:00')}.{nanoseconds:09d}+00:00"
        yield (sample_id, str(path), size_bytes, modified_time, digest)


def _inspect_original_source(path: Path, /) -> tuple[tuple[int, int, str], str]:
    """Return one resolved source's worksheet metadata and byte digest."""
    with path.open("rb") as source:
        before = fstat(source.fileno())
        byte_digest = file_digest(source, "sha256").hexdigest()
        after = fstat(source.fileno())

    # Reject an observed change before combining metadata with the byte digest.
    size_bytes, modified_time_ns = before.st_size, before.st_mtime_ns
    if (after.st_size, after.st_mtime_ns) != (size_bytes, modified_time_ns):
        raise ValueError(f"Original source changed while being read: {str(path)!r}.")

    metadata_digest = sha256(f"{size_bytes}:{modified_time_ns}".encode("ascii")).hexdigest()
    return (size_bytes, modified_time_ns, metadata_digest), byte_digest


def _collect_original_sources(
    sources: Mapping[SampleId, Path],
    /,
    *,
    configuration_source: Path | None,
) -> dict[Path, tuple[tuple[int, int, str], str]]:
    """Inspect resolved sample paths and the canonical configuration path once each."""
    inspected: dict[Path, tuple[tuple[int, int, str], str]] = {}
    if configuration_source is not None:
        canonical_source = resolve_physical_path(configuration_source)
        inspected[canonical_source] = _inspect_original_source(canonical_source)

    for path in sources.values():
        if path not in inspected:
            inspected[path] = _inspect_original_source(path)
    return inspected


def _derive_file_dataset_id(
    originals: Mapping[Path, tuple[tuple[int, int, str], str]],
    /,
) -> DatasetId:
    """Derive a file-based dataset ID from ordered original file metadata."""
    if not originals:
        raise ValueError("A file-based dataset must have at least one original file.")

    digest = sha256(f"{len(originals)}\n".encode("ascii"))
    for (size_bytes, modified_time_ns, _), _ in originals.values():
        digest.update(f"{size_bytes}:{modified_time_ns}\n".encode("ascii"))
    return DatasetId(digest.hexdigest()[:12])


def _fingerprint_original_dataset(
    originals: Mapping[Path, tuple[tuple[int, int, str], str]],
    /,
    *,
    canonical_table_sha256: str | None = None,
) -> str:
    """Hash ordered file provenance and the optional canonical Python-table digest."""
    if not originals and canonical_table_sha256 is None:
        raise ValueError("A dataset fingerprint requires at least one original input.")

    digest = sha256()
    if canonical_table_sha256 is not None:
        digest.update(f"table:{canonical_table_sha256}\n".encode("ascii"))

    for (size_bytes, modified_time_ns, _), byte_digest in originals.values():
        digest.update(f"file:{size_bytes}:{modified_time_ns}:{byte_digest}\n".encode("ascii"))
    return digest.hexdigest()


def _fingerprint_canonical_python_table(table: pd.DataFrame, /) -> str:
    """Hash standardized column names and ordered Python-table values."""
    digest = sha256()
    digest.update(dumps(tuple(table.columns), separators=(",", ":")).encode("ascii") + b"\n")
    for row in table.itertuples(index=False, name=None):
        digest.update(dumps(row, separators=(",", ":")).encode("ascii") + b"\n")
    return digest.hexdigest()


def _derive_dataset_identity(
    originals: Mapping[Path, tuple[tuple[int, int, str], str]],
    /,
    *,
    python_table: pd.DataFrame | None = None,
) -> tuple[DatasetId, str]:
    """Return the dataset ID and fingerprint using a standardized Python table when supplied."""
    table_digest = None if python_table is None else _fingerprint_canonical_python_table(python_table)
    fingerprint = _fingerprint_original_dataset(originals, canonical_table_sha256=table_digest)
    dataset_id = _derive_file_dataset_id(originals) if python_table is None else DatasetId(fingerprint[:12])
    return dataset_id, fingerprint


def _discard_unfinished_dataset_worksheets(workbook: Workbook, error: BaseException, /) -> None:
    """Remove temporary worksheet files left by a failed write-only save."""
    for sheet in workbook.worksheets:
        # openpyxl removes these files during save and exposes no workbook abort API.
        writer = sheet._writer
        if writer is None or not Path(writer.out).exists():
            continue

        try:
            with ExitStack() as cleanup:
                cleanup.callback(writer.cleanup)
                cleanup.callback(writer.close)
                if not sheet.closed:
                    sheet.close()
        except Exception as cleanup_error:
            error.add_note(f"Could not clean up worksheet {sheet.title!r}: {cleanup_error}")


def _write_root_dataset_reference(
    destination: BinaryIO,
    configuration: DatasetConfiguration,
    /,
    *,
    sources: Mapping[SampleId, Path],
    source_metadata: Mapping[Path, tuple[int, int, str]],
    original_dataset_sha256: str,
    version: str,
    modified_at: datetime,
) -> None:
    """Write the root dataset workbook to a caller-owned binary stream."""
    worksheet_rows: dict[str, Iterable[tuple[str | int | float | None, ...]]] = {
        "samples": _encode_root_dataset_samples(configuration.records, sources=sources),
        "metadata": _encode_root_dataset_metadata(
            configuration,
            version=version,
            modified_at=modified_at,
            original_dataset_sha256=original_dataset_sha256,
        ),
        "original_sources": _encode_root_original_sources(sources, source_metadata=source_metadata),
    }
    if configuration.input_kind == "inline" and configuration.configuration_source is None:
        schema = configuration.schema
        if not isinstance(schema, InlineDatasetSchema):
            raise ValueError("An inline dataset workbook requires an inline dataset schema.")
        worksheet_rows["inline_features"] = _encode_root_inline_features(
            configuration.records, feature_columns=schema.feature_columns
        )

    workbook = Workbook(write_only=True)
    try:
        # Force text cells so Excel preserves labels that resemble formulas or errors.
        for name, rows in worksheet_rows.items():
            sheet = workbook.create_sheet(name)
            for row in rows:
                cells = []
                for value in row:
                    if isinstance(value, str):
                        cell = WriteOnlyCell(sheet, value=value)
                        cell.data_type = "s"
                        cells.append(cell)
                    else:
                        cells.append(value)
                sheet.append(cells)
        workbook.save(destination)
    except BaseException as error:
        _discard_unfinished_dataset_worksheets(workbook, error)
        raise
    finally:
        workbook.close()


def _publish_root_dataset_reference(
    path: Path,
    configuration: DatasetConfiguration,
    /,
    *,
    sources: Mapping[SampleId, Path],
    source_metadata: Mapping[Path, tuple[int, int, str]],
    original_dataset_sha256: str,
    replace: bool = False,
) -> None:
    """Atomically publish or explicitly replace the root dataset reference workbook."""
    validate_declared_types(replace, expected_type=bool, field="replace")
    if path.is_symlink() or (path.exists() and not replace):
        raise ValueError(f"Root dataset reference already exists: {str(path)!r}.")

    version = current_compatibility_metadata().cocoonet_version
    # Claim staging before entering cleanup so an occupied stage remains untouched.
    staging = staged_file_path(path).open("xb")
    try:
        with staging:
            _write_root_dataset_reference(
                staging,
                configuration,
                sources=sources,
                source_metadata=source_metadata,
                original_dataset_sha256=original_dataset_sha256,
                version=version,
                modified_at=datetime.now(UTC),
            )
        publish_staged_file(path, replace=replace)
    except BaseException:
        discard_staged_file(path)
        raise
