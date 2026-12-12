"""Persist and validate root dataset references."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import file_digest, sha256
from itertools import batched, chain, repeat
from json import dumps
from math import isfinite, prod
from os import PathLike, fstat
from pathlib import Path
from re import fullmatch
from tempfile import TemporaryDirectory
from typing import BinaryIO, Literal, Never

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import ArrayLike

from cocoonet._contracts.data import FeatureValues, SampleRecord
from cocoonet._contracts.identity import DatasetId, SampleId
from cocoonet._dataset import (
    DatasetConfiguration,
    DatasetInputKind,
    FloatingPrecision,
    InlineDatasetSchema,
    _build_sample_records,
    _validate_file_sample_shapes,
    parse_tensor_shape,
    prepare_dataset_reference,
    read_dataset_source,
    standardize_dataset_source,
    validate_dataset_association,
)
from cocoonet._storage.metadata import current_compatibility_metadata
from cocoonet._storage.paths import PathInput, RootStorageLayout, _validate_dataset_id, resolve_physical_path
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
) -> dict[str, str]:
    """Encode root dataset configuration and provenance as Parquet metadata text."""
    if modified_at.utcoffset() is None:
        raise ValueError("Dataset metadata last_modified_datetime must include a timezone.")

    return {
        "dataset_id": str(configuration.dataset_id),
        "storage_schema_version": "1",
        "cocoonet_version": version,
        "last_modified_datetime": modified_at.astimezone(UTC).isoformat(),
        "input_kind": configuration.input_kind,
        "task_kind": configuration.task_kind,
        "feature_float_precision": configuration.floating_precision,
        "shape": str(configuration.shape) if configuration.shape is not None else "",
        "original_dataset_sha256": original_dataset_sha256,
    }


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


def _write_root_dataset_reference_parquet(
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
    """Write the contracted root dataset Parquet table to a caller-owned stream."""
    metadata = _encode_root_dataset_metadata(
        configuration,
        version=version,
        modified_at=modified_at,
        original_dataset_sha256=original_dataset_sha256,
    )
    target_type = pa.string() if configuration.task_kind == "classification" else pa.float64()
    original_source_type = pa.struct(
        [
            pa.field("source", pa.string()),
            pa.field("size_bytes", pa.int64()),
            pa.field("modified_time", pa.string()),
            pa.field("sha256", pa.string()),
        ]
    )
    fields = [
        pa.field("sample_id", pa.string()),
        pa.field("sample_label", pa.string()),
        pa.field("target", target_type),
        pa.field("group", pa.string()),
        pa.field("train_mask", pa.int8()),
        pa.field("test_mask", pa.int8()),
        pa.field("source", pa.string()),
        pa.field("original_sources", original_source_type),
    ]

    feature_rows: Iterator[tuple[str, ...]] | None = None
    feature_columns: tuple[str, ...] = ()
    if configuration.input_kind == "inline" and configuration.configuration_source is None:
        inline_schema = configuration.schema
        if not isinstance(inline_schema, InlineDatasetSchema):
            raise ValueError("An inline dataset reference requires an inline dataset schema.")
        feature_columns = inline_schema.feature_columns
        feature_rows = _encode_root_inline_features(configuration.records, feature_columns=feature_columns)
        next(feature_rows)
        fields.append(pa.field("inline_features", pa.struct([pa.field(name, pa.string()) for name in feature_columns])))

    # Source mappings can have a different insertion order from the dataset records.
    original_rows = _encode_root_original_sources(sources, source_metadata=source_metadata)
    _, *source_fields = map(str, next(original_rows))
    originals = {str(sample_id): dict(zip(source_fields, values, strict=True)) for sample_id, *values in original_rows}

    # Both sample and feature encoders traverse the same dataset records in order.
    sample_rows = _encode_root_dataset_samples(configuration.records, sources=sources)
    sample_fields = tuple(map(str, next(sample_rows)))
    rows: list[dict[str, object]] = []
    for values in sample_rows:
        row: dict[str, object] = dict(zip(sample_fields, values, strict=True))
        row["original_sources"] = originals.get(str(values[0]))
        if feature_rows is not None:
            _, *features = next(feature_rows)
            row["inline_features"] = dict(zip(feature_columns, features, strict=True))
        rows.append(row)

    table = pa.Table.from_pylist(rows, schema=pa.schema(fields, metadata=metadata))
    pq.write_table(table, destination)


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
    """Atomically publish or explicitly replace a root dataset reference as Parquet."""
    validate_declared_types(replace, expected_type=bool, field="replace")
    if path.suffix.casefold() != ".parquet":
        raise ValueError("Root dataset reference paths must use the '.parquet' suffix.")
    if path.is_symlink() or (path.exists() and not replace):
        raise ValueError(f"Root dataset reference already exists: {str(path)!r}.")

    version = current_compatibility_metadata().cocoonet_version
    # Claim staging before entering cleanup so an occupied stage remains untouched.
    staging = staged_file_path(path).open("xb")
    try:
        with staging:
            _write_root_dataset_reference_parquet(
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


def _decode_root_dataset_metadata(
    header: tuple[object, ...],
    rows: tuple[tuple[object, ...], ...],
    /,
    *,
    expected_version: str,
) -> dict[str, str]:
    """Validate root metadata fields and compatibility versions."""
    required = {
        "dataset_id",
        "storage_schema_version",
        "cocoonet_version",
        "last_modified_datetime",
        "input_kind",
        "task_kind",
        "feature_float_precision",
        "shape",
        "original_dataset_sha256",
    }
    if header != ("field", "value") or len(rows) != len(required):
        raise ValueError("Root dataset metadata must have field,value headers and exactly nine fields.")

    # A read-only worksheet can omit the trailing blank value for shape.
    values: dict[str, str] = {}
    for row_number, row in enumerate(rows, start=2):
        match row:
            case ("shape",) | ("shape", None) if "shape" not in values:
                values["shape"] = ""
            case (str(field), str(value)) if field in required and field not in values and (value or field == "shape"):
                values[field] = value
            case _:
                raise ValueError(
                    f"Root dataset metadata row {row_number} must contain a unique known field and valid text value."
                )

    if values["storage_schema_version"] != "1":
        raise ValueError("Root dataset metadata storage_schema_version must be '1'.")
    if values["cocoonet_version"] != expected_version:
        raise ValueError("Root dataset metadata cocoonet_version does not match the expected version.")
    return values


def _decode_root_dataset_settings(
    metadata: Mapping[str, str],
    /,
) -> tuple[DatasetInputKind, Literal["regression", "classification"], FloatingPrecision, tuple[int, ...] | None]:
    """Decode dataset kinds, feature precision, and shape from validated metadata rows."""
    match metadata["input_kind"]:
        case ("inline" | "file") as input_kind:
            pass
        case _:
            raise ValueError("Root dataset metadata input_kind must be 'inline' or 'file'.")

    match metadata["task_kind"]:
        case ("regression" | "classification") as task_kind:
            pass
        case _:
            raise ValueError("Root dataset metadata task_kind must be 'regression' or 'classification'.")

    match metadata["feature_float_precision"]:
        case ("float16" | "float32" | "float64") as precision:
            pass
        case _:
            raise ValueError(
                "Root dataset metadata feature_float_precision must be 'float16', 'float32', or 'float64'."
            )

    shape = parse_tensor_shape(metadata["shape"])
    if input_kind == "file" and shape is None:
        raise ValueError("Root dataset metadata shape is required for file-backed input.")

    return input_kind, task_kind, precision, shape


def _decode_root_inline_features[Scalar: (np.float16, np.float32, np.float64)](
    header: tuple[object, ...],
    rows: tuple[tuple[object, ...], ...],
    /,
    *,
    sample_ids: tuple[SampleId, ...],
    scalar_type: type[Scalar],
) -> tuple[tuple[str, ...], dict[SampleId, tuple[Scalar, ...]]]:
    """Validate and decode inline feature rows in bulk, using scalar parsing for error diagnostics."""
    feature_columns: tuple[str, ...] = tuple(f"x{index}" for index in range(1, len(header)))
    if not feature_columns or header != ("sample_id", *feature_columns):
        raise ValueError("Inline feature headers must contain sample_id followed by consecutive x columns.")
    if len(rows) != len(sample_ids):
        raise ValueError("The inline features sheet must contain one row per sample.")

    # Check row associations before converting the feature block at the saved precision.
    feature_rows: list[tuple[object, ...]] = []
    for row_number, (row, sample_id) in enumerate(zip(rows, sample_ids, strict=True), start=2):
        if len(row) != len(header) or row[0] != sample_id:
            raise ValueError(
                f"Inline feature row {row_number} must match sample {sample_id!r} and the feature columns."
            )
        feature_rows.append(row[1:])

    # Keep text-type checks and numeric validation separate because NumPy also casts non-text cells.
    with np.errstate(over="ignore"):
        if all(map(isinstance, chain.from_iterable(feature_rows), repeat(str))):
            try:
                converted = np.asarray(feature_rows, dtype=scalar_type)
            except ValueError:
                converted = None
            if converted is not None and np.isfinite(converted).all():
                return feature_columns, dict(
                    zip(sample_ids, batched(converted.flat, len(feature_columns)), strict=True)
                )
        _raise_invalid_inline_feature_values(feature_rows, scalar_type=scalar_type)


def _raise_invalid_inline_feature_values(
    rows: list[tuple[object, ...]],
    /,
    *,
    scalar_type: type[np.float16] | type[np.float32] | type[np.float64],
) -> Never:
    """Find the first invalid cell after bulk inline feature validation fails."""
    for row_number, row in enumerate(rows, start=2):
        for value in row:
            if not isinstance(value, str):
                raise ValueError(f"Inline feature row {row_number} must contain decimal text.")
            try:
                feature = scalar_type(value)
            except ValueError as error:
                raise ValueError(f"Inline feature row {row_number} contains invalid decimal text {value!r}.") from error
            if not isfinite(feature):
                if value.strip().lower().lstrip("+-") in {"nan", "inf", "infinity"}:
                    raise ValueError(f"Inline feature row {row_number} contains an explicit NaN or infinity.")
                raise ValueError(f"Inline feature row {row_number} overflows the configured precision.")
    raise ValueError("Inline features could not be decoded at the configured precision.")


def _decode_root_original_sources(
    header: tuple[object, ...],
    rows: tuple[tuple[object, ...], ...],
    /,
    *,
    sources: Mapping[SampleId, Path],
) -> dict[Path, tuple[int, int, str]]:
    """Decode and validate original-source provenance in sample order."""
    if header != ("sample_id", "source", "size_bytes", "modified_time", "sha256"):
        raise ValueError("Original source headers must be sample_id, source, size_bytes, modified_time, and sha256.")
    if len(rows) != len(sources):
        raise ValueError("The original_sources sheet must contain one row per sample with a source.")

    epoch = datetime(1970, 1, 1)
    decoded: dict[Path, tuple[int, int, str]] = {}
    for row_number, (row, (sample_id, path)) in enumerate(zip(rows, sources.items(), strict=True), start=2):
        if len(row) != len(header):
            raise ValueError(f"Original source row {row_number} must contain five cells.")
        saved_id, saved_path, size_bytes, modified_time, digest = row
        if saved_id != sample_id or saved_path != str(path):
            raise ValueError(f"Original source row {row_number} must match the path for sample {sample_id!r}.")
        if type(size_bytes) is not int or size_bytes < 0:
            raise ValueError(f"Original source row {row_number} must contain a nonnegative integer size.")

        # Parse whole UTC seconds separately so datetime cannot truncate the fraction.
        timestamp = (
            fullmatch(
                r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})" r"(?:\.([0-9]{1,9}))?(?:\+00:00|Z)",
                modified_time,
            )
            if isinstance(modified_time, str)
            else None
        )
        if timestamp is None:
            raise ValueError(f"Original source row {row_number} must contain a UTC ISO 8601 timestamp.")

        whole_seconds, fraction = timestamp.groups()
        elapsed = datetime.fromisoformat(whole_seconds) - epoch
        modified_time_ns = (elapsed.days * 86_400 + elapsed.seconds) * 1_000_000_000
        modified_time_ns += int((fraction or "").ljust(9, "0"))
        expected_digest = sha256(f"{size_bytes}:{modified_time_ns}".encode("ascii")).hexdigest()
        if digest != expected_digest:
            raise ValueError(f"Original source row {row_number} has a mismatched metadata digest.")

        metadata = (size_bytes, modified_time_ns, expected_digest)
        if decoded.setdefault(path, metadata) != metadata:
            raise ValueError(f"Original source row {row_number} has inconsistent metadata for {str(path)!r}.")

    return decoded


def _decode_root_dataset_samples(
    header: tuple[object, ...],
    rows: tuple[tuple[object, ...], ...],
    /,
    *,
    task_kind: Literal["classification", "regression"],
) -> tuple[tuple[SampleId, str, str | float, str, int, int, Path | None], ...]:
    """Decode ordered sample metadata and physical source paths from workbook rows."""
    if header != ("sample_id", "sample_label", "target", "group", "train_mask", "test_mask", "source"):
        raise ValueError("Invalid root samples header.")
    if not rows:
        raise ValueError("Root samples must contain at least one sample.")

    decoded: list[tuple[SampleId, str, str | float, str, int, int, Path | None]] = []
    for number, row in enumerate(rows, start=1):
        # The read-only worksheet can omit the final cell when the source is blank.
        match row:
            case (
                str(sample_id),
                (str() | None) as label,
                target_cell,
                (str() | None) as group,
                int() as train_mask,
                int() as test_mask,
                *source_cells,
            ):
                pass
            case _:
                raise ValueError(f"Root sample row {number + 1} has invalid cells.")
        if sample_id != str(number) or len(source_cells) > 1:
            raise ValueError(f"Root sample row {number + 1} must match sample {str(number)!r} and the header.")
        if (
            type(train_mask) is not int
            or type(test_mask) is not int
            or train_mask not in (0, 1)
            or test_mask not in (0, 1)
        ):
            raise ValueError(f"Root sample row {number + 1} must contain integer masks 0 or 1.")

        source = source_cells[0] if source_cells else None
        if source is not None and not isinstance(source, str):
            raise ValueError(f"Root sample row {number + 1} must contain a text source or a blank source.")

        target: str | float
        match task_kind, target_cell:
            case "classification", (str() | None) as classification:
                target = classification or ""
            case "regression", (int() | float()) as regression if type(regression) is not bool and isfinite(regression):
                target = float(regression)
            case _:
                raise ValueError(f"Root sample row {number + 1} has an invalid {task_kind} target.")

        decoded.append(
            (
                SampleId(sample_id),
                label or "",
                target,
                group or "",
                train_mask,
                test_mask,
                Path(source) if source else None,
            )
        )

    return tuple(decoded)


def _decode_root_dataset_identity(metadata: Mapping[str, str], /) -> tuple[DatasetId, str]:
    """Validate persisted identity metadata and return the saved ID and fingerprint."""
    dataset_id = metadata["dataset_id"]
    _validate_dataset_id(dataset_id)

    fingerprint = metadata["original_dataset_sha256"]
    if fullmatch(r"[0-9a-f]{64}", fingerprint) is None:
        raise ValueError("Root dataset metadata original_dataset_sha256 must contain 64 lowercase hexadecimal digits.")

    try:
        modified_at = datetime.fromisoformat(metadata["last_modified_datetime"])
    except ValueError as error:
        raise ValueError("Root dataset metadata last_modified_datetime must be an ISO 8601 timestamp.") from error
    if modified_at.utcoffset() is None:
        raise ValueError("Root dataset metadata last_modified_datetime must include a timezone.")

    return DatasetId(dataset_id), fingerprint


@dataclass(frozen=True, slots=True)
class _StoredRootDatasetReference:
    """Hold the validated contents of a root dataset reference."""

    dataset_id: DatasetId
    original_dataset_sha256: str
    input_kind: DatasetInputKind
    task_kind: Literal["classification", "regression"]
    floating_precision: FloatingPrecision
    shape: tuple[int, ...] | None
    samples: tuple[tuple[SampleId, str, str | float, str, int, int, Path | None], ...]
    original_sources: Mapping[Path, tuple[int, int, str]]
    inline_feature_columns: tuple[str, ...]
    inline_features: Mapping[SampleId, FeatureValues]


def _validate_root_dataset_integrity(
    sample_labels: Iterable[str],
    /,
    *,
    shape: tuple[int, ...] | None,
    feature_columns: tuple[str, ...],
) -> None:
    """Check that saved sample labels are unique and inline dimensions match the columns."""
    seen: set[str] = set()
    for label in sample_labels:
        if label in seen:
            raise ValueError(f"Duplicate sample_label {label!r} in the root dataset reference.")
        seen.add(label)

    if feature_columns and shape is not None and prod(shape) != len(feature_columns):
        raise ValueError("Inline dataset shape must match the number of feature columns.")


def _read_root_dataset_reference_parquet(path: Path, /) -> tuple[pa.Table, dict[str, str]]:
    """Read root Parquet data after validating file metadata and column layout."""
    with pq.ParquetFile(path) as parquet:
        schema = parquet.schema_arrow

        # Validate metadata and field types before reading the sample data.
        metadata = _decode_root_dataset_metadata(
            ("field", "value"),
            tuple((key.decode("utf-8"), value.decode("utf-8")) for key, value in (schema.metadata or {}).items()),
            expected_version=current_compatibility_metadata().cocoonet_version,
        )
        target_type = {"classification": pa.string(), "regression": pa.float64()}.get(metadata["task_kind"])
        if target_type is None:
            raise ValueError("Root dataset metadata task_kind must be 'regression' or 'classification'.")

        original_source_type = pa.struct(
            [
                pa.field("source", pa.string()),
                pa.field("size_bytes", pa.int64()),
                pa.field("modified_time", pa.string()),
                pa.field("sha256", pa.string()),
            ]
        )
        sample_fields = {
            "sample_id": pa.string(),
            "sample_label": pa.string(),
            "target": target_type,
            "group": pa.string(),
            "train_mask": pa.int8(),
            "test_mask": pa.int8(),
            "source": pa.string(),
            "original_sources": original_source_type,
        }
        base_names = list(sample_fields)
        has_features = schema.names == [*base_names, "inline_features"]
        if schema.names != base_names and not has_features:
            raise ValueError("Root dataset Parquet table has invalid column names or order.")
        if schema.types[: len(base_names)] != list(sample_fields.values()):
            raise ValueError("Root dataset Parquet table has invalid sample or original-source column types.")

        if has_features:
            feature_type = schema.field("inline_features").type
            if not pa.types.is_struct(feature_type) or feature_type.num_fields == 0:
                raise ValueError("Root dataset inline_features must be a nonempty struct.")
            expected_features = pa.struct(
                [pa.field(f"x{index}", pa.string()) for index in range(1, feature_type.num_fields + 1)]
            )
            if feature_type != expected_features:
                raise ValueError("Root dataset inline_features must contain consecutive text fields starting at x1.")

        table = parquet.read()

    # Missing paths or provenance are permitted here. The semantic reader checks their associations.
    required_values = base_names[:-2]
    if has_features:
        required_values.append("inline_features")
    if any(table[name].null_count for name in required_values):
        raise ValueError("Root dataset Parquet table has null values in required columns.")

    return table, metadata


def _load_root_dataset_reference(path: Path, /) -> _StoredRootDatasetReference:
    """Load and validate a Parquet dataset reference without opening its original sources."""
    table, metadata = _read_root_dataset_reference_parquet(path)
    dataset_id, fingerprint = _decode_root_dataset_identity(metadata)
    input_kind, task_kind, precision, shape = _decode_root_dataset_settings(metadata)

    # The layout reader has already checked the seven ordered sample columns.
    sample_fields = tuple(table.column_names[:7])
    sample_rows = tuple(zip(*(table[name].to_pylist() for name in sample_fields), strict=True))
    if any(row[-1] == "" for row in sample_rows):
        raise ValueError("Root dataset Parquet sources must be paths or null.")
    samples = _decode_root_dataset_samples(sample_fields, sample_rows, task_kind=task_kind)
    sources = {sample_id: source for sample_id, _, _, _, _, _, source in samples if source is not None}

    # File-backed samples each need a source, and inline files share one configuration source.
    if (input_kind == "file" or sources) and len(sources) != len(samples):
        raise ValueError("Root dataset Parquet table must provide a source for every file-based sample.")
    if input_kind == "inline" and len(set(sources.values())) > 1:
        raise ValueError("File-based inline samples must share one configuration source.")
    if any(not source.is_absolute() for source in sources.values()):
        raise ValueError("Root dataset Parquet sources must be absolute paths.")

    # Bind each non-null provenance record to the sample on the same row.
    original_fields = ("source", "size_bytes", "modified_time", "sha256")
    original_rows = tuple(
        (sample[0], *(original[name] for name in original_fields))
        for sample, original in zip(samples, table["original_sources"].to_pylist(), strict=True)
        if original is not None
    )
    original_sources = _decode_root_original_sources(("sample_id", *original_fields), original_rows, sources=sources)

    needs_inline_features = input_kind == "inline" and not sources
    if ("inline_features" in table.column_names) != needs_inline_features:
        raise ValueError("The inline_features column is required exactly for inline Python-table input.")

    feature_columns: tuple[str, ...] = ()
    inline_features: Mapping[SampleId, FeatureValues] = {}
    if needs_inline_features:
        # Reuse the decimal decoder with the precision saved in the file metadata.
        feature_column = table["inline_features"]
        feature_columns = tuple(field.name for field in feature_column.type)
        header = ("sample_id", *feature_columns)
        sample_ids = tuple(sample[0] for sample in samples)
        rows = tuple(
            (sample_id, *(features[name] for name in feature_columns))
            for sample_id, features in zip(sample_ids, feature_column.to_pylist(), strict=True)
        )
        match precision:
            case "float16":
                feature_columns, inline_features = _decode_root_inline_features(
                    header, rows, sample_ids=sample_ids, scalar_type=np.float16
                )
            case "float32":
                feature_columns, inline_features = _decode_root_inline_features(
                    header, rows, sample_ids=sample_ids, scalar_type=np.float32
                )
            case "float64":
                feature_columns, inline_features = _decode_root_inline_features(
                    header, rows, sample_ids=sample_ids, scalar_type=np.float64
                )

    _validate_root_dataset_integrity((sample[1] for sample in samples), shape=shape, feature_columns=feature_columns)
    return _StoredRootDatasetReference(
        dataset_id=dataset_id,
        original_dataset_sha256=fingerprint,
        input_kind=input_kind,
        task_kind=task_kind,
        floating_precision=precision,
        shape=shape,
        samples=samples,
        original_sources=original_sources,
        inline_feature_columns=feature_columns,
        inline_features=inline_features,
    )


def _prepare_root_dataset_registration(
    source: PathInput | pd.DataFrame | ArrayLike,
    /,
    *,
    work_dir: Path,
    input_kind: DatasetInputKind,
    task_kind: Literal["regression", "classification"],
    shape: tuple[int, ...] | None,
    floating_precision: FloatingPrecision,
) -> tuple[DatasetConfiguration, dict[SampleId, Path], dict[Path, tuple[int, int, str]], str]:
    """Prepare a validated dataset and its provenance before publication."""
    configuration_source = resolve_physical_path(source) if isinstance(source, (str, PathLike)) else None
    acquired = read_dataset_source(source if configuration_source is None else configuration_source)
    table, schema = standardize_dataset_source(
        acquired,
        input_kind=input_kind,
        task_kind=task_kind,
        floating_precision=floating_precision,
    )
    parsed_shape = parse_tensor_shape(shape)
    physical_sources = prepare_dataset_reference(
        table, schema, work_dir=work_dir, configuration_source=configuration_source
    )
    records = _build_sample_records(table, schema, shape=parsed_shape, physical_sources=physical_sources)
    if input_kind == "file" and parsed_shape is not None:
        _validate_file_sample_shapes(
            physical_sources,
            sample_labels={record.sample_id: record.sample_label for record in records},
            shape=parsed_shape,
        )

    # Reuse the same inspected originals for identity derivation and saved provenance.
    originals = _collect_original_sources(physical_sources, configuration_source=configuration_source)
    dataset_id, fingerprint = _derive_dataset_identity(
        originals, python_table=table if configuration_source is None else None
    )
    configuration = DatasetConfiguration(
        dataset_id=dataset_id,
        input_kind=input_kind,
        task_kind=task_kind,
        shape=parsed_shape,
        schema=schema,
        configuration_source=configuration_source,
        floating_precision=floating_precision,
        records=records,
    )
    validate_dataset_association(configuration, physical_sources)
    source_metadata = {path: metadata for path, (metadata, _) in originals.items()}
    return configuration, physical_sources, source_metadata, fingerprint


def _publish_root_dataset_registration(
    layout: RootStorageLayout,
    configuration: DatasetConfiguration,
    /,
    *,
    sources: Mapping[SampleId, Path],
    source_metadata: Mapping[Path, tuple[int, int, str]],
    original_dataset_sha256: str,
    replace: bool,
) -> None:
    """Publish a dataset and clear its dependent split with rollback on publication failure."""
    split = layout.partition_schedules_parquet
    has_split = split.exists()
    if split.is_symlink() or (has_split and not split.is_file()):
        raise ValueError(f"Active partition schedule must be a regular file: {str(split)!r}.")
    if has_split and not replace:
        raise ValueError(f"Active partition schedule already exists: {str(split)!r}.")

    # Keep a reversible copy of the authoritative split path until dataset publication succeeds.
    backup_directory = (
        TemporaryDirectory(
            dir=layout.work_dir,
            prefix=".dataset-split-",
            ignore_cleanup_errors=True,
            delete=False,
        )
        if has_split
        else None
    )
    backup = Path(backup_directory.name) / split.name if backup_directory is not None else None
    try:
        if backup is not None:
            split.rename(backup)
        _publish_root_dataset_reference(
            layout.root_data_reference_parquet,
            configuration,
            sources=sources,
            source_metadata=source_metadata,
            original_dataset_sha256=original_dataset_sha256,
            replace=replace,
        )
    except BaseException as error:
        if backup is not None and backup.exists():
            try:
                backup.rename(split)
            except OSError as restore_error:
                backup_directory = None
                error.add_note(f"Could not restore the partition schedule from {str(backup)!r}: {restore_error}")
        raise
    finally:
        if backup_directory is not None:
            backup_directory.cleanup()
