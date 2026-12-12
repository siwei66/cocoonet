"""Test encoding of root dataset reference workbook rows."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
from os import utime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cocoonet._contracts.data import FeatureValues, PartitionConfiguration, PartitionReference, SampleRecord
from cocoonet._contracts.identity import DatasetId, PartitionId, SampleId, TargetValue
from cocoonet._dataset import (
    DatasetConfiguration,
    FileDatasetSchema,
    InlineDatasetSchema,
    prepare_dataset_reference,
    standardize_dataset_source,
)
from cocoonet._partition import realize_partition_schedule
from cocoonet._storage.dataset_reference import (
    _collect_original_sources,
    _decode_root_dataset_identity,
    _decode_root_dataset_metadata,
    _decode_root_dataset_samples,
    _decode_root_dataset_settings,
    _decode_root_inline_features,
    _decode_root_original_sources,
    _derive_dataset_identity,
    _derive_file_dataset_id,
    _encode_root_dataset_metadata,
    _encode_root_dataset_samples,
    _encode_root_inline_features,
    _encode_root_original_sources,
    _fingerprint_canonical_python_table,
    _fingerprint_original_dataset,
    _inspect_original_source,
    _load_root_dataset_reference,
    _prepare_root_dataset_registration,
    _publish_root_dataset_reference,
    _publish_root_dataset_registration,
    _read_root_dataset_reference_parquet,
    _write_root_dataset_reference_parquet,
)
from cocoonet._storage.metadata import current_compatibility_metadata
from cocoonet._storage.partition_schedule import persist_partition_schedule
from cocoonet._storage.paths import build_root_storage_layout


@pytest.mark.parametrize(
    ("targets", "expected_targets", "map_sources"),
    [
        ((np.str_("oak"), np.str_("pine")), ("oak", "pine"), False),
        ((np.float32(0.25), np.float32(1.5)), (0.25, 1.5), True),
    ],
)
def test_encode_root_dataset_samples(
    tmp_path: Path,
    targets: tuple[TargetValue, TargetValue],
    expected_targets: tuple[str, str] | tuple[float, float],
    map_sources: bool,
) -> None:
    """Preserve row order, mask values, target types, and physical provenance."""
    first = SampleRecord(
        sample_id=SampleId("1"),
        sample_label=np.str_("sample B"),
        group=np.str_("group B"),
        train_mask=1,
        test_mask=0,
        target=targets[0],
        sources=(np.float32(1),),
    )
    second = SampleRecord(
        sample_id=SampleId("2"),
        sample_label="sample A",
        group="group A",
        train_mask=0,
        test_mask=1,
        target=targets[1],
        sources=(np.float32(2),),
    )
    source = tmp_path / "input.csv"
    sources = {first.sample_id: source, second.sample_id: source} if map_sources else {}
    expected_source = str(source) if map_sources else None

    header, first_row, second_row = _encode_root_dataset_samples((first, second), sources=sources)

    assert header == ("sample_id", "sample_label", "target", "group", "train_mask", "test_mask", "source")
    assert first_row == ("1", "sample B", expected_targets[0], "group B", 1, 0, expected_source)
    assert second_row == ("2", "sample A", expected_targets[1], "group A", 0, 1, expected_source)
    assert type(first_row[2]) is type(expected_targets[0])
    assert type(second_row[2]) is type(expected_targets[1])


@pytest.fixture
def metadata_configuration() -> DatasetConfiguration:
    """Supply the configuration fields used by the metadata encoder."""
    return DatasetConfiguration(
        dataset_id=DatasetId("0123456789ab"),
        input_kind="inline",
        task_kind="regression",
        shape=None,
        schema=InlineDatasetSchema(),
        configuration_source=None,
        floating_precision="float32",
        records=(),
    )


@pytest.mark.parametrize(("shape", "shape_text"), [(None, ""), ((2, 3), "(2, 3)")])
def test_encode_root_dataset_metadata(
    metadata_configuration: DatasetConfiguration,
    shape: tuple[int, ...] | None,
    shape_text: str,
) -> None:
    """Encode all metadata fields as text with UTC time and the contracted shape value."""
    fingerprint = "a" * 64
    metadata = _encode_root_dataset_metadata(
        replace(metadata_configuration, shape=shape),
        version="0.3.0",
        modified_at=datetime(2026, 12, 6, 8, tzinfo=timezone(timedelta(hours=8))),
        original_dataset_sha256=fingerprint,
    )

    assert metadata == {
        "dataset_id": "0123456789ab",
        "storage_schema_version": "1",
        "cocoonet_version": "0.3.0",
        "last_modified_datetime": "2026-12-06T00:00:00+00:00",
        "input_kind": "inline",
        "task_kind": "regression",
        "feature_float_precision": "float32",
        "shape": shape_text,
        "original_dataset_sha256": fingerprint,
    }


def test_encode_root_dataset_metadata_rejects_naive_timestamp(
    metadata_configuration: DatasetConfiguration,
) -> None:
    """Reject timestamps whose UTC conversion would depend on the host."""
    with pytest.raises(ValueError, match="last_modified_datetime must include a timezone"):
        _encode_root_dataset_metadata(
            metadata_configuration,
            version="0.3.0",
            modified_at=datetime(2026, 12, 6),
            original_dataset_sha256="a" * 64,
        )


@pytest.mark.parametrize(
    "features",
    [
        (np.float16(0.1), np.float16(-0.0)),
        (np.float32(0.1), np.float32(-0.0)),
        (np.float64(1.2345678901234567), np.float64(-0.0)),
    ],
)
def test_encode_root_inline_features_round_trips_at_configured_precision(features: FeatureValues) -> None:
    """Preserve feature order and exact scalar values in decimal text."""
    first = SampleRecord(
        sample_id=SampleId("1"),
        sample_label="sample B",
        group="group",
        train_mask=1,
        test_mask=1,
        target=1.0,
        sources=features,
    )
    second = replace(first, sample_id=SampleId("2"), sample_label="sample A")

    header, first_row, second_row = _encode_root_inline_features((first, second), feature_columns=("x1", "x2"))

    assert header == ("sample_id", "x1", "x2")
    assert first_row[0] == "1"
    assert second_row == ("2", *first_row[1:])
    for index, text in zip(range(len(features)), first_row[1:], strict=True):
        value = features[index]
        assert isinstance(text, str)
        assert type(value)(text).tobytes() == value.tobytes()


def test_encode_root_inline_features_rejects_mismatched_width() -> None:
    """Reject feature rows that do not match the worksheet header."""
    sample = SampleRecord(
        sample_id=SampleId("1"),
        sample_label="sample",
        group="group",
        train_mask=1,
        test_mask=1,
        target=1.0,
        sources=(np.float32(1),),
    )

    with pytest.raises(ValueError, match="Inline features for sample '1' must match the feature columns"):
        tuple(_encode_root_inline_features((sample,), feature_columns=("x1", "x2")))


def test_encode_root_original_sources_preserves_associations(tmp_path: Path) -> None:
    """Keep one row per sample and preserve the full timestamp precision."""
    shared = tmp_path / "shared.csv"
    other = tmp_path / "other.csv"
    first_digest = "a" * 64
    second_digest = "b" * 64
    sources = {SampleId("1"): shared, SampleId("2"): other, SampleId("3"): shared}
    source_metadata = {
        shared: (120, 1_000_000_123, first_digest),
        other: (47, 2_987_654_321, second_digest),
    }

    assert tuple(_encode_root_original_sources(sources, source_metadata=source_metadata)) == (
        ("sample_id", "source", "size_bytes", "modified_time", "sha256"),
        ("1", str(shared), 120, "1970-01-01T00:00:01.000000123+00:00", first_digest),
        ("2", str(other), 47, "1970-01-01T00:00:02.987654321+00:00", second_digest),
        ("3", str(shared), 120, "1970-01-01T00:00:01.000000123+00:00", first_digest),
    )


def test_encode_root_original_sources_emits_header_for_in_memory_input() -> None:
    """Represent an in-memory dataset without inventing file provenance."""
    assert tuple(_encode_root_original_sources({}, source_metadata={})) == (
        ("sample_id", "source", "size_bytes", "modified_time", "sha256"),
    )


def test_inspect_original_source_distinguishes_metadata_from_bytes(tmp_path: Path) -> None:
    """Detect changed bytes when file size and modification time are preserved."""
    path = tmp_path / "source.csv"
    path.write_bytes(b"abc")
    original_stat = path.stat()

    metadata, byte_digest = _inspect_original_source(path)
    expected_metadata_digest = sha256(f"3:{original_stat.st_mtime_ns}".encode("ascii")).hexdigest()

    assert metadata == (3, original_stat.st_mtime_ns, expected_metadata_digest)
    assert byte_digest == sha256(b"abc").hexdigest()

    path.write_bytes(b"abd")
    utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    updated_metadata, updated_byte_digest = _inspect_original_source(path)

    assert updated_metadata == metadata
    assert updated_byte_digest == sha256(b"abd").hexdigest()
    assert updated_byte_digest != byte_digest


def test_collect_original_sources_includes_configuration_and_distinct_sample_files(
    tmp_path: Path,
) -> None:
    """Collect all distinct originals in configuration-first source order."""
    configuration = tmp_path / "configuration.csv"
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    configuration.write_bytes(b"configuration")
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    sources = {
        SampleId("1"): second,
        SampleId("2"): first,
        SampleId("3"): second,
        SampleId("4"): configuration,
    }

    inspected = _collect_original_sources(sources, configuration_source=configuration)

    assert list(inspected) == [configuration, second, first]
    assert [entry[0][0] for entry in inspected.values()] == [13, 6, 5]
    assert [entry[1] for entry in inspected.values()] == [
        sha256(b"configuration").hexdigest(),
        sha256(b"second").hexdigest(),
        sha256(b"first").hexdigest(),
    ]


def test_collect_original_sources_accepts_in_memory_inline_input() -> None:
    """Return no file provenance when the input has no original files."""
    assert _collect_original_sources({}, configuration_source=None) == {}


def test_collect_original_sources_deduplicates_configuration_path_alias(tmp_path: Path) -> None:
    """Count one original when an inline sample shares the configuration file."""
    configuration = tmp_path / "input.csv"
    configuration.write_text("sample_label,target_value,x1\noak,1.0,0.25\n", encoding="utf-8")
    alias_parent = tmp_path / "sub"
    alias_parent.mkdir()
    alias = alias_parent / ".." / configuration.name
    work_dir = tmp_path / "managed"
    work_dir.mkdir()
    table = pd.DataFrame({"sample_label": ["oak"], "target_value": [1.0], "x1": [0.25]})
    sources = prepare_dataset_reference(
        table,
        InlineDatasetSchema(feature_columns=("x1",)),
        work_dir=work_dir,
        configuration_source=alias,
    )

    inspected = _collect_original_sources(sources, configuration_source=alias)

    assert list(inspected) == [sources[SampleId("1")]]


def test_derive_file_dataset_id_hashes_count_and_ordered_metadata(tmp_path: Path) -> None:
    """Pin the canonical encoding and verify that paths and byte digests are excluded."""
    configuration = ((13, 1_000_000_123, "a" * 64), "b" * 64)
    sample = ((6, 2_987_654_321, "c" * 64), "d" * 64)
    originals = {
        tmp_path / "configuration.csv": configuration,
        tmp_path / "sample.csv": sample,
    }
    moved_originals = {
        tmp_path / "moved" / "configuration.csv": (configuration[0], "e" * 64),
        tmp_path / "moved" / "sample.csv": (sample[0], "f" * 64),
    }

    expected_id = DatasetId(sha256(b"2\n13:1000000123\n6:2987654321\n").hexdigest()[:12])

    assert _derive_file_dataset_id(originals) == expected_id
    assert _derive_file_dataset_id(moved_originals) == expected_id
    assert _derive_file_dataset_id(dict(reversed(originals.items()))) != expected_id


def test_derive_file_dataset_id_rejects_missing_originals() -> None:
    """Reject file-based identity derivation when there is no original file."""
    with pytest.raises(ValueError, match="must have at least one original file"):
        _derive_file_dataset_id({})


def test_fingerprint_original_dataset_includes_file_content(tmp_path: Path) -> None:
    """Include byte changes even when file sizes and timestamps stay fixed."""
    configuration = tmp_path / "configuration.csv"
    sample = tmp_path / "sample.csv"
    originals = {
        configuration: ((13, 1_000_000_123, "a" * 64), "b" * 64),
        sample: ((6, 2_987_654_321, "c" * 64), "d" * 64),
    }
    changed = {**originals, sample: (originals[sample][0], "e" * 64)}
    expected = sha256(
        (f"file:13:1000000123:{'b' * 64}\n" f"file:6:2987654321:{'d' * 64}\n").encode("ascii")
    ).hexdigest()

    assert _fingerprint_original_dataset(originals) == expected
    assert _fingerprint_original_dataset(changed) != expected


def test_fingerprint_original_dataset_includes_python_table(tmp_path: Path) -> None:
    """Include canonical Python-table values with or without file-backed samples."""
    table_digest = "a" * 64
    table_bytes = f"table:{table_digest}\n".encode("ascii")
    sample = tmp_path / "sample.csv"
    originals = {sample: ((6, 2_987_654_321, "b" * 64), "c" * 64)}
    file_bytes = f"file:6:2987654321:{'c' * 64}\n".encode("ascii")

    assert _fingerprint_original_dataset({}, canonical_table_sha256=table_digest) == sha256(table_bytes).hexdigest()
    assert (
        _fingerprint_original_dataset(originals, canonical_table_sha256=table_digest)
        == sha256(table_bytes + file_bytes).hexdigest()
    )


def test_fingerprint_original_dataset_rejects_missing_inputs() -> None:
    """Reject a fingerprint request without any source data."""
    with pytest.raises(ValueError, match="requires at least one original input"):
        _fingerprint_original_dataset({})


def test_fingerprint_canonical_python_table_uses_columns_and_ordered_values() -> None:
    """Hash the canonical cells and ignore pandas index labels."""
    table = pd.DataFrame(
        {
            "sample_label": ["oak", "pine"],
            "target_value": [1.0, 2.0],
            "x1": np.array([0.25, -0.0], dtype=np.float32),
        },
        index=[12, 4],
    )
    expected = sha256(
        b'["sample_label","target_value","x1"]\n' b'["oak",1.0,0.25]\n' b'["pine",2.0,-0.0]\n'
    ).hexdigest()

    assert _fingerprint_canonical_python_table(table) == expected
    assert _fingerprint_canonical_python_table(table.reset_index(drop=True)) == expected
    assert _fingerprint_canonical_python_table(table.iloc[::-1]) != expected


def test_fingerprint_canonical_python_table_preserves_distinct_float64_values() -> None:
    """Distinguish adjacent values at the configured float64 precision."""
    table = pd.DataFrame({"sample_label": ["oak"], "target_value": [1.0], "x1": [1.0]})
    changed = table.assign(x1=[np.nextafter(1.0, 2.0)])

    assert _fingerprint_canonical_python_table(changed) != _fingerprint_canonical_python_table(table)


@pytest.mark.parametrize(
    "features",
    [
        pd.Series([1, 2], dtype="Int64"),
        pd.Series([1.0, 2.0], dtype="Float32"),
        pd.Series([np.int64(1), np.float32(2)], dtype="object"),
    ],
)
def test_fingerprint_canonical_python_table_after_standardization(features: pd.Series) -> None:
    """Hash equivalent feature values consistently after source standardization."""
    raw = pd.DataFrame(
        {
            "sample_label": ["oak", "pine"],
            "target_value": [1.0, 2.0],
            "x1": features,
        }
    )
    ordinary = raw.assign(x1=[1.0, 2.0])
    normalized, _ = standardize_dataset_source(raw, input_kind="inline", task_kind="regression")
    expected, _ = standardize_dataset_source(ordinary, input_kind="inline", task_kind="regression")

    assert _fingerprint_canonical_python_table(normalized) == _fingerprint_canonical_python_table(expected)


def test_derive_dataset_identity_uses_file_metadata_id(tmp_path: Path) -> None:
    """Keep the original file-based ID when file content changes."""
    path = tmp_path / "configuration.csv"
    metadata = (13, 1_000_000_123, "a" * 64)
    originals = {path: (metadata, "b" * 64)}
    changed = {path: (metadata, "c" * 64)}

    dataset_id, fingerprint = _derive_dataset_identity(originals)
    changed_id, changed_fingerprint = _derive_dataset_identity(changed)

    assert dataset_id == changed_id == _derive_file_dataset_id(originals)
    assert fingerprint == _fingerprint_original_dataset(originals)
    assert changed_fingerprint == _fingerprint_original_dataset(changed)
    assert fingerprint != changed_fingerprint


@pytest.mark.parametrize("file_backed", [False, True])
def test_derive_dataset_identity_uses_full_fingerprint_for_python_table(
    tmp_path: Path,
    file_backed: bool,
) -> None:
    """Apply the Python-table ID rule to inline and file-backed samples."""
    if file_backed:
        table = pd.DataFrame({"sample_label": ["oak"], "target_value": [1.0], "path": ["oak.npy"]})
        originals = {tmp_path / "oak.npy": ((6, 2_987_654_321, "a" * 64), "b" * 64)}
    else:
        table = pd.DataFrame({"sample_label": ["oak"], "target_value": [1.0], "x1": [0.25]})
        originals = {}

    dataset_id, fingerprint = _derive_dataset_identity(originals, python_table=table)

    expected = _fingerprint_original_dataset(
        originals,
        canonical_table_sha256=_fingerprint_canonical_python_table(table),
    )
    assert fingerprint == expected
    assert dataset_id == DatasetId(expected[:12])


@pytest.mark.parametrize("source_kind", ["inline-python", "inline-file", "file"])
def test_write_root_dataset_reference_parquet(
    tmp_path: Path,
    metadata_configuration: DatasetConfiguration,
    source_kind: str,
) -> None:
    """Write typed sample rows, associated provenance, and root file metadata."""
    python_input = source_kind == "inline-python"
    file_input = source_kind == "file"
    configuration_source = None if python_input else tmp_path / "input.csv"
    first_path = tmp_path / "first.npy"
    second_path = tmp_path / "second.npy"

    first = SampleRecord(
        sample_id=SampleId("2"),
        sample_label="=oak",
        group="woods",
        train_mask=1,
        test_mask=0,
        target=0.25 if python_input else "#N/A",
        sources=str(first_path) if file_input else (np.float32(0.25),),
    )
    second = replace(
        first,
        sample_id=SampleId("1"),
        sample_label="pine",
        train_mask=0,
        test_mask=1,
        target=1.5 if python_input else "pine",
        sources=str(second_path) if file_input else (np.float32(0.5),),
    )
    configuration = replace(
        metadata_configuration,
        input_kind="file" if file_input else "inline",
        task_kind="regression" if python_input else "classification",
        schema=FileDatasetSchema() if file_input else InlineDatasetSchema(feature_columns=("x1",)),
        configuration_source=configuration_source,
        records=(first, second),
    )

    sources: dict[SampleId, Path] = {}
    if file_input:
        sources = {second.sample_id: second_path, first.sample_id: first_path}
    elif configuration_source is not None:
        sources = {second.sample_id: configuration_source, first.sample_id: configuration_source}

    source_metadata = {
        path: (size, 1_000_000_123, "b" * 64) for size, path in enumerate(dict.fromkeys(sources.values()), start=12)
    }
    with BytesIO() as destination:
        _write_root_dataset_reference_parquet(
            destination,
            configuration,
            sources=sources,
            source_metadata=source_metadata,
            original_dataset_sha256="a" * 64,
            version="0.3.0",
            modified_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
        )
        destination.seek(0)
        table = pq.ParquetFile(destination).read()

    expected_columns = [
        "sample_id",
        "sample_label",
        "target",
        "group",
        "train_mask",
        "test_mask",
        "source",
        "original_sources",
    ]
    if python_input:
        expected_columns.append("inline_features")
    assert table.column_names == expected_columns
    assert table.schema.field("target").type == (pa.float64() if python_input else pa.string())
    assert table.schema.field("source").type == pa.string()
    assert table.schema.field("train_mask").type == table.schema.field("test_mask").type == pa.int8()
    assert table.schema.field("original_sources").type == pa.struct(
        [
            pa.field("source", pa.string()),
            pa.field("size_bytes", pa.int64()),
            pa.field("modified_time", pa.string()),
            pa.field("sha256", pa.string()),
        ]
    )

    metadata = table.schema.metadata
    assert metadata is not None
    assert metadata[b"dataset_id"] == b"0123456789ab"
    assert metadata[b"shape"] == b""
    assert metadata[b"original_dataset_sha256"] == b"a" * 64

    rows = table.to_pylist()
    assert [row["sample_id"] for row in rows] == ["2", "1"]
    assert [row["sample_label"] for row in rows] == ["=oak", "pine"]
    assert [row["target"] for row in rows] == [first.target, second.target]
    assert [(row["train_mask"], row["test_mask"]) for row in rows] == [(1, 0), (0, 1)]

    if python_input:
        assert table.schema.field("inline_features").type == pa.struct([pa.field("x1", pa.string())])
        assert [row["inline_features"] for row in rows] == [{"x1": "2.5e-01"}, {"x1": "5e-01"}]
        assert all(row["source"] is None and row["original_sources"] is None for row in rows)
    else:
        for row, sample in zip(rows, configuration.records, strict=True):
            path = sources[sample.sample_id]
            assert row["source"] == str(path)
            assert row["original_sources"] == {
                "source": str(path),
                "size_bytes": source_metadata[path][0],
                "modified_time": "1970-01-01T00:00:01.000000123+00:00",
                "sha256": "b" * 64,
            }


def test_publish_root_dataset_reference(
    tmp_path: Path,
    metadata_configuration: DatasetConfiguration,
) -> None:
    """Publish a readable reference and consume the staging file."""
    path = tmp_path / "root_data_reference.parquet"
    configuration = replace(
        metadata_configuration,
        schema=InlineDatasetSchema(feature_columns=("x1",)),
        records=(
            SampleRecord(
                sample_id=SampleId("1"),
                sample_label="oak",
                group="woods",
                train_mask=1,
                test_mask=1,
                target=1.5,
                sources=(np.float32(0.25),),
            ),
        ),
    )

    _publish_root_dataset_reference(
        path, configuration, sources={}, source_metadata={}, original_dataset_sha256="a" * 64
    )

    loaded = _load_root_dataset_reference(path)
    assert loaded.samples == ((SampleId("1"), "oak", 1.5, "woods", 1, 1, None),)
    assert loaded.inline_features == {SampleId("1"): (np.float32(0.25),)}
    assert not path.with_suffix(".parquet.partial").exists()


@pytest.mark.parametrize("occupied_stage", [False, True])
def test_publish_root_dataset_reference_preserves_occupied_paths(
    tmp_path: Path,
    metadata_configuration: DatasetConfiguration,
    occupied_stage: bool,
) -> None:
    """Refuse an occupied destination or stage while preserving its bytes."""
    path = tmp_path / "root_data_reference.parquet"
    staging = path.with_suffix(".parquet.partial")
    occupied = staging if occupied_stage else path
    occupied.write_bytes(b"existing content")

    if occupied_stage:
        with pytest.raises(FileExistsError):
            _publish_root_dataset_reference(
                path, metadata_configuration, sources={}, source_metadata={}, original_dataset_sha256="a" * 64
            )
        assert not path.exists()
    else:
        with pytest.raises(ValueError, match="already exists"):
            _publish_root_dataset_reference(
                path, metadata_configuration, sources={}, source_metadata={}, original_dataset_sha256="a" * 64
            )
        assert not staging.exists()

    assert occupied.read_bytes() == b"existing content"


@pytest.mark.parametrize("fail_encoding", [False, True])
def test_publish_root_dataset_reference_replaces_only_after_encoding(
    tmp_path: Path,
    metadata_configuration: DatasetConfiguration,
    fail_encoding: bool,
) -> None:
    """Replace the reference on success and preserve its bytes on encoding failure."""
    path = tmp_path / "root_data_reference.parquet"
    sample = SampleRecord(
        sample_id=SampleId("1"),
        sample_label="oak",
        group="woods",
        train_mask=1,
        test_mask=1,
        target=1.5,
        sources=(np.float32(0.25),),
    )
    configuration = replace(
        metadata_configuration,
        schema=InlineDatasetSchema(feature_columns=("x1",)),
        records=(sample,),
    )
    _publish_root_dataset_reference(
        path, configuration, sources={}, source_metadata={}, original_dataset_sha256="a" * 64
    )
    original_bytes = path.read_bytes()
    candidate = replace(
        configuration,
        schema=InlineDatasetSchema(feature_columns=("x1", "x2") if fail_encoding else ("x1",)),
        records=(replace(sample, sample_label="pine"),),
    )

    if fail_encoding:
        with pytest.raises(ValueError, match="Inline features for sample '1' must match the feature columns"):
            _publish_root_dataset_reference(
                path, candidate, sources={}, source_metadata={}, original_dataset_sha256="b" * 64, replace=True
            )
        assert path.read_bytes() == original_bytes
    else:
        _publish_root_dataset_reference(
            path, candidate, sources={}, source_metadata={}, original_dataset_sha256="b" * 64, replace=True
        )
        loaded = _load_root_dataset_reference(path)
        assert loaded.samples[0][1] == "pine"

    assert not path.with_suffix(".parquet.partial").exists()


def test_publish_root_dataset_reference_rejects_workbook_path(
    tmp_path: Path,
    metadata_configuration: DatasetConfiguration,
) -> None:
    """Reject a workbook destination before claiming a staging file."""
    path = tmp_path / "root_data_reference.xlsx"

    with pytest.raises(ValueError, match=r"must use the '\.parquet' suffix"):
        _publish_root_dataset_reference(
            path, metadata_configuration, sources={}, source_metadata={}, original_dataset_sha256="a" * 64
        )

    assert not path.exists()
    assert not path.with_suffix(".xlsx.partial").exists()


@pytest.fixture
def encoded_root_metadata(
    metadata_configuration: DatasetConfiguration,
) -> tuple[tuple[str, str], ...]:
    """Supply worksheet metadata rows for the existing decoder tests."""
    metadata = _encode_root_dataset_metadata(
        metadata_configuration,
        version="0.3.0",
        modified_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
        original_dataset_sha256="a" * 64,
    )
    return (("field", "value"), *metadata.items())


@pytest.mark.parametrize("blank_shape", [("shape",), ("shape", None)])
def test_decode_root_dataset_metadata_accepts_blank_shape(
    encoded_root_metadata: tuple[tuple[str, str | None], ...],
    blank_shape: tuple[object, ...],
) -> None:
    """Decode both explicit and omitted trailing blank shape cells."""
    header, *rows = encoded_root_metadata
    decoded = _decode_root_dataset_metadata(header, (*rows[:-2], blank_shape, rows[-1]), expected_version="0.3.0")
    expected = dict(rows)
    expected["shape"] = ""

    assert decoded == expected


@pytest.mark.parametrize(
    ("row_index", "replacement", "message"),
    [
        (1, ("storage_schema_version", "2"), "storage_schema_version"),
        (2, ("cocoonet_version", "0.2.0"), "cocoonet_version"),
        (4, ("task_kind", "inline"), "unique known field"),
        (4, ("unexpected", "inline"), "unique known field"),
        (4, ("input_kind", None), "valid text value"),
    ],
)
def test_decode_root_dataset_metadata_rejects_invalid_rows(
    encoded_root_metadata: tuple[tuple[str, str | None], ...],
    row_index: int,
    replacement: tuple[object, ...],
    message: str,
) -> None:
    """Reject incompatible versions, duplicate fields, and malformed values."""
    header = encoded_root_metadata[0]
    rows: list[tuple[object, ...]] = list(encoded_root_metadata[1:])
    rows[row_index] = replacement

    with pytest.raises(ValueError, match=message):
        _decode_root_dataset_metadata(header, tuple(rows), expected_version="0.3.0")


@pytest.mark.parametrize(
    ("settings", "expected_shape"),
    [
        (("inline", "regression", "float32", ""), None),
        (("inline", "classification", "float16", "(3,)"), (3,)),
        (("file", "classification", "float64", "(2, 3)"), (2, 3)),
    ],
)
def test_decode_root_dataset_settings(
    settings: tuple[str, str, str, str],
    expected_shape: tuple[int, ...] | None,
) -> None:
    """Restore supported dataset settings and positive shape dimensions."""
    input_kind, task_kind, precision, shape_text = settings

    assert _decode_root_dataset_settings(
        {
            "input_kind": input_kind,
            "task_kind": task_kind,
            "feature_float_precision": precision,
            "shape": shape_text,
        }
    ) == (input_kind, task_kind, precision, expected_shape)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"input_kind": "other"}, "input_kind"),
        ({"task_kind": "other"}, "task_kind"),
        ({"feature_float_precision": "int32"}, "feature_float_precision"),
        ({"shape": "(0,)"}, "Shape dimensions must be positive integers"),
        ({"input_kind": "file"}, "shape is required for file-backed input"),
    ],
)
def test_decode_root_dataset_settings_rejects_invalid_values(
    overrides: dict[str, str],
    message: str,
) -> None:
    """Reject unsupported settings, invalid dimensions, and missing file shapes."""
    metadata = {
        "input_kind": "inline",
        "task_kind": "regression",
        "feature_float_precision": "float32",
        "shape": "",
    }
    metadata.update(overrides)

    with pytest.raises(ValueError, match=message):
        _decode_root_dataset_settings(metadata)


@pytest.mark.parametrize("scalar_type", [np.float16, np.float32, np.float64])
def test_decode_root_inline_features_at_configured_precision[Scalar: (np.float16, np.float32, np.float64)](
    scalar_type: type[Scalar],
) -> None:
    """Recover sample order, scalar precision, and signed zero."""
    first, second = SampleId("1"), SampleId("2")

    columns, decoded = _decode_root_inline_features(
        ("sample_id", "x1", "x2"),
        (("1", "2.5e-01", "-0e+00"), ("2", "1.5e+00", "2e+00")),
        sample_ids=(first, second),
        scalar_type=scalar_type,
    )

    assert columns == ("x1", "x2")
    assert list(decoded) == [first, second]
    assert decoded[first] == (scalar_type(0.25), scalar_type(-0.0))
    assert decoded[second] == (scalar_type(1.5), scalar_type(2.0))
    assert all(type(value) is scalar_type for features in decoded.values() for value in features)
    assert decoded[first][1].tobytes() == scalar_type(-0.0).tobytes()


@pytest.mark.parametrize(
    ("header", "rows", "message"),
    [
        (("sample_id", "x2"), (("1", "1"),), "consecutive x columns"),
        (("sample_id", "x1"), (), "one row per sample"),
        (("sample_id", "x1"), (("2", "1"),), "must match sample '1'"),
        (("sample_id", "x1"), (("1", "1", "2"),), "feature columns"),
        (("sample_id", "x1"), (("1", 1.0),), "must contain decimal text"),
        (("sample_id", "x1"), (("1", "invalid"),), "invalid decimal text"),
    ],
)
def test_decode_root_inline_features_rejects_malformed_rows(
    header: tuple[object, ...],
    rows: tuple[tuple[object, ...], ...],
    message: str,
) -> None:
    """Reject malformed feature layout and values before registration."""
    with pytest.raises(ValueError, match=message):
        _decode_root_inline_features(header, rows, sample_ids=(SampleId("1"),), scalar_type=np.float32)


@pytest.mark.filterwarnings("error:overflow encountered in cast:RuntimeWarning")
@pytest.mark.parametrize(
    ("value", "message"),
    [
        (1.0, "must contain decimal text"),
        ("invalid", "contains invalid decimal text"),
        ("nan", "contains an explicit NaN or infinity"),
        ("inf", "contains an explicit NaN or infinity"),
        (" -Infinity ", "contains an explicit NaN or infinity"),
        ("65520", "overflows the configured precision"),
        ("1e1000", "overflows the configured precision"),
    ],
)
def test_decode_root_inline_features_reports_the_invalid_row(value: float | str, message: str) -> None:
    """Locate a bad feature after bulk conversion or validation fails."""
    with pytest.raises(ValueError, match=f"Inline feature row 3 {message}"):
        _decode_root_inline_features(
            ("sample_id", "x1", "x2"),
            (("1", "65505", "-0e+00"), ("2", "1.25e-01", value)),
            sample_ids=(SampleId("1"), SampleId("2")),
            scalar_type=np.float16,
        )


def test_decode_root_original_sources_round_trips_shared_path(tmp_path: Path) -> None:
    """Recover nanosecond metadata for a file referenced by two samples."""
    path = tmp_path / "source.csv"
    sources = {SampleId("1"): path, SampleId("2"): path}
    digest = sha256(b"12:1000000123").hexdigest()
    metadata = {path: (12, 1_000_000_123, digest)}
    header, *rows = _encode_root_original_sources(sources, source_metadata=metadata)

    assert _decode_root_original_sources(header, tuple(rows), sources=sources) == metadata
    assert _decode_root_original_sources(header, (), sources={}) == {}


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        (1, "other.csv", "must match the path"),
        (2, True, "nonnegative integer size"),
        (3, "1970-01-01T00:00:01.000000123+01:00", "UTC ISO 8601 timestamp"),
        (4, "0" * 64, "mismatched metadata digest"),
    ],
)
def test_decode_root_original_sources_rejects_malformed_rows(
    tmp_path: Path,
    column: int,
    value: object,
    message: str,
) -> None:
    """Reject invalid associations, sizes, timestamps, and digests."""
    path = tmp_path / "source.csv"
    sources = {SampleId("1"): path}
    digest = sha256(b"12:1000000123").hexdigest()
    header, row = _encode_root_original_sources(sources, source_metadata={path: (12, 1_000_000_123, digest)})
    changed = (*row[:column], value, *row[column + 1 :])

    with pytest.raises(ValueError, match=message):
        _decode_root_original_sources(header, (changed,), sources=sources)


def test_decode_root_dataset_samples_recovers_text_and_blank_cells() -> None:
    """Preserve text targets and recover empty text and omitted source cells."""
    header = ("sample_id", "sample_label", "target", "group", "train_mask", "test_mask", "source")
    rows = (("1", "=oak", "#N/A", "woods", 1, 0), ("2", None, None, None, 0, 1, None))

    assert _decode_root_dataset_samples(header, rows, task_kind="classification") == (
        (SampleId("1"), "=oak", "#N/A", "woods", 1, 0, None),
        (SampleId("2"), "", "", "", 0, 1, None),
    )


def test_decode_root_dataset_samples_restores_numeric_target_and_path(tmp_path: Path) -> None:
    """Restore a numeric regression target and its physical source path."""
    header = ("sample_id", "sample_label", "target", "group", "train_mask", "test_mask", "source")
    source = tmp_path / "source.npy"
    rows = (("1", "oak", 2, "woods", 1, 1, str(source)),)

    (sample,) = _decode_root_dataset_samples(header, rows, task_kind="regression")

    assert sample == (SampleId("1"), "oak", 2.0, "woods", 1, 1, source)
    assert type(sample[2]) is float


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (("2", "oak", 1.0, "woods", 1, 1), "must match sample '1'"),
        (("1", "oak", 1.0, "woods", 1, 1, None, "extra"), "and the header"),
        (("1", "oak", 1.0, "woods", True, 1), "integer masks 0 or 1"),
        (("1", "oak", 1.0, "woods", 1, 2), "integer masks 0 or 1"),
        (("1", "oak", 1.0, "woods", 1, 1, 7), "text source or a blank source"),
        (("1", "oak", "1.0", "woods", 1, 1), "invalid regression target"),
        (("1", "oak", float("inf"), "woods", 1, 1), "invalid regression target"),
    ],
)
def test_decode_root_dataset_samples_rejects_malformed_rows(
    row: tuple[object, ...],
    message: str,
) -> None:
    """Reject invalid sample order, row width, masks, source cells, and targets."""
    header = ("sample_id", "sample_label", "target", "group", "train_mask", "test_mask", "source")

    with pytest.raises(ValueError, match=message):
        _decode_root_dataset_samples(header, (row,), task_kind="regression")


def test_decode_root_dataset_identity_preserves_saved_values(
    encoded_root_metadata: tuple[tuple[str, str | None], ...],
) -> None:
    """Recover the saved ID and fingerprint from encoder-produced metadata."""
    header, *rows = encoded_root_metadata
    metadata = _decode_root_dataset_metadata(header, tuple(rows), expected_version="0.3.0")

    assert _decode_root_dataset_identity(metadata) == (DatasetId("0123456789ab"), "a" * 64)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("dataset_id", "0123456789AB", "dataset_id must be exactly 12 lowercase hexadecimal characters"),
        ("original_dataset_sha256", "a" * 63, "original_dataset_sha256 must contain 64"),
        ("last_modified_datetime", "invalid", "last_modified_datetime must be an ISO 8601 timestamp"),
        ("last_modified_datetime", "2026-12-06T00:00:00", "last_modified_datetime must include a timezone"),
    ],
)
def test_decode_root_dataset_identity_rejects_invalid_values(
    encoded_root_metadata: tuple[tuple[str, str | None], ...],
    field: str,
    value: str,
    message: str,
) -> None:
    """Reject malformed identity, fingerprint, and timestamp values."""
    header, *rows = encoded_root_metadata
    metadata = _decode_root_dataset_metadata(header, tuple(rows), expected_version="0.3.0")
    metadata[field] = value

    with pytest.raises(ValueError, match=message):
        _decode_root_dataset_identity(metadata)


@pytest.mark.parametrize(
    ("invalid", "expected_error"),
    [
        (None, None),
        ("metadata", "exactly nine fields"),
        ("column_order", "invalid column names or order"),
        ("missing_column", "invalid column names or order"),
        ("source_type", "invalid sample or original-source column types"),
        ("feature_type", "must contain consecutive text fields"),
        ("null_label", "null values in required columns"),
    ],
)
def test_read_root_dataset_reference_parquet(
    tmp_path: Path,
    metadata_configuration: DatasetConfiguration,
    invalid: str | None,
    expected_error: str | None,
) -> None:
    """Accept the writer's layout and reject malformed Parquet metadata and columns."""
    sample = SampleRecord(
        sample_id=SampleId("1"),
        sample_label="oak",
        group="woods",
        train_mask=1,
        test_mask=0,
        target=1.5,
        sources=(np.float32(0.25),),
    )
    configuration = replace(
        metadata_configuration,
        schema=InlineDatasetSchema(feature_columns=("x1",)),
        records=(sample,),
    )
    path = tmp_path / "root_data_reference.parquet"
    with path.open("wb") as stream:
        _write_root_dataset_reference_parquet(
            stream,
            configuration,
            sources={},
            source_metadata={},
            original_dataset_sha256="a" * 64,
            version=current_compatibility_metadata().cocoonet_version,
            modified_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
        )

    if expected_error is None:
        table, metadata = _read_root_dataset_reference_parquet(path)
        assert metadata["dataset_id"] == configuration.dataset_id
        assert metadata["shape"] == ""
        assert table["sample_id"].to_pylist() == ["1"]
        assert table["original_sources"].to_pylist() == [None]
        assert table["inline_features"].to_pylist() == [{"x1": "2.5e-01"}]
        return

    with pq.ParquetFile(path) as parquet:
        table = parquet.read()

    match invalid:
        case "metadata":
            table = table.replace_schema_metadata(None)
        case "column_order":
            names = table.column_names
            table = table.select([names[1], names[0], *names[2:]])
        case "missing_column":
            table = table.drop_columns(["original_sources"])
        case "source_type":
            table = table.set_column(7, "original_sources", pa.array([None], type=pa.string()))
        case "feature_type":
            table = table.set_column(8, "inline_features", pa.array([{"x2": "0.25"}]))
        case "null_label":
            table = table.set_column(1, "sample_label", pa.array([None], type=pa.string()))

    pq.write_table(table, path)
    with pytest.raises(ValueError, match=expected_error):
        _read_root_dataset_reference_parquet(path)


@pytest.mark.parametrize(
    ("source_kind", "invalid", "expected_error"),
    [
        ("inline-python", None, None),
        ("inline-file", None, None),
        ("file", None, None),
        ("inline-python", "features", "inline_features column is required"),
        ("inline-python", "decimal", "invalid decimal text"),
        ("file", "provenance", "mismatched metadata digest"),
    ],
)
def test_load_root_dataset_reference_parquet(
    tmp_path: Path,
    metadata_configuration: DatasetConfiguration,
    source_kind: str,
    invalid: str | None,
    expected_error: str | None,
) -> None:
    """Recover saved samples and reject inconsistent features or provenance."""
    python_input = source_kind == "inline-python"
    file_input = source_kind == "file"
    configuration_source = None if python_input else tmp_path / "input.csv"
    file_source = tmp_path / "source.npy"
    saved_source = file_source if file_input else configuration_source
    sample_id = SampleId("1")
    sample = SampleRecord(
        sample_id=sample_id,
        sample_label="oak",
        group="woods",
        train_mask=1,
        test_mask=0,
        target=1.5,
        sources=str(file_source) if file_input else (np.float32(0.25),),
    )
    configuration = replace(
        metadata_configuration,
        input_kind="file" if file_input else "inline",
        schema=FileDatasetSchema() if file_input else InlineDatasetSchema(feature_columns=("x1",)),
        configuration_source=configuration_source,
        shape=(1,),
        records=(sample,),
    )
    digest = sha256(b"12:1000000123").hexdigest()
    sources = {} if saved_source is None else {sample_id: saved_source}
    source_metadata = {} if saved_source is None else {saved_source: (12, 1_000_000_123, digest)}
    path = tmp_path / "root_data_reference.parquet"

    with path.open("wb") as stream:
        _write_root_dataset_reference_parquet(
            stream,
            configuration,
            sources=sources,
            source_metadata=source_metadata,
            original_dataset_sha256="a" * 64,
            version=current_compatibility_metadata().cocoonet_version,
            modified_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
        )

    if expected_error is not None:
        with pq.ParquetFile(path) as parquet:
            table = parquet.read()
        match invalid:
            case "features":
                table = table.drop_columns(["inline_features"])
            case "decimal":
                feature_type = table.schema.field("inline_features").type
                table = table.set_column(8, "inline_features", pa.array([{"x1": "invalid"}], type=feature_type))
            case "provenance":
                original = table["original_sources"].to_pylist()[0]
                original["sha256"] = "b" * 64
                original_type = table.schema.field("original_sources").type
                table = table.set_column(7, "original_sources", pa.array([original], type=original_type))
        pq.write_table(table, path)

        with pytest.raises(ValueError, match=expected_error):
            _load_root_dataset_reference(path)
        return

    loaded = _load_root_dataset_reference(path)

    assert loaded.dataset_id == configuration.dataset_id
    assert loaded.original_dataset_sha256 == "a" * 64
    assert loaded.input_kind == configuration.input_kind
    assert loaded.task_kind == "regression"
    assert loaded.floating_precision == "float32"
    assert loaded.shape == (1,)
    assert loaded.samples == ((sample_id, "oak", 1.5, "woods", 1, 0, saved_source),)
    assert loaded.original_sources == source_metadata
    assert loaded.inline_feature_columns == (("x1",) if python_input else ())
    if python_input:
        assert loaded.inline_features == {sample_id: (np.float32(0.25),)}
        assert type(loaded.inline_features[sample_id][0]) is np.float32
    else:
        assert loaded.inline_features == {}


@pytest.mark.parametrize("file_backed", [False, True])
def test_load_root_dataset_reference_recovers_saved_contents(
    tmp_path: Path,
    metadata_configuration: DatasetConfiguration,
    file_backed: bool,
) -> None:
    """Recover inline and file-backed records and provenance from Parquet."""
    sample_id = SampleId("1")
    source = tmp_path / "source.npy"
    sample = SampleRecord(
        sample_id=sample_id,
        sample_label="oak",
        group="woods",
        train_mask=1,
        test_mask=0,
        target=1.5,
        sources="source.npy" if file_backed else (np.float32(0.25),),
    )
    configuration = replace(
        metadata_configuration,
        input_kind="file" if file_backed else "inline",
        schema=FileDatasetSchema() if file_backed else InlineDatasetSchema(feature_columns=("x1",)),
        shape=(1,),
        records=(sample,),
    )
    digest = sha256(b"12:1000000123").hexdigest()
    sources = {sample_id: source} if file_backed else {}
    source_metadata = {source: (12, 1_000_000_123, digest)} if file_backed else {}
    path = tmp_path / "root_data_reference.parquet"
    _publish_root_dataset_reference(
        path,
        configuration,
        sources=sources,
        source_metadata=source_metadata,
        original_dataset_sha256="a" * 64,
    )

    loaded = _load_root_dataset_reference(path)

    assert loaded.dataset_id == configuration.dataset_id
    assert loaded.original_dataset_sha256 == "a" * 64
    assert loaded.input_kind == configuration.input_kind
    assert loaded.task_kind == "regression"
    assert loaded.floating_precision == "float32"
    assert loaded.shape == (1,)
    assert loaded.samples == ((sample_id, "oak", 1.5, "woods", 1, 0, source if file_backed else None),)
    assert loaded.original_sources == source_metadata
    assert loaded.inline_feature_columns == (() if file_backed else ("x1",))
    if file_backed:
        assert loaded.inline_features == {}
    else:
        assert loaded.inline_features == {sample_id: (np.float32(0.25),)}
        assert type(loaded.inline_features[sample_id][0]) is np.float32


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("sample_label", "Duplicate sample_label 'oak'"),
        ("shape", "Inline dataset shape must match the number of feature columns"),
    ],
)
def test_load_root_dataset_reference_rejects_inconsistent_inline_parquet(
    tmp_path: Path, field: str, message: str
) -> None:
    """Reject duplicate saved labels and an incompatible saved inline shape."""
    source = pd.DataFrame({"sample_label": ["oak", "pine"], "target_value": [1.0, 2.0], "x1": [0.25, 0.5]})
    configuration, sources, metadata, fingerprint = _prepare_root_dataset_registration(
        source,
        work_dir=tmp_path / "managed",
        input_kind="inline",
        task_kind="regression",
        shape=(1,),
        floating_precision="float32",
    )
    path = tmp_path / "root_data_reference.parquet"
    _publish_root_dataset_reference(
        path, configuration, sources=sources, source_metadata=metadata, original_dataset_sha256=fingerprint
    )

    with pq.ParquetFile(path) as parquet:
        table = parquet.read()

    if field == "sample_label":
        table = table.set_column(1, "sample_label", pa.array(["oak", "oak"], type=pa.string()))
    else:
        saved_metadata = dict(table.schema.metadata or {})
        saved_metadata[b"shape"] = b"(2,)"
        table = table.replace_schema_metadata(saved_metadata)
    pq.write_table(table, path)

    with pytest.raises(ValueError, match=message):
        _load_root_dataset_reference(path)


def test_prepare_root_dataset_registration_for_inline_python_table(tmp_path: Path) -> None:
    """Prepare inline records and identity without creating a workbook."""
    table = pd.DataFrame({"sample_label": ["oak"], "target_value": [1.5], "x1": [0.25]})
    work_dir = tmp_path / "managed"

    configuration, sources, metadata, fingerprint = _prepare_root_dataset_registration(
        table,
        work_dir=work_dir,
        input_kind="inline",
        task_kind="regression",
        shape=(1,),
        floating_precision="float32",
    )

    assert configuration.dataset_id == DatasetId(fingerprint[:12])
    assert configuration.configuration_source is None
    assert configuration.shape == (1,)
    assert configuration.records == (
        SampleRecord(
            sample_id=SampleId("1"),
            sample_label="oak",
            group="oak",
            train_mask=1,
            test_mask=1,
            target=1.5,
            sources=(np.float32(0.25),),
        ),
    )
    assert sources == {}
    assert metadata == {}
    assert not work_dir.exists()


def test_prepare_root_dataset_registration_for_shared_npz_source(tmp_path: Path) -> None:
    """Resolve a shared archive and validate both selected sample keys."""
    configuration_source = tmp_path / "dataset.csv"
    archive_path = tmp_path / "samples.npz"
    configuration_source.write_text(
        "sample_label,target_value,path\noak,1.5,samples.npz\npine,2.5,samples.npz\n",
        encoding="utf-8",
    )
    np.savez(archive_path, pine=np.ones((2, 3)), oak=np.zeros((2, 3)))
    work_dir = tmp_path / "managed"

    configuration, sources, metadata, fingerprint = _prepare_root_dataset_registration(
        configuration_source,
        work_dir=work_dir,
        input_kind="file",
        task_kind="regression",
        shape=(2, 3),
        floating_precision="float32",
    )

    resolved_configuration = configuration_source.resolve()
    resolved_archive = archive_path.resolve()
    assert configuration.configuration_source == resolved_configuration
    assert configuration.shape == (2, 3)
    assert tuple(record.sample_label for record in configuration.records) == ("oak", "pine")
    assert tuple(record.sources for record in configuration.records) == ("1/samples.npz", "1/samples.npz")
    assert sources == {SampleId("1"): resolved_archive, SampleId("2"): resolved_archive}
    assert list(metadata) == [resolved_configuration, resolved_archive]
    assert len(fingerprint) == 64
    assert not work_dir.exists()


def test_prepare_root_dataset_registration_rejects_missing_npz_key(tmp_path: Path) -> None:
    """Reject a sample label that does not select an array in its archive."""
    archive_path = tmp_path / "samples.npz"
    np.savez(archive_path, pine=np.zeros((2, 3)))
    table = pd.DataFrame({"sample_label": ["oak"], "target_value": [1.5], "path": [str(archive_path)]})
    work_dir = tmp_path / "managed"

    with pytest.raises(ValueError, match="sample '1' has no array key 'oak'"):
        _prepare_root_dataset_registration(
            table,
            work_dir=work_dir,
            input_kind="file",
            task_kind="regression",
            shape=(2, 3),
            floating_precision="float32",
        )

    assert not work_dir.exists()


@pytest.mark.parametrize("fail_publication", [False, True])
def test_publish_root_dataset_registration_preserves_split_on_failure(
    tmp_path: Path,
    fail_publication: bool,
) -> None:
    """Clear the old split on success and restore it if publication fails."""
    layout = build_root_storage_layout(tmp_path)
    table = pd.DataFrame(
        {
            "sample_label": ["oak", "pine", "birch"],
            "target_value": [1.5, 2.5, 3.5],
            "x1": [0.25, 0.5, 0.75],
        }
    )
    configuration, sources, metadata, fingerprint = _prepare_root_dataset_registration(
        table,
        work_dir=layout.work_dir,
        input_kind="inline",
        task_kind="regression",
        shape=(1,),
        floating_precision="float32",
    )
    _publish_root_dataset_reference(
        layout.root_data_reference_parquet,
        configuration,
        sources=sources,
        source_metadata=metadata,
        original_dataset_sha256=fingerprint,
    )
    schedule = realize_partition_schedule(
        PartitionReference(partition_id=PartitionId("1"), dataset_id=configuration.dataset_id),
        PartitionConfiguration(method="train-test-split", train_size=2, test_size=1),
        samples=configuration.records,
    )
    split = layout.partition_schedules_parquet
    persist_partition_schedule(split, schedule, samples=configuration.records)
    original_split = split.read_bytes()
    original_dataset = layout.root_data_reference_parquet.read_bytes()

    candidate, sources, metadata, fingerprint = _prepare_root_dataset_registration(
        table.assign(x1=[1.0, 2.0, 3.0]),
        work_dir=layout.work_dir,
        input_kind="inline",
        task_kind="regression",
        shape=(1,),
        floating_precision="float32",
    )
    staging = layout.root_data_reference_parquet.with_suffix(".parquet.partial")

    if fail_publication:
        staging.write_bytes(b"occupied")
        with pytest.raises(FileExistsError):
            _publish_root_dataset_registration(
                layout,
                candidate,
                sources=sources,
                source_metadata=metadata,
                original_dataset_sha256=fingerprint,
                replace=True,
            )
        assert split.read_bytes() == original_split
        assert layout.root_data_reference_parquet.read_bytes() == original_dataset
        assert staging.read_bytes() == b"occupied"
    else:
        _publish_root_dataset_registration(
            layout,
            candidate,
            sources=sources,
            source_metadata=metadata,
            original_dataset_sha256=fingerprint,
            replace=True,
        )
        assert not split.exists()
        assert not staging.exists()
        assert _load_root_dataset_reference(layout.root_data_reference_parquet).dataset_id == candidate.dataset_id

    assert not list(layout.work_dir.glob(".dataset-split-*"))
