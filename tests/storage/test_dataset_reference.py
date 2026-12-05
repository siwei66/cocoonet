"""Test encoding of root dataset reference workbook rows."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
from os import utime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from openpyxl.worksheet._writer import ALL_TEMP_FILES

from cocoonet._contracts.data import FeatureValues, SampleRecord
from cocoonet._contracts.identity import DatasetId, SampleId, TargetValue
from cocoonet._dataset import (
    DatasetConfiguration,
    InlineDatasetSchema,
    prepare_dataset_reference,
    standardize_dataset_source,
)
from cocoonet._storage.dataset_reference import (
    _collect_original_sources,
    _derive_dataset_identity,
    _derive_file_dataset_id,
    _encode_root_dataset_metadata,
    _encode_root_dataset_samples,
    _encode_root_inline_features,
    _encode_root_original_sources,
    _fingerprint_canonical_python_table,
    _fingerprint_original_dataset,
    _inspect_original_source,
    _publish_root_dataset_reference,
    _write_root_dataset_reference,
)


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


@pytest.mark.parametrize(("shape", "shape_cell"), [(None, None), ((2, 3), "(2, 3)")])
def test_encode_root_dataset_metadata(
    metadata_configuration: DatasetConfiguration,
    shape: tuple[int, ...] | None,
    shape_cell: str | None,
) -> None:
    """Serialize all metadata fields with UTC time and the contracted shape cell."""
    fingerprint = "a" * 64
    rows = _encode_root_dataset_metadata(
        replace(metadata_configuration, shape=shape),
        version="0.3.0",
        modified_at=datetime(2026, 12, 6, 8, tzinfo=timezone(timedelta(hours=8))),
        original_dataset_sha256=fingerprint,
    )

    assert rows == (
        ("field", "value"),
        ("dataset_id", "0123456789ab"),
        ("storage_schema_version", "1"),
        ("cocoonet_version", "0.3.0"),
        ("last_modified_datetime", "2026-12-06T00:00:00+00:00"),
        ("input_kind", "inline"),
        ("task_kind", "regression"),
        ("feature_float_precision", "float32"),
        ("shape", shape_cell),
        ("original_dataset_sha256", fingerprint),
    )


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


@pytest.mark.parametrize("python_input", [False, True])
def test_write_root_dataset_reference(
    tmp_path: Path,
    metadata_configuration: DatasetConfiguration,
    python_input: bool,
) -> None:
    """Write contracted sheets and preserve formula-like text as literal text."""
    sample = SampleRecord(
        sample_id=SampleId("1"),
        sample_label="=oak",
        group="woods",
        train_mask=1,
        test_mask=0,
        target="#N/A",
        sources=(np.float32(0.25),),
    )
    source = tmp_path / "input.csv"
    file_digest = "b" * 64
    configuration = replace(
        metadata_configuration,
        task_kind="classification",
        schema=InlineDatasetSchema(feature_columns=("x1",)),
        configuration_source=None if python_input else source,
        records=(sample,),
    )
    sources = {} if python_input else {sample.sample_id: source}
    source_metadata = {} if python_input else {source: (12, 1_000_000_123, file_digest)}

    with BytesIO() as destination:
        _write_root_dataset_reference(
            destination,
            configuration,
            sources=sources,
            source_metadata=source_metadata,
            original_dataset_sha256="a" * 64,
            version="0.3.0",
            modified_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
        )
        destination.seek(0)
        workbook = load_workbook(destination)
        try:
            expected_sheets = ["samples", "metadata", "original_sources"]
            if python_input:
                expected_sheets.append("inline_features")
            assert workbook.sheetnames == expected_sheets

            samples = workbook["samples"]
            expected_source = None if python_input else str(source)
            assert tuple(samples.values) == (
                ("sample_id", "sample_label", "target", "group", "train_mask", "test_mask", "source"),
                ("1", "=oak", "#N/A", "woods", 1, 0, expected_source),
            )
            assert samples["B2"].data_type == samples["C2"].data_type == "s"

            metadata = dict(workbook["metadata"].values)
            assert metadata["dataset_id"] == configuration.dataset_id
            assert metadata["original_dataset_sha256"] == "a" * 64

            originals = tuple(workbook["original_sources"].values)
            assert originals[0] == ("sample_id", "source", "size_bytes", "modified_time", "sha256")
            if python_input:
                assert originals[1:] == ()
                features = tuple(workbook["inline_features"].values)
                assert features == (("sample_id", "x1"), ("1", "2.5e-01"))
            else:
                assert originals[1:] == (("1", str(source), 12, "1970-01-01T00:00:01.000000123+00:00", file_digest),)
        finally:
            workbook.close()


def test_write_root_dataset_reference_cleans_up_after_encoding_failure(
    metadata_configuration: DatasetConfiguration,
) -> None:
    """Remove temporary worksheet files when a feature row cannot be encoded."""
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
        schema=InlineDatasetSchema(feature_columns=("x1", "x2")),
        records=(sample,),
    )
    temporary_files = set(ALL_TEMP_FILES)

    with BytesIO() as destination:
        with pytest.raises(ValueError, match="Inline features for sample '1' must match the feature columns"):
            _write_root_dataset_reference(
                destination,
                configuration,
                sources={},
                source_metadata={},
                original_dataset_sha256="a" * 64,
                version="0.3.0",
                modified_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
            )

    assert set(ALL_TEMP_FILES) == temporary_files


def test_publish_root_dataset_reference(
    tmp_path: Path,
    metadata_configuration: DatasetConfiguration,
) -> None:
    """Publish a readable workbook and consume the staging file."""
    path = tmp_path / "root_data_reference.xlsx"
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

    workbook = load_workbook(path, read_only=True)
    try:
        header, row = tuple(workbook["samples"].values)
        assert header == ("sample_id", "sample_label", "target", "group", "train_mask", "test_mask", "source")
        assert row + (None,) * max(0, len(header) - len(row)) == ("1", "oak", 1.5, "woods", 1, 1, None)
        assert tuple(workbook["inline_features"].values)[1] == ("1", "2.5e-01")
    finally:
        workbook.close()
    assert not path.with_suffix(".xlsx.partial").exists()


@pytest.mark.parametrize("occupied_stage", [False, True])
def test_publish_root_dataset_reference_preserves_occupied_paths(
    tmp_path: Path,
    metadata_configuration: DatasetConfiguration,
    occupied_stage: bool,
) -> None:
    """Refuse an occupied destination or stage while preserving its bytes."""
    path = tmp_path / "root_data_reference.xlsx"
    staging = path.with_suffix(".xlsx.partial")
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
    """Replace the workbook on success and preserve its bytes on encoding failure."""
    path = tmp_path / "root_data_reference.xlsx"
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
        workbook = load_workbook(path, read_only=True)
        try:
            assert workbook["samples"]["B2"].value == "pine"
        finally:
            workbook.close()

    assert not path.with_suffix(".xlsx.partial").exists()
