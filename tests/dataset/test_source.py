"""Tests for root-side dataset source acquisition."""

import zlib
from dataclasses import FrozenInstanceError, fields, replace
from inspect import Parameter, signature
from pathlib import Path, PurePath
from struct import unpack_from
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from cocoonet._contracts.data import SampleRecord
from cocoonet._contracts.identity import DatasetId, SampleId
from cocoonet._dataset import (
    DatasetConfiguration,
    FileDatasetSchema,
    InlineDatasetSchema,
    _build_sample_records,
    _validate_file_sample_shapes,
    parse_tensor_shape,
    prepare_dataset_reference,
    read_dataset_source,
    standardize_dataset_source,
    validate_dataset_association,
)


def test_inline_dataset_schema_has_exact_contracted_defaults() -> None:
    """Expose the fixed inline table schema and its empty feature selection."""
    schema = InlineDatasetSchema()

    assert tuple(field.name for field in fields(schema)) == (
        "sample_label_column",
        "target_column",
        "group_column",
        "train_mask_column",
        "test_mask_column",
        "feature_columns",
    )
    assert schema == InlineDatasetSchema(
        sample_label_column="sample_label",
        target_column="target_value",
        group_column="group",
        train_mask_column="train_mask",
        test_mask_column="test_mask",
        feature_columns=(),
    )


def test_inline_dataset_schema_preserves_explicit_columns() -> None:
    """Preserve an explicitly derived inline feature-column sequence."""
    schema = InlineDatasetSchema(
        group_column=None,
        train_mask_column=None,
        test_mask_column=None,
        feature_columns=("x1", "x2", "x3"),
    )

    assert schema.group_column is None
    assert schema.train_mask_column is None
    assert schema.test_mask_column is None
    assert schema.feature_columns == ("x1", "x2", "x3")


def test_inline_dataset_schema_is_frozen_slotted_and_keyword_only() -> None:
    """Keep the schema immutable, compact, and explicit."""
    schema = InlineDatasetSchema()

    assert not hasattr(schema, "__dict__")
    assert all(
        parameter.kind is Parameter.KEYWORD_ONLY for parameter in signature(InlineDatasetSchema).parameters.values()
    )

    with pytest.raises(FrozenInstanceError):
        schema.__setattr__("feature_columns", ("x1",))


def test_file_dataset_schema_has_exact_contracted_defaults() -> None:
    """Expose the fixed file-backed dataset configuration schema."""
    schema = FileDatasetSchema()

    assert tuple(field.name for field in fields(schema)) == (
        "sample_label_column",
        "target_column",
        "group_column",
        "train_mask_column",
        "test_mask_column",
        "file_source_column",
    )
    assert schema == FileDatasetSchema(
        sample_label_column="sample_label",
        target_column="target_value",
        group_column="group",
        train_mask_column="train_mask",
        test_mask_column="test_mask",
        file_source_column="path",
    )


def test_file_dataset_schema_preserves_explicit_columns() -> None:
    """Preserve explicitly derived metadata and file-source columns."""
    schema = FileDatasetSchema(
        group_column=None,
        train_mask_column=None,
        test_mask_column=None,
        file_source_column="source_path",
    )

    assert schema.group_column is None
    assert schema.train_mask_column is None
    assert schema.test_mask_column is None
    assert schema.file_source_column == "source_path"


def test_file_dataset_schema_is_frozen_slotted_and_keyword_only() -> None:
    """Keep the schema immutable, compact, and explicit."""
    schema = FileDatasetSchema()

    assert not hasattr(schema, "__dict__")
    assert all(
        parameter.kind is Parameter.KEYWORD_ONLY for parameter in signature(FileDatasetSchema).parameters.values()
    )

    with pytest.raises(FrozenInstanceError):
        schema.__setattr__("file_source_column", "source_path")


def test_dataset_configuration_preserves_exact_contracted_fields() -> None:
    """Preserve the complete standardized prospective dataset description."""
    schema = InlineDatasetSchema(feature_columns=("x1", "x2"))
    source = Path("dataset.csv")
    configuration = DatasetConfiguration(
        dataset_id=DatasetId("0123456789ab"),
        input_kind="inline",
        task_kind="classification",
        shape=(2,),
        schema=schema,
        configuration_source=source,
        floating_precision="float32",
        records=(),
    )

    assert tuple(field.name for field in fields(configuration)) == (
        "dataset_id",
        "input_kind",
        "task_kind",
        "shape",
        "schema",
        "configuration_source",
        "floating_precision",
        "records",
    )
    assert configuration.dataset_id == "0123456789ab"
    assert configuration.input_kind == "inline"
    assert configuration.task_kind == "classification"
    assert configuration.shape == (2,)
    assert configuration.schema is schema
    assert configuration.configuration_source is source
    assert configuration.floating_precision == "float32"
    assert configuration.records == ()


def test_dataset_configuration_accepts_file_schema() -> None:
    """Represent the contracted file-backed configuration variant."""
    schema = FileDatasetSchema()
    configuration = DatasetConfiguration(
        dataset_id=DatasetId("abcdef012345"),
        input_kind="file",
        task_kind="regression",
        shape=(3, 4),
        schema=schema,
        configuration_source=None,
        floating_precision="float64",
        records=(),
    )

    assert configuration.input_kind == "file"
    assert configuration.task_kind == "regression"
    assert configuration.shape == (3, 4)
    assert configuration.schema is schema
    assert configuration.configuration_source is None
    assert configuration.floating_precision == "float64"


def test_dataset_configuration_is_frozen_slotted_and_keyword_only() -> None:
    """Keep the dataset configuration immutable, compact, and explicit."""
    configuration = DatasetConfiguration(
        dataset_id=DatasetId("0123456789ab"),
        input_kind="inline",
        task_kind="regression",
        shape=None,
        schema=InlineDatasetSchema(),
        configuration_source=None,
        floating_precision="float16",
        records=(),
    )

    assert not hasattr(configuration, "__dict__")
    assert all(
        parameter.kind is Parameter.KEYWORD_ONLY for parameter in signature(DatasetConfiguration).parameters.values()
    )

    with pytest.raises(FrozenInstanceError):
        configuration.__setattr__("shape", (1,))


@pytest.mark.parametrize(
    ("shape", "expected"),
    [((3, 224, 224), (3, 224, 224)), ("(3, 224, 224)", (3, 224, 224)), ("(5,)", (5,)), ("", None), (None, None)],
)
def test_parse_tensor_shape_preserves_dimensions(
    shape: tuple[object, ...] | str | None,
    expected: tuple[int, ...] | None,
) -> None:
    """Normalize Python and workbook shapes without changing dimension order."""
    assert parse_tensor_shape(shape) == expected


@pytest.mark.parametrize(
    "shape",
    [(), "(5)", "[3, 4]", "(3,", (3, 0), "(-1,)", (3, 2.5), "(True,)", ("3",)],
)
def test_parse_tensor_shape_rejects_invalid_dimensions_or_text(shape: tuple[object, ...] | str) -> None:
    """Reject malformed text and shapes outside the positive-integer tuple domain."""
    with pytest.raises(ValueError, match="positive integers"):
        parse_tensor_shape(shape)


def test_standardize_dataset_source_normalizes_positional_inline_table() -> None:
    """Preserve sample associations while converting masks and inline features."""
    source = pd.DataFrame(
        [["002", "NA", "g", "1", "0", "2.5"], ["001", "B", "g", "0", "1", "1.5"]],
        index=[8, 3],
    )

    normalized, schema = standardize_dataset_source(
        source, input_kind="inline", task_kind="classification", floating_precision="float32"
    )

    expected = pd.DataFrame(
        {
            "sample_label": ["002", "001"],
            "target_value": ["NA", "B"],
            "group": ["g", "g"],
            "train_mask": np.array([1, 0], dtype="int64"),
            "test_mask": np.array([0, 1], dtype="int64"),
            "x1": np.array([2.5, 1.5], dtype="float32"),
        },
        index=[8, 3],
    )
    pd.testing.assert_frame_equal(normalized, expected)
    assert schema == InlineDatasetSchema(feature_columns=("x1",))
    assert tuple(source.columns) == tuple(range(6))
    assert source.iat[0, 3] == "1"


def test_standardize_dataset_source_preserves_file_paths_and_missing_metadata() -> None:
    """Keep raw file references and describe absent optional columns."""
    source = pd.DataFrame(
        {"sample_label": ["sample-a"], "target_value": ["2.5"], "path": ["measurements/sample-a.csv"]}
    )

    normalized, schema = standardize_dataset_source(source, input_kind="file", task_kind="regression")

    expected = source.astype({"target_value": "float64"})
    pd.testing.assert_frame_equal(normalized, expected)
    assert schema == FileDatasetSchema(group_column=None, train_mask_column=None, test_mask_column=None)


def test_standardize_dataset_source_rejects_nonconsecutive_inline_features() -> None:
    """Reject feature names that would make positional associations ambiguous."""
    source = pd.DataFrame({"sample_label": ["a"], "target_value": ["yes"], "x2": [1.0]})

    with pytest.raises(ValueError, match="ordered inline schema"):
        standardize_dataset_source(source, input_kind="inline", task_kind="classification")


@pytest.mark.filterwarnings("error:overflow encountered in cast:RuntimeWarning")
@pytest.mark.parametrize(
    ("value", "message"),
    [
        (float("nan"), "x2 contains an explicit NaN or infinity"),
        (float("inf"), "x2 contains an explicit NaN or infinity"),
        (float("-inf"), "x2 contains an explicit NaN or infinity"),
        (" +Infinity ", "x2 contains an explicit NaN or infinity"),
        (65520.0, "x2 overflows the configured float16 precision"),
        ("1e1000", "x2 overflows the configured float16 precision"),
        (10**400, "x2 overflows the configured float16 precision"),
    ],
)
def test_standardize_dataset_source_reports_nonfinite_inline_features(value: float | str | int, message: str) -> None:
    """Distinguish explicit non-finite features from finite values that overflow."""
    source = pd.DataFrame(
        {"sample_label": ["a"], "target_value": ["yes"], "x1": [1.0], "x2": pd.Series([value], dtype=object)}
    )

    with pytest.raises(ValueError, match=message):
        standardize_dataset_source(
            source, input_kind="inline", task_kind="classification", floating_precision="float16"
        )


def test_standardize_dataset_source_preserves_finite_rounding() -> None:
    """Accept values that round to a finite number at the configured precision."""
    source = pd.DataFrame({"sample_label": ["a"], "target_value": [1.0], "x1": [65505.0]})

    normalized, _ = standardize_dataset_source(
        source, input_kind="inline", task_kind="regression", floating_precision="float16"
    )

    assert normalized["x1"].dtype == np.dtype("float16")
    assert normalized["x1"].iloc[0] == np.finfo(np.float16).max


@pytest.mark.parametrize(
    ("field", "invalid"),
    [("train_mask", True), ("target_value", "inf"), ("path", "")],
)
def test_standardize_dataset_source_rejects_invalid_file_cells(field: str, invalid: object) -> None:
    """Reject boolean masks, nonfinite targets, and empty file references."""
    row: dict[str, object] = {
        "sample_label": "a",
        "target_value": 1.0,
        "train_mask": 1,
        "path": "measurements/a.csv",
    }
    row[field] = invalid

    with pytest.raises(ValueError, match=field):
        standardize_dataset_source(pd.DataFrame([row]), input_kind="file", task_kind="regression")


@pytest.mark.parametrize("with_metadata", [False, True])
def test_build_inline_sample_records_preserves_order_and_eligibility(with_metadata: bool) -> None:
    """Preserve explicit metadata and apply defaults only to omitted columns."""
    table = pd.DataFrame(
        {
            "sample_label": ["pine", "oak"],
            "target_value": [1.5, 2.5],
            "x1": [0.25, 0.5],
            "x2": [1.0, 2.0],
        },
        index=[12, 4],
    )
    if with_metadata:
        table.insert(2, "group", ["woods", "woods"])
        table.insert(3, "train_mask", [1, 0])
        table.insert(4, "test_mask", [0, 1])

    normalized, schema = standardize_dataset_source(table, input_kind="inline", task_kind="regression")
    assert isinstance(schema, InlineDatasetSchema)

    first, second = _build_sample_records(normalized, schema, shape=(2,), physical_sources={})

    assert (first.sample_id, second.sample_id) == (SampleId("1"), SampleId("2"))
    assert (first.sample_label, second.sample_label) == ("pine", "oak")
    assert (first.group, second.group) == (("woods", "woods") if with_metadata else ("pine", "oak"))
    assert (first.train_mask, second.train_mask) == ((1, 0) if with_metadata else (1, 1))
    assert (first.test_mask, second.test_mask) == ((0, 1) if with_metadata else (1, 1))
    assert (first.target, second.target) == (1.5, 2.5)
    assert first.sources == (np.float32(0.25), np.float32(1.0))
    assert second.sources == (np.float32(0.5), np.float32(2.0))
    assert isinstance(first.sources, tuple)
    assert all(type(value) is np.float32 for value in first.sources)


def test_build_inline_sample_records_rejects_mismatched_shape() -> None:
    """Reject a shape that cannot contain the standardized feature row."""
    table = pd.DataFrame({"sample_label": ["oak"], "target_value": [1.0], "x1": [0.25]})
    normalized, schema = standardize_dataset_source(table, input_kind="inline", task_kind="regression")
    assert isinstance(schema, InlineDatasetSchema)

    with pytest.raises(ValueError, match="shape must match the number of feature columns"):
        _build_sample_records(normalized, schema, shape=(2,), physical_sources={})


def test_build_sample_records_distinguishes_files_and_preserves_shared_sources(tmp_path: Path) -> None:
    """Assign one logical reference per resolved file, even when basenames match."""
    first = tmp_path / "first" / "sample.csv"
    second = tmp_path / "second" / "sample.csv"
    for path in (first, second):
        path.parent.mkdir()
        path.write_text("x\n1\n", encoding="utf-8")
    table = pd.DataFrame(
        {
            "sample_label": ["pine", "oak", "birch"],
            "target_value": [1.5, 2.5, 3.5],
            "path": [str(first), str(second), str(first)],
        },
        index=[90, 2, 90],
    )
    normalized, schema = standardize_dataset_source(table, input_kind="file", task_kind="regression")
    references = prepare_dataset_reference(normalized, schema, work_dir=tmp_path / "managed")

    records = _build_sample_records(normalized, schema, shape=(1,), physical_sources=references)

    assert tuple(record.sample_id for record in records) == (SampleId("1"), SampleId("2"), SampleId("3"))
    assert tuple(record.sources for record in records) == ("1/sample.csv", "2/sample.csv", "1/sample.csv")
    assert tuple(record.group for record in records) == ("pine", "oak", "birch")
    assert tuple((record.train_mask, record.test_mask) for record in records) == ((1, 1), (1, 1), (1, 1))


def test_build_sample_records_rejects_missing_file_shape() -> None:
    """Require a declared shape before constructing file-backed records."""
    table = pd.DataFrame({"sample_label": ["oak"], "target_value": [1.0], "path": ["sample.csv"]})
    normalized, schema = standardize_dataset_source(table, input_kind="file", task_kind="regression")

    with pytest.raises(ValueError, match="File-backed datasets require a sample shape"):
        _build_sample_records(normalized, schema, shape=None, physical_sources={})


def test_prepare_dataset_reference_resolves_file_paths_in_row_order(tmp_path: Path) -> None:
    """Resolve relative and absolute sources independently of DataFrame index values."""
    source_dir = tmp_path / "sources"
    source_dir.mkdir()
    configuration_source = source_dir / "dataset.csv"
    first = source_dir / "first.csv"
    second = tmp_path / "second.csv"
    first.write_text("x\n1\n", encoding="utf-8")
    second.write_text("x\n2\n", encoding="utf-8")
    source = pd.DataFrame(
        {
            "sample_label": ["b", "a", "c"],
            "target_value": [2.0, 1.0, 3.0],
            "path": [str(second), first.name, first.name],
        },
        index=[90, 2, 90],
    )
    source.to_csv(configuration_source, index=False)
    table, schema = standardize_dataset_source(source, input_kind="file", task_kind="regression")

    references = prepare_dataset_reference(
        table, schema, work_dir=tmp_path / "managed", configuration_source=configuration_source
    )

    assert list(references.items()) == [
        ("1", second.resolve()),
        ("2", first.resolve()),
        ("3", first.resolve()),
    ]


def test_prepare_dataset_reference_uses_inline_table_provenance(tmp_path: Path) -> None:
    """Associate inline rows with their original file when one exists."""
    source = pd.DataFrame({"sample_label": ["a", "b"], "target_value": [1.0, 2.0], "x1": [3.0, 4.0]})
    configuration_source = tmp_path / "dataset.csv"
    source.to_csv(configuration_source, index=False)
    table, schema = standardize_dataset_source(source, input_kind="inline", task_kind="regression")
    work_dir = tmp_path / "managed"

    assert prepare_dataset_reference(table, schema, work_dir=work_dir) == {}
    assert prepare_dataset_reference(
        table, schema, work_dir=work_dir, configuration_source=configuration_source
    ) == dict.fromkeys(("1", "2"), configuration_source.resolve())


def test_prepare_dataset_reference_rejects_missing_sample_file(tmp_path: Path) -> None:
    """Identify the sample whose physical source is missing."""
    source = pd.DataFrame({"sample_label": ["a"], "target_value": [1.0], "path": [str(tmp_path / "missing.csv")]})
    table, schema = standardize_dataset_source(source, input_kind="file", task_kind="regression")

    with pytest.raises(ValueError, match="Source for sample 1 is not a regular file"):
        prepare_dataset_reference(table, schema, work_dir=tmp_path / "managed")


def test_prepare_dataset_reference_rejects_sample_file_inside_work_dir(tmp_path: Path) -> None:
    """Enforce the existing ownership boundary for each sample file."""
    work_dir = tmp_path / "managed"
    work_dir.mkdir()
    sample_file = work_dir / "sample.csv"
    sample_file.write_text("x\n1\n", encoding="utf-8")
    source = pd.DataFrame({"sample_label": ["a"], "target_value": [1.0], "path": [str(sample_file)]})
    table, schema = standardize_dataset_source(source, input_kind="file", task_kind="regression")

    with pytest.raises(ValueError, match="must not equal or be contained within"):
        prepare_dataset_reference(table, schema, work_dir=work_dir)


@pytest.fixture
def file_dataset_configuration() -> DatasetConfiguration:
    """Return two records that share one logical file reference."""
    return DatasetConfiguration(
        dataset_id=DatasetId("0123456789ab"),
        input_kind="file",
        task_kind="regression",
        shape=(1,),
        schema=FileDatasetSchema(),
        configuration_source=None,
        floating_precision="float32",
        records=tuple(
            SampleRecord(
                sample_id=SampleId(str(number)),
                sample_label=label,
                group="group-a",
                train_mask=1,
                test_mask=1,
                target=float(number),
                sources="measurements/shared.csv",
            )
            for number, label in enumerate(("a", "b"), start=1)
        ),
    )


def test_validate_dataset_association_accepts_shared_source(
    file_dataset_configuration: DatasetConfiguration, tmp_path: Path
) -> None:
    """Accept ID-keyed provenance in any mapping order when the shared path agrees."""
    path = tmp_path / "shared.csv"
    validate_dataset_association(file_dataset_configuration, {SampleId("2"): path, SampleId("1"): path})


def test_validate_dataset_association_rejects_reordered_records(
    file_dataset_configuration: DatasetConfiguration, tmp_path: Path
) -> None:
    """Reject records whose sample IDs disagree with normalized row order."""
    path = tmp_path / "shared.csv"
    reordered = replace(file_dataset_configuration, records=file_dataset_configuration.records[::-1])

    with pytest.raises(ValueError, match="Expected sample_id '1'"):
        validate_dataset_association(reordered, {SampleId("1"): path, SampleId("2"): path})


def test_validate_dataset_association_rejects_duplicate_labels(
    file_dataset_configuration: DatasetConfiguration, tmp_path: Path
) -> None:
    """Reject ambiguous label matching even when sample IDs differ."""
    path = tmp_path / "shared.csv"
    first, second = file_dataset_configuration.records
    duplicate = replace(file_dataset_configuration, records=(first, replace(second, sample_label=first.sample_label)))

    with pytest.raises(ValueError, match="Duplicate sample_label"):
        validate_dataset_association(duplicate, {SampleId("1"): path, SampleId("2"): path})


def test_validate_dataset_association_rejects_missing_source(
    file_dataset_configuration: DatasetConfiguration, tmp_path: Path
) -> None:
    """Require physical provenance for every file-backed sample."""
    with pytest.raises(ValueError, match="Physical source keys must match"):
        validate_dataset_association(file_dataset_configuration, {SampleId("1"): tmp_path / "shared.csv"})


def test_validate_dataset_association_rejects_conflicting_logical_source(
    file_dataset_configuration: DatasetConfiguration, tmp_path: Path
) -> None:
    """Reject a shared logical reference that resolves to different physical paths."""
    with pytest.raises(ValueError, match="refers to multiple physical files"):
        validate_dataset_association(
            file_dataset_configuration,
            {SampleId("1"): tmp_path / "first.csv", SampleId("2"): tmp_path / "second.csv"},
        )


def test_validate_dataset_association_checks_inline_provenance(tmp_path: Path) -> None:
    """Require file provenance only when an original configuration file exists."""
    configuration = DatasetConfiguration(
        dataset_id=DatasetId("0123456789ab"),
        input_kind="inline",
        task_kind="regression",
        shape=(1,),
        schema=InlineDatasetSchema(feature_columns=("x1",)),
        configuration_source=None,
        floating_precision="float32",
        records=(
            SampleRecord(
                sample_id=SampleId("1"),
                sample_label="a",
                group="group-a",
                train_mask=1,
                test_mask=1,
                target=1.0,
                sources=(np.float32(0.5),),
            ),
        ),
    )
    source = tmp_path / "dataset.csv"
    file_configuration = replace(configuration, configuration_source=source)

    validate_dataset_association(configuration, {})
    validate_dataset_association(file_configuration, {SampleId("1"): source})
    with pytest.raises(ValueError, match="Inline sample provenance"):
        validate_dataset_association(file_configuration, {SampleId("1"): tmp_path / "other.csv"})


def test_read_dataset_source_copies_dataframe_without_standardizing() -> None:
    """Preserve raw table associations without retaining caller-owned storage."""
    source = pd.DataFrame(
        {
            "sample_label": ["sample-b", "sample-a"],
            "target_value": ["class-2", "class-1"],
            "custom_feature": [2.5, 1.5],
        },
        index=[8, 3],
    )

    result = read_dataset_source(source)

    pd.testing.assert_frame_equal(result, source)
    assert result is not source

    source.loc[8, "custom_feature"] = 99.0
    assert result.loc[8, "custom_feature"] == 2.5


def test_read_dataset_source_converts_array_like_positionally() -> None:
    """Convert an unlabeled two-dimensional input without inventing schema names."""
    source = np.array(
        [
            ["sample-a", "class-1", "1.5"],
            ["sample-b", "class-2", "2.5"],
        ],
        dtype=object,
    )

    result = read_dataset_source(source)

    expected = pd.DataFrame(source)
    pd.testing.assert_frame_equal(result, expected)


def test_read_dataset_source_reads_csv_in_stored_order(tmp_path: Path) -> None:
    """Read a supported user-owned table without reordering its rows or columns."""
    source_path = tmp_path / "dataset.CSV"
    expected = pd.DataFrame(
        {
            "sample_label": ["sample-b", "sample-a"],
            "target_value": [2.0, 1.0],
            "x1": [20.0, 10.0],
        }
    )
    expected.to_csv(source_path, index=False)

    result = read_dataset_source(source_path)

    pd.testing.assert_frame_equal(result, expected.astype("str"))


def test_read_dataset_source_accepts_general_path_like(tmp_path: Path) -> None:
    """Read a CSV through a path-like implementation other than pathlib.Path."""
    source_path = tmp_path / "dataset.csv"
    expected = pd.DataFrame(
        {
            "sample_label": ["sample-a"],
            "target_value": [1.0],
            "x1": [10.0],
        }
    )
    expected.to_csv(source_path, index=False)
    source = PurePath(source_path)

    assert not isinstance(source, Path)

    result = read_dataset_source(source)

    pd.testing.assert_frame_equal(result, expected.astype("str"))


def test_read_dataset_source_rejects_unsupported_path_format(
    tmp_path: Path,
) -> None:
    """Reject an uncontracted path format before attempting to parse it."""
    source_path = tmp_path / "dataset.xlsx"

    with pytest.raises(
        ValueError,
        match=r"Dataset source paths must use the '\.csv' suffix",
    ):
        read_dataset_source(source_path)


def test_read_dataset_source_preserves_missing_csv_error(
    tmp_path: Path,
) -> None:
    """Expose the missing user-owned source instead of fabricating an empty table."""
    source_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        read_dataset_source(source_path)


def test_read_dataset_source_rejects_non_tabular_array() -> None:
    """Reject an array whose dimensionality cannot represent one table."""
    source = np.zeros((2, 3, 4), dtype=np.float32)

    with pytest.raises(
        ValueError,
        match="must be representable as a two-dimensional table",
    ):
        read_dataset_source(source)


def test_validate_file_sample_shapes_accepts_distinct_npy_files(tmp_path: Path) -> None:
    """Accept matching multidimensional arrays at distinct paths."""
    first = tmp_path / "first.npy"
    second = tmp_path / "second.npy"
    np.save(first, np.zeros((2, 3), dtype=np.float32))
    np.save(second, np.ones((2, 3), dtype=np.float64))

    _validate_file_sample_shapes(
        {SampleId("1"): first, SampleId("2"): second},
        sample_labels={SampleId("1"): "oak", SampleId("2"): "pine"},
        shape=(2, 3),
    )


def test_validate_file_sample_shapes_rejects_reused_npy_path(tmp_path: Path) -> None:
    """Reject two rows that reference the same single-array file."""
    path = tmp_path / "sample.npy"
    np.save(path, np.zeros((2, 3), dtype=np.float32))

    with pytest.raises(ValueError, match=r"sample '2' reuses a \.npy source"):
        _validate_file_sample_shapes(
            {SampleId("1"): path, SampleId("2"): path},
            sample_labels={SampleId("1"): "oak", SampleId("2"): "pine"},
            shape=(2, 3),
        )


def test_validate_file_sample_shapes_rejects_reordered_dimensions(tmp_path: Path) -> None:
    """Reject a later file whose dimensions disagree despite the same element count."""
    first = tmp_path / "first.npy"
    second = tmp_path / "second.npy"
    np.save(first, np.zeros((2, 3), dtype=np.float32))
    np.save(second, np.zeros((3, 2), dtype=np.float32))

    with pytest.raises(ValueError, match=r"sample '2' has shape \(3, 2\), expected \(2, 3\)"):
        _validate_file_sample_shapes(
            {SampleId("1"): first, SampleId("2"): second},
            sample_labels={SampleId("1"): "oak", SampleId("2"): "pine"},
            shape=(2, 3),
        )


def test_validate_file_sample_shapes_selects_npz_arrays_by_label(tmp_path: Path) -> None:
    """Select named members from a shared archive independently of member order."""
    path = tmp_path / "samples.npz"
    np.savez(
        path,
        unused=np.zeros((1,)),
        pine=np.ones((2, 3), dtype=np.float32),
        oak=np.zeros((2, 3), dtype=np.float64),
    )

    _validate_file_sample_shapes(
        {SampleId("1"): path, SampleId("2"): path},
        sample_labels={SampleId("1"): "oak", SampleId("2"): "pine"},
        shape=(2, 3),
    )


@pytest.mark.parametrize(
    ("label", "message"),
    [
        ("missing", "sample '2' has no array key 'missing'"),
        ("pine", r"sample '2' at key 'pine' has shape \(3, 2\), expected \(2, 3\)"),
    ],
)
def test_validate_file_sample_shapes_rejects_invalid_npz_members(
    tmp_path: Path,
    label: str,
    message: str,
) -> None:
    """Reject missing keys and mismatched shapes in selected archive members."""
    path = tmp_path / "samples.npz"
    np.savez(path, oak=np.zeros((2, 3)), pine=np.zeros((3, 2)))

    with pytest.raises(ValueError, match=message):
        _validate_file_sample_shapes(
            {SampleId("1"): path, SampleId("2"): path},
            sample_labels={SampleId("1"): "oak", SampleId("2"): label},
            shape=(2, 3),
        )


@pytest.mark.parametrize(
    ("filename", "message"),
    [
        ("source.csv", r"must use a NumPy \.npy or \.npz source"),
        ("source.npy", "unreadable NumPy array"),
        ("source.npz", "Unreadable NumPy archive"),
    ],
)
def test_validate_file_sample_shapes_rejects_unsupported_or_corrupt_sources(
    tmp_path: Path,
    filename: str,
    message: str,
) -> None:
    """Reject unsupported extensions and invalid array contents."""
    path = tmp_path / filename
    path.write_bytes(b"not a NumPy array")

    with pytest.raises(ValueError, match=message):
        _validate_file_sample_shapes(
            {SampleId("1"): path},
            sample_labels={SampleId("1"): "oak"},
            shape=(1,),
        )


def test_validate_file_sample_shapes_rejects_empty_npz(tmp_path: Path) -> None:
    """Report an empty archive with the source path and its original error."""
    path = tmp_path / "empty.npz"
    path.touch()
    sample_id = SampleId("1")

    with pytest.raises(ValueError, match="Unreadable NumPy archive:.*empty.npz") as exc_info:
        _validate_file_sample_shapes({sample_id: path}, sample_labels={sample_id: "oak"}, shape=(2, 3))

    assert isinstance(exc_info.value.__cause__, EOFError)


def test_validate_file_sample_shapes_reports_corrupt_npz_deflate_member(tmp_path: Path) -> None:
    """Report a decompression failure with the affected sample and key."""
    path = tmp_path / "samples.npz"
    np.savez_compressed(path, oak=np.zeros((2, 3)))
    with ZipFile(path) as archive:
        offset = archive.getinfo("oak.npy").header_offset

    # Break the DEFLATE block type while preserving the ZIP headers and directory.
    contents = bytearray(path.read_bytes())
    name_size, extra_size = unpack_from("<HH", contents, offset + 26)
    payload = offset + 30 + name_size + extra_size
    contents[payload] = (contents[payload] & 0xF9) | 0x06
    path.write_bytes(contents)

    sample_id = SampleId("1")
    with pytest.raises(ValueError, match="sample '1' has an unreadable array at key 'oak'.*samples.npz") as exc_info:
        _validate_file_sample_shapes({sample_id: path}, sample_labels={sample_id: "oak"}, shape=(2, 3))

    assert isinstance(exc_info.value.__cause__, zlib.error)


@pytest.mark.parametrize("content", [b"", b"\x93NUMPY\x01\x00\x20\x00{"])
def test_validate_file_sample_shapes_rejects_truncated_npy_header(tmp_path: Path, content: bytes) -> None:
    """Reject empty or header-truncated .npy files as unreadable NumPy arrays."""
    path = tmp_path / "truncated.npy"
    path.write_bytes(content)
    sample_id = SampleId("1")

    with pytest.raises(ValueError, match="sample '1' has an unreadable NumPy array:.*truncated.npy"):
        _validate_file_sample_shapes({sample_id: path}, sample_labels={sample_id: "oak"}, shape=(2, 3))
