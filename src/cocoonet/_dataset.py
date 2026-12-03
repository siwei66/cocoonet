"""Root-side dataset source acquisition."""

import os
from ast import literal_eval
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from cocoonet._contracts.data import SampleRecord, validate_sample_record
from cocoonet._contracts.identity import DatasetId, SampleId, ScalarLabel
from cocoonet._storage.paths import PathInput, validate_dataset_source_ownership
from cocoonet._type_validation import validate_args

type DatasetInputKind = Literal["inline", "file"]
type FloatingPrecision = Literal["float16", "float32", "float64"]


@dataclass(frozen=True, kw_only=True, slots=True)
class InlineDatasetSchema:
    """Describe the fixed columns of an inline dataset configuration table.

    Parameters
    ----------
    sample_label_column : str, default="sample_label"
        Column containing user-facing sample labels.
    target_column : str, default="target_value"
        Column containing classification or regression targets.
    group_column : str | None, default="group"
        Column containing sample group labels, or ``None`` when unavailable.
    train_mask_column : str | None, default="train_mask"
        Column containing training-eligibility masks, or ``None`` when
        unavailable.
    test_mask_column : str | None, default="test_mask"
        Column containing testing-eligibility masks, or ``None`` when
        unavailable.
    feature_columns : tuple[str, ...], default=()
        Ordered inline feature columns. Standardized schemas use consecutive
        names from ``"x1"`` through ``"xn"`` and include every column following
        the optional metadata columns.

    Notes
    -----
    Construction preserves the supplied schema without inspecting a table.
    Column existence, ordering, naming, and feature continuity belong to the
    source-standardization boundary.

    Node usage scope: Root - Describes a root-side inline dataset source before
    dataset registration.
    """

    sample_label_column: str = "sample_label"
    target_column: str = "target_value"
    group_column: str | None = "group"
    train_mask_column: str | None = "train_mask"
    test_mask_column: str | None = "test_mask"
    feature_columns: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True, slots=True)
class FileDatasetSchema:
    """Describe the fixed columns of a file-backed dataset configuration table.

    Parameters
    ----------
    sample_label_column : str, default="sample_label"
        Column containing user-facing sample labels.
    target_column : str, default="target_value"
        Column containing classification or regression targets.
    group_column : str | None, default="group"
        Column containing sample group labels, or ``None`` when unavailable.
    train_mask_column : str | None, default="train_mask"
        Column containing training-eligibility masks, or ``None`` when
        unavailable.
    test_mask_column : str | None, default="test_mask"
        Column containing testing-eligibility masks, or ``None`` when
        unavailable.
    file_source_column : str, default="path"
        Column containing exactly one file source path for each sample.

    Notes
    -----
    Construction preserves the supplied schema without inspecting a table or
    accessing sample files. Column existence, ordering, naming, and source-path
    validation belong to the source-standardization and dataset-association
    boundaries.

    Node usage scope: Root - Describes a root-side file-backed dataset source
    before dataset registration.
    """

    sample_label_column: str = "sample_label"
    target_column: str = "target_value"
    group_column: str | None = "group"
    train_mask_column: str | None = "train_mask"
    test_mask_column: str | None = "test_mask"
    file_source_column: str = "path"


@dataclass(frozen=True, kw_only=True, slots=True)
class DatasetConfiguration:
    """Describe one standardized prospective dataset configuration.

    Parameters
    ----------
    dataset_id : DatasetId
        Root-assigned identity for the accepted dataset configuration.
    input_kind : DatasetInputKind
        Whether sample features are stored inline or referenced by file.
    task_kind : Literal["regression", "classification"]
        Scientific task associated with every sample target.
    shape : tuple[int, ...] | None
        Dataset-wide sample feature shape, or ``None`` for an unshaped inline
        feature vector.
    schema : InlineDatasetSchema | FileDatasetSchema
        Standardized source-table schema corresponding to ``input_kind``.
    configuration_source : pathlib.Path | None
        User-owned configuration-table path, or ``None`` when the table
        originated from an in-memory Python value.
    floating_precision : FloatingPrecision
        Precision selected for standardized features and transfer preparation.
    records : tuple[SampleRecord, ...]
        Ordered standardized sample records preserving configuration-table row
        order.

    Notes
    -----
    Construction preserves a candidate configuration without validating field
    associations. Dataset identity derivation, schema-kind agreement, shape
    validation, sample validation, and source ownership belong to their
    respective Phase 4 boundaries.

    Node usage scope: Root - Carries a standardized prospective dataset before
    registration and partition preparation.
    """

    dataset_id: DatasetId
    input_kind: DatasetInputKind
    task_kind: Literal["regression", "classification"]
    shape: tuple[int, ...] | None
    schema: InlineDatasetSchema | FileDatasetSchema
    configuration_source: Path | None
    floating_precision: FloatingPrecision
    records: tuple[SampleRecord, ...]


@validate_args
def parse_tensor_shape(shape: tuple[object, ...] | str | None, /) -> tuple[int, ...] | None:
    """Parse a configured tensor shape or its persisted tuple text.

    Parameters
    ----------
    shape : tuple of object or str or None
        A Python shape tuple, tuple text from a dataset reference workbook,
        or an empty string or ``None`` for an unspecified shape.

    Returns
    -------
    tuple of int or None
        Positive integer dimensions in their original order, or ``None``.

    Raises
    ------
    TypeError
        If the input is outside the declared types.
    ValueError
        If text is malformed or the shape is empty or contains a dimension
        other than a positive integer.

    Notes
    -----
    Dataset registration checks whether the input kind requires a shape and
    whether the dimensions agree with the sample features.

    Node usage scope: Shared - Parses shape metadata used by dataset
    configuration and dataset reference workbooks.
    """
    if shape is None or shape == "":
        return None

    # Decode the workbook representation before applying the same dimension rules to both inputs.
    dimensions: object = shape
    if isinstance(shape, str):
        try:
            dimensions = literal_eval(shape)
        except (SyntaxError, ValueError) as error:
            raise ValueError("Shape text must contain a tuple of positive integers.") from error

    if not isinstance(dimensions, tuple) or not dimensions:
        raise ValueError("Shape must be a nonempty tuple of positive integers.")

    # Reject boolean values because eligibility flags are distinct from tensor dimensions.
    if any(type(dimension) is not int or dimension < 1 for dimension in dimensions):
        raise ValueError("Shape dimensions must be positive integers.")

    return dimensions


@validate_args
def standardize_dataset_source(  # noqa: C901
    table: pd.DataFrame,
    /,
    *,
    input_kind: DatasetInputKind,
    task_kind: Literal["regression", "classification"],
    floating_precision: FloatingPrecision = "float32",
) -> tuple[pd.DataFrame, InlineDatasetSchema | FileDatasetSchema]:
    """Normalize one acquired dataset table and describe its columns.

    Parameters
    ----------
    table : pandas.DataFrame
        Acquired table with canonical column names in contract order, or
        default positional columns containing every metadata field.
    input_kind : DatasetInputKind
        Select consecutive inline feature columns or a single file path column.
    task_kind : {"regression", "classification"}
        Select numeric or text targets.
    floating_precision : FloatingPrecision, default="float32"
        Precision of inline features. Regression targets use float64.

    Returns
    -------
    tuple[pandas.DataFrame, InlineDatasetSchema | FileDatasetSchema]
        An independent table in source row order and the schema describing
        its present columns. Omitted metadata columns are represented by
        ``None`` in the schema.

    Raises
    ------
    TypeError
        If an argument is outside its declared type.
    ValueError
        If the layout is invalid, the table is empty, or a cell cannot be
        represented in its required text, mask, or numeric domain.

    Notes
    -----
    Acquisition supplies the original cell values. Dataset association assigns
    sample identities and resolves file paths. Dataset registration validates
    shape and applies the policy for absent metadata.

    Node usage scope: Root - Standardizes a dataset table before association.
    """
    if table.empty:
        raise ValueError("Dataset source table must contain at least one sample and one column.")

    # Positional inputs have no names to distinguish omitted metadata from payload columns.
    columns = tuple(table.columns)
    positional = isinstance(table.columns, pd.RangeIndex) and columns == tuple(range(len(columns)))
    optional = ("group", "train_mask", "test_mask")
    present = tuple(name for name in optional if positional or name in columns)
    metadata = ("sample_label", "target_value", *present)
    feature_count = len(columns) - len(metadata)
    payload = tuple(f"x{index}" for index in range(1, feature_count + 1)) if input_kind == "inline" else ("path",)
    expected = (*metadata, *payload)
    if not payload or len(columns) != len(expected) or (not positional and columns != expected):
        raise ValueError(f"Dataset source columns must match the ordered {input_kind} schema.")

    normalized = table.copy()
    normalized.columns = list(expected)

    # Preserve text and check path presence before later filesystem association.
    text_columns = ["sample_label", *(name for name in ("group", "path") if name in expected)]
    if task_kind == "classification":
        text_columns.append("target_value")
    for column in text_columns:
        require_content = column == "path"
        if not all(isinstance(value, str) and (bool(value) or not require_content) for value in normalized[column]):
            raise ValueError(f"{column} must contain {'nonempty paths' if require_content else 'text'}.")

    # Mixed positional arrays may carry masks as text. Accept only the two exact mask values.
    for column in (name for name in present if name != "group"):
        masks = normalized[column]
        valid = masks.map(
            lambda value: isinstance(value, (str, int, np.integer))
            and not isinstance(value, bool)
            and value in (0, 1, "0", "1")
        )
        if not valid.all():
            raise ValueError(f"{column} must contain only integer masks 0 or 1.")
        normalized[column] = masks.astype("int64")

    # Use one conversion per numeric column and keep feature precision separate from target precision.
    numeric_columns = list(payload) if input_kind == "inline" else []
    if task_kind == "regression":
        numeric_columns.insert(0, "target_value")
    for column in numeric_columns:
        values = normalized[column]
        valid = values.map(
            lambda value: isinstance(value, (str, int, float, np.integer, np.floating)) and not isinstance(value, bool)
        )
        if not valid.all():
            raise ValueError(f"{column} must contain real numeric values.")
        dtype = "float64" if column == "target_value" else floating_precision
        normalized[column] = values.astype(dtype)

    if task_kind == "regression" and not np.isfinite(normalized["target_value"]).all():
        raise ValueError("target_value must contain finite regression targets.")

    group = "group" if "group" in present else None
    train_mask = "train_mask" if "train_mask" in present else None
    test_mask = "test_mask" if "test_mask" in present else None
    schema: InlineDatasetSchema | FileDatasetSchema = (
        InlineDatasetSchema(
            group_column=group,
            train_mask_column=train_mask,
            test_mask_column=test_mask,
            feature_columns=payload,
        )
        if input_kind == "inline"
        else FileDatasetSchema(group_column=group, train_mask_column=train_mask, test_mask_column=test_mask)
    )
    return normalized, schema


@validate_args
def prepare_dataset_reference(
    table: pd.DataFrame,
    schema: InlineDatasetSchema | FileDatasetSchema,
    /,
    *,
    work_dir: Path,
    configuration_source: Path | None = None,
) -> dict[SampleId, Path]:
    """Associate standardized dataset rows with their physical source files.

    Parameters
    ----------
    table : pandas.DataFrame
        Standardized source table in the row order used to assign sample IDs.
    schema : InlineDatasetSchema or FileDatasetSchema
        Schema returned when standardizing the table.
    work_dir : pathlib.Path
        Managed root working directory. Source files must be outside it.
    configuration_source : pathlib.Path or None, default=None
        Original configuration table file, or ``None`` for an in-memory table.
        Relative sample paths are interpreted beside the resolved configuration
        file when supplied and relative to the current directory otherwise.

    Returns
    -------
    dict[SampleId, pathlib.Path]
        Resolved source files keyed by one-based sample IDs in row order.
        For an in-memory inline table, the mapping is empty.

    Raises
    ------
    TypeError
        If an argument is outside its declared type.
    ValueError
        If a source is inside managed root storage or is not a regular file.
    StorageError
        If a path cannot be physically resolved.
    OSError
        If source file inspection fails.

    Notes
    -----
    Multiple samples may reference the same physical file. Use the paired
    table and schema returned by source standardization.

    Node usage scope: Root - Establishes physical source provenance for the
    root dataset reference.
    """
    base_dir = Path.cwd()
    if configuration_source is not None:
        work_dir, configuration_source = validate_dataset_source_ownership(work_dir, configuration_source)
        if not configuration_source.is_file():
            raise ValueError(f"Dataset configuration source is not a regular file: {str(configuration_source)!r}.")
        base_dir = configuration_source.parent

    if isinstance(schema, InlineDatasetSchema):
        if configuration_source is None:
            return {}
        return {SampleId(str(number)): configuration_source for number in range(1, len(table) + 1)}

    # Enumerate row order because DataFrame index values are user data, independent of sample IDs.
    references: dict[SampleId, Path] = {}
    for number, source in enumerate(table[schema.file_source_column], start=1):
        _, physical_path = validate_dataset_source_ownership(work_dir, base_dir / source)
        if not physical_path.is_file():
            raise ValueError(f"Source for sample {number} is not a regular file: {str(physical_path)!r}.")
        references[SampleId(str(number))] = physical_path
    return references


@validate_args
def validate_dataset_association(
    configuration: DatasetConfiguration,
    physical_sources: dict[SampleId, Path],
    /,
) -> None:
    """Check that standardized sample records agree with prepared source references.

    Parameters
    ----------
    configuration : DatasetConfiguration
        Candidate configuration with records in normalized table row order
        and a resolved configuration source when supplied.
    physical_sources : dict[SampleId, pathlib.Path]
        Resolved source mapping returned by dataset reference preparation.

    Raises
    ------
    TypeError
        If an argument or sample field has an invalid runtime type.
    ValueError
        If the schema, records, or source mapping disagree, or a sample
        record fails its value checks.

    Notes
    -----
    The configuration must originate from a nonempty standardized table.
    Filesystem ownership and existence checks occur during preparation.
    This check compares the resulting paths and associations in memory.

    Node usage scope: Root - Checks sample and source alignment before dataset registration.
    """
    file_backed = configuration.input_kind == "file"
    expected_schema = FileDatasetSchema if file_backed else InlineDatasetSchema
    if not isinstance(configuration.schema, expected_schema):
        raise ValueError("Dataset schema must match input_kind.")

    # Physical provenance is present for every sample or absent for the whole in-memory inline table.
    expected_ids = tuple(SampleId(str(number)) for number in range(1, len(configuration.records) + 1))
    configuration_source = configuration.configuration_source
    source_ids = set(expected_ids) if file_backed or configuration_source is not None else set()
    if physical_sources.keys() != source_ids:
        raise ValueError("Physical source keys must match the sample IDs requiring file provenance.")

    if not file_backed and any(path != configuration_source for path in physical_sources.values()):
        raise ValueError("Inline sample provenance must match the configuration source.")

    # Keep label matching and logical file lookup unambiguous across the complete dataset.
    labels: set[ScalarLabel] = set()
    logical_paths: dict[str, Path] = {}
    for expected_id, record in zip(expected_ids, configuration.records, strict=True):
        validate_sample_record(record)
        if record.sample_id != expected_id:
            raise ValueError(f"Expected sample_id {expected_id!r} in row order, got {record.sample_id!r}.")
        if record.sample_label in labels:
            raise ValueError(f"Duplicate sample_label {record.sample_label!r}.")
        labels.add(record.sample_label)

        if isinstance(record.sources, str) != file_backed:
            raise ValueError(f"Sample {expected_id!r} payload must match input_kind.")

        if isinstance(record.sources, str):
            physical_path = physical_sources[expected_id]
            previous_path = logical_paths.setdefault(record.sources, physical_path)
            if previous_path != physical_path:
                raise ValueError(f"Logical source {record.sources!r} refers to multiple physical files.")


def read_dataset_source(
    source: PathInput | pd.DataFrame | ArrayLike,
    /,
) -> pd.DataFrame:
    """Read one dataset source into an independently owned table.

    Parameters
    ----------
    source
        CSV path, pandas DataFrame, or array-like tabular input accepted by
        the public dataset-loading contract.

    Returns
    -------
    pandas.DataFrame
        Newly owned table preserving the source's values, row order, and
        column labels. Array-like inputs without labels retain pandas'
        positional column labels.

    Raises
    ------
    TypeError
        If a path-like value does not produce a string path.
    ValueError
        If a path has an unsupported suffix or an array-like input cannot be
        represented as a two-dimensional table.
    OSError
        If a supported source path cannot be read.
    pandas.errors.ParserError
        If CSV parsing fails.

    Notes
    -----
    This function performs acquisition only. It does not standardize columns,
    infer dataset kind, validate schema or sample associations, normalize
    targets, or access file-backed sample payloads. CSV is the only path-based
    input format in this unit because no optional spreadsheet-reading engine
    is part of the project dependencies.

    Node usage scope: Root - Acquires a user-provided dataset configuration
    table before scientific standardization.
    """
    if isinstance(source, pd.DataFrame):
        return source.copy(deep=True)

    # Path inputs are distinguished before generic array-like conversion
    # because strings are also iterable scalar values.
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if path.suffix.casefold() != ".csv":
            raise ValueError("Dataset source paths must use the '.csv' suffix; " f"got {path.suffix!r}.")
        return pd.read_csv(path)

    # Conversion deliberately leaves dimensional and schema interpretation to
    # pandas here and scientific standardization to the next Phase 4 unit.
    try:
        return pd.DataFrame(source).copy(deep=True)
    except (TypeError, ValueError) as error:
        raise ValueError("Array-like dataset source must be representable as a " "two-dimensional table.") from error
