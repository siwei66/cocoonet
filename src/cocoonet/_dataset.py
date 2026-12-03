"""Root-side dataset source acquisition."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
from numpy.typing import ArrayLike

from cocoonet._contracts.data import SampleRecord
from cocoonet._contracts.identity import DatasetId
from cocoonet._storage.paths import PathInput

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
