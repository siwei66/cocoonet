"""Root-side dataset source acquisition."""

import os
from pathlib import Path

import pandas as pd
from numpy.typing import ArrayLike

from cocoonet._storage.paths import PathInput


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
