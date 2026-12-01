"""Tests for root-side dataset source acquisition."""

from pathlib import Path, PurePath

import numpy as np
import pandas as pd
import pytest

from cocoonet._dataset import read_dataset_source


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

    pd.testing.assert_frame_equal(result, expected)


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

    pd.testing.assert_frame_equal(result, expected)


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
