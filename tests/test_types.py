"""Tests for the optional public output-record namespace."""

import cocoonet.types as cocoonet_types
from cocoonet._contracts.data import (
    PartitionConfiguration,
    PartitionReference,
    PartitionSchedule,
    SampleRecord,
)
from cocoonet._contracts.execution import ModelReference
from cocoonet._dataset import (
    DatasetConfiguration,
    FileDatasetSchema,
    InlineDatasetSchema,
)
from cocoonet.configuration import WorkerConfiguration


def test_types_exports_existing_output_record_classes() -> None:
    """Expose task-owned output records without duplicating their classes."""
    assert cocoonet_types.DatasetConfiguration is DatasetConfiguration
    assert cocoonet_types.FileDatasetSchema is FileDatasetSchema
    assert cocoonet_types.InlineDatasetSchema is InlineDatasetSchema
    assert cocoonet_types.ModelReference is ModelReference
    assert cocoonet_types.PartitionConfiguration is PartitionConfiguration
    assert cocoonet_types.PartitionReference is PartitionReference
    assert cocoonet_types.PartitionSchedule is PartitionSchedule
    assert cocoonet_types.SampleRecord is SampleRecord
    assert cocoonet_types.WorkerConfiguration is WorkerConfiguration
    assert cocoonet_types.__all__ == [
        "DatasetConfiguration",
        "FileDatasetSchema",
        "InlineDatasetSchema",
        "ModelReference",
        "PartitionConfiguration",
        "PartitionReference",
        "PartitionSchedule",
        "SampleRecord",
        "WorkerConfiguration",
    ]
