"""Optional public output-record types for annotation and inspection."""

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

__all__ = [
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
