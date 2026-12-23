"""Tests for worker resource reserve calculations."""

import asyncio
from os import cpu_count
from pathlib import Path
from shutil import disk_usage

import pytest
from psutil import Process, virtual_memory

from cocoonet import _worker_resources
from cocoonet._contracts.identity import AttemptId


@pytest.mark.parametrize(
    ("total_bytes", "available_bytes", "reserve_pct", "expected"),
    [
        (1000, 300, 20.0, 100),
        (1000, 199, 20.0, 0),
        (1000, 200, 20.0, 0),
        (101, 3, 1.0, 1),
        (10000, 200, 1.1, 90),
        (2**60 + 1, 2**60 + 1, 100.0, 0),
    ],
)
def test_available_bytes_above_reserve_calculates_headroom(
    total_bytes: int, available_bytes: int, reserve_pct: float, expected: int
) -> None:
    """Apply the reserve to total capacity and round it up to a whole byte."""
    assert _worker_resources.available_bytes_above_reserve(total_bytes, available_bytes, reserve_pct) == expected


@pytest.mark.parametrize(
    ("total_bytes", "available_bytes", "reserve_pct", "message"),
    [
        (0, 0, 20.0, "positive total"),
        (100, -1, 20.0, "available bytes within"),
        (100, 101, 20.0, "available bytes within"),
        (100, 50, 0.0, "reserve percentage"),
        (100, 50, 101.0, "reserve percentage"),
        (100, 50, float("nan"), "reserve percentage"),
    ],
)
def test_available_bytes_above_reserve_rejects_invalid_inputs(
    total_bytes: int, available_bytes: int, reserve_pct: float, message: str
) -> None:
    """Reject invalid measurements and reserve policy values."""
    with pytest.raises(ValueError, match=message):
        _worker_resources.available_bytes_above_reserve(total_bytes, available_bytes, reserve_pct)


@pytest.mark.parametrize("reserve_pct", [20.0, 100.0])
def test_read_worker_disk_headroom_applies_reserve_to_observed_filesystem(reserve_pct: float) -> None:
    """Measure a real filesystem and apply the reserve to the returned byte counts."""
    directory = Path(__file__).resolve().parent

    total, free, headroom = _worker_resources.read_worker_disk_headroom(directory, reserve_pct)

    assert total == disk_usage(directory).total
    assert total > 0
    assert 0 <= free <= total
    assert headroom == _worker_resources.available_bytes_above_reserve(total, free, reserve_pct)


@pytest.mark.parametrize("reserve_pct", [20.0, 100.0])
def test_read_worker_memory_headroom_applies_reserve_to_observed_ram(reserve_pct: float) -> None:
    """Apply the reserve to a live physical-memory observation."""
    total, available, headroom = _worker_resources.read_worker_memory_headroom(reserve_pct)

    assert total == virtual_memory().total
    assert total > 0
    assert 0 <= available <= total
    assert headroom == _worker_resources.available_bytes_above_reserve(total, available, reserve_pct)


def test_read_worker_cpu_capacity_uses_live_affinity_or_host_count() -> None:
    """Compare the capacity with the current process's operating-system CPU view."""
    process = Process()
    expected = len(process.cpu_affinity()) if hasattr(process, "cpu_affinity") else cpu_count()

    capacity = _worker_resources.read_worker_cpu_capacity()

    assert capacity == expected
    assert capacity >= 1


def test_worker_resource_monitor_samples_live_resources_with_configured_reserves() -> None:
    """Collect live CPU, RAM, and disk measurements with independent reserves."""
    directory = Path(__file__).resolve().parent
    monitor = _worker_resources.WorkerResourceMonitor(
        disk_path=directory, memory_reserve_pct=100.0, disk_reserve_pct=20.0
    )

    cpu, memory, disk = monitor.sample()

    assert cpu == _worker_resources.read_worker_cpu_capacity()
    assert memory[0] == virtual_memory().total
    assert 0 <= memory[1] <= memory[0]
    assert memory[2] == 0
    assert disk[0] == disk_usage(directory).total
    assert 0 <= disk[1] <= disk[0]
    assert disk[2] == _worker_resources.available_bytes_above_reserve(disk[0], disk[1], 20.0)


def test_check_worker_resource_headroom_accepts_exact_cpu_capacity() -> None:
    """Allow an attempt to use the remaining CPUs when RAM and disk have headroom."""
    _worker_resources.check_worker_resource_headroom(
        cpu_capacity=8, reserved_cpus=6, requested_cpus=2, memory_headroom=1, disk_headroom=1
    )


@pytest.mark.parametrize(
    ("reserved_cpus", "requested_cpus", "memory_headroom", "disk_headroom", "message"),
    [
        (7, 2, 1, 1, "Insufficient logical CPU capacity"),
        (6, 2, 0, 1, "RAM reserve"),
        (6, 2, 1, 0, "disk reserve"),
    ],
)
def test_check_worker_resource_headroom_rejects_exhausted_resources(
    reserved_cpus: int, requested_cpus: int, memory_headroom: int, disk_headroom: int, message: str
) -> None:
    """Report which resource prevents admitting the new attempt."""
    with pytest.raises(RuntimeError, match=message):
        _worker_resources.check_worker_resource_headroom(
            cpu_capacity=8,
            reserved_cpus=reserved_cpus,
            requested_cpus=requested_cpus,
            memory_headroom=memory_headroom,
            disk_headroom=disk_headroom,
        )


@pytest.mark.parametrize(
    ("headroom", "commitments", "requested", "expected"),
    [
        (900, (), 1000, 900),
        (900, (), 400, 400),
        (900, ((300, 0),), 1000, 600),
        (900, ((300, 200),), 1000, 800),
        (900, ((300, 200), (250, 0)), 1000, 550),
        (900, ((300, 310),), 1000, 900),
    ],
)
def test_calculate_oci_attempt_memory_budget(
    headroom: int,
    commitments: tuple[tuple[int, int], ...],
    requested: int,
    expected: int,
) -> None:
    """Cap the first attempt and debit only outstanding commitments on later attempts."""
    assert (
        _worker_resources.calculate_oci_attempt_memory_budget(
            headroom,
            commitments,
            requested_bytes=requested,
            minimum_bytes=100,
        )
        == expected
    )


def test_calculate_oci_attempt_memory_budget_rejects_insufficient_capacity() -> None:
    """Reject a cap below the minimum after accounting for a pending attempt."""
    with pytest.raises(RuntimeError, match="minimum OCI attempt budget"):
        _worker_resources.calculate_oci_attempt_memory_budget(
            400,
            ((301, 0),),
            requested_bytes=500,
            minimum_bytes=100,
        )


def test_watch_worker_resource_reserves_reports_exhausted_headroom() -> None:
    """Report both exhausted reserves from a live resource sample."""
    monitor = _worker_resources.WorkerResourceMonitor(
        disk_path=Path(__file__).resolve().parent, memory_reserve_pct=100.0, disk_reserve_pct=100.0
    )

    async def exercise() -> None:
        """Bound the watchdog test while requiring a live observation."""
        exhausted = await asyncio.wait_for(
            _worker_resources.watch_worker_resource_reserves(monitor, asyncio.Event(), poll_interval_s=60.0),
            timeout=5.0,
        )
        assert exhausted == ("memory", "disk")

    asyncio.run(exercise())


def test_watch_worker_resource_reserves_returns_when_attempt_already_finished() -> None:
    """Honor completion before sampling the configured resources."""
    monitor = _worker_resources.WorkerResourceMonitor(
        disk_path=Path(__file__).resolve().parent, memory_reserve_pct=0.0, disk_reserve_pct=20.0
    )

    async def exercise() -> None:
        """Set the completion event before starting the watchdog."""
        finished = asyncio.Event()
        finished.set()
        assert await _worker_resources.watch_worker_resource_reserves(monitor, finished, poll_interval_s=60.0) == ()

    asyncio.run(exercise())


def test_enforce_worker_resource_limits_serializes_shutdowns(tmp_path: Path) -> None:
    """Close one attempt at a time while worker-wide pressure persists."""
    monitor = _worker_resources.WorkerResourceMonitor(
        disk_path=tmp_path, memory_reserve_pct=100.0, disk_reserve_pct=100.0
    )

    async def exercise() -> None:
        """Hold the first shutdown open while a second attempt observes pressure."""
        first_closing = asyncio.Event()
        release_first = asyncio.Event()
        first_closed = asyncio.Event()

        async def close_first() -> None:
            """Keep the first shutdown in progress until the test releases it."""
            first_closing.set()
            await release_first.wait()
            first_closed.set()

        async def close_second() -> None:
            """Require the earlier shutdown to have completed."""
            assert first_closed.is_set()

        async with asyncio.TaskGroup() as tasks:
            first = tasks.create_task(
                _worker_resources.enforce_worker_resource_limits(
                    monitor, asyncio.Event(), close_first, poll_interval_s=60.0
                )
            )
            await first_closing.wait()
            second = tasks.create_task(
                _worker_resources.enforce_worker_resource_limits(
                    monitor, asyncio.Event(), close_second, poll_interval_s=60.0
                )
            )
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(second), timeout=0.25)
            release_first.set()

        assert first.result() == ("memory", "disk")
        assert second.result() == ("memory", "disk")

    asyncio.run(asyncio.wait_for(exercise(), timeout=5.0))


def test_reserve_worker_attempt_cpus_counts_earlier_reservations() -> None:
    """Expose pending reservations to later requests and preserve the map on rejection."""
    first = AttemptId("first")
    second = AttemptId("second")
    reservations: dict[AttemptId, int] = {}

    assert _worker_resources.reserve_worker_attempt_cpus(reservations, first, 2) == 0
    assert _worker_resources.reserve_worker_attempt_cpus(reservations, second, 3) == 2

    with pytest.raises(ValueError, match="already has a CPU reservation"):
        _worker_resources.reserve_worker_attempt_cpus(reservations, first, 4)
    with pytest.raises(ValueError, match="requested_cpus must be positive"):
        _worker_resources.reserve_worker_attempt_cpus(reservations, AttemptId("third"), 0)

    assert reservations == {first: 2, second: 3}
