"""Worker-side calculations for resource reserves."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil, isfinite
from os import cpu_count
from pathlib import Path
from shutil import disk_usage
from typing import Literal

from psutil import Process, virtual_memory

from cocoonet._contracts.identity import AttemptId


def available_bytes_above_reserve(total_bytes: int, available_bytes: int, reserve_pct: float) -> int:
    """Calculate usable RAM or disk bytes above a worker reserve.

    Parameters
    ----------
    total_bytes : int
        Positive total capacity of the measured resource.
    available_bytes : int
        Currently available bytes, between zero and total capacity.
    reserve_pct : float
        Percentage of total capacity to reserve, from 1 through 100.

    Returns
    -------
    int
        Available bytes above the reserve, floored at zero.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the measurements or reserve percentage are outside their bounds.

    Notes
    -----
    Apply the percentage to total capacity and round the reserve up to a
    whole byte. Callers supply current measurements.

    Node usage scope: Worker - Calculates headroom for worker RAM and disk reserves.
    """
    if total_bytes < 1 or not 0 <= available_bytes <= total_bytes:
        raise ValueError("Resource bytes require a positive total and available bytes within that total.")
    if not 1.0 <= reserve_pct <= 100.0:
        raise ValueError("Resource reserve percentage must be between 1.0 and 100.0 inclusive.")

    # Use the decimal percentage so rounding is exact even for large byte counts.
    reserve_bytes = ceil(total_bytes * Fraction(str(reserve_pct)) / 100)
    return max(0, available_bytes - reserve_bytes)


def read_worker_disk_headroom(path: Path, reserve_pct: float) -> tuple[int, int, int]:
    """Measure disk headroom on the filesystem backing a worker path.

    Parameters
    ----------
    path : pathlib.Path
        Existing directory on the filesystem the worker uses.
    reserve_pct : float
        Percentage of total disk capacity to reserve, from 1 through 100.

    Returns
    -------
    tuple of int
        Total bytes, free bytes, and available bytes above the reserve
        from the same observation.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the measurement or reserve percentage is outside its bounds.
    OSError
        If the operating system cannot measure the filesystem.

    Notes
    -----
    Pass the directory whose filesystem is to be protected. Each call
    takes a fresh measurement and applies the supplied reserve.

    Node usage scope: Worker - Measures disk headroom for the resource monitor.
    """
    usage = disk_usage(path)
    headroom = available_bytes_above_reserve(usage.total, usage.free, reserve_pct)
    return usage.total, usage.free, headroom


def read_worker_memory_headroom(reserve_pct: float) -> tuple[int, int, int]:
    """Measure host RAM headroom for the worker.

    Parameters
    ----------
    reserve_pct : float
        Percentage of total physical memory to reserve, from 1 through 100.

    Returns
    -------
    tuple of int
        Total physical memory, available memory, and bytes above the
        reserve from the same observation.

    Raises
    ------
    TypeError
        If the reserve percentage has an incorrect runtime type.
    ValueError
        If the measurement or reserve percentage is outside its bounds.
    OSError
        If the operating system cannot measure physical memory.

    Notes
    -----
    Use the operating system's available-memory estimate. Each call
    takes a fresh host-wide measurement and applies the supplied reserve.

    Node usage scope: Worker - Measures host RAM headroom for the resource monitor.
    """
    usage = virtual_memory()
    headroom = available_bytes_above_reserve(usage.total, usage.available, reserve_pct)
    return usage.total, usage.available, headroom


def read_worker_cpu_capacity() -> int:
    """Measure the logical CPU capacity visible to the worker.

    Returns
    -------
    int
        Positive count of logical CPUs in the worker's affinity mask,
        or the host logical CPU count when affinity is unavailable.

    Raises
    ------
    RuntimeError
        If no positive logical CPU count is available.
    psutil.Error
        If the operating system reports an error while querying affinity.

    Notes
    -----
    Read the current process's affinity when the platform exposes it.
    The resource monitor accounts for reservations separately.

    Node usage scope: Worker - Measures logical CPU capacity for the resource monitor.
    """
    process = Process()
    count = len(process.cpu_affinity()) if hasattr(process, "cpu_affinity") else cpu_count()
    if count is None or count < 1:
        raise RuntimeError("Worker logical CPU capacity is unavailable.")
    return count


@dataclass(frozen=True, kw_only=True, slots=True)
class WorkerResourceMonitor:
    """Hold the configuration used to sample worker resources.

    Parameters
    ----------
    disk_path : pathlib.Path
        Existing directory on the filesystem to monitor.
    memory_reserve_pct : float
        Percentage of total physical memory to reserve, from 1 through 100.
    disk_reserve_pct : float
        Percentage of total disk capacity to reserve, from 1 through 100.

    Notes
    -----
    Construction stores the configuration. Sampling reads live resources
    and delegates reserve validation to the measurement functions.
    Share one monitor across attempts on the worker supervisor's event loop
    so reserve-triggered shutdowns are serialized.

    Node usage scope: Worker - Owns settings for worker resource observations.
    """

    disk_path: Path
    memory_reserve_pct: float
    disk_reserve_pct: float
    _reserve_shutdown_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False, compare=False)

    def sample(self) -> tuple[int, tuple[int, int, int], tuple[int, int, int]]:
        """Collect fresh CPU, RAM, and disk measurements.

        Returns
        -------
        tuple
            Logical CPU capacity, RAM byte counts, and disk byte counts.
            Each byte tuple contains total, available, and above-reserve
            bytes, in that order.

        Raises
        ------
        TypeError
            If a configured measurement input has an incorrect runtime type.
        ValueError
            If a reserve percentage or measured byte count is invalid.
        RuntimeError
            If no positive logical CPU capacity is available.
        OSError or psutil.Error
            If an operating-system resource measurement fails.

        Notes
        -----
        Measurements are sequential. An asynchronous caller can offload
        this call as a single operation.

        Node usage scope: Worker - Samples the resources used by worker supervision.
        """
        cpu = read_worker_cpu_capacity()
        memory = read_worker_memory_headroom(self.memory_reserve_pct)
        disk = read_worker_disk_headroom(self.disk_path, self.disk_reserve_pct)
        return cpu, memory, disk


def check_worker_resource_headroom(
    *,
    cpu_capacity: int,
    reserved_cpus: int,
    requested_cpus: int,
    memory_headroom: int,
    disk_headroom: int,
) -> None:
    """Check whether measured worker resources permit a new attempt.

    Parameters
    ----------
    cpu_capacity : int
        Positive logical CPU capacity from the latest worker sample.
    reserved_cpus : int
        Logical CPUs already reserved by active attempts.
    requested_cpus : int
        Positive logical CPU count required by the new attempt.
    memory_headroom : int
        Available RAM bytes above the configured reserve.
    disk_headroom : int
        Available disk bytes above the configured reserve.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If a capacity, reservation count, or headroom is invalid.
    RuntimeError
        If CPU capacity is insufficient or RAM or disk headroom is exhausted.

    Notes
    -----
    Call with a fresh observation and the current reservations. The
    supervisor owns admission and the reservation update.

    Node usage scope: Worker - Checks resource headroom before admitting an attempt.
    """
    if cpu_capacity < 1 or reserved_cpus < 0 or requested_cpus < 1:
        raise ValueError("CPU capacity and request must be positive, and reservations must be nonnegative.")
    if memory_headroom < 0 or disk_headroom < 0:
        raise ValueError("RAM and disk headroom must be nonnegative.")
    if reserved_cpus + requested_cpus > cpu_capacity:
        raise RuntimeError("Insufficient logical CPU capacity for the new attempt.")
    if memory_headroom == 0:
        raise RuntimeError("Worker RAM reserve leaves no headroom for a new attempt.")
    if disk_headroom == 0:
        raise RuntimeError("Worker disk reserve leaves no headroom for a new attempt.")


async def watch_worker_resource_reserves(
    monitor: WorkerResourceMonitor,
    finished: asyncio.Event,
    *,
    poll_interval_s: float,
) -> tuple[Literal["memory", "disk"], ...]:
    """Watch worker RAM and disk reserves while an attempt is running.

    Parameters
    ----------
    monitor : WorkerResourceMonitor
        Configuration and reader for fresh worker resource measurements.
    finished : asyncio.Event
        Supervisor-owned event set when the attempt finishes.
    poll_interval_s : float
        Positive finite delay in seconds between observations.

    Returns
    -------
    tuple
        Resources with zero headroom, in memory then disk order.
        An empty tuple means the attempt finished.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the interval, a configured reserve, or a measurement is invalid.
    RuntimeError
        If the monitor cannot determine CPU capacity.
    OSError or psutil.Error
        If a resource measurement fails.

    Notes
    -----
    Sample immediately and offload blocking measurements to a thread.
    The supervisor owns the response to a reported reserve breach.

    Node usage scope: Worker - Watches reserve headroom for a running attempt.
    """
    if not isfinite(poll_interval_s) or poll_interval_s <= 0.0:
        raise ValueError("poll_interval_s must be positive and finite.")

    while not finished.is_set():
        _, memory, disk = await asyncio.to_thread(monitor.sample)
        if finished.is_set():
            break

        exhausted: list[Literal["memory", "disk"]] = []
        if memory[2] == 0:
            exhausted.append("memory")
        if disk[2] == 0:
            exhausted.append("disk")
        if exhausted:
            return tuple(exhausted)

        try:
            await asyncio.wait_for(finished.wait(), timeout=poll_interval_s)
        except TimeoutError:
            continue

    return ()


async def enforce_worker_resource_limits(
    monitor: WorkerResourceMonitor,
    finished: asyncio.Event,
    stop_attempt: Callable[[], Awaitable[None]],
    *,
    poll_interval_s: float,
) -> tuple[Literal["memory", "disk"], ...]:
    """Request shutdown when worker RAM or disk reserve headroom is exhausted.

    Parameters
    ----------
    monitor : WorkerResourceMonitor
        Configuration and reader for fresh resource measurements.
    finished : asyncio.Event
        Supervisor-owned completion signal for the attempt.
    stop_attempt : callable
        Supervisor operation that resolves any in-flight lifecycle work
        and shuts down the affected attempt.
    poll_interval_s : float
        Positive finite delay in seconds between watchdog observations.

    Returns
    -------
    tuple
        Exhausted resources after shutdown completes, or an empty tuple
        when the attempt finishes normally.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the interval, reserves, or measured resource values are invalid.

    Notes
    -----
    Measurement and shutdown errors propagate to the supervisor. The
    supplied shutdown operation owns synchronization with boundary calls.
    Each shutdown decision uses a fresh observation after any earlier reserve
    shutdown on the same monitor. The observation describes worker-wide
    pressure and cannot identify its source.

    Node usage scope: Worker - Acts on exhausted worker reserves for one attempt.
    """
    while True:
        exhausted = await watch_worker_resource_reserves(monitor, finished, poll_interval_s=poll_interval_s)
        if not exhausted:
            return ()

        # Recheck after earlier cleanup because it may have restored either reserve.
        async with monitor._reserve_shutdown_lock:
            if finished.is_set():
                return ()
            _, memory, disk = await asyncio.to_thread(monitor.sample)
            if finished.is_set():
                return ()

            current: list[Literal["memory", "disk"]] = []
            if memory[2] == 0:
                current.append("memory")
            if disk[2] == 0:
                current.append("disk")
            if current:
                await stop_attempt()
                return tuple(current)


def calculate_oci_attempt_memory_budget(
    memory_headroom: int,
    commitments: tuple[tuple[int, int], ...],
    *,
    requested_bytes: int,
    minimum_bytes: int,
) -> int:
    """Calculate an OCI attempt's RAM cap from uncommitted worker headroom.

    Parameters
    ----------
    memory_headroom : int
        Current available bytes above the worker RAM reserve.
    commitments : tuple of tuple of int
        Reserved cap and observed charge, in bytes, for each pending or
        active attempt. A charge must already be reflected in memory_headroom.
        A pending attempt with no charge contributes zero observed bytes.
    requested_bytes : int
        Preferred RAM cap for the new attempt.
    minimum_bytes : int
        Smallest usable RAM cap for the new attempt.

    Returns
    -------
    int
        RAM cap to reserve before starting the boundary.

    Raises
    ------
    ValueError
        If headroom, a commitment, or either requested bound is invalid.
    RuntimeError
        If uncommitted headroom is below the minimum.

    Notes
    -----
    The caller owns the shared reservation ledger and serializes the
    observation, calculation, and reservation commit with other admissions.

    Node usage scope: Worker - Calculates the RAM reservation for an OCI attempt.
    """
    if memory_headroom < 0:
        raise ValueError("Worker RAM headroom must be nonnegative.")
    if not 0 < minimum_bytes <= requested_bytes:
        raise ValueError("OCI RAM bounds must satisfy 0 < minimum_bytes <= requested_bytes.")

    # Deduct only future growth because the current charge has reduced headroom.
    outstanding_bytes = 0
    for cap_bytes, charged_bytes in commitments:
        if cap_bytes < 1 or charged_bytes < 0:
            raise ValueError("OCI RAM commitments require a positive cap and a nonnegative charge.")
        outstanding_bytes += max(0, cap_bytes - charged_bytes)

    budget = min(requested_bytes, memory_headroom - outstanding_bytes)
    if budget < minimum_bytes:
        raise RuntimeError("Worker RAM headroom cannot cover the minimum OCI attempt budget.")
    return budget


async def start_worker_attempt(
    monitor: WorkerResourceMonitor,
    start_attempt: Callable[[int], Awaitable[None]],
    *,
    reserved_cpus: int,
    requested_cpus: int,
) -> None:
    """Check current worker headroom before starting an attempt.

    Parameters
    ----------
    monitor : WorkerResourceMonitor
        Configuration and reader for fresh resource measurements.
    start_attempt : callable
        Supervisor startup operation that accepts the admitted CPU quota.
    reserved_cpus : int
        Logical CPUs already reserved by active attempts.
    requested_cpus : int
        Positive CPU quota requested for the new attempt.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If a measurement, reserve, or requested CPU count is invalid.
    RuntimeError
        If the worker lacks headroom for the attempt.

    Notes
    -----
    The supervisor serializes admission and owns reservation updates.
    Measurement and startup errors propagate to the supervisor.

    Node usage scope: Worker - Checks live headroom before starting an attempt.
    """
    cpu, memory, disk = await asyncio.to_thread(monitor.sample)
    check_worker_resource_headroom(
        cpu_capacity=cpu,
        reserved_cpus=reserved_cpus,
        requested_cpus=requested_cpus,
        memory_headroom=memory[2],
        disk_headroom=disk[2],
    )
    await start_attempt(requested_cpus)


def reserve_worker_attempt_cpus(
    reservations: dict[AttemptId, int],
    attempt_id: AttemptId,
    requested_cpus: int,
) -> int:
    """Record a pending CPU reservation and return the previous total.

    Parameters
    ----------
    reservations : dict
        Worker-owned map from attempt identifiers to reserved logical CPUs.
    attempt_id : AttemptId
        Identifier of the attempt entering admission.
    requested_cpus : int
        Positive logical CPU quota requested by this attempt.

    Returns
    -------
    int
        Total logical CPUs already reserved before this request. Pass this
        value to the live headroom check for the new attempt.

    Raises
    ------
    TypeError
        If an argument has an incorrect runtime type.
    ValueError
        If the request is nonpositive or the attempt already has a reservation.

    Notes
    -----
    Use one reservation map per worker on its supervisor event loop. Record
    the request before awaiting admission so later requests see it. The
    caller removes the entry after admission rejection or confirmed shutdown.

    Node usage scope: Worker - Accounts for CPU quotas during attempt admission and execution.
    """
    if requested_cpus < 1:
        raise ValueError("requested_cpus must be positive.")
    if attempt_id in reservations:
        raise ValueError("The attempt already has a CPU reservation.")

    reserved_cpus = sum(reservations.values())
    reservations[attempt_id] = requested_cpus
    return reserved_cpus
