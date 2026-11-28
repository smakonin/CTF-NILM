from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


WATT_MILLISECONDS_PER_WH = 3_600_000.0


def _integer_times(values: Any, *, name: str) -> np.ndarray:
    """Validate native millisecond times without rounding jittered readings."""
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain integer millisecond times")
    if array.dtype.kind == "f":
        if not np.all(np.isfinite(array)) or not np.all(array == np.floor(array)):
            raise ValueError(f"{name} must contain finite integer millisecond times")
        # Bounds are checked before conversion; float(int64.max) rounds upward.
        if np.any(array < -(2**63)) or np.any(array >= 2**63):
            raise ValueError(f"{name} is outside int64 range")
    elif array.dtype.kind == "u" and np.any(array > np.iinfo(np.int64).max):
        raise ValueError(f"{name} is outside int64 range")
    return np.asarray(array, dtype=np.int64)


@dataclass(frozen=True)
class CanonicalReadings:
    """One value or retained invalid marker for each exact native timestamp."""

    t_ms: np.ndarray
    p_w: np.ndarray
    stats: dict[str, int]


def canonicalize(t_ms: Any, p_w: Any) -> CanonicalReadings:
    """Sort and group exact timestamps, preserving conflicts as NaN markers.

    All readings in a usable group must be finite and exactly equal. Neither
    averaging, first/last selection, nor rounding nearby times is performed.
    Differences in other source fields cannot resolve an active-power conflict.
    """
    times = _integer_times(t_ms, name="t_ms")
    power = np.asarray(p_w, dtype=np.float64)
    if times.ndim != 1 or power.ndim != 1 or times.shape != power.shape:
        raise ValueError("t_ms and p_w must be equal-length one-dimensional arrays")
    if times.size > 1 and np.any(times[1:] < times[:-1]):
        order = np.argsort(times, kind="stable")
        times, power = times[order], power[order]
    stats = {
        "input_rows": int(times.size),
        "unique_timestamps": 0,
        "duplicate_timestamp_groups": 0,
        "duplicate_extra_rows": 0,
        "identical_finite_duplicate_groups": 0,
        "conflicting_power_groups": 0,
        "nonfinite_power_groups": 0,
        "invalid_timestamp_groups": 0,
    }
    if not times.size:
        return CanonicalReadings(times.copy(), power.copy(), stats)
    starts = np.r_[0, np.flatnonzero(times[1:] != times[:-1]) + 1]
    counts = np.diff(np.r_[starts, times.size])
    finite = np.isfinite(power)
    all_finite = np.logical_and.reduceat(finite, starts)
    minimum = np.minimum.reduceat(np.where(finite, power, np.inf), starts)
    maximum = np.maximum.reduceat(np.where(finite, power, -np.inf), starts)
    conflicting = minimum < maximum
    usable = all_finite & ~conflicting
    values = np.where(usable, minimum, np.nan)
    duplicate = counts > 1
    stats.update(
        unique_timestamps=int(starts.size),
        duplicate_timestamp_groups=int(np.count_nonzero(duplicate)),
        duplicate_extra_rows=int(times.size - starts.size),
        identical_finite_duplicate_groups=int(np.count_nonzero(duplicate & usable)),
        conflicting_power_groups=int(np.count_nonzero(conflicting)),
        nonfinite_power_groups=int(np.count_nonzero(~all_finite)),
        invalid_timestamp_groups=int(np.count_nonzero(~usable)),
    )
    return CanonicalReadings(times[starts], values, stats)
