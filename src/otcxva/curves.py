"""Deterministic multi-currency curve primitives for OTC FX and XCCY research.

Discount factors are interpolated linearly in log space. Flat zero-rate
extrapolation is used outside the quoted node range and is explicit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DiscountCurve:
    """Continuously-compounded zero curve with log-linear discount interpolation."""

    times: tuple[float, ...]
    zero_rates: tuple[float, ...]

    def __post_init__(self) -> None:
        t = np.asarray(self.times, dtype=float)
        r = np.asarray(self.zero_rates, dtype=float)
        if t.ndim != 1 or r.ndim != 1 or len(t) != len(r) or len(t) < 2:
            raise ValueError("times and zero_rates must be equal-length 1-D arrays with >= 2 nodes")
        if not np.all(np.isfinite(t)) or not np.all(np.isfinite(r)):
            raise ValueError("curve nodes must be finite")
        if t[0] != 0.0 or np.any(np.diff(t) <= 0):
            raise ValueError("curve times must start at zero and be strictly increasing")

    def discount(self, time: float | np.ndarray) -> float | np.ndarray:
        """Discount factor with flat zero-rate extrapolation."""
        x = np.asarray(time, dtype=float)
        if not np.all(np.isfinite(x)) or np.any(x < 0):
            raise ValueError("discount times must be finite and non-negative")
        nodes = np.asarray(self.times, dtype=float)
        log_df = -nodes * np.asarray(self.zero_rates, dtype=float)
        interpolated = np.interp(x, nodes, log_df)
        left = x < nodes[0]
        right = x > nodes[-1]
        interpolated = np.where(left, -x * self.zero_rates[0], interpolated)
        interpolated = np.where(right, -x * self.zero_rates[-1], interpolated)
        result = np.exp(interpolated)
        return float(result) if result.ndim == 0 else result
