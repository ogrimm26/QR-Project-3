"""Deterministic synthetic data used by the dashboard and unit tests."""

from __future__ import annotations

from .models import SwapTrade


def demo_portfolio() -> list[SwapTrade]:
    """Create a small, deliberately mixed vanilla IRS book (INR notional units)."""
    return [
        SwapTrade("IRS-001", "CP-A", 100_000_000, 5.0, 0.0350, 0.0350, 5.0, +1),
        SwapTrade("IRS-002", "CP-A", 78_000_000, 5.0, 0.0350, 0.0350, 5.0, -1),
        SwapTrade("IRS-003", "CP-A", 45_000_000, 2.0, 0.0360, 0.0360, 2.0, +1),
        SwapTrade("IRS-004", "CP-B", 150_000_000, 10.0, 0.0340, 0.0340, 10.0, +1),
        SwapTrade("IRS-005", "CP-B", 112_000_000, 10.0, 0.0340, 0.0340, 10.0, -1),
        SwapTrade("IRS-006", "CP-C", 65_000_000, 2.0, 0.0360, 0.0360, 2.0, -1),
    ]
