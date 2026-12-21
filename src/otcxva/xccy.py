"""Cashflow-based constant-notional cross-currency swap valuation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .curves import DiscountCurve


@dataclass(frozen=True)
class FixedLeg:
    """Fixed cashflow leg, with amounts in its own currency."""

    notional: float
    coupon_rate: float
    payment_times: tuple[float, ...]
    accrual_fractions: tuple[float, ...]
    pays: bool

    def __post_init__(self) -> None:
        times = np.asarray(self.payment_times, dtype=float)
        accruals = np.asarray(self.accrual_fractions, dtype=float)
        if self.notional <= 0 or not np.isfinite(self.notional):
            raise ValueError("leg notional must be finite and positive")
        if not np.isfinite(self.coupon_rate):
            raise ValueError("coupon_rate must be finite")
        if times.ndim != 1 or len(times) == 0 or len(times) != len(accruals):
            raise ValueError("payment times and accruals must be non-empty and equal length")
        if not np.all(np.isfinite(times)) or not np.all(np.isfinite(accruals)):
            raise ValueError("payment schedule must be finite")
        if np.any(times <= 0) or np.any(np.diff(times) <= 0) or np.any(accruals <= 0):
            raise ValueError("payment times and accrual fractions must be positive and increasing")


@dataclass(frozen=True)
class CrossCurrencySwap:
    """Pay one fixed leg and receive the other; NPV reported in domestic currency.

    Initial exchanges are omitted because the example assumes notionals are
    spot-equivalent at inception. Final principal exchanges are included.
    This is a constant-notional fixed/fixed CCS, not a resettable basis swap.
    """

    trade_id: str
    netting_set: str
    domestic_leg: FixedLeg
    foreign_leg: FixedLeg
    spot_domestic_per_foreign: float
    domestic_curve: DiscountCurve
    foreign_curve: DiscountCurve

    def __post_init__(self) -> None:
        if not self.trade_id or not self.netting_set:
            raise ValueError("trade_id and netting_set must be non-empty")
        if not np.isfinite(self.spot_domestic_per_foreign) or self.spot_domestic_per_foreign <= 0:
            raise ValueError("spot FX must be finite and positive")
        if self.domestic_leg.pays == self.foreign_leg.pays:
            raise ValueError("one leg must be paid and the other received")

    def npv_domestic(self) -> float:
        """Discount each currency leg on its own curve, then convert at spot."""
        domestic_pv = _fixed_leg_pv(self.domestic_leg, self.domestic_curve)
        foreign_pv = _fixed_leg_pv(self.foreign_leg, self.foreign_curve)
        signed_domestic = -domestic_pv if self.domestic_leg.pays else domestic_pv
        signed_foreign = -foreign_pv if self.foreign_leg.pays else foreign_pv
        return float(signed_domestic + self.spot_domestic_per_foreign * signed_foreign)


def _fixed_leg_pv(leg: FixedLeg, curve: DiscountCurve) -> float:
    times = np.asarray(leg.payment_times, dtype=float)
    accruals = np.asarray(leg.accrual_fractions, dtype=float)
    coupons = leg.notional * leg.coupon_rate * accruals
    principal = np.zeros_like(times)
    principal[-1] = leg.notional
    return float(np.sum((coupons + principal) * curve.discount(times)))
