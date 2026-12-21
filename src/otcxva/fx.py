"""FX forwards and deliverable FX-forward valuation under covered interest parity."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .curves import DiscountCurve


@dataclass(frozen=True)
class FXForward:
    """Deliverable forward; quote is domestic currency units per foreign unit."""

    trade_id: str
    netting_set: str
    foreign_notional: float
    delivery_time: float
    strike: float
    spot: float
    domestic_curve: DiscountCurve
    foreign_curve: DiscountCurve

    def __post_init__(self) -> None:
        if not self.trade_id or not self.netting_set:
            raise ValueError("trade_id and netting_set must be non-empty")
        vals = (self.foreign_notional, self.delivery_time, self.strike, self.spot)
        if not np.all(np.isfinite(vals)):
            raise ValueError("FX-forward inputs must be finite")
        if self.foreign_notional <= 0 or self.delivery_time <= 0 or self.strike <= 0 or self.spot <= 0:
            raise ValueError("notional, maturity, strike and spot must be positive")

    def forward_rate(self) -> float:
        return fx_forward_rate(self.spot, self.delivery_time, self.domestic_curve, self.foreign_curve)

    def npv_domestic(self) -> float:
        """Value to the party receiving foreign and paying strike*notional domestic."""
        t = self.delivery_time
        return self.foreign_notional * (
            self.spot * self.foreign_curve.discount(t)
            - self.strike * self.domestic_curve.discount(t)
        )


def fx_forward_rate(
    spot_domestic_per_foreign: float,
    maturity: float,
    domestic_curve: DiscountCurve,
    foreign_curve: DiscountCurve,
) -> float:
    """CIP forward: F = S * DF_foreign / DF_domestic."""
    if not np.isfinite(spot_domestic_per_foreign) or spot_domestic_per_foreign <= 0:
        raise ValueError("spot FX must be finite and positive")
    if not np.isfinite(maturity) or maturity < 0:
        raise ValueError("maturity must be finite and non-negative")
    return float(
        spot_domestic_per_foreign
        * foreign_curve.discount(maturity)
        / domestic_curve.discount(maturity)
    )
