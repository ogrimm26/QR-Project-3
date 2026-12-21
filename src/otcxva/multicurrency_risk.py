"""Finite-difference risk sensitivities for multi-currency OTC instruments."""
from __future__ import annotations

from dataclasses import replace

from .curves import DiscountCurve
from .fx import FXForward
from .xccy import CrossCurrencySwap


def parallel_bump(curve: DiscountCurve, bump: float) -> DiscountCurve:
    """Shift every continuously compounded zero-rate node by an absolute amount."""
    if bump == 0.0:
        return curve
    return replace(curve, zero_rates=tuple(rate + bump for rate in curve.zero_rates))


def fx_forward_sensitivities(trade: FXForward, bump: float = 1e-4) -> dict[str, float]:
    """Return spot delta and domestic/foreign parallel DV01 for an FX forward.

    DV01 is the NPV change for a +1bp parallel zero-rate shift, not a signed
    market-standard quote convention. The bump is applied to continuously
    compounded zero rates and the output is in domestic currency.
    """
    if bump <= 0:
        raise ValueError("bump must be positive")
    base = trade.npv_domestic()
    domestic_up = replace(trade, domestic_curve=parallel_bump(trade.domestic_curve, bump))
    foreign_up = replace(trade, foreign_curve=parallel_bump(trade.foreign_curve, bump))
    return {
        "spot_delta": trade.foreign_notional * trade.foreign_curve.discount(trade.delivery_time),
        "domestic_dv01": domestic_up.npv_domestic() - base,
        "foreign_dv01": foreign_up.npv_domestic() - base,
    }


def xccy_swap_sensitivities(trade: CrossCurrencySwap, bump: float = 1e-4) -> dict[str, float]:
    """Return spot delta and both curve DV01s for a fixed/fixed XCCY swap."""
    if bump <= 0:
        raise ValueError("bump must be positive")
    base = trade.npv_domestic()
    domestic_up = replace(trade, domestic_curve=parallel_bump(trade.domestic_curve, bump))
    foreign_up = replace(trade, foreign_curve=parallel_bump(trade.foreign_curve, bump))
    from .xccy import _fixed_leg_pv

    foreign_signed_pv = _fixed_leg_pv(trade.foreign_leg, trade.foreign_curve)
    foreign_sign = -1.0 if trade.foreign_leg.pays else 1.0
    return {
        "spot_delta": foreign_sign * foreign_signed_pv,
        "domestic_dv01": domestic_up.npv_domestic() - base,
        "foreign_dv01": foreign_up.npv_domestic() - base,
    }
