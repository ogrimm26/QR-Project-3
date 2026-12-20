"""Stylised swap valuation and netting-set aggregation."""

from __future__ import annotations

import numpy as np

from .models import SwapTrade


def swap_annuity(time: float, maturity: float, discount_rate: float, frequency: float = 0.5) -> float:
    """Return a deterministic fixed-leg annuity on a regular coupon schedule."""
    if time < 0 or maturity < 0 or frequency <= 0:
        raise ValueError("time and maturity must be non-negative; frequency must be positive")
    if time >= maturity:
        return 0.0
    first_payment = (np.floor(time / frequency) + 1.0) * frequency
    payment_dates = np.arange(first_payment, maturity + 1e-10, frequency)
    if payment_dates.size == 0:
        return 0.0
    return float(np.sum(frequency * np.exp(-discount_rate * (payment_dates - time))))


def value_portfolio(
    factor_paths: np.ndarray,
    times: np.ndarray,
    trades: list[SwapTrade],
    tenors: tuple[float, ...],
    discount_rate: float,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Value swaps as ``direction * N * annuity * (par_rate - fixed_rate)``.

    Returns netting-set values, the corresponding ordered netting-set names,
    and individual trade values. The frozen-annuity approximation is designed
    for controlled exposure experiments, not production valuation.
    """
    if factor_paths.ndim != 3:
        raise ValueError("factor_paths must have shape (paths, times, factors)")
    if times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times)):
        raise ValueError("times must be a finite one-dimensional grid with at least two points")
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing")
    if not np.all(np.isfinite(factor_paths)):
        raise ValueError("factor_paths must contain only finite values")
    if factor_paths.shape[1] != len(times):
        raise ValueError("factor_paths and times have inconsistent time dimensions")
    if factor_paths.shape[2] != len(tenors):
        raise ValueError("factor_paths and tenors have inconsistent factor dimensions")
    if not trades:
        raise ValueError("portfolio must contain at least one trade")

    netting_sets = sorted({trade.netting_set for trade in trades})
    set_index = {name: index for index, name in enumerate(netting_sets)}
    trade_values = np.zeros((factor_paths.shape[0], factor_paths.shape[1], len(trades)))

    for trade_index, trade in enumerate(trades):
        factor_index = int(np.argmin(np.abs(np.asarray(tenors) - trade.tenor)))
        rate_scenarios = trade.market_rate + factor_paths[:, :, factor_index]
        annuities = np.array(
            [swap_annuity(float(t), trade.maturity, discount_rate) for t in times],
            dtype=float,
        )
        trade_values[:, :, trade_index] = (
            trade.direction
            * trade.notional
            * annuities[np.newaxis, :]
            * (rate_scenarios - trade.fixed_rate)
        )

    netting_values = np.zeros((factor_paths.shape[0], factor_paths.shape[1], len(netting_sets)))
    for trade_index, trade in enumerate(trades):
        netting_values[:, :, set_index[trade.netting_set]] += trade_values[:, :, trade_index]
    return netting_values, netting_sets, trade_values
