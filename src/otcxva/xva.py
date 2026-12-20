"""Exposure profiles and unilateral/bilateral valuation-adjustment estimates."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .models import CreditConfig, SimulationConfig
from .simulation import ou_stationary_variance


def dynamic_im_profile(
    values: np.ndarray,
    mpor_steps: int,
    confidence: float = 0.99,
    default_steps: int | None = None,
) -> np.ndarray:
    """Estimate a simple MPOR mark-to-market-change VaR profile.

    This is an experimental portfolio-level DIM proxy based on the empirical
    quantile of absolute close-out changes. It is not an ISDA SIMM calculation.
    """
    if values.ndim != 2 or values.shape[0] == 0 or mpor_steps < 0:
        raise ValueError("values must be non-empty 2-D and mpor_steps non-negative")
    if not np.all(np.isfinite(values)):
        raise ValueError("values must contain only finite values")
    if not 0.5 < confidence < 1:
        raise ValueError("confidence must be between 0.5 and 1")
    steps = values.shape[1] - mpor_steps - 1 if default_steps is None else default_steps
    if steps < 0 or steps + mpor_steps >= values.shape[1]:
        raise ValueError("values do not extend far enough beyond default horizon")
    result = np.zeros(steps + 1, dtype=float)
    for step in range(steps + 1):
        change = values[:, step + mpor_steps] - values[:, step]
        result[step] = np.quantile(np.abs(change), confidence)
    return result


def exposure_statistics(exposures: np.ndarray, confidence: float = 0.975) -> tuple[np.ndarray, np.ndarray]:
    """Return expected exposure and potential future exposure profiles."""
    if exposures.ndim != 2 or exposures.shape[0] == 0 or exposures.shape[1] == 0:
        raise ValueError("exposures must have non-empty shape (paths, times)")
    if not np.all(np.isfinite(exposures)) or np.any(exposures < 0):
        raise ValueError("exposures must be finite and non-negative")
    if not 0.5 < confidence < 1:
        raise ValueError("confidence must be between 0.5 and 1")
    return np.mean(exposures, axis=0), np.quantile(exposures, confidence, axis=0)


def _counterparty_cva(
    positive_exposure: np.ndarray,
    times: np.ndarray,
    config: CreditConfig,
    sim_config: SimulationConfig,
    factor_paths: np.ndarray,
) -> float:
    """Estimate CVA, with optional lognormal wrong-way intensity coupling."""
    if config.counterparty_hazard == 0 or config.loss_given_default == 0:
        return 0.0
    dt = float(times[1] - times[0]) if len(times) > 1 else 0.0
    if dt <= 0:
        return 0.0
    beta = config.wrong_way_beta
    survival = np.ones(positive_exposure.shape[0], dtype=float)
    cva = 0.0
    for step in range(len(times) - 1):
        if beta == 0:
            intensity = np.full(positive_exposure.shape[0], config.counterparty_hazard)
        else:
            variance = ou_stationary_variance(
                sim_config.mean_reversion, sim_config.volatility, float(times[step + 1])
            )
            if variance <= 0:
                z_score = np.zeros(positive_exposure.shape[0])
            else:
                z_score = factor_paths[:, step + 1, 0] / np.sqrt(variance)
            intensity = config.counterparty_hazard * np.exp(beta * z_score - 0.5 * beta**2)
        default_probability = survival * (-np.expm1(-intensity * dt))
        discount = np.exp(-config.discount_rate * times[step])
        cva += (
            config.loss_given_default
            * discount
            * float(np.mean(positive_exposure[:, step + 1] * default_probability))
        )
        survival *= np.exp(-intensity * dt)
    return float(cva)


def _own_dva(negative_exposure: np.ndarray, times: np.ndarray, config: CreditConfig) -> float:
    if config.own_hazard == 0:
        return 0.0
    dt = float(times[1] - times[0]) if len(times) > 1 else 0.0
    survival = np.exp(-config.own_hazard * times[:-1])
    interval_pd = survival * (-np.expm1(-config.own_hazard * dt))
    discounts = np.exp(-config.discount_rate * times[:-1])
    return float(
        config.loss_given_default
        * np.sum(discounts * np.mean(negative_exposure[:, 1:], axis=0) * interval_pd)
    )


def calculate_xva(
    net_closeout_values: np.ndarray,
    times: np.ndarray,
    config: CreditConfig,
    sim_config: SimulationConfig,
    factor_paths: np.ndarray,
    mpor_steps: int,
    portfolio_values: np.ndarray,
) -> dict[str, object]:
    """Calculate valuation adjustments for one netting set.

    CVA uses pathwise default probabilities when ``wrong_way_beta`` is non-zero.
    DVA, FVA and MVA are transparent approximations with their own assumptions.
    """
    if net_closeout_values.ndim != 2 or net_closeout_values.shape[1] != len(times):
        raise ValueError("net_closeout_values must match the supplied time grid")
    if not np.all(np.isfinite(net_closeout_values)) or not np.all(np.isfinite(times)):
        raise ValueError("close-out values and times must be finite")
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing and contain at least two points")
    if (factor_paths.ndim != 3 or factor_paths.shape[0] != net_closeout_values.shape[0]
            or factor_paths.shape[1] < len(times)
            or factor_paths.shape[2] != len(sim_config.tenors)):
        raise ValueError("factor_paths must match the exposure paths, times and tenor factors")
    if (portfolio_values.ndim != 2 or portfolio_values.shape[0] != net_closeout_values.shape[0]
            or not np.all(np.isfinite(portfolio_values))):
        raise ValueError("portfolio_values must be finite and match the exposure path count")
    if len(times) + mpor_steps > portfolio_values.shape[1]:
        raise ValueError("portfolio_values must extend beyond default times by MPOR")
    positive = np.maximum(net_closeout_values, 0.0)
    negative = np.maximum(-net_closeout_values, 0.0)
    ee, pfe = exposure_statistics(positive)
    ene = np.mean(negative, axis=0)
    dim = dynamic_im_profile(
        portfolio_values,
        mpor_steps=mpor_steps,
        confidence=config.dim_confidence,
        default_steps=len(times) - 1,
    )
    cva = _counterparty_cva(positive, times, config, sim_config, factor_paths)
    dva = _own_dva(negative, times, config)
    if len(times) > 1:
        dt = float(times[1] - times[0])
        discounts = np.exp(-config.discount_rate * times[:-1])
        fva = config.funding_spread * float(np.sum(discounts * ee[1:] * dt))
        mva = config.im_funding_spread * float(np.sum(discounts * dim[1:] * dt))
    else:
        fva = 0.0
        mva = 0.0
    return {
        "cva": cva,
        "dva": dva,
        "fva": fva,
        "mva": mva,
        "ee": ee,
        "pfe": pfe,
        "ene": ene,
        "dim": dim,
        "positive_exposure": positive,
        "negative_exposure": negative,
    }


def profiles_frame(times: np.ndarray, profiles: dict[str, np.ndarray]) -> pd.DataFrame:
    """Assemble named exposure and margin profiles for dashboard/report use."""
    columns = {"time_years": times}
    columns.update(profiles)
    return pd.DataFrame(columns)
