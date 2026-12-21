"""Statistical backtesting diagnostics for exposure forecasts.

Rows must represent genuinely out-of-sample observations at a consistent
valuation horizon. The module does not infer historical observations from
simulated paths; the dashboard's internal example is labelled as synthetic.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from math import erfc, sqrt


@dataclass(frozen=True)
class BacktestResult:
    """Compact PFE coverage and expected-exposure forecast diagnostics."""

    n_observations: int
    n_exceptions: int
    exception_rate: float
    target_exception_rate: float
    kupiec_lr: float
    kupiec_p_value: float
    independence_lr: float
    independence_p_value: float
    conditional_coverage_lr: float
    conditional_coverage_p_value: float
    exceptions: np.ndarray
    ee_mae: float | None
    ee_rmse: float | None
    ee_bias: float | None

    def as_dict(self) -> dict[str, object]:
        """Return a UI-friendly mapping and one-row summary table."""
        return {
            "n_observations": self.n_observations,
            "n_exceptions": self.n_exceptions,
            "exception_rate": self.exception_rate,
            "target_exception_rate": self.target_exception_rate,
            "kupiec_lr": self.kupiec_lr,
            "kupiec_p_value": self.kupiec_p_value,
            "independence_lr": self.independence_lr,
            "independence_p_value": self.independence_p_value,
            "conditional_coverage_lr": self.conditional_coverage_lr,
            "conditional_coverage_p_value": self.conditional_coverage_p_value,
            "exceptions": self.exceptions,
            "ee_mae": self.ee_mae,
            "ee_rmse": self.ee_rmse,
            "ee_bias": self.ee_bias,
            "summary": pd.DataFrame([{
                "observations": self.n_observations,
                "exceptions": self.n_exceptions,
                "exception_rate": self.exception_rate,
                "target_rate": self.target_exception_rate,
                "Kupiec LR": self.kupiec_lr,
                "Kupiec p": self.kupiec_p_value,
                "Independence LR": self.independence_lr,
                "Independence p": self.independence_p_value,
                "Conditional coverage LR": self.conditional_coverage_lr,
                "Conditional coverage p": self.conditional_coverage_p_value,
            }]),
        }


def _bernoulli_log_likelihood(successes: int, trials: int, probability: float) -> float:
    """Bernoulli log likelihood with well-defined boundary probabilities."""
    failures = trials - successes
    if probability <= 0.0:
        return 0.0 if successes == 0 else -np.inf
    if probability >= 1.0:
        return 0.0 if failures == 0 else -np.inf
    return successes * np.log(probability) + failures * np.log1p(-probability)


def _chi2_1_sf(statistic: float) -> float:
    """Survival function of chi-square(1), avoiding a SciPy runtime dependency."""
    return float(erfc(sqrt(max(statistic, 0.0) / 2.0)))


def _likelihood_ratio(null_ll: float, alternative_ll: float) -> float:
    if np.isneginf(null_ll) and np.isneginf(alternative_ll):
        return 0.0
    return float(max(0.0, 2.0 * (alternative_ll - null_ll)))


def backtest_exposure_forecasts(
    data: pd.DataFrame,
    observed_col: str = "observed_exposure",
    pfe_col: str = "pfe_975",
    expected_col: str = "predicted_ee",
    target_exception_rate: float = 0.025,
) -> dict[str, object]:
    """Evaluate PFE coverage, exception clustering and optional EE forecasts.

    Required columns are observed positive exposure and a pre-computed PFE
    forecast. An exception is strictly observed > PFE. Optional predicted EE
    is assessed with MAE, RMSE and signed bias (forecast minus observation).
    """
    if not 0.0 < target_exception_rate < 1.0:
        raise ValueError("target_exception_rate must lie strictly between zero and one")
    required = [observed_col, pfe_col]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if len(data) < 2:
        raise ValueError("at least two observations are required for independence testing")
    if "date" in data.columns:
        dates = pd.Index(data["date"])
        if dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
            raise ValueError("date values must be non-missing, unique and increasing")
    observed = data[observed_col].to_numpy(dtype=float)
    pfe = data[pfe_col].to_numpy(dtype=float)
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(pfe)):
        raise ValueError("observed exposure and PFE forecasts must be finite")
    if np.any(observed < 0.0) or np.any(pfe < 0.0):
        raise ValueError("positive exposure and PFE forecasts must be non-negative")

    exceptions = observed > pfe
    n = int(len(exceptions))
    k = int(exceptions.sum())
    rate = k / n

    # Kupiec unconditional-coverage LR: H0 exception probability = alpha.
    null_ll = _bernoulli_log_likelihood(k, n, target_exception_rate)
    alternative_ll = _bernoulli_log_likelihood(k, n, rate)
    kupiec_lr = _likelihood_ratio(null_ll, alternative_ll)

    # Christoffersen first-order independence LR, conditional on transition counts.
    previous, current = exceptions[:-1], exceptions[1:]
    n00 = int(np.sum(~previous & ~current))
    n01 = int(np.sum(~previous & current))
    n10 = int(np.sum(previous & ~current))
    n11 = int(np.sum(previous & current))
    row0, row1 = n00 + n01, n10 + n11
    p01 = n01 / row0 if row0 else 0.0
    p11 = n11 / row1 if row1 else 0.0
    p = (n01 + n11) / (n - 1)
    ll_independent = _bernoulli_log_likelihood(n01 + n11, n - 1, p)
    ll_markov = (
        _bernoulli_log_likelihood(n01, row0, p01)
        + _bernoulli_log_likelihood(n11, row1, p11)
    )
    independence_lr = _likelihood_ratio(ll_independent, ll_markov)
    conditional_lr = kupiec_lr + independence_lr

    ee_mae = ee_rmse = ee_bias = None
    if expected_col in data.columns:
        predicted_ee = data[expected_col].to_numpy(dtype=float)
        if not np.all(np.isfinite(predicted_ee)) or np.any(predicted_ee < 0.0):
            raise ValueError("predicted EE forecasts must be finite and non-negative")
        errors = predicted_ee - observed
        ee_mae = float(np.mean(np.abs(errors)))
        ee_rmse = float(np.sqrt(np.mean(errors**2)))
        ee_bias = float(np.mean(errors))

    result = BacktestResult(
        n_observations=n,
        n_exceptions=k,
        exception_rate=rate,
        target_exception_rate=float(target_exception_rate),
        kupiec_lr=kupiec_lr,
        kupiec_p_value=_chi2_1_sf(kupiec_lr),
        independence_lr=independence_lr,
        independence_p_value=_chi2_1_sf(independence_lr),
        conditional_coverage_lr=conditional_lr,
        conditional_coverage_p_value=float(np.exp(-conditional_lr / 2.0)),
        exceptions=exceptions,
        ee_mae=ee_mae,
        ee_rmse=ee_rmse,
        ee_bias=ee_bias,
    )
    return result.as_dict()
