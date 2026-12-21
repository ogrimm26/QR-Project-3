"""Statistical diagnostics and forecast-snapshot utilities for exposure backtests.

Historical tests require forecasts timestamped before their realised observations.
The simulation holdout helper is a pipeline diagnostic only, never historical evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import erfc, sqrt

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    """PFE coverage, exception dependence and expected-exposure diagnostics."""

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
    rolling_exception_rate: np.ndarray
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
            "rolling_exception_rate": self.rolling_exception_rate,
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


def simulation_holdout_panel(
    result: object,
    confidence_level: float = 0.975,
    holdout_path: int = 0,
) -> pd.DataFrame:
    """Create a pseudo-out-of-sample panel from one held-out Monte Carlo path.

    All netting sets are summed within each path (not netted against one another).
    Forecast quantiles and EE use every path except the selected holdout. This is
    useful for exercising the data pipeline, but simulated paths are not historical
    observations and temporal dependence remains in the held-out path.
    """
    paths = np.asarray(result.exposure_paths, dtype=float)
    times = np.asarray(result.times, dtype=float)
    if paths.ndim != 3 or paths.shape[1] != len(times) or paths.shape[2] < 1:
        raise ValueError("exposure_paths must have shape (paths, times, netting_sets)")
    if paths.shape[0] < 3:
        raise ValueError("at least three paths are required for a holdout and forecast sample")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")
    if not isinstance(holdout_path, (int, np.integer)) or not 0 <= holdout_path < paths.shape[0]:
        raise ValueError("holdout_path must identify an available simulation path")
    if not np.all(np.isfinite(paths)) or np.any(paths < 0.0):
        raise ValueError("exposure paths must be finite and non-negative")
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
        raise ValueError("simulation times must be finite and strictly increasing")

    portfolio_paths = paths.sum(axis=2)
    forecast_paths = np.delete(portfolio_paths, holdout_path, axis=0)
    alpha = 1.0 - confidence_level
    pfe_column = f"pfe_{int(round(confidence_level * 1000))}"
    return pd.DataFrame({
        "time_years": times,
        "observed_exposure": portfolio_paths[holdout_path],
        pfe_column: np.quantile(forecast_paths, confidence_level, axis=0),
        "predicted_ee": forecast_paths.mean(axis=0),
    }).assign(target_exception_rate=alpha)


def _bernoulli_log_likelihood(successes: int, trials: int, probability: float) -> float:
    """Bernoulli log likelihood with well-defined boundary probabilities."""
    failures = trials - successes
    if probability <= 0.0:
        return 0.0 if successes == 0 else -np.inf
    if probability >= 1.0:
        return 0.0 if failures == 0 else -np.inf
    return successes * np.log(probability) + failures * np.log1p(-probability)


def _chi2_1_sf(statistic: float) -> float:
    """Survival function of chi-square(1)."""
    return float(erfc(sqrt(max(statistic, 0.0) / 2.0)))


def _likelihood_ratio(null_ll: float, alternative_ll: float) -> float:
    if np.isneginf(null_ll) and np.isneginf(alternative_ll):
        return 0.0
    return float(max(0.0, 2.0 * (alternative_ll - null_ll)))


def _validate_snapshot_scope(data: pd.DataFrame) -> None:
    """Reject mixed forecast horizons or portfolio scopes in a pooled test."""
    if {"forecast_asof", "observation_date"} & set(data.columns):
        if not {"forecast_asof", "observation_date"}.issubset(data.columns):
            raise ValueError("forecast_asof and observation_date must be supplied together")
        forecast_dates = pd.to_datetime(data["forecast_asof"], utc=True, errors="coerce")
        observation_dates = pd.to_datetime(data["observation_date"], utc=True, errors="coerce")
        if forecast_dates.isna().any() or observation_dates.isna().any():
            raise ValueError("forecast and observation timestamps must be valid")
        if not (forecast_dates < observation_dates).all():
            raise ValueError("every forecast_asof must precede its observation_date")
        if observation_dates.duplicated().any() or not observation_dates.is_monotonic_increasing:
            raise ValueError("observation_date values must be unique and increasing")

    if "date" in data.columns:
        dates = pd.Index(data["date"])
        if dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
            raise ValueError("date values must be non-missing, unique and increasing")

    # A single likelihood-ratio test assumes one coherent observation population.
    for column in ("netting_set", "portfolio_id", "currency", "horizon_days", "model_version"):
        if column in data.columns and data[column].isna().any():
            raise ValueError(f"{column} values must be present when the column is supplied")
        if column in data.columns and data[column].nunique(dropna=False) != 1:
            raise ValueError(
                f"mixed {column} values cannot be pooled; run separate backtests by {column}"
            )
    if "horizon_days" in data.columns:
        horizons = pd.to_numeric(data["horizon_days"], errors="coerce")
        if horizons.isna().any() or (horizons <= 0).any():
            raise ValueError("horizon_days must be positive numeric values")


def backtest_exposure_forecasts(
    data: pd.DataFrame,
    observed_col: str = "observed_exposure",
    pfe_col: str = "pfe_975",
    expected_col: str = "predicted_ee",
    target_exception_rate: float = 0.025,
    rolling_window: int = 20,
) -> dict[str, object]:
    """Evaluate PFE coverage, exception clustering and optional EE forecasts.

    Each row must represent one observation at a common horizon, portfolio,
    currency and netting scope. If timestamps are provided, forecast_asof must
    strictly precede observation_date. Exceptions use observed exposure > PFE.
    """
    if not 0.0 < target_exception_rate < 1.0:
        raise ValueError("target_exception_rate must lie strictly between zero and one")
    if not isinstance(rolling_window, int) or rolling_window < 2:
        raise ValueError("rolling_window must be an integer of at least two")
    required = [observed_col, pfe_col]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if len(data) < 2:
        raise ValueError("at least two observations are required for independence testing")
    _validate_snapshot_scope(data)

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

    null_ll = _bernoulli_log_likelihood(k, n, target_exception_rate)
    alternative_ll = _bernoulli_log_likelihood(k, n, rate)
    kupiec_lr = _likelihood_ratio(null_ll, alternative_ll)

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

    window = min(rolling_window, n)
    rolling_rate = (
        pd.Series(exceptions.astype(float))
        .rolling(window=window, min_periods=window)
        .mean()
        .to_numpy()
    )

    ee_mae = ee_rmse = ee_bias = None
    if expected_col in data.columns:
        predicted_ee = data[expected_col].to_numpy(dtype=float)
        if not np.all(np.isfinite(predicted_ee)) or np.any(predicted_ee < 0.0):
            raise ValueError("predicted EE forecasts must be finite and non-negative")
        errors = predicted_ee - observed
        ee_mae = float(np.mean(np.abs(errors)))
        ee_rmse = float(np.sqrt(np.mean(errors**2)))
        ee_bias = float(np.mean(errors))

    return BacktestResult(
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
        rolling_exception_rate=rolling_rate,
        ee_mae=ee_mae,
        ee_rmse=ee_rmse,
        ee_bias=ee_bias,
    ).as_dict()


def build_forecast_snapshot(
    result: object,
    forecast_asof: str | pd.Timestamp,
    observation_date: str | pd.Timestamp,
    horizon_days: int,
    portfolio_id: str,
    currency: str,
    model_version: str,
) -> pd.DataFrame:
    """Archive one PFE/EE forecast row from an engine run for later realisation.

    The engine grid is measured in years using a 252-business-day convention.
    The nearest available simulation date must be within half a grid step of the
    requested horizon. Observed exposure remains NaN until the outcome is known.
    """
    if not isinstance(horizon_days, (int, np.integer)) or horizon_days <= 0:
        raise ValueError("horizon_days must be a positive integer")
    metadata = {"portfolio_id": portfolio_id, "currency": currency, "model_version": model_version}
    if any(not isinstance(value, str) or not value.strip() for value in metadata.values()):
        raise ValueError("portfolio_id, currency and model_version must be non-empty strings")

    asof = pd.to_datetime(forecast_asof, utc=True, errors="coerce")
    realised_at = pd.to_datetime(observation_date, utc=True, errors="coerce")
    if pd.isna(asof) or pd.isna(realised_at) or asof >= realised_at:
        raise ValueError("forecast_asof must be a valid timestamp before observation_date")

    times = np.asarray(result.times, dtype=float)
    profiles = result.profiles
    required = {"pfe_97_5", "ee"}
    if not required.issubset(profiles.columns):
        raise ValueError(f"engine profiles must contain columns {sorted(required)}")
    if len(times) != len(profiles) or len(times) < 2:
        raise ValueError("engine times and profiles must have matching lengths of at least two")
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
        raise ValueError("engine times must be finite and strictly increasing")

    target_years = horizon_days / 252.0
    index = int(np.argmin(np.abs(times - target_years)))
    step = float(np.median(np.diff(times)))
    if abs(float(times[index]) - target_years) > step / 2.0 + 1e-10:
        raise ValueError("requested horizon is not represented on the simulation grid")
    pfe = float(profiles.iloc[index]["pfe_97_5"])
    ee = float(profiles.iloc[index]["ee"])
    if not np.isfinite(pfe) or not np.isfinite(ee) or pfe < 0.0 or ee < 0.0:
        raise ValueError("engine PFE and EE forecasts must be finite and non-negative")

    return pd.DataFrame([{
        "forecast_asof": asof.isoformat(),
        "observation_date": realised_at.isoformat(),
        "horizon_days": int(horizon_days),
        "forecast_horizon_years": float(times[index]),
        "portfolio_id": portfolio_id.strip(),
        "currency": currency.strip().upper(),
        "model_version": model_version.strip(),
        "observed_exposure": np.nan,
        "pfe_975": pfe,
        "predicted_ee": ee,
    }])


def backtest_by_regime(
    data: pd.DataFrame,
    regime_col: str = "regime",
    observed_col: str = "observed_exposure",
    pfe_col: str = "pfe_975",
    expected_col: str = "predicted_ee",
    target_exception_rate: float = 0.025,
) -> pd.DataFrame:
    """Return PFE coverage diagnostics separately for each supplied market regime.

    Regime labels must be assigned independently of the realised exposure outcome
    (for example, using a pre-defined volatility or liquidity threshold). Groups
    with fewer than two observations are reported as insufficient rather than
    assigned misleading likelihood-ratio p-values.
    """
    if data.empty:
        raise ValueError("regime backtest data must not be empty")
    if not 0.0 < target_exception_rate < 1.0:
        raise ValueError("target_exception_rate must lie strictly between zero and one")
    missing = [column for column in (regime_col, observed_col, pfe_col) if column not in data.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if data[regime_col].isna().any() or (data[regime_col].astype(str).str.strip() == "").any():
        raise ValueError("regime labels must be present and non-empty")

    rows: list[dict[str, object]] = []
    for regime, group in data.groupby(regime_col, sort=False, dropna=False):
        row: dict[str, object] = {
            "regime": str(regime),
            "observations": int(len(group)),
            "exceptions": None,
            "exception_rate": None,
            "target_exception_rate": float(target_exception_rate),
            "kupiec_p_value": None,
            "independence_p_value": None,
            "conditional_coverage_p_value": None,
            "ee_mae": None,
            "ee_rmse": None,
            "ee_bias": None,
            "status": "ok",
        }
        if len(group) < 2:
            row["status"] = "insufficient observations"
            rows.append(row)
            continue
        result = backtest_exposure_forecasts(
            group.drop(columns=[regime_col]),
            observed_col=observed_col,
            pfe_col=pfe_col,
            expected_col=expected_col,
            target_exception_rate=target_exception_rate,
        )
        row.update({
            "exceptions": result["n_exceptions"],
            "exception_rate": result["exception_rate"],
            "kupiec_p_value": result["kupiec_p_value"],
            "independence_p_value": result["independence_p_value"],
            "conditional_coverage_p_value": result["conditional_coverage_p_value"],
            "ee_mae": result["ee_mae"],
            "ee_rmse": result["ee_rmse"],
            "ee_bias": result["ee_bias"],
        })
        rows.append(row)
    return pd.DataFrame(rows)
