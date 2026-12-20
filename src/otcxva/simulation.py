"""Correlated Gaussian OU path generation with exact time-step transitions."""

from __future__ import annotations

import numpy as np

from .models import SimulationConfig


def ou_step_variance(mean_reversion: float, volatility: float, dt: float) -> float:
    """Return the conditional variance of an OU increment over ``dt``."""
    if dt <= 0 or mean_reversion < 0 or volatility < 0:
        raise ValueError("dt must be positive and OU parameters non-negative")
    if mean_reversion == 0:
        return volatility**2 * dt
    return volatility**2 * (-np.expm1(-2.0 * mean_reversion * dt)) / (2.0 * mean_reversion)


def ou_stationary_variance(mean_reversion: float, volatility: float, time: float) -> float:
    """Return Var[X(t)] for an OU process started at zero."""
    if time < 0 or mean_reversion < 0 or volatility < 0:
        raise ValueError("time and OU parameters must be non-negative")
    if mean_reversion == 0:
        return volatility**2 * time
    return volatility**2 * (-np.expm1(-2.0 * mean_reversion * time)) / (2.0 * mean_reversion)


def simulate_rate_factors(config: SimulationConfig, horizon: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Simulate correlated tenor factors using exact OU transitions.

    Returns ``(times, factors)`` where factors has shape
    ``(n_paths, n_times, n_tenors)``. Antithetic pairs share the same seed and
    are generated before the exact OU transition is applied.
    """
    simulation_horizon = config.horizon if horizon is None else float(horizon)
    if simulation_horizon <= 0:
        raise ValueError("simulation horizon must be positive")
    steps_float = simulation_horizon / config.dt
    if not np.isclose(steps_float, round(steps_float), atol=1e-9):
        raise ValueError("simulation horizon must be an integer multiple of dt")
    n_steps = int(round(steps_float))
    n_factors = len(config.tenors)
    rng = np.random.default_rng(config.seed)
    base_count = (config.n_paths + 1) // 2 if config.antithetic else config.n_paths
    normals = rng.standard_normal((base_count, n_steps, n_factors))
    if config.antithetic:
        normals = np.concatenate((normals, -normals), axis=0)[: config.n_paths]

    correlation = np.asarray(config.correlation, dtype=float)
    cholesky = np.linalg.cholesky(correlation)
    correlated_normals = normals @ cholesky.T

    phi = np.exp(-config.mean_reversion * config.dt)
    step_std = np.sqrt(ou_step_variance(config.mean_reversion, config.volatility, config.dt))
    factors = np.zeros((config.n_paths, n_steps + 1, n_factors), dtype=float)
    for step in range(n_steps):
        factors[:, step + 1, :] = (
            phi * factors[:, step, :] + step_std * correlated_normals[:, step, :]
        )

    times = np.arange(n_steps + 1, dtype=float) * config.dt
    return times, factors
