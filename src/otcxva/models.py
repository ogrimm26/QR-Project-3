"""Validated configuration and trade objects for the OTC XVA lab."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_TENORS = (2.0, 5.0, 10.0, 30.0)
DEFAULT_CORRELATION = (
    (1.00, 0.88, 0.73, 0.55),
    (0.88, 1.00, 0.86, 0.68),
    (0.73, 0.86, 1.00, 0.84),
    (0.55, 0.68, 0.84, 1.00),
)


@dataclass(frozen=True)
class SimulationConfig:
    """Exact-discretisation Gaussian OU model for key-rate shocks.

    ``horizon`` is the default-risk horizon. The engine extends simulation by
    ``mpor_steps * dt`` to generate close-out values beyond the default time.
    Volatility is an annualised absolute rate volatility, not a percentage.
    """

    horizon: float = 10.0
    dt: float = 1.0 / 52.0
    n_paths: int = 2048
    mean_reversion: float = 0.08
    volatility: float = 0.0065
    tenors: tuple[float, ...] = DEFAULT_TENORS
    correlation: tuple[tuple[float, ...], ...] = DEFAULT_CORRELATION
    seed: int = 2026
    antithetic: bool = True

    def __post_init__(self) -> None:
        scalar_values = (self.horizon, self.dt, self.mean_reversion, self.volatility)
        if not np.all(np.isfinite(scalar_values)):
            raise ValueError("simulation parameters must be finite")
        if self.horizon <= 0 or self.dt <= 0:
            raise ValueError("horizon and dt must be positive")
        steps = self.horizon / self.dt
        if not np.isclose(steps, round(steps), atol=1e-9):
            raise ValueError("horizon must be an integer multiple of dt")
        if int(self.n_paths) != self.n_paths or self.n_paths < 2:
            raise ValueError("n_paths must be an integer of at least 2")
        if int(self.seed) != self.seed or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.mean_reversion < 0 or self.volatility < 0:
            raise ValueError("mean_reversion and volatility cannot be negative")
        if not self.tenors or not np.all(np.isfinite(self.tenors)) or any(t <= 0 for t in self.tenors):
            raise ValueError("tenors must be a non-empty sequence of finite positive values")
        corr = np.asarray(self.correlation, dtype=float)
        if not np.all(np.isfinite(corr)):
            raise ValueError("correlation matrix must contain only finite values")
        n = len(self.tenors)
        if corr.shape != (n, n):
            raise ValueError("correlation shape must match the number of tenors")
        if not np.allclose(corr, corr.T, atol=1e-10):
            raise ValueError("correlation matrix must be symmetric")
        if not np.allclose(np.diag(corr), 1.0, atol=1e-10):
            raise ValueError("correlation matrix must have a unit diagonal")
        if np.min(np.linalg.eigvalsh(corr)) <= 0:
            raise ValueError("correlation matrix must be positive definite")

    @property
    def n_steps(self) -> int:
        return int(round(self.horizon / self.dt))


@dataclass(frozen=True)
class CSAConfig:
    """Simplified bilateral variation-margin terms used in the experiment."""

    threshold: float = 0.0
    minimum_transfer_amount: float = 0.0
    margin_interval_steps: int = 1
    mpor_steps: int = 2

    def __post_init__(self) -> None:
        if not np.all(np.isfinite((self.threshold, self.minimum_transfer_amount))):
            raise ValueError("CSA amounts must be finite")
        if self.threshold < 0 or self.minimum_transfer_amount < 0:
            raise ValueError("threshold and minimum_transfer_amount cannot be negative")
        if (int(self.margin_interval_steps) != self.margin_interval_steps
                or int(self.mpor_steps) != self.mpor_steps):
            raise ValueError("margin interval and MPOR must be integer step counts")
        if self.margin_interval_steps < 1 or self.mpor_steps < 0:
            raise ValueError("margin_interval_steps must be >= 1 and mpor_steps must be >= 0")


@dataclass(frozen=True)
class CreditConfig:
    """Credit, funding and discount assumptions for valuation adjustments."""

    counterparty_hazard: float = 0.015
    own_hazard: float = 0.010
    loss_given_default: float = 0.60
    discount_rate: float = 0.030
    funding_spread: float = 0.010
    im_funding_spread: float = 0.008
    wrong_way_beta: float = 0.0
    dim_confidence: float = 0.99

    def __post_init__(self) -> None:
        values = (self.counterparty_hazard, self.own_hazard, self.loss_given_default,
                  self.discount_rate, self.funding_spread, self.im_funding_spread,
                  self.wrong_way_beta, self.dim_confidence)
        if not np.all(np.isfinite(values)):
            raise ValueError("credit and funding parameters must be finite")
        if self.counterparty_hazard < 0 or self.own_hazard < 0:
            raise ValueError("hazard rates cannot be negative")
        if not 0 <= self.loss_given_default <= 1:
            raise ValueError("loss_given_default must be in [0, 1]")
        if self.discount_rate <= -1:
            raise ValueError("discount_rate must be greater than -100%")
        if self.funding_spread < 0 or self.im_funding_spread < 0:
            raise ValueError("funding spreads cannot be negative")
        if abs(self.wrong_way_beta) > 2.0:
            raise ValueError("wrong_way_beta must be between -2 and 2")
        if not 0.5 < self.dim_confidence < 1:
            raise ValueError("dim_confidence must be between 0.5 and 1")


@dataclass(frozen=True)
class SwapTrade:
    """A stylised single-currency vanilla interest-rate swap.

    ``direction=+1`` means pay fixed / receive floating; ``-1`` means
    receive fixed / pay floating. The mark-to-market uses a frozen-annuity
    par-swap-rate representation and is intentionally not a full curve pricer.
    """

    trade_id: str
    netting_set: str
    notional: float
    maturity: float
    fixed_rate: float
    market_rate: float
    tenor: float
    direction: int

    def __post_init__(self) -> None:
        if not self.trade_id or not self.netting_set:
            raise ValueError("trade_id and netting_set must be non-empty")
        numeric = (self.notional, self.maturity, self.fixed_rate, self.market_rate, self.tenor)
        if not np.all(np.isfinite(numeric)):
            raise ValueError("trade numeric fields must be finite")
        if self.notional <= 0 or self.maturity <= 0 or self.tenor <= 0:
            raise ValueError("notional, maturity and tenor must be positive")
        if self.direction not in (-1, 1):
            raise ValueError("direction must be +1 (pay fixed) or -1 (receive fixed)")
        if not np.isfinite(self.fixed_rate) or not np.isfinite(self.market_rate):
            raise ValueError("fixed_rate and market_rate must be finite")
