"""End-to-end OTC swap exposure and XVA simulation."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace

import numpy as np
import pandas as pd

from .collateral import closeout_net_values, collateral_path
from .models import CSAConfig, CreditConfig, SimulationConfig, SwapTrade
from .portfolio import value_portfolio
from .simulation import simulate_rate_factors
from .xva import calculate_xva


@dataclass
class SimulationResult:
    """Complete output of one reproducible OTC XVA run."""

    times: np.ndarray
    factor_paths: np.ndarray
    netting_sets: list[str]
    netting_values: np.ndarray
    collateral: np.ndarray
    closeout_values: np.ndarray
    exposure_paths: np.ndarray
    profiles: pd.DataFrame
    components: dict[str, float]
    gross_epe: float
    netted_epe: float
    netting_benefit: float
    trade_values: np.ndarray

    @property
    def total_xva(self) -> float:
        """CVA minus DVA plus the funding and initial-margin costs."""
        return self.components["cva"] - self.components["dva"] + self.components["fva"] + self.components["mva"]


def run_engine(
    trades: list[SwapTrade],
    sim_config: SimulationConfig | None = None,
    csa: CSAConfig | None = None,
    credit: CreditConfig | None = None,
) -> SimulationResult:
    """Run path generation, portfolio valuation, collateral and XVA metrics."""
    if not trades:
        raise ValueError("trades must not be empty")
    sim_config = sim_config or SimulationConfig()
    csa = csa or CSAConfig()
    credit = credit or CreditConfig()
    max_maturity = max(trade.maturity for trade in trades)
    if max_maturity > sim_config.horizon + 1e-10:
        raise ValueError("simulation horizon must cover the longest trade maturity")

    extended_horizon = sim_config.horizon + csa.mpor_steps * sim_config.dt
    times, factor_paths = simulate_rate_factors(sim_config, horizon=extended_horizon)
    netting_values, netting_sets, trade_values = value_portfolio(
        factor_paths, times, trades, sim_config.tenors, credit.discount_rate
    )
    default_steps = sim_config.n_steps
    default_times = times[: default_steps + 1]
    n_sets = len(netting_sets)
    closeouts = np.empty((factor_paths.shape[0], default_steps + 1, n_sets), dtype=float)
    exposure_paths = np.empty_like(closeouts)
    components = {"cva": 0.0, "dva": 0.0, "fva": 0.0, "mva": 0.0}
    total_ee = np.zeros(default_steps + 1)
    total_ene = np.zeros(default_steps + 1)
    total_pfe_paths = np.zeros((factor_paths.shape[0], default_steps + 1))
    total_dim = np.zeros(default_steps + 1)

    for index in range(n_sets):
        set_values = netting_values[:, :, index]
        set_collateral = collateral_path(set_values, csa)
        set_closeout = closeout_net_values(set_values, set_collateral, csa.mpor_steps, default_steps)
        closeouts[:, :, index] = set_closeout
        exposure_paths[:, :, index] = np.maximum(set_closeout, 0.0)
        result = calculate_xva(
            set_closeout, default_times, credit, sim_config, factor_paths, csa.mpor_steps, set_values
        )
        for key in components:
            components[key] += float(result[key])
        total_ee += np.asarray(result["ee"])
        total_ene += np.asarray(result["ene"])
        total_pfe_paths += np.asarray(result["positive_exposure"])
        total_dim += np.asarray(result["dim"])

    aggregate_pfe = np.quantile(total_pfe_paths, 0.975, axis=0)
    # Compare gross and netted MTM on the same dates before CSA/MPOR effects.
    gross_positive = np.maximum(trade_values[:, : default_steps + 1, :], 0.0).sum(axis=2)
    netted_positive = np.maximum(netting_values[:, : default_steps + 1, :], 0.0).sum(axis=2)
    gross_epe = float(np.mean(gross_positive[:, 1:]))
    netted_epe = float(np.mean(netted_positive[:, 1:]))
    netting_benefit = max(gross_epe - netted_epe, 0.0)

    profiles = pd.DataFrame(
        {
            "time_years": default_times,
            "ee": total_ee,
            "pfe_97_5": aggregate_pfe,
            "ene": total_ene,
            "dim_proxy": total_dim,
        }
    )
    return SimulationResult(
        times=default_times,
        factor_paths=factor_paths,
        netting_sets=netting_sets,
        netting_values=netting_values,
        collateral=np.stack(
            [collateral_path(netting_values[:, :, i], csa)[:, : default_steps + 1] for i in range(n_sets)],
            axis=2,
        ),
        closeout_values=closeouts,
        exposure_paths=exposure_paths,
        profiles=profiles,
        components=components,
        gross_epe=gross_epe,
        netted_epe=netted_epe,
        netting_benefit=netting_benefit,
        trade_values=trade_values,
    )
