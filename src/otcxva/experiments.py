"""Small, seeded hypothesis suite for the research dashboard."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from .data import demo_portfolio
from .engine import run_engine
from .models import CSAConfig, CreditConfig, SimulationConfig


def run_research_suite(base_paths: int = 1024, seed: int = 2026) -> dict[str, pd.DataFrame]:
    """Run deterministic first-pass experiments with common random numbers.

    These are hypothesis screens, not inferential claims: confidence intervals,
    parameter calibration and independent validation are follow-on work.
    """
    base = SimulationConfig(n_paths=base_paths, seed=seed)
    portfolio = demo_portfolio()

    # All-payer book aligns positive MTM with the first systematic rate factor.
    # A very high threshold switches off VM so this experiment isolates market-credit dependence.
    wwr_portfolio = [replace(trade, netting_set="CP-WWR", direction=1) for trade in portfolio]
    wwr_rows = []
    for beta in (-0.75, 0.0, 0.75, 1.25):
        result = run_engine(
            wwr_portfolio,
            base,
            CSAConfig(threshold=1.0e12, margin_interval_steps=1, mpor_steps=2),
            CreditConfig(wrong_way_beta=beta),
        )
        wwr_rows.append({"wrong_way_beta": beta, "cva": result.components["cva"]})

    collateral_rows = []
    for threshold, call_steps in ((0.0, 1), (250_000.0, 1), (500_000.0, 1), (250_000.0, 4)):
        result = run_engine(
            portfolio,
            base,
            CSAConfig(
                threshold=threshold,
                minimum_transfer_amount=50_000.0,
                margin_interval_steps=call_steps,
                mpor_steps=2,
            ),
            CreditConfig(),
        )
        collateral_rows.append(
            {
                "threshold": threshold,
                "call_interval_steps": call_steps,
                "cva": result.components["cva"],
                "peak_ee": float(result.profiles["ee"].max()),
            }
        )

    convergence_rows = []
    for paths in sorted({max(128, base_paths // 4), max(256, base_paths // 2), base_paths}):
        result = run_engine(
            portfolio,
            replace(base, n_paths=paths),
            CSAConfig(mpor_steps=2),
            CreditConfig(),
        )
        convergence_rows.append({"n_paths": paths, "cva": result.components["cva"]})

    return {
        "wrong_way_risk": pd.DataFrame(wwr_rows),
        "collateral": pd.DataFrame(collateral_rows),
        "monte_carlo_convergence": pd.DataFrame(convergence_rows),
    }
