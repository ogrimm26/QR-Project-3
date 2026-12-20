import numpy as np
import pytest

from otcxva.engine import run_engine
from otcxva.experiments import run_research_suite
from otcxva.data import demo_portfolio
from otcxva.models import CSAConfig, CreditConfig, SimulationConfig


@pytest.fixture(scope="module")
def research_suite():
    return run_research_suite(base_paths=128, seed=2026)


def test_wrong_way_screen_is_monotone_for_documented_payer_book(research_suite):
    """Positive beta increases CVA for this all-payer, positive-exposure setup."""
    frame = research_suite["wrong_way_risk"]
    assert frame["wrong_way_beta"].tolist() == [-0.75, 0.0, 0.75, 1.25]
    assert np.all(np.diff(frame["cva"].to_numpy()) > 0.0)


def test_collateral_screen_has_expected_threshold_direction_for_demo_book(research_suite):
    """Higher thresholds leave more unsecured exposure in this controlled book."""
    frame = research_suite["collateral"]
    weekly_calls = frame.loc[frame["call_interval_steps"] == 1].sort_values("threshold")
    assert np.all(np.diff(weekly_calls["cva"].to_numpy()) > 0.0)
    assert np.all(np.diff(weekly_calls["peak_ee"].to_numpy()) > 0.0)


def test_mc_ladder_is_ordered_and_finite_not_assumed_monotone(research_suite):
    frame = research_suite["monte_carlo_convergence"]
    assert frame["n_paths"].tolist() == [128, 256]
    assert np.all(np.isfinite(frame["cva"].to_numpy()))
    assert np.all(frame["cva"].to_numpy() >= 0.0)


def test_reported_netting_benefit_is_independent_of_csa_terms():
    config = SimulationConfig(n_paths=256, seed=44)
    portfolio = demo_portfolio()
    strict = run_engine(portfolio, config, CSAConfig(threshold=0.0), CreditConfig())
    loose = run_engine(portfolio, config, CSAConfig(threshold=500_000.0), CreditConfig())
    assert strict.netting_benefit == loose.netting_benefit
    assert strict.gross_epe == loose.gross_epe
    assert strict.netted_epe == loose.netted_epe
