import numpy as np
import pytest

from otcxva.models import CreditConfig, SimulationConfig
from otcxva.simulation import simulate_rate_factors
from otcxva.xva import calculate_xva, dynamic_im_profile, exposure_statistics


def _inputs():
    sim = SimulationConfig(horizon=1.0, dt=0.25, n_paths=20_000, seed=21, antithetic=False)
    times = np.arange(5) * 0.25
    rng = np.random.default_rng(21)
    factor_paths = rng.normal(0.0, 0.003, size=(sim.n_paths, 5, len(sim.tenors)))
    closeout = np.full((sim.n_paths, 5), 2_000_000.0)
    portfolio = np.full((sim.n_paths, 6), 2_000_000.0)
    return sim, times, factor_paths, closeout, portfolio


def test_zero_hazard_produces_zero_cva():
    sim, times, factors, closeout, portfolio = _inputs()
    result = calculate_xva(
        closeout, times, CreditConfig(counterparty_hazard=0.0, own_hazard=0.0),
        sim, factors, 1, portfolio,
    )
    assert result["cva"] == 0.0
    assert result["dva"] == 0.0


def test_flat_exposure_cva_matches_closed_form_discrete_hazard_sum():
    sim, times, factors, closeout, portfolio = _inputs()
    credit = CreditConfig(counterparty_hazard=0.02, own_hazard=0.0, loss_given_default=0.6,
                          discount_rate=0.0, funding_spread=0.0, im_funding_spread=0.0)
    result = calculate_xva(closeout, times, credit, sim, factors, 1, portfolio)
    dt = 0.25
    pd_increments = np.exp(-0.02 * times[:-1]) * (1.0 - np.exp(-0.02 * dt))
    expected = 0.6 * 2_000_000.0 * np.sum(pd_increments)
    assert result["cva"] == pytest.approx(expected, rel=1e-12)


def test_positive_wrong_way_loading_amplifies_cva_for_payer_exposure():
    sim = SimulationConfig(horizon=1.0, dt=0.25, n_paths=50_000, seed=101, antithetic=False)
    times = np.arange(5) * 0.25
    _, from_sim = simulate_rate_factors(sim)
    # Positive exposure increases with the first systematic rate factor.
    closeout = np.maximum(1_000_000.0 + 80_000_000.0 * from_sim[:, :5, 0], 0.0)
    portfolio = np.zeros((sim.n_paths, 6))
    portfolio[:, :5] = closeout
    common = dict(counterparty_hazard=0.02, own_hazard=0.0, funding_spread=0.0,
                  im_funding_spread=0.0, discount_rate=0.0)
    zero = calculate_xva(closeout, times, CreditConfig(wrong_way_beta=0.0, **common),
                         sim, from_sim, 1, portfolio)["cva"]
    wrong_way = calculate_xva(closeout, times, CreditConfig(wrong_way_beta=0.8, **common),
                              sim, from_sim, 1, portfolio)["cva"]
    assert wrong_way > zero


def test_exposure_statistics_and_dim_are_nonnegative():
    exposure = np.array([[0.0, 1.0, 2.0], [0.0, 3.0, 4.0]])
    ee, pfe = exposure_statistics(exposure)
    np.testing.assert_allclose(ee, [0.0, 2.0, 3.0])
    assert np.all(pfe >= ee)
    values = np.array([[0.0, 1.0, 3.0, 6.0], [0.0, -1.0, -3.0, -6.0]])
    dim = dynamic_im_profile(values, mpor_steps=1, confidence=0.95, default_steps=2)
    assert dim.shape == (3,)
    assert np.all(dim >= 0)


def test_credit_config_rejects_non_finite_wrong_way_loading():
    with pytest.raises(ValueError, match="finite"):
        CreditConfig(wrong_way_beta=np.nan)


def test_xva_rejects_factor_paths_with_incomplete_time_grid():
    sim, times, factors, closeout, portfolio = _inputs()
    with pytest.raises(ValueError, match="times and tenor factors"):
        calculate_xva(closeout, times, CreditConfig(), sim, factors[:, :-1], 1, portfolio)


def test_xva_rejects_non_finite_portfolio_values():
    sim, times, factors, closeout, portfolio = _inputs()
    portfolio[0, -1] = np.inf
    with pytest.raises(ValueError, match="portfolio_values must be finite"):
        calculate_xva(closeout, times, CreditConfig(), sim, factors, 1, portfolio)
