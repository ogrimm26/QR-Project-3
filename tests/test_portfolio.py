import numpy as np

from otcxva.models import SimulationConfig, SwapTrade
from otcxva.portfolio import swap_annuity, value_portfolio
from otcxva.simulation import simulate_rate_factors


def test_par_swap_has_zero_initial_mark_to_market():
    config = SimulationConfig(horizon=2.0, dt=0.5, n_paths=32)
    times, factors = simulate_rate_factors(config, horizon=2.0)
    trade = SwapTrade("T1", "CP1", 10_000_000, 2.0, 0.04, 0.04, 2.0, +1)
    netting, names, trade_values = value_portfolio(factors, times, [trade], config.tenors, 0.03)
    assert names == ["CP1"]
    np.testing.assert_allclose(netting[:, 0, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(trade_values[:, 0, 0], 0.0, atol=1e-12)


def test_swap_direction_changes_the_sign_of_rate_delta():
    config = SimulationConfig(horizon=1.0, dt=0.25, n_paths=64)
    times, factors = simulate_rate_factors(config)
    payer = SwapTrade("P", "CP", 10_000_000, 1.0, 0.04, 0.04, 2.0, +1)
    receiver = SwapTrade("R", "CP", 10_000_000, 1.0, 0.04, 0.04, 2.0, -1)
    _, _, payer_values = value_portfolio(factors, times, [payer], config.tenors, 0.03)
    _, _, receiver_values = value_portfolio(factors, times, [receiver], config.tenors, 0.03)
    np.testing.assert_allclose(payer_values, -receiver_values, atol=1e-8)


def test_swap_annuity_is_positive_before_maturity_and_zero_after():
    assert swap_annuity(0.0, 5.0, 0.03) > 0
    assert swap_annuity(5.0, 5.0, 0.03) == 0
    assert swap_annuity(6.0, 5.0, 0.03) == 0

def test_offsetting_trades_net_only_inside_the_same_netting_set():
    config = SimulationConfig(horizon=1.0, dt=0.25, n_paths=32)
    times, factors = simulate_rate_factors(config)
    payer = SwapTrade("P", "CP-A", 10_000_000, 1.0, 0.04, 0.04, 2.0, +1)
    receiver_same = SwapTrade("R", "CP-A", 10_000_000, 1.0, 0.04, 0.04, 2.0, -1)
    receiver_other = SwapTrade("R2", "CP-B", 10_000_000, 1.0, 0.04, 0.04, 2.0, -1)

    same_set, same_names, _ = value_portfolio(
        factors, times, [payer, receiver_same], config.tenors, 0.03
    )
    separate_sets, separate_names, separate_trade_values = value_portfolio(
        factors, times, [payer, receiver_other], config.tenors, 0.03
    )

    assert same_names == ["CP-A"]
    np.testing.assert_allclose(same_set, 0.0, atol=1e-8)
    assert separate_names == ["CP-A", "CP-B"]
    np.testing.assert_allclose(separate_sets[:, :, 0], separate_trade_values[:, :, 0])
    np.testing.assert_allclose(separate_sets[:, :, 1], separate_trade_values[:, :, 1])
    assert np.any(np.abs(separate_sets) > 1e-8)
