import numpy as np
import pytest

from otcxva.models import SimulationConfig
from otcxva.simulation import ou_stationary_variance, simulate_rate_factors


def test_simulation_is_reproducible_for_fixed_seed():
    config = SimulationConfig(n_paths=512, seed=17)
    times_a, factors_a = simulate_rate_factors(config)
    times_b, factors_b = simulate_rate_factors(config)
    np.testing.assert_array_equal(times_a, times_b)
    np.testing.assert_array_equal(factors_a, factors_b)


def test_exact_ou_step_has_expected_mean_and_variance():
    config = SimulationConfig(
        horizon=1.0,
        dt=0.25,
        n_paths=40_000,
        mean_reversion=0.15,
        volatility=0.01,
        seed=41,
        antithetic=False,
    )
    _, factors = simulate_rate_factors(config)
    terminal = factors[:, -1, 0]
    expected_variance = ou_stationary_variance(0.15, 0.01, 1.0)
    assert abs(float(np.mean(terminal))) < 4e-4
    assert float(np.var(terminal)) == pytest.approx(expected_variance, rel=0.035)


def test_antithetic_pairs_cancel_at_one_step_when_mean_reversion_is_zero():
    config = SimulationConfig(
        horizon=0.25,
        dt=0.25,
        n_paths=200,
        mean_reversion=0.0,
        seed=9,
        antithetic=True,
    )
    _, factors = simulate_rate_factors(config)
    np.testing.assert_allclose(factors[:100, 1, :], -factors[100:, 1, :], atol=1e-14)


def test_invalid_correlation_is_rejected():
    with pytest.raises(ValueError, match="positive definite"):
        SimulationConfig(correlation=((1.0, 1.2), (1.2, 1.0)), tenors=(2.0, 5.0))


def test_horizon_must_be_an_integer_multiple_of_time_step():
    with pytest.raises(ValueError, match="integer multiple"):
        SimulationConfig(horizon=1.0, dt=0.3)


def test_simulation_config_rejects_non_finite_market_parameters():
    with pytest.raises(ValueError, match="finite"):
        SimulationConfig(volatility=np.nan)


def test_simulation_config_rejects_non_finite_correlation():
    config = SimulationConfig()
    bad = [list(row) for row in config.correlation]
    bad[0][1] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        SimulationConfig(correlation=tuple(tuple(row) for row in bad))


def test_simulation_config_rejects_non_integer_seed():
    with pytest.raises(ValueError, match="non-negative integer"):
        SimulationConfig(seed=1.5)
