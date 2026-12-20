import numpy as np
import pytest

from otcxva.data import demo_portfolio
from otcxva.engine import run_engine
from otcxva.models import CSAConfig, CreditConfig, SimulationConfig


def test_engine_output_shapes_and_reproducibility():
    config = SimulationConfig(n_paths=256, seed=5)
    csa = CSAConfig(mpor_steps=1)
    first = run_engine(demo_portfolio(), config, csa, CreditConfig())
    second = run_engine(demo_portfolio(), config, csa, CreditConfig())
    assert first.profiles.shape[0] == config.n_steps + 1
    assert first.exposure_paths.shape == (256, config.n_steps + 1, 3)
    np.testing.assert_array_equal(first.profiles.to_numpy(), second.profiles.to_numpy())
    assert first.components == second.components


def test_engine_enforces_horizon_covering_trade_maturity():
    config = SimulationConfig(horizon=2.0, dt=0.25, n_paths=128)
    with pytest.raises(ValueError, match="longest trade maturity"):
        run_engine(demo_portfolio(), config)


def test_cva_and_exposure_are_nonnegative_and_netting_benefit_is_bounded():
    result = run_engine(demo_portfolio(), SimulationConfig(n_paths=512), CSAConfig(), CreditConfig())
    assert result.components["cva"] >= 0
    assert result.components["dva"] >= 0
    assert (result.profiles["ee"] >= 0).all()
    assert result.netting_benefit >= 0
    assert result.netted_epe <= result.gross_epe + 1e-8
    assert np.isfinite(result.total_xva)
