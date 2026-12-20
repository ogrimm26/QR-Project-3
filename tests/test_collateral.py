import numpy as np
import pytest

from otcxva.collateral import closeout_net_values, collateral_path
from otcxva.models import CSAConfig


def test_zero_threshold_daily_margin_tracks_signed_mtm():
    values = np.array([[0.0, 2.0, -3.0, 1.0]])
    collateral = collateral_path(values, CSAConfig(threshold=0.0, margin_interval_steps=1))
    np.testing.assert_allclose(collateral, values)


def test_threshold_and_mta_prevent_small_transfers():
    values = np.array([[0.0, 100.0, 400.0, 800.0]])
    csa = CSAConfig(threshold=200.0, minimum_transfer_amount=150.0, margin_interval_steps=1)
    collateral = collateral_path(values, csa)
    np.testing.assert_allclose(collateral, [[0.0, 0.0, 200.0, 600.0]])


def test_call_frequency_holds_collateral_between_call_dates():
    values = np.array([[0.0, 100.0, 200.0, 300.0]])
    collateral = collateral_path(values, CSAConfig(margin_interval_steps=2))
    np.testing.assert_allclose(collateral, [[0.0, 0.0, 200.0, 200.0]])


def test_mpor_uses_future_closeout_value_and_collateral_at_default_time():
    values = np.array([[0.0, 10.0, 20.0, 30.0, 40.0]])
    collateral = np.array([[0.0, 5.0, 10.0, 15.0, 20.0]])
    net = closeout_net_values(values, collateral, mpor_steps=1, default_steps=3)
    np.testing.assert_allclose(net, [[10.0, 15.0, 20.0, 25.0]])


def test_closeout_requires_paths_to_extend_beyond_default_horizon():
    with pytest.raises(ValueError, match="extend beyond"):
        closeout_net_values(np.ones((2, 3)), np.zeros((2, 3)), mpor_steps=1, default_steps=2)
