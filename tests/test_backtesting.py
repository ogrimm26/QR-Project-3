from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from otcxva.backtesting import (
    backtest_exposure_forecasts,
    build_forecast_snapshot,
    simulation_holdout_panel,
)


def test_perfect_pfe_coverage_and_ee_metrics():
    data = pd.DataFrame({
        "observed_exposure": [8.0, 9.0, 7.0, 10.0, 6.0],
        "pfe_975": [10.0] * 5,
        "predicted_ee": [8.0, 8.0, 8.0, 8.0, 8.0],
    })
    result = backtest_exposure_forecasts(data)
    assert result["n_observations"] == 5
    assert result["n_exceptions"] == 0
    assert result["exception_rate"] == 0.0
    assert result["ee_mae"] == pytest.approx(1.2)
    assert result["ee_bias"] == pytest.approx(0.0)


def test_exception_frequency_and_clustering_are_distinguished():
    dispersed = pd.DataFrame({
        "observed_exposure": [2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0],
        "pfe_975": [1] * 20,
    })
    clustered = pd.DataFrame({
        "observed_exposure": [2, 2, 2, 2, 2] + [0] * 15,
        "pfe_975": [1] * 20,
    })
    a = backtest_exposure_forecasts(dispersed)
    b = backtest_exposure_forecasts(clustered)
    assert a["n_exceptions"] == b["n_exceptions"] == 5
    assert a["kupiec_lr"] == pytest.approx(b["kupiec_lr"])
    assert b["independence_lr"] > a["independence_lr"]


def test_no_exceptions_has_finite_boundary_likelihood():
    data = pd.DataFrame({"observed_exposure": [0.0] * 20, "pfe_975": [1.0] * 20})
    result = backtest_exposure_forecasts(data)
    assert np.isfinite(result["kupiec_lr"])
    assert result["kupiec_p_value"] >= 0.0


@pytest.mark.parametrize("data", [
    pd.DataFrame({"observed_exposure": [1.0], "pfe_975": [2.0]}),
    pd.DataFrame({"observed_exposure": [1.0, np.nan], "pfe_975": [2.0, 2.0]}),
    pd.DataFrame({"observed_exposure": [-1.0, 0.0], "pfe_975": [2.0, 2.0]}),
    pd.DataFrame({"observed_exposure": [1.0, 0.0], "pfe_975": [2.0, -1.0]}),
])
def test_invalid_backtest_data_is_rejected(data):
    with pytest.raises(ValueError):
        backtest_exposure_forecasts(data)


def test_date_order_and_uniqueness_are_enforced():
    unordered = pd.DataFrame({
        "date": [2, 1, 3],
        "observed_exposure": [0.0, 0.0, 0.0],
        "pfe_975": [1.0, 1.0, 1.0],
    })
    duplicated = unordered.assign(date=[1, 1, 2])
    with pytest.raises(ValueError, match="date values"):
        backtest_exposure_forecasts(unordered)
    with pytest.raises(ValueError, match="date values"):
        backtest_exposure_forecasts(duplicated)


def test_conditional_coverage_uses_two_degree_chi_square_tail():
    data = pd.DataFrame({
        "observed_exposure": [2.0, 0.0, 2.0, 0.0, 2.0, 0.0],
        "pfe_975": [1.0] * 6,
    })
    result = backtest_exposure_forecasts(data)
    assert result["conditional_coverage_p_value"] == pytest.approx(
        np.exp(-result["conditional_coverage_lr"] / 2.0)
    )


def test_required_columns_and_target_rate_validation():
    data = pd.DataFrame({"observed_exposure": [0.0, 1.0]})
    with pytest.raises(ValueError, match="missing required"):
        backtest_exposure_forecasts(data)
    with pytest.raises(ValueError, match="strictly between"):
        backtest_exposure_forecasts(
            pd.DataFrame({"observed_exposure": [0.0, 1.0], "pfe_975": [1.0, 1.0]}),
            target_exception_rate=1.0,
        )


def test_forecast_timestamps_must_precede_realised_observation():
    valid = pd.DataFrame({
        "forecast_asof": ["2026-01-01", "2026-01-02", "2026-01-03"],
        "observation_date": ["2026-01-08", "2026-01-09", "2026-01-10"],
        "observed_exposure": [0.0, 2.0, 0.0],
        "pfe_975": [1.0, 1.0, 1.0],
        "horizon_days": [7, 7, 7],
    })
    assert backtest_exposure_forecasts(valid)["n_observations"] == 3
    leaked = valid.copy()
    leaked.loc[1, "forecast_asof"] = "2026-01-10"
    with pytest.raises(ValueError, match="must precede"):
        backtest_exposure_forecasts(leaked)


def test_mixed_horizons_or_currencies_cannot_be_pooled():
    data = pd.DataFrame({
        "observed_exposure": [0.0, 2.0, 0.0],
        "pfe_975": [1.0, 1.0, 1.0],
        "horizon_days": [10, 10, 20],
        "currency": ["INR", "INR", "USD"],
    })
    with pytest.raises(ValueError, match="mixed currency"):
        backtest_exposure_forecasts(data)


def test_rolling_exception_rate_uses_trailing_window():
    data = pd.DataFrame({
        "observed_exposure": [2.0, 0.0, 2.0, 2.0, 0.0],
        "pfe_975": [1.0] * 5,
    })
    result = backtest_exposure_forecasts(data, rolling_window=3)
    np.testing.assert_allclose(
        result["rolling_exception_rate"],
        [np.nan, np.nan, 2 / 3, 2 / 3, 2 / 3],
        equal_nan=True,
    )


def test_simulation_holdout_forecast_excludes_heldout_path():
    paths = np.array([
        [[100.0], [100.0]],
        [[1.0], [3.0]],
        [[3.0], [5.0]],
        [[5.0], [7.0]],
    ])
    result = SimpleNamespace(exposure_paths=paths, times=np.array([0.0, 1.0]))
    panel = simulation_holdout_panel(result, confidence_level=0.5, holdout_path=0)
    np.testing.assert_allclose(panel["observed_exposure"], [100.0, 100.0])
    np.testing.assert_allclose(panel["predicted_ee"], [3.0, 5.0])
    np.testing.assert_allclose(panel["pfe_500"], [3.0, 5.0])
    assert panel["target_exception_rate"].iloc[0] == pytest.approx(0.5)


def test_simulation_holdout_rejects_insufficient_paths_and_invalid_index():
    result = SimpleNamespace(
        exposure_paths=np.ones((2, 3, 1)),
        times=np.array([0.0, 0.5, 1.0]),
    )
    with pytest.raises(ValueError, match="at least three"):
        simulation_holdout_panel(result)
    result.exposure_paths = np.ones((3, 3, 1))
    with pytest.raises(ValueError, match="holdout_path"):
        simulation_holdout_panel(result, holdout_path=3)



def test_snapshot_scope_fields_cannot_be_missing():
    data = pd.DataFrame({
        "observed_exposure": [0.0, 2.0],
        "pfe_975": [1.0, 1.0],
        "currency": ["INR", None],
    })
    with pytest.raises(ValueError, match="currency values must be present"):
        backtest_exposure_forecasts(data)


def test_forecast_timestamp_columns_must_be_paired():
    data = pd.DataFrame({
        "forecast_asof": ["2026-01-01", "2026-01-02"],
        "observed_exposure": [0.0, 1.0],
        "pfe_975": [1.0, 1.0],
    })
    with pytest.raises(ValueError, match="must be supplied together"):
        backtest_exposure_forecasts(data)



def test_build_forecast_snapshot_selects_horizon_and_preserves_provenance():
    result = SimpleNamespace(
        times=np.array([0.0, 1 / 52, 2 / 52, 3 / 52]),
        profiles=pd.DataFrame({
            "pfe_97_5": [0.0, 100.0, 200.0, 300.0],
            "ee": [0.0, 50.0, 75.0, 100.0],
        }),
    )
    snapshot = build_forecast_snapshot(
        result,
        forecast_asof="2026-01-01",
        observation_date="2026-01-15",
        horizon_days=10,
        portfolio_id="demo_book",
        currency="inr",
        model_version="v1",
    )
    row = snapshot.iloc[0]
    assert row["pfe_975"] == pytest.approx(200.0)
    assert row["predicted_ee"] == pytest.approx(75.0)
    assert row["forecast_horizon_years"] == pytest.approx(2 / 52)
    assert pd.isna(row["observed_exposure"])
    assert row["currency"] == "INR"
    assert row["horizon_days"] == 10


@pytest.mark.parametrize("kwargs, message", [
    ({"forecast_asof": "2026-01-15", "observation_date": "2026-01-15"}, "before"),
    ({"forecast_asof": "not-a-date", "observation_date": "2026-01-20"}, "valid timestamp"),
    ({"forecast_asof": "2026-01-01", "observation_date": "2026-01-20", "horizon_days": 500}, "not represented"),
])
def test_build_forecast_snapshot_rejects_invalid_inputs(kwargs, message):
    result = SimpleNamespace(
        times=np.array([0.0, 1 / 52, 2 / 52]),
        profiles=pd.DataFrame({"pfe_97_5": [0.0, 100.0, 200.0], "ee": [0.0, 50.0, 75.0]}),
    )
    args = {
        "forecast_asof": "2026-01-01",
        "observation_date": "2026-01-15",
        "horizon_days": 10,
        "portfolio_id": "book",
        "currency": "INR",
        "model_version": "v1",
    }
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        build_forecast_snapshot(result, **args)



def test_backtest_by_regime_separates_normal_and_stress_coverage():
    from otcxva.backtesting import backtest_by_regime

    data = pd.DataFrame({
        "regime": ["normal"] * 10 + ["stress"] * 10,
        "observed_exposure": [0.0] * 10 + [2.0] * 10,
        "pfe_975": [1.0] * 20,
    })
    summary = backtest_by_regime(data).set_index("regime")
    assert summary.loc["normal", "exceptions"] == 0
    assert summary.loc["stress", "exceptions"] == 10
    assert summary.loc["normal", "exception_rate"] == 0.0
    assert summary.loc["stress", "exception_rate"] == 1.0
    assert (summary["status"] == "ok").all()


def test_backtest_by_regime_flags_small_groups_without_fake_p_values():
    from otcxva.backtesting import backtest_by_regime

    data = pd.DataFrame({
        "regime": ["normal", "stress", "stress"],
        "observed_exposure": [0.0, 2.0, 0.0],
        "pfe_975": [1.0, 1.0, 1.0],
    })
    summary = backtest_by_regime(data).set_index("regime")
    assert summary.loc["normal", "status"] == "insufficient observations"
    assert pd.isna(summary.loc["normal", "kupiec_p_value"])
    assert summary.loc["stress", "status"] == "ok"


def test_backtest_by_regime_rejects_missing_labels():
    from otcxva.backtesting import backtest_by_regime

    data = pd.DataFrame({
        "regime": ["normal", None],
        "observed_exposure": [0.0, 2.0],
        "pfe_975": [1.0, 1.0],
    })
    with pytest.raises(ValueError, match="regime labels"):
        backtest_by_regime(data)



def test_backtest_by_regime_validates_target_and_required_columns():
    from otcxva.backtesting import backtest_by_regime

    data = pd.DataFrame({"regime": ["normal", "normal"]})
    with pytest.raises(ValueError, match="missing required"):
        backtest_by_regime(data)
    data = pd.DataFrame({
        "regime": ["normal", "normal"],
        "observed_exposure": [0.0, 1.0],
        "pfe_975": [1.0, 1.0],
    })
    with pytest.raises(ValueError, match="strictly between"):
        backtest_by_regime(data, target_exception_rate=1.0)
