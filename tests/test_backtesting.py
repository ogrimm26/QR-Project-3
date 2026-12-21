import numpy as np
import pandas as pd
import pytest

from otcxva.backtesting import backtest_exposure_forecasts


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
