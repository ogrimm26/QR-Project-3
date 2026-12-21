"""OTC XVA research and simulation toolkit."""

from .backtesting import (
    backtest_by_regime,
    backtest_exposure_forecasts,
    build_forecast_snapshot,
    simulation_holdout_panel,
)
from .curves import DiscountCurve
from .engine import run_engine
from .fx import FXForward, fx_forward_rate
from .models import CSAConfig, CreditConfig, SimulationConfig, SwapTrade
from .multicurrency_risk import fx_forward_sensitivities, xccy_swap_sensitivities
from .xccy import CrossCurrencySwap, FixedLeg

__all__ = [
    "CSAConfig",
    "CreditConfig",
    "CrossCurrencySwap",
    "DiscountCurve",
    "FXForward",
    "FixedLeg",
    "SimulationConfig",
    "SwapTrade",
    "backtest_by_regime",
    "backtest_exposure_forecasts",
    "build_forecast_snapshot",
    "fx_forward_rate",
    "fx_forward_sensitivities",
    "run_engine",
    "simulation_holdout_panel",
    "xccy_swap_sensitivities",
]
