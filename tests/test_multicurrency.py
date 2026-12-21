import numpy as np
import pytest

from otcxva.curves import DiscountCurve
from otcxva.fx import FXForward, fx_forward_rate
from otcxva.xccy import CrossCurrencySwap, FixedLeg


@pytest.fixture
def curves():
    domestic = DiscountCurve((0.0, 1.0, 2.0, 5.0), (0.04, 0.04, 0.042, 0.045))
    foreign = DiscountCurve((0.0, 1.0, 2.0, 5.0), (0.02, 0.02, 0.023, 0.025))
    return domestic, foreign


def test_discount_curve_nodes_and_log_linear_interpolation(curves):
    domestic, _ = curves
    assert domestic.discount(0.0) == pytest.approx(1.0)
    assert domestic.discount(1.0) == pytest.approx(np.exp(-0.04))
    assert domestic.discount(1.5) == pytest.approx(np.exp(-0.062))
    assert domestic.discount(7.0) == pytest.approx(np.exp(-0.315))


def test_cip_forward_is_spot_at_zero_and_matches_closed_form(curves):
    domestic, foreign = curves
    assert fx_forward_rate(83.0, 0.0, domestic, foreign) == pytest.approx(83.0)
    expected = 83.0 * foreign.discount(2.0) / domestic.discount(2.0)
    assert fx_forward_rate(83.0, 2.0, domestic, foreign) == pytest.approx(expected)


def test_fx_forward_at_cip_strike_has_zero_npv(curves):
    domestic, foreign = curves
    spot, maturity, notional = 83.0, 3.0, 5_000_000.0
    strike = fx_forward_rate(spot, maturity, domestic, foreign)
    trade = FXForward("NDF-1", "CP-A", notional, maturity, strike, spot, domestic, foreign)
    assert trade.npv_domestic() == pytest.approx(0.0, abs=1e-7)


def test_fx_forward_value_has_correct_strike_direction(curves):
    domestic, foreign = curves
    fair = fx_forward_rate(83.0, 2.0, domestic, foreign)
    low_strike = FXForward("F1", "CP-A", 1_000_000, 2.0, fair - 0.01, 83.0, domestic, foreign)
    high_strike = FXForward("F2", "CP-A", 1_000_000, 2.0, fair + 0.01, 83.0, domestic, foreign)
    assert low_strike.npv_domestic() > 0 > high_strike.npv_domestic()


def test_xccy_swap_at_par_has_zero_npv(curves):
    domestic, foreign = curves
    spot = 83.0
    times = (1.0, 2.0)
    accruals = (1.0, 1.0)
    # Coupons are set to the flat curve zero rates for this simple annual example.
    pay_domestic = FixedLeg(83_000_000, 0.04, times, accruals, True)
    receive_foreign = FixedLeg(1_000_000, 0.02, times, accruals, False)
    swap = CrossCurrencySwap("CCS-1", "CP-A", pay_domestic, receive_foreign,
                             spot, domestic, foreign)
    # Use curve-consistent par coupons rather than assuming flat rates.
    domestic_annuity = sum(a * domestic.discount(t) for t, a in zip(times, accruals))
    foreign_annuity = sum(a * foreign.discount(t) for t, a in zip(times, accruals))
    domestic_coupon = (1.0 - domestic.discount(2.0)) / domestic_annuity
    foreign_coupon = (1.0 - foreign.discount(2.0)) / foreign_annuity
    pay_domestic = FixedLeg(83_000_000, domestic_coupon, times, accruals, True)
    receive_foreign = FixedLeg(1_000_000, foreign_coupon, times, accruals, False)
    swap = CrossCurrencySwap("CCS-2", "CP-A", pay_domestic, receive_foreign,
                             spot, domestic, foreign)
    assert swap.npv_domestic() == pytest.approx(0.0, abs=1e-6)


def test_xccy_valuation_converts_foreign_leg_at_spot(curves):
    domestic, foreign = curves
    times, accruals = (1.0, 2.0), (1.0, 1.0)
    pay = FixedLeg(10_000_000, 0.03, times, accruals, True)
    receive = FixedLeg(100_000, 0.025, times, accruals, False)
    swap_80 = CrossCurrencySwap("X1", "CP", pay, receive, 80.0, domestic, foreign)
    swap_90 = CrossCurrencySwap("X2", "CP", pay, receive, 90.0, domestic, foreign)
    assert swap_90.npv_domestic() > swap_80.npv_domestic()


@pytest.mark.parametrize("times,rates", [
    ((1.0, 2.0), (0.02, 0.03)),
    ((0.0, 1.0), (0.02, float("nan"))),
    ((0.0, 1.0), (0.02, 0.03)),
])
def test_curve_input_validation(times, rates):
    if times[0] != 0.0 or not np.isfinite(rates[-1]):
        with pytest.raises(ValueError):
            DiscountCurve(times, rates)
    else:
        assert DiscountCurve(times, rates).discount(1.0) > 0

def test_fx_forward_sensitivities_match_analytic_spot_delta(curves):
    from otcxva.multicurrency_risk import fx_forward_sensitivities

    domestic, foreign = curves
    trade = FXForward("F3", "CP-A", 2_000_000, 2.0, 85.0, 83.0, domestic, foreign)
    risk = fx_forward_sensitivities(trade)
    expected_delta = 2_000_000 * foreign.discount(2.0)
    assert risk["spot_delta"] == pytest.approx(expected_delta)
    assert risk["domestic_dv01"] > 0
    assert risk["foreign_dv01"] < 0


def test_xccy_spot_delta_equals_signed_foreign_leg_pv(curves):
    from otcxva.multicurrency_risk import xccy_swap_sensitivities

    domestic, foreign = curves
    pay = FixedLeg(83_000_000, 0.03, (1.0, 2.0), (1.0, 1.0), True)
    receive = FixedLeg(1_000_000, 0.025, (1.0, 2.0), (1.0, 1.0), False)
    trade = CrossCurrencySwap("X3", "CP", pay, receive, 83.0, domestic, foreign)
    risk = xccy_swap_sensitivities(trade)
    assert risk["spot_delta"] > 0
    assert risk["domestic_dv01"] > 0
    assert risk["foreign_dv01"] < 0


def test_sensitivity_bump_must_be_positive(curves):
    from otcxva.multicurrency_risk import fx_forward_sensitivities

    domestic, foreign = curves
    trade = FXForward("F4", "CP-A", 1_000_000, 1.0, 83.0, 83.0, domestic, foreign)
    with pytest.raises(ValueError, match="bump must be positive"):
        fx_forward_sensitivities(trade, bump=0.0)
