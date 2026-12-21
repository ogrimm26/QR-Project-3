"""Streamlit dashboard for the OTC XVA Research Lab."""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from otcxva.backtesting import (
    backtest_by_regime,
    backtest_exposure_forecasts,
    build_forecast_snapshot,
    simulation_holdout_panel,
)
from otcxva.data import demo_portfolio
from otcxva.engine import run_engine
from otcxva.experiments import run_research_suite
from otcxva.models import CSAConfig, CreditConfig, SimulationConfig

st.set_page_config(page_title="OTC XVA Lab", page_icon="◈", layout="wide")
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
      html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
      .stApp { background: radial-gradient(circle at 82% 0%, #15283a 0%, #0b1119 42%, #090e15 100%); }
      [data-testid="stSidebar"] { background: #0c1621; border-right: 1px solid #243547; }
      .hero { padding: 1.25rem 0 1.0rem 0; }
      .eyebrow { color: #72d4c2; font: 500 0.72rem 'DM Mono', monospace; letter-spacing: .16em; text-transform: uppercase; }
      .hero h1 { color: #edf4fa; font-size: 2.15rem; font-weight: 800; letter-spacing: -.045em; margin: .25rem 0; }
      .hero p { color: #94a8bb; max-width: 800px; margin: .2rem 0 0; }
      .metric-card { background: linear-gradient(135deg, rgba(23,40,56,.96), rgba(14,25,36,.96)); border: 1px solid #294256; border-radius: 13px; padding: 15px 17px; min-height: 105px; }
      .metric-label { color: #9bb0c2; font: 500 .70rem 'DM Mono', monospace; letter-spacing: .11em; text-transform: uppercase; }
      .metric-value { color: #f0f6fb; font: 700 1.52rem 'DM Mono', monospace; margin-top: 8px; }
      .metric-sub { color: #6f879c; font-size: .76rem; margin-top: 3px; }
      .section-label { color: #72d4c2; font: 500 .72rem 'DM Mono', monospace; letter-spacing: .14em; text-transform: uppercase; margin: .35rem 0 .6rem; }
      .note { color: #9db0c1; background: rgba(24,42,58,.65); border-left: 3px solid #4cb9a7; padding: 10px 13px; border-radius: 5px; font-size: .83rem; }
      .stButton button { border-radius: 9px; border: 1px solid #3f9e91; background: #167c73; color: white; font-weight: 700; }
      div[data-testid="stMetric"] { background: transparent; }
      h2, h3 { color: #e5eef5; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Quant research / counterparty credit risk</div>
      <h1>OTC XVA Research Lab</h1>
      <p>Explore exposure, netting, collateral and wrong-way risk in a transparent, seeded
      interest-rate swap portfolio. Every run is reproducible; every approximation is visible.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### ◈ Research controls")
    page = st.radio("Workspace", ["Exposure overview", "Stress & sensitivity", "Multi-currency lab", "Backtesting", "Portfolio & assumptions", "Research agenda"])
    st.divider()
    paths = st.slider("Monte Carlo paths", 256, 10_000, 2048, step=256)
    seed = st.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=2026)
    volatility_bp = st.slider("Key-rate volatility (bp / √yr)", 20, 150, 65, step=5)
    hazard_pct = st.slider("Counterparty hazard (%)", 0.1, 5.0, 1.5, step=0.1)
    wwr_beta = st.slider("Wrong-way loading β", -1.5, 1.5, 0.0, step=0.1)
    threshold_lakh = st.slider("CSA threshold (₹ lakh)", 0, 100, 25, step=5)
    call_interval = st.select_slider("Margin call interval", options=[1, 2, 4], value=1, format_func=lambda x: f"{x} week(s)")
    mpor_steps = st.select_slider("MPOR", options=[0, 1, 2, 4], value=2, format_func=lambda x: f"{x} week(s)")
    st.caption("Simulation updates automatically as assumptions change.")

sim = SimulationConfig(n_paths=int(paths), seed=int(seed), volatility=volatility_bp / 10_000)
csa = CSAConfig(
    threshold=float(threshold_lakh) * 100_000,
    minimum_transfer_amount=50_000,
    margin_interval_steps=int(call_interval),
    mpor_steps=int(mpor_steps),
)
credit = CreditConfig(counterparty_hazard=hazard_pct / 100, wrong_way_beta=float(wwr_beta))


@st.cache_data(show_spinner=False)
def cached_run(path_count: int, random_seed: int, vol: float, hazard: float, beta: float,
               threshold: float, calls: int, mpor: int):
    conf = SimulationConfig(n_paths=path_count, seed=random_seed, volatility=vol)
    csa_conf = CSAConfig(threshold=threshold, minimum_transfer_amount=50_000,
                         margin_interval_steps=calls, mpor_steps=mpor)
    credit_conf = CreditConfig(counterparty_hazard=hazard, wrong_way_beta=beta)
    return run_engine(demo_portfolio(), conf, csa_conf, credit_conf)


with st.spinner("Simulating correlated rate factors and close-out exposures…"):
    result = cached_run(int(paths), int(seed), volatility_bp / 10_000, hazard_pct / 100,
                        float(wwr_beta), float(threshold_lakh) * 100_000,
                        int(call_interval), int(mpor_steps))

money_scale = 1_000_000
fmt = lambda value: f"₹{value / money_scale:,.2f}m"

if page == "Exposure overview":
    k1, k2, k3, k4 = st.columns(4)
    metrics = [
        ("CVA", result.components["cva"], "counterparty credit loss"),
        ("DVA benefit", result.components["dva"], "own-default adjustment"),
        ("FVA + MVA", result.components["fva"] + result.components["mva"], "funding & IM proxy"),
        ("Net XVA", result.total_xva, "CVA − DVA + FVA + MVA"),
    ]
    for column, (label, value, sub) in zip((k1, k2, k3, k4), metrics):
        column.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{fmt(value)}</div><div class="metric-sub">{sub}</div></div>', unsafe_allow_html=True)

    left, right = st.columns([1.8, 1])
    with left:
        st.markdown('<div class="section-label">Exposure term structure</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=result.times, y=result.profiles["pfe_97_5"] / money_scale,
                                 mode="lines", name="PFE 97.5%", line=dict(width=1.5, color="#e8ad68"),
                                 fill="tozeroy", fillcolor="rgba(232,173,104,.10)"))
        fig.add_trace(go.Scatter(x=result.times, y=result.profiles["ee"] / money_scale,
                                 mode="lines", name="Expected exposure", line=dict(width=3, color="#58c8b5")))
        fig.add_trace(go.Scatter(x=result.times, y=result.profiles["ene"] / money_scale,
                                 mode="lines", name="Expected negative exposure", line=dict(width=1.5, color="#849bb3", dash="dot")))
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          height=390, margin=dict(l=10, r=10, t=20, b=10), xaxis_title="Years",
                          yaxis_title="Exposure (₹ million)", legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown('<div class="section-label">XVA attribution</div>', unsafe_allow_html=True)
        component_values = [result.components["cva"], -result.components["dva"],
                            result.components["fva"], result.components["mva"]]
        bar = go.Figure(go.Bar(x=["CVA", "−DVA", "FVA", "MVA"], y=[v / money_scale for v in component_values],
                               marker_color=["#e8ad68", "#7797b4", "#58c8b5", "#9a8bd4"]))
        bar.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          height=390, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="₹ million")
        st.plotly_chart(bar, use_container_width=True)

    a, b, c = st.columns(3)
    a.metric("Peak expected exposure", fmt(float(result.profiles["ee"].max())))
    b.metric("Peak 97.5% PFE", fmt(float(result.profiles["pfe_97_5"].max())))
    c.metric("Netting benefit (EPE proxy)", fmt(result.netting_benefit))
    st.markdown('<div class="note">Model scope: Gaussian key-rate OU factors; frozen-annuity swap valuation; bilateral VM threshold/MTA/call cadence; discrete MPOR close-out proxy. These are research approximations, not production valuations or regulatory capital.</div>', unsafe_allow_html=True)

elif page == "Stress & sensitivity":
    st.markdown('<div class="section-label">Research experiment suite</div>', unsafe_allow_html=True)
    st.caption("Seeded first-pass hypothesis screens; the dashboard recomputes them from the current run size.")
    with st.spinner("Running parameter sweeps with common random numbers…"):
        suite = run_research_suite(base_paths=min(int(paths), 2048), seed=int(seed))
    left, right = st.columns(2)
    with left:
        st.subheader("H1 · Wrong-way risk")
        fig = px.line(suite["wrong_way_risk"], x="wrong_way_beta", y="cva", markers=True,
                      template="plotly_dark", labels={"wrong_way_beta": "Wrong-way loading β", "cva": "CVA (₹)"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=330)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(suite["wrong_way_risk"].style.format({"cva": "₹{:,.0f}"}), use_container_width=True, hide_index=True)
    with right:
        st.subheader("H2 · Collateral design")
        coll = suite["collateral"].copy()
        coll["scenario"] = coll.apply(lambda r: f"₹{r['threshold']/100000:.0f}L / {int(r['call_interval_steps'])} step", axis=1)
        fig = px.bar(coll, x="scenario", y="cva", color="call_interval_steps", template="plotly_dark",
                     labels={"scenario": "Threshold / call cadence", "cva": "CVA (₹)"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=330, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(coll[["threshold", "call_interval_steps", "cva", "peak_ee"]].style.format(
            {"threshold": "₹{:,.0f}", "cva": "₹{:,.0f}", "peak_ee": "₹{:,.0f}"}),
            use_container_width=True, hide_index=True)
    st.subheader("H3 · Monte Carlo convergence")
    conv = suite["monte_carlo_convergence"]
    fig = px.line(conv, x="n_paths", y="cva", markers=True, template="plotly_dark",
                  labels={"n_paths": "Paths", "cva": "CVA (₹)"})
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Convergence must be assessed with error bars / independent seeds before drawing statistical conclusions.")

elif page == "Multi-currency lab":
    from otcxva.curves import DiscountCurve
    from otcxva.fx import FXForward, fx_forward_rate
    from otcxva.xccy import CrossCurrencySwap, FixedLeg
    from otcxva.multicurrency_risk import fx_forward_sensitivities, xccy_swap_sensitivities

    st.markdown('<div class="section-label">Covered interest parity / collateral-aware cashflows</div>', unsafe_allow_html=True)
    st.caption("A deterministic multi-curve sandbox. Rates and FX are illustrative inputs, not live market quotes.")
    left, right = st.columns(2)
    with left:
        spot = st.number_input("Spot FX · domestic per foreign", min_value=0.01, value=83.0, step=0.1)
        domestic_rate = st.slider("Domestic flat zero rate (%)", -1.0, 15.0, 4.0, step=0.25)
        foreign_rate = st.slider("Foreign flat zero rate (%)", -1.0, 15.0, 2.0, step=0.25)
        notional = st.number_input("Foreign notional", min_value=1000, value=5_000_000, step=100_000)
        maturity = st.slider("Maturity (years)", 0.25, 10.0, 3.0, step=0.25)
    domestic_curve = DiscountCurve((0.0, 1.0, 2.0, 5.0, 10.0),
                                   (0.0, domestic_rate/100, domestic_rate/100, domestic_rate/100, domestic_rate/100))
    foreign_curve = DiscountCurve((0.0, 1.0, 2.0, 5.0, 10.0),
                                  (0.0, foreign_rate/100, foreign_rate/100, foreign_rate/100, foreign_rate/100))
    forward = fx_forward_rate(spot, maturity, domestic_curve, foreign_curve)
    trade = FXForward("DEMO-FX-FWD", "CP-FX", float(notional), maturity, forward,
                      spot, domestic_curve, foreign_curve)
    with right:
        st.metric("CIP forward", f"{forward:,.5f}")
        st.metric("Forward points", f"{(forward-spot):+,.5f}")
        st.metric("Fair-strike NPV", f"₹{trade.npv_domestic():,.6f}")
        fx_risk = fx_forward_sensitivities(trade)
        st.metric("FX spot delta", f"₹{fx_risk['spot_delta']:,.0f} per FX unit")
        risk_left, risk_right = st.columns(2)
        risk_left.metric("Domestic +1bp ΔNPV", f"₹{fx_risk['domestic_dv01']:,.0f}")
        risk_right.metric("Foreign +1bp ΔNPV", f"₹{fx_risk['foreign_dv01']:,.0f}")
        st.markdown('<div class="note">Quote convention: domestic currency units per one foreign currency unit. F = S × DF_foreign / DF_domestic. The NPV is from the perspective of receiving foreign currency and paying the strike in domestic currency. Curve sensitivities are parallel +1bp zero-rate bumps, not a calibrated key-rate risk report.</div>', unsafe_allow_html=True)

    tenors = [0.25, 0.5, 1, 2, 3, 5, 7, 10]
    forwards = [fx_forward_rate(spot, t, domestic_curve, foreign_curve) for t in tenors]
    curve_fig = px.line(x=tenors, y=forwards, markers=True, template="plotly_dark",
                        labels={"x": "Maturity (years)", "y": "Forward FX"})
    curve_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300)
    st.plotly_chart(curve_fig, use_container_width=True)

    st.subheader("Constant-notional cross-currency swap")
    st.caption("Two fixed legs with initial exchanges omitted and final principal exchanges included. This is a cashflow valuation demonstrator, not a resettable XCCY basis swap.")
    domestic_notional = spot * float(notional)
    pay_leg = FixedLeg(domestic_notional, domestic_rate/100, (1.0, 2.0, 3.0), (1.0, 1.0, 1.0), True)
    receive_leg = FixedLeg(float(notional), foreign_rate/100, (1.0, 2.0, 3.0), (1.0, 1.0, 1.0), False)
    xccy = CrossCurrencySwap("DEMO-CCS", "CP-XCCY", pay_leg, receive_leg, spot,
                             domestic_curve, foreign_curve)
    st.metric("Illustrative XCCY NPV (domestic currency)", f"₹{xccy.npv_domestic():,.2f}")
    xccy_risk = xccy_swap_sensitivities(xccy)
    risk_a, risk_b, risk_c = st.columns(3)
    risk_a.metric("FX spot delta", f"₹{xccy_risk['spot_delta']:,.0f} per FX unit")
    risk_b.metric("Domestic +1bp ΔNPV", f"₹{xccy_risk['domestic_dv01']:,.0f}")
    risk_c.metric("Foreign +1bp ΔNPV", f"₹{xccy_risk['foreign_dv01']:,.0f}")
    st.markdown('<div class="note">Each currency leg is discounted on its own curve and the foreign-currency PV is translated at spot. Production valuation additionally requires market conventions, payment schedules, basis calibration, collateral currency, FX reset mechanics where applicable, and independent benchmark checks.</div>', unsafe_allow_html=True)

elif page == "Backtesting":
    st.markdown('<div class="section-label">Out-of-sample exposure validation</div>', unsafe_allow_html=True)
    with st.expander("Archive a forecast snapshot for future backtesting"):
        st.caption("Save the current run's forecast now, before the observation date. Fill observed_exposure only after the realised exposure is available; retain the original forecast unchanged.")
        c1, c2 = st.columns(2)
        with c1:
            forecast_asof = st.date_input("Forecast as-of date", value=date.today(), key="snapshot_asof")
            horizon_days = st.number_input("Horizon (business days)", min_value=1, max_value=260, value=10, step=1)
            portfolio_id = st.text_input("Portfolio ID", value="demo_book")
        with c2:
            observation_date = st.date_input("Observation date", value=date.today() + timedelta(days=14), key="snapshot_observation")
            snapshot_currency = st.text_input("Currency", value="INR")
            model_version = st.text_input("Model version", value="otcxva-0.1")
        try:
            forecast_snapshot = build_forecast_snapshot(
                result, forecast_asof, observation_date, int(horizon_days),
                portfolio_id, snapshot_currency, model_version,
            )
            st.dataframe(forecast_snapshot, use_container_width=True, hide_index=True)
            st.download_button(
                "Download forecast snapshot",
                forecast_snapshot.to_csv(index=False),
                "otcxva_forecast_snapshot.csv",
                "text/csv",
            )
        except ValueError as exc:
            st.warning(f"Snapshot cannot be created: {exc}")

    st.caption("PFE exceptions are observed positive exposures above the forecast PFE. The built-in example holds out one Monte Carlo path; it is a simulation diagnostic, not historical evidence.")
    import pandas as pd

    default_data = simulation_holdout_panel(result, confidence_level=0.975, holdout_path=0)
    default_data = default_data.rename(columns={"time_years": "date"})
    template = pd.DataFrame({
        "forecast_asof": ["2026-01-01", "2026-01-02"],
        "observation_date": ["2026-01-08", "2026-01-09"],
        "horizon_days": [7, 7],
        "currency": ["INR", "INR"],
        "portfolio_id": ["demo_book", "demo_book"],
        "model_version": ["otcxva-0.1", "otcxva-0.1"],
        "observed_exposure": [0.0, 125000.0],
        "pfe_975": [100000.0, 110000.0],
        "predicted_ee": [45000.0, 52000.0],
    })
    st.download_button("Download CSV template", template.to_csv(index=False), "exposure_backtest_template.csv", "text/csv")
    upload = st.file_uploader("Upload historical backtest CSV", type=["csv"], help="Required: observed_exposure, pfe_975. Recommended: forecast_asof, observation_date, horizon_days, currency and model_version. One portfolio-level observation per date and fixed horizon.")
    if upload is not None:
        try:
            backtest_data = pd.read_csv(upload)
            source_label = "Uploaded historical observations"
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
            backtest_data = None
            source_label = "Invalid upload"
    else:
        backtest_data = default_data
        source_label = "Held-out simulated path"
    if backtest_data is not None:
        try:
            bt = backtest_exposure_forecasts(backtest_data)
            n = bt["n_observations"]
            k = bt["n_exceptions"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Observations", f"{n:,}")
            m2.metric("PFE exceptions", f"{k:,}")
            m3.metric("Exception rate", f"{bt['exception_rate']:.2%}", f"Target: {bt['target_exception_rate']:.2%}")
            m4.metric("Kupiec LR p-value", f"{bt['kupiec_p_value']:.4f}")
            left, right = st.columns(2)
            with left:
                st.subheader("PFE coverage")
                coverage = pd.DataFrame({"Measure": ["Observed exception rate", "Target exception rate"], "Rate": [bt["exception_rate"], bt["target_exception_rate"]]})
                fig = px.bar(coverage, x="Measure", y="Rate", template="plotly_dark", range_y=[0, max(0.05, bt["exception_rate"] * 1.25, bt["target_exception_rate"] * 1.25)])
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300, yaxis_tickformat=".1%")
                st.plotly_chart(fig, use_container_width=True)
                st.metric("Christoffersen independence p-value", f"{bt['independence_p_value']:.4f}")
                st.metric("Conditional coverage p-value", f"{bt['conditional_coverage_p_value']:.4f}")
            with right:
                st.subheader("Exception timeline")
                timeline = backtest_data.copy()
                timeline["exception"] = bt["exceptions"]
                x_axis = "observation_date" if "observation_date" in timeline.columns else ("date" if "date" in timeline.columns else timeline.index)
                fig = px.scatter(timeline, x=x_axis, y="observed_exposure", color="exception", template="plotly_dark",
                                 color_discrete_map={True: "#e8ad68", False: "#58c8b5"},
                                 labels={"observed_exposure": "Observed exposure", "exception": "PFE breach"})
                fig.add_scatter(x=timeline[x_axis] if isinstance(x_axis, str) else timeline.index,
                                y=timeline["pfe_975"], mode="lines", name="PFE 97.5%", line=dict(color="#9a8bd4", dash="dash"))
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300)
                st.plotly_chart(fig, use_container_width=True)
            rolling = pd.DataFrame({
                "date": timeline[x_axis] if isinstance(x_axis, str) else timeline.index,
                "rolling_exception_rate": bt["rolling_exception_rate"],
            }).dropna()
            if not rolling.empty:
                st.subheader("Rolling exception rate")
                rolling_fig = px.line(rolling, x="date", y="rolling_exception_rate", template="plotly_dark")
                rolling_fig.add_hline(y=bt["target_exception_rate"], line_dash="dash", annotation_text="Target")
                rolling_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                          height=260, yaxis_tickformat=".1%")
                st.plotly_chart(rolling_fig, use_container_width=True)
            if bt["ee_mae"] is not None:
                e1, e2, e3 = st.columns(3)
                e1.metric("EE forecast MAE", f"{bt['ee_mae']:,.2f}")
                e2.metric("EE forecast RMSE", f"{bt['ee_rmse']:,.2f}")
                e3.metric("EE forecast bias", f"{bt['ee_bias']:+,.2f}")
            st.markdown(f'<div class="note">Data: {source_label}. Kupiec tests unconditional exception frequency; Christoffersen tests first-order exception independence. A non-rejection is not proof of model correctness. Historical conclusions require timestamped forecasts strictly before outcomes, one fixed portfolio/currency/horizon/model scope per test, sufficient sample size and appropriate treatment of overlapping horizons.</div>', unsafe_allow_html=True)

            if "regime" in backtest_data.columns:
                st.subheader("Stress / regime coverage")
                regime_summary = backtest_by_regime(backtest_data)
                st.dataframe(regime_summary, use_container_width=True, hide_index=True)
                chart_data = regime_summary.dropna(subset=["exception_rate"])
                if not chart_data.empty:
                    regime_fig = px.bar(
                        chart_data, x="regime", y="exception_rate", template="plotly_dark",
                        hover_data=["observations", "exceptions", "kupiec_p_value"],
                    )
                    regime_fig.add_hline(y=bt["target_exception_rate"], line_dash="dash", annotation_text="Target")
                    regime_fig.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        height=280, yaxis_tickformat=".1%",
                    )
                    st.plotly_chart(regime_fig, use_container_width=True)

            st.dataframe(bt["summary"], use_container_width=True, hide_index=True)
        except (KeyError, ValueError) as exc:
            st.error(f"Backtest input validation failed: {exc}")

elif page == "Portfolio & assumptions":
    st.markdown('<div class="section-label">Illustrative swap book</div>', unsafe_allow_html=True)
    import pandas as pd
    book = pd.DataFrame([trade.__dict__ for trade in demo_portfolio()])
    st.dataframe(book, use_container_width=True, hide_index=True)
    st.markdown('<div class="section-label">Model controls</div>', unsafe_allow_html=True)
    st.json({
        "paths": int(paths), "seed": int(seed), "horizon_years": sim.horizon,
        "time_step_years": sim.dt, "time_step_approx_days": round(sim.dt * 365),
        "mean_reversion": sim.mean_reversion,
        "rate_volatility": sim.volatility, "tenor_nodes_years": list(sim.tenors),
        "counterparty_hazard": credit.counterparty_hazard,
        "wrong_way_beta": credit.wrong_way_beta,
        "csa_threshold": csa.threshold, "minimum_transfer_amount": csa.minimum_transfer_amount,
        "margin_interval_steps": csa.margin_interval_steps, "mpor_steps": csa.mpor_steps,
    })
    st.markdown('<div class="note">The demo portfolio is deterministic and synthetic. Notionals are INR-labelled for context only; the current engine is a single-currency stylised IRS model and does not calibrate to live INR curves or actual trades.</div>', unsafe_allow_html=True)

else:
    st.markdown('<div class="section-label">Research programme</div>', unsafe_allow_html=True)
    st.subheader("Implemented now")
    st.markdown("- Correlated tenor-factor OU simulation with exact transitions and antithetic paths.\n- Par-swap-rate / annuity proxy valuation and netting-set aggregation.\n- Bilateral variation margin with threshold, MTA, call frequency and a discrete MPOR close-out proxy.\n- CVA with lognormal wrong-way intensity coupling, DVA, funding-cost and DIM/MVA proxies.\n- Seeded sensitivity and Monte Carlo convergence screens.")
    st.subheader("Next research tracks")
    st.markdown("1. **Full curve engine:** multi-curve bootstrapping, OIS discounting, term IBOR projection, basis and cross-currency swaps.\n2. **Margin:** SIMM sensitivities, schedule-vs-model comparison, procyclicality and MPOR stress.\n3. **Nonlinear trades:** swaptions and Bermudan swaptions; LSM vs randomized neural-network continuation values.\n4. **XVA acceleration:** multi-output DIM surrogates, validation on held-out market states and nested-MC cost comparisons.\n5. **Wrong-way risk:** joint market-credit models, stochastic intensity calibration and stress-conditioned exposure.")
    st.subheader("Research references")
    st.markdown("- Villarino & Leitao (2026), *On deep learning for computing the dynamic initial margin and margin value adjustment*, Applied Mathematics and Computation 510, DOI: [10.1016/j.amc.2025.129679](https://doi.org/10.1016/j.amc.2025.129679).\n- Moroso Varona, Michańków & Sakowski (2025/2026 preprint), *Randomized Neural Networks for estimation of exposure profiles and CVA for American Equity Options*, [arXiv:2606.24309](https://arxiv.org/abs/2606.24309).\n- Jain & Chherawala (November 2026), *Two Roads to Initial Margin: Quantitative Model Versus Schedule in Indian OTC Derivatives*, NIBM Working Paper 68 (discussion paper; not peer-reviewed).\n- Casu, Kalotychou & Katsoulis (2025), *Stress testing OTC derivatives: Clearing reforms and market frictions*, Journal of Financial Stability 77, 101388, DOI: [10.1016/j.jfs.2025.101388](https://doi.org/10.1016/j.jfs.2025.101388).")
    st.subheader("Open-source implementation references")
    st.markdown("- [OpenGamma Strata](https://github.com/OpenGamma/Strata): trade, market-data, curve-calibration and scenario analytics architecture.\n- [QuantLib](https://github.com/lballabio/QuantLib): instrument and model-pricing reference implementation.\n- [rateslib](https://github.com/attack68/rateslib): Python-first rates and multi-curve analytics; source-available under commercial terms, not an open-source dependency.\n- [tf-quant-finance](https://github.com/google/tf-quant-finance): numerical patterns for differentiable quant finance; archived, so not a runtime dependency.")

st.caption("OTC XVA Lab · seeded research build · synthetic data only")
