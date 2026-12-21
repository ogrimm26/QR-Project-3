# Multi-currency valuation methodology

## Scope

This module is a deterministic cashflow and sensitivity sandbox. It is intentionally independent of the stochastic IRS exposure engine introduced in the first release. Do not interpret its output as a calibrated dealer valuation, an NDF settlement calculation, a resettable cross-currency basis swap, or a collateral-currency XVA result.

## Discount curves

A curve stores continuously compounded zero rates \(z(t_i)\) at strictly increasing times, including \(t_0=0\). At each node,

\[
P(0,t_i)=\exp(-z(t_i)t_i).
\]

Between nodes, the implementation interpolates \(\log P(0,t)\) linearly. Outside the quoted range it extrapolates the last/first zero rate flat. This is a transparent interpolation convention, not a claim that it is the best market interpolation for every curve. A future calibration layer should use instrument-specific helpers, quote conventions and curve-family dependencies.

## FX forwards and quote convention

The spot quote is domestic currency units per one foreign currency unit. Under covered interest parity, with domestic and foreign discount factors collateralised consistently,

\[
F_{d/f}(0,T)=S_{d/f}(0)\frac{P_f(0,T)}{P_d(0,T)}.
\]

For a contract that receives foreign notional \(N_f\) and pays domestic strike \(K\) at maturity, domestic-currency value is

\[
V_d(0)=N_f\left[S_{d/f}(0)P_f(0,T)-K P_d(0,T)\right].
\]

At the CIP forward strike, this value is zero. The spot delta is \(N_fP_f(0,T)\). Domestic and foreign DV01s in the implementation are full revaluations after a parallel +1bp shift of the corresponding continuously compounded zero-rate nodes.

This is a deliverable FX-forward representation. NDFs require fixing-source, fixing-date, settlement-currency and cash-settlement rules; those are not silently approximated here.

## Constant-notional fixed/fixed cross-currency swap

The demonstrator has one fixed leg in each currency. Initial exchanges are omitted under the assumption that the two initial notionals are spot-equivalent. Final principal exchanges are included. Each leg is discounted on its own currency curve, and the foreign-currency PV is converted at spot.

The sign convention is explicit: the domestic leg is paid and the foreign leg received in the demo. A production implementation must model actual payment calendars, accrual day counts, business-day adjustments, initial/final exchange conventions, coupon frequencies, basis spreads and resettable notionals. Floating legs require projected cashflows from the relevant index curves, not a fixed coupon proxy.

## Sensitivity convention

- **Spot delta:** derivative of domestic NPV with respect to the domestic-per-foreign spot quote.
- **Domestic DV01:** NPV after a +1bp parallel domestic zero-curve bump minus base NPV.
- **Foreign DV01:** NPV after a +1bp parallel foreign zero-curve bump minus base NPV.

The curve DV01s are finite-difference parallel shifts. They are not key-rate DV01s, bucketed curve risk, or a full market-risk report. The sign depends on the leg direction and should be checked against independent analytic or bump-and-revalue oracles.

## Numerical invariants covered by tests

1. Discount factors equal the node definitions and remain positive.
2. Log-discount interpolation reproduces the midpoint expected from linear interpolation in log space.
3. FX forward at zero maturity equals spot.
4. CIP forward strike produces zero forward NPV.
5. A lower (higher) receive-foreign/pay-domestic strike increases (decreases) NPV.
6. A curve-consistent par fixed/fixed CCS has zero NPV under the simplified schedule.
7. Spot delta and domestic/foreign curve bump signs agree with the contract cashflow directions.
8. Invalid curve nodes, non-positive notionals, inconsistent schedules and invalid bumps are rejected.

## Next quantitative steps

- Bootstrap discount and projection curves from deposit/OIS, futures and swap quotes.
- Add FX swap points and cross-currency basis quotes; solve and reprice calibration instruments.
- Introduce collateral currency as a first-class pricing input and validate collateral-currency transformations.
- Add resettable-notional basis swaps and NDF fixing/settlement.
- Add stochastic correlated FX/rates paths and cross-currency exposure/netting.
- Reconcile prices and sensitivities against QuantLib / Strata implementations or independently derived analytic benchmarks.
