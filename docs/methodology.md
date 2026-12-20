# Model methodology and validation boundaries

## 1. Risk-factor dynamics

For each tenor node, the model simulates a mean-reverting Gaussian factor

\[
  dX_t = -a X_t\,dt + \sigma\,dW_t,
\]

with correlated Brownian drivers across tenor nodes. The exact transition is

\[
  X_{t+\Delta t}=e^{-a\Delta t}X_t + \sigma\sqrt{\frac{1-e^{-2a\Delta t}}{2a}}\,Z,
\]

where the variance term is interpreted as \(\sigma^2\Delta t\) when \(a=0\). This avoids Euler discretisation bias for the OU state. Antithetic paths are available to reduce Monte Carlo noise. The default simulation grid is weekly; two steps therefore approximate a ten-business-day MPOR. The current parameters are illustrative and are not calibrated to market quotes.

## 2. Swap valuation proxy

For trade \(j\), the mark-to-market is represented as

\[
  V_j(t)=s_j N_j A_j(t)\big(S_j(t)-K_j\big),
\]

where \(s_j=+1\) for pay-fixed / receive-floating and \(-1\) for receive-fixed / pay-floating, \(N_j\) is notional, \(K_j\) is the fixed rate, \(S_j(t)\) is the simulated par swap rate, and \(A_j(t)\) is a deterministic fixed-leg annuity. Annuities are generated on a regular semiannual schedule using a flat discount rate.

This is a controlled first-order rates exposure proxy. It does not rebuild a discount curve and projection curve in every scenario; it omits multi-curve basis, fixing/payment conventions, stubs, business-day calendars, convexity and full floating-leg repricing. It must not be interpreted as a trade valuation engine for production use.

## 3. Netting and collateral

Trade values are summed by `netting_set` before exposure is taken. Different netting sets remain separate. The collateral balance is signed: positive means collateral held from the counterparty; negative means collateral posted by the bank. At each margin call, the target balance is the mark-to-market outside the bilateral threshold. A transfer occurs only when the change in target balance meets the MTA.

At default time \(t_i\), close-out value uses the portfolio MTM at \(t_{i+m}\), where \(m\) is the discrete MPOR in time steps, less collateral available at \(t_i\). The default weekly grid uses two steps as an approximation to a ten-business-day MPOR. This captures market movement during the close-out period. It is a transparent discrete proxy; it does not model collateral settlement lags, disputes, liquidation costs, haircuts, segregation, rehypothecation or close-out legal terms.

## 4. Exposure profiles

For each netting set, positive close-out exposure is \(E^+(t)=\max(V_{closeout}(t)-C(t),0)\) and negative exposure is \(E^-(t)=\max(C(t)-V_{closeout}(t),0)\). The dashboard reports:

- EE: pathwise mean of positive exposure.
- PFE: 97.5th percentile of positive exposure.
- ENE: pathwise mean of negative exposure.
- DIM proxy: selected quantile of absolute portfolio MTM changes over MPOR.

The DIM proxy is not ISDA SIMM. It does not calculate prescribed sensitivities, risk weights, correlations, concentration add-ons or regulatory aggregation.

## 5. Valuation adjustments

With constant counterparty hazard \(\lambda_c\), loss-given-default \(L_c\), discount factor \(D(t)\) and interval default probability \(\Delta PD_i\), the unilateral CVA estimator is

\[
  CVA \approx L_c\sum_i D(t_i)\,EE(t_{i+1})\,\Delta PD_i.
\]

With non-zero wrong-way loading, counterparty intensity is made path-dependent through a mean-normalised lognormal coupling

\[
  \lambda_c(t)=\lambda_0\exp\big(\beta Z_t-\tfrac12\beta^2\big),
\]

where \(Z_t\) is the first standardised tenor factor. Pathwise survival is updated from this intensity. Positive \(\beta\) is wrong-way only for exposure profiles that tend to rise with that factor; the sign is not universally adverse.

DVA uses the own hazard and negative exposure. FVA is a funding-spread integral over expected positive exposure. MVA is an IM-funding-spread integral over the DIM proxy. These are transparent comparative approximations, not a complete accounting or funding framework. Net XVA is displayed as \(CVA-DVA+FVA+MVA\).

## 6. Validation requirements before stronger claims

1. Replace the swap proxy with a multi-curve cash-flow engine and validate against QuantLib / Strata / rateslib benchmarks.
2. Check curve calibration, par-swap rates, DV01, convexity and bump-and-revalue consistency.
3. Add convergence confidence intervals from independent seeds and verify antithetic variance reduction, rather than assuming it.
4. Validate MPOR collateral logic against a separately coded reference implementation and boundary cases.
5. Compare CVA estimates against closed-form constant-hazard cases and a high-path benchmark.
6. Calibrate wrong-way parameters to defensible joint market-credit evidence; run sign and tail sensitivity tests.
7. Add trade-level, netting-set and portfolio-level reconciliation tests before introducing more product types.
8. Treat every surrogate model as an approximation: preserve an untouched hold-out set, compare against nested Monte Carlo / regression benchmarks and report tail errors as well as average error.

## 7. Reproducibility

Each configuration is immutable and validates its inputs. The simulation seed, path count, time step, correlation matrix, CSA inputs and credit assumptions are explicit. Dashboard data is synthetic; no real counterparty, trade, market quote or confidential bank position is included.
