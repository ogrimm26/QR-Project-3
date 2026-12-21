# Exposure backtesting methodology

## Forecast snapshot contract

Each row is one realised portfolio-level observation at a fixed horizon. Required fields:

- `observed_exposure`: realised positive exposure at the observation date.
- `pfe_975`: forecast 97.5% PFE for the same horizon and portfolio.
- `forecast_asof`: timestamp at which the forecast was generated.
- `observation_date`: timestamp of the realised exposure.

The timestamp pair is strongly recommended for historical uploads and must be supplied together when used. Legacy files without timestamps remain accepted, but cannot be checked for look-ahead.

Recommended scope fields are `portfolio_id`, `netting_set`, `currency`, `horizon_days` and `model_version`; `predicted_ee` is optional. Every forecast timestamp must strictly precede its observation. If any scope field is present, the current pooled test requires it to be constant across the file. Partition the data and run separate tests rather than pooling different currencies, horizons, netting sets, portfolios or model versions. This prevents a misleading aggregate coverage statistic from hiding a local calibration failure.

The implementation rejects missing or invalid timestamps, forecast look-ahead, duplicate/out-of-order observation dates, mixed scope fields, non-finite values and negative positive-exposure inputs. It does not silently repair, resample, interpolate or currency-convert observations.

## PFE exception tests

An exception occurs when observed positive exposure strictly exceeds forecast PFE. For target exception probability \(\alpha=2.5\%\), the unconditional-coverage test compares observed exception frequency \(\hat p=k/n\) with \(\alpha\):

\[
LR_{uc}=-2\left[\ell(\alpha;k,n)-\ell(\hat p;k,n)\right],
\quad
\ell(p;k,n)=k\log p+(n-k)\log(1-p).
\]

Under the null, this is asymptotically chi-square with one degree of freedom (Kupiec). The independence test compares an iid Bernoulli exception sequence with a first-order two-state Markov alternative using transition counts \(n_{00},n_{01},n_{10},n_{11}\) (Christoffersen). Conditional coverage is the sum of the unconditional-coverage and independence likelihood-ratio statistics and is asymptotically chi-square with two degrees of freedom.

The dashboard reports asymptotic p-values and a trailing rolling exception rate. Rare 2.5% exceptions and small samples make asymptotic tests low-powered. Rolling rates are descriptive and overlapping windows are not independent tests. A non-rejection is not evidence that the model is correct. Supplement with exact/binomial confidence intervals, duration tests, stress-period stratification and bootstrap uncertainty.

## Expected-exposure forecast errors

If `predicted_ee` is supplied, the dashboard reports MAE, RMSE and signed bias (forecast minus realised exposure). These are pointwise forecast diagnostics; they do not replace distributional calibration tests.

## Simulation holdout diagnostic

The dashboard's internal example selects one Monte Carlo path as a pseudo-realisation and estimates PFE/EE from the remaining paths. The selected path is excluded from its own forecast. This is a useful pipeline self-test, but it remains model-generated and temporally dependent—not historical backtesting or independent evidence of real-world calibration.

## Interpretation controls

A meaningful historical backtest requires consistent trade population and netting scope; valuation dates and horizons fixed in advance; forecast snapshots timestamped before realised outcomes; consistent collateral/MPOR assumptions; treatment of matured, terminated and newly entered trades; and explicit policies for missing data and overlapping horizons. Backtest forecasts must be archived at generation time: recomputing them later with revised trades, market data, model code or parameters creates look-ahead and survivorship risks.


## Forecast snapshot export

The dashboard can export the current engine run's 97.5% PFE and EE at a selected business-day horizon. The export records the forecast-as-of timestamp, observation date, portfolio, currency, horizon and model version. The realised exposure field is deliberately blank: populate it only after the outcome is observed, without changing the archived forecast. The engine grid uses a 252-business-day year and the nearest grid point; the selected horizon must be within half a grid step. This is a downloadable forecast archive primitive, not a persistent database. Store the file under the organisation's normal immutable model-output controls.


## Stress-period and regime stratification

If the uploaded panel includes a `regime` column, the dashboard computes separate exception coverage, Kupiec and Christoffersen diagnostics, and EE errors for each regime. Labels must be assigned from information available independently of the realised exposure (for example, a pre-specified market-volatility or liquidity threshold). The implementation never infers stress labels from PFE breaches. Regimes with fewer than two observations are marked insufficient and receive no p-values. For statistically meaningful inference, use pre-declared regime rules, adequate samples and confidence intervals; regime comparisons are descriptive when sample sizes are small.
