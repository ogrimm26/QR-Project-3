# Exposure backtesting methodology

## Data contract

The backtesting interface consumes one out-of-sample observation per valuation date and a forecast made before that observation. Required CSV columns are:

- `observed_exposure`: realised positive exposure at the stated horizon and valuation basis.
- `pfe_975`: forecast 97.5% PFE for the same horizon, netting scope, currency and valuation convention.

Optional columns are `date` and `predicted_ee`. Dates should be ordered, unique and aligned to the forecast horizon. The implementation deliberately does not silently resample, fill missing observations or reconcile different currencies. Users must construct a valid observation panel before upload.

## PFE exception tests

An exception occurs when observed positive exposure strictly exceeds forecast PFE. For target exception probability \(\alpha=2.5\%\), the unconditional-coverage test compares the observed exception frequency \(\hat p=k/n\) with \(\alpha\):

\[
LR_{uc}=-2\left[\ell(\alpha;k,n)-\ell(\hat p;k,n)\right],
\quad
\ell(p;k,n)=k\log p+(n-k)\log(1-p).
\]

Under the null, this is asymptotically chi-square with one degree of freedom (Kupiec). The independence test compares an iid Bernoulli exception sequence with a first-order two-state Markov alternative using the four transition counts \(n_{00},n_{01},n_{10},n_{11}\) (Christoffersen). Conditional coverage is the sum of the unconditional-coverage and independence likelihood-ratio statistics.

The implementation reports p-values, but small samples and rare 2.5% exceptions make asymptotic tests low-powered. A non-rejection is not evidence that the model is correct. For production-grade analysis, supplement these tests with exact/binomial confidence intervals, duration tests, conditional coverage, stress-period stratification and bootstrap uncertainty.

## Expected-exposure forecast errors

If `predicted_ee` is supplied, the dashboard reports MAE, RMSE and signed bias (forecast minus realised exposure). These are pointwise forecast diagnostics; they do not replace distributional calibration tests.

## Synthetic holdout mode

The dashboard's built-in example uses one simulated path as a held-out pseudo-realisation and estimates PFE/EE from the remaining paths. This avoids using the held-out path in its own forecast, but it is still a model-generated experiment, not a historical backtest and not independent evidence about real-world calibration.

## Interpretation controls

A meaningful historical backtest requires: consistent trade population and netting scope; valuation dates and horizons fixed in advance; forecast snapshots timestamped before realised outcomes; consistent collateral/MPOR assumptions; treatment of matured, terminated and newly entered trades; and an explicit policy for missing data and overlapping horizons. Do not pool heterogeneous currencies or horizons without normalisation or stratification.
