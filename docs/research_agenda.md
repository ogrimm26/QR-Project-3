# OTC derivatives research agenda

Research notes are split into evidence, implementable hypotheses and open validation work. Peer-reviewed articles, working papers and preprints are labelled separately; a recent date alone is not treated as evidence of correctness.

## Selected recent research

### 1. Deep learning for dynamic initial margin / MVA

**Joel P. Villarino and Álvaro Leitao (2026).** “On deep learning for computing the dynamic initial margin and margin value adjustment.” *Applied Mathematics and Computation*, Volume 510, 1 February 2026, article 129679. [DOI: 10.1016/j.amc.2025.129679](https://doi.org/10.1016/j.amc.2025.129679). [Publisher page](https://www.sciencedirect.com/science/article/pii/S0096300325004059).

The paper trains a multi-output neural network on noisy but unbiased single-path IM realisations to approximate a time-dependent DIM function from initial market-state variables. The authors report tests under Hull–White and CIR++ models and portfolios of different complexity. The attractive research angle is reducing the cost of nested Monte Carlo without repeatedly retraining for each initial state. Our follow-on should reproduce the logic with a strict train/validation/test split, benchmark against conditional Monte Carlo and measure tail calibration and MVA error, not just average regression loss.

### 2. Randomized neural networks for exposure and CVA of American options

**Isidro Moroso Varona, Jakub Michańków and Paweł Sakowski.** “Randomized Neural Networks for estimation of exposure profiles and Credit Valuation Adjustment (CVA) for American Equity Options.” [arXiv:2606.24309](https://arxiv.org/abs/2606.24309), dated 23 June 2026; the manuscript identifies itself as an October 2025 thesis/preprint. [Code repository](https://github.com/isidromoroso/thesis_final_code).

The study extends randomized least-squares Monte Carlo (RLSM) to American-option exposure profiles and unilateral CVA, compares it with classical LSM, and includes path convergence and sensitivity analysis. The useful transfer is not to apply an equity-option method blindly to swaps: it is the disciplined benchmark design—LSM baseline, randomized network alternative, common path samples, out-of-sample exercise-policy evaluation, netting-aware CVA, and dimension/runtime comparisons. A Bermudan swaption module is a natural later milestone.

### 3. Indian OTC initial-margin methodology comparison

**Siddhi Jain and Tasneem Chherawala (November 2026).** “Two Roads to Initial Margin: Quantitative Model Versus Schedule in Indian OTC Derivatives.” NIBM Working Paper Series WP68/2026. [Working-paper PDF](https://www.nibmindia.org/static/working_paper/NIBM_WP68_SJTC.pdf).

This is a discussion paper, explicitly not peer-reviewed. It builds a synthetic India-representative portfolio using USDINR NDFs, a USDINR option, MIBOR-linked swaps/OIS and an EURINR cross-currency swap. The abstract reports that the schedule approach can require nearly twice the collateral of a risk-based model for the hedged portfolio studied, and that directionality / optionality can change the comparison. The paper says its portfolio is synthetic because public trade-level uncleared OTC data are unavailable. This is a valuable local research question: compare model-based risk margin and standardised schedule outcomes on transparent synthetic INR/FX portfolios, then stress the assumptions. We should reproduce the methodology independently rather than treat the reported magnitudes as universal.

### 4. OTC clearing reforms and market frictions

**Barbara Casu, Elena Kalotychou and Petros Katsoulis (March 2025).** “Stress testing OTC derivatives: Clearing reforms and market frictions.” *Journal of Financial Stability*, Volume 77, article 101388. [DOI: 10.1016/j.jfs.2025.101388](https://doi.org/10.1016/j.jfs.2025.101388).

The paper develops a stress-testing network model for OTC derivatives participants and studies how mandatory collateralisation affects liquidity, counterparty and systemic risk. Its reported trade-off is important for the dashboard: collateralisation may reduce counterparty/systemic risk while increasing liquidity-driven default pressure and the role of CCP loss transmission. This motivates adding liquidity and collateral funding stress alongside CVA alone.

### 5. Deep xVA solver

**Alessandro Gnoatto, Athena Picarelli and Christoph Reisinger.** “Deep xVA Solver: A Neural Network–Based Counterparty Credit Risk Management Framework.” [SIAM publication page](https://epubs.siam.org/eprint/B5RFTKWPEYMSGTYATFIX/full), DOI: 10.1137/21M1457606.

The framework uses coupled BSDEs and neural-network solvers for portfolio-wide xVA problems, with outputs including valuation adjustments, hedge ratios, dynamic risk measures and collateral accounts. It is a foundational rather than newest reference, but it provides a mathematical route toward high-dimensional portfolio XVA and hedge-aware risk rather than a simple exposure surrogate.

## Open-source implementation references

| Project | What to borrow | How QR-Project-3 should use it |
|---|---|---|
| [OpenGamma Strata](https://github.com/OpenGamma/Strata) | Product/trade abstractions, market data, curve calibration, scenario analytics | Treat as a reference architecture and cross-check target for curve and trade valuation |
| [QuantLib](https://github.com/lballabio/QuantLib) | Instruments, schedules, day counts, term structures, Hull–White and pricing engines | Independent benchmark for cash-flow and vanilla swap valuations |
| [rateslib](https://github.com/attack68/rateslib) | Python-first rates products, curves, multi-curve pricing and risk | Source-available under commercial terms; not open source, so review licence before any use |
| [Advanced-XVA-Framework](https://github.com/AIM-IT4/Advanced-XVA-Framework) | End-to-end XVA component decomposition and MPOR/SIMM/CCP workstreams | Use as an architectural checklist; independently validate formulae and tests before adapting |
| [tf-quant-finance](https://github.com/google/tf-quant-finance) | Differentiable numerical methods and stochastic-process patterns | Historical reference only; repository is archived and should not be a dependency |
| [RLSM thesis code](https://github.com/isidromoroso/thesis_final_code) | Randomised neural optimal-stopping implementation | Later compare against an independently tested LSM baseline for Bermudan swaptions |

## Repository review notes

- **Advanced-XVA-Framework** is a compact public project with an end-to-end feature checklist (CVA/DVA/FVA/MVA/KVA, MPoR and CCP waterfall). Its visible `tests/test_xva.py` checks basic profile shapes/signs and an accounting identity for the aggregate cost; that is useful smoke coverage but is not, by itself, independent numerical validation. No repository `LICENSE` file was found during review, so do not copy its code without clarifying rights.
- **RLSM thesis code** provides Black–Scholes/Heston path engines and a randomized-neural-network least-squares Monte Carlo implementation with a ridge-regression readout. Its implementation has explicit timeline and configuration validation, which is a good design cue for the later Bermudan-swaption module. No repository `LICENSE` file was found during review, so use it as a methodological reference rather than copying source.
- **OpenGamma Strata** is maintained under the `tradingtechnologies/Strata` repository namespace (the legacy OpenGamma URL redirects). Its README identifies Apache 2.0 licensing and a modular product / market / pricer / measure / calc architecture.
- **QuantLib** is a BSD-3-Clause open-source framework with a substantial test suite and CI; it is the strongest independent reference for vanilla cash-flow valuation, schedules, term structures and Hull–White model behaviour.
- **rateslib** is a mature Python fixed-income library, but its README explicitly states that it is source-available and commercially licensed, not open source. It is not a dependency of this project.
- **tf-quant-finance** contains useful differentiable numerical-method patterns but is archived; do not make the project depend on it.

## First research hypotheses

| ID | Hypothesis | Experiment | Required evidence |
|---|---|---|---|
| H1 | Wrong-way dependence can materially change CVA even when the marginal rate-factor distribution is unchanged. | Use an all-payer book with effectively no VM to isolate positive/negative market-credit loadings under common random numbers; then repeat with VM enabled to test collateral interaction. | Monte Carlo confidence intervals; sign reversal checks; compare with independent intensity implementation. |
| H2 | More frequent margin calls and lower thresholds reduce unsecured exposure, but create a funding / collateral trade-off. | Sweep threshold, MTA, call cadence and MPOR; report CVA, peak PFE and IM funding. | Collateral ledger reconciliation; monotonicity only under clearly stated assumptions; independent seeds. |
| H3 | Netting benefit is nonlinear in trade direction, tenor and factor correlation. | Compare gross trade-level positive exposure with positive exposure after netting within legal sets; vary key-rate correlation. | Same simulated paths; no netting across distinct legal sets; pathwise reconciliation. |
| H4 | Antithetic variates improve precision for selected exposure metrics. | Repeated independent-seed experiments with antithetic on/off over increasing path counts. | Empirical standard error / RMSE against a high-path reference, not just one run. |
| H5 | A learned DIM/EE surrogate can reduce runtime while retaining exposure-tail accuracy. | Train on single-path noisy labels; validate against nested MC and an untouched market-state holdout. | MAE/RMSE, PFE/tail error, MVA error, runtime and stability under stress states. |
| H6 | Model-based margin and schedule margin can rank synthetic Indian OTC portfolios differently. | Construct MIBOR IRS/OIS, USDINR NDF/options and EURINR CCS books; compare margin under hedged, directional and stress configurations. | Published rules/parameter provenance, independent sensitivity engine, no claims based on the NIBM working paper alone. |
| H7 | Bermudan swaption exercise-policy approximation is a dominant computational lever for XVA. | LSM vs RLSM / neural continuation value with netting-aware exposures. | Price and exercise-policy convergence, CVA convergence, pathwise and runtime comparisons. |

## Immediate build sequence

1. Replace the proxy swap pricer with a curve-aware IRS valuation module and use QuantLib / Strata / rateslib as independent checks.
2. Add key-rate DV01 and cross-tenor bump tests; then build a sensitivity-based IM module.
3. Add FX forwards / NDFs and cross-currency swaps, retaining currency-specific curves and collateral currency assumptions.
4. Add a Bermudan swaption with LSM and RLSM alternatives; only then benchmark neural exposure / DIM surrogates.
5. Add liquidity funding, collateral scarcity, and wrong-way stress scenarios so the research doesn't optimise CVA while ignoring the cost of collateral.

## Data limitations

Public trade-level bilateral OTC portfolios are generally not available in a form suitable for direct reproduction. The first version therefore uses synthetic trades and parameterised risk factors. Real market calibration should be a separate explicit data layer with quote timestamps, source, instrument definitions, curve conventions and stale-data checks. No synthetic chart should be labelled as an observed market fact.
