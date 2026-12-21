# OTC XVA Research Lab

**QR-Project-3** is a reproducible research environment for OTC derivatives counterparty risk. The first vertical is a stylised multi-netting-set interest-rate-swap book, with a transparent path from market factors to exposure, collateral and valuation adjustments.

<p align="center">
  <img alt="CI" src="https://github.com/ogrimm26/QR-Project-3/actions/workflows/ci.yml/badge.svg" />
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776AB" />
  <img alt="Research" src="https://img.shields.io/badge/focus-OTC%20XVA-167c73" />
</p>

## The idea

Build an **OTC counterparty-risk digital twin** that makes the modelling chain inspectable:

1. Correlated key-rate factors are simulated with exact Ornstein–Uhlenbeck transitions.
2. Vanilla swaps are marked using a par-swap-rate / deterministic-annuity representation.
3. Trades are aggregated only inside configured netting sets; the user must establish the legal basis for each grouping.
4. A stylised CSA applies bilateral variation margin, threshold, minimum transfer amount and call cadence.
5. Close-out exposure is measured over a discrete margin-period-of-risk (MPOR) horizon.
6. CVA, DVA, FVA and MVA proxies are produced alongside EE, PFE, ENE and DIM profiles.
7. A seeded experiment suite explores wrong-way risk, collateral design and Monte Carlo convergence.

This is a research model, not a production pricing library, SA-CCR engine, SIMM implementation or regulatory capital calculator. Its purpose is to create hypotheses, test numerical properties and provide a clean platform for higher-fidelity extensions.

## Multi-currency OTC research

The `Multi-currency lab` adds deterministic domestic/foreign discount curves, covered-interest-parity FX forwards, deliverable FX-forward NPV, cashflow-based constant-notional fixed/fixed cross-currency swap valuation, FX spot delta and parallel curve DV01. It is deliberately separate from the stochastic IRS exposure engine: FX basis calibration, resettable swaps, NDF fixing conventions, collateral-currency discounting and joint FX/rates exposure remain roadmap items.

## Dashboard

```bash
python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
python -m pip install -e ".[test]"
streamlit run app.py
```

The dashboard contains six workspaces:

- **Exposure overview** — EE/PFE/ENE profiles, XVA attribution and netting benefit.
- **Stress & sensitivity** — wrong-way loading, CSA threshold/call cadence and path-count convergence.
- **Multi-currency lab** — FX forwards, two-curve discounting, cross-currency swap cashflows and FX/curve sensitivities.
- **Backtesting** — out-of-sample PFE exception coverage, Kupiec and Christoffersen diagnostics, exception timeline and EE forecast errors. Supports timestamped historical forecast snapshots, scope validation, rolling exception rates, regime-stratified stress diagnostics, a downloadable CSV template and forecast snapshot export; the built-in held-out path is explicitly synthetic.
- **Portfolio & assumptions** — the synthetic swap book and current model inputs.
- **Research agenda** — implemented methods, open questions and source literature.

All default data is synthetic and deterministic. No credentials or external market-data connection are required.

## Run the tests

```bash
python -m pip install -e ".[test]"
pytest
```

The suite covers OU moments and reproducibility, correlation/configuration validation, swap sign conventions, par-at-inception behaviour, CSA transfer mechanics, MPOR alignment, a closed-form CVA oracle, wrong-way-risk directionality, controlled collateral/netting invariants, and end-to-end reproducibility. The current suite includes dedicated multi-currency curve, FX-forward, cross-currency swap and sensitivity tests in addition to the original IRS/XVA tests.

## Current model boundary

| Component | Current implementation | Explicit limitation |
|---|---|---|
| Market factors | Correlated Gaussian OU key-rate shocks on a weekly grid | Not calibrated to a live curve or volatility surface |
| IRS valuation | Par swap rate × deterministic fixed-leg annuity | Frozen-annuity proxy; no full coupon projection/discount curve engine |
| Netting | Trade aggregation by named netting set | Legal enforceability and cross-product close-out are not modelled |
| CSA | Bilateral VM threshold, MTA and discrete calls | Simplified settlement mechanics; no disputes, haircuts or independent amount |
| MPOR | Default-time collateral vs future close-out MTM | Discrete close-out proxy, not a full liquidation/settlement simulation |
| CVA | Hazard-rate Monte Carlo; optional lognormal wrong-way intensity | Stylised intensity coupling; no calibration to CDS or joint default model |
| DVA/FVA/MVA | Transparent profile-based approximations | Not complete funding, own-credit or SIMM frameworks |

Read [docs/methodology.md](docs/methodology.md), [docs/multicurrency_methodology.md](docs/multicurrency_methodology.md) and [docs/backtesting_methodology.md](docs/backtesting_methodology.md) before interpreting results. Read [docs/research_agenda.md](docs/research_agenda.md) for the evidence base and planned experiments.

## Roadmap

- [x] Reproducible correlated factor simulation
- [x] Multi-trade swap valuation and netting-set aggregation
- [x] Bilateral VM / threshold / MTA / call-frequency mechanics
- [x] MPOR close-out exposure proxy
- [x] CVA, DVA, FVA and DIM/MVA research metrics
- [x] Streamlit dashboard and baseline hypothesis screens
- [ ] OIS discounting, term-index projection and curve bootstrapping
- [ ] Key-rate DV01 and a sensitivity-based SIMM-style margin module
- [x] Deterministic FX forwards and constant-notional cross-currency swap cashflows
- [ ] FX forwards / NDFs integrated into stochastic joint FX/rates exposure
- [ ] Swaptions and Bermudan exercise: LSM vs randomized neural networks
- [ ] Calibrated stochastic intensity and market-credit dependence
- [ ] Surrogate models for conditional exposure / DIM with strict out-of-sample validation
- [x] PFE backtesting diagnostics (Kupiec / Christoffersen) and CSV ingestion
- [ ] Bootstrap confidence intervals and independent-seed studies

## References and implementation inspiration

Run and persist the seeded research screens with `PYTHONPATH=src python scripts/run_experiments.py --paths 512 --seed 2026`. The baseline manifest is stored at [research/results/first_pass.json](research/results/first_pass.json); it is a single-seed exploratory snapshot, not statistical evidence.

The research register is maintained in [docs/research_agenda.md](docs/research_agenda.md). Core open-source reference implementations include [OpenGamma Strata](https://github.com/OpenGamma/Strata) and [QuantLib](https://github.com/lballabio/QuantLib). These are reference architectures and validation targets, not runtime dependencies of the initial engine. The rateslib project is source-available under a commercial licence, not open source, and is therefore not a dependency or a default adaptation target.

## Reproducibility contract

- Randomness is controlled by an explicit seed.
- Experiment configurations are explicit dataclasses and validated at construction.
- Test cases target numerical properties rather than implementation details wherever possible.
- Synthetic assumptions and reduced-form approximations are labelled in code and in the UI.
- A research claim is not considered established from a single seeded run; uncertainty and independent replication are required.

## License

MIT.
