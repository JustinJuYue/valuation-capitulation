# Valuation Capitulation: Forecast Revisions, Consensus Compression, and Equity Market Fragility

**Author:** Justin Ju, *Imperial College London* (`jj1824@ic.ac.uk`)  
**Date:** November 28, 2026 (live market close through Friday, November 27, 2026)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(46%20Pages)-b31b1b.svg)](paper/Valuation_Capitulation_2026.pdf)
[![Live Interactive Dashboard](https://img.shields.io/badge/Interactive%20Dashboard-GitHub%20Pages-0b5394.svg)](https://justinjuyue.github.io/valuation-capitulation/)
[![Daily Dashboard Refresh](https://github.com/JustinJuYue/valuation-capitulation/actions/workflows/daily_dashboard_refresh.yml/badge.svg)](https://github.com/JustinJuYue/valuation-capitulation/actions/workflows/daily_dashboard_refresh.yml)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](#license)

---

## Overview

Does the capitulation of bearish market strategists during sustained equity rallies signal fundamental convergence or heightened market fragility? This repository contains the complete **46-page camera-ready research manuscript**, **micro-founded three-period equilibrium solver**, **74-year empirical replication pipeline**, **adversarial referee audit trail**, and **self-contained interactive Air-Pocket & Critical Earnings ($g^*$) Monitoring Dashboard**.

### Four Core Contributions
1. **Eliminating Galton's Fallacy & Passive-Attrition Leakage (`Proposition 1` & `Corollary 1`):** Naive bottom-minus-top quartile forecast revisions generate a spurious **`+4.34 pp`** bias (`93.8%` positive) in calibrated $N=16$ Monte Carlo simulations and **`+12.01 pp`** (`97.2%` positive) across 145 Philadelphia Fed Livingston Survey waves (1952–2026). Causal Empirical Bayes shrinkage (`-0.38 pp`) and $t-2$ lagged-rank IV sorting eliminate the bias (cutting forecaster-level reversion by 71%). Corollary 1 proves exact heteroskedastic over-correction and single-bear replacement leakage (`+1.41 pp` for $m=1/16$, matching JPMorgan's 2024 strategist turnover).
2. **Valuation Capitulation vs. Buy-Side Discipline (`Proposition 2`):** Exact logarithmic decomposition ($\Delta\ln T = \Delta\ln\mathrm{EPS} + \Delta\ln\mathrm{P/E}$) contrasts the 2021 earnings boom ($\Delta\ln\mathrm{EPS}=+14.17\%$, $\Delta\ln\mathrm{P/E}=-5.53\%$) against 2024 multiple expansion ($\Delta\ln\mathrm{P/E}=+7.62\%$ across banks; $+14.18\%$ among named capitulators, exact permutation $p=0.0179$), even as **90.0% of buy-side institutions** in Dahlquist & Ibert (2026, *JFE*) forecasted negative annual P/E repricing (`-1.33%/yr`, $p=0.0003$). Across 74 years of Livingston data, investment bankers (`Category I`) compress cross-sectional dispersion significantly faster than tenured academics (`Category A`) as CAPE rises (`-1.23 pp` Bessel-corrected $\mathrm{SD}(\ln T)$, $p=0.0214$).
3. **Left-Tail Fragility, 145-Year Earnings Cliffs & Out-of-Sample Horse Race (`Propositions 3–4`):** Strictly causal left-tail compression ($LTC$) under high CAPE is invisible at the mean (Hodrick 1B $p=0.357$) yet worsens 12-month 5th-percentile returns by **`-14.78 pp`** ($p_N=0.024$; small-$N$-controlled **`-15.19 pp`**, $p_N=0.011$, $p_E=0.039$), while right-tail and symmetric placebos fail. Blending fragility with a macro/earnings challenger in a strictly expanding-window OOS horse race (1980–2025, zero overlap $s\le t-2$) wins on left-tail pinball skill (`+7.7%` return, `+5.8%` MaxDD), worst-20% crash log-density ($p=0.036$ vs. no-$LTC$ ablation), and dynamic portfolio management (MaxDD `-27.3%` vs. `-40.1%` buy-and-hold; `+138 bps/yr` CRRA utility gain). Across 145 years of Shiller data, booming trailing earnings under $\mathrm{CAPE}\ge 30$ decelerate below `+5%` within 12 months `72.2%` of the time, inflicting a **`-15.1 pp`** ($p=0.0041$) valuation cliff.
4. **Zero-Parameter Air-Pocket Index ($API_t$), Dry-Powder Reserve ($DPR_t$) & Live Nov 27, 2026 Diagnosis:** Constructing a zero-parameter strictly causal Air-Pocket Index across 1955–2026 (`-10.9 pp` 70Y return spread, Hodrick $p=0.008$; `0.746` OOS bear-market AUC in the 2007–2025 CFTC institutional era vs. `0.557` CAPE-only) shows that **October 6, 2026 (`7,818.93`) hit a 37-year record dry-powder exhaustion ($API_{\mathrm{Pre}} = 94.5$, $DPR = 5.5\%$)**. As of **November 27, 2026 (`7,297.49`)**, only **`41.5%–60.1%`** of excess structural overhang has been purged ($API_{\mathrm{Pre}} = 76.0$, $API_{\mathrm{Live}} = 73.6$), leaving markets in a **Knife-Edge Regime II Equilibrium** ($\mathrm{MaR}_{0.05} = -22.4\%$, $\mathrm{ES}_{0.05} = -37.7\%$, positive median $+12.0\%$, dynamic earnings hurdle $g^*_t = +10.6\%$, HY OAS non-confirmation at a fresh wide of `3.77%`, `SKEW = 145.9`, `VRP = -7.84`).

---

## Interactive Live Air-Pocket & $g^*$ Monitoring Terminal

Open the 100% self-contained, zero-CDN interactive dashboard locally or via GitHub Pages:
- **Live Web App (Auto-Updated Daily):** [https://justinjuyue.github.io/valuation-capitulation/](https://justinjuyue.github.io/valuation-capitulation/)
- **Automated Daily Refresh (GitHub Actions):** Runs automatically **Monday–Friday after US market close** (`22:30 UTC` + `02:00 UTC` FRED/CFTC catch-up via [`.github/workflows/daily_dashboard_refresh.yml`](.github/workflows/daily_dashboard_refresh.yml)) pulling live Yahoo Finance, FRED, CFTC TFF, and Shiller updates while keeping the academic manuscript PDF frozen at the verified **November 27, 2026** benchmark. Latest machine-readable snapshot: [`dashboard/live_status.json`](dashboard/live_status.json).
- **Local File:** [`dashboard/air_pocket_dashboard.html`](dashboard/air_pocket_dashboard.html)
- **Editable 2027 Wall Street Targets:** Update [`config/ws_strategist_live_2027.json`](config/ws_strategist_live_2027.json) (even directly in the GitHub web UI — pushing triggers an automatic dashboard rebuild!), or run locally:
  ```bash
  python3 code/13_build_live_dashboard.py --refresh
  ```

---

## Key Visuals

### Structural Equilibrium & Phase Diagram (Propositions 1–4)
![Structural Model](output/figures/fig1_structural_model.png)

### Strictly Causal Air-Pocket Index, Crisis Precursors & Nov 2026 Purge Audit
![Air-Pocket Index](output/figures/fig7_air_pocket_history_and_purge.png)

### Adversarial Out-of-Sample Synthesis & Late-Nov 2026 Cross-Asset Scorecard
![Adversarial Synthesis](output/figures/fig6_adversarial_horserace_and_cliff.png)

---

## Repository Structure

```text
├── paper/
│   ├── Valuation_Capitulation_2026.pdf   # Camera-ready English manuscript
│   ├── Valuation_Capitulation_2026.tex   # Full LaTeX source
│   ├── references.bib                    # Complete BibTeX bibliography
│   └── theory_draft.tex                  # Standalone theory + proofs module
├── dashboard/
│   └── air_pocket_dashboard.html         # 100% offline interactive monitoring terminal
├── docs/
│   └── index.html                        # GitHub Pages deployment of the live dashboard
├── config/
│   └── ws_strategist_live_2027.json      # Editable 2027 Wall Street target inputs
├── code/
│   ├── 01_acquire_data.py                # Deterministic primary public data downloader (SHA-256 logged)
│   ├── 02_clean_livingston.py            # 74-year Livingston SPI/SPIF + CPAT microdata splicer
│   ├── 02_structural_model.py            # Numerical equilibrium solver & Figure 1 generator
│   ├── 03_clean_shiller_market_cftc.py   # Live Shiller, daily market/FRED, CFTC TFF, Dahlquist-Ibert
│   ├── 04_build_master_and_audit.py      # Zero-look-ahead semiannual panel & live Nov 2026 snapshot
│   ├── 05_galton_and_career_concerns.py  # Frameworks 1–2 (Galton MC, Livingston IV/EB, Career DiD)
│   ├── 06_quantile_lp_and_tail_risk.py   # Framework 3 (Quantile Local Projections, B=2,000 block boot)
│   ├── 07_regime_models_and_nov2026_nowcast.py # Framework 4 (ABG skewed-t, OOS validation, analogs)
│   ├── 08_figures_and_tables.py          # Round-1 publication tables & figures
│   ├── 09_referee_adversarial_tests.py   # Hostile Referee #2 stress tests & Stambaugh MC size audit
│   ├── 10_challenger_bull_model.py       # Adversarial Bull-Supercycle challenger & daily event study
│   ├── 11_remediation_and_final_synthesis.py # Round-2 remediations, OOS LTC ablation, harmonized Table 7
│   ├── 12_air_pocket_precursor_study.py  # Strictly causal Air-Pocket Index (API), DPR, Table 8 & Fig 7
│   └── 13_build_live_dashboard.py        # One-click live refresh & self-contained HTML dashboard builder
├── data/
│   ├── DATA_AUDIT.md                     # Complete archival provenance & sanity-check audit
│   └── raw/acquisition_manifest.json     # Exact primary URLs & SHA-256 hashes of all raw files
├── output/
│   ├── figures/                          # All 7 vector PDF + 300-DPI PNG publication figures
│   └── tables/                           # All LaTeX booktabs tables & canonical JSON metrics
└── reviews/
    ├── referee_report_round1.md          # Hostile Referee #2 Round-1 critique (8 attacks)
    ├── bull_vs_bear_debate.md            # Adversarial Bull-Supercycle vs. Fragility debate
    ├── referee_report_round2.md          # Round-2 Referee #2 Conditional Accept audit
    └── referee_report_round3_api.md      # Round-3 Air-Pocket Index look-ahead & scale audit
```

---

## Full End-to-End Replication

All raw datasets are publicly accessible (Philadelphia Fed Livingston Survey, Robert Shiller `ie_data.xls`, Yahoo Finance, FRED, CFTC Socrata API `gpe5-46if`, and Dahlquist & Ibert Mendeley Data v2 `10.17632/xtx7tg6jpx.2`) and verified by SHA-256 hashes in [`data/raw/acquisition_manifest.json`](data/raw/acquisition_manifest.json).

```bash
pip install numpy pandas scipy statsmodels matplotlib seaborn openpyxl xlrd requests yfinance pyarrow beautifulsoup4

# 1. Acquire & clean all primary datasets
python3 code/01_acquire_data.py
python3 code/02_clean_livingston.py
python3 code/03_clean_shiller_market_cftc.py
python3 code/04_build_master_and_audit.py

# 2. Solve structural equilibrium & run full empirical + adversarial suite
python3 code/02_structural_model.py
python3 code/05_galton_and_career_concerns.py
python3 code/06_quantile_lp_and_tail_risk.py
python3 code/07_regime_models_and_nov2026_nowcast.py
python3 code/09_referee_adversarial_tests.py
python3 code/10_challenger_bull_model.py
python3 code/11_remediation_and_final_synthesis.py
python3 code/12_air_pocket_precursor_study.py
python3 code/13_build_live_dashboard.py

# 3. Compile camera-ready LaTeX manuscript
cd paper && pdflatex Valuation_Capitulation_2026.tex && bibtex Valuation_Capitulation_2026 && pdflatex Valuation_Capitulation_2026.tex && pdflatex Valuation_Capitulation_2026.tex
```

---

## Citation

```bibtex
@unpublished{ju2026valuation,
  author = {Ju, Justin},
  title  = {Valuation Capitulation: Forecast Revisions, Consensus Compression, and Equity Market Fragility},
  note   = {Working Paper, Imperial College London},
  year   = {2026},
  month  = {November},
  url    = {https://github.com/JustinJuYue/valuation-capitulation}
}
```

## License

Code and documentation are released under the MIT License. Original public datasets remain subject to the terms of their respective institutional providers (Federal Reserve Bank of Philadelphia, Robert Shiller, CFTC, FRED, and Dahlquist & Ibert CC BY 4.0 Mendeley archive).
