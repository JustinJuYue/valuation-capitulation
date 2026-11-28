# Empirical Data Audit & Archival Provenance Report

**Paper:** *Valuation Capitulation: Forecast Revisions, Consensus Compression, and Equity Market Fragility*  
**Audit Date:** November 28, 2026 (live market close through Friday, November 27, 2026)  
**Governance Standard:** Zero fabrication, zero silent imputation, strictly causal real-time alignment, deterministic reproduction via `code/01_acquire_data.py` through `code/04_build_master_and_audit.py`.

---

## 1. Reproducible Pipeline & Processed File Inventory

All raw source files were downloaded directly from primary public institutional endpoints into `data/raw/` and logged with exact URLs, HTTP statuses, byte sizes, and SHA-256 hashes in [`data/raw/acquisition_manifest.json`](file:///Users/JustinJu/Downloads/Market_behaviour_Essay/data/raw/acquisition_manifest.json).

| Script | Responsibility |
|---|---|
| [`code/01_acquire_data.py`](file:///Users/JustinJu/Downloads/Market_behaviour_Essay/code/01_acquire_data.py) | Downloads all raw files from Philadelphia Fed, `shillerdata.com`/Yale, Yahoo Finance, FRED, CFTC Socrata API, and Mendeley Data (Dahlquist & Ibert, 2026 JFE). |
| [`code/02_clean_livingston.py`](file:///Users/JustinJu/Downloads/Market_behaviour_Essay/code/02_clean_livingston.py) | Splices Livingston `SPI_Raw.xls` (1952–1990:H1) and `individualdata.xlsx` (`SPIF` 1990:H2–2026:H1 + `CPAT`, `RGDPX`, `GDPX`, `CPI`, `TBOND`, `TBILL`); computes Galtonian-adjusted `BC_EB`/`BC_IV`, `VCI`/`VCI_EB`/`VCI_IV`, and industry sub-panels. |
| [`code/03_clean_shiller_market_cftc.py`](file:///Users/JustinJu/Downloads/Market_behaviour_Essay/code/03_clean_shiller_market_cftc.py) | Selects most recent Shiller file, computes exact daily & monthly forward peak-to-trough drawdowns, merges daily/monthly market+FRED panels, cleans CFTC TFF positioning, and extracts Dahlquist & Ibert (2026) CMA/decomposition archives. |
| [`code/04_build_master_and_audit.py`](file:///Users/JustinJu/Downloads/Market_behaviour_Essay/code/04_build_master_and_audit.py) | Codifies verified Wall Street strategist panels from `paper/foundation_draft.md`, builds the zero-look-ahead `master_semiannual_panel.csv`, and generates `nov2026_realtime_snapshot.json`. |

### Processed Dataset Inventory (`data/processed/`)

| File | Rows × Cols | Coverage | Primary Source(s) |
|---|---|---|---|
| `livingston_individual_sp500.parquet` / `.csv` | 6,834 × 83 | 1952-06-01 to 2026-06-01 (149 waves) | Philadelphia Fed Livingston Survey (`SPI_Raw.xls` + `individualdata.xlsx`) |
| `livingston_wave_panel.csv` | 149 × 154 | 1952:H1 to 2026:H1 (semiannual) | Aggregated from `livingston_individual_sp500.parquet` |
| `shiller_monthly.csv` | 1,871 × 54 | 1871-01 to 2026-11 (monthly) | Robert Shiller live `ie_data.xls` (`shillerdata.com`) + daily `^GSPC` drawdowns |
| `market_daily.parquet` | 24,845 × 58 | 1927-12-30 to 2026-11-27 (trading days) | Yahoo Finance (15 tickers) + FRED (9 daily/weekly series) |
| `market_monthly.csv` | 1,871 × 134 | 1871-01 to 2026-11 (monthly) | Shiller + month-end `market_daily` + FRED long-history macro/rates/credit |
| `cftc_tff_sp500.csv` | 1,067 × 53 | 2006-06-13 to 2026-11-17 (weekly) | CFTC Socrata API (`gpe5-46if`, codes `13874A` & `13874+`) |
| `dahlquist_ibert_summary.csv` | 28 × 31 | 1997 to 2024 (annual) | Mendeley Data v2 (`10.17632/xtx7tg6jpx.2`, SHA-256 verified) |
| `dahlquist_ibert_decomp_panel.csv` | 170 × 9 | 2011-11 to 2024-09 (29 institutions) | Dahlquist & Ibert `data/raw/return_decomposition.dta` |
| `ws_strategist_cohorts.csv` | 7 × 23 | 2008 & 2019–2026 (7 cohorts) | Verified archival panel codified from `paper/foundation_draft.md` Table 1 |
| `ws_strategist_cases.csv` | 10 × 24 | 2019–2025 (10 named cases) | Verified archival panel codified from `paper/foundation_draft.md` Table 2 |
| `master_semiannual_panel.csv` | 149 × 251 | 1952:H1 to 2026:H1 (147 complete 12M fwd) | Merged Livingston + real-time Shiller/Market/FRED/CFTC + strictly forward outcomes |
| `nov2026_realtime_snapshot.json` | JSON | As of 2026-11-27 close | Live state across equities, vol, rates, credit, breadth, CAPE, CFTC, expectations |

---

## 2. Philadelphia Fed Livingston Survey Audit (1952:H1–2026:H1)

### 2.1 Splicing `SPI` (`SPI_Raw.xls`) and `SPIF` (`individualdata.xlsx`)
Per official Philadelphia Fed documentation (`livingston-documentation.pdf`, April 4, 2022, and `livingston-stock-price-forecasts.pdf`, December 21, 2004):
1. **June 1952 – December 1956 (10 waves):** `SPI_Raw.xls` (`SPI_365_420_IND_1935_39`), Standard & Poor's 365/420 Industrials (`1935-39=100`, base levels 198.4–397.7). Missing values encoded as `-999.0` were mapped to `NaN`.
2. **June 1957 – December 1989 (66 waves):** `SPI_Raw.xls` (`SPI_425_IND_1941_43`), Standard & Poor's 425 / S&P Industrials (`1941-43=10`, base levels 42.39–365.0).
3. **June 1990 (1 wave):** `SPI_Raw.xls` (`SPI_SP500_1990H1`), first wave referencing the **S&P 500 Composite** (`BP = 354.0`, May 17, 1990; `N_12m = 38`, `med_12m = 372.0`). In `individualdata.xlsx`, the `SPIF` sheet has `N_6m = N_12m = 0` for `1990-06-01` and begins reporting individual forecasts at `1990-12-01` (`N_12m = 39`). Thus `SPI_Raw.xls` (through `1990-06-01`, 77 waves) and `SPIF` (`1990-12-01` through `2026-06-01`, 72 waves) splice with **zero overlapping conflict** into **149 consecutive semiannual waves**.
4. **Base-Period Values (`sp_bp`):** `individualdata.xlsx` (`SPIF_BP`) supplies exact questionnaire base values for 141 of 149 waves; for post-2004 waves, exact reconciliation against `^GSPC` confirms `SPIF_BP` equals the exact last trading-day S&P 500 close of April (June survey) or October (December survey) to 4 decimals (e.g., `2026-06` `SPIF_BP = 7209.01` matches `2026-04-30` close `7209.01`). For the 8 pre-1990 waves where `SPIF_BP` is blank (`1966-06`, `1983-06`, `1983-12`, `1984-06`, `1984-12`, `1985-06`, `1985-12`, `1987-12`), base values (`92, 183, 186, 178, 183, 211, 221, 274`) were populated strictly from the official Philadelphia Fed PDF table (`livingston-stock-price-forecasts.pdf`) and explicitly tagged via `bp_source = "philfed_pdf_2004_table"`.

### 2.2 Structural Break & Keypunch Outlier Controls
- **Three cross-wave definition breaks** are explicitly flagged and excluded from cross-wave level revisions (`dln_T_*` or `dln_cpat_*` set to `NaN` on the transition wave):
  1. `1957-06-01` (`sp_level_break = 1`): Base-year rebase from `1935-39=100` (`394.2`) to `1941-43=10` (`50.17`).
  2. `1990-06-01` (`sp_level_break = 1`): Benchmark switch from S&P Industrials to S&P 500 Composite.
  3. `2006-06-01` (`cpat_level_break = 1`): Corporate Profits After Tax (`CPAT`) switched from *without* IVA/CCAdj to *with* IVA and CCAdj (per `livingston-documentation.pdf`, p. 6).
- **Exact keypunch outlier audit:** Screening all ~9,000 individual stock-index forecasts for `<= 0` or `>1.8×` / `<0.5×` same-wave median detected **exactly 2 indisputable keypunch errors**, both preserved in `*_raw` columns, flagged with `keypunch_outlier_flag = 1`, and nulled in cleaned columns:
  1. `2009-12-01`, `ID=513` (`Category=S`): `SPIF_6M = 10,800.0` (9.35× wave median `1,155.17`; same respondent entered `SPIF_ZM = 1,150.0` and `SPIF_12M = 1,225.0` — 10× trailing-zero error).
  2. `1969-06-01`, `ID=134` (`Category=I`): `spi12 = 225.0` (1.92× wave median `117.00`; 95th percentile of the 35-person wave is `130.9`; same respondent entered `spi6 = 119.0`, `1968-12 spi12 = 125.0`, `1969-12 spi12 = 118.0` — first-digit punch-card typo for `125.0`).

### 2.3 Industry Affiliation Codes, Matching, & Official Dispersion Verification
- **Industry Classification (`livingston-documentation.pdf`, p. 9):** Valid 12M forecast counts across 149 waves (`N = 4,451` total): Commercial Banking `B` (973), Academic Institution `A` (970), Nonfinancial Business `S` (842), **Investment Banking `I` (753)**, Consulting `C` (256), Other/Unknown `U` (244), Labor `L` (176), Government `G` (131), Federal Reserve `F` (47), Trade Group `T` (40), Insurance `R` (14), Legacy `O`/`M` (6). Caveat per Philadelphia Fed documentation: pre-June 1981 affiliation codes were held constant across a respondent's tenure; post-June 1981 codes track job switches; `C` and `T` were introduced in Dec 2009 with retroactive updates for 7 IDs.
- **Forecaster-Level Macro & Profit Matching:** Pre-1990 `SPI_Raw.xls` IDs (`econ`) match `individualdata.xlsx` IDs (`ID`) 1-to-1, yielding **2,604 forecaster-wave observations** with matched 12M Stock Index AND 12M Corporate Profits (`CPAT`) forecasts across **111 waves (1971:H1–2026:H1)** (`1,351` in 1971–1990:H1 + `1,253` in 1990:H2–2026:H1).
- **Independent Verification vs. Philadelphia Fed `Dispersion3.xlsx`:** Across all 72 post-1990 waves (`1990:H2–2026:H1`), our computed `D3_logIQR_12m = (ln P75 − ln P25) × 100` correlates at **`r = 0.9798`** (mean absolute difference `0.44 pp`, purely from NumPy linear vs. SAS `PCTLDEF=5` percentile interpolation on `N = 8–40`).
- **Galtonian Mean-Reversion Empirical Verification (1952–2026):**
  - Fixed-target-date revisions (`ln(T_6M(t) / T_12M(t-1))`, pooled persistence $\hat{\rho} = 0.2806$, `N = 3,369` matched pairs): `BC_ln_naive` mean = **`+12.01 pp`** (`145` waves), `BC_EB` mean = **`-0.34 pp`** (median `-0.05 pp`; causal expanding-window `BC_EB_rt` mean = `-0.38 pp`), `BC_IV` mean = **`+4.11 pp`**.
  - Constant-horizon revisions (`ln(T_12M(t) / T_12M(t-1))`, pooled persistence $\hat{\rho}_{12\text{M}} = 0.4543$, `N = 3,356`): `BC_ln_naive_12m` mean = **`+9.14 pp`**, `BC_EB_12m` mean = **`-0.22 pp`** (`BC_EB_12m_rt` = `+0.14 pp`), `BC_IV_12m` mean = **`+1.78 pp`**.
  - Valuation Capitulation Index (`104` waves, 1971:H2–2025:H2): `VCI` mean = `+8.44 pp` vs. `VCI_EB` = `-2.75 pp` and `VCI_IV` = `+1.48 pp` (constant-horizon `VCI_12m` = `+7.63 pp` vs. `VCI_EB_12m` = `-0.83 pp`, `VCI_IV_12m` = `+1.21 pp`).
  - **Sell-Side vs. Academic Divergence (149 waves):** Investment Banking (`I`) median 12M expected log return averages **`+6.48%/yr`** (Financial `I+B`: `+6.54%`) vs. Academic (`A`) **`+5.49%/yr`** — a persistent **`+98 bps/yr`** sell-side optimism premium (`IB_minus_ACAD_exp_ret_12m` median `+89 bps/yr`), with tighter median dispersion (`IQR/Med` median `6.98%` for `IB` vs. `7.69%` for `ACAD` and `8.44%` for `NON_IB`).

---

## 3. Robert Shiller Long-Term US Stock Market & CAPE Audit (1871–2026)

Three primary copies were downloaded and audited programmatically:
1. **`shillerdata.com` live link (`ie_data_shillerdata_live.xls`, SELECTED):** **1,871 months** (`1871-01` through **`2026-11`**).
2. Yale archive (`ie_data_yale.xls`): stale at `2023-09` (1,833 months).
3. Old `wsimg.com` static URL (`ie_data_wsimg_old.xls`): stale at `2024-09` (1,845 months).

### Shiller Caveats & Cross-Check vs. `foundation_draft.md`
- **Live Oct–Nov 2026 Caveats (explicitly noted in Shiller `Data` sheet row 1879):** `D` and `E` are blank (`NaN`) for `2026-10` and `2026-11` (last reported `E = 295.52`, `D = 81.99` in `2026-09`); Oct/Nov CPI are Shiller estimates (`338.78`, `339.41`); the `2026-11` price (`7619.38`) and GS10 (`4.88%`) reflect **November 12, 2026** closes (`CAPE = 39.37`, `TR_CAPE = 41.91`, `ECY = 1.13%`). Mark-to-market CAPE at the November 27 close (`7297.49`) is `37.71` (clearly tagged as `cape_2026_11_27_mtm_implied` in the JSON snapshot, separate from Shiller's published `39.37`).
- **Exact CAPE Reconciliation vs. `foundation_draft.md` Table 1:**
  - Exact 2-decimal matches: `2019-01 = 28.38`, `2020-01 = 30.99`, `2021-01 = 34.51`, `2022-01 = 36.94`, and `2024-01 = 32.05` (exact match to `32.045`).
  - Minor vintage/date differences transparently documented:
    - `2008 Pre-GFC`: Draft reports `27.21` (pre-revision Q4-2007/Oct-2007 cycle peak vintage; current revised Shiller `2007-10 = 27.32`, `2007-12 = 25.96`).
    - `2026 Target Breach`: Draft cites `40.74` (pre-Q3 earnings revision vintage); in the Nov 2026 Shiller release, `2025-12 = 39.59`, `2026-06 = 40.35`, **cycle peak `2026-08 = 41.09`**, `2026-10 = 40.12` (98.52nd percentile since 1881; `ECY = 0.80%`), and `2026-11 = 39.37` (98.34th percentile). Notably, Shiller trailing reported earnings `E` surged from `235.81` (`2025-12`) to `295.52` (`2026-09`, **+25.3% in 9 months**), independently corroborating the paper's 2026 earnings-buffer finding.

---

## 4. Daily Market, Volatility, Rates, Breadth & Credit Verification (through Nov 27, 2026)

All 15 Yahoo Finance tickers (`^GSPC` 24,845 days `1927-12-30` to `2026-11-27`, `^VIX`, `^TNX`, `^IRX`, `^FVX`, `^NDX`, `^RUT`, `^SKEW`, `^VVIX`, `^DSPX` `2024-05-22` to `2026-11-27`, `SPY`, `RSP`, `HYG`, `LQD`, `QQQ`) and 19 FRED series were acquired cleanly.

### Exact S&P 500 & Cross-Asset Milestone Audit

| Date | Event | `^GSPC` Close | `^VIX` | `^TNX` (10Y) | HY OAS (`BAMLH0A0HYM2`) | `RSP/SPY` | `NDX/SPX` | `^DSPX` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `2025-02-19` | Pre-Tariff Peak | **6,144.15** | 15.27 | 4.535% | 2.68% | 0.2955 | 3.6092 | 32.11 |
| `2025-04-08` | Tariff Trough (**−18.90%**) | **4,982.77** | 52.33 | 4.262% | 4.57% | 0.3056 | 3.4299 | 46.35 |
| `2025-12-31` | Year-End 2025 | **6,845.50** | 14.95 | 4.163% | 2.81% | 0.2798 | 3.6885 | 29.54 |
| `2026-10-06` | All-Time High | **7,818.93** | 15.01 | 5.269% | 3.03% | 0.2725 | 3.9934 | 35.09 |
| `2026-11-20` | Correction Trough (**−11.62%**) | **6,910.39** | 35.89 | 4.912% | 3.76% | 0.3007 | 3.6219 | 42.32 |
| `2026-11-27` | Post-Thanksgiving (**+5.60%**) | **7,297.49** | 23.81 | 4.936% | 3.77% | 0.2998 | 3.6624 | 41.35 |

All milestone closes match the expected target checks (`7818.93`, `6910.39`, `7297.49`) and draft drawdowns (`-18.90%`, `-11.62%`, `+5.60%`) to the exact penny/basis point. Notice the sharp concentration unwind during Oct 6–Nov 27, 2026: `RSP/SPY` rose **+10.02%** (`0.2725 → 0.2998`) while `NDX/SPX` fell **−8.29%** (`3.9934 → 3.6624`), and `^DSPX` climbed from `35.09` to `41.35`.

### FRED Coverage Gaps & Documented Long-History Substitutes
- **ICE BofA OAS Licensing Window:** FRED restricts public CSV downloads of `BAMLH0A0HYM2` (HY OAS) and `BAMLC0A0CM` (IG OAS) to a rolling 3-year window (`2023-11-28` to `2026-11-26`; 786/785 obs). No backfilling or synthetic splicing was performed. For long-horizon regressions (1952–2026), we downloaded and merged Moody's `BAA` and `AAA` yields (`1919-01` to `2026-10`), `BAA10Y` (`1986-01` to `2026-11-24`), `NFCI` (`1971-01` to `2026-11-20`), and `TB3MS` (`1934-01` to `2026-10`), providing **100% coverage (149/149 waves)** for `credit_spread_baa_aaa = BAA − AAA` and `term_spread_10y3m_long = GS10 − TB3MS`.
- **Holiday Alignment:** In `market_daily.parquet`, exact-date FRED joins are preserved in `*_exact` columns, and strictly backward-looking `merge_asof` joins (tolerance ≤ 5 calendar days for daily bond series across Thanksgiving/bond holidays, ≤ 7 days for Friday weekly `NFCI`) provide non-look-ahead daily alignment.

---

## 5. CFTC TFF Weekly Institutional Positioning (2006–Nov 2026)

- **Source:** CFTC Socrata API (`https://publicreporting.cftc.gov/resource/gpe5-46if.json`), complete pull through **Tuesday, November 17, 2026** (latest release prior to Nov 28, 2026).
- **Contracts:** Continuous primary series `E-MINI S&P 500` (`13874A`, `2006-06-13` to `2026-11-17`, **1,067 weeks**) aligned side-by-side with `S&P 500 Consolidated` (`13874+`, `2010-06-15` to `2026-11-17`, **858 weeks**). Overlap correlation of Asset Manager Net % OI between E-mini and Consolidated is **`r = 0.9895`**.
- **Late-2026 Positioning Unwind:** Asset Manager Net Long peaked at **47.22% of OI** on `2026-10-27` (`am_z156w = +0.61`, 68.6th 3Y percentile) and de-grossed by **−4.53 pp** over three weeks to **42.68% of OI** on `2026-11-17` (`am_z156w = -0.45`, 27.6th 3Y percentile, still 89.2nd expanding percentile since 2006), while Leveraged Money covered shorts from `-20.48%` to `-11.21%` of OI.

---

## 6. Dahlquist & Ibert (2026, JFE) Institutional Expectations Archive

- **Access & Integrity:** Publicly downloaded from Mendeley Data v2 (`10.17632/xtx7tg6jpx.2`, `Dahlquist_Ibert_replication_JFE-lkATwi.zip`, 39.6 MB); **SHA-256 checksum verified exact match (`True`)**.
- **Extracted Series:**
  - `CMAs_final.dta` (`617` obs, `606` valid US equity expected returns, `1997–2024`): Annualized nominal 10Y US equity expected returns (`US_Equity`, mean `4.90%`, SD `2.59%`), real returns (`US_Equity_r`), and log risk premia. **Caveat:** In `CMAs_final.dta`, calendar year `2024` contains only a single observation (`GMO`, `2024-01-31`, `US_Equity = -1.2%`); full annual cross-sections end in `2023` (`N = 67` obs).
  - `return_decomposition.dta` (`170` obs, `2011–2024`, `29` unique asset managers/consultants): Explicitly decomposes institutional equity return expectations into `RealEarningsGrowth`, `Income`, `Inflation`, and **`Repricing`** (expected annual P/E multiple change). Across `2019–2024`, **55%–90%** of reporting institutions expected negative annual P/E repricing (e.g., `2021`: mean `-1.76%/yr`, SD `1.19%`, `83.3%` negative; `2024`: `N = 10`, mean `-1.33%/yr`, SD `0.73%`, `90.0%` negative), providing direct institutional validation of our paper's valuation-disagreement channel.

---

## 7. Verified Wall Street Strategist Panel & Master Semiannual Panel

- **Wall Street Archival Panel (`ws_strategist_cohorts.csv`, `ws_strategist_cases.csv`):** Codified verbatim from `paper/foundation_draft.md` Tables 1–2 and explicitly labeled as archival panel data. All 10 named strategist case studies satisfy the exact logarithmic decomposition $\Delta \ln T = \Delta \ln \text{EPS} + \Delta \ln \text{P/E}$ to machine precision (`max residual = 2.22e-16`; max display rounding difference vs. Table 2 is `0.0004`).
- **Master Semiannual Modeling Panel (`master_semiannual_panel.csv`, 149 waves `1952:H1–2026:H1`):**
  - **Strict Zero-Look-Ahead Protocol:** All Livingston forecasts (released mid-June / mid-December), Shiller valuation ratios (both survey month `CAPE` and questionnaire-month `CAPE_prev_month`), causal expanding CAPE percentiles (`CAPE_pctl_exp`, `high_cape_p75_rt`), month-end market volatility/returns/spreads, 1-quarter publication-lagged NIPA profits (`CPATAX_yoy_log_rt`), and backward-asof CFTC positioning (`<= gspc_month_end_date`) are strictly known on or before the last trading day of June/December.
  - **Strictly Forward Outcomes:** Forward 6M/12M daily peak-to-trough drawdowns (`fwd_6m_maxdd_daily`, `fwd_12m_maxdd_daily`) and returns are computed strictly over `(t_end, t_end + h]` and left **`NaN`** whenever the horizon has not elapsed by `2026-11-27` (`148/149` complete 6M waves through `2025:H2`; `147/149` complete 12M waves through `2025:H1`). Across the 147 complete 12M forward waves, exact daily peak-to-trough crash incidence is **`DD_10pct = 58.5%` (86 waves)**, **`DD_15pct = 32.7%` (48 waves)**, and **`DD_20pct = 17.0%` (25 waves)**.
