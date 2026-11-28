# Referee Report — Round 3 Surgical Audit (Air-Pocket Index Extension)

**Scope:** [`code/12_air_pocket_precursor_study.py`](file:///Users/JustinJu/Downloads/Market_behaviour_Essay/code/12_air_pocket_precursor_study.py), [`output/tables/air_pocket_results.json`](file:///Users/JustinJu/Downloads/Market_behaviour_Essay/output/tables/air_pocket_results.json), and [`output/tables/table8_air_pocket_precursor.tex`](file:///Users/JustinJu/Downloads/Market_behaviour_Essay/output/tables/table8_air_pocket_precursor.tex)  
**Audit Date:** November 28, 2026  
**Recommendation:** **CONDITIONAL APPROVE FOR INTEGRATION (2 Tiny Code Fixes + 4 Prose Guardrails)**

---

## 1. Look-Ahead Bias & Technical Code Audit

**Overall causal architecture: CLEAN.** Every component of $API_t$ and $DPR_t = 100 - API_t$ uses strictly causal $\le t$ histories, uniform-frequency reference ranking (daily MTM CAPE & `-ECY` ranked against Shiller `1881..m(t)-1` with `eff_date = MonthEnd(0)` and `2026-11-12` for Nov 2026), weekly CFTC lagged `+3` calendar days (`Tuesday` report $\to$ `Friday` release; Nov 17 `42.68%` available Nov 20+), Livingston lagged to mid-month (`+14d`) on the daily panel, and zero fitted weights.

**However, I caught TWO concrete technical bugs and ONE minor nuance in `code/12_air_pocket_precursor_study.py`:**

1. **Hodrick 1B Truncation Bug (`hodrick_1b_monthly_exact`, lines 318–355 & 708 — MUST FIX):**
   Because `r_1m` is sliced to `sub` (`... to 2025-10`) *before* entering `hodrick_1b_monthly_exact`, the internal 12-month forward sum (`range(T - 12)`) **silently drops the final 12 months (`2024-11` to `2025-10`)** and computes `p_hod` from the truncated difference, while discarding that difference (`_`) and reporting the full-sample `diff_pp` alongside it! Thus `2 * norm.sf(|diff / se|)` does **not** match the reported `p`:
   - **Panel A1 (Full 70Y):** `diff = -10.90 pp`, `SE = 4.13 pp` $\implies$ exact `p = 0.0082` (still `***` `< 0.01`, NOT `0.0045` in Table 8 line 19!).
   - **Panel A2 (CFTC Era):** `diff = -9.58 pp`, `SE = 8.52 pp` $\implies$ exact `p = 0.2606` (NOT `0.1227` in Table 8 line 26!).
   - **Modern 36Y Uncond:** `diff = -1.56 pp`, `SE = 4.72 pp` $\implies$ exact `p = 0.7415` (NOT `0.5858`).  
   *Fix (2 lines):* Pass the full unsliced `mm["ret_1m_log_tr_nom"]` (extending through `2026-10`) into `hodrick_1b_monthly_exact` (or compute `p_hod = 2 * sf(|spread / se_hod|)` on the identical `N`-month window) and update the two `p`-values in Table 8 (`0.004 -> 0.008`, `0.123 -> 0.261`).

2. **Minor Scale Mismatch in `ws_harm_p_ltc = 91.3%` (lines 432–434 — EASY FIX):**
   `ws_harm_lts = 5.11%` (within-WS $z$-matched to *raw* Livingston mean/SD) is ranked against small-$N$-debiased `lv["LTC_adj"]` (inflated by $c_\infty/c_N$), pushing `ws_harm_p_ltc` up by **+3.3–4.0 pts**: apples-to-apples against raw `LTS_12m` gives **`88.0%`** (or scaling `5.11%` by $c_\infty/c_{30} = 1.071$ to `5.47%` against `LTS_adj` gives **`87.3%`**). That shifts Harmonized Nov 27 `API_Pre` by only ~`-0.6` pts (`76.6 -> 76.0`), but fixing it ensures 100% scale consistency.

3. **Minor Reporting-Lag & Hardcoded Text Hygiene (Non-`API` diagnostics):**
   - Historical Shiller `trailing_12m_nom_e_growth` in Panel B (`g_t - g*_t`) reflects interpolated quarterly GAAP earnings filed with a ~1–2 month reporting lag (zero impact on $API_t$ or Panel A; note briefly as a caveat).
   - In `air_pocket_results.json` text strings (do **not** copy into manuscript prose!): (a) `false_alarm_audit` line 818 claims 1997–1999 *"kept Safety Margin positive until 1999-2000"*, directly contradicting the JSON's own `mean_safety_margin_shiller_pp = -6.20 pp` (NEGATIVE!); (b) line 1066 labels SKEW `"+7.1 pts into bounce"` — clarify that `+7.06 pts` is **Nov 20 $\to$ Nov 27** (`138.84 -> 145.90`), whereas **Oct 6 $\to$ Nov 27** is `+4.69 pts` (`141.21 -> 145.90`).

---

## 2. `table8_air_pocket_precursor.tex` Compilation & Accuracy Check

- **`pdflatex` Compilation:** **PASSED CLEANLY (exit code `0`)** — zero unescaped `_`, `%`, `#`, backticks, or syntax errors.
- **Numerical Reconciliation vs. `air_pocket_results.json`:** **100% exact match** across every Panel A & Panel B cell (subject solely to correcting the two Hodrick $p$-values `0.004 -> 0.008` and `0.123 -> 0.261` from Bug #1 above). Minor polish: in Panel A3, `0.62 / 0.64` in the last column reports `API_Pre / API_Live` AUCs rather than `API / CAPE` — fine since explained in Notes, just ensure prose never misreads `0.64` as CAPE AUC (`0.760`).

---

## 3. Mandatory Manuscript Prose Guardrails (Prevent Overclaiming)

1. **CFTC-Era `AUC = 0.746` Effective Cluster Count Caveat:** Explicitly state that Panel A2's `41` `DD >= 20%` event-months across `2007-06`–`2025-10` (`N = 221`) arise from **only 3 distinct bear-market episodes** (`2007–2009` GFC: 19 mos; `2019–2020` COVID: 12 mos; `2021–2022` rate bear: 10 mos), that the `+0.189` AUC gain over CAPE (`0.557`) is statistically noisy (`p_1s = 0.122`; vs. VIX `0.641`, `p_1s = 0.277`), and that CFTC bull-state `AUC(DD20)` is `0.700` (`p_1s = 0.089`). Frame `0.746` as encouraging modern-era out-of-sample discrimination from 3 bear cycles, not statistically decisive superiority.
2. **Pre-CFTC `1990–2025` Benchmark & `1997–1999` False Alarms:** Keep Table 8's exemplary honesty front-and-center in prose: across `1990–2025` (pre-CFTC dominant), CAPE-only AUC (`0.760` bull-state / `0.697` uncond) beats `API_PreShock` (`0.617` / `0.530`), and `API_Pre >= 80` fired across 60% of `1997-01`–`1999-06` (`+20.3%` avg 12M return, with **negative** `-6.2 pp` mean Shiller safety margin!) — proving $API_t$ gauges conditional crash asymmetry, **never** short-entry timing.
3. **`P2` Window-Horizon Sensitivity of the `40.9%` Purged / `59.1%` Unpurged Estimate:** Because `P2_Crowding` mixes an **expanding 20-year** CFTC percentile (`95.8% -> 89.2%`) with **3-year rolling** `NDX/SPX` and `-RSP/SPY` percentiles, switching CFTC to the **consistent 3-year rolling window** (`71.2% -> 27.6%`) shifts Oct 6 $\to$ Nov 27 Harmonized `API_Pre` from `90.9 -> 66.3`, raising the excess overhang purged from **`40.9%` to `60.1%`** (leaving `39.9%` unpurged; Native Livingston is `49.3%` purged). Report the honest **`41%–60%` purged range** (and reiterate that P1's Wall Street `LTS = 5.11%` reflects pre-Nov-20 targets).
4. **Non-Monotonicity of Leg-1 Purge % (Figure 7C):** Acknowledge transparently that `2022-03` purged **`73.2%`** of excess overhang (`79.3 -> 57.9`) yet still experienced a `-24.5%` secondary bear leg, whereas `2018-12` (`17.2%`) and `2025-04` (`26.0%`) formed V-bottoms—confirming that positioning reset alone does not distinguish washouts from multi-leg traps without the **forward earnings buffer ($g_2$ vs. $g^*$)**!
