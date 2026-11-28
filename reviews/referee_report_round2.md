# Referee Report — Round 2 Sign-Off Audit (Referee #2)

**Manuscript:** *Valuation Capitulation: Forecast Revisions, Consensus Compression, and Equity Market Fragility*  
**Target Outlet:** *Journal of Finance* / *Review of Financial Studies*  
**Audit Date:** November 28, 2026  
**Files Audited:** [`paper/theory_draft.tex`](file:///Users/JustinJu/Downloads/Market_behaviour_Essay/paper/theory_draft.tex), [`output/tables/structural_model_verification.json`](file:///Users/JustinJu/Downloads/Market_behaviour_Essay/output/tables/structural_model_verification.json), [`output/final_reconciled_metrics.json`](file:///Users/JustinJu/Downloads/Market_behaviour_Essay/output/final_reconciled_metrics.json), and updated LaTeX tables (`table3`, `table4`, `table4b`, `table5_earnings_cliff_and_event_study`, `table6_oos_horserace_and_portfolio`, `table7_nov2026_harmonized_verdict`, plus legacy `table1`–`table2`).

---

## Editorial Recommendation: **CONDITIONAL ACCEPT (Subject to 4 Surgical Camera-Ready Fixes)**

### Executive Sign-Off Assessment

The authors have executed an exemplary, genuinely top-journal Round-2 revision. Rather than burying inconvenient results or defending fragile specifications, both the theoretical and empirical teams confronted all eight Round-1 adversarial attacks head-on:

- **Theory (`paper/theory_draft.tex`):** Resolves the glaring Round-1 contradiction with Table 2 Panel B by introducing a clean **two-clientele buy-side equilibrium** ($\omega = 0.65$ benchmark-tracking allocators vs. $1-\omega = 0.35$ countercyclical Dahlquist–Ibert managers with Remark 2 finite shorting limits $s_{\max}$), **micro-founds** the Regime-III crash via a smooth VaR/redemption forced-deleveraging cascade $\Delta Q_{\mathrm{fire}}$, introduces convex Campbell–Shiller duration $\psi(z_t)$, recalibrates $\kappa = 1.35$ ($\Delta m^* = 14.4\%$, $\Delta m^{**} = 67.0\%$, making Regime 3 economically non-vacuous), adds **Corollary 1** proving exact heteroskedastic EB bias (`-0.668 pp` MC vs. `-0.694 pp` exact decomposition) and exact passive-replacement leakage (`+1.413 pp` for $m=1/16$ alongside Lee/LOCF bounds), and unifies Figure 1C onto a single real-time Shiller trailing 12M nominal log earnings series where Nov 27, 2026 sits consistently inside Regime II under *both* Shiller (`+22.8%`) and NIPA (`+16.8% > g^* = +9.4%`).
- **Empirics (`table3`–`table7` & `final_reconciled_metrics.json`):** Completely eliminates raw Wall Street `3.07%` plug-in into Livingston regressions (`table7`); replaces full-sample constants with strictly causal expanding `LTC_z_rt` (`N = 142`), Hodrick 1B OLS SEs, and Stambaugh/GARCH-$t(5)$ size diagnostics (`table4`); transparently discloses **every** Round-1 boundary condition—including `Rolling 30Y CAPE`, `H4` collapse, 1987 Black Monday leverage, null `LTC_IB`, null Bessel `SD(ln T)`, and the unreported 2-state Markov null—in `table4b`; pairs the surviving wave-level `IB` vs. `ACAD` Bessel `SD(ln T)` and equal-$N$ subsampling results on `z(CAPE)` directly beside the null discrete `HCR` gap and null Post-1981 individual TWFE in `table3`; adds the 145-year earnings-cliff and 98-year daily pullback-bounce structural validation (`table5`); and reports the full `M4a` (No `LTC`) vs. `M4b` (With `LTC`) and `M5` vs. `M6` OOS ablations and portfolio backtests honestly (`table6`).

**However, my independent numerical and mathematical verification caught FOUR concrete defects (one mathematical sign error in Proposition 4(i), one `pdflatex`-breaking escaping error + two typos in `table4b`, one column/clarity mismatch in `table5`, and stale vintage/copy-level items in `table2` & `table7`) that MUST be corrected before final camera-ready compilation.**

---

## Round-2 10-Point Verification Scorecard

| Round-1 Mandatory Fix | Status | Verification Summary |
|---|---|---|
| **Fix 1:** Eliminate raw WS `3.07%` plug-in in Nov 2026 verdict | **PASS** | `table7` reports Native Livingston (`2025:H2`, `2026:H1`, debiased `9.64%` $\to$ `MaR_05 = -15.9%` M6 / `-11.6%` EG-Buf) and Harmonized WS `z`-matched (`5.11%` $\to$ `-22.4%` M6 / `-20.3%` EG-Buf). |
| **Fix 2:** Fix `HighCAPE_p75`, report total HC slope & nulls | **PASS*** | Strictly causal `LTC_z_rt` yields `Total HC q05 = -12.58***` (`pN=0.008`, `pE=0.032` verified in JSON!); `table4` & `table4b` disclose all nulls/leverage. *\*Must fix LaTeX escaping & 2 typos in `table4b` (Item 2 below).* |
| **Fix 3:** Disclose `M4_NoLTC` ablation & honest OOS framing | **PASS** | `table6` transparently reports `M4a` (`+11.8%`) > `M4b` (`+8.4%`) on MDD `q05`, full `M6 vs M5` DM tests (`Crash20 p1s=0.036`; pinball `p1s=0.080–0.162`), and `M2` (`+143 bp`) vs `M6` (`+138 bp`). |
| **Fix 4:** Hodrick 1B OLS, `pN/pE`, Stambaugh MC, Markov | **PASS** | Zero inflated HAC stars remain in `table4`; Panel B reports Stambaugh MC (`HAC 10.7%–11.6%` vs `Hodrick 3.2%–3.6%`, `pN 4.29%`); Markov null disclosed in `table4b`. |
| **Fix 5:** Two-clientele buy-side, micro-founded crash, $\kappa$ | **FAIL (1 bug)** | Brilliant model upgrade, **EXCEPT** direct numerical evaluation of `code/02_structural_model.py` proves $\partial g^*/\partial \omega < 0$ at baseline $\omega = 0.65$, contradicting Proposition 4(i) Eq. (28)! *(Item 1 below — 2-min fix).* |
| **Fix 6:** Corollary 1 heteroskedasticity & attrition bounds | **PASS** | Exact proofs & 50k MC verification (`het EB = -0.668 pp`, `m=1` replacement leakage `+1.413 pp`, Lee LB `-0.279 pp`) match independent checks to 3 decimals. |
| **Fix 7:** Clean Table 3 (no regressor switch, honest Panel B) | **PASS** | `table3` reports `z(CAPE)`, `z(CAPE)+dN+Yr`, and null `HCR` (`p=0.158–0.238`) side-by-side for all 5 measures, plus honest Post-1981 TWFE nulls in Panel B. |
| **Fix 8:** Unify 2026 earnings metrics & Table 2 vintage | **MINOR** | Theory & Table 7 unified on audited Shiller + NIPA; `table2` still carries stale `40.74` CAPE and needs a footnote on missing 2023/2025 cohorts & JPMorgan replacement *(Item 4 below)*. |
| **Fix 9:** Reframe Nov 27 as post-shock state | **PASS** | `table7` explicitly flags the Nov 20 `VIX=35.89` / `-11.62%` shock, `HY OAS=3.77%`, and stale pre-Nov-20 WS targets; `table5` Panel B models the exact post-pullback bounce. |
| **Fix 10:** Zero full-sample scaling constants | **PASS** | `table4` uses strictly causal `LTC_z_rt`; `table6` uses strictly causal `s <= t-2` scalers. *(Ensure final `.tex` ignores legacy Round-1 `table5_oos_validation.tex` & `table6_nov2026_nowcast_and_analogs.tex`.)* |

---

## Four Mandatory Camera-Ready Fixes (Before Final `pdflatex` Compilation)

### Mandatory Fix 1 (MATHEMATICAL SIGN ERROR): Proposition 4(i) Claim $\partial g^*/\partial \omega > 0$ Is False at Baseline Calibration $\omega = 0.65$
In [`paper/theory_draft.tex`](file:///Users/JustinJu/Downloads/Market_behaviour_Essay/paper/theory_draft.tex) (Proposition 4(i), line 305, Eq. `\ref{eq:g_star_cs}`), the authors state unconditionally $\frac{\partial g^*}{\partial \omega} > 0$, while the proof (line 473) hedges *"whenever the overhang channel dominates."* Directly calling `air_pocket_and_crash_components(P.z1_bench, P, P.lambda_I, omega=om)` in [`code/02_structural_model.py`](file:///Users/JustinJu/Downloads/Market_behaviour_Essay/code/02_structural_model.py) reveals that $g^*(\omega)$ is **hump-shaped** and **strictly decreasing at the authors' own baseline calibration ($\omega = 0.65$)**:

- $\omega = 0.00 \implies \mathcal{A} = 0.00\%,\; S_{\mathrm{bear}}^{\mathrm{trk}} = 0.000,\; g^*_{95} = +6.43\%$
- $\omega = 0.35 \implies \mathcal{A} = +7.13\%,\; S_{\mathrm{bear}}^{\mathrm{trk}} = 0.000,\; g^*_{95} = +9.99\%$
- $\omega = 0.50 \implies \mathcal{A} = +8.91\%,\; S_{\mathrm{bear}}^{\mathrm{trk}} = 0.053,\; g^*_{95} = +10.15\%$ *(peak)*
- **$\omega = 0.65$ (Baseline) $\implies \mathcal{A} = +10.27\%,\; S_{\mathrm{bear}}^{\mathrm{trk}} = 0.160,\; g^*_{95} = +9.32\%$ ($\partial g^*/\partial \omega < 0$!)**
- $\omega = 0.80 \implies \mathcal{A} = +11.35\%,\; S_{\mathrm{bear}}^{\mathrm{trk}} = 0.287,\; g^*_{95} = +8.08\%$
- $\omega = 1.00 \implies \mathcal{A} = +12.48\%,\; S_{\mathrm{bear}}^{\mathrm{trk}} = 0.477,\; g^*_{95} = +5.99\%$ *(below $\omega=0$!)*

Why? Because $S_{\mathrm{bear}}^{\mathrm{trk}} = \omega \bar{x} F(\theta_{\mathrm{in}}^{\mathrm{trk}})$ strictly *increases* in $\omega$ (both $\omega$ and $\theta_{\mathrm{in}}^{\mathrm{trk}}$ rise with $\omega$), offsetting $\partial \mathcal{A}/\partial \omega > 0$ for $\omega > 0.50$.  
**Required Fix:** Amend Proposition 4(i) Eq. (28) to state the **exact conditional inequality**: $\frac{\partial g^*}{\partial \omega} > 0 \iff \frac{\partial \mathcal{A}}{\partial \omega} > \beta_L \frac{\partial S_{\mathrm{bear}}^{\mathrm{trk}}}{\partial \omega}$ (which holds unconditionally whenever $\theta_{\mathrm{in}}^{\mathrm{trk}} = \underline{\theta}$, i.e., $\omega \lesssim 0.45$, while $\partial \mathcal{A}/\partial \omega > 0$ holds unconditionally for all $\omega \in (0, 1]$ in Proposition 3(i)), OR remove $\partial g^*/\partial \omega > 0$ from Eq. (28) and discuss the overhang-vs-dry-powder tradeoff in a clean remark. **Do not publish an unconditionally false sign in a formal Proposition!**

### Mandatory Fix 2 (LATEX COMPILE CRASH & TYPOS): Fix [`table4b_robustness_audit.tex`](file:///Users/JustinJu/Downloads/Market_behaviour_Essay/output/tables/table4b_robustness_audit.tex)
1. **Unescaped underscores & Markdown backticks (will break `pdflatex`!):** Lines 10, 16, 17, 18, 19, and 25 contain raw markdown backticks and unescaped underscores outside math mode (`` `LTC_u x HC75` ``, `` `LTC_IB x HC75` ``, `` `SPI` ``, `` `LTC` ``, `` `H4` ``). Replace with proper LaTeX math mode (`$LTC_u \times \mathrm{HC}_{75}$`, `$LTC_{\mathrm{IB}} \times \mathrm{HC}_{75}$`) and `\texttt{...}`.
2. **Line 12 typo:** Column 6 reports MaxDD `p_N = 0.008`, yet Column 7 reads `Survives $p_N$ (0.042/0.017)`. Correct `0.017` to **`0.008`**.
3. **Lines 14 & 25 parameter-count error:** Both lines state `H4` has **`k = 21`** (`21-regressor saturation`), whereas `referee_stress_tests.json` verifies `H4` has **`k = 18`** (17 regressors + intercept; `N = 108`). Correct `21` to **`18`**.

### Mandatory Fix 3 (CLARITY & EX-POST CAVEATS): Polish [`table5_earnings_cliff_and_event_study.tex`](file:///Users/JustinJu/Downloads/Market_behaviour_Essay/output/tables/table5_earnings_cliff_and_event_study.tex)
1. **Column-header / note arithmetic clarity in Panel A:** Column 4 shows `Stays >= 10%` (`+13.4%`), Column 5 shows `Decels < 5%` (`-3.2%`), while Column 8 (`Cliff (pp)`) reports `-14.5***`, which is `Decels < 5%` minus **`Stays >= 5%`** (including the `5%–10%` bucket). Rename Column 8 header explicitly to **`Cliff (<5% vs >=5%)`** so no reader mistakes the arithmetic.
2. **Explicit ex-post conditioning & small-cluster caveats in manuscript text:** Clearly label BOTH Panel A (`Decels < 5%`) and Panel B (`Realized Fwd Real EG Holds vs Rolls Over`) as **ex-post structural mechanism tests of Proposition 4** (conditioning on realized future 12M earnings), NOT ex-ante trading rules. Also note explicitly that Panel A's `CAPE >= 30` row (`36` overlapping months) spans only **7 calendar years (`1929, 1999–2000, 2017–2018, 2021–2022` — ~4 distinct macro episodes)**, so 12-lag monthly HAC (`p = 0.0041`) should be interpreted cautiously alongside the broader `High CAPE >= 80th` row (`201` months, `p = 0.0002`).

### Mandatory Fix 4 (COPY-LEVEL CONSISTENCY FOR FINAL MANUSCRIPT WRITER)
1. **Sync `table2_ws_cohorts_and_buyside.tex`:** Update 2026 CAPE from legacy `40.74` to the audited Shiller vintage (`40.12` Oct / `41.09` Aug peak / `39.37` Nov 12, matching Tables 1 and 7), and add a crisp footnote acknowledging that archival Wall Street cohorts omit `2023`/`2025` and `2026` individual bank EPS (`eps_N = 0`), and that 2024's `BC_EB = +1.42 pp` aligns closely with Corollary 1(b)'s single-strategist replacement benchmark (`+1.41 pp`, JPMorgan turnover).
2. **Log vs. Simple Units Clarity:**
   - In Theory Table 1 Panel D (`paper/theory_draft.tex`, line 361), clarify that `Nov 27, 2026 Q05 = -88.0%` at $g = -5\%$ is a **continuous log return** (equivalent to **`-58.5%` simple drawdown**, matching 2008's `-56.8%`).
   - In `table7` Note (line 37), clarify that Shiller 12M real earnings growth is **`+19.0%` log (`+20.9%` simple)** to match `structural_model_verification.json` (`+22.8%` nominal log / `+19.0%` real log).
3. **Balanced Framing of Table 6 & Table 7 Layer C:**
   - In Section 5 (Table 6), state with *JF* discipline that while `M6 (Ensemble With LTC)` significantly improves severe left-tail density calibration (`Crash20` vs. `M5`, `p_1s = 0.036`), beats `CAPE-Only` (`p_1s = 0.038–0.046`), and reduces portfolio max drawdown (`-27.3%` vs. `-31.1%` for `M2` and `-33.6%` for `M5`), `M6 vs. M5` pinball gains are statistically modest (`p_1s = 0.080–0.162`), `M0 Historical` retains the highest full-distribution `LPDS` (`+0.530` vs. `+0.509`), and pure macro `M2` slightly edges `M6` on utility (`+143 bp` vs. `+138 bp`).
   - In Section 6 (Table 7 Layer C), explicitly explain why `M6 Ensemble` is nearly invariant across `+25%` to `-2%` earnings (`MaR_05`: `-22.2%` to `-22.9%`, with median ticking up `+12.0%` to `+12.5%`)—because `M6` excludes the `LTC x HC x EG` triple interaction—whereas the `EG-Buffer QLP` captures the full `-13.3%` to `-37.9%` earnings-stall cliff.
4. **Drop Legacy Superseded Tables:** Confirm the final compiled manuscript imports ONLY the Round-2 tables (`table1`, updated `table2`, `table3`, `table4`, cleaned `table4b`, `table5_earnings_cliff_and_event_study`, `table6_oos_horserace_and_portfolio`, `table7_nov2026_harmonized_verdict`) and excludes superseded Round-1 `table5_oos_validation.tex` and `table6_nov2026_nowcast_and_analogs.tex`.

---

**Sign-Off Verdict:** Once these four crisp fixes are applied (estimated effort: < 10 minutes), every equation, table, p-value, ablation, and real-time claim in this package satisfies *Journal of Finance* / *Review of Financial Studies* econometric and scientific-honesty standards. I recommend **Conditional Acceptance**.
