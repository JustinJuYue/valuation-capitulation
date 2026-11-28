#!/usr/bin/env python3
"""
04_build_master_and_audit.py
============================
Builds:
  1. data/processed/ws_strategist_cohorts.csv (archival Wall Street cohort table from paper/foundation_draft.md)
  2. data/processed/ws_strategist_cases.csv (named strategist decompositions from paper/foundation_draft.md)
  3. data/processed/master_semiannual_panel.csv (149 Livingston semiannual waves 1952:H1-2026:H1 aligned with
     strictly real-time market/valuation/macro/positioning controls & strictly forward returns/drawdowns)
  4. data/processed/nov2026_realtime_snapshot.json (complete live empirical state snapshot as of Nov 27, 2026)

Zero fabrication. Zero silent imputation. Strict real-time causal alignment.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"


def build_ws_strategist_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=== 1. Codifying Verified Wall Street Strategist Archival Panel (from foundation_draft.md) ===")
    cohorts = pd.DataFrame([
        {
            "cohort_id": "2008_pre_gfc",
            "cohort_label": "2008 Pre-GFC (Dec 2007 Barron's)",
            "year": 2008,
            "window": "Dec 2007 (cross-sec)",
            "matched_N": 12,
            "eps_N": np.nan,
            "suspended_N": 0,
            "is_cross_sec_only": 1,
            "med_target_T0": 1650.0,
            "med_target_T1": 1650.0,
            "iqr_over_med_T0": 0.0318,
            "iqr_over_med_T1": 0.0318,
            "lts_T0": 0.0667,
            "lts_T1": 0.0667,
            "mean_dln_eps": np.nan,
            "mean_dln_pe": np.nan,
            "naive_bc_ln": np.nan,
            "eb_bc": np.nan,
            "initial_cape": 27.21,
            "subsequent_cy_ret": -0.3849,
            "subsequent_max_dd": -0.5678,
            "notes": "Range 1525-1750; CY2008 close 903.25; -56.78% Oct 2007-Mar 2009",
            "source_provenance": "paper/foundation_draft.md Table 1 (archival panel)",
        },
        {
            "cohort_id": "2019_rate_cut",
            "cohort_label": "2019 Rate-Cut Rally (Jan to Nov)",
            "year": 2019,
            "window": "Jan 2019 to Nov 2019",
            "matched_N": 16,
            "eps_N": 16,
            "suspended_N": 0,
            "is_cross_sec_only": 0,
            "med_target_T0": 2950.0,
            "med_target_T1": 3000.0,
            "iqr_over_med_T0": 0.0339,
            "iqr_over_med_T1": 0.0254,
            "lts_T0": 0.0508,
            "lts_T1": 0.0500,
            "mean_dln_eps": -0.0367,
            "mean_dln_pe": 0.0461,
            "naive_bc_ln": 0.0312,
            "eb_bc": 0.0144,
            "initial_cape": 28.38,
            "subsequent_cy_ret": 0.2888,
            "subsequent_max_dd": np.nan,
            "notes": "CY2019 close 3230.78; exogenous COVID shock Q1 2020",
            "source_provenance": "paper/foundation_draft.md Table 1 (archival panel)",
        },
        {
            "cohort_id": "2020_pandemic",
            "cohort_label": "2020 Pandemic Shock (Jan to Oct)",
            "year": 2020,
            "window": "Jan 2020 to Oct 2020",
            "matched_N": 13,
            "eps_N": 13,
            "suspended_N": 3,
            "is_cross_sec_only": 0,
            "med_target_T0": 3388.0,
            "med_target_T1": 3350.0,
            "iqr_over_med_T0": 0.0413,
            "iqr_over_med_T1": 0.0985,
            "lts_T0": 0.0406,
            "lts_T1": 0.0687,
            "mean_dln_eps": -0.2920,
            "mean_dln_pe": 0.3030,
            "naive_bc_ln": 0.0704,
            "eb_bc": 0.0545,
            "initial_cape": 30.99,
            "subsequent_cy_ret": 0.1626,
            "subsequent_max_dd": np.nan,
            "notes": "3 suspended targets; CY2020 close 3756.07; LOCF IQR/Med = 7.96%",
            "source_provenance": "paper/foundation_draft.md Table 1 (archival panel)",
        },
        {
            "cohort_id": "2021_earnings_boom",
            "cohort_label": "2021 Earnings Boom (Jan to Nov)",
            "year": 2021,
            "window": "Jan 2021 to Nov 2021",
            "matched_N": 14,
            "eps_N": 14,
            "suspended_N": 0,
            "is_cross_sec_only": 0,
            "med_target_T0": 4025.0,
            "med_target_T1": 4600.0,
            "iqr_over_med_T0": 0.0652,
            "iqr_over_med_T1": 0.1130,
            "lts_T0": 0.0484,
            "lts_T1": 0.1304,
            "mean_dln_eps": 0.1417,
            "mean_dln_pe": -0.0553,
            "naive_bc_ln": -0.0061,
            "eb_bc": -0.0310,
            "initial_cape": 34.51,
            "subsequent_cy_ret": 0.2689,
            "subsequent_max_dd": np.nan,
            "notes": "CY2021 close 4766.18; benign earnings-driven rally, no capitulation (p=0.0029 multiple compression)",
            "source_provenance": "paper/foundation_draft.md Table 1 (archival panel)",
        },
        {
            "cohort_id": "2022_rate_hike_bear",
            "cohort_label": "2022 Rate-Hike Bear (Jan to Aug)",
            "year": 2022,
            "window": "Jan 2022 to Aug 2022",
            "matched_N": 15,
            "eps_N": 15,
            "suspended_N": 0,
            "is_cross_sec_only": 0,
            "med_target_T0": 5050.0,
            "med_target_T1": 4300.0,
            "iqr_over_med_T0": 0.0644,
            "iqr_over_med_T1": 0.1192,
            "lts_T0": 0.0772,
            "lts_T1": 0.0698,
            "mean_dln_eps": -0.0016,
            "mean_dln_pe": -0.1328,
            "naive_bc_ln": 0.0384,
            "eb_bc": 0.0099,
            "initial_cape": 36.94,
            "subsequent_cy_ret": -0.1944,
            "subsequent_max_dd": -0.2543,
            "notes": "CY2022 close 3839.50; -25.43% peak-to-trough",
            "source_provenance": "paper/foundation_draft.md Table 1 (archival panel)",
        },
        {
            "cohort_id": "2024_bear_capitulation",
            "cohort_label": "2024 Bear Capitulation (Nov 23 to Jul 24)",
            "year": 2024,
            "window": "Nov 2023 to Jul 2024",
            "matched_N": 13,
            "eps_N": 9,
            "suspended_N": 0,
            "is_cross_sec_only": 0,
            "med_target_T0": 4900.0,
            "med_target_T1": 5600.0,
            "iqr_over_med_T0": 0.0969,
            "iqr_over_med_T1": 0.0580,
            "lts_T0": 0.0776,
            "lts_T1": 0.0500,
            "mean_dln_eps": 0.0333,
            "mean_dln_pe": 0.0762,
            "naive_bc_ln": 0.0480,
            "eb_bc": 0.0142,
            "initial_cape": 32.05,
            "subsequent_cy_ret": 0.2331,
            "subsequent_max_dd": -0.1890,
            "notes": "CY2024 +23.31%; Dec 2024 11-bank IQR/Med=2.77%, then -18.90% Feb 19-Apr 8, 2025 tariff drawdown",
            "source_provenance": "paper/foundation_draft.md Table 1 (archival panel)",
        },
        {
            "cohort_id": "2026_target_breach",
            "cohort_label": "2026 Target Breach (Dec 25 to Jun-Nov 26)",
            "year": 2026,
            "window": "Dec 2025 to Jun-Nov 2026",
            "matched_N": 9,
            "eps_N": 0,
            "suspended_N": 0,
            "is_cross_sec_only": 0,
            "med_target_T0": 7500.0,
            "med_target_T1": 7975.0,
            "iqr_over_med_T0": 0.0533,
            "iqr_over_med_T1": 0.0251,
            "lts_T0": 0.0480,
            "lts_T1": 0.0307,
            "mean_dln_eps": np.nan,  # 12M forward aggregate EPS growth +33.6% noted separately; matched strategist EPS N=0
            "mean_dln_pe": np.nan,   # Forward P/E compressed 22.0 -> 17.7 noted separately
            "naive_bc_ln": 0.0217,
            "eb_bc": 0.0054,
            "initial_cape": 40.74,
            "subsequent_cy_ret": np.nan,
            "subsequent_max_dd": -0.1162,
            "notes": "9 strict matched; aggregate 12M fwd EPS +33.6%, fwd P/E 22.0->17.7; -11.62% Oct 6-Nov 20, 2026 (all targets breached); +5.60% rebound Nov 27",
            "source_provenance": "paper/foundation_draft.md Table 1 (archival panel)",
        },
    ])

    cases = pd.DataFrame([
        {"episode": "2019 Multiple Rally", "window": "Jan to Nov 2019", "year": 2019, "institution": "Barclays", "strategist": "", "T0": 2750.0, "T1": 3000.0, "EPS0": 171.0, "EPS1": 162.0, "PE0_reported": 16.08, "PE1_reported": 18.52, "dln_T_reported": 0.0870, "dln_EPS_reported": -0.0541, "dln_PE_reported": 0.1413, "pe_share_reported_pct": 162.1, "eps_footnote": ""},
        {"episode": "2021 Earnings Boom", "window": "Jan to Nov 2021", "year": 2021, "institution": "Bank of America", "strategist": "", "T0": 3800.0, "T1": 4250.0, "EPS0": 165.0, "EPS1": 204.0, "PE0_reported": 23.03, "PE1_reported": 20.83, "dln_T_reported": 0.1119, "dln_EPS_reported": 0.2122, "dln_PE_reported": -0.1004, "pe_share_reported_pct": -89.6, "eps_footnote": ""},
        {"episode": "2021 Earnings Boom", "window": "Jan to Nov 2021", "year": 2021, "institution": "Morgan Stanley", "strategist": "Wilson", "T0": 3900.0, "T1": 4000.0, "EPS0": 175.0, "EPS1": 205.0, "PE0_reported": 22.29, "PE1_reported": 19.51, "dln_T_reported": 0.0253, "dln_EPS_reported": 0.1582, "dln_PE_reported": -0.1332, "pe_share_reported_pct": -525.0, "eps_footnote": ""},
        {"episode": "2021 Earnings Boom", "window": "Jan to Nov 2021", "year": 2021, "institution": "Goldman Sachs", "strategist": "Kostin", "T0": 4300.0, "T1": 4700.0, "EPS0": 175.0, "EPS1": 207.0, "PE0_reported": 24.57, "PE1_reported": 22.71, "dln_T_reported": 0.0889, "dln_EPS_reported": 0.1679, "dln_PE_reported": -0.0787, "pe_share_reported_pct": -88.8, "eps_footnote": ""},
        {"episode": "2022 Rate-Hike Bear", "window": "Jan to Nov 2022", "year": 2022, "institution": "Goldman Sachs", "strategist": "Kostin", "T0": 5100.0, "T1": 3600.0, "EPS0": 226.0, "EPS1": 226.0, "PE0_reported": 22.57, "PE1_reported": 15.93, "dln_T_reported": -0.3483, "dln_EPS_reported": 0.0000, "dln_PE_reported": -0.3484, "pe_share_reported_pct": 100.0, "eps_footnote": ""},
        {"episode": "2024 Bear Capitulation", "window": "Nov 23 to May 24", "year": 2024, "institution": "Morgan Stanley", "strategist": "Wilson", "T0": 4500.0, "T1": 5400.0, "EPS0": 229.0, "EPS1": 242.0, "PE0_reported": 19.65, "PE1_reported": 22.31, "dln_T_reported": 0.1823, "dln_EPS_reported": 0.0552, "dln_PE_reported": 0.1270, "pe_share_reported_pct": 69.7, "eps_footnote": "242.0* (12M forward horizon roll in May 2024 note)"},
        {"episode": "2024 Multiple Chasing", "window": "Nov 23 to Jun 24", "year": 2024, "institution": "Goldman Sachs", "strategist": "Kostin", "T0": 4700.0, "T1": 5600.0, "EPS0": 237.0, "EPS1": 241.0, "PE0_reported": 19.83, "PE1_reported": 23.24, "dln_T_reported": 0.1752, "dln_EPS_reported": 0.0167, "dln_PE_reported": 0.1587, "pe_share_reported_pct": 90.4, "eps_footnote": ""},
        {"episode": "2024 Multiple Chasing", "window": "Nov 23 to Jul 24", "year": 2024, "institution": "UBS", "strategist": "Golub et al.", "T0": 4600.0, "T1": 5600.0, "EPS0": 228.0, "EPS1": 245.0, "PE0_reported": 20.18, "PE1_reported": 22.86, "dln_T_reported": 0.1967, "dln_EPS_reported": 0.0719, "dln_PE_reported": 0.1248, "pe_share_reported_pct": 63.4, "eps_footnote": ""},
        {"episode": "2024 Multiple Chasing", "window": "Nov 23 to May 24", "year": 2024, "institution": "Deutsche Bank", "strategist": "Chadha", "T0": 5100.0, "T1": 5500.0, "EPS0": 250.0, "EPS1": 258.0, "PE0_reported": 20.40, "PE1_reported": 21.32, "dln_T_reported": 0.0755, "dln_EPS_reported": 0.0315, "dln_PE_reported": 0.0440, "pe_share_reported_pct": 58.3, "eps_footnote": ""},
        {"episode": "2024-2025 Last Bear Exit", "window": "Nov 23 to Nov 24", "year": 2024, "institution": "JPMorgan", "strategist": "Kolanovic to Lakos-Bujas", "T0": 4200.0, "T1": 6500.0, "EPS0": 225.0, "EPS1": 270.0, "PE0_reported": 18.67, "PE1_reported": 24.07, "dln_T_reported": 0.4367, "dln_EPS_reported": 0.1823, "dln_PE_reported": 0.2540, "pe_share_reported_pct": 58.3, "eps_footnote": ""},
    ])
    # Exact algebraic decomposition verification
    cases["PE0_exact"] = cases["T0"] / cases["EPS0"]
    cases["PE1_exact"] = cases["T1"] / cases["EPS1"]
    cases["dln_T_exact"] = np.log(cases["T1"] / cases["T0"])
    cases["dln_EPS_exact"] = np.log(cases["EPS1"] / cases["EPS0"])
    cases["dln_PE_exact"] = np.log(cases["PE1_exact"] / cases["PE0_exact"])
    cases["pe_share_exact_pct"] = cases["dln_PE_exact"] / cases["dln_T_exact"] * 100.0
    cases["identity_residual"] = (cases["dln_T_exact"] - (cases["dln_EPS_exact"] + cases["dln_PE_exact"])).abs()
    cases["source_provenance"] = "paper/foundation_draft.md Table 2 (archival panel)"

    max_diff_t = (cases["dln_T_exact"] - cases["dln_T_reported"]).abs().max()
    max_diff_pe = (cases["dln_PE_exact"] - cases["dln_PE_reported"]).abs().max()
    print(f"  Case-study exact log-identity max residual: {cases['identity_residual'].max():.2e}")
    print(f"  Max rounding diff vs draft Table 2: dln_T={max_diff_t:.5f}, dln_PE={max_diff_pe:.5f}")

    cohorts.to_csv(PROC / "ws_strategist_cohorts.csv", index=False)
    cases.to_csv(PROC / "ws_strategist_cases.csv", index=False)
    print(f"  Saved ws_strategist_cohorts.csv ({cohorts.shape}) and ws_strategist_cases.csv ({cases.shape})")
    return cohorts, cases


def build_master_semiannual_panel() -> pd.DataFrame:
    print("\n=== 2. Building Master Semiannual Modeling Panel (1952:H1 - 2026:H1, Zero Look-Ahead) ===")
    liv = pd.read_csv(PROC / "livingston_wave_panel.csv", parse_dates=["survey_date"])
    mkt_m = pd.read_csv(PROC / "market_monthly.csv", parse_dates=["date"])
    cftc = pd.read_csv(PROC / "cftc_tff_sp500.csv", parse_dates=["report_date"]).sort_values("report_date")

    # Compute strictly causal expanding CAPE percentiles & 1-month lagged CAPE (questionnaire-month CAPE)
    mkt_m = mkt_m.sort_values("date").reset_index(drop=True)
    mkt_m["CAPE_prev_month"] = mkt_m["CAPE"].shift(1)
    mkt_m["ECY_prev_month"] = mkt_m["ECY"].shift(1)
    mkt_m["CAPE_pctl_exp"] = mkt_m["CAPE"].expanding(min_periods=120).apply(
        lambda x: float(np.mean(x <= x.iloc[-1]) * 100.0) if pd.notna(x.iloc[-1]) else np.nan, raw=False
    )
    mkt_m["CAPE_p75_exp"] = mkt_m["CAPE"].expanding(min_periods=120).quantile(0.75)
    mkt_m["CAPE_p80_exp"] = mkt_m["CAPE"].expanding(min_periods=120).quantile(0.80)
    mkt_m["high_cape_p75_rt"] = np.where(mkt_m["CAPE"].notna(), (mkt_m["CAPE"] >= mkt_m["CAPE_p75_exp"]).astype(float), np.nan)
    mkt_m["high_cape_gt25"] = np.where(mkt_m["CAPE"].notna(), (mkt_m["CAPE"] >= 25.0).astype(float), np.nan)
    mkt_m["high_cape_gt30"] = np.where(mkt_m["CAPE"].notna(), (mkt_m["CAPE"] >= 30.0).astype(float), np.nan)

    # Select clean market/valuation/macro/outcome columns from market_monthly.csv
    mkt_keep = [
        "date", "gspc_month_end_date", "gspc_month_end_close",
        "P", "D", "E", "CPI", "GS10", "CAPE", "CAPE_prev_month", "TR_CAPE", "ECY", "ECY_prev_month",
        "CAPE_pctl_exp", "CAPE_p75_exp", "high_cape_p75_rt", "high_cape_gt25", "high_cape_gt30",
        "dividend_yield", "earnings_yield_12m",
        "trailing_12m_nom_e_growth", "trailing_12m_real_e_growth",
        "trailing_12m_price_ret", "trailing_12m_nom_tr", "trailing_12m_real_tr", "trailing_12m_infl",
        "sp500_log_ret_126d", "sp500_log_ret_252d",
        "sp500_rvol_21d", "sp500_rvol_63d", "sp500_rvol_126d", "sp500_rvol_month",
        "sp500_dd_ath", "sp500_dd_252d",
        "vix", "vix_month_mean", "vvix", "skew", "dspx", "vrp_21d_vol_pts",
        "rsp_spy_ratio", "rsp_spy_12m_log_chg", "ndx_spx_ratio", "ndx_spx_12m_log_chg", "rut_spx_ratio", "hyg_lqd_ratio",
        "TB3MS", "term_spread_10y3m_long", "T10Y2Y", "T10Y3M", "DGS10", "DGS2",
        "BAA", "AAA", "credit_spread_baa_aaa", "credit_spread_baa_gs10", "BAA10Y",
        "BAMLH0A0HYM2", "BAMLC0A0CM", "NFCI", "USREC",
        "CP_yoy_log_rt", "CPATAX_yoy_log_rt", "GDPC1_yoy_log_rt",
        # Strictly forward outcomes
        "fwd_6m_log_tr_nom", "fwd_12m_log_tr_nom", "fwd_24m_log_tr_nom", "fwd_36m_log_tr_nom",
        "fwd_6m_log_tr_real", "fwd_12m_log_tr_real",
        "fwd_6m_log_price_ret", "fwd_12m_log_price_ret",
        "fwd_6m_log_price_ret_daily", "fwd_12m_log_price_ret_daily",
        "fwd_6m_rvol_daily", "fwd_12m_rvol_daily",
        "fwd_6m_maxdd_daily", "fwd_12m_maxdd_daily",
        "fwd_6m_dd_from_start_daily", "fwd_12m_dd_from_start_daily",
        "fwd_6m_maxdd_monthly", "fwd_12m_maxdd_monthly",
    ]
    mkt_keep = [c for c in mkt_keep if c in mkt_m.columns]
    master = liv.merge(mkt_m[mkt_keep], left_on="survey_date", right_on="date", how="left").drop(columns=["date"])

    # Attach CFTC TFF positioning strictly causally: latest CFTC Tuesday report_date <= gspc_month_end_date (max 14D prior)
    master["gspc_month_end_date"] = pd.to_datetime(master["gspc_month_end_date"])
    cftc_cols = [
        "report_date", "am_net_pct_oi", "am_z156w", "am_z260w", "am_pctl_156w", "am_pctl_exp",
        "lev_net_pct_oi", "lev_z156w", "dealer_net_pct_oi", "cons_am_net_pct_oi",
    ]
    cftc_sub = cftc[cftc_cols].rename(columns={c: f"cftc_{c}" for c in cftc_cols if c != "report_date"})
    master = master.sort_values("gspc_month_end_date").reset_index(drop=True)
    master = pd.merge_asof(
        master,
        cftc_sub,
        left_on="gspc_month_end_date",
        right_on="report_date",
        direction="backward",
        tolerance=pd.Timedelta(days=14),
    ).rename(columns={"report_date": "cftc_report_date"})
    master = master.sort_values("survey_date").reset_index(drop=True)

    # Binary crash indicators from exact daily peak-to-trough forward drawdowns (strictly NaN if horizon incomplete!)
    for thresh, lbl in [(0.10, "10pct"), (0.15, "15pct"), (0.20, "20pct")]:
        master[f"DD_{lbl}"] = np.where(
            master["fwd_12m_maxdd_daily"].notna(),
            (master["fwd_12m_maxdd_daily"] <= -thresh).astype(float),
            np.nan,
        )
        master[f"DD_6m_{lbl}"] = np.where(
            master["fwd_6m_maxdd_daily"].notna(),
            (master["fwd_6m_maxdd_daily"] <= -thresh).astype(float),
            np.nan,
        )

    out_path = PROC / "master_semiannual_panel.csv"
    master.to_csv(out_path, index=False)
    print(f"  Saved {out_path.relative_to(ROOT)}: {master.shape}")
    print(f"  Date span: {master['survey_date'].min().date()} to {master['survey_date'].max().date()} ({len(master)} waves)")
    print(f"  Complete forward 12M daily DD waves: {master['fwd_12m_maxdd_daily'].notna().sum()} (last complete: {master.loc[master['fwd_12m_maxdd_daily'].notna(), 'survey_date'].max().date()})")
    print(f"  Complete forward  6M daily DD waves: {master['fwd_6m_maxdd_daily'].notna().sum()} (last complete: {master.loc[master['fwd_6m_maxdd_daily'].notna(), 'survey_date'].max().date()})")
    print(f"  Crash incidence (12M daily max DD, N={master['DD_10pct'].notna().sum()}):")
    print(f"    DD_10pct: {master['DD_10pct'].mean()*100:.1f}% ({int(master['DD_10pct'].sum())} waves)")
    print(f"    DD_15pct: {master['DD_15pct'].mean()*100:.1f}% ({int(master['DD_15pct'].sum())} waves)")
    print(f"    DD_20pct: {master['DD_20pct'].mean()*100:.1f}% ({int(master['DD_20pct'].sum())} waves)")
    print(f"  CFTC matched semiannual waves (2006:H1-2026:H1): {master['cftc_am_net_pct_oi'].notna().sum()}")
    return master


def build_nov2026_snapshot(master: pd.DataFrame) -> dict:
    print("\n=== 3. Building Real-Time November 27, 2026 State Snapshot ===")
    daily = pd.read_parquet(PROC / "market_daily.parquet").set_index("date").sort_index()
    shiller = pd.read_csv(PROC / "shiller_monthly.csv", parse_dates=["date"]).sort_values("date")
    cftc = pd.read_csv(PROC / "cftc_tff_sp500.csv", parse_dates=["report_date"]).sort_values("report_date")
    liv = pd.read_csv(PROC / "livingston_wave_panel.csv", parse_dates=["survey_date"]).sort_values("survey_date")

    d_nov27 = daily.loc[pd.Timestamp("2026-11-27")]
    d_nov20 = daily.loc[pd.Timestamp("2026-11-20")]
    d_oct06 = daily.loc[pd.Timestamp("2026-10-06")]
    d_dec25 = daily.loc[pd.Timestamp("2025-12-31")]
    d_feb25 = daily.loc[pd.Timestamp("2025-02-19")]
    d_apr25 = daily.loc[pd.Timestamp("2025-04-08")]

    sh_nov = shiller.iloc[-1]
    sh_oct = shiller.iloc[-2]
    sh_sep = shiller.iloc[-3]
    sh_aug = shiller.iloc[-4]
    cape_hist = shiller["CAPE"].dropna()
    cape_oct_pctl = float((cape_hist <= sh_oct["CAPE"]).mean() * 100.0)
    cape_nov_pctl = float((cape_hist <= sh_nov["CAPE"]).mean() * 100.0)
    # Mark-to-market CAPE estimate on Nov 27 using Shiller's Nov 12 CAPE (39.3745 at P=7619.38) scaled strictly by SPX_Nov27/7619.38
    cape_nov27_mtm = float(sh_nov["CAPE"] * (d_nov27["sp500_close"] / sh_nov["P"]))

    cftc_latest = cftc.iloc[-1]
    cftc_oct_pk = cftc[cftc["report_date"] == pd.Timestamp("2026-10-27")].iloc[0]

    liv_jun26 = liv.iloc[-1]
    liv_dec25 = liv.iloc[-2]

    # Realized in-progress 2026:H2 performance since June 30, 2026 (Livingston 2026:H1 survey month-end)
    d_jun26_end = daily.loc[:"2026-06-30"].iloc[-1]
    win_26h2 = daily.loc[d_jun26_end.name : "2026-11-27", "sp500_close"]
    dd_26h2 = float((win_26h2 / win_26h2.cummax() - 1.0).min())

    # Helper to cleanly serialize floats/None
    def f(x, nd=4):
        if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x):
            return None
        return round(float(x), nd)

    snapshot = {
        "as_of_date": "2026-11-27",
        "paper_current_date": "2026-11-28",
        "equities_sp500": {
            "close_2026_11_27": f(d_nov27["sp500_close"], 2),
            "close_2026_11_20_trough": f(d_nov20["sp500_close"], 2),
            "close_2026_10_06_ath": f(d_oct06["sp500_close"], 2),
            "close_2025_12_31": f(d_dec25["sp500_close"], 2),
            "close_2025_02_19_peak": f(d_feb25["sp500_close"], 2),
            "close_2025_04_08_trough": f(d_apr25["sp500_close"], 2),
            "ytd_2026_pct": f((d_nov27["sp500_close"] / d_dec25["sp500_close"] - 1.0) * 100.0, 2),
            "oct06_to_nov20_drawdown_pct": f((d_nov20["sp500_close"] / d_oct06["sp500_close"] - 1.0) * 100.0, 2),
            "nov20_to_nov27_rebound_pct": f((d_nov27["sp500_close"] / d_nov20["sp500_close"] - 1.0) * 100.0, 2),
            "dd_from_oct06_ath_on_nov27_pct": f((d_nov27["sp500_close"] / d_oct06["sp500_close"] - 1.0) * 100.0, 2),
            "feb25_to_apr25_tariff_drawdown_pct": f((d_apr25["sp500_close"] / d_feb25["sp500_close"] - 1.0) * 100.0, 2),
            "in_progress_2026h2_ret_jun30_to_nov27_pct": f((d_nov27["sp500_close"] / d_jun26_end["sp500_close"] - 1.0) * 100.0, 2),
            "in_progress_2026h2_max_dd_pct": f(dd_26h2 * 100.0, 2),
        },
        "volatility_and_tail_risk": {
            "vix_nov27": f(d_nov27["vix"], 2),
            "vix_nov20_peak": f(d_nov20["vix"], 2),
            "vix_oct06_ath": f(d_oct06["vix"], 2),
            "vvix_nov27": f(d_nov27["vvix"], 2),
            "skew_nov27": f(d_nov27["skew"], 2),
            "dspx_nov27": f(d_nov27["dspx"], 2),
            "dspx_oct06": f(d_oct06["dspx"], 2),
            "rvol_21d_ann_pct_nov27": f(d_nov27["sp500_rvol_21d"] * 100.0, 2),
            "rvol_63d_ann_pct_nov27": f(d_nov27["sp500_rvol_63d"] * 100.0, 2),
            "vrp_21d_vol_pts_nov27": f(d_nov27["vrp_21d_vol_pts"], 2),
        },
        "rates_and_credit": {
            "tnx_10y_nov27": f(d_nov27["tnx_10y"], 3),
            "tnx_10y_oct06": f(d_oct06["tnx_10y"], 3),
            "dgs10_latest_fred_2026_11_25": f(d_nov27["DGS10"], 2),
            "dgs2_latest_fred_2026_11_25": f(d_nov27["DGS2"], 2),
            "t10y2y_nov27": f(d_nov27["T10Y2Y"], 2),
            "t10y3m_nov27": f(d_nov27["T10Y3M"], 2),
            "hy_oas_baml_2026_11_26_pct": f(d_nov27["BAMLH0A0HYM2"], 2),
            "hy_oas_oct06_pct": f(d_oct06["BAMLH0A0HYM2"], 2),
            "ig_oas_baml_2026_11_26_pct": f(d_nov27["BAMLC0A0CM"], 2),
            "baa10y_2026_11_24_pct": f(d_nov27["BAA10Y"], 2),
            "nfci_2026_11_20": f(d_nov27["NFCI"], 4),
        },
        "concentration_and_breadth": {
            "rsp_spy_ratio_nov27": f(d_nov27["rsp_spy_ratio"], 4),
            "rsp_spy_ratio_oct06": f(d_oct06["rsp_spy_ratio"], 4),
            "rsp_spy_ratio_dec31_2025": f(d_dec25["rsp_spy_ratio"], 4),
            "rsp_spy_change_oct06_to_nov27_pct": f((d_nov27["rsp_spy_ratio"] / d_oct06["rsp_spy_ratio"] - 1.0) * 100.0, 2),
            "ndx_spx_ratio_nov27": f(d_nov27["ndx_spx_ratio"], 4),
            "ndx_spx_ratio_oct06": f(d_oct06["ndx_spx_ratio"], 4),
            "ndx_spx_ratio_dec31_2025": f(d_dec25["ndx_spx_ratio"], 4),
            "rut_spx_ratio_nov27": f(d_nov27["rut_spx_ratio"], 4),
            "hyg_lqd_ratio_nov27": f(d_nov27["hyg_lqd_ratio"], 4),
        },
        "valuation_shiller": {
            "shiller_file_latest_month": str(sh_nov["date"].date()),
            "shiller_nov2026_note": "Shiller Nov 2026 row uses Nov 12 close (7619.38) and estimated Oct/Nov CPI",
            "cape_2026_08_peak": f(sh_aug["CAPE"], 2),
            "cape_2026_09": f(sh_sep["CAPE"], 2),
            "cape_2026_10": f(sh_oct["CAPE"], 2),
            "cape_2026_11_published": f(sh_nov["CAPE"], 2),
            "cape_2026_11_27_mtm_implied": f(cape_nov27_mtm, 2),
            "tr_cape_2026_10": f(sh_oct["TR_CAPE"], 2),
            "tr_cape_2026_11_published": f(sh_nov["TR_CAPE"], 2),
            "ecy_2026_10_pct": f(sh_oct["ECY"] * 100.0, 2),
            "ecy_2026_11_published_pct": f(sh_nov["ECY"] * 100.0, 2),
            "cape_oct2026_historical_pctl_since_1881": f(cape_oct_pctl, 2),
            "cape_nov2026_historical_pctl_since_1881": f(cape_nov_pctl, 2),
        },
        "institutional_positioning_cftc_tff": {
            "latest_report_date": str(cftc_latest["report_date"].date()),
            "emini_oi": int(cftc_latest["oi"]),
            "emini_am_net_pct_oi": f(cftc_latest["am_net_pct_oi"], 2),
            "emini_am_net_pct_oi_oct27_peak": f(cftc_oct_pk["am_net_pct_oi"], 2),
            "emini_am_3w_unwind_pp": f(cftc_latest["am_net_pct_oi"] - cftc_oct_pk["am_net_pct_oi"], 2),
            "emini_am_z156w": f(cftc_latest["am_z156w"], 2),
            "emini_am_pctl_156w": f(cftc_latest["am_pctl_156w"], 2),
            "emini_am_pctl_exp": f(cftc_latest["am_pctl_exp"], 2),
            "emini_lev_net_pct_oi": f(cftc_latest["lev_net_pct_oi"], 2),
            "emini_dealer_net_pct_oi": f(cftc_latest["dealer_net_pct_oi"], 2),
            "consolidated_am_net_pct_oi": f(cftc_latest["cons_am_net_pct_oi"], 2),
        },
        "expectations_and_dispersion": {
            "livingston_latest_wave": str(liv_jun26["survey_date"].date()),
            "livingston_2026h1_N_12m": int(liv_jun26["N_12m"]),
            "livingston_2026h1_sp_bp": f(liv_jun26["sp_bp"], 2),
            "livingston_2026h1_med_12m": f(liv_jun26["med_12m"], 2),
            "livingston_2026h1_IQR_over_Med_pct": f(liv_jun26["IQR_over_Med"] * 100.0, 2),
            "livingston_2026h1_LTS_pct": f(liv_jun26["LTS"] * 100.0, 2),
            "livingston_2025h2_IQR_over_Med_pct": f(liv_dec25["IQR_over_Med"] * 100.0, 2),
            "livingston_2025h2_mean_dlnPE_fixed_pct": f(liv_dec25["mean_dlnPE_fixed"] * 100.0, 2),
            "ws_2026_cohort_matched_N": 9,
            "ws_2026_cohort_med_target_T0_to_T1": [7500.0, 7975.0],
            "ws_2026_cohort_IQR_over_Med_pct_T0_to_T1": [5.33, 2.51],
            "ws_2026_cohort_LTS_pct_T0_to_T1": [4.80, 3.07],
            "ws_2026_nov20_breached_all_targets": True,
        },
    }

    out_json = PROC / "nov2026_realtime_snapshot.json"
    with open(out_json, "w") as fp:
        json.dump(snapshot, fp, indent=2)
    print(f"  Saved {out_json.relative_to(ROOT)}")
    print(json.dumps(snapshot, indent=2))
    return snapshot


def main():
    build_ws_strategist_tables()
    master = build_master_semiannual_panel()
    build_nov2026_snapshot(master)


if __name__ == "__main__":
    main()
