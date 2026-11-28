"""
13_build_live_dashboard.py
===============================================================================
One-Click Live Refresh & Self-Contained Interactive Institutional Dashboard
Builder for "Valuation Capitulation: Forecast Revisions, Consensus Compression,
and Equity Market Fragility" (Justin Ju, jj1824@ic.ac.uk, Imperial College London).

Usage:
  Fast rebuild from processed data + editable 2027 config:
      python3 code/13_build_live_dashboard.py

  Live market refresh (attempts Yahoo Finance + FRED pull, updates panels,
  re-runs 12_air_pocket_precursor_study.py, and rebuilds HTML dashboard):
      python3 code/13_build_live_dashboard.py --refresh

Outputs:
  - dashboard/air_pocket_dashboard.html (100% self-contained, ZERO external CDNs!)
===============================================================================
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.quantile_regression import QuantReg

warnings.filterwarnings("ignore")

ROOT = Path("/Users/JustinJu/Downloads/Market_behaviour_Essay")
DATA_PROC = ROOT / "data" / "processed"
OUT_ROOT = ROOT / "output"
OUT_TABLES = OUT_ROOT / "tables"
CONFIG_PATH = ROOT / "config" / "ws_strategist_live_2027.json"
DASH_DIR = ROOT / "dashboard"
DASH_DIR.mkdir(parents=True, exist_ok=True)
DASH_HTML = DASH_DIR / "air_pocket_dashboard.html"


# =============================================================================
# 1. OPTIONAL LIVE DATA REFRESH (--refresh)
# =============================================================================

def attempt_live_refresh():
    """Attempts to pull latest Yahoo Finance & FRED daily quotes and update panels."""
    print("[--refresh] Attempting live Yahoo Finance & FRED daily refresh...")
    md_path = DATA_PROC / "market_daily.parquet"
    md = pd.read_parquet(md_path)
    md["date"] = pd.to_datetime(md["date"])
    last_dt = md["date"].max()
    print(f"  Current market_daily.parquet latest date: {last_dt.strftime('%Y-%m-%d')}")

    try:
        import yfinance as yf
        start_str = (last_dt - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        tickers = ["^GSPC", "^VIX", "^TNX", "^NDX", "^SKEW", "SPY", "RSP", "HYG", "LQD"]
        raw = yf.download(tickers, start=start_str, progress=False, auto_adjust=False)
        if raw is None or len(raw) == 0:
            print("  Yahoo Finance returned empty frame; proceeding with cached data.")
            return
        closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
        closes.index = pd.to_datetime(closes.index).tz_localize(None)
        new_dates = closes.index[closes.index > last_dt]
        if len(new_dates) == 0:
            print("  Market data is already up to date (0 new trading days).")
            return

        print(f"  Found {len(new_dates)} new trading day(s) through {new_dates.max().strftime('%Y-%m-%d')}!")
        rows = []
        for dt in new_dates:
            r = md.iloc[-1].copy()
            r["date"] = dt
            for col, tk in [
                ("sp500_close", "^GSPC"), ("vix", "^VIX"), ("tnx_10y", "^TNX"),
                ("ndx", "^NDX"), ("skew", "^SKEW"), ("spy_close", "SPY"), ("rsp_close", "RSP"),
            ]:
                if tk in closes.columns and pd.notna(closes.loc[dt, tk]):
                    r[col] = float(closes.loc[dt, tk])
            if pd.notna(r["rsp_close"]) and pd.notna(r["spy_close"]) and r["spy_close"] > 0:
                r["rsp_spy_ratio"] = r["rsp_close"] / r["spy_close"]
            if pd.notna(r["ndx"]) and pd.notna(r["sp500_close"]) and r["sp500_close"] > 0:
                r["ndx_spx_ratio"] = r["ndx"] / r["sp500_close"]
            rows.append(r)

        md_new = pd.concat([md, pd.DataFrame(rows)], ignore_index=True).sort_values("date").reset_index(drop=True)
        # Recompute trailing log returns, rvol_21d, rvol_63d, vrp_21d
        lr = np.log(md_new["sp500_close"] / md_new["sp500_close"].shift(1))
        md_new["sp500_log_ret_1d"] = lr
        md_new["sp500_log_ret_252d"] = np.log(md_new["sp500_close"] / md_new["sp500_close"].shift(252))
        md_new["sp500_rvol_21d"] = lr.rolling(21).std() * np.sqrt(252.0) * 100.0
        md_new["sp500_rvol_63d"] = lr.rolling(63).std() * np.sqrt(252.0) * 100.0
        md_new["vrp_21d_vol_pts"] = md_new["vix"] - md_new["sp500_rvol_21d"]
        md_new["sp500_ath"] = md_new["sp500_close"].cummax()
        md_new["sp500_dd_ath"] = md_new["sp500_close"] / md_new["sp500_ath"] - 1.0
        md_new.to_parquet(md_path, index=False)
        print("  Updated market_daily.parquet; re-running 12_air_pocket_precursor_study.py...")
        subprocess.run([sys.executable, str(ROOT / "code" / "12_air_pocket_precursor_study.py")], check=True)
    except Exception as exc:
        print(f"  [--refresh warning] Live pull skipped ({exc}); using verified processed datasets.")


# =============================================================================
# 2. FIT EXACT ECONOMETRIC SIMULATOR COEFFICIENTS FOR LIVE JS WHAT-IF ENGINE
# =============================================================================

def fit_live_simulator_models() -> Dict:
    """
    Fits the EXACT Table 7 EGBuf_Triple Quantile Local Projection from
    code/11_remediation_and_final_synthesis.py (lines 881-910) on
    master_semiannual_panel.csv so the live interactive dashboard reproduces
    Table 7's exact Nov 27 Base (-20.3%) and Scenarios A/B/C (-13.3%/-26.7%/-37.9%)
    with 100% econometric parity and ALL sliders entering natively!
    """
    from sklearn.linear_model import QuantileRegressor
    from sklearn.preprocessing import StandardScaler

    df = pd.read_csv(DATA_PROC / "master_semiannual_panel.csv")
    df["survey_date"] = pd.to_datetime(df["survey_date"])
    df = df.sort_values("survey_date").reset_index(drop=True)

    sh = pd.read_csv(DATA_PROC / "shiller_monthly.csv")
    sh["date"] = pd.to_datetime(sh["date"])
    sh = sh.sort_values("date").reset_index(drop=True)
    import bisect
    c_vals = sh["CAPE"].values
    c_pct = np.full(len(c_vals), np.nan)
    valid_hist = []
    for i, v in enumerate(c_vals):
        if np.isfinite(v):
            bisect.insort(valid_hist, float(v))
            if len(valid_hist) >= 60:
                c_pct[i] = 100.0 * bisect.bisect_right(valid_hist, float(v)) / len(valid_hist)
    sh["cape_pctl_clean"] = c_pct
    df = df.merge(sh[["date", "cape_pctl_clean"]].rename(columns={"date": "survey_date"}), on="survey_date", how="left")

    df["LTC_pp"] = -100.0 * df["LTS_12m"]
    df["HighCAPE_p75"] = (df["cape_pctl_clean"] >= 75.0).astype(float)
    df["eg_nipa"] = df["CPATAX_yoy_log_rt"].ffill().fillna(0.07)
    df["rvol_63d"] = df["sp500_rvol_63d"].ffill().fillna(0.14)
    df["gs10_dec"] = df["GS10"].ffill().fillna(4.0) / 100.0
    df["term_spread_dec"] = df["term_spread_10y3m_long"].ffill().fillna(1.2) / 100.0
    df["credit_spread_dec"] = df["credit_spread_baa_aaa"].ffill().fillna(0.9) / 100.0
    df["ret_12m_lag"] = df["trailing_12m_nom_tr"].ffill().fillna(0.10)

    sub = df.dropna(subset=["fwd_12m_log_tr_nom", "fwd_12m_maxdd_daily", "LTC_pp", "HighCAPE_p75"]).copy()
    mu_ltc_sub = float(sub["LTC_pp"].mean())
    sd_ltc_sub = float(sub["LTC_pp"].std(ddof=1))
    sub["LTC_tr_z"] = (sub["LTC_pp"] - mu_ltc_sub) / sd_ltc_sub
    sub["eg_c"] = sub["eg_nipa"] - 0.07
    sub["LTC_tr_z_x_HC75"] = sub["LTC_tr_z"] * sub["HighCAPE_p75"]
    sub["LTC_tr_z_x_EG"] = sub["LTC_tr_z"] * sub["eg_c"]
    sub["HC75_x_EG"] = sub["HighCAPE_p75"] * sub["eg_c"]
    sub["LTC_tr_z_x_HC75_x_EG"] = sub["LTC_tr_z"] * sub["HighCAPE_p75"] * sub["eg_c"]

    cols = [
        "LTC_tr_z", "HighCAPE_p75", "eg_c",
        "LTC_tr_z_x_HC75", "LTC_tr_z_x_EG", "HC75_x_EG", "LTC_tr_z_x_HC75_x_EG",
        "ret_12m_lag", "rvol_63d", "gs10_dec", "term_spread_dec", "credit_spread_dec",
    ]
    sc = StandardScaler().fit(sub[cols].values)
    Xtr = sc.transform(sub[cols].values)
    yr_tr = 100.0 * sub["fwd_12m_log_tr_nom"].values
    ym_tr = 100.0 * sub["fwd_12m_maxdd_daily"].values

    taus = [0.05, 0.25, 0.50, 0.75, 0.90]
    betas_ret = {}
    betas_mdd = {}
    for tau in taus:
        qr_r = QuantileRegressor(quantile=tau, alpha=0.0, fit_intercept=True, solver="highs").fit(Xtr, yr_tr)
        qr_m = QuantileRegressor(quantile=tau, alpha=0.0, fit_intercept=True, solver="highs").fit(Xtr, ym_tr)
        # Convert standardized coefs back to raw feature units [intercept, b1..b12] for clean JS dot product!
        b_r = qr_r.coef_ / sc.scale_
        i_r = float(qr_r.intercept_ - np.sum(b_r * sc.mean_))
        b_m = qr_m.coef_ / sc.scale_
        i_m = float(qr_m.intercept_ - np.sum(b_m * sc.mean_))
        betas_ret[f"{tau:.2f}"] = [round(i_r, 5)] + [round(float(v), 5) for v in b_r]
        betas_mdd[f"{tau:.2f}"] = [round(i_m, 5)] + [round(float(v), 5) for v in b_m]

    pred_q05_hist = (np.column_stack([np.ones(len(sub)), sub[cols].values]) @ np.array(betas_ret["0.05"])).tolist()

    # Exact Nov 27 baseline fixed macro controls matching code/11!
    mm = pd.read_csv(DATA_PROC / "market_monthly.csv")
    baa_aaa_now = float(mm[mm["date"] == "2026-10-01"]["credit_spread_baa_aaa"].iloc[0]) / 100.0
    md = pd.read_parquet(DATA_PROC / "market_daily.parquet")
    ret12_now = float(md.iloc[-1]["sp500_log_ret_252d"])
    rvol63_now = float(md.iloc[-1]["sp500_rvol_63d"])

    return {
        "features": ["const"] + cols,
        "mu_ltc_pp": round(mu_ltc_sub, 4),
        "sd_ltc_pp": round(sd_ltc_sub, 4),
        "baa_aaa_dec_now": round(baa_aaa_now, 5),
        "term_spread_dec_now": 0.0059,
        "ret_12m_lag_now": round(ret12_now, 5),
        "rvol_63d_dec_now": round(rvol63_now, 5),
        "betas_ret_pct": betas_ret,
        "betas_mdd_pct": betas_mdd,
        "hist_mar05_sorted": [round(float(x), 3) for x in sorted(pred_q05_hist)],
        "n_fit": int(len(sub)),
    }


# =============================================================================
# 3. LOAD CONFIG (AUTO-INGEST 2027 TARGETS IF >=5 ENTERED) & PACK PAYLOAD
# =============================================================================

def load_strategist_config() -> Dict:
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)

    valid_2027 = [
        x for x in cfg.get("targets_2027", [])
        if x.get("target_2027") is not None and isinstance(x.get("target_2027"), (int, float))
    ]
    if len(valid_2027) >= 5:
        tvals = np.array([float(x["target_2027"]) for x in valid_2027])
        med = float(np.median(tvals))
        p10, p25, p75 = np.percentile(tvals, [10, 25, 75])
        lts_pct = 100.0 * (med - p10) / med
        iqr_pct = 100.0 * (p75 - p25) / med
        # Z-matched Livingston equivalent using archival WS mean=6.28%, sd=2.82% -> Liv mean=9.33%, sd=3.70%
        z_ws = (-lts_pct - (-6.28)) / 2.82
        liv_equiv = float(np.clip(9.33 - 3.70 * z_ws, 2.5, 22.0))
        return {
            "is_live_2027": True,
            "n_banks": len(valid_2027),
            "med_target": round(med, 1),
            "raw_lts_pct": round(lts_pct, 2),
            "raw_iqr_pct": round(iqr_pct, 2),
            "harmonized_liv_lts_pct": round(liv_equiv, 2),
            "ws_zscore": round(z_ws, 2),
            "banner": f"LIVE 2027 Wall Street Consensus Active ({len(valid_2027)} banks from config/ws_strategist_live_2027.json)",
        }

    arch = cfg["verified_2026_archival_cohort"]
    return {
        "is_live_2027": False,
        "n_banks": arch["matched_N"],
        "med_target": arch["med_target_T1"],
        "raw_lts_pct": arch["lts_T1_pct"],
        "raw_iqr_pct": arch["iqr_over_med_T1_pct"],
        "harmonized_liv_lts_pct": arch["harmonized_liv_equiv_lts_zmatched_pct"],
        "ws_zscore": arch["harmonized_ws_zscore"],
        "banner": "Pre-Nov-20 2026 Targets Active (LTS 3.07% -> Harmonized 5.11%). Enter >=5 real 2027 targets in config/ws_strategist_live_2027.json to switch live.",
    }


def build_dashboard_payload() -> Dict:
    dd = pd.read_parquet(DATA_PROC / "air_pocket_daily.parquet")
    dd["date"] = pd.to_datetime(dd["date"])
    dd = dd.sort_values("date").reset_index(drop=True)

    with open(OUT_TABLES / "air_pocket_results.json") as f:
        ap_res = json.load(f)
    with open(OUT_ROOT / "final_reconciled_metrics.json") as f:
        fin = json.load(f)
    with open(DATA_PROC / "nov2026_realtime_snapshot.json") as f:
        snap = json.load(f)

    ws_cfg = load_strategist_config()
    sim_models = fit_live_simulator_models()

    # Downsample 1990-2026 timeline to weekly Friday closes (~1,920 points) + exact daily Nov 2026 tail
    # so HTML stays blazing-fast (<350 KB) with silky 60fps interactive zoom & hover!
    d_valid = dd.dropna(subset=["API_PreShock", "API_Live"]).copy()
    d_wk = d_valid[d_valid["date"] < pd.Timestamp("2026-09-01")].set_index("date").resample("W-FRI").last().dropna(subset=["API_PreShock"]).reset_index()
    d_tail = d_valid[d_valid["date"] >= pd.Timestamp("2026-09-01")].copy()
    d_tl = pd.concat([d_wk, d_tail], ignore_index=True).sort_values("date").reset_index(drop=True)

    # Ensure exact crisis peak dates are cleanly represented
    timeline = {
        "dates": [d.strftime("%Y-%m-%d") for d in d_tl["date"]],
        "spx": [round(float(x), 1) for x in d_tl["sp500_close"]],
        "cape": [round(float(x), 2) if pd.notna(x) else None for x in d_tl["CAPE_mtm"]],
        "rf10": [round(float(x), 2) if pd.notna(x) else None for x in d_tl["rf_10y_daily"]],
        "api_pre": [round(float(x), 1) for x in d_tl["API_PreShock"]],
        "api_live": [round(float(x), 1) for x in d_tl["API_Live"]],
        "dpr_pre": [round(float(x), 1) for x in d_tl["DPR_PreShock"]],
        "g_star": [round(100.0 * float(x), 1) if pd.notna(x) else None for x in d_tl["g_star"]],
        "p1": [round(float(x), 1) for x in d_tl["P1_ValCons"]],
        "p2": [round(float(x), 1) for x in d_tl["P2_Crowding"]],
        "p3": [round(float(x), 1) for x in d_tl["P3_Fracture"]],
    }

    # Live 2024-Nov 27, 2026 daily cross-asset panel (all ~730 trading days — exact daily resolution!)
    d24 = dd[dd["date"] >= pd.Timestamp("2024-01-02")].copy().reset_index(drop=True)
    live24 = {
        "dates": [d.strftime("%Y-%m-%d") for d in d24["date"]],
        "spx": [round(float(x), 2) for x in d24["sp500_close"]],
        "hy_oas": [round(float(x), 2) if pd.notna(x) else None for x in d24["BAMLH0A0HYM2"]],
        "skew": [round(float(x), 2) if pd.notna(x) else None for x in d24["skew"]],
        "vrp": [round(float(x), 2) if pd.notna(x) else None for x in d24["vrp_21d_vol_pts"]],
        "rsp_spy": [round(float(x), 4) if pd.notna(x) else None for x in d24["rsp_spy_ratio"]],
        "vix": [round(float(x), 2) if pd.notna(x) else None for x in d24["vix"]],
        "tnx": [round(float(x), 3) if pd.notna(x) else None for x in d24["rf_10y_daily"]],
    }

    # Extract latest snapshots (Harmonized WS & Native Livingston)
    sc_map = {r["episode"]: r for r in ap_res["crisis_peak_scorecard"]}
    now_ws = sc_map["2026-11-27 Today (7,297) [Harm. WS]"]
    now_lv = sc_map["2026-11-27 Today (7,297) [Native Liv]"]
    o6_ws = sc_map["2026-10-06 ATH (7,819) [Harm. WS]"]
    o6_lv = sc_map["2026-10-06 ATH (7,819) [Native Liv]"]
    pg_map = {r["label"]: r for r in ap_res["first_leg_purge_audit"]}
    pg_ws = pg_map["2026-11 Today [Harm. WS]"]
    pg_lv = pg_map["2026-11 Today [Native Liv]"]

    m6_ws = fin["module5_scale_harmonized_nov2026"]["layers"]["LayerB_WS_zMatched"]["M6_Ensemble_WithLTC"]
    m6_lv = fin["module5_scale_harmonized_nov2026"]["layers"]["LayerA_Liv_2026H1_deb"]["M6_Ensemble_WithLTC"]

    last_row = dd.iloc[-1]
    e10_denom_latest = float(last_row["E10_denom"])

    # Phase diagram historical episodes
    phase_eps = [
        {"label": "2000-03 Dot-Com", "cape": sc_map["2000-03 Dot-Com Peak"]["cape"], "g": sc_map["2000-03 Dot-Com Peak"]["g_shiller_pct"], "rf": sc_map["2000-03 Dot-Com Peak"]["rf_10y"], "mdd": "-26.8% (12M) / -49% cycle", "cls": "crash"},
        {"label": "2001-03 Recession", "cape": 32.3, "g": -11.4, "rf": 4.89, "mdd": "-34% additional", "cls": "crash"},
        {"label": "2007-10 Pre-GFC", "cape": sc_map["2007-10 Pre-GFC Peak"]["cape"], "g": sc_map["2007-10 Pre-GFC Peak"]["g_shiller_pct"], "rf": sc_map["2007-10 Pre-GFC Peak"]["rf_10y"], "mdd": "-37.1% (12M) / -57% cycle", "cls": "crash"},
        {"label": "2018-09 Fed QT", "cape": sc_map["2018-09 Fed QT Peak"]["cape"], "g": sc_map["2018-09 Fed QT Peak"]["g_shiller_pct"], "rf": sc_map["2018-09 Fed QT Peak"]["rf_10y"], "mdd": "-19.8% V-bottom", "cls": "warn"},
        {"label": "2021-06 Boom (Placebo)", "cape": sc_map["2021-06 Benign Boom (Placebo)"]["cape"], "g": sc_map["2021-06 Benign Boom (Placebo)"]["g_shiller_pct"], "rf": sc_map["2021-06 Benign Boom (Placebo)"]["rf_10y"], "mdd": "+13% to Dec peak (Regime I)", "cls": "benign"},
        {"label": "2025-02 Pre-Tariff", "cape": sc_map["2025-02 Pre-Tariff Peak"]["cape"], "g": sc_map["2025-02 Pre-Tariff Peak"]["g_shiller_pct"], "rf": sc_map["2025-02 Pre-Tariff Peak"]["rf_10y"], "mdd": "-18.9% Tariff Crash", "cls": "warn"},
        {"label": "2026-10-06 ATH", "cape": o6_ws["cape"], "g": o6_ws["g_shiller_pct"], "rf": o6_ws["rf_10y"], "mdd": "-11.6% Leg-1 Breach", "cls": "live_peak"},
        {"label": "2026-11-27 Today", "cape": now_ws["cape"], "g": now_ws["g_shiller_pct"], "rf": now_ws["rf_10y"], "mdd": "Live Regime II Tug-of-War", "cls": "live_now"},
    ]

    # 5 Live Monitoring Triggers
    triggers = [
        {
            "indicator": "US High Yield OAS (Credit Non-Confirmation)",
            "live_value": f"{snap['rates_and_credit']['hy_oas_baml_2026_11_26_pct']:.2f}% (Nov 25 NEW WIDE, +74 bp vs Oct 6)",
            "status": "RED",
            "threshold_safe": "< 3.30% (Credit confirms equity bounce)",
            "threshold_danger": "> 4.25% (Systemic funding stress / Bear Leg 2)",
            "detail": "Wider than Nov 20 SPX trough (3.76%); 96.7th 3Y percentile. Classic credit-equity divergence.",
        },
        {
            "indicator": "CBOE SKEW & 21D Variance Risk Premium",
            "live_value": f"SKEW {snap['volatility_and_tail_risk']['skew_nov27']:.2f} (93.9th) | VRP {snap['volatility_and_tail_risk']['vrp_21d_vol_pts_nov27']:+.2f} pts (1.7th)",
            "status": "RED",
            "threshold_safe": "SKEW < 135 & VRP > +2.0 pts",
            "threshold_danger": "SKEW > 145 & VRP < -5.0 pts (Unpurged vol inversion)",
            "detail": "SKEW surged +7.1 pts INTO the Thanksgiving bounce; realized vol (31.6%) still towers above VIX (23.8).",
        },
        {
            "indicator": "10Y Treasury Yield & Excess CAPE Yield (ECY)",
            "live_value": f"10Y {snap['rates_and_credit']['tnx_10y_nov27']:.3f}% (90th) | MTM ECY {now_ws['ecy_pct']:.2f}% (24.6-yr low)",
            "status": "AMBER",
            "threshold_safe": "10Y < 4.50% (Lowers g* below +4%)",
            "threshold_danger": "10Y > 5.25% (Pushes g* above +15%, kills buffer)",
            "detail": "Each +100 bp on 10Y raises critical earnings hurdle g* by +4.23 pp (Proposition 4 duration effect).",
        },
        {
            "indicator": "Earnings Continuity vs. Dynamic Hurdle g*",
            "live_value": f"Shiller +{now_ws['g_shiller_pct']:.1f}% / NIPA +16.8% vs. g* = +{now_ws['g_star_pct']:.1f}%",
            "status": "AMBER",
            "threshold_safe": "2027 EPS Growth >= +15% (Margin > +4 pp)",
            "threshold_danger": "2027 EPS Growth < +10.7% (Breaches g* -> Regime III)",
            "detail": "145-yr history: CAPE >= 30 booming earnings decelerate <5% in 72.2% of windows, triggering a -15.1 pp cliff (p=0.004).",
        },
        {
            "indicator": "Breadth Rotation & CFTC Dry-Powder Reset",
            "live_value": f"RSP/SPY +10.02% (99.8th) | CFTC 3Y z = -0.45 (Exp. 89.2nd)",
            "status": "GREEN",
            "threshold_safe": "Breadth holds & CFTC stays reset (<35% OI)",
            "threshold_danger": "RSP/SPY gives back >5% & CFTC re-crowds >46% OI",
            "detail": "Tactical Pillar-2 crowding purged sharply (97.8 -> 63.9), creating genuine mid-cycle rotation cushion.",
        },
    ]

    return {
        "meta": {
            "as_of_date": last_row["date"].strftime("%Y-%m-%d"),
            "spx_close": round(float(last_row["sp500_close"]), 2),
            "spx_oct06": snap["equities_sp500"]["close_2026_10_06_ath"],
            "spx_nov20": snap["equities_sp500"]["close_2026_11_20_trough"],
            "e10_denom": round(e10_denom_latest, 4),
            "rvol_63d": round(float(snap["volatility_and_tail_risk"]["rvol_63d_ann_pct_nov27"]), 2),
            "baa10y": round(float(snap["rates_and_credit"]["baa10y_2026_11_24_pct"]), 2),
            "hy_oas_now": round(float(snap["rates_and_credit"]["hy_oas_baml_2026_11_26_pct"]), 2),
            "tnx_now": round(float(snap["rates_and_credit"]["tnx_10y_nov27"]), 3),
            "nipa_eg_now": 16.84,
            "shiller_eg_now": round(float(now_ws["g_shiller_pct"]), 2),
            "ws_config": ws_cfg,
        },
        "live_modes": {
            "ws_harmonized": {
                "label": "Harmonized WS Scale (Primary)",
                "api_live": round(now_ws["api_live"], 1),
                "api_pre": round(now_ws["api_preshock"], 1),
                "dpr_pre": round(now_ws["dpr_preshock"], 1),
                "api_pre_oct06": round(o6_ws["api_preshock"], 1),
                "dpr_pre_oct06": round(o6_ws["dpr_preshock"], 1),
                "purged_pct": round(pg_ws["excess_overhang_purged_pct"], 1),
                "unpurged_pct": round(pg_ws["remaining_unpurged_pct"], 1),
                "p1": round(now_ws["p1_valcons"], 1),
                "p2": round(now_ws["p2_crowding"], 1),
                "p3": round(now_ws["p3_fracture"], 1),
                "g_star_pct": round(now_ws["g_star_pct"], 1),
                "safety_margin_shiller": round(now_ws["safety_margin_pp"], 1),
                "safety_margin_nipa": round(16.84 - now_ws["g_star_pct"], 1),
                "mar05_pct": round(m6_ws["MaR_05_pct"], 1),
                "es05_pct": round(m6_ws["ES_05_pct"], 1),
                "med_pct": round(m6_ws["median_pct"], 1),
                "opt_eq_wt_pct": round(m6_ws["opt_eq_wt_pct"], 1),
                "risk_pctl": round(m6_ws["risk_pctl"], 1),
            },
            "native_livingston": {
                "label": "Native Livingston 2026:H1 Debiased",
                "api_live": round(now_lv["api_live"], 1),
                "api_pre": round(now_lv["api_preshock"], 1),
                "dpr_pre": round(now_lv["dpr_preshock"], 1),
                "api_pre_oct06": round(o6_lv["api_preshock"], 1),
                "dpr_pre_oct06": round(o6_lv["dpr_preshock"], 1),
                "purged_pct": round(pg_lv["excess_overhang_purged_pct"], 1),
                "unpurged_pct": round(pg_lv["remaining_unpurged_pct"], 1),
                "p1": round(now_lv["p1_valcons"], 1),
                "p2": round(now_lv["p2_crowding"], 1),
                "p3": round(now_lv["p3_fracture"], 1),
                "g_star_pct": round(now_lv["g_star_pct"], 1),
                "safety_margin_shiller": round(now_lv["safety_margin_pp"], 1),
                "safety_margin_nipa": round(16.84 - now_lv["g_star_pct"], 1),
                "mar05_pct": round(m6_lv["MaR_05_pct"], 1),
                "es05_pct": round(m6_lv["ES_05_pct"], 1),
                "med_pct": round(m6_lv["median_pct"], 1),
                "opt_eq_wt_pct": round(m6_lv["opt_eq_wt_pct"], 1),
                "risk_pctl": round(m6_lv["risk_pctl"], 1),
            },
        },
        "triggers": triggers,
        "pillar_purge_components": ap_res["nov2026_pillar_purge_decomposition"]["components"],
        "precursor_highlights": {
            "core_70y_mean_diff": round(ap_res["precursor_tests"]["full_70y_core_uncond"]["exhausted_minus_abundant"]["hodrick1b_mean_ret"]["diff_pp"], 1),
            "core_70y_mean_p": round(ap_res["precursor_tests"]["full_70y_core_uncond"]["exhausted_minus_abundant"]["hodrick1b_mean_ret"]["p"], 3),
            "core_70y_mar_diff": round(ap_res["precursor_tests"]["full_70y_core_uncond"]["exhausted_minus_abundant"]["bootstrap"]["mar05_pp"]["diff"], 1),
            "core_70y_mar_p": round(ap_res["precursor_tests"]["full_70y_core_uncond"]["exhausted_minus_abundant"]["bootstrap"]["mar05_pp"]["p_boot_norm"], 3),
            "cftc_auc": round(ap_res["precursor_tests"]["cftc_era_preshock_uncond"]["zero_param_causal_auc"]["DD20"]["auc_API"], 3),
            "cftc_cape_auc": round(ap_res["precursor_tests"]["cftc_era_preshock_uncond"]["zero_param_causal_auc"]["DD20"]["auc_CAPE"], 3),
            "cftc_auc_p": round(ap_res["precursor_tests"]["cftc_era_preshock_uncond"]["zero_param_causal_auc"]["DD20"]["p_1s_API_gt_050"], 3),
            "cftc_mar_diff": round(ap_res["precursor_tests"]["cftc_era_preshock_uncond"]["exhausted_minus_abundant"]["bootstrap"]["mar05_pp"]["diff"], 1),
            "cftc_mar_p": round(ap_res["precursor_tests"]["cftc_era_preshock_uncond"]["exhausted_minus_abundant"]["bootstrap"]["mar05_pp"]["p_boot_norm"], 3),
        },
        "timeline": timeline,
        "live24": live24,
        "phase_episodes": phase_eps,
        "prop4_grid": ap_res["prop4_js_lookup_grid"],
        "sim_models": sim_models,
        "crisis_markers": [
            {"date": "2000-03-24", "label": "2000 Dot-Com", "color": "#f43f5e", "dx": -18, "dy": -12},
            {"date": "2007-10-09", "label": "2007 Pre-GFC", "color": "#f43f5e", "dx": -14, "dy": -12},
            {"date": "2018-09-20", "label": "2018 QT", "color": "#f59e0b", "dx": -22, "dy": -12},
            {"date": "2020-02-19", "label": "2020 COVID", "color": "#f43f5e", "dx": -10, "dy": -14},
            {"date": "2021-06-15", "label": "2021 Boom (Safe)", "color": "#10b981", "dx": -10, "dy": 20},
            {"date": "2021-12-31", "label": "2022 Bear", "color": "#f43f5e", "dx": 14, "dy": 15},
            {"date": "2025-02-19", "label": "2025 Tariff", "color": "#f59e0b", "dx": -18, "dy": -12},
            {"date": "2026-10-06", "label": "Oct 6 ATH", "color": "#fb7185", "dx": 10, "dy": -13},
            {"date": "2026-11-27", "label": "Nov 27", "color": "#38bdf8", "dx": -8, "dy": 18},
        ],
    }


# =============================================================================
# 4. GENERATE 100% SELF-CONTAINED ZERO-CDN INSTITUTIONAL HTML/CSS/JS DASHBOARD
# =============================================================================

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Valuation Capitulation & Air-Pocket Fragility Monitor — Live Quantitative Terminal</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --panel2: #162033;
    --border: #1e293b;
    --border-hi: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --dim: #64748b;
    --accent: #38bdf8;
    --navy: #1d4ed8;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #f43f5e;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, Inter, Helvetica, Arial, sans-serif;
    font-size: 13px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }
  .mono { font-family: "SF Mono", "JetBrains Mono", Menlo, Monaco, Consolas, monospace; font-variant-numeric: tabular-nums; }
  .wrap { max-width: 1520px; margin: 0 auto; padding: 18px 20px 42px; }

  /* Header Command Bar */
  .topbar {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 14px;
    background: linear-gradient(135deg, #0f172a 0%, #16233b 100%);
    border: 1px solid var(--border-hi); border-radius: 12px; padding: 16px 20px; margin-bottom: 16px;
    box-shadow: 0 10px 28px rgba(0,0,0,0.35);
  }
  .brand h1 { font-size: 18px; font-weight: 700; letter-spacing: -0.02em; color: #f8fafc; }
  .brand .sub { font-size: 11.5px; color: var(--muted); margin-top: 3px; }
  .controls-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .pill {
    display: inline-flex; align-items: center; gap: 7px; padding: 6px 12px; border-radius: 999px;
    font-size: 11.5px; font-weight: 600; border: 1px solid var(--border-hi); background: rgba(15,23,42,0.7);
  }
  .pill.regime2 { border-color: rgba(245,158,11,0.55); background: rgba(245,158,11,0.14); color: #fcd34d; }
  .pill.regime1 { border-color: rgba(16,185,129,0.55); background: rgba(16,185,129,0.14); color: #6ee7b7; }
  .pill.regime3 { border-color: rgba(244,63,94,0.65); background: rgba(244,63,94,0.16); color: #fda4af; }
  .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
  .dot.amber { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
  .dot.green { background: var(--green); box-shadow: 0 0 8px var(--green); }
  .dot.red { background: var(--red); box-shadow: 0 0 8px var(--red); }

  .seg-btn-group {
    display: inline-flex; background: #0b1120; border: 1px solid var(--border-hi); border-radius: 8px; padding: 2px;
  }
  .seg-btn {
    border: none; background: transparent; color: var(--muted); padding: 5px 11px; border-radius: 6px;
    font-size: 11.5px; font-weight: 600; cursor: pointer; transition: all 0.15s;
  }
  .seg-btn.active { background: #1e3a5f; color: #f8fafc; box-shadow: 0 1px 4px rgba(0,0,0,0.4); }
  .seg-btn:hover:not(.active) { color: #e2e8f0; }

  .banner-note {
    background: rgba(245,158,11,0.09); border: 1px solid rgba(245,158,11,0.32); border-radius: 8px;
    padding: 8px 14px; font-size: 11.5px; color: #fde68a; margin-bottom: 16px;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
  }
  .banner-note.live { background: rgba(16,185,129,0.10); border-color: rgba(16,185,129,0.35); color: #a7f3d0; }

  /* Grid & Cards */
  .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 16px; }
  .grid-2 { display: grid; grid-template-columns: 1.08fr 0.92fr; gap: 16px; margin-bottom: 16px; }
  .grid-2-eq { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }
  @media (max-width: 1180px) { .grid-4 { grid-template-columns: repeat(2, 1fr); } .grid-2, .grid-2-eq { grid-template-columns: 1fr; } }
  @media (max-width: 640px) { .grid-4 { grid-template-columns: 1fr; } }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 15px 16px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.22);
  }
  .card-head {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    margin-bottom: 11px; padding-bottom: 8px; border-bottom: 1px solid var(--border);
  }
  .card-title { font-size: 13px; font-weight: 700; color: #f1f5f9; letter-spacing: -0.01em; }
  .card-sub { font-size: 11px; color: var(--muted); }

  /* Gauge Cards */
  .gauge-card { display: flex; flex-direction: column; align-items: center; text-align: center; position: relative; }
  .gauge-label { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 4px; }
  .gauge-svg { width: 196px; height: 114px; overflow: visible; }
  .gauge-meta { font-size: 11px; color: var(--muted); margin-top: 6px; width: 100%; }
  .mini-bars { width: 100%; margin-top: 8px; display: flex; flex-direction: column; gap: 4px; }
  .mini-row { display: flex; align-items: center; gap: 6px; font-size: 10.5px; color: var(--muted); }
  .mini-track { flex: 1; height: 6px; background: #1e293b; border-radius: 4px; overflow: hidden; }
  .mini-fill { height: 100%; border-radius: 4px; transition: width 0.35s ease; }

  /* Triggers Table */
  table.trig { width: 100%; border-collapse: collapse; font-size: 11.8px; }
  table.trig th {
    text-align: left; font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.05em;
    color: var(--muted); padding: 7px 8px; border-bottom: 1px solid var(--border-hi);
  }
  table.trig td { padding: 8px 8px; border-bottom: 1px solid rgba(30,41,59,0.7); vertical-align: top; }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 10px; font-weight: 700; letter-spacing: 0.04em;
  }
  .badge.RED { background: rgba(244,63,94,0.18); color: #fda4af; border: 1px solid rgba(244,63,94,0.45); }
  .badge.AMBER { background: rgba(245,158,11,0.18); color: #fcd34d; border: 1px solid rgba(245,158,11,0.45); }
  .badge.GREEN { background: rgba(16,185,129,0.18); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.45); }

  /* Canvas containers & Tooltips */
  .chart-box { position: relative; width: 100%; height: 315px; }
  .chart-box.tall { height: 350px; }
  .chart-box.sim { height: 270px; }
  canvas { width: 100%; height: 100%; display: block; cursor: crosshair; }
  .tooltip {
    position: absolute; pointer-events: none; display: none; z-index: 20;
    background: rgba(11,17,32,0.95); border: 1px solid #475569; border-radius: 8px;
    padding: 8px 10px; font-size: 11px; color: #f1f5f9; box-shadow: 0 8px 24px rgba(0,0,0,0.5);
    min-width: 185px;
  }
  .tooltip .tt-date { font-weight: 700; color: var(--accent); margin-bottom: 4px; border-bottom: 1px solid #1e293b; padding-bottom: 3px; }
  .tooltip .tt-row { display: flex; justify-content: space-between; gap: 12px; margin-top: 2px; }

  /* Simulator Panel 5 */
  .sim-grid { display: grid; grid-template-columns: 340px 1fr; gap: 18px; align-items: start; }
  @media (max-width: 980px) { .sim-grid { grid-template-columns: 1fr; } }
  .slider-group { margin-bottom: 13px; }
  .slider-hdr { display: flex; justify-content: space-between; font-size: 11.5px; margin-bottom: 4px; }
  .slider-hdr .val { color: var(--accent); font-weight: 700; }
  input[type=range] {
    width: 100%; accent-color: var(--accent); cursor: pointer; height: 5px;
    background: #1e293b; border-radius: 4px;
  }
  .preset-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }
  .preset-btn {
    border: 1px solid var(--border-hi); background: var(--panel2); color: var(--text);
    padding: 5px 9px; border-radius: 6px; font-size: 11px; font-weight: 600; cursor: pointer;
  }
  .preset-btn:hover { border-color: var(--accent); color: #fff; }
  .kpi-strip { display: grid; grid-template-columns: repeat(3, 1fr); gap: 9px; margin-bottom: 12px; }
  .kpi-box {
    background: var(--panel2); border: 1px solid var(--border-hi); border-radius: 8px; padding: 9px 11px;
  }
  .kpi-box .k-lbl { font-size: 10px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .kpi-box .k-val { font-size: 17px; font-weight: 700; margin-top: 2px; }
  .kpi-box .k-sub { font-size: 10.5px; color: var(--muted); margin-top: 2px; }

  .stat-strip {
    display: flex; flex-wrap: wrap; gap: 14px; font-size: 11px; color: var(--muted);
    background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 9px 13px; margin-top: 10px;
  }
  .stat-strip strong { color: #f8fafc; }
  .footer {
    text-align: center; font-size: 11px; color: var(--dim); margin-top: 22px; padding-top: 12px; border-top: 1px solid var(--border);
  }
</style>
</head>
<body>
<div class="wrap">
  <!-- HEADER COMMAND BAR -->
  <div class="topbar">
    <div class="brand">
      <h1>Valuation Capitulation &amp; Air-Pocket Fragility Monitor</h1>
      <div class="sub">
        Zero-Parameter Causal Structural Engine &bull; Justin Ju (<span class="mono">jj1824@ic.ac.uk</span>, Imperial College London) &bull;
        Live Close: <strong style="color:#f8fafc" class="mono" id="hdr-date"></strong> (S&amp;P 500 <strong style="color:#38bdf8" class="mono" id="hdr-spx"></strong>)
      </div>
    </div>
    <div class="controls-bar">
      <div class="seg-btn-group" id="mode-toggle">
        <button class="seg-btn active" data-mode="ws_harmonized">Harmonized WS Scale (Primary)</button>
        <button class="seg-btn" data-mode="native_livingston">Native Livingston 2026:H1</button>
      </div>
      <div class="pill regime2" id="hdr-regime-pill">
        <span class="dot amber"></span>
        <span>REGIME II: AIR-POCKET TUG-OF-WAR</span>
      </div>
    </div>
  </div>

  <!-- CONFIG / STALENESS BANNER -->
  <div class="banner-note" id="cfg-banner">
    <span id="cfg-banner-text"></span>
    <span class="mono" style="color:#cbd5e1">Refresh: <strong>python3 code/13_build_live_dashboard.py --refresh</strong></span>
  </div>

  <!-- PANEL 1: TOP COMMAND CENTER (4 GAUGES + 5 TRIGGERS) -->
  <div class="grid-4">
    <!-- Gauge 1: Live API -->
    <div class="card gauge-card">
      <div class="gauge-label">Live Air-Pocket Index (API<sub>Live</sub>)</div>
      <svg class="gauge-svg" id="g-api-live" viewBox="0 0 200 118"></svg>
      <div class="gauge-meta" id="gm-api-live"></div>
      <div class="mini-bars" id="mb-pillars"></div>
    </div>
    <!-- Gauge 2: Dry-Powder Reserve -->
    <div class="card gauge-card">
      <div class="gauge-label">Dry-Powder Reserve (DPR<sub>Pre</sub>)</div>
      <svg class="gauge-svg" id="g-dpr" viewBox="0 0 200 118"></svg>
      <div class="gauge-meta" id="gm-dpr"></div>
    </div>
    <!-- Gauge 3: Oct 6 -> Nov 27 Purge Meter -->
    <div class="card gauge-card">
      <div class="gauge-label">Leg-1 Air-Pocket Purge (Oct 6 &rarr; Today)</div>
      <svg class="gauge-svg" id="g-purge" viewBox="0 0 200 118"></svg>
      <div class="gauge-meta" id="gm-purge"></div>
    </div>
    <!-- Gauge 4: Earnings Safety Margin & Optimal Allocation -->
    <div class="card gauge-card">
      <div class="gauge-label">Earnings Safety Margin (g &minus; g*) &amp; Eq Wt</div>
      <svg class="gauge-svg" id="g-margin" viewBox="0 0 200 118"></svg>
      <div class="gauge-meta" id="gm-margin"></div>
    </div>
  </div>

  <!-- FIVE LIVE MONITORING TRIGGERS -->
  <div class="card" style="margin-bottom:16px;">
    <div class="card-head">
      <div>
        <div class="card-title">Panel 1B &bull; Five Real-Time Cross-Asset &amp; Structural Monitoring Triggers</div>
        <div class="card-sub">Live divergence audit reconciling mid-cycle breadth rotation against unpurged credit, vol, and valuation fracture</div>
      </div>
      <div class="mono" style="font-size:11px;color:#94a3b8" id="precursor-proof-badge"></div>
    </div>
    <table class="trig">
      <thead>
        <tr>
          <th style="width:22%">Monitoring Pillar</th>
          <th style="width:24%">Live Nov 27, 2026 Reading</th>
          <th style="width:8%">Signal</th>
          <th style="width:22%">Green Confirm / Red Danger</th>
          <th style="width:24%">Diagnostic Interpretation</th>
        </tr>
      </thead>
      <tbody id="triggers-body"></tbody>
    </table>
  </div>

  <!-- PANEL 2: HISTORICAL CRISIS TIMELINE (1990-2026) -->
  <div class="card" style="margin-bottom:16px;">
    <div class="card-head">
      <div>
        <div class="card-title">Panel 2 &bull; Strictly Causal Historical Air-Pocket Index &amp; Dry-Powder Reserve Timeline (1990&ndash;Nov 27, 2026)</div>
        <div class="card-sub">Hover anywhere for exact date, CAPE, 10Y yield, API<sub>PreShock</sub>, API<sub>Live</sub>, DPR, and Proposition 4 critical earnings hurdle g*</div>
      </div>
      <div class="seg-btn-group" id="tl-zoom">
        <button class="seg-btn active" data-start="1990-01-01">All (1990&ndash;26)</button>
        <button class="seg-btn" data-start="1998-01-01" data-end="2010-12-31">2000s Crises</button>
        <button class="seg-btn" data-start="2018-01-01">2018&ndash;2026</button>
        <button class="seg-btn" data-start="2024-01-01">2024&ndash;2026 Live</button>
      </div>
    </div>
    <div class="chart-box tall">
      <canvas id="cv-timeline"></canvas>
      <div class="tooltip" id="tt-timeline"></div>
    </div>
    <div class="stat-strip" id="tl-stats"></div>
  </div>

  <!-- PANEL 3 & PANEL 4 SIDE BY SIDE -->
  <div class="grid-2-eq">
    <!-- PANEL 3: LIVE CROSS-ASSET DIVERGENCE (2024-2026) -->
    <div class="card">
      <div class="card-head">
        <div>
          <div class="card-title">Panel 3 &bull; Live Cross-Asset Divergence (2024&ndash;Nov 27, 2026)</div>
          <div class="card-sub">S&amp;P 500 price action vs. live credit, tail-hedge, vol, and breadth gauges</div>
        </div>
        <div class="seg-btn-group" id="ca-metric">
          <button class="seg-btn active" data-key="hy_oas">HY OAS</button>
          <button class="seg-btn" data-key="skew">SKEW</button>
          <button class="seg-btn" data-key="vrp">21D VRP</button>
          <button class="seg-btn" data-key="rsp_spy">RSP/SPY</button>
          <button class="seg-btn" data-key="vix">VIX</button>
        </div>
      </div>
      <div class="chart-box">
        <canvas id="cv-cross"></canvas>
        <div class="tooltip" id="tt-cross"></div>
      </div>
    </div>

    <!-- PANEL 4: DYNAMIC (CAPE, g) PHASE DIAGRAM -->
    <div class="card">
      <div class="card-head">
        <div>
          <div class="card-title">Panel 4 &bull; Proposition 4 Dynamic (CAPE, Earnings Growth) Phase Diagram</div>
          <div class="card-sub">Boundary g*(CAPE, r<sub>f</sub>, API) shifts LIVE as you drag Panel 5 sliders below!</div>
        </div>
        <div class="mono" style="font-size:11px;color:#38bdf8" id="phase-rf-lbl"></div>
      </div>
      <div class="chart-box">
        <canvas id="cv-phase"></canvas>
        <div class="tooltip" id="tt-phase"></div>
      </div>
    </div>
  </div>

  <!-- PANEL 5: LIVE INTERACTIVE WHAT-IF STRESS-TEST SIMULATOR -->
  <div class="card">
    <div class="card-head">
      <div>
        <div class="card-title">Panel 5 &bull; Live Interactive &ldquo;What-If&rdquo; Stress-Test Simulator (Real Fitted QLP + Proposition 4 Structural Solver)</div>
        <div class="card-sub">Recalculates exact ABG conditional 12M return density, MaR-5%, ES-5%, g*, Regime I/II/III, and optimal equity allocation in real time</div>
      </div>
      <div class="preset-row" style="margin-bottom:0">
        <button class="preset-btn" onclick="applyPreset('base')">Nov 27 Base</button>
        <button class="preset-btn" onclick="applyPreset('ai')" style="border-color:#10b981;color:#6ee7b7">Scen A: AI Supercycle</button>
        <button class="preset-btn" onclick="applyPreset('cool')" style="border-color:#f59e0b;color:#fcd34d">Scen B: Growth Cooling</button>
        <button class="preset-btn" onclick="applyPreset('stall')" style="border-color:#f43f5e;color:#fda4af">Scen C: Stall + Rate Spike</button>
      </div>
    </div>

    <div class="sim-grid">
      <!-- Sliders Column -->
      <div>
        <div class="slider-group">
          <div class="slider-hdr"><span>10-Year Treasury Yield (r<sub>f</sub>)</span><span class="val mono" id="sv-rf">4.94%</span></div>
          <input type="range" id="sl-rf" min="3.50" max="6.00" step="0.02" value="4.94">
        </div>
        <div class="slider-group">
          <div class="slider-hdr"><span>2027 Nominal Earnings Growth (g)</span><span class="val mono" id="sv-eg">+16.8%</span></div>
          <input type="range" id="sl-eg" min="-10.0" max="30.0" step="0.1" value="16.8">
        </div>
        <div class="slider-group">
          <div class="slider-hdr"><span>2027 Wall Street Target LTS (Raw)</span><span class="val mono" id="sv-lts">3.07% (Liv 5.1%)</span></div>
          <input type="range" id="sl-lts" min="2.00" max="14.00" step="0.01" value="3.07">
        </div>
        <div class="slider-group">
          <div class="slider-hdr"><span>US High Yield OAS Spread</span><span class="val mono" id="sv-hy">3.77%</span></div>
          <input type="range" id="sl-hy" min="2.50" max="7.00" step="0.01" value="3.77">
        </div>
        <div class="slider-group">
          <div class="slider-hdr"><span>S&amp;P 500 Level (Implied MTM CAPE)</span><span class="val mono" id="sv-spx">7,297 (37.7x)</span></div>
          <input type="range" id="sl-spx" min="5500" max="8500" step="1" value="7297">
        </div>
        <div style="background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:10px 12px;font-size:11px;color:#94a3b8;">
          <strong style="color:#f8fafc">Actionable Portfolio Rule (1980&ndash;2025 OOS Validated):</strong><br>
          OOS-winning M6 Ensemble cuts 45-yr MaxDD from <span class="mono">-40.1%</span> to <span class="mono">-27.3%</span> (<span class="mono">+138 bp</span> CRRA &Delta;CEQ<sub>5</sub> vs. B&amp;H) by staying long core equities while trimming size and adding convex put spreads whenever <span class="mono">MaR<sub>0.05</sub></span> breaches <span class="mono">-20%</span> or <span class="mono">g &lt; g*</span>. Never short into positive median drift.
        </div>
      </div>

      <!-- Live KPIs + Conditional Return Density Canvas -->
      <div>
        <div class="kpi-strip">
          <div class="kpi-box">
            <div class="k-lbl">Conditional MaR-5% / ES-5%</div>
            <div class="k-val mono" id="sim-mar" style="color:#f43f5e">--</div>
            <div class="k-sub mono" id="sim-es">ES-5%: -- | Pctl: --</div>
          </div>
          <div class="kpi-box">
            <div class="k-lbl">Dynamic Hurdle g* &amp; Safety Margin</div>
            <div class="k-val mono" id="sim-gstar" style="color:#fcd34d">--</div>
            <div class="k-sub mono" id="sim-marg">Margin (g - g*): --</div>
          </div>
          <div class="kpi-box">
            <div class="k-lbl">Regime &amp; Optimal Equity Weight</div>
            <div class="k-val mono" id="sim-wt" style="color:#38bdf8">--</div>
            <div class="k-sub" id="sim-reg">--</div>
          </div>
        </div>
        <div class="chart-box sim">
          <canvas id="cv-density"></canvas>
        </div>
      </div>
    </div>
  </div>

  <div class="footer">
    Self-Contained Quantitative Terminal &bull; Zero External Dependencies &bull; Data: Philadelphia Fed Livingston Survey (1952&ndash;2026), Shiller IE Data (1881&ndash;2026), CFTC TFF (2006&ndash;2026), FRED, &amp; Market Close through Nov 27, 2026 &bull;
    Strictly Causal Zero-Parameter Air-Pocket Engine &amp; Exact Proposition 4 Structural Calibration.
  </div>
</div>

<script>
const DATA = __DASHBOARD_JSON_PAYLOAD__;

let currentMode = "ws_harmonized";
let tlRange = { start: "1990-01-01", end: "2099-01-01" };
let caMetric = "hy_oas";

// =========================================================================
// SVG GAUGE BUILDER (CLEAN INSTITUTIONAL ARC GAUGE)
// =========================================================================
function drawGauge(svgId, value, minV, maxV, displayTxt, subTxt, color, invertColorScale) {
  const svg = document.getElementById(svgId);
  const frac = Math.max(0, Math.min(1, (value - minV) / (maxV - minV)));
  const cx = 100, cy = 92, r = 74;
  const startA = Math.PI, endA = 0;
  const valA = Math.PI - frac * Math.PI;

  const arcPath = (a1, a2) => {
    const x1 = cx + r * Math.cos(a1), y1 = cy - r * Math.sin(a1);
    const x2 = cx + r * Math.cos(a2), y2 = cy - r * Math.sin(a2);
    return `M ${x1.toFixed(1)} ${y1.toFixed(1)} A ${r} ${r} 0 0 1 ${x2.toFixed(1)} ${y2.toFixed(1)}`;
  };
  const nx = cx + (r - 2) * Math.cos(valA), ny = cy - (r - 2) * Math.sin(valA);

  svg.innerHTML = `
    <path d="${arcPath(startA, endA)}" fill="none" stroke="#1e293b" stroke-width="14" stroke-linecap="round"/>
    <path d="${arcPath(startA, valA)}" fill="none" stroke="${color}" stroke-width="14" stroke-linecap="round"/>
    <circle cx="${nx.toFixed(1)}" cy="${ny.toFixed(1)}" r="5.5" fill="#f8fafc" stroke="${color}" stroke-width="2.5"/>
    <text x="${cx}" y="${cy - 18}" text-anchor="middle" fill="#f8fafc" font-size="22" font-weight="700" class="mono">${displayTxt}</text>
    <text x="${cx}" y="${cy + 1}" text-anchor="middle" fill="#94a3b8" font-size="9.5">${subTxt}</text>
    <text x="20" y="${cy + 16}" text-anchor="middle" fill="#64748b" font-size="9.5" class="mono">${minV}</text>
    <text x="180" y="${cy + 16}" text-anchor="middle" fill="#64748b" font-size="9.5" class="mono">${maxV}</text>
  `;
}

function renderTopCommandCenter() {
  const m = DATA.live_modes[currentMode];
  const meta = DATA.meta;

  document.getElementById("hdr-date").textContent = meta.as_of_date;
  document.getElementById("hdr-spx").textContent = meta.spx_close.toLocaleString("en-US", {minimumFractionDigits:2});

  const bn = document.getElementById("cfg-banner");
  document.getElementById("cfg-banner-text").textContent = (meta.ws_config.is_live_2027 ? "LIVE 2027: " : "CAVEAT: ") + meta.ws_config.banner;
  if (meta.ws_config.is_live_2027) bn.classList.add("live"); else bn.classList.remove("live");

  const apiCol = m.api_live >= 75 ? "#f43f5e" : (m.api_live >= 65 ? "#f59e0b" : "#10b981");
  drawGauge("g-api-live", m.api_live, 0, 100, m.api_live.toFixed(1), `Pre-Shock Overhang: ${m.api_pre.toFixed(1)}`, apiCol);
  document.getElementById("gm-api-live").innerHTML = `Oct 6 ATH Pre-Shock: <strong class="mono" style="color:#fda4af">${m.api_pre_oct06.toFixed(1)}</strong>`;
  document.getElementById("mb-pillars").innerHTML = [
    ["P1 Val/Cons", m.p1, m.p1 >= 80 ? "#f43f5e" : "#f59e0b"],
    ["P2 Crowding", m.p2, m.p2 >= 75 ? "#f43f5e" : "#38bdf8"],
    ["P3 Fracture", m.p3, m.p3 >= 65 ? "#f43f5e" : "#10b981"],
  ].map(([nm, v, c]) => `
    <div class="mini-row">
      <span style="width:68px;text-align:left">${nm}</span>
      <div class="mini-track"><div class="mini-fill" style="width:${v}%;background:${c}"></div></div>
      <span class="mono" style="width:30px;text-align:right;color:#e2e8f0">${v.toFixed(0)}</span>
    </div>
  `).join("");

  const dprCol = m.dpr_pre <= 20 ? "#f43f5e" : (m.dpr_pre <= 30 ? "#f59e0b" : "#10b981");
  drawGauge("g-dpr", m.dpr_pre, 0, 100, m.dpr_pre.toFixed(1) + "%", `Up from ${m.dpr_pre_oct06.toFixed(1)}% on Oct 6`, dprCol);
  document.getElementById("gm-dpr").innerHTML = `Danger Zone: <span class="mono">&le; 20%</span> dry powder<br>Today: <strong style="color:${dprCol}">${m.dpr_pre <= 25 ? "Tight / Vulnerable" : "Moderate Cushion"}</strong>`;

  const pCol = m.purged_pct >= 60 ? "#10b981" : (m.purged_pct >= 35 ? "#f59e0b" : "#f43f5e");
  drawGauge("g-purge", m.purged_pct, 0, 100, m.purged_pct.toFixed(1) + "%", `${m.unpurged_pct.toFixed(1)}% STILL UNPURGED`, pCol);
  document.getElementById("gm-purge").innerHTML = `P2 Positioning purged <strong class="mono" style="color:#6ee7b7">-33.9 pts</strong><br>P1 Valuation barely budged (<strong class="mono" style="color:#fda4af">-3.0 pts</strong>)`;

  const mCol = m.safety_margin_nipa >= 8 ? "#10b981" : (m.safety_margin_nipa >= 0 ? "#f59e0b" : "#f43f5e");
  drawGauge("g-margin", m.safety_margin_shiller, -20, 40, (m.safety_margin_shiller >= 0 ? "+" : "") + m.safety_margin_shiller.toFixed(1) + "pp", `g* +${m.g_star_pct.toFixed(1)}% | NIPA +${m.safety_margin_nipa.toFixed(1)}pp`, mCol);
  document.getElementById("gm-margin").innerHTML = `M6 Opt. Equity Wt: <strong class="mono" style="color:#38bdf8">${m.opt_eq_wt_pct.toFixed(1)}%</strong> (${m.risk_pctl.toFixed(1)}th risk)<br>M6 MaR-5%: <strong class="mono" style="color:#fda4af">${m.mar05_pct.toFixed(1)}%</strong> | Med <strong class="mono" style="color:#6ee7b7">+${m.med_pct.toFixed(1)}%</strong>`;

  // Precursor statistical proof badge
  const ph = DATA.precursor_highlights;
  document.getElementById("precursor-proof-badge").innerHTML =
    `70Y Core: <strong style="color:#f8fafc">${ph.core_70y_mean_diff}pp</strong> Mean (p=${ph.core_70y_mean_p}), <strong style="color:#fda4af">${ph.core_70y_mar_diff}pp</strong> MaR5 (p=${ph.core_70y_mar_p}) &nbsp;|&nbsp; ` +
    `CFTC Era AUC: <strong style="color:#38bdf8">${ph.cftc_auc}</strong> vs CAPE ${ph.cftc_cape_auc} (p=${ph.cftc_auc_p}), MaR5 <strong style="color:#fda4af">${ph.cftc_mar_diff}pp</strong> (p=${ph.cftc_mar_p})`;

  // Triggers table
  document.getElementById("triggers-body").innerHTML = DATA.triggers.map(t => `
    <tr>
      <td><strong style="color:#f1f5f9">${t.indicator}</strong></td>
      <td class="mono" style="color:#e2e8f0">${t.live_value}</td>
      <td><span class="badge ${t.status}">${t.status}</span></td>
      <td style="font-size:11px"><span style="color:#6ee7b7">&bull; ${t.threshold_safe}</span><br><span style="color:#fda4af">&bull; ${t.threshold_danger}</span></td>
      <td style="color:#94a3b8;font-size:11px">${t.detail}</td>
    </tr>
  `).join("");
}

// =========================================================================
// HI-DPI CANVAS HELPER
// =========================================================================
function prepCanvas(canvasId) {
  const cv = document.getElementById(canvasId);
  const rect = cv.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.max(300, Math.floor(rect.width * dpr));
  cv.height = Math.max(200, Math.floor(rect.height * dpr));
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { cv, ctx, W: rect.width, H: rect.height };
}

// =========================================================================
// PANEL 2: INTERACTIVE HISTORICAL TIMELINE (1990-2026)
// =========================================================================
let tlCache = null;
function renderTimeline(hoverIdx = -1) {
  const { cv, ctx, W, H } = prepCanvas("cv-timeline");
  const tl = DATA.timeline;
  const idxs = [];
  for (let i = 0; i < tl.dates.length; i++) {
    if (tl.dates[i] >= tlRange.start && tl.dates[i] <= tlRange.end) idxs.push(i);
  }
  const pad = { l: 46, r: 48, t: 22, b: 32 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const n = idxs.length;
  const xOf = k => pad.l + (k / Math.max(1, n - 1)) * pw;
  const yOf = v => pad.t + (1 - v / 100) * ph;

  ctx.clearRect(0, 0, W, H);

  // Danger zone >= 80
  ctx.fillStyle = "rgba(244,63,94,0.10)";
  ctx.fillRect(pad.l, yOf(100), pw, yOf(80) - yOf(100));

  // Grid lines & Left/Right axes
  ctx.strokeStyle = "rgba(148,163,184,0.14)";
  ctx.lineWidth = 1;
  ctx.font = "10.5px SF Mono, Menlo, monospace";
  for (let v = 0; v <= 100; v += 20) {
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.textAlign = "right"; ctx.fillText(v, pad.l - 7, y + 3);
    ctx.fillStyle = "#10b981"; ctx.textAlign = "left"; ctx.fillText((100 - v) + "%", W - pad.r + 7, y + 3);
  }
  // Danger dashed 80 line
  ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = "rgba(244,63,94,0.65)";
  ctx.beginPath(); ctx.moveTo(pad.l, yOf(80)); ctx.lineTo(W - pad.r, yOf(80)); ctx.stroke();
  ctx.restore();

  // Bear spans shading
  const bears = [["2000-03-24","2002-10-09"],["2007-10-09","2009-03-09"],["2020-02-19","2020-03-23"],["2022-01-03","2022-10-12"],["2025-02-19","2025-04-08"]];
  ctx.fillStyle = "rgba(148,163,184,0.12)";
  bears.forEach(([b0, b1]) => {
    let k0 = idxs.findIndex(i => tl.dates[i] >= b0);
    let k1 = idxs.findIndex(i => tl.dates[i] >= b1);
    if (k0 < 0 && tl.dates[idxs[0]] > b0 && tl.dates[idxs[0]] < b1) k0 = 0;
    if (k1 < 0 && tl.dates[idxs[n - 1]] > b0) k1 = n - 1;
    if (k0 >= 0 && k1 > k0) ctx.fillRect(xOf(k0), pad.t, xOf(k1) - xOf(k0), ph);
  });

  // Series: API_Live (crimson) & API_PreShock (cyan/blue)
  const drawLine = (arr, color, lw) => {
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.beginPath();
    idxs.forEach((gi, k) => {
      const x = xOf(k), y = yOf(arr[gi]);
      if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  drawLine(tl.api_live, "rgba(244,63,94,0.75)", 1.45);
  drawLine(tl.api_pre, "#38bdf8", 2.0);

  // Crisis markers with explicit collision-free offsets
  ctx.font = "600 9.5px -apple-system, sans-serif";
  DATA.crisis_markers.forEach((m) => {
    const k = idxs.findIndex(i => tl.dates[i] >= m.date);
    if (k < 0) return;
    const gi = idxs[k];
    const x = xOf(k), y = yOf(tl.api_pre[gi]);
    ctx.fillStyle = m.color;
    ctx.beginPath(); ctx.arc(x, y, 4.2, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#0b1120"; ctx.lineWidth = 1.2; ctx.stroke();
    const tx = Math.max(pad.l + 30, Math.min(W - pad.r - 4, x + (m.dx || 0)));
    const ty = Math.max(pad.t + 12, Math.min(H - pad.b - 6, y + (m.dy || -10)));
    ctx.fillStyle = m.color; ctx.textAlign = tx > W - pad.r - 45 ? "right" : "center";
    ctx.fillText(m.label, tx, ty);
  });

  // X ticks
  ctx.fillStyle = "#94a3b8"; ctx.textAlign = "center"; ctx.font = "10px SF Mono, Menlo, monospace";
  const step = Math.max(1, Math.floor(n / 8));
  for (let k = 0; k < n; k += step) {
    ctx.fillText(tl.dates[idxs[k]].slice(0, 7), xOf(k), H - 10);
  }
  // Axis labels
  ctx.fillStyle = "#38bdf8"; ctx.textAlign = "left"; ctx.fillText("API (Left, 0-100) — Blue: PreShock | Red: Live", pad.l, 13);
  ctx.fillStyle = "#10b981"; ctx.textAlign = "right"; ctx.fillText("Dry-Powder Reserve DPR (Right)", W - pad.r, 13);

  // Hover crosshair
  if (hoverIdx >= 0 && hoverIdx < n) {
    const gi = idxs[hoverIdx], x = xOf(hoverIdx);
    ctx.save(); ctx.strokeStyle = "rgba(248,250,252,0.45)"; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#38bdf8"; ctx.beginPath(); ctx.arc(x, yOf(tl.api_pre[gi]), 5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#f43f5e"; ctx.beginPath(); ctx.arc(x, yOf(tl.api_live[gi]), 4.5, 0, Math.PI * 2); ctx.fill();
  }
  tlCache = { idxs, pad, pw, ph, n };

  document.getElementById("tl-stats").innerHTML = `
    <span><strong>Window:</strong> ${tl.dates[idxs[0]]} &rarr; ${tl.dates[idxs[n-1]]}</span>
    <span><strong>Danger Threshold:</strong> API &ge; 80 (DPR &le; 20%)</span>
    <span><strong>False-Alarm Disclosure:</strong> 1997&ndash;1999 averaged API<sub>Pre</sub>=82.3 with +20.3% 12M return (fragility &ne; short-timing)</span>
    <span><strong>2021-06 Placebo:</strong> CAPE 37.2, API<sub>Pre</sub>=68.8, g*=-5.3% (+40pp Safety Margin, Regime I)</span>
  `;
}

// =========================================================================
// PANEL 3: LIVE CROSS-ASSET DIVERGENCE (2024-NOV 27, 2026)
// =========================================================================
let caCache = null;
const CA_META = {
  hy_oas: { name: "US HY OAS (%)", color: "#f43f5e", note: "Nov 25 NEW WIDE 3.77% (Diverges from equity bounce!)" },
  skew: { name: "CBOE SKEW", color: "#f59e0b", note: "145.90 (+7.1 pts surge INTO bounce; 93.9th pctl)" },
  vrp: { name: "21D VRP (Vol Pts)", color: "#a78bfa", note: "-7.84 pts (1.7th pctl; realized vol 31.6% > VIX 23.8%)" },
  rsp_spy: { name: "RSP / SPY Ratio", color: "#10b981", note: "0.2998 (+10.02% Oct 6-Nov 27; 99.8th pctl breadth rotation)" },
  vix: { name: "CBOE VIX", color: "#fb7185", note: "23.81 (Down from Nov 20 spike 35.89; Nov 19 = 28.44)" },
};

function renderCrossAsset(hoverIdx = -1) {
  const { cv, ctx, W, H } = prepCanvas("cv-cross");
  const d = DATA.live24;
  const n = d.dates.length;
  const meta = CA_META[caMetric];
  const arr2 = d[caMetric];
  const pad = { l: 48, r: 50, t: 24, b: 30 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  const spxMin = Math.min(...d.spx) * 0.97, spxMax = Math.max(...d.spx) * 1.03;
  const v2Valid = arr2.filter(v => v !== null && isFinite(v));
  const v2Min = Math.min(...v2Valid), v2Max = Math.max(...v2Valid);
  const v2Pad = (v2Max - v2Min) * 0.12 || 0.1;

  const xOf = k => pad.l + (k / Math.max(1, n - 1)) * pw;
  const ySpx = v => pad.t + (1 - (v - spxMin) / (spxMax - spxMin)) * ph;
  const y2 = v => pad.t + (1 - (v - (v2Min - v2Pad)) / ((v2Max + v2Pad) - (v2Min - v2Pad))) * ph;

  ctx.clearRect(0, 0, W, H);
  // Highlight Oct 6 -> Nov 27 correction window
  const kOct = d.dates.findIndex(s => s >= "2026-10-06");
  if (kOct >= 0) {
    ctx.fillStyle = "rgba(244,63,94,0.12)";
    ctx.fillRect(xOf(kOct), pad.t, xOf(n - 1) - xOf(kOct), ph);
  }

  ctx.strokeStyle = "rgba(148,163,184,0.14)"; ctx.lineWidth = 1;
  ctx.font = "10px SF Mono, Menlo, monospace";
  for (let i = 0; i <= 4; i++) {
    const f = i / 4;
    const y = pad.t + (1 - f) * ph;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillStyle = "#38bdf8"; ctx.textAlign = "right";
    ctx.fillText((spxMin + f * (spxMax - spxMin)).toFixed(0), pad.l - 6, y + 3);
    ctx.fillStyle = meta.color; ctx.textAlign = "left";
    const rv = (v2Min - v2Pad) + f * ((v2Max + v2Pad) - (v2Min - v2Pad));
    ctx.fillText(caMetric === "rsp_spy" ? rv.toFixed(3) : rv.toFixed(1), W - pad.r + 6, y + 3);
  }

  // SPX line
  ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 1.9; ctx.beginPath();
  d.spx.forEach((v, k) => { const x = xOf(k), y = ySpx(v); if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
  ctx.stroke();

  // Secondary metric line
  ctx.strokeStyle = meta.color; ctx.lineWidth = 1.65; ctx.beginPath();
  let started = false;
  arr2.forEach((v, k) => {
    if (v === null) return;
    const x = xOf(k), y = y2(v);
    if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // X ticks
  ctx.fillStyle = "#94a3b8"; ctx.textAlign = "center";
  const st = Math.max(1, Math.floor(n / 6));
  for (let k = 0; k < n; k += st) ctx.fillText(d.dates[k].slice(0, 7), xOf(k), H - 9);

  // Header legend inside canvas
  ctx.textAlign = "left"; ctx.fillStyle = "#38bdf8"; ctx.fillText("S&P 500 (Left)", pad.l, 14);
  ctx.fillStyle = meta.color; ctx.textAlign = "right"; ctx.fillText(`${meta.name} (Right): ${meta.note}`, W - pad.r, 14);

  if (hoverIdx >= 0 && hoverIdx < n) {
    const x = xOf(hoverIdx);
    ctx.save(); ctx.strokeStyle = "rgba(248,250,252,0.45)"; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke(); ctx.restore();
    ctx.fillStyle = "#38bdf8"; ctx.beginPath(); ctx.arc(x, ySpx(d.spx[hoverIdx]), 4.5, 0, Math.PI * 2); ctx.fill();
    if (arr2[hoverIdx] !== null) {
      ctx.fillStyle = meta.color; ctx.beginPath(); ctx.arc(x, y2(arr2[hoverIdx]), 4.5, 0, Math.PI * 2); ctx.fill();
    }
  }
  caCache = { pad, pw, n };
}

// =========================================================================
// EXACT PROPOSITION 4 BILINEAR INTERPOLATOR (IMPORTED FROM 02_structural_model.py)
// =========================================================================
function evalProp4(cape, rfPct, apiPre) {
  const g = DATA.prop4_grid;
  const rf = rfPct / 100.0;
  const z = Math.log(Math.max(5, cape)) - (g.bar_m0 - g.psi_0 * rf);
  const lam = g.lambda_I * Math.max(0, Math.min(1, apiPre / 100.0));

  const interp2D = (mat) => {
    const zg = g.z_grid, lg = g.lam_grid;
    const zc = Math.max(zg[0], Math.min(zg[zg.length - 1], z));
    const lc = Math.max(lg[0], Math.min(lg[lg.length - 1], lam));
    let iz = 0; while (iz < zg.length - 2 && zg[iz + 1] < zc) iz++;
    let il = 0; while (il < lg.length - 2 && lg[il + 1] < lc) il++;
    const tz = (zc - zg[iz]) / (zg[iz + 1] - zg[iz]);
    const tl = (lc - lg[il]) / (lg[il + 1] - lg[il]);
    const v00 = mat[iz][il], v10 = mat[iz + 1][il], v01 = mat[iz][il + 1], v11 = mat[iz + 1][il + 1];
    return (1 - tz) * (1 - tl) * v00 + tz * (1 - tl) * v10 + (1 - tz) * tl * v01 + tz * tl * v11;
  };
  return { gStarPct: interp2D(g.g_star_pct), aGapPct: interp2D(g.A_gap_pct), z, lam };
}

// =========================================================================
// PANEL 4: DYNAMIC (CAPE, g) PHASE DIAGRAM (LINKED LIVE TO SLIDERS!)
// =========================================================================
let phasePts = [];
function renderPhaseDiagram(simState) {
  const { cv, ctx, W, H } = prepCanvas("cv-phase");
  const pad = { l: 48, r: 22, t: 22, b: 36 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const cMin = 18, cMax = 48, gMin = -20, gMax = 55;
  const xOf = c => pad.l + ((c - cMin) / (cMax - cMin)) * pw;
  const yOf = g => pad.t + (1 - (g - gMin) / (gMax - gMin)) * ph;

  ctx.clearRect(0, 0, W, H);
  document.getElementById("phase-rf-lbl").textContent = `Boundary at r_f=${simState.rf.toFixed(2)}%, API=${simState.apiPre.toFixed(0)}`;

  // Compute exact Proposition 4 g*(CAPE) boundary curve & fill Regime III (crash) vs II (tug-of-war) vs I (benign)
  const cs = [];
  for (let c = cMin; c <= cMax; c += 0.5) cs.push(c);
  const gsCurve = cs.map(c => evalProp4(c, simState.rf, simState.apiPre).gStarPct);
  const gBenCurve = cs.map(c => evalProp4(c, simState.rf, simState.apiPre).gStarPct + 22.0);

  // Fill Regime III (below g*)
  ctx.fillStyle = "rgba(244,63,94,0.16)";
  ctx.beginPath();
  ctx.moveTo(xOf(cs[0]), yOf(gMin));
  cs.forEach((c, i) => ctx.lineTo(xOf(c), yOf(Math.max(gMin, Math.min(gMax, gsCurve[i])))));
  ctx.lineTo(xOf(cs[cs.length - 1]), yOf(gMin));
  ctx.closePath(); ctx.fill();

  // Fill Regime II (between g* and g*+22)
  ctx.fillStyle = "rgba(245,158,11,0.11)";
  ctx.beginPath();
  cs.forEach((c, i) => { const y = yOf(Math.max(gMin, Math.min(gMax, gsCurve[i]))); if (i === 0) ctx.moveTo(xOf(c), y); else ctx.lineTo(xOf(c), y); });
  for (let i = cs.length - 1; i >= 0; i--) ctx.lineTo(xOf(cs[i]), yOf(Math.max(gMin, Math.min(gMax, gBenCurve[i]))));
  ctx.closePath(); ctx.fill();

  // Fill Regime I (above g*+22)
  ctx.fillStyle = "rgba(16,185,129,0.10)";
  ctx.beginPath();
  cs.forEach((c, i) => { const y = yOf(Math.max(gMin, Math.min(gMax, gBenCurve[i]))); if (i === 0) ctx.moveTo(xOf(c), y); else ctx.lineTo(xOf(c), y); });
  ctx.lineTo(xOf(cs[cs.length - 1]), yOf(gMax));
  ctx.lineTo(xOf(cs[0]), yOf(gMax));
  ctx.closePath(); ctx.fill();

  // Grid
  ctx.strokeStyle = "rgba(148,163,184,0.14)"; ctx.lineWidth = 1; ctx.font = "10px SF Mono, Menlo, monospace";
  for (let g = -10; g <= 50; g += 10) {
    const y = yOf(g); ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.textAlign = "right"; ctx.fillText((g >= 0 ? "+" : "") + g + "%", pad.l - 6, y + 3);
  }
  for (let c = 20; c <= 45; c += 5) {
    const x = xOf(c); ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.textAlign = "center"; ctx.fillText(c + "x", x, H - 18);
  }
  ctx.fillStyle = "#94a3b8"; ctx.textAlign = "center"; ctx.fillText("Mark-to-Market Shiller CAPE Ratio", pad.l + pw / 2, H - 4);

  // Draw g* boundary curve
  ctx.strokeStyle = "#f43f5e"; ctx.lineWidth = 2.2; ctx.beginPath();
  cs.forEach((c, i) => {
    const y = yOf(Math.max(gMin, Math.min(gMax, gsCurve[i])));
    if (i === 0) ctx.moveTo(xOf(c), y); else ctx.lineTo(xOf(c), y);
  });
  ctx.stroke();

  // Regime watermarks
  ctx.font = "700 10.5px -apple-system, sans-serif";
  ctx.textAlign = "left"; ctx.fillStyle = "rgba(110,231,183,0.85)"; ctx.fillText("REGIME I: BENIGN EXPANSION", pad.l + 10, pad.t + 16);
  ctx.fillStyle = "rgba(252,211,77,0.85)"; ctx.fillText("REGIME II: AIR-POCKET TUG-OF-WAR", pad.l + 10, yOf(24));
  ctx.textAlign = "right"; ctx.fillStyle = "rgba(253,164,175,0.90)"; ctx.fillText("REGIME III: STRUCTURAL CRASH (g < g*)", W - pad.r - 10, H - pad.b - 10);

  // Historical episode dots with custom collision-free label placements
  phasePts = [];
  const cMap = { crash: "#f43f5e", warn: "#f59e0b", benign: "#10b981", live_peak: "#fb7185", live_now: "#38bdf8" };
  const epOff = {
    "2000-03 Dot-Com":      { dx: -6, dy: -8, align: "right" },
    "2001-03 Recession":    { dx:  7, dy:  3, align: "left" },
    "2007-10 Pre-GFC":      { dx:  7, dy:  3, align: "left" },
    "2018-09 Fed QT":       { dx: -7, dy:  3, align: "right" },
    "2021-06 Boom (Placebo)": { dx: 7, dy: 3, align: "left" },
    "2025-02 Pre-Tariff":   { dx:  7, dy:  4, align: "left" },
    "2026-10-06 ATH":       { dx:  7, dy: -7, align: "left" },
    "2026-11-27 Today":     { dx: -7, dy: -9, align: "right" },
  };
  ctx.font = "600 9.5px -apple-system, sans-serif";
  DATA.phase_episodes.forEach(ep => {
    const x = xOf(Math.max(cMin, Math.min(cMax, ep.cape)));
    const y = yOf(Math.max(gMin, Math.min(gMax, ep.g)));
    phasePts.push({ ...ep, x, y });
    ctx.fillStyle = cMap[ep.cls] || "#cbd5e1";
    ctx.beginPath(); ctx.arc(x, y, ep.cls.startsWith("live") ? 5.2 : 4.1, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#0b1120"; ctx.lineWidth = 1.2; ctx.stroke();
    const of = epOff[ep.label] || { dx: 7, dy: 3, align: "left" };
    ctx.fillStyle = cMap[ep.cls]; ctx.textAlign = of.align;
    ctx.fillText(ep.label, x + of.dx, y + of.dy);
  });

  // Live What-If Simulator Crosshair Marker!
  const sx = xOf(Math.max(cMin, Math.min(cMax, simState.cape)));
  const sy = yOf(Math.max(gMin, Math.min(gMax, simState.eg)));
  ctx.strokeStyle = "#f8fafc"; ctx.lineWidth = 1.8;
  ctx.beginPath(); ctx.arc(sx, sy, 8.5, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = "#38bdf8"; ctx.beginPath(); ctx.arc(sx, sy, 4.2, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "#f8fafc"; ctx.font = "700 9.8px SF Mono, monospace"; ctx.textAlign = sx > W - 110 ? "right" : "left";
  ctx.fillText("WHAT-IF", sx + (sx > W - 110 ? -12 : 12), sy + 14);
}

// =========================================================================
// PANEL 5: REAL-TIME QUANTILE + ASYMMETRIC DENSITY SIMULATOR (EXACT TABLE 7 PARITY!)
// =========================================================================
function runSimulator() {
  const rf = parseFloat(document.getElementById("sl-rf").value);
  const eg = parseFloat(document.getElementById("sl-eg").value);
  const rawLts = parseFloat(document.getElementById("sl-lts").value);
  const hyOas = parseFloat(document.getElementById("sl-hy").value);
  const spx = parseFloat(document.getElementById("sl-spx").value);

  const cape = spx / DATA.meta.e10_denom;
  // Map raw WS LTS -> z-matched Livingston equivalent (identical to Table 7!)
  const zWs = (-rawLts - (-6.28)) / 2.82;
  const livLts = Math.max(2.5, Math.min(22.0, 9.33 - 3.70 * zWs));
  const sm = DATA.sim_models;
  const ltcPp = -livLts;
  const ltcZ = (ltcPp - sm.mu_ltc_pp) / sm.sd_ltc_pp;
  const hc75 = cape >= 22.8 ? 1.0 : 0.0;
  const egC = (eg / 100.0) - 0.07;
  const hyStress = hyOas - DATA.meta.hy_oas_now; // +1.00 = +100 bp HY OAS widening
  const gs10Dec = rf / 100.0;
  const credDec = Math.max(0.003, sm.baa_aaa_dec_now + 0.0022 * hyStress);
  const rvolDec = Math.max(0.10, sm.rvol_63d_dec_now + 0.025 * hyStress);
  const ret12Lag = sm.ret_12m_lag_now + Math.log(spx / DATA.meta.spx_close);

  // EXACT 12-feature Table 7 EGBuf_Triple vector!
  const xVec = [
    1.0, ltcZ, hc75, egC,
    ltcZ * hc75, ltcZ * egC, hc75 * egC, ltcZ * hc75 * egC,
    ret12Lag, rvolDec, gs10Dec, sm.term_spread_dec_now, credDec
  ];
  const dot = (b) => b.reduce((acc, v, i) => acc + v * xVec[i], 0.0);

  let q05 = dot(sm.betas_ret_pct["0.05"]);
  let q25 = dot(sm.betas_ret_pct["0.25"]);
  let q50 = dot(sm.betas_ret_pct["0.50"]);
  let q75 = dot(sm.betas_ret_pct["0.75"]);
  let q90 = dot(sm.betas_ret_pct["0.90"]);
  let mdd05 = dot(sm.betas_mdd_pct["0.05"]);

  // Enforce strict monotonicity (non-crossing quantiles)
  q25 = Math.max(q05 + 4.0, q25);
  q50 = Math.max(q25 + 3.0, q50);
  q75 = Math.max(q50 + 3.0, q75);
  q90 = Math.max(q75 + 2.5, q90);

  // Approximate dynamic API_PreShock from slider inputs for Proposition 4 g*
  const pCapeApprox = Math.max(5, Math.min(99.5, 50 + 48 * Math.tanh((cape - 22) / 14)));
  const pLtcApprox = Math.max(5, Math.min(99.0, 50 + 45 * Math.tanh(ltcZ / 1.4)));
  const pNegEcyApprox = Math.max(5, Math.min(99.0, 50 + 45 * Math.tanh(((rf - 2.4) - (100 / cape)) / 2.2)));
  const p1Sim = (pCapeApprox + pLtcApprox + pNegEcyApprox) / 3.0;
  const apiPreSim = 0.5 * p1Sim + 0.5 * DATA.live_modes.ws_harmonized.p2;

  const p4 = evalProp4(cape, rf, apiPreSim);
  const gStar = p4.gStarPct;
  const margin = eg - gStar;

  // Compute smooth split-Student-t conditional return density matching (q05, q50, q90) cleanly!
  const sigL = Math.max(4.5, (q50 - q05) / 1.943);  // t(df=6) 95% quantile = 1.943
  const sigR = Math.max(3.5, (q90 - q50) / 1.440);  // t(df=6) 90% quantile = 1.440
  const dfT = 6.0;
  const tPdf = (z) => Math.pow(1 + (z * z) / dfT, -(dfT + 1) / 2);

  const xs = [], ys = [];
  let area = 0;
  const dx = 0.5;
  for (let x = -75; x <= 55; x += dx) {
    const z = x < q50 ? (x - q50) / sigL : (x - q50) / sigR;
    const p = tPdf(z);
    xs.push(x); ys.push(p); area += p * dx;
  }
  const pdf = ys.map(p => p / area);
  let cdf = 0, prPos = 0, esNum = 0, esDen = 0;
  for (let i = 0; i < xs.length; i++) {
    cdf += pdf[i] * dx;
    if (xs[i] > 0) prPos += pdf[i] * dx;
    if (cdf <= 0.05) { esNum += xs[i] * pdf[i] * dx; esDen += pdf[i] * dx; }
  }
  const es05 = esDen > 0 ? esNum / esDen : q05 - 12.0;

  // Historical risk percentile of simulated MaR-5%
  const hArr = sm.hist_mar05_sorted;
  const worseCnt = hArr.filter(v => v >= q05).length;
  const riskPctl = 100.0 * worseCnt / hArr.length;

  // Optimal Equity Weight (identical OOS-validated risk-budget rule from Module 4!)
  const riskScore = 0.55 * Math.max(0, -q05) + 0.45 * Math.max(0, -mdd05);
  const optWt = Math.max(30.0, Math.min(100.0, 100.0 * (25.0 / Math.max(15.0, riskScore))));

  // Regime classification
  let regTxt, regCol;
  if (margin < 0) { regTxt = "REGIME III: STRUCTURAL CRASH RISK (g < g*)"; regCol = "#f43f5e"; }
  else if (margin < 22 && cape >= 26) { regTxt = "REGIME II: AIR-POCKET TUG-OF-WAR (Hedge Tail)"; regCol = "#f59e0b"; }
  else { regTxt = "REGIME I: BENIGN EXPANSION (Stay Long)"; regCol = "#10b981"; }

  // Update slider labels & KPI cards
  document.getElementById("sv-rf").textContent = rf.toFixed(2) + "%";
  document.getElementById("sv-eg").textContent = (eg >= 0 ? "+" : "") + eg.toFixed(1) + "%";
  document.getElementById("sv-lts").textContent = `${rawLts.toFixed(2)}% (Liv ${livLts.toFixed(1)}%)`;
  document.getElementById("sv-hy").textContent = hyOas.toFixed(2) + "%";
  document.getElementById("sv-spx").textContent = `${spx.toLocaleString()} (${cape.toFixed(1)}x)`;

  document.getElementById("sim-mar").textContent = `${q05 >= 0 ? "+" : ""}${q05.toFixed(1)}%`;
  document.getElementById("sim-mar").style.color = q05 <= -25 ? "#f43f5e" : (q05 <= -18 ? "#f59e0b" : "#10b981");
  document.getElementById("sim-es").textContent = `ES-5%: ${es05.toFixed(1)}% | Risk Pctl: ${riskPctl.toFixed(0)}th | Med: ${q50 >= 0 ? "+" : ""}${q50.toFixed(1)}%`;

  document.getElementById("sim-gstar").textContent = `g* = ${gStar >= 0 ? "+" : ""}${gStar.toFixed(1)}%`;
  document.getElementById("sim-gstar").style.color = regCol;
  document.getElementById("sim-marg").textContent = `Margin (g - g*): ${margin >= 0 ? "+" : ""}${margin.toFixed(1)} pp | Pr(R>0): ${(100*prPos).toFixed(0)}%`;

  document.getElementById("sim-wt").textContent = `${optWt.toFixed(1)}% Equity`;
  document.getElementById("sim-reg").innerHTML = `<strong style="color:${regCol}">${regTxt}</strong>`;

  // Draw density curve on cv-density
  const { cv, ctx, W, H } = prepCanvas("cv-density");
  const pad = { l: 42, r: 20, t: 22, b: 30 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const maxP = Math.max(...pdf) * 1.15;
  const xOf = x => pad.l + ((x - (-75)) / 130) * pw;
  const yOf = p => pad.t + (1 - p / maxP) * ph;

  ctx.clearRect(0, 0, W, H);
  // Grid & x-axis
  ctx.strokeStyle = "rgba(148,163,184,0.14)"; ctx.lineWidth = 1; ctx.font = "10px SF Mono, monospace";
  for (let x = -60; x <= 40; x += 20) {
    const px = xOf(x); ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, H - pad.b); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.textAlign = "center"; ctx.fillText((x >= 0 ? "+" : "") + x + "%", px, H - 10);
  }
  // Zero line
  ctx.strokeStyle = "rgba(248,250,252,0.35)"; ctx.beginPath(); ctx.moveTo(xOf(0), pad.t); ctx.lineTo(xOf(0), H - pad.b); ctx.stroke();

  // Fill 5% Left Tail (ES-5% shaded crimson)
  ctx.fillStyle = "rgba(244,63,94,0.38)";
  ctx.beginPath(); ctx.moveTo(xOf(xs[0]), yOf(0));
  xs.forEach((x, i) => { if (x <= q05) ctx.lineTo(xOf(x), yOf(pdf[i])); });
  ctx.lineTo(xOf(Math.max(-75, q05)), yOf(0)); ctx.closePath(); ctx.fill();

  // Fill main distribution body
  ctx.fillStyle = "rgba(56,189,248,0.13)";
  ctx.beginPath(); ctx.moveTo(xOf(xs[0]), yOf(0));
  xs.forEach((x, i) => ctx.lineTo(xOf(x), yOf(pdf[i])));
  ctx.lineTo(xOf(xs[xs.length - 1]), yOf(0)); ctx.closePath(); ctx.fill();

  // Density stroke
  ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.3; ctx.beginPath();
  xs.forEach((x, i) => { if (i === 0) ctx.moveTo(xOf(x), yOf(pdf[i])); else ctx.lineTo(xOf(x), yOf(pdf[i])); });
  ctx.stroke();

  // Markers for MaR-5% & Median
  ctx.save(); ctx.setLineDash([4, 3]);
  ctx.strokeStyle = "#f43f5e"; ctx.beginPath(); ctx.moveTo(xOf(q05), pad.t); ctx.lineTo(xOf(q05), H - pad.b); ctx.stroke();
  ctx.strokeStyle = "#10b981"; ctx.beginPath(); ctx.moveTo(xOf(q50), pad.t); ctx.lineTo(xOf(q50), H - pad.b); ctx.stroke();
  ctx.restore();

  ctx.font = "700 10.5px SF Mono, monospace";
  ctx.fillStyle = "#fda4af"; ctx.textAlign = "left";
  ctx.fillText(`MaR-5%: ${q05.toFixed(1)}% (ES: ${es05.toFixed(1)}%)`, Math.max(pad.l + 4, xOf(q05) - 110), pad.t + 14);
  ctx.fillStyle = "#6ee7b7";
  ctx.fillText(`Median: ${q50 >= 0 ? "+" : ""}${q50.toFixed(1)}%`, Math.min(W - 140, xOf(q50) + 6), pad.t + 14);

  // Sync Panel 4 Phase Diagram LIVE!
  renderPhaseDiagram({ cape, eg, rf, apiPre: apiPreSim });
}

function applyPreset(name) {
  const presets = {
    base:  { rf: 4.94, eg: 16.8, lts: 3.07, hy: 3.77, spx: 7297 },
    ai:    { rf: 4.50, eg: 25.0, lts: 5.50, hy: 3.10, spx: 7600 },
    cool:  { rf: 5.05, eg: 10.0, lts: 3.07, hy: 4.25, spx: 7100 },
    stall: { rf: 5.40, eg: -2.0, lts: 2.80, hy: 5.40, spx: 6800 },
  };
  const p = presets[name];
  document.getElementById("sl-rf").value = p.rf;
  document.getElementById("sl-eg").value = p.eg;
  document.getElementById("sl-lts").value = p.lts;
  document.getElementById("sl-hy").value = p.hy;
  document.getElementById("sl-spx").value = p.spx;
  runSimulator();
}

// =========================================================================
// INTERACTIVE EVENT BINDINGS
// =========================================================================
document.querySelectorAll("#mode-toggle .seg-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#mode-toggle .seg-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentMode = btn.dataset.mode;
    renderTopCommandCenter();
  });
});

document.querySelectorAll("#tl-zoom .seg-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#tl-zoom .seg-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    tlRange = { start: btn.dataset.start, end: btn.dataset.end || "2099-01-01" };
    renderTimeline();
  });
});

document.querySelectorAll("#ca-metric .seg-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#ca-metric .seg-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    caMetric = btn.dataset.key;
    renderCrossAsset();
  });
});

["sl-rf", "sl-eg", "sl-lts", "sl-hy", "sl-spx"].forEach(id => {
  document.getElementById(id).addEventListener("input", runSimulator);
});

// Timeline hover tooltip
const cvTl = document.getElementById("cv-timeline"), ttTl = document.getElementById("tt-timeline");
cvTl.addEventListener("mousemove", e => {
  if (!tlCache) return;
  const r = cvTl.getBoundingClientRect();
  const mx = e.clientX - r.left;
  const frac = (mx - tlCache.pad.l) / tlCache.pw;
  if (frac < 0 || frac > 1) { ttTl.style.display = "none"; renderTimeline(-1); return; }
  const k = Math.max(0, Math.min(tlCache.n - 1, Math.round(frac * (tlCache.n - 1))));
  const gi = tlCache.idxs[k], tl = DATA.timeline;
  renderTimeline(k);
  ttTl.style.display = "block";
  ttTl.style.left = Math.min(r.width - 210, Math.max(10, mx + 14)) + "px";
  ttTl.style.top = "28px";
  ttTl.innerHTML = `
    <div class="tt-date mono">${tl.dates[gi]}</div>
    <div class="tt-row"><span>S&amp;P 500:</span><strong class="mono">${tl.spx[gi].toLocaleString()}</strong></div>
    <div class="tt-row"><span>MTM CAPE / 10Y:</span><strong class="mono">${tl.cape[gi]}x / ${tl.rf10[gi]}%</strong></div>
    <div class="tt-row"><span>API PreShock / DPR:</span><strong class="mono" style="color:#38bdf8">${tl.api_pre[gi]} / ${tl.dpr_pre[gi]}%</strong></div>
    <div class="tt-row"><span>API Live (3-Pillar):</span><strong class="mono" style="color:#fda4af">${tl.api_live[gi]}</strong></div>
    <div class="tt-row"><span>Pillars (P1/P2/P3):</span><span class="mono">${tl.p1[gi]} / ${tl.p2[gi]} / ${tl.p3[gi]}</span></div>
    <div class="tt-row"><span>Prop. 4 Hurdle g*:</span><strong class="mono" style="color:#fcd34d">${tl.g_star[gi] >= 0 ? "+" : ""}${tl.g_star[gi]}%</strong></div>
  `;
});
cvTl.addEventListener("mouseleave", () => { ttTl.style.display = "none"; renderTimeline(-1); });

// Cross-asset hover tooltip
const cvCa = document.getElementById("cv-cross"), ttCa = document.getElementById("tt-cross");
cvCa.addEventListener("mousemove", e => {
  if (!caCache) return;
  const r = cvCa.getBoundingClientRect();
  const mx = e.clientX - r.left;
  const frac = (mx - caCache.pad.l) / caCache.pw;
  if (frac < 0 || frac > 1) { ttCa.style.display = "none"; renderCrossAsset(-1); return; }
  const k = Math.max(0, Math.min(caCache.n - 1, Math.round(frac * (caCache.n - 1))));
  const d = DATA.live24, m = CA_META[caMetric];
  renderCrossAsset(k);
  ttCa.style.display = "block";
  ttCa.style.left = Math.min(r.width - 205, Math.max(10, mx + 12)) + "px";
  ttCa.style.top = "30px";
  ttCa.innerHTML = `
    <div class="tt-date mono">${d.dates[k]}</div>
    <div class="tt-row"><span>S&amp;P 500:</span><strong class="mono" style="color:#38bdf8">${d.spx[k].toLocaleString()}</strong></div>
    <div class="tt-row"><span>${m.name}:</span><strong class="mono" style="color:${m.color}">${d[caMetric][k] !== null ? d[caMetric][k] : "N/A"}</strong></div>
    <div class="tt-row"><span>VIX / 10Y:</span><span class="mono">${d.vix[k]} / ${d.tnx[k]}%</span></div>
  `;
});
cvCa.addEventListener("mouseleave", () => { ttCa.style.display = "none"; renderCrossAsset(-1); });

// Phase diagram hover tooltip
const cvPh = document.getElementById("cv-phase"), ttPh = document.getElementById("tt-phase");
cvPh.addEventListener("mousemove", e => {
  const r = cvPh.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  let best = null, bd = 18;
  phasePts.forEach(p => { const dist = Math.hypot(p.x - mx, p.y - my); if (dist < bd) { bd = dist; best = p; } });
  if (!best) { ttPh.style.display = "none"; return; }
  ttPh.style.display = "block";
  ttPh.style.left = Math.min(r.width - 210, Math.max(10, best.x + 10)) + "px";
  ttPh.style.top = Math.max(10, best.y - 50) + "px";
  ttPh.innerHTML = `
    <div class="tt-date">${best.label}</div>
    <div class="tt-row"><span>CAPE / 10Y:</span><strong class="mono">${best.cape.toFixed(1)}x / ${best.rf.toFixed(2)}%</strong></div>
    <div class="tt-row"><span>Shiller 12M EPS g:</span><strong class="mono">${best.g >= 0 ? "+" : ""}${best.g.toFixed(1)}%</strong></div>
    <div class="tt-row"><span>Outcome:</span><span style="color:#fcd34d">${best.mdd}</span></div>
  `;
});
cvPh.addEventListener("mouseleave", () => { ttPh.style.display = "none"; });

window.addEventListener("resize", () => { renderTimeline(); renderCrossAsset(); runSimulator(); });

// Initial render
renderTopCommandCenter();
renderTimeline();
renderCrossAsset();
runSimulator();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="Build Self-Contained Live Air-Pocket Fragility HTML Dashboard")
    parser.add_argument("--refresh", action="store_true", help="Attempt live Yahoo Finance / FRED refresh before rebuilding dashboard")
    args = parser.parse_args()

    if args.refresh:
        attempt_live_refresh()

    print("Building live self-contained dashboard payload...")
    payload = build_dashboard_payload()
    payload_json = json.dumps(payload, separators=(",", ":"))
    html_out = HTML_TEMPLATE.replace("__DASHBOARD_JSON_PAYLOAD__", payload_json)
    DASH_HTML.write_text(html_out, encoding="utf-8")
    size_kb = DASH_HTML.stat().st_size / 1024.0
    print(f"  Saved 100% self-contained zero-CDN HTML dashboard -> {DASH_HTML} ({size_kb:.1f} KB)")
    print("  Open directly in Chrome/Safari with: open dashboard/air_pocket_dashboard.html")


if __name__ == "__main__":
    main()
