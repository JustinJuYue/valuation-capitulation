#!/usr/bin/env python3
"""
10_challenger_bull_model.py
==============================================================================
Independent Quantitative Hedge Fund Chief Strategist & Skeptical Macro-Econometrician
ADVERSARIAL COUNTER-MODEL & OUT-OF-SAMPLE HORSE-RACE SUITE

Tests the "Earnings Supercycle / Post-Washout Mid-Cycle Reset" counter-hypothesis
head-to-head against the "Valuation Capitulation & Left-Tail Fragility" thesis
for the late-November 2026 US equity market (as of November 28, 2026).

MODULES:
  TEST 1: Exact Daily Event Study of "Sharp Autumn Pullback + VIX Spike + Strong
          Bounce" Regimes (1928-2026, market_daily.parquet + causal macro states).
          Partitions washout V-bottoms vs. second-leg >=20% bear-market traps by
          CAPE, trailing & realized earnings growth, credit spreads, 10Y yields,
          and pre-pullback forecast dispersion.
  TEST 2: High-CAPE Earnings Supercycle Survival Analysis (1881-2026 Shiller Monthly).
          Quantifies survival durations, post-threshold gains, cost of early CAPE
          shorting, and the exact empirical "Earnings Deceleration Cliff" when
          high-CAPE booming earnings (>+15%) roll over (<+5% / <0%).
  TEST 3: Formal Strictly Expanding-Window Out-of-Sample Horse Race (1980:H1-2025:H1,
          N_OOS=91, strict zero-overlap cutoff s <= t - 2) comparing:
            - Bench_Hist: Historical expanding quantiles/density
            - Bench_CAPE: CAPE-Only
            - Model_A_Fragility: Valuation Capitulation & Left-Tail Fragility
            - Model_B_BullChallenger: Earnings Momentum + Vol-Washout + Credit/Rate Reset
            - Model_B_WashoutPlus: Model B + Drawdown & Vol-Spike Reversal
            - Model_C_Parametric: Unified Fragility x Earnings Cushion x Credit/Rate
            - Model_C_Ensemble: Strictly causal 50/50 OOS combination of A + B
          Evaluates: Quantile pinball losses (tau=0.05, 0.10, 0.50, 0.90) on 12M
          returns & 12M MaxDD; ABG Skewed-t Log-Predictive Density Scores (full &
          left-tail) and CRPS; Pairwise Diebold-Mariano HAC tests (A vs B, C vs A,
          C vs B); OOS Calibration Curves (Kupiec & PIT KS tests); AND a realistic
          Non-Overlapping 6M Dynamic Risk-Management Portfolio Backtest (1980-2025)
          with Sharpe, Sortino, Calmar, MaxDD, and CEQ utility gains (gamma=3, 5).
  TEST 4: Forensic Cross-Asset Live Diagnostic of Late November 2026 (Oct 1 - Nov 27),
          testing every bullish vs. bearish signal, day-by-day SPX vs. HY OAS / IG OAS /
          HYG/LQD / SKEW / VRP divergence, historical anomaly conditional outcomes,
          and Live Nov 27, 2026 Head-to-Head Model Nowcast Scenarios.

Outputs:
  - output/challenger_results.json
==============================================================================
"""

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
import statsmodels.api as sm
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path("/Users/JustinJu/Downloads/Market_behaviour_Essay")
DATA_PROC = ROOT / "data" / "processed"
OUT_DIR = ROOT / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261128
np.random.seed(SEED)


# =============================================================================
# SHARED NUMERICAL HELPERS (ABG SKEWED-T, DIEBOLD-MARIANO, KUPIEC, METRICS)
# =============================================================================

Y_GRID = np.linspace(-1.25, 0.95, 1101)
Y_GRID_OPT = np.linspace(-1.25, 0.95, 221)


def skewt_pdf_cdf(y: np.ndarray, mu: float, sigma: float, alpha: float, nu: float) -> tuple[np.ndarray, np.ndarray]:
    """Azzalini & Capitanio (2003) Skewed-t PDF and numerical CDF on grid y."""
    z = (y - mu) / sigma
    arg = alpha * z * np.sqrt((nu + 1.0) / (nu + z * z))
    pdf = (2.0 / sigma) * stats.t.pdf(z, df=nu) * stats.t.cdf(arg, df=nu + 1.0)
    pdf = np.maximum(pdf, 0.0)
    cdf = np.zeros_like(pdf)
    cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * (y[1] - y[0]))
    total = cdf[-1]
    if total > 1e-12:
        pdf = pdf / total
        cdf = cdf / total
    return pdf, cdf


def fit_abg_skewt(q_targets: np.ndarray, q_probs: np.ndarray = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90])) -> dict:
    """Fit Azzalini-Capitanio skewed-t by ABG (2019) quantile matching with CFVG sorting."""
    q_mono = np.sort(np.asarray(q_targets, dtype=float))
    med0 = float(np.interp(0.50, q_probs, q_mono))
    iqr0 = max(0.03, float(np.interp(0.75, q_probs, q_mono) - np.interp(0.25, q_probs, q_mono)))
    sig0 = max(0.04, iqr0 / 1.35)
    q05, q50, q90 = float(q_mono[0]), med0, float(q_mono[-1])
    kelley = ((q90 - q50) - (q50 - q05)) / max(0.02, q90 - q05)
    alpha0 = float(np.clip(kelley * 4.0, -5.0, 5.0))

    w_q = np.array([1.5, 1.2, 1.0, 1.2, 1.0, 1.2])[: len(q_probs)]

    def obj(params):
        mu, log_sig, alpha, log_nu_m25 = params
        sigma = math.exp(np.clip(log_sig, -4.5, 0.5))
        nu = 2.5 + math.exp(np.clip(log_nu_m25, -4.0, 3.8))
        alpha_c = float(np.clip(alpha, -12.0, 12.0))
        _, cdf = skewt_pdf_cdf(Y_GRID_OPT, mu, sigma, alpha_c, nu)
        q_fit = np.interp(q_probs, cdf, Y_GRID_OPT)
        return float(np.sum(w_q * (q_fit - q_mono) ** 2) + 1e-6 * (alpha_c ** 2) + 1e-6 * (log_nu_m25 ** 2))

    best_res = None
    for a_init in [alpha0, -1.0]:
        x0 = np.array([med0, math.log(sig0), a_init, math.log(6.0)])
        res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 250, "xatol": 5e-4, "fatol": 5e-7})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    mu_hat, lsig, a_hat, lnu = best_res.x
    sig_hat = math.exp(np.clip(lsig, -4.5, 0.5))
    nu_hat = 2.5 + math.exp(np.clip(lnu, -4.0, 3.8))
    a_hat = float(np.clip(a_hat, -12.0, 12.0))

    pdf, cdf = skewt_pdf_cdf(Y_GRID, mu_hat, sig_hat, a_hat, nu_hat)
    mar_05 = float(np.interp(0.05, cdf, Y_GRID))
    mar_10 = float(np.interp(0.10, cdf, Y_GRID))
    q_50 = float(np.interp(0.50, cdf, Y_GRID))
    q_90 = float(np.interp(0.90, cdf, Y_GRID))

    mask_es = Y_GRID <= mar_05
    if np.sum(mask_es) >= 2:
        p_tail = float(np.trapz(pdf[mask_es], Y_GRID[mask_es]))
        es_05 = float(np.trapz(Y_GRID[mask_es] * pdf[mask_es], Y_GRID[mask_es]) / max(p_tail, 1e-9))
    else:
        es_05 = mar_05 - 0.05

    mean_v = float(np.trapz(Y_GRID * pdf, Y_GRID))
    var_v = float(np.trapz(((Y_GRID - mean_v) ** 2) * pdf, Y_GRID))
    sd_v = math.sqrt(max(var_v, 1e-12))
    skew_v = float(np.trapz((((Y_GRID - mean_v) / sd_v) ** 3) * pdf, Y_GRID))

    return {
        "params": {"mu": float(mu_hat), "sigma": float(sig_hat), "alpha": float(a_hat), "nu": float(nu_hat)},
        "pdf": pdf,
        "cdf": cdf,
        "MaR_05": mar_05,
        "MaR_10": mar_10,
        "ES_05": es_05,
        "median": q_50,
        "q90": q_90,
        "mean": mean_v,
        "sd": sd_v,
        "skewness": skew_v,
        "pr_neg_12m": float(np.interp(0.0, Y_GRID, cdf)),
        "pr_loss_10pct_12m": float(np.interp(math.log(0.90), Y_GRID, cdf)),
        "pr_loss_20pct_12m": float(np.interp(math.log(0.80), Y_GRID, cdf)),
    }


def score_abg_density(st_fit: dict, y_obs: float) -> dict:
    """Compute exact log predictive score, PIT, and CRPS for observation y_obs."""
    pdf = st_fit["pdf"]
    cdf = st_fit["cdf"]
    y_clip = float(np.clip(y_obs, Y_GRID[0] + 1e-4, Y_GRID[-1] - 1e-4))
    p_val = max(float(np.interp(y_clip, Y_GRID, pdf)), 1e-12)
    pit = float(np.interp(y_clip, Y_GRID, cdf))
    # Exact CRPS = integral (F(z) - 1{z >= y})^2 dz
    ind = (Y_GRID >= y_clip).astype(float)
    crps = float(np.trapz((cdf - ind) ** 2, Y_GRID))
    # Censored left-tail log score (Diks et al. 2011) below threshold r = -0.10 (~ -9.5% simple)
    r_cut = -0.10
    if y_obs <= r_cut:
        csl = math.log(p_val)
    else:
        prob_above = max(1.0 - float(np.interp(r_cut, Y_GRID, cdf)), 1e-12)
        csl = math.log(prob_above)
    return {"log_score": math.log(p_val), "pit": pit, "crps": crps, "left_tail_csl": csl}


def pinball_vec(y: np.ndarray, yhat: np.ndarray, tau: float) -> np.ndarray:
    u = y - yhat
    return np.where(u >= 0.0, tau * u, (tau - 1.0) * u)


def dm_hac_test(loss_1: np.ndarray, loss_2: np.ndarray, lags: int = 4, higher_is_better: bool = False) -> dict:
    """
    Diebold-Mariano / Giacomini-White HAC test.
    Default (higher_is_better=False): tests loss_1 - loss_2 = 0; negative dm_t means Model 1 BEATS Model 2.
    If higher_is_better=True (e.g., log score): tests score_1 - score_2 = 0; positive dm_t means Model 1 BEATS Model 2.
    """
    d = np.asarray(loss_1, dtype=float) - np.asarray(loss_2, dtype=float)
    n = len(d)
    if np.std(d) < 1e-14:
        return {"mean_diff": 0.0, "dm_t": 0.0, "p_twosided": 1.0, "p_onesided_m1_better": 0.5}
    fit = sm.OLS(d, np.ones((n, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(lags, max(1, n // 4))})
    t_val = float(fit.tvalues[0])
    p_2s = float(fit.pvalues[0])
    p_1s = float(stats.norm.sf(t_val)) if higher_is_better else float(stats.norm.cdf(t_val))
    return {
        "mean_diff": float(d.mean()),
        "dm_t": t_val,
        "p_twosided": p_2s,
        "p_onesided_m1_better": p_1s,
    }


def kupiec_uc_test(hits: np.ndarray, tau: float) -> dict:
    """Kupiec (1995) unconditional coverage likelihood-ratio test for quantile calibration."""
    n = len(hits)
    x = int(np.sum(hits))
    p_hat = x / n if n > 0 else 0.0
    eps = 1e-12
    p_c = min(max(p_hat, eps), 1.0 - eps)
    ll_null = x * math.log(tau) + (n - x) * math.log(1.0 - tau)
    ll_alt = x * math.log(p_c) + (n - x) * math.log(1.0 - p_c)
    lr = max(0.0, 2.0 * (ll_alt - ll_null))
    pval = float(stats.chi2.sf(lr, df=1))
    return {"n": n, "hits": x, "empirical_rate": p_hat, "nominal_tau": tau, "lr_stat": lr, "p_value": pval}


def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    elif isinstance(obj, (np.floating, float)):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return float(obj)
    elif isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    return obj


# =============================================================================
# DATA LOADER (STRICTLY CAUSAL MERGES)
# =============================================================================

def load_all_datasets():
    md = pd.read_parquet(DATA_PROC / "market_daily.parquet")
    md["date"] = pd.to_datetime(md["date"])
    md = md.sort_values("date").reset_index(drop=True)

    sh = pd.read_csv(DATA_PROC / "shiller_monthly.csv")
    sh["date"] = pd.to_datetime(sh["date"])
    sh = sh.sort_values("date").reset_index(drop=True)

    mm = pd.read_csv(DATA_PROC / "market_monthly.csv")
    mm["date"] = pd.to_datetime(mm["date"])
    mm = mm.sort_values("date").reset_index(drop=True)

    mp = pd.read_csv(DATA_PROC / "master_semiannual_panel.csv")
    mp["date_dt"] = pd.to_datetime(mp["survey_date"])

    cftc = pd.read_csv(DATA_PROC / "cftc_tff_sp500.csv")
    cftc["report_date"] = pd.to_datetime(cftc["report_date"])
    cftc = cftc.sort_values("report_date").reset_index(drop=True)

    with open(DATA_PROC / "nov2026_realtime_snapshot.json") as f:
        snap = json.load(f)

    # Compute strictly causal expanding CAPE percentiles & z-scores on Shiller monthly (1881 onward)
    valid_c = sh["CAPE"].notna()
    sh.loc[valid_c, "CAPE_pctl_exp"] = (
        sh.loc[valid_c, "CAPE"]
        .expanding(min_periods=120)
        .apply(lambda x: (x <= x.iloc[-1]).mean() * 100.0, raw=False)
    )
    sh.loc[valid_c, "CAPE_mean_exp"] = sh.loc[valid_c, "CAPE"].expanding(min_periods=120).mean()
    sh.loc[valid_c, "CAPE_sd_exp"] = sh.loc[valid_c, "CAPE"].expanding(min_periods=120).std()
    sh["z_CAPE_rt"] = (sh["CAPE"] - sh["CAPE_mean_exp"]) / sh["CAPE_sd_exp"]
    sh["CAPE_pctl_full"] = sh["CAPE"].rank(pct=True) * 100.0

    # Forward realized 12M real earnings growth on Shiller monthly (strictly for ex-post decomposition!)
    sh["fwd_12m_real_e_growth"] = np.log(sh["real_earnings"].shift(-12) / sh["real_earnings"])
    sh["fwd_12m_nom_e_growth"] = np.log(sh["E"].shift(-12) / sh["E"])
    sh["fwd_24m_real_e_growth"] = np.log(sh["real_earnings"].shift(-24) / sh["real_earnings"])

    # Merge Shiller expanding CAPE stats onto mm
    mm = mm.merge(
        sh[["date", "CAPE_pctl_exp", "CAPE_pctl_full", "z_CAPE_rt", "fwd_12m_real_e_growth", "fwd_12m_nom_e_growth"]],
        on="date",
        how="left",
    )

    return md, sh, mm, mp, cftc, snap


# =============================================================================
# TEST 1: EXACT DAILY EVENT STUDY — SHARP PULLBACK + VIX SPIKE + STRONG BOUNCE
# =============================================================================

def summarize_event_group(df_ev: pd.DataFrame, label: str) -> dict:
    n = len(df_ev)
    if n == 0:
        return {"label": label, "n": 0}
    return {
        "label": label,
        "n": int(n),
        "dates": list(df_ev["bounce_date_str"]),
        "mean_3m_pct": float(df_ev["fwd_3m_pct"].mean()),
        "med_3m_pct": float(df_ev["fwd_3m_pct"].median()),
        "mean_6m_pct": float(df_ev["fwd_6m_pct"].mean()),
        "med_6m_pct": float(df_ev["fwd_6m_pct"].median()),
        "win_6m_pct": float((df_ev["fwd_6m_pct"] > 0).mean() * 100.0),
        "mean_12m_pct": float(df_ev["fwd_12m_pct"].mean()),
        "med_12m_pct": float(df_ev["fwd_12m_pct"].median()),
        "sd_12m_pct": float(df_ev["fwd_12m_pct"].std(ddof=1)) if n > 1 else None,
        "win_12m_pct": float((df_ev["fwd_12m_pct"] > 0).mean() * 100.0),
        "pr_new_52w_high_12m_pct": float(df_ev["new_52w_high_12m"].mean() * 100.0),
        "pr_retest_break_trough_6m_pct": float(df_ev["broke_trough_6m"].mean() * 100.0),
        "pr_retest_break_trough_12m_pct": float(df_ev["broke_trough_12m"].mean() * 100.0),
        "pr_second_leg_bear20_12m_pct": float(df_ev["second_leg_bear20"].mean() * 100.0),
        "mean_fwd_12m_maxdd_from_bounce_pct": float(df_ev["fwd_12m_maxdd_from_bounce_pct"].mean()),
        "worst_fwd_12m_maxdd_from_bounce_pct": float(df_ev["fwd_12m_maxdd_from_bounce_pct"].min()),
        "worst_12m_ret_pct": float(df_ev["fwd_12m_pct"].min()),
        "best_12m_ret_pct": float(df_ev["fwd_12m_pct"].max()),
    }


def run_test1_daily_event_study(md: pd.DataFrame, mm: pd.DataFrame, mp: pd.DataFrame) -> dict:
    print("\n" + "=" * 82)
    print("COUNTER-MODEL TEST 1: DAILY EVENT STUDY OF SHARP PULLBACK + BOUNCE (1928-2026)")
    print("=" * 82)

    # Strictly causal monthly state table: shift monthly macro/earnings/CAPE by 1 month
    # so every daily event in month M uses published data available by end of month M-1!
    mm_c = mm[[
        "date", "CAPE", "CAPE_pctl_exp", "CAPE_pctl_full", "ECY", "GS10",
        "trailing_12m_real_e_growth", "trailing_12m_nom_e_growth",
        "fwd_12m_real_e_growth", "fwd_12m_nom_e_growth",
        "CPATAX_yoy_log_rt", "credit_spread_baa_aaa", "credit_spread_baa_gs10",
        "BAA10Y", "term_spread_10y3m_long", "USREC", "NFCI"
    ]].copy()
    mm_c["ym_key"] = mm_c["date"].dt.to_period("M")

    # Build lagged (causal M-1) view for trailing macro features, plus contemporaneous M for realized fwd_12m_real_e_growth
    causal_cols = [
        "CAPE", "CAPE_pctl_exp", "CAPE_pctl_full", "ECY", "GS10",
        "trailing_12m_real_e_growth", "trailing_12m_nom_e_growth",
        "CPATAX_yoy_log_rt", "credit_spread_baa_aaa", "credit_spread_baa_gs10",
        "BAA10Y", "term_spread_10y3m_long", "USREC", "NFCI"
    ]
    mm_lag = mm_c[["ym_key"] + causal_cols].copy()
    # Map month M-1 values to month M (strictly causal!)
    mm_lag["ym_key"] = mm_lag["ym_key"] + 1
    # Keep realized forward 12M earnings growth from event month M
    mm_fwd = mm_c[["ym_key", "fwd_12m_real_e_growth", "fwd_12m_nom_e_growth"]].copy()

    # Merge most recent prior Livingston survey dispersion (LTS, IQR_over_Med) causally via merge_asof
    mp_disp = mp[["date_dt", "LTS", "IQR_over_Med"]].dropna().sort_values("date_dt").rename(
        columns={"date_dt": "date", "LTS": "prior_liv_LTS", "IQR_over_Med": "prior_liv_IQR"}
    )
    liv_lts_med = float(mp["LTS"].median())

    df = md.copy()
    df["ym_key"] = df["date"].dt.to_period("M")
    df = df.merge(mm_lag, on="ym_key", how="left", suffixes=("", "_m"))
    df = df.merge(mm_fwd, on="ym_key", how="left")
    df = pd.merge_asof(df.sort_values("date"), mp_disp, on="date", direction="backward")

    # Use exact daily 10Y yield (DGS10 / tnx_10y) when available, falling back to monthly GS10
    df["rate_10y_causal"] = df["DGS10"].combine_first(df["tnx_10y"]).combine_first(df["GS10"])
    # Use daily BAA10Y when available, falling back to monthly credit_spread_baa_gs10
    df["baa10y_causal"] = df["BAA10Y"].combine_first(df["credit_spread_baa_gs10"])

    px = df["sp500_close"].values
    dates = df["date"].values
    n = len(df)
    high252 = pd.Series(px).rolling(252, min_periods=60).max().values
    dd252 = px / high252 - 1.0
    low5d = pd.Series(px).rolling(6).min().values  # inclusive of t-5..t (1 to 5 trading days off trough)
    bounce_5d = px / low5d - 1.0
    min_dd_5d = pd.Series(dd252).rolling(6).min().values
    min_dd_63d = pd.Series(dd252).rolling(63).min().values

    def extract_events(dd_floor=-0.18, dd_ceil=-0.10, rapid_days=90, bounce_min=0.04, decluster_days=63, vix_only=False, vix_min=28.0):
        max_dd_w = pd.Series(dd252).rolling(rapid_days, min_periods=20).max().values
        cond = (
            (min_dd_5d <= dd_ceil) &
            (min_dd_5d >= dd_floor) &
            (min_dd_63d >= dd_floor - 0.02) &
            (bounce_5d >= bounce_min) &
            (max_dd_w >= -0.02)
        )
        idxs = np.where(cond)[0]
        rows = []
        last_kept = -999
        for idx in idxs:
            if idx - last_kept < decluster_days:
                continue
            # Check VIX condition if requested
            vix_win = df["vix"].iloc[max(0, idx - 15) : idx + 1]
            vix_pk = float(vix_win.max()) if vix_win.notna().any() else np.nan
            vix_pre = float(df["vix"].iloc[max(0, idx - 45) : max(1, idx - 15)].min()) if vix_win.notna().any() else np.nan
            vix_chg_pct = ((vix_pk / vix_pre) - 1.0) * 100.0 if (pd.notna(vix_pk) and pd.notna(vix_pre) and vix_pre > 0) else np.nan
            if vix_only:
                if pd.isna(vix_pk) or vix_pk < vix_min:
                    continue

            last_kept = idx
            d_ts = pd.Timestamp(dates[idx])
            # Exclude 2026 live event from historical outcome statistics (store separately!)
            if d_ts.year == 2026 or idx + 252 >= n:
                continue

            # Local trough price in [idx-5..idx]
            trough_px = float(np.min(px[max(0, idx - 5) : idx + 1]))
            prior_pk = float(high252[idx])
            p0 = float(px[idx])

            fwd_3m = (px[idx + 63] / p0 - 1.0) * 100.0
            fwd_6m = (px[idx + 126] / p0 - 1.0) * 100.0
            fwd_12m = (px[idx + 252] / p0 - 1.0) * 100.0
            fwd_path_6m = px[idx + 1 : idx + 127]
            fwd_path_12m = px[idx + 1 : idx + 253]

            broke_trough_6m = bool(np.min(fwd_path_6m) < trough_px)
            broke_trough_12m = bool(np.min(fwd_path_12m) < trough_px)
            new_52w_high_12m = bool(np.max(fwd_path_12m) >= prior_pk)
            second_leg_bear20 = bool((np.min(fwd_path_12m) / prior_pk - 1.0) <= -0.20)
            fwd_12m_maxdd_from_bounce = float((np.min(fwd_path_12m) / p0 - 1.0) * 100.0)
            # True peak-to-trough max DD within next 12M
            cum_pk = np.maximum.accumulate(np.concatenate([[p0], fwd_path_12m]))
            pt_mdd_12m = float(np.min(np.concatenate([[p0], fwd_path_12m]) / cum_pk - 1.0) * 100.0)

            r = df.iloc[idx]
            rows.append({
                "bounce_date_str": d_ts.strftime("%Y-%m-%d"),
                "year": int(d_ts.year),
                "month": int(d_ts.month),
                "trough_dd_pct": float(min_dd_5d[idx] * 100.0),
                "bounce_5d_pct": float(bounce_5d[idx] * 100.0),
                "vix_peak": vix_pk,
                "vix_spike_pct": vix_chg_pct,
                "cape": float(r["CAPE"]) if pd.notna(r["CAPE"]) else np.nan,
                "cape_pctl_exp": float(r["CAPE_pctl_exp"]) if pd.notna(r["CAPE_pctl_exp"]) else np.nan,
                "cape_pctl_full": float(r["CAPE_pctl_full"]) if pd.notna(r["CAPE_pctl_full"]) else np.nan,
                "trailing_real_eg_pct": float(r["trailing_12m_real_e_growth"] * 100.0) if pd.notna(r["trailing_12m_real_e_growth"]) else np.nan,
                "trailing_nom_eg_pct": float(r["trailing_12m_nom_e_growth"] * 100.0) if pd.notna(r["trailing_12m_nom_e_growth"]) else np.nan,
                "fwd_real_eg_12m_pct": float(r["fwd_12m_real_e_growth"] * 100.0) if pd.notna(r["fwd_12m_real_e_growth"]) else np.nan,
                "nipa_eg_rt_pct": float(r["CPATAX_yoy_log_rt"] * 100.0) if pd.notna(r["CPATAX_yoy_log_rt"]) else np.nan,
                "baa_aaa_pct": float(r["credit_spread_baa_aaa"]) if pd.notna(r["credit_spread_baa_aaa"]) else np.nan,
                "baa10y_pct": float(r["baa10y_causal"]) if pd.notna(r["baa10y_causal"]) else np.nan,
                "rate_10y_pct": float(r["rate_10y_causal"]) if pd.notna(r["rate_10y_causal"]) else np.nan,
                "prior_liv_LTS_pct": float(r["prior_liv_LTS"] * 100.0) if pd.notna(r["prior_liv_LTS"]) else np.nan,
                "usrec": int(r["USREC"]) if pd.notna(r["USREC"]) else 0,
                "fwd_3m_pct": fwd_3m,
                "fwd_6m_pct": fwd_6m,
                "fwd_12m_pct": fwd_12m,
                "new_52w_high_12m": new_52w_high_12m,
                "broke_trough_6m": broke_trough_6m,
                "broke_trough_12m": broke_trough_12m,
                "second_leg_bear20": second_leg_bear20,
                "fwd_12m_maxdd_from_bounce_pct": fwd_12m_maxdd_from_bounce,
                "fwd_12m_pt_mdd_pct": pt_mdd_12m,
                "classification": "Second-Leg Bull Trap" if second_leg_bear20 else "Washout V-Bottom",
            })
        return pd.DataFrame(rows)

    ev_primary = extract_events(dd_floor=-0.18, dd_ceil=-0.10, rapid_days=90, bounce_min=0.04)
    ev_broad = extract_events(dd_floor=-0.20, dd_ceil=-0.10, rapid_days=126, bounce_min=0.04)
    ev_vix28 = extract_events(dd_floor=-0.20, dd_ceil=-0.10, rapid_days=126, bounce_min=0.04, vix_only=True, vix_min=28.0)

    print(f"  Primary Filter (-10% to -18% rapid pullback + >=4% bounce, 1928-2025): N={len(ev_primary)}")
    print(f"  Broad Filter   (-10% to -20% rapid pullback + >=4% bounce, 1928-2025): N={len(ev_broad)}")
    print(f"  VIX>=28 Era    (-10% to -20% + VIX>=28 + >=4% bounce, 1990-2025)     : N={len(ev_vix28)}")

    def build_partitions(ev: pd.DataFrame) -> dict:
        parts = {}
        parts["ALL"] = summarize_event_group(ev, "All Rapid Pullback + >=4% Bounce Events")

        # (a) CAPE partitions (strictly causal expanding pctl > 80th, > 90th vs Normal)
        parts["CAPE_High_p80"] = summarize_event_group(ev[ev["cape_pctl_exp"] >= 80.0], "High CAPE (>=80th causal pctl)")
        parts["CAPE_High_p90"] = summarize_event_group(ev[ev["cape_pctl_exp"] >= 90.0], "Extreme CAPE (>=90th causal pctl)")
        parts["CAPE_Normal_lt80"] = summarize_event_group(ev[ev["cape_pctl_exp"] < 80.0], "Normal/Low CAPE (<80th causal pctl)")

        # (b) Trailing Earnings Growth partitions (Shiller real E YoY, strictly lagged)
        parts["EG_Trailing_Strong_gt10"] = summarize_event_group(ev[ev["trailing_real_eg_pct"] >= 10.0], "Strong Trailing Real Earnings (>=+10% YoY)")
        parts["EG_Trailing_Mid_5_to_10"] = summarize_event_group(ev[(ev["trailing_real_eg_pct"] >= 5.0) & (ev["trailing_real_eg_pct"] < 10.0)], "Moderate Trailing Real Earnings (+5% to +10%)")
        parts["EG_Trailing_Weak_lt5"] = summarize_event_group(ev[ev["trailing_real_eg_pct"] < 5.0], "Weak/Contracting Trailing Real Earnings (<+5%)")

        # NIPA CPATAX post-1948 real-time earnings growth
        ev_nipa = ev.dropna(subset=["nipa_eg_rt_pct"])
        parts["EG_NIPA_Strong_gt10"] = summarize_event_group(ev_nipa[ev_nipa["nipa_eg_rt_pct"] >= 10.0], "Strong Real-Time NIPA Profits (>=+10%, post-1948)")
        parts["EG_NIPA_Weak_lt5"] = summarize_event_group(ev_nipa[ev_nipa["nipa_eg_rt_pct"] < 5.0], "Weak Real-Time NIPA Profits (<+5%, post-1948)")

        # Realized FORWARD 12M earnings growth (ex-post regime discriminator: did earnings hold or break?)
        ev_feg = ev.dropna(subset=["fwd_real_eg_12m_pct"])
        parts["EG_RealizedFwd_Strong_gt10"] = summarize_event_group(ev_feg[ev_feg["fwd_real_eg_12m_pct"] >= 10.0], "Realized Fwd 12M Real Earnings Stay Strong (>=+10%)")
        parts["EG_RealizedFwd_Weak_lt5"] = summarize_event_group(ev_feg[ev_feg["fwd_real_eg_12m_pct"] < 5.0], "Realized Fwd 12M Real Earnings Roll Over (<+5%)")
        parts["EG_RealizedFwd_Neg_lt0"] = summarize_event_group(ev_feg[ev_feg["fwd_real_eg_12m_pct"] < 0.0], "Realized Fwd 12M Real Earnings Contract (<0%)")

        # (c) Credit Spreads (BAA-AAA < 1.2% vs >= 1.2%)
        parts["Credit_Contained_BAA_AAA_lt120"] = summarize_event_group(ev[ev["baa_aaa_pct"] < 1.20], "Contained Credit (BAA-AAA < 1.20%)")
        parts["Credit_Stress_BAA_AAA_ge120"] = summarize_event_group(ev[ev["baa_aaa_pct"] >= 1.20], "Credit Stress (BAA-AAA >= 1.20%)")

        # (d) 10Y Treasury Yield (>= 4.5% vs < 4.5%)
        parts["Rates_Elevated_ge450"] = summarize_event_group(ev[ev["rate_10y_pct"] >= 4.50], "Elevated 10Y Yields (>=4.5%)")
        parts["Rates_Low_lt450"] = summarize_event_group(ev[ev["rate_10y_pct"] < 4.50], "Lower 10Y Yields (<4.5%)")

        # (e) Prior Dispersion Compression (post-1952 Livingston LTS < median vs >= median)
        ev_liv = ev.dropna(subset=["prior_liv_LTS_pct"])
        parts["Dispersion_Compressed_ltMed"] = summarize_event_group(ev_liv[ev_liv["prior_liv_LTS_pct"] < liv_lts_med * 100.0], f"Compressed Pre-Pullback Dispersion (LTS < {liv_lts_med*100:.1f}%)")
        parts["Dispersion_Wide_geMed"] = summarize_event_group(ev_liv[ev_liv["prior_liv_LTS_pct"] >= liv_lts_med * 100.0], f"Wide Pre-Pullback Dispersion (LTS >= {liv_lts_med*100:.1f}%)")

        # (f) EXACT NOV 2026 MULTI-FEATURE INTERSECTIONS!
        parts["HighCAPE80_AND_StrongTrailingEG10"] = summarize_event_group(
            ev[(ev["cape_pctl_exp"] >= 80.0) & (ev["trailing_real_eg_pct"] >= 10.0)],
            "High CAPE (>=80th) + Strong Trailing Earnings (>=+10%)",
        )
        parts["HighCAPE80_AND_WeakTrailingEG5"] = summarize_event_group(
            ev[(ev["cape_pctl_exp"] >= 80.0) & (ev["trailing_real_eg_pct"] < 5.0)],
            "High CAPE (>=80th) + Weak Trailing Earnings (<+5%)",
        )
        parts["HighCAPE80_AND_RealizedFwdEG_Strong"] = summarize_event_group(
            ev_feg[(ev_feg["cape_pctl_exp"] >= 80.0) & (ev_feg["fwd_real_eg_12m_pct"] >= 5.0)],
            "High CAPE (>=80th) + Realized Fwd Earnings Hold (>=+5%)",
        )
        parts["HighCAPE80_AND_RealizedFwdEG_Rollover"] = summarize_event_group(
            ev_feg[(ev_feg["cape_pctl_exp"] >= 80.0) & (ev_feg["fwd_real_eg_12m_pct"] < 5.0)],
            "High CAPE (>=80th) + Realized Fwd Earnings Roll Over (<+5%)",
        )
        parts["HighCAPE80_AND_Elevated10Y_ge45"] = summarize_event_group(
            ev[(ev["cape_pctl_exp"] >= 80.0) & (ev["rate_10y_pct"] >= 4.50)],
            "High CAPE (>=80th) + Elevated 10Y (>=4.5%)",
        )
        parts["HighCAPE80_AND_ContainedCredit"] = summarize_event_group(
            ev[(ev["cape_pctl_exp"] >= 80.0) & (ev["baa_aaa_pct"] < 1.20)],
            "High CAPE (>=80th) + Contained Credit (BAA-AAA < 1.20%)",
        )
        parts["HighCAPE80_AND_CompressedDisp"] = summarize_event_group(
            ev_liv[(ev_liv["cape_pctl_exp"] >= 80.0) & (ev_liv["prior_liv_LTS_pct"] < liv_lts_med * 100.0)],
            "High CAPE (>=80th) + Compressed Pre-Pullback Dispersion",
        )
        parts["Nov2026_ExactCombo_Trailing"] = summarize_event_group(
            ev[(ev["cape_pctl_exp"] >= 80.0) & (ev["baa_aaa_pct"] < 1.20) & (ev["trailing_real_eg_pct"] >= 10.0)],
            "Nov 2026 Exact Combo: High CAPE (>=80th) + Contained Credit + Strong Trailing EG (>=+10%)",
        )
        parts["Nov2026_ExactCombo_PlusHighRates"] = summarize_event_group(
            ev[(ev["cape_pctl_exp"] >= 80.0) & (ev["baa_aaa_pct"] < 1.20) & (ev["rate_10y_pct"] >= 4.50)],
            "Nov 2026 Rate Combo: High CAPE (>=80th) + Contained Credit + High 10Y (>=4.5%)",
        )
        return parts

    parts_primary = build_partitions(ev_primary)
    parts_broad = build_partitions(ev_broad)
    parts_vix28 = build_partitions(ev_vix28)

    # Print key headline table
    print("\n  PRIMARY SAMPLE (-10% to -18% Rapid Pullback + >=4% Bounce, 1928-2025):")
    for k in [
        "ALL", "CAPE_High_p80", "CAPE_High_p90", "CAPE_Normal_lt80",
        "EG_Trailing_Strong_gt10", "EG_Trailing_Weak_lt5",
        "EG_RealizedFwd_Strong_gt10", "EG_RealizedFwd_Weak_lt5",
        "Credit_Contained_BAA_AAA_lt120", "Credit_Stress_BAA_AAA_ge120",
        "Rates_Elevated_ge450", "Rates_Low_lt450",
        "Dispersion_Compressed_ltMed", "Dispersion_Wide_geMed",
        "HighCAPE80_AND_StrongTrailingEG10", "HighCAPE80_AND_WeakTrailingEG5",
        "HighCAPE80_AND_RealizedFwdEG_Strong", "HighCAPE80_AND_RealizedFwdEG_Rollover",
        "HighCAPE80_AND_Elevated10Y_ge45", "HighCAPE80_AND_CompressedDisp",
        "Nov2026_ExactCombo_Trailing", "Nov2026_ExactCombo_PlusHighRates",
    ]:
        p = parts_primary[k]
        if p["n"] > 0:
            print(
                f"    {k:38s} | N={p['n']:2d} | 6M={p['mean_6m_pct']:+5.1f}% | 12M={p['mean_12m_pct']:+5.1f}% (Med {p['med_12m_pct']:+5.1f}%) | "
                f"NewHi={p['pr_new_52w_high_12m_pct']:5.1f}% | Retest={p['pr_retest_break_trough_12m_pct']:5.1f}% | Bear20={p['pr_second_leg_bear20_12m_pct']:5.1f}%"
            )

    print("\n  VIX >= 28 ERA (-10% to -20% Rapid Pullback + VIX>=28 + >=4% Bounce, 1990-2025):")
    for k in ["ALL", "CAPE_High_p80", "HighCAPE80_AND_StrongTrailingEG10", "HighCAPE80_AND_RealizedFwdEG_Strong", "HighCAPE80_AND_RealizedFwdEG_Rollover"]:
        p = parts_vix28[k]
        if p["n"] > 0:
            print(
                f"    {k:38s} | N={p['n']:2d} | 6M={p['mean_6m_pct']:+5.1f}% | 12M={p['mean_12m_pct']:+5.1f}% (Med {p['med_12m_pct']:+5.1f}%) | "
                f"NewHi={p['pr_new_52w_high_12m_pct']:5.1f}% | Retest={p['pr_retest_break_trough_12m_pct']:5.1f}% | Bear20={p['pr_second_leg_bear20_12m_pct']:5.1f}%"
            )

    # Exact statistical Fisher exact / Welch t-tests between key partitions
    def test_diff(df_a, df_b, name):
        if len(df_a) < 2 or len(df_b) < 2:
            return {"name": name, "insufficient_n": True}
        t_ret, p_ret = stats.ttest_ind(df_a["fwd_12m_pct"], df_b["fwd_12m_pct"], equal_var=False)
        tbl = [
            [int(df_a["second_leg_bear20"].sum()), int((~df_a["second_leg_bear20"]).sum())],
            [int(df_b["second_leg_bear20"].sum()), int((~df_b["second_leg_bear20"]).sum())],
        ]
        _, p_fish = stats.fisher_exact(tbl)
        return {
            "name": name,
            "n_a": int(len(df_a)), "n_b": int(len(df_b)),
            "diff_mean_12m_pp": float(df_a["fwd_12m_pct"].mean() - df_b["fwd_12m_pct"].mean()),
            "welch_t_12m": float(t_ret), "welch_p_12m": float(p_ret),
            "bear20_rate_a_pct": float(df_a["second_leg_bear20"].mean() * 100.0),
            "bear20_rate_b_pct": float(df_b["second_leg_bear20"].mean() * 100.0),
            "fisher_p_bear20": float(p_fish),
        }

    ev_f = ev_primary.dropna(subset=["fwd_real_eg_12m_pct"])
    stat_tests = [
        test_diff(ev_primary[ev_primary["cape_pctl_exp"] >= 80], ev_primary[ev_primary["cape_pctl_exp"] < 80], "HighCAPE80 vs NormalCAPE (Primary)"),
        test_diff(ev_primary[ev_primary["trailing_real_eg_pct"] >= 10], ev_primary[ev_primary["trailing_real_eg_pct"] < 5], "StrongTrailingEG>=10 vs Weak<5 (Primary)"),
        test_diff(ev_f[ev_f["fwd_real_eg_12m_pct"] >= 5], ev_f[ev_f["fwd_real_eg_12m_pct"] < 5], "RealizedFwdEG>=5 vs Rollover<5 (Primary)"),
        test_diff(
            ev_f[(ev_f["cape_pctl_exp"] >= 80) & (ev_f["fwd_real_eg_12m_pct"] >= 5)],
            ev_f[(ev_f["cape_pctl_exp"] >= 80) & (ev_f["fwd_real_eg_12m_pct"] < 5)],
            "Within HighCAPE80: FwdEG Holds (>=5%) vs Rolls Over (<5%)"
        ),
        test_diff(ev_primary[ev_primary["baa_aaa_pct"] < 1.20], ev_primary[ev_primary["baa_aaa_pct"] >= 1.20], "ContainedCredit vs CreditStress (Primary)"),
        test_diff(
            ev_broad[(ev_broad["cape_pctl_exp"] >= 80) & (ev_broad["fwd_real_eg_12m_pct"] >= 5)],
            ev_broad[(ev_broad["cape_pctl_exp"] >= 80) & (ev_broad["fwd_real_eg_12m_pct"] < 5)],
            "Within HighCAPE80 (Broad -10% to -20%): FwdEG Holds vs Rolls Over"
        ),
    ]

    return {
        "primary_10_to_18_rapid90d": {
            "partitions": parts_primary,
            "episodes": ev_primary.to_dict("records"),
        },
        "broad_10_to_20_rapid126d": {
            "partitions": parts_broad,
            "episodes": ev_broad.to_dict("records"),
        },
        "vix_ge_28_era_1990_2025": {
            "partitions": parts_vix28,
            "episodes": ev_vix28.to_dict("records"),
        },
        "hypothesis_tests": stat_tests,
    }


# =============================================================================
# TEST 2: HIGH-CAPE EARNINGS SUPERCYCLE SURVIVAL ANALYSIS (1881-2026 SHILLER)
# =============================================================================

def summarize_shiller_slice(sub: pd.DataFrame, label: str) -> dict:
    s12 = sub.dropna(subset=["fwd_12m_log_tr_nom"])
    s24 = sub.dropna(subset=["fwd_24m_log_tr_nom"])
    n12 = len(s12)
    if n12 == 0:
        return {"label": label, "n_months": 0}
    r12_simple = np.exp(s12["fwd_12m_log_tr_nom"]) - 1.0
    r12_real = np.exp(s12["fwd_12m_log_tr_real"]) - 1.0
    # Approximate 12M risk-free return via GS10 - 1.5% (or TB3MS when available)
    rf = s12["TB3MS"].fillna(np.maximum(0.5, s12["GS10"] - 1.25)) / 100.0
    ex12 = r12_simple - rf
    sharpe12 = float(ex12.mean() / ex12.std(ddof=1)) if n12 > 1 and ex12.std(ddof=1) > 1e-9 else None

    r24_ann = (np.exp(s24["fwd_24m_log_tr_nom"] / 2.0) - 1.0) if len(s24) > 0 else pd.Series(dtype=float)
    r24_cum = (np.exp(s24["fwd_24m_log_tr_nom"]) - 1.0) if len(s24) > 0 else pd.Series(dtype=float)

    mdd12 = s12["fwd_12m_maxdd_monthly"]
    return {
        "label": label,
        "n_months": int(n12),
        "mean_12m_nom_tr_pct": float(r12_simple.mean() * 100.0),
        "med_12m_nom_tr_pct": float(r12_simple.median() * 100.0),
        "sd_12m_nom_tr_pct": float(r12_simple.std(ddof=1) * 100.0) if n12 > 1 else None,
        "mean_12m_real_tr_pct": float(r12_real.mean() * 100.0),
        "sharpe_12m": sharpe12,
        "win_12m_pct": float((r12_simple > 0).mean() * 100.0),
        "pr_loss_10pct_12m_pct": float((r12_simple <= -0.10).mean() * 100.0),
        "pr_loss_20pct_12m_pct": float((r12_simple <= -0.20).mean() * 100.0),
        "pr_mdd_20pct_12m_pct": float((mdd12 <= -0.20).mean() * 100.0),
        "mean_12m_mdd_pct": float(mdd12.mean() * 100.0),
        "p05_12m_nom_tr_pct": float(r12_simple.quantile(0.05) * 100.0),
        "p10_12m_nom_tr_pct": float(r12_simple.quantile(0.10) * 100.0),
        "p90_12m_nom_tr_pct": float(r12_simple.quantile(0.90) * 100.0),
        "n_months_24m": int(len(s24)),
        "mean_24m_cum_nom_tr_pct": float(r24_cum.mean() * 100.0) if len(s24) > 0 else None,
        "med_24m_cum_nom_tr_pct": float(r24_cum.median() * 100.0) if len(s24) > 0 else None,
        "mean_24m_ann_nom_tr_pct": float(r24_ann.mean() * 100.0) if len(s24) > 0 else None,
        "win_24m_pct": float((r24_cum > 0).mean() * 100.0) if len(s24) > 0 else None,
    }


def run_test2_high_cape_survival(sh: pd.DataFrame, mm: pd.DataFrame) -> dict:
    print("\n" + "=" * 82)
    print("COUNTER-MODEL TEST 2: HIGH-CAPE EARNINGS SUPERCYCLE SURVIVAL (1881-2026)")
    print("=" * 82)

    df = sh.merge(mm[["date", "TB3MS", "USREC"]], on="date", how="left")
    # Use 1881-01 to 2025-11 (complete 12M forward returns; full-sample & causal expanding percentiles)
    df_eval = df[(df["date"] >= "1881-01-01") & (df["date"] <= "2025-11-01") & df["CAPE"].notna()].copy()
    # Simple percentage earnings growth (exp(log_growth) - 1) for intuitive +15% / +5% thresholds
    df_eval["eg_trail_real_pct"] = (np.exp(df_eval["trailing_12m_real_e_growth"]) - 1.0) * 100.0
    df_eval["eg_trail_nom_pct"] = (np.exp(df_eval["trailing_12m_nom_e_growth"]) - 1.0) * 100.0
    df_eval["eg_fwd_real_pct"] = (np.exp(df_eval["fwd_12m_real_e_growth"]) - 1.0) * 100.0
    df_eval["eg_fwd_nom_pct"] = (np.exp(df_eval["fwd_12m_nom_e_growth"]) - 1.0) * 100.0

    # Strict causal top quintile (>=80th exp) & top decile (>=90th exp), plus full-sample & fixed thresholds
    q80_full = float(df_eval["CAPE"].quantile(0.80))
    q90_full = float(df_eval["CAPE"].quantile(0.90))
    print(f"  Shiller 1881-2025 CAPE thresholds: 80th pctl = {q80_full:.2f}, 90th pctl = {q90_full:.2f}")

    regimes = {}
    regimes["ALL_1881_2025"] = summarize_shiller_slice(df_eval, "All Months (1881-2025)")

    for r_name, mask in [
        ("CAPE_TopQuintile_Exp80", df_eval["CAPE_pctl_exp"] >= 80.0),
        ("CAPE_TopDecile_Exp90", df_eval["CAPE_pctl_exp"] >= 90.0),
        ("CAPE_TopQuintile_Full80", df_eval["CAPE"] >= q80_full),
        ("CAPE_TopDecile_Full90", df_eval["CAPE"] >= q90_full),
        ("CAPE_ge_30", df_eval["CAPE"] >= 30.0),
        ("CAPE_ge_35", df_eval["CAPE"] >= 35.0),
        ("CAPE_Normal_lt80Exp", df_eval["CAPE_pctl_exp"] < 80.0),
    ]:
        sub = df_eval[mask]
        regimes[r_name] = {
            "overall": summarize_shiller_slice(sub, f"{r_name}: All Earnings"),
            "trailing_real_EG_gt15": summarize_shiller_slice(sub[sub["eg_trail_real_pct"] >= 15.0], f"{r_name} + Trailing Real EG >= +15%"),
            "trailing_real_EG_5_to_15": summarize_shiller_slice(sub[(sub["eg_trail_real_pct"] >= 5.0) & (sub["eg_trail_real_pct"] < 15.0)], f"{r_name} + Trailing Real EG +5%..+15%"),
            "trailing_real_EG_lt5": summarize_shiller_slice(sub[sub["eg_trail_real_pct"] < 5.0], f"{r_name} + Trailing Real EG < +5%"),
            "realized_fwd_real_EG_gt15": summarize_shiller_slice(sub[sub["eg_fwd_real_pct"] >= 15.0], f"{r_name} + Realized Fwd Real EG >= +15%"),
            "realized_fwd_real_EG_5_to_15": summarize_shiller_slice(sub[(sub["eg_fwd_real_pct"] >= 5.0) & (sub["eg_fwd_real_pct"] < 15.0)], f"{r_name} + Realized Fwd Real EG +5%..+15%"),
            "realized_fwd_real_EG_lt5": summarize_shiller_slice(sub[sub["eg_fwd_real_pct"] < 5.0], f"{r_name} + Realized Fwd Real EG < +5%"),
            "realized_fwd_real_EG_lt0": summarize_shiller_slice(sub[sub["eg_fwd_real_pct"] < 0.0], f"{r_name} + Realized Fwd Real EG < 0%"),
        }

    # Print key bullish counter-evidence vs. deceleration cliff
    for rn in ["CAPE_TopQuintile_Exp80", "CAPE_TopDecile_Exp90", "CAPE_ge_30", "CAPE_ge_35"]:
        print(f"\n  --- {rn} ---")
        for sk in ["overall", "trailing_real_EG_gt15", "trailing_real_EG_lt5", "realized_fwd_real_EG_gt15", "realized_fwd_real_EG_lt5", "realized_fwd_real_EG_lt0"]:
            d = regimes[rn][sk]
            if d["n_months"] > 0:
                print(
                    f"    {sk:28s} | N={d['n_months']:3d}m | 12M={d['mean_12m_nom_tr_pct']:+5.1f}% (Med {d['med_12m_nom_tr_pct']:+5.1f}%) | "
                    f"Sharpe={d['sharpe_12m'] if d['sharpe_12m'] is not None else 0:+4.2f} | Win={d['win_12m_pct']:5.1f}% | "
                    f"MDD>=20%={d['pr_mdd_20pct_12m_pct']:5.1f}% | P05={d['p05_12m_nom_tr_pct']:+5.1f}% | 24M={d['mean_24m_cum_nom_tr_pct'] if d['mean_24m_cum_nom_tr_pct'] is not None else 0:+5.1f}%"
                )

    # EMPIRICAL TRANSITION ANALYSIS: Starting in High-CAPE + Booming Trailing EG (>+15%)
    # What is the transition probability to EG_{t+12} < +5% (and < 0%), and what is the return cliff?!
    transitions = {}
    for label, cape_mask in [
        ("HighCAPE_Exp80", df_eval["CAPE_pctl_exp"] >= 80.0),
        ("HighCAPE_Exp90", df_eval["CAPE_pctl_exp"] >= 90.0),
        ("CAPE_ge_30", df_eval["CAPE"] >= 30.0),
        ("NormalCAPE_lt80", df_eval["CAPE_pctl_exp"] < 80.0),
    ]:
        start_boom = df_eval[cape_mask & (df_eval["eg_trail_real_pct"] >= 15.0)].dropna(subset=["eg_fwd_real_pct", "fwd_12m_log_tr_nom"])
        n_b = len(start_boom)
        if n_b == 0:
            continue
        stay_boom = start_boom[start_boom["eg_fwd_real_pct"] >= 10.0]
        decel_mid = start_boom[(start_boom["eg_fwd_real_pct"] >= 5.0) & (start_boom["eg_fwd_real_pct"] < 10.0)]
        decel_lt5 = start_boom[start_boom["eg_fwd_real_pct"] < 5.0]
        decel_neg = start_boom[start_boom["eg_fwd_real_pct"] < 0.0]

        # HAC-adjusted regression of fwd_12m_simple on I{decel_lt5} within start_boom (accounts for 12M monthly overlap!)
        y_s = (np.exp(start_boom["fwd_12m_log_tr_nom"]) - 1.0).values * 100.0
        d_s = (start_boom["eg_fwd_real_pct"] < 5.0).astype(float).values
        if d_s.sum() >= 3 and (1 - d_s).sum() >= 3:
            ols_cliff = sm.OLS(y_s, sm.add_constant(d_s)).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
            cliff_pp = float(ols_cliff.params[1])
            cliff_se = float(ols_cliff.bse[1])
            cliff_t = float(ols_cliff.tvalues[1])
            cliff_p = float(ols_cliff.pvalues[1])
        else:
            cliff_pp = cliff_se = cliff_t = cliff_p = None

        transitions[label] = {
            "n_start_boom_months": int(n_b),
            "pr_stay_ge10_pct": float(len(stay_boom) / n_b * 100.0),
            "pr_decel_lt5_pct": float(len(decel_lt5) / n_b * 100.0),
            "pr_contract_lt0_pct": float(len(decel_neg) / n_b * 100.0),
            "unconditional_from_boom": summarize_shiller_slice(start_boom, f"{label}: Start Boom EG>=15%"),
            "if_stays_strong_ge10": summarize_shiller_slice(stay_boom, f"{label}: Boom -> Stays >=10%"),
            "if_moderates_5_to_10": summarize_shiller_slice(decel_mid, f"{label}: Boom -> Moderates 5..10%"),
            "if_decelerates_lt5": summarize_shiller_slice(decel_lt5, f"{label}: Boom -> Decelerates <5%"),
            "if_contracts_lt0": summarize_shiller_slice(decel_neg, f"{label}: Boom -> Contracts <0%"),
            "decel_cliff_hac_pp": cliff_pp,
            "decel_cliff_hac_se": cliff_se,
            "decel_cliff_hac_t": cliff_t,
            "decel_cliff_hac_p": cliff_p,
        }
        print(
            f"\n  TRANSITION [{label} | Start EG>=15%, N={n_b}m]: Pr(Decel<5%)={transitions[label]['pr_decel_lt5_pct']:.1f}%, Pr(Neg<0%)={transitions[label]['pr_contract_lt0_pct']:.1f}%\n"
            f"    Stays >=10% : 12M={transitions[label]['if_stays_strong_ge10'].get('mean_12m_nom_tr_pct', 0):+5.1f}%, MDD20={transitions[label]['if_stays_strong_ge10'].get('pr_mdd_20pct_12m_pct', 0):4.1f}%\n"
            f"    Decels <5%  : 12M={transitions[label]['if_decelerates_lt5'].get('mean_12m_nom_tr_pct', 0):+5.1f}%, MDD20={transitions[label]['if_decelerates_lt5'].get('pr_mdd_20pct_12m_pct', 0):4.1f}% | Cliff={cliff_pp if cliff_pp is not None else 0:+5.1f}pp (HAC t={cliff_t if cliff_t is not None else 0:+4.2f}, p={cliff_p if cliff_p is not None else 1:.4f})\n"
            f"    Contracts<0%: 12M={transitions[label]['if_contracts_lt0'].get('mean_12m_nom_tr_pct', 0):+5.1f}%, MDD20={transitions[label]['if_contracts_lt0'].get('pr_mdd_20pct_12m_pct', 0):4.1f}%"
        )

    # HISTORICAL HIGH-CAPE BULL RUN SURVIVAL SPELLS (1881-2026)
    # Identify every contiguous spell where CAPE >= 25 (and >= 30, and >= 90th causal pctl)
    # allowing <= 3-month brief dips below threshold inside a single secular regime
    df_all = df[df["date"] >= "1881-01-01"].copy().reset_index(drop=True)

    def extract_survival_spells(threshold_col: str, threshold_val: float, max_gap_months: int = 3) -> list[dict]:
        in_reg = (df_all[threshold_col] >= threshold_val).values
        spells = []
        i = 0
        n_m = len(df_all)
        while i < n_m:
            if in_reg[i]:
                start = i
                gap = 0
                end = i
                j = i + 1
                while j < n_m:
                    if in_reg[j]:
                        end = j
                        gap = 0
                    else:
                        gap += 1
                        if gap > max_gap_months:
                            break
                    j += 1
                seg = df_all.iloc[start : end + 1]
                if len(seg) >= 3:
                    p_start = float(seg["P"].iloc[0])
                    tr_start = float(seg["nom_tr_price"].iloc[0])
                    pk_idx = int(seg["P"].idxmax())
                    p_peak = float(df_all.loc[pk_idx, "P"])
                    tr_peak = float(df_all.loc[pk_idx, "nom_tr_price"])
                    d_start = seg["date"].iloc[0]
                    d_peak = df_all.loc[pk_idx, "date"]
                    d_end = seg["date"].iloc[-1]
                    months_to_peak = int(pk_idx - start)
                    total_months = int(end - start + 1)
                    gain_to_peak_price = (p_peak / p_start - 1.0) * 100.0
                    gain_to_peak_tr = (tr_peak / tr_start - 1.0) * 100.0
                    # Max drawdown AFTER peak over next 36 months
                    post_seg = df_all.iloc[pk_idx : min(n_m, pk_idx + 37)]
                    post_min_p = float(post_seg["P"].min())
                    post_peak_dd = (post_min_p / p_peak - 1.0) * 100.0
                    # Earnings growth at start vs at peak vs 12m post peak
                    eg_start = float(seg["trailing_12m_real_e_growth"].iloc[0] * 100.0) if pd.notna(seg["trailing_12m_real_e_growth"].iloc[0]) else None
                    eg_post_pk = float(df_all.loc[pk_idx, "fwd_12m_real_e_growth"] * 100.0) if pd.notna(df_all.loc[pk_idx, "fwd_12m_real_e_growth"]) else None
                    spells.append({
                        "start_date": d_start.strftime("%Y-%m"),
                        "peak_date": d_peak.strftime("%Y-%m"),
                        "end_date": d_end.strftime("%Y-%m"),
                        "duration_months": total_months,
                        "months_from_entry_to_peak": months_to_peak,
                        "entry_cape": float(seg["CAPE"].iloc[0]),
                        "peak_cape": float(seg["CAPE"].max()),
                        "price_gain_entry_to_peak_pct": gain_to_peak_price,
                        "total_ret_entry_to_peak_pct": gain_to_peak_tr,
                        "subsequent_36m_peak_to_trough_dd_pct": post_peak_dd,
                        "entry_trailing_real_eg_pct": eg_start,
                        "post_peak_12m_real_eg_pct": eg_post_pk,
                    })
                i = j
            else:
                i += 1
        return spells

    spells_p90 = extract_survival_spells("CAPE_pctl_exp", 90.0, max_gap_months=3)
    spells_cape30 = extract_survival_spells("CAPE", 30.0, max_gap_months=3)
    print("\n  HISTORICAL HIGH-CAPE SURVIVAL SPELLS (CAPE >= 30):")
    for sp in spells_cape30:
        print(
            f"    {sp['start_date']} -> Peak {sp['peak_date']} (End {sp['end_date']}): {sp['months_from_entry_to_peak']:2d}m to peak ({sp['duration_months']:2d}m spell) | "
            f"PeakCAPE={sp['peak_cape']:5.1f} | Entry->Peak TR={sp['total_ret_entry_to_peak_pct']:+6.1f}% | Post-Peak 36m DD={sp['subsequent_36m_peak_to_trough_dd_pct']:+6.1f}%"
        )

    return {
        "cape_full_thresholds": {"p80": q80_full, "p90": q90_full},
        "conditional_returns_by_cape_and_earnings": regimes,
        "earnings_deceleration_transitions": transitions,
        "survival_spells_causal_p90": spells_p90,
        "survival_spells_cape_ge30": spells_cape30,
    }


# =============================================================================
# TEST 3: STRICTLY EXPANDING-WINDOW OOS HORSE RACE (1980:H1-2025:H1) + BACKTEST
# =============================================================================

def build_semiannual_modeling_panel(mp: pd.DataFrame, sh: pd.DataFrame) -> pd.DataFrame:
    sh_clean = sh[["date", "CAPE_pctl_exp", "CAPE_mean_exp", "CAPE_sd_exp", "z_CAPE_rt"]].rename(
        columns={"CAPE_pctl_exp": "CAPE_pctl_clean"}
    )
    sh_clean["survey_date"] = sh_clean["date"].dt.strftime("%Y-%m-%d")
    df = mp.merge(
        sh_clean.drop(columns=["date"]),
        on="survey_date",
        how="left",
    )
    # Strictly causal state variables matching Framework 3 & 4 conventions
    df["HighCAPE_p75"] = (df["CAPE_pctl_clean"] >= 75.0).astype(float)
    df["HighCAPE_p80"] = (df["CAPE_pctl_clean"] >= 80.0).astype(float)
    df["LTC_u"] = (0.090 - df["LTS"]) / 0.035
    df["LTC_x_HighCAPE75"] = df["LTC_u"] * df["HighCAPE_p75"]
    df["LTC_x_zCAPE"] = df["LTC_u"] * df["z_CAPE_rt"]
    df["ret_12m_lag"] = df["sp500_log_ret_252d"]
    df["rvol_63d"] = df["sp500_rvol_63d"]
    df["vol_spike"] = df["sp500_rvol_21d"] - df["sp500_rvol_63d"]
    df["dd_252d"] = df["sp500_dd_252d"]
    df["gs10_dec"] = df["GS10"] / 100.0
    df["term_spread_dec"] = df["term_spread_10y3m_long"] / 100.0
    df["credit_spread_dec"] = df["credit_spread_baa_aaa"] / 100.0
    df["eg_nipa"] = df["CPATAX_yoy_log_rt"]
    df["eg_nipa_u"] = (df["eg_nipa"] - 0.07) / 0.10
    df["LTC_x_EGnipa"] = df["LTC_u"] * df["eg_nipa_u"]
    df["HighCAPE75_x_EGnipa"] = df["HighCAPE_p75"] * df["eg_nipa_u"]
    df["LTC_x_HighCAPE75_x_EGnipa"] = df["LTC_u"] * df["HighCAPE_p75"] * df["eg_nipa_u"]
    df["neg_ECY_u"] = -(df["ECY"] - 0.035) / 0.025
    return df


def compute_portfolio_stats(r_port_6m: np.ndarray, rf_6m: np.ndarray, weights: np.ndarray, label: str, r_bh_6m: np.ndarray = None, r_cape_6m: np.ndarray = None) -> dict:
    """Compute rigorous annualized performance, risk, Sharpe, Sortino, Calmar, and CEQ utility gains."""
    n = len(r_port_6m)
    # Geometric annualized return (2 semiannual periods per year)
    wealth = np.cumprod(1.0 + r_port_6m)
    cagr = float(wealth[-1] ** (2.0 / n) - 1.0)
    mean_ann = float(np.mean(r_port_6m) * 2.0)
    vol_ann = float(np.std(r_port_6m, ddof=1) * math.sqrt(2.0))
    ex_6m = r_port_6m - rf_6m
    ex_ann = float(np.mean(ex_6m) * 2.0)
    ex_vol = float(np.std(ex_6m, ddof=1) * math.sqrt(2.0))
    sharpe = float(ex_ann / ex_vol) if ex_vol > 1e-9 else 0.0

    # Downside deviation for Sortino (below rf)
    downside = np.minimum(ex_6m, 0.0)
    dd_vol = float(math.sqrt(np.mean(downside ** 2) * 2.0))
    sortino = float(ex_ann / dd_vol) if dd_vol > 1e-9 else 0.0

    # Max drawdown on semiannual wealth curve
    w_curve = np.concatenate([[1.0], wealth])
    pk = np.maximum.accumulate(w_curve)
    dd_series = w_curve / pk - 1.0
    max_dd = float(np.min(dd_series))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    # Average turnover per semiannual rebalance
    turnover_ann = float(np.mean(np.abs(np.diff(weights))) * 2.0) if len(weights) > 1 else 0.0

    # CRRA & Mean-Variance Certainty Equivalent (annualized)
    def ceq_mv(r, g):
        return float(np.mean(r) * 2.0 - 0.5 * g * (np.var(r, ddof=1) * 2.0))

    def ceq_crra(r, g):
        # 2 * ((E[(1+r)^(1-g)])^(1/(1-g)) - 1)
        u = np.mean(np.power(np.maximum(1.0 + r, 0.05), 1.0 - g))
        return float((u ** (1.0 / (1.0 - g)) - 1.0) * 2.0)

    ceq3_mv = ceq_mv(r_port_6m, 3.0)
    ceq5_mv = ceq_mv(r_port_6m, 5.0)
    ceq3_crra = ceq_crra(r_port_6m, 3.0)
    ceq5_crra = ceq_crra(r_port_6m, 5.0)

    out = {
        "label": label,
        "n_semiannual_periods": int(n),
        "cagr_pct": cagr * 100.0,
        "mean_ann_pct": mean_ann * 100.0,
        "vol_ann_pct": vol_ann * 100.0,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_dd_pct": max_dd * 100.0,
        "worst_6m_pct": float(np.min(r_port_6m) * 100.0),
        "avg_equity_weight_pct": float(np.mean(weights) * 100.0),
        "min_equity_weight_pct": float(np.min(weights) * 100.0),
        "ann_turnover_pct": turnover_ann * 100.0,
        "ceq_mv_g3_pct": ceq3_mv * 100.0,
        "ceq_mv_g5_pct": ceq5_mv * 100.0,
        "ceq_crra_g3_pct": ceq3_crra * 100.0,
        "ceq_crra_g5_pct": ceq5_crra * 100.0,
        "terminal_wealth_100": float(wealth[-1] * 100.0),
    }

    if r_bh_6m is not None:
        out["delta_ceq_mv_g3_vs_bh_bps"] = (ceq3_mv - ceq_mv(r_bh_6m, 3.0)) * 10000.0
        out["delta_ceq_mv_g5_vs_bh_bps"] = (ceq5_mv - ceq_mv(r_bh_6m, 5.0)) * 10000.0
        out["delta_ceq_crra_g3_vs_bh_bps"] = (ceq3_crra - ceq_crra(r_bh_6m, 3.0)) * 10000.0
        out["delta_ceq_crra_g5_vs_bh_bps"] = (ceq5_crra - ceq_crra(r_bh_6m, 5.0)) * 10000.0
        # Memmel (2003) / Jobson-Korkie Sharpe difference z-stat vs Buy-and-Hold
        ex_bh = r_bh_6m - rf_6m
        s1 = sharpe / math.sqrt(2.0)
        s2 = (np.mean(ex_bh) / np.std(ex_bh, ddof=1))
        rho = float(np.corrcoef(ex_6m, ex_bh)[0, 1]) if np.std(ex_6m) > 1e-9 else 0.0
        theta_jk = (1.0 / n) * (2.0 * (1.0 - rho) + 0.5 * (s1 ** 2 + s2 ** 2 - 2.0 * s1 * s2 * rho ** 2))
        z_jk = float((s1 - s2) / math.sqrt(max(theta_jk, 1e-12)))
        out["sharpe_diff_vs_bh"] = float(sharpe - s2 * math.sqrt(2.0))
        out["memmel_z_vs_bh"] = z_jk
        out["memmel_p_twosided_vs_bh"] = float(2.0 * stats.norm.sf(abs(z_jk)))

    if r_cape_6m is not None:
        out["delta_ceq_mv_g3_vs_cape_bps"] = (ceq3_mv - ceq_mv(r_cape_6m, 3.0)) * 10000.0
        out["delta_ceq_mv_g5_vs_cape_bps"] = (ceq5_mv - ceq_mv(r_cape_6m, 5.0)) * 10000.0
        out["delta_ceq_crra_g3_vs_cape_bps"] = (ceq3_crra - ceq_crra(r_cape_6m, 3.0)) * 10000.0
        out["delta_ceq_crra_g5_vs_cape_bps"] = (ceq5_crra - ceq_crra(r_cape_6m, 5.0)) * 10000.0

    return out


def run_test3_oos_horse_race(df: pd.DataFrame) -> tuple[dict, dict]:
    print("\n" + "=" * 82)
    print("COUNTER-MODEL TEST 3: STRICTLY EXPANDING-WINDOW OOS HORSE RACE (1980:H1-2025:H1)")
    print("                      [Zero-overlap cutoff s <= t - 2 | Pinball, LPDS, Calibration, Portfolio]")
    print("=" * 82)

    sub = df.dropna(subset=["fwd_12m_log_tr_nom", "fwd_12m_maxdd_daily", "fwd_6m_log_tr_nom"]).reset_index(drop=True)
    oos_start_idx = int(sub.index[sub["survey_date"] >= "1980-06-01"][0])
    n_oos = len(sub) - oos_start_idx
    print(f"  OOS Sample: {sub.loc[oos_start_idx, 'survey_date']} to {sub.loc[len(sub)-1, 'survey_date']} (N_OOS={n_oos}, min train N={oos_start_idx-1})")

    model_specs = {
        "Bench_Hist": [],
        "Bench_CAPE": ["HighCAPE_p75", "z_CAPE_rt"],
        "Model_A_Fragility": ["LTC_u", "HighCAPE_p75", "LTC_x_HighCAPE75"],
        "Model_A_FragilityPlus": ["LTC_u", "HighCAPE_p75", "LTC_x_HighCAPE75", "z_CAPE_rt"],
        "Model_B_BullChallenger": ["eg_nipa", "rvol_63d", "credit_spread_dec", "term_spread_dec", "ret_12m_lag"],
        "Model_B_WashoutPlus": ["eg_nipa", "rvol_63d", "vol_spike", "dd_252d", "credit_spread_dec", "term_spread_dec", "ret_12m_lag"],
        "Model_C_Parametric": [
            "LTC_u", "HighCAPE_p75", "LTC_x_HighCAPE75",
            "eg_nipa_u", "LTC_x_HighCAPE75_x_EGnipa",
            "rvol_63d", "credit_spread_dec", "term_spread_dec",
        ],
    }

    taus_all = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90]
    taus_report = [0.05, 0.10, 0.50, 0.90]
    tau_to_idx = {t: i for i, t in enumerate(taus_all)}

    all_models = list(model_specs.keys()) + ["Model_C_Ensemble"]
    pred_ret = {m: np.zeros((n_oos, len(taus_all))) for m in all_models}
    pred_mdd = {m: np.zeros((n_oos, len(taus_all))) for m in all_models}
    hist_mar05_bench = np.zeros(n_oos)
    hist_mdd05_bench = np.zeros(n_oos)

    y_ret_oos = sub.loc[oos_start_idx:, "fwd_12m_log_tr_nom"].values
    y_mdd_oos = sub.loc[oos_start_idx:, "fwd_12m_maxdd_daily"].values
    dates_oos = sub.loc[oos_start_idx:, "survey_date"].values

    for k_i, t_idx in enumerate(range(oos_start_idx, len(sub))):
        # STRICT ZERO-OVERLAP CUTOFF: s <= t_idx - 2 (indices 0 .. t_idx - 2 inclusive)
        tr = sub.iloc[: t_idx - 1]
        te = sub.iloc[t_idx : t_idx + 1]
        y_r_tr = tr["fwd_12m_log_tr_nom"].values
        y_m_tr = tr["fwd_12m_maxdd_daily"].values
        hist_mar05_bench[k_i] = float(np.quantile(y_r_tr, 0.05))
        hist_mdd05_bench[k_i] = float(np.quantile(y_m_tr, 0.05))

        for m_name, cols in model_specs.items():
            if len(cols) == 0:
                for ti, tau in enumerate(taus_all):
                    pred_ret[m_name][k_i, ti] = np.quantile(y_r_tr, tau)
                    pred_mdd[m_name][k_i, ti] = np.quantile(y_m_tr, tau)
            else:
                sc = StandardScaler().fit(tr[cols].values)
                Xtr = sc.transform(tr[cols].values)
                Xte = sc.transform(te[cols].values)
                # Regularization scaling strictly with dimensionality k (zero tuning on OOS!)
                alpha_qr = 0.005 if len(cols) <= 4 else (0.015 if len(cols) <= 6 else 0.025)
                for ti, tau in enumerate(taus_all):
                    qr_r = QuantileRegressor(quantile=tau, alpha=alpha_qr, fit_intercept=True, solver="highs").fit(Xtr, y_r_tr)
                    pred_ret[m_name][k_i, ti] = qr_r.predict(Xte)[0]
                    qr_m = QuantileRegressor(quantile=tau, alpha=alpha_qr, fit_intercept=True, solver="highs").fit(Xtr, y_m_tr)
                    pred_mdd[m_name][k_i, ti] = qr_m.predict(Xte)[0]
                # Monotone quantile rearrangement (Chernozhukov et al. 2010)
                pred_ret[m_name][k_i, :] = np.sort(pred_ret[m_name][k_i, :])
                pred_mdd[m_name][k_i, :] = np.sort(pred_mdd[m_name][k_i, :])

        # Strictly causal equal-weight quantile ensemble of Model A + Model B (zero extra parameters!)
        pred_ret["Model_C_Ensemble"][k_i, :] = np.sort(
            0.5 * pred_ret["Model_A_Fragility"][k_i, :] + 0.5 * pred_ret["Model_B_BullChallenger"][k_i, :]
        )
        pred_mdd["Model_C_Ensemble"][k_i, :] = np.sort(
            0.5 * pred_mdd["Model_A_Fragility"][k_i, :] + 0.5 * pred_mdd["Model_B_BullChallenger"][k_i, :]
        )

    # 1. QUANTILE PINBALL LOSSES + PAIRWISE DIEBOLD-MARIANO TESTS (A vs B, C vs A, C vs B)
    pinball_results = {}
    for target_name, y_true, p_dict in [
        ("fwd_12m_log_tr_nom", y_ret_oos, pred_ret),
        ("fwd_12m_maxdd_daily", y_mdd_oos, pred_mdd),
    ]:
        pinball_results[target_name] = {"by_quantile": {}, "pairwise_dm": {}}
        print(f"\n  --- OOS Quantile Pinball Loss: {target_name} (N_OOS={n_oos}) ---")
        for tau in taus_report:
            ti = tau_to_idx[tau]
            t_key = f"{tau:.2f}"
            l_map = {m: pinball_vec(y_true, p_dict[m][:, ti], tau) for m in all_models}
            l_hist_m = float(l_map["Bench_Hist"].mean())
            l_cape_m = float(l_map["Bench_CAPE"].mean())

            pinball_results[target_name]["by_quantile"][t_key] = {}
            line = f"    tau={t_key}: "
            for m in all_models:
                lm = float(l_map[m].mean())
                sk_h = (1.0 - lm / l_hist_m) * 100.0
                sk_c = (1.0 - lm / l_cape_m) * 100.0
                pinball_results[target_name]["by_quantile"][t_key][m] = {
                    "pinball_loss": lm,
                    "skill_vs_hist_pct": sk_h,
                    "skill_vs_cape_pct": sk_c,
                    "dm_vs_hist": dm_hac_test(l_map[m], l_map["Bench_Hist"]) if m != "Bench_Hist" else None,
                    "dm_vs_cape": dm_hac_test(l_map[m], l_map["Bench_CAPE"]) if m not in ("Bench_Hist", "Bench_CAPE") else None,
                }
                if m in ("Bench_Hist", "Model_A_Fragility", "Model_B_BullChallenger", "Model_C_Parametric", "Model_C_Ensemble"):
                    line += f"{m.replace('Model_','').replace('Bench_','')[:10]}={lm:.4f}({sk_h:+4.1f}%) | "
            print(line.rstrip(" | "))

            # Pairwise Head-to-Head DM tests
            pairs = [
                ("A_vs_B", "Model_A_Fragility", "Model_B_BullChallenger"),
                ("A_vs_BWash", "Model_A_Fragility", "Model_B_WashoutPlus"),
                ("CParam_vs_A", "Model_C_Parametric", "Model_A_Fragility"),
                ("CParam_vs_B", "Model_C_Parametric", "Model_B_BullChallenger"),
                ("CEns_vs_A", "Model_C_Ensemble", "Model_A_Fragility"),
                ("CEns_vs_B", "Model_C_Ensemble", "Model_B_BullChallenger"),
                ("CEns_vs_Hist", "Model_C_Ensemble", "Bench_Hist"),
                ("CEns_vs_CAPE", "Model_C_Ensemble", "Bench_CAPE"),
            ]
            pinball_results[target_name]["pairwise_dm"][t_key] = {
                pname: dm_hac_test(l_map[m1], l_map[m2]) for pname, m1, m2 in pairs
            }
            if tau in (0.05, 0.10, 0.50):
                p_ab = pinball_results[target_name]["pairwise_dm"][t_key]["A_vs_B"]
                p_ca = pinball_results[target_name]["pairwise_dm"][t_key]["CEns_vs_A"]
                p_cb = pinball_results[target_name]["pairwise_dm"][t_key]["CEns_vs_B"]
                p_cp_a = pinball_results[target_name]["pairwise_dm"][t_key]["CParam_vs_A"]
                print(
                    f"      DM(t, p1s): A vs B={p_ab['dm_t']:+5.2f}({p_ab['p_onesided_m1_better']:.3f}) | "
                    f"C_Ens vs A={p_ca['dm_t']:+5.2f}({p_ca['p_onesided_m1_better']:.3f}) | "
                    f"C_Ens vs B={p_cb['dm_t']:+5.2f}({p_cb['p_onesided_m1_better']:.3f}) | "
                    f"C_Par vs A={p_cp_a['dm_t']:+5.2f}({p_cp_a['p_onesided_m1_better']:.3f})"
                )

    # 2. FULL DENSITY EVALUATION: ABG SKEWED-T LOG-PREDICTIVE SCORES (LPDS), LEFT-TAIL CSL, CRPS & PIT CALIBRATION
    print("\n  --- OOS ABG Skewed-t Log-Predictive Density Scores (LPDS), CRPS & Calibration ---")
    lpds_vec = {m: np.zeros(n_oos) for m in all_models}
    csl_vec = {m: np.zeros(n_oos) for m in all_models}
    crps_vec = {m: np.zeros(n_oos) for m in all_models}
    pit_vec = {m: np.zeros(n_oos) for m in all_models}
    oos_mar05_skewt = {m: np.zeros(n_oos) for m in all_models}

    for m in all_models:
        for k_i in range(n_oos):
            st = fit_abg_skewt(pred_ret[m][k_i, :], np.array(taus_all))
            sc = score_abg_density(st, float(y_ret_oos[k_i]))
            lpds_vec[m][k_i] = sc["log_score"]
            csl_vec[m][k_i] = sc["left_tail_csl"]
            crps_vec[m][k_i] = sc["crps"]
            pit_vec[m][k_i] = sc["pit"]
            oos_mar05_skewt[m][k_i] = st["MaR_05"]

    density_results = {"models": {}, "pairwise_dm_lpds": {}, "pairwise_dm_csl": {}, "pairwise_dm_crps": {}}
    # Also compute bottom-20% realized episodes LPDS (where actual 12M return <= 20th pctl!)
    q20_realized = float(np.quantile(y_ret_oos, 0.20))
    bad_mask = y_ret_oos <= q20_realized

    for m in all_models:
        ks_stat, ks_p = stats.kstest(pit_vec[m], "uniform")
        cal_ret = {}
        cal_mdd = {}
        for ti, tau in enumerate(taus_all):
            cal_ret[f"{tau:.2f}"] = kupiec_uc_test((y_ret_oos <= pred_ret[m][:, ti]).astype(int), tau)
            cal_mdd[f"{tau:.2f}"] = kupiec_uc_test((y_mdd_oos <= pred_mdd[m][:, ti]).astype(int), tau)
        # Mean absolute calibration error across the 6 quantiles
        mace_ret = float(np.mean([abs(cal_ret[f"{t:.2f}"]["empirical_rate"] - t) for t in taus_all]))
        mace_mdd = float(np.mean([abs(cal_mdd[f"{t:.2f}"]["empirical_rate"] - t) for t in taus_all]))

        density_results["models"][m] = {
            "mean_lpds": float(lpds_vec[m].mean()),
            "mean_lpds_bottom20_realized": float(lpds_vec[m][bad_mask].mean()),
            "mean_left_tail_csl": float(csl_vec[m].mean()),
            "mean_crps": float(crps_vec[m].mean()),
            "pit_ks_stat": float(ks_stat),
            "pit_ks_p": float(ks_p),
            "pit_mean": float(pit_vec[m].mean()),
            "pit_sd": float(pit_vec[m].std(ddof=1)),
            "calibration_ret_mace": mace_ret,
            "calibration_mdd_mace": mace_mdd,
            "calibration_ret": cal_ret,
            "calibration_mdd": cal_mdd,
        }
        print(
            f"    {m:22s}: LPDS={lpds_vec[m].mean():+.4f} | TailCSL={csl_vec[m].mean():+.4f} | "
            f"CRPS={crps_vec[m].mean():.4f} | PIT_KS_p={ks_p:.3f} | Ret_Cal_p05={cal_ret['0.05']['empirical_rate']*100:4.1f}% (MACE={mace_ret*100:.1f}pp)"
        )

    dm_pairs = [
        ("A_vs_B", "Model_A_Fragility", "Model_B_BullChallenger"),
        ("A_vs_Hist", "Model_A_Fragility", "Bench_Hist"),
        ("B_vs_Hist", "Model_B_BullChallenger", "Bench_Hist"),
        ("CParam_vs_A", "Model_C_Parametric", "Model_A_Fragility"),
        ("CParam_vs_B", "Model_C_Parametric", "Model_B_BullChallenger"),
        ("CEns_vs_A", "Model_C_Ensemble", "Model_A_Fragility"),
        ("CEns_vs_B", "Model_C_Ensemble", "Model_B_BullChallenger"),
        ("CEns_vs_Hist", "Model_C_Ensemble", "Bench_Hist"),
        ("CEns_vs_CAPE", "Model_C_Ensemble", "Bench_CAPE"),
    ]
    for pname, m1, m2 in dm_pairs:
        density_results["pairwise_dm_lpds"][pname] = dm_hac_test(lpds_vec[m1], lpds_vec[m2], higher_is_better=True)
        density_results["pairwise_dm_csl"][pname] = dm_hac_test(csl_vec[m1], csl_vec[m2], higher_is_better=True)
        density_results["pairwise_dm_crps"][pname] = dm_hac_test(crps_vec[m1], crps_vec[m2], higher_is_better=False)

    print("    Pairwise Density DM Tests (positive t on LPDS/CSL = M1 beats M2):")
    for pname in ["A_vs_B", "CEns_vs_A", "CEns_vs_B", "CEns_vs_Hist", "CParam_vs_A", "CParam_vs_B"]:
        dl = density_results["pairwise_dm_lpds"][pname]
        dc = density_results["pairwise_dm_csl"][pname]
        print(f"      {pname:14s}: LPDS diff={dl['mean_diff']:+.4f} (t={dl['dm_t']:+5.2f}, p1s={dl['p_onesided_m1_better']:.3f}) | TailCSL diff={dc['mean_diff']:+.4f} (t={dc['dm_t']:+5.2f}, p1s={dc['p_onesided_m1_better']:.3f})")

    # 3. DYNAMIC OUT-OF-SAMPLE PORTFOLIO RISK-MANAGEMENT BACKTEST (NON-OVERLAPPING 6M REBALANCING, 1980:H1-2025:H1)
    print("\n  --- Dynamic OOS Portfolio Risk-Management Backtest (Non-Overlapping 6M, 1980:H1-2025:H1, 10bps TC) ---")
    r_eq_6m = np.exp(sub.loc[oos_start_idx:, "fwd_6m_log_tr_nom"].values) - 1.0
    rf_6m = (sub.loc[oos_start_idx:, "TB3MS"].values / 100.0) / 2.0
    cape_pctl_oos = sub.loc[oos_start_idx:, "CAPE_pctl_clean"].values
    tc_rate = 0.0010  # 10 bps one-way institutional transaction cost

    # Smooth tail-risk budget rule (ZERO look-ahead):
    # Risk budget B_t = 1.0 * abs(expanding historical median MaR-5% / MaxDD-5%) -> if predicted tail risk
    # exceeds budget (e.g. predicted MaR-5% = -35% vs budget -20%), smoothly scale weight w_t = clip(B / |risk_hat|, 0.25, 1.0).
    # We test TWO transparent risk-budget triggers:
    #   (A) Combined Tail-Risk Budget using predicted 12M MaR-5% (returns) & MaxDD-5% (drawdowns):
    #       tail_signal = 0.5 * (|MaR_05_hat| / |Hist_MaR_05|) + 0.5 * (|MaxDD_05_hat| / |Hist_MaxDD_05|)
    #       When tail_signal <= 1.0 (normal/benign tail risk): w_t = 1.00 (stay fully invested!)
    #       When tail_signal > 1.0 (elevated tail risk): w_t = clip(1.0 / tail_signal^1.5, 0.25, 1.00)
    #   (B) Pure MaxDD-5% Risk Budget: w_t = clip(|Hist_MaxDD_05| / max(|MaxDD_05_hat|, 0.05), 0.25, 1.00)
    #   (C) Pure MaR-5% Risk Budget:   w_t = clip(|Hist_MaR_05| / max(|MaR_05_hat|, 0.05), 0.25, 1.00)

    def run_backtest_suite(rule_name: str, weight_fn) -> dict:
        strat_returns = {}
        strat_weights = {}

        # 1. Buy and Hold
        w_bh = np.ones(n_oos)
        strat_weights["Buy_and_Hold"] = w_bh
        strat_returns["Buy_and_Hold"] = r_eq_6m.copy()

        # 2. Naive Bear Short / Cash whenever CAPE >= 80th causal pctl (tests cost of naive bearishness!)
        w_naive_cash = np.where(cape_pctl_oos >= 80.0, 0.0, 1.0)
        w_naive_short = np.where(cape_pctl_oos >= 80.0, -0.5, 1.0)
        for nm, w_arr in [("Naive_Bear_Cash_HighCAPE", w_naive_cash), ("Naive_Bear_Short50_HighCAPE", w_naive_short)]:
            dw = np.abs(np.concatenate([[0.0], np.diff(w_arr)]))
            r_p = w_arr * r_eq_6m + (1.0 - w_arr) * rf_6m - tc_rate * dw
            strat_weights[nm] = w_arr
            strat_returns[nm] = r_p

        # 3. Model-driven dynamic risk-budget strategies
        for m in ["Bench_CAPE", "Model_A_Fragility", "Model_B_BullChallenger", "Model_B_WashoutPlus", "Model_C_Parametric", "Model_C_Ensemble"]:
            mar05_m = pred_ret[m][:, tau_to_idx[0.05]]
            mdd05_m = pred_mdd[m][:, tau_to_idx[0.05]]
            w_arr = weight_fn(mar05_m, mdd05_m, hist_mar05_bench, hist_mdd05_bench)
            dw = np.abs(np.concatenate([[0.0], np.diff(w_arr)]))
            r_p = w_arr * r_eq_6m + (1.0 - w_arr) * rf_6m - tc_rate * dw
            strat_weights[m] = w_arr
            strat_returns[m] = r_p

        # 4. Constant-weight static benchmark matched to Model_C_Ensemble average equity weight!
        w_avg_c = float(np.mean(strat_weights["Model_C_Ensemble"]))
        w_stat = np.full(n_oos, w_avg_c)
        strat_weights["Static_MatchedWeight"] = w_stat
        strat_returns["Static_MatchedWeight"] = w_stat * r_eq_6m + (1.0 - w_stat) * rf_6m

        r_bh = strat_returns["Buy_and_Hold"]
        r_cape = strat_returns["Bench_CAPE"]
        res = {"rule_name": rule_name, "strategies": {}}
        for s_name in [
            "Buy_and_Hold", "Static_MatchedWeight", "Bench_CAPE",
            "Naive_Bear_Cash_HighCAPE", "Naive_Bear_Short50_HighCAPE",
            "Model_A_Fragility", "Model_B_BullChallenger", "Model_B_WashoutPlus",
            "Model_C_Parametric", "Model_C_Ensemble",
        ]:
            res["strategies"][s_name] = compute_portfolio_stats(
                strat_returns[s_name], rf_6m, strat_weights[s_name], s_name, r_bh_6m=r_bh, r_cape_6m=r_cape
            )
        return res

    def rule_combined(mar05, mdd05, h_mar, h_mdd):
        # Ratio > 1 means predicted left-tail risk is WORSE than expanding historical 5th percentile
        rat_r = np.maximum(-mar05, 0.01) / np.maximum(-h_mar, 0.05)
        rat_d = np.maximum(-mdd05, 0.01) / np.maximum(-h_mdd, 0.05)
        sig = 0.5 * rat_r + 0.5 * rat_d
        return np.clip(np.where(sig <= 1.0, 1.0, 1.0 / (sig ** 1.5)), 0.25, 1.0)

    def rule_mdd05_only(mar05, mdd05, h_mar, h_mdd):
        rat_d = np.maximum(-mdd05, 0.01) / np.maximum(-h_mdd, 0.05)
        return np.clip(np.where(rat_d <= 1.0, 1.0, 1.0 / (rat_d ** 1.5)), 0.25, 1.0)

    def rule_mar05_only(mar05, mdd05, h_mar, h_mdd):
        rat_r = np.maximum(-mar05, 0.01) / np.maximum(-h_mar, 0.05)
        return np.clip(np.where(rat_r <= 1.0, 1.0, 1.0 / (rat_r ** 1.5)), 0.25, 1.0)

    bt_combined = run_backtest_suite("Combined_MaR05_MaxDD05_RiskBudget", rule_combined)
    bt_mdd = run_backtest_suite("MaxDD05_RiskBudget", rule_mdd05_only)
    bt_mar = run_backtest_suite("MaR05_RiskBudget", rule_mar05_only)

    for s_name, st in bt_combined["strategies"].items():
        print(
            f"    {s_name:27s} | CAGR={st['cagr_pct']:+5.2f}% | Vol={st['vol_ann_pct']:5.2f}% | "
            f"Sharpe={st['sharpe']:+5.3f} | Sortino={st['sortino']:+5.3f} | Calmar={st['calmar']:+5.3f} | "
            f"MaxDD={st['max_dd_pct']:+6.1f}% | AvgW={st['avg_equity_weight_pct']:5.1f}% | "
            f"dCEQ5_BH={st.get('delta_ceq_crra_g5_vs_bh_bps', 0):+6.0f}bp | dCEQ5_CAPE={st.get('delta_ceq_crra_g5_vs_cape_bps', 0):+6.0f}bp"
        )

    # Save OOS predictions series for transparency & diagnostics
    oos_diag = {
        "dates": list(dates_oos),
        "n_oos": int(n_oos),
        "model_specs": model_specs,
    }

    return {
        "window": [str(dates_oos[0]), str(dates_oos[-1])],
        "n_oos": int(n_oos),
        "model_specs": model_specs,
        "quantile_pinball_horse_race": pinball_results,
        "density_lpds_crps_calibration": density_results,
        "portfolio_backtest_combined_risk_budget": bt_combined,
        "portfolio_backtest_mdd05_only": bt_mdd,
        "portfolio_backtest_mar05_only": bt_mar,
    }, oos_diag


# =============================================================================
# TEST 4: FORENSIC CROSS-ASSET LIVE DIAGNOSTIC OF LATE NOVEMBER 2026
# =============================================================================

def run_test4_live_nov2026_forensics(md: pd.DataFrame, sh: pd.DataFrame, mm: pd.DataFrame, mp: pd.DataFrame, cftc: pd.DataFrame, snap: dict, df_semi: pd.DataFrame) -> dict:
    print("\n" + "=" * 82)
    print("COUNTER-MODEL TEST 4: FORENSIC CROSS-ASSET DIAGNOSTIC OF LATE NOVEMBER 2026")
    print("=" * 82)

    # 1. Exact day-by-day Oct 6 - Nov 27, 2026 tape & Nov 20 - Nov 27 divergence table
    tape = md[(md["date"] >= "2026-10-06") & (md["date"] <= "2026-11-27")].copy()
    tape_nov20_27 = md[(md["date"] >= "2026-11-19") & (md["date"] <= "2026-11-27")].copy()

    r_oct06 = md[md["date"] == "2026-10-06"].iloc[0]
    r_nov20 = md[md["date"] == "2026-11-20"].iloc[0]
    r_nov25 = md[md["date"] == "2026-11-25"].iloc[0]
    r_nov27 = md[md["date"] == "2026-11-27"].iloc[0]

    day_by_day_bounce = []
    for _, row in tape_nov20_27.iterrows():
        day_by_day_bounce.append({
            "date": row["date"].strftime("%Y-%m-%d"),
            "sp500_close": float(row["sp500_close"]),
            "pct_from_nov20_trough": float((row["sp500_close"] / r_nov20["sp500_close"] - 1.0) * 100.0),
            "dd_from_oct06_ath_pct": float(row["sp500_dd_ath"] * 100.0),
            "volume_bn": float(row["sp500_volume"] / 1e9),
            "vix": float(row["vix"]),
            "vvix": float(row["vvix"]),
            "skew": float(row["skew"]),
            "dspx": float(row["dspx"]),
            "rvol_21d_pct": float(row["sp500_rvol_21d"] * 100.0),
            "vrp_21d_pts": float(row["vrp_21d_vol_pts"]),
            "tnx_10y_pct": float(row["tnx_10y"]),
            "hy_oas_exact_pct": float(row["BAMLH0A0HYM2_exact"]) if pd.notna(row["BAMLH0A0HYM2_exact"]) else None,
            "ig_oas_exact_pct": float(row["BAMLC0A0CM_exact"]) if pd.notna(row["BAMLC0A0CM_exact"]) else None,
            "baa10y_exact_pct": float(row["BAA10Y_exact"]) if pd.notna(row["BAA10Y_exact"]) else None,
            "hyg_lqd_ratio": float(row["hyg_lqd_ratio"]),
            "rsp_spy_ratio": float(row["rsp_spy_ratio"]),
            "ndx_spx_ratio": float(row["ndx_spx_ratio"]),
        })

    print("  DAY-BY-DAY REBOUND FORENSICS (Nov 19 - Nov 27, 2026):")
    for r in day_by_day_bounce:
        hy_s = f"{r['hy_oas_exact_pct']:.2f}%" if r["hy_oas_exact_pct"] is not None else "  N/A"
        ig_s = f"{r['ig_oas_exact_pct']:.2f}%" if r["ig_oas_exact_pct"] is not None else "  N/A"
        print(
            f"    {r['date']}: SPX={r['sp500_close']:7.2f} ({r['pct_from_nov20_trough']:+5.2f}% vs trough) | Vol={r['volume_bn']:.2f}B | "
            f"VIX={r['vix']:5.2f} | VRP={r['vrp_21d_pts']:+5.2f} | SKEW={r['skew']:6.2f} | HY_OAS={hy_s} | IG={ig_s} | HYG/LQD={r['hyg_lqd_ratio']:.4f}"
        )

    # 2. Exact Historical Percentiles of Every Live Signal
    def pctl_of(series: pd.Series, val: float) -> float:
        s = series.dropna()
        return float((s <= val).mean() * 100.0)

    # Compute RSP/SPY 37-day (Oct 6 to Nov 27 = 37 trading days) % change history since 2003
    md_tmp = md.copy()
    md_tmp["rsp_spy_37d_pct"] = (md_tmp["rsp_spy_ratio"] / md_tmp["rsp_spy_ratio"].shift(37) - 1.0) * 100.0
    md_tmp["ndx_spx_37d_pct"] = (md_tmp["ndx_spx_ratio"] / md_tmp["ndx_spx_ratio"].shift(37) - 1.0) * 100.0

    # Shiller E 9M growth (Dec 2025 -> Sep 2026) and 12M growth (Sep 2025 -> Sep 2026)
    e_dec25 = float(sh[sh["date"] == "2025-12-01"]["E"].iloc[0])
    e_sep25 = float(sh[sh["date"] == "2025-09-01"]["E"].iloc[0])
    e_sep26 = float(sh[sh["date"] == "2026-09-01"]["E"].iloc[0])
    shiller_e_9m_pct = (e_sep26 / e_dec25 - 1.0) * 100.0
    shiller_e_12m_nom_pct = (e_sep26 / e_sep25 - 1.0) * 100.0
    shiller_e_12m_real_pct = (math.exp(float(sh[sh["date"] == "2026-09-01"]["trailing_12m_real_e_growth"].iloc[0])) - 1.0) * 100.0

    # When was RSP/SPY last at 0.2998?
    rsp_prior = md[(md["date"] < "2026-10-01") & (md["rsp_spy_ratio"] >= float(r_nov27["rsp_spy_ratio"]))]
    rsp_last_seen = rsp_prior["date"].max().strftime("%Y-%m-%d") if len(rsp_prior) > 0 else None

    scorecard = {
        "bullish_reset_signals": {
            "rsp_spy_oct06_to_nov27_pct": float((r_nov27["rsp_spy_ratio"] / r_oct06["rsp_spy_ratio"] - 1.0) * 100.0),
            "rsp_spy_37d_surge_hist_pctl_since_2003": pctl_of(md_tmp["rsp_spy_37d_pct"], float((r_nov27["rsp_spy_ratio"] / r_oct06["rsp_spy_ratio"] - 1.0) * 100.0)),
            "rsp_spy_level_last_seen_before_oct2026": rsp_last_seen,
            "ndx_spx_oct06_to_nov27_pct": float((r_nov27["ndx_spx_ratio"] / r_oct06["ndx_spx_ratio"] - 1.0) * 100.0),
            "vix_collapse_nov20_to_nov27_pts": float(r_nov27["vix"] - r_nov20["vix"]),
            "vix_collapse_nov20_to_nov27_pct": float((r_nov27["vix"] / r_nov20["vix"] - 1.0) * 100.0),
            "nfci_nov20": float(snap["rates_and_credit"]["nfci_2026_11_20"]),
            "nfci_hist_pctl_since_1971": pctl_of(md["NFCI"], float(snap["rates_and_credit"]["nfci_2026_11_20"])),
            "t10y2y_nov27_pct": float(snap["rates_and_credit"]["t10y2y_nov27"]),
            "t10y3m_nov27_pct": float(snap["rates_and_credit"]["t10y3m_nov27"]),
            "shiller_e_9m_growth_dec25_to_sep26_pct": shiller_e_9m_pct,
            "shiller_e_12m_nom_growth_sep26_pct": shiller_e_12m_nom_pct,
            "shiller_e_12m_real_growth_sep26_pct": shiller_e_12m_real_pct,
            "shiller_real_eg_hist_pctl_since_1872": pctl_of((np.exp(sh["trailing_12m_real_e_growth"]) - 1.0) * 100.0, shiller_e_12m_real_pct),
            "nipa_cpatax_yoy_rt_pct": float(mm[mm["date"] == "2026-10-01"]["CPATAX_yoy_log_rt"].iloc[0] * 100.0),
            "cftc_am_3w_unwind_pp": float(snap["institutional_positioning_cftc_tff"]["emini_am_3w_unwind_pp"]),
            "cftc_am_z156w": float(snap["institutional_positioning_cftc_tff"]["emini_am_z156w"]),
            "cftc_am_pctl_156w": float(snap["institutional_positioning_cftc_tff"]["emini_am_pctl_156w"]),
            "cftc_lev_short_cover_oct06_to_nov17_pp": float(
                cftc[cftc["report_date"] == "2026-11-17"]["lev_net_pct_oi"].iloc[0]
                - cftc[cftc["report_date"] == "2026-10-06"]["lev_net_pct_oi"].iloc[0]
            ),
        },
        "bearish_structural_trap_signals": {
            "hy_oas_oct06_pct": float(r_oct06["BAMLH0A0HYM2_exact"]),
            "hy_oas_nov20_trough_pct": float(r_nov20["BAMLH0A0HYM2_exact"]),
            "hy_oas_nov25_new_wide_pct": float(r_nov25["BAMLH0A0HYM2_exact"]),
            "hy_oas_chg_oct06_to_nov25_bps": float((r_nov25["BAMLH0A0HYM2_exact"] - r_oct06["BAMLH0A0HYM2_exact"]) * 100.0),
            "hy_oas_chg_nov20_to_nov25_bps": float((r_nov25["BAMLH0A0HYM2_exact"] - r_nov20["BAMLH0A0HYM2_exact"]) * 100.0),
            "hy_oas_pctl_post_nov2023": pctl_of(md["BAMLH0A0HYM2_exact"], float(r_nov25["BAMLH0A0HYM2_exact"])),
            "ig_oas_oct06_to_nov25_bps": float((r_nov25["BAMLC0A0CM_exact"] - r_oct06["BAMLC0A0CM_exact"]) * 100.0),
            "hyg_lqd_oct06_to_nov27_pct": float((r_nov27["hyg_lqd_ratio"] / r_oct06["hyg_lqd_ratio"] - 1.0) * 100.0),
            "hyg_lqd_nov20_to_nov27_pct": float((r_nov27["hyg_lqd_ratio"] / r_nov20["hyg_lqd_ratio"] - 1.0) * 100.0),
            "tnx_10y_nov27_pct": float(r_nov27["tnx_10y"]),
            "tnx_10y_hist_pctl_since_2000": pctl_of(md[md["date"] >= "2000-01-01"]["DGS10"], float(r_nov27["tnx_10y"])),
            "cape_nov27_mtm": float(snap["valuation_shiller"]["cape_2026_11_27_mtm_implied"]),
            "cape_nov27_mtm_pctl_since_1881": pctl_of(sh["CAPE"], float(snap["valuation_shiller"]["cape_2026_11_27_mtm_implied"])),
            "ecy_oct_pct": float(snap["valuation_shiller"]["ecy_2026_10_pct"]),
            "ecy_nov_pct": float(snap["valuation_shiller"]["ecy_2026_11_published_pct"]),
            "ecy_oct_pctl_since_1881": pctl_of(sh["ECY"] * 100.0, float(snap["valuation_shiller"]["ecy_2026_10_pct"])),
            "ecy_nov_pctl_since_1881": pctl_of(sh["ECY"] * 100.0, float(snap["valuation_shiller"]["ecy_2026_11_published_pct"])),
            "skew_nov27": float(r_nov27["skew"]),
            "skew_nov20_to_nov27_pts": float(r_nov27["skew"] - r_nov20["skew"]),
            "skew_hist_pctl_since_1990": pctl_of(md["skew"], float(r_nov27["skew"])),
            "vvix_nov27": float(r_nov27["vvix"]),
            "vvix_hist_pctl_since_2007": pctl_of(md["vvix"], float(r_nov27["vvix"])),
            "dspx_nov27": float(r_nov27["dspx"]),
            "dspx_hist_pctl_since_2024": pctl_of(md["dspx"], float(r_nov27["dspx"])),
            "rvol_21d_nov27_pct": float(r_nov27["sp500_rvol_21d"] * 100.0),
            "vrp_21d_nov27_pts": float(r_nov27["vrp_21d_vol_pts"]),
            "vrp_21d_hist_pctl_since_1990": pctl_of(md["vrp_21d_vol_pts"], float(r_nov27["vrp_21d_vol_pts"])),
            "cftc_am_net_pct_oi_nov17": float(snap["institutional_positioning_cftc_tff"]["emini_am_net_pct_oi"]),
            "cftc_am_pctl_since_2006": float(snap["institutional_positioning_cftc_tff"]["emini_am_pctl_exp"]),
            "cftc_am_median_since_2006": float(cftc["am_net_pct_oi"].median()),
            "ws_dispersion_iqr_med_pct": float(snap["expectations_and_dispersion"]["ws_2026_cohort_IQR_over_Med_pct_T0_to_T1"][1]),
            "ws_lts_pct": float(snap["expectations_and_dispersion"]["ws_2026_cohort_LTS_pct_T0_to_T1"][1]),
        },
    }

    # 3. HISTORICAL CONDITIONAL TESTS OF THE EXACT NOV 2026 CROSS-ASSET ANOMALIES!
    px = md["sp500_close"].values
    n = len(md)
    high252 = pd.Series(px).rolling(252, min_periods=60).max().values
    dd252 = px / high252 - 1.0

    def eval_daily_signal(mask: np.ndarray, label: str, decluster: int = 63) -> dict:
        idxs = np.where(mask)[0]
        kept = []
        for idx in idxs:
            if idx + 252 >= n or md["date"].iloc[idx].year == 2026:
                continue
            if len(kept) == 0 or idx - kept[-1] >= decluster:
                kept.append(idx)
        if len(kept) == 0:
            return {"label": label, "n": 0}
        r3 = np.array([(px[i + 63] / px[i] - 1.0) * 100.0 for i in kept])
        r6 = np.array([(px[i + 126] / px[i] - 1.0) * 100.0 for i in kept])
        r12 = np.array([(px[i + 252] / px[i] - 1.0) * 100.0 for i in kept])
        mdd12 = np.array([(px[i + 1 : i + 253].min() / px[i] - 1.0) * 100.0 for i in kept])
        bear20 = np.array([(px[i + 1 : i + 253].min() / high252[i] - 1.0) <= -0.20 for i in kept])
        dates_s = [md["date"].iloc[i].strftime("%Y-%m-%d") for i in kept]
        return {
            "label": label,
            "n": int(len(kept)),
            "dates": dates_s,
            "mean_3m_pct": float(r3.mean()),
            "mean_6m_pct": float(r6.mean()),
            "mean_12m_pct": float(r12.mean()),
            "med_12m_pct": float(np.median(r12)),
            "win_12m_pct": float((r12 > 0).mean() * 100.0),
            "pr_bear20_12m_pct": float(bear20.mean() * 100.0),
            "mean_12m_maxdd_from_signal_pct": float(mdd12.mean()),
            "worst_12m_maxdd_from_signal_pct": float(mdd12.min()),
        }

    # Anomaly A: Deeply Negative VRP (vrp_21d <= -5 vol pts) while off 52W high by 5%-18% (post-1990)
    anom_neg_vrp = eval_daily_signal(
        (md["vrp_21d_vol_pts"].values <= -5.0) & (dd252 <= -0.05) & (dd252 >= -0.18),
        "Negative VRP (<= -5 vol pts) in -5% to -18% Pullback (1990-2025)",
    )
    # Anomaly B: SKEW >= 145 while VIX >= 20 (rare crash-put demand during elevated vol!)
    anom_skew_vix = eval_daily_signal(
        (md["skew"].values >= 145.0) & (md["vix"].values >= 20.0),
        "Elevated VIX (>=20) + Extreme SKEW (>=145) Simultaneously (1990-2025)",
    )
    # Anomaly C: Breadth surge RSP/SPY >= +5% over 40d during a >=8% SPX pullback (2003-2025)
    rsp_40d = (md["rsp_spy_ratio"] / md["rsp_spy_ratio"].shift(40) - 1.0).values
    anom_rsp_surge = eval_daily_signal(
        (rsp_40d >= 0.05) & (pd.Series(dd252).rolling(10).min().values <= -0.08),
        "Equal-Weight Breadth Surge (RSP/SPY >= +5% in 40d) During >=8% Pullback (2003-2025)",
    )
    # Anomaly D: Credit-vs-Equity Divergence: SPX bounces >= +4% off a >=10% pullback, BUT BAA10Y fails to tighten (5d chg >= 0) vs tightens (5d chg < 0) (1986-2025)
    low5 = pd.Series(px).rolling(6).min().values
    b5 = px / low5 - 1.0
    mdd5 = pd.Series(dd252).rolling(6).min().values
    baa5d_chg = (md["BAA10Y"] - md["BAA10Y"].shift(5)).values
    anom_cred_div_bad = eval_daily_signal(
        (mdd5 <= -0.10) & (mdd5 >= -0.20) & (b5 >= 0.04) & (baa5d_chg >= 0.0),
        "Pullback Bounce (>=+4%) WITHOUT Credit Confirmation (BAA10Y flat/wider, 1986-2025)",
    )
    anom_cred_div_good = eval_daily_signal(
        (mdd5 <= -0.10) & (mdd5 >= -0.20) & (b5 >= 0.04) & (baa5d_chg < 0.0),
        "Pullback Bounce (>=+4%) WITH Credit Confirmation (BAA10Y tightening, 1986-2025)",
    )

    # Anomaly E: CFTC Asset Manager >85th historical pctl with 3-week unwind <= -3pp (2006-2025)
    cftc_ev = cftc.copy()
    cftc_ev["am_3w_chg"] = cftc_ev["am_net_pct_oi"] - cftc_ev["am_net_pct_oi"].shift(3)
    cftc_merged = pd.merge_asof(cftc_ev.sort_values("report_date"), md[["date", "sp500_close"]].rename(columns={"date": "report_date"}), on="report_date", direction="backward")
    # Forward 26w and 52w returns on weekly CFTC grid
    cftc_merged["fwd_26w_pct"] = (cftc_merged["sp500_close"].shift(-26) / cftc_merged["sp500_close"] - 1.0) * 100.0
    cftc_merged["fwd_52w_pct"] = (cftc_merged["sp500_close"].shift(-52) / cftc_merged["sp500_close"] - 1.0) * 100.0
    c_mask = (cftc_merged["am_pctl_exp"] >= 85.0) & (cftc_merged["am_3w_chg"] <= -3.0) & (cftc_merged["report_date"] < "2025-11-01")
    c_idxs = np.where(c_mask)[0]
    c_kept = []
    for ci in c_idxs:
        if len(c_kept) == 0 or ci - c_kept[-1] >= 13:
            c_kept.append(ci)
    c_sub = cftc_merged.iloc[c_kept]
    anom_cftc = {
        "label": "CFTC AM >=85th Hist Pctl + 3W Unwind <= -3pp (2006-2025)",
        "n": int(len(c_sub)),
        "dates": [d.strftime("%Y-%m-%d") for d in c_sub["report_date"]],
        "mean_26w_pct": float(c_sub["fwd_26w_pct"].mean()) if len(c_sub) > 0 else None,
        "mean_52w_pct": float(c_sub["fwd_52w_pct"].mean()) if len(c_sub) > 0 else None,
        "win_52w_pct": float((c_sub["fwd_52w_pct"] > 0).mean() * 100.0) if len(c_sub) > 0 else None,
    }

    anomalies = {
        "negative_vrp_in_pullback": anom_neg_vrp,
        "high_vix_plus_extreme_skew": anom_skew_vix,
        "rsp_spy_breadth_surge_in_pullback": anom_rsp_surge,
        "bounce_without_credit_confirmation": anom_cred_div_bad,
        "bounce_with_credit_confirmation": anom_cred_div_good,
        "cftc_crowded_with_3w_unwind": anom_cftc,
    }

    print("\n  HISTORICAL CONDITIONAL OUTCOMES OF NOV 2026 CROSS-ASSET ANOMALIES:")
    for ak, av in anomalies.items():
        if av.get("n", 0) > 0 and "mean_12m_pct" in av:
            print(
                f"    {ak:38s}: N={av['n']:2d} | 6M={av['mean_6m_pct']:+5.1f}% | 12M={av['mean_12m_pct']:+5.1f}% | "
                f"Win12M={av['win_12m_pct']:5.1f}% | Bear20={av['pr_bear20_12m_pct']:5.1f}% | MeanDD={av['mean_12m_maxdd_from_signal_pct']:+5.1f}%"
            )
    print(f"    {'cftc_crowded_with_3w_unwind':38s}: N={anom_cftc['n']:2d} | 26W={anom_cftc['mean_26w_pct'] or 0:+5.1f}% | 52W={anom_cftc['mean_52w_pct'] or 0:+5.1f}% | Win52W={anom_cftc['win_52w_pct'] or 0:5.1f}%")

    # 4. LIVE NOV 27, 2026 HEAD-TO-HEAD MODEL NOWCAST MATRIX (Model A vs Model B vs Model C Parametric vs Model C Ensemble)
    train = df_semi.dropna(subset=["fwd_12m_log_tr_nom", "fwd_12m_maxdd_daily"]).copy()
    y_r_tr = train["fwd_12m_log_tr_nom"].values
    y_m_tr = train["fwd_12m_maxdd_daily"].values

    specs_live = {
        "Model_A_Fragility": ["LTC_u", "HighCAPE_p75", "LTC_x_HighCAPE75"],
        "Model_B_BullChallenger": ["eg_nipa", "rvol_63d", "credit_spread_dec", "term_spread_dec", "ret_12m_lag"],
        "Model_B_WashoutPlus": ["eg_nipa", "rvol_63d", "vol_spike", "dd_252d", "credit_spread_dec", "term_spread_dec", "ret_12m_lag"],
        "Model_C_Parametric": [
            "LTC_u", "HighCAPE_p75", "LTC_x_HighCAPE75",
            "eg_nipa_u", "LTC_x_HighCAPE75_x_EGnipa",
            "rvol_63d", "credit_spread_dec", "term_spread_dec",
        ],
    }
    taus_fit = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90]
    fitted_qr_ret = {}
    fitted_qr_mdd = {}
    scalers = {}
    for m_name, cols in specs_live.items():
        sc = StandardScaler().fit(train[cols].values)
        scalers[m_name] = sc
        Xtr = sc.transform(train[cols].values)
        alpha_qr = 0.005 if len(cols) <= 4 else (0.015 if len(cols) <= 6 else 0.025)
        fitted_qr_ret[m_name] = [QuantileRegressor(quantile=t, alpha=alpha_qr, solver="highs").fit(Xtr, y_r_tr) for t in taus_fit]
        fitted_qr_mdd[m_name] = [QuantileRegressor(quantile=t, alpha=alpha_qr, solver="highs").fit(Xtr, y_m_tr) for t in taus_fit]

    # Exact Nov 27, 2026 base state
    ws_lts = float(snap["expectations_and_dispersion"]["ws_2026_cohort_LTS_pct_T0_to_T1"][1]) / 100.0
    liv_lts = float(snap["expectations_and_dispersion"]["livingston_2026h1_LTS_pct"]) / 100.0
    eg_live = float(mm[mm["date"] == "2026-10-01"]["CPATAX_yoy_log_rt"].iloc[0])
    baa_aaa_live = float(mm[mm["date"] == "2026-10-01"]["credit_spread_baa_aaa"].iloc[0]) / 100.0
    t10y3m_live = float(snap["rates_and_credit"]["t10y3m_nov27"]) / 100.0
    rvol63_live = float(r_nov27["sp500_rvol_63d"])
    rvol21_live = float(r_nov27["sp500_rvol_21d"])
    ret12m_live = float(r_nov27["sp500_log_ret_252d"])
    dd252_live = float(r_nov27["sp500_dd_252d"])

    scenarios_def = {
        "Live_Nov27_Baseline_WS": {"lts": ws_lts, "eg": eg_live, "cred": baa_aaa_live, "term": t10y3m_live, "label": "Nov 27 Live (WS LTS=3.07%, NIPA EG=+16.8%, BAA-AAA=0.47%)"},
        "Live_Nov27_Livingston_Disp": {"lts": liv_lts, "eg": eg_live, "cred": baa_aaa_live, "term": t10y3m_live, "label": "Nov 27 Live (Livingston LTS=8.48%, NIPA EG=+16.8%)"},
        "Scen1_AISupercycle_EG25": {"lts": ws_lts, "eg": 0.25, "cred": baa_aaa_live, "term": t10y3m_live, "label": "Scenario 1: AI Supercycle Persists (EG=+25%, Contained Credit)"},
        "Scen2_Normalization_EG08": {"lts": ws_lts, "eg": 0.08, "cred": 0.0080, "term": t10y3m_live, "label": "Scenario 2: Growth Normalization (EG=+8%, BAA-AAA=0.80%)"},
        "Scen3_EarningsDecel_EG00_CredStress": {"lts": ws_lts, "eg": 0.00, "cred": 0.0130, "term": 0.000, "label": "Scenario 3: Earnings Stall + Credit Stress (EG=0%, BAA-AAA=1.30%)"},
        "Scen4_EarningsRecession_EGm10_Stress": {"lts": ws_lts, "eg": -0.10, "cred": 0.0160, "term": -0.005, "label": "Scenario 4: Recession Shock (EG=-10%, BAA-AAA=1.60%)"},
    }

    live_horse_race = {}
    print("\n  LIVE NOV 27, 2026 HEAD-TO-HEAD MODEL NOWCASTS (Model A vs Model B vs Model C):")
    for skey, scfg in scenarios_def.items():
        ltc_u = (0.090 - scfg["lts"]) / 0.035
        eg_u = (scfg["eg"] - 0.07) / 0.10
        row_state = {
            "LTC_u": ltc_u,
            "HighCAPE_p75": 1.0,
            "LTC_x_HighCAPE75": ltc_u * 1.0,
            "eg_nipa": scfg["eg"],
            "eg_nipa_u": eg_u,
            "LTC_x_HighCAPE75_x_EGnipa": ltc_u * 1.0 * eg_u,
            "rvol_63d": rvol63_live,
            "vol_spike": rvol21_live - rvol63_live,
            "dd_252d": dd252_live,
            "credit_spread_dec": scfg["cred"],
            "term_spread_dec": scfg["term"],
            "ret_12m_lag": ret12m_live,
        }
        q_ret_store = {}
        q_mdd_store = {}
        live_horse_race[skey] = {"label": scfg["label"], "models": {}}

        for m_name, cols in specs_live.items():
            x_te = scalers[m_name].transform(np.array([[row_state[c] for c in cols]]))
            q_r = np.sort(np.array([qr.predict(x_te)[0] for qr in fitted_qr_ret[m_name]]))
            q_m = np.sort(np.array([qr.predict(x_te)[0] for qr in fitted_qr_mdd[m_name]]))
            q_ret_store[m_name] = q_r
            q_mdd_store[m_name] = q_m

        # Ensemble = 50/50 Model A + Model B
        q_ret_store["Model_C_Ensemble"] = np.sort(0.5 * q_ret_store["Model_A_Fragility"] + 0.5 * q_ret_store["Model_B_BullChallenger"])
        q_mdd_store["Model_C_Ensemble"] = np.sort(0.5 * q_mdd_store["Model_A_Fragility"] + 0.5 * q_mdd_store["Model_B_BullChallenger"])

        print(f"    [{scfg['label']}]")
        for m_name in ["Model_A_Fragility", "Model_B_BullChallenger", "Model_B_WashoutPlus", "Model_C_Parametric", "Model_C_Ensemble"]:
            st = fit_abg_skewt(q_ret_store[m_name], np.array(taus_fit))
            live_horse_race[skey]["models"][m_name] = {
                "MaR_05_pct": st["MaR_05"] * 100.0,
                "MaR_10_pct": st["MaR_10"] * 100.0,
                "ES_05_pct": st["ES_05"] * 100.0,
                "median_pct": st["median"] * 100.0,
                "q90_pct": st["q90"] * 100.0,
                "skewness": st["skewness"],
                "pr_neg_12m_pct": st["pr_neg_12m"] * 100.0,
                "pr_loss_10pct_12m_pct": st["pr_loss_10pct_12m"] * 100.0,
                "pr_loss_20pct_12m_pct": st["pr_loss_20pct_12m"] * 100.0,
                "mdd_q05_pct": float(q_mdd_store[m_name][0] * 100.0),
                "mdd_q10_pct": float(q_mdd_store[m_name][1] * 100.0),
                "mdd_q50_pct": float(q_mdd_store[m_name][3] * 100.0),
                "upside_to_downside_ratio_90_05": float(abs(st["q90"]) / max(abs(st["MaR_05"]), 1e-4)),
            }
            d = live_horse_race[skey]["models"][m_name]
            print(
                f"      {m_name:22s}: MaR5={d['MaR_05_pct']:+6.1f}% | ES5={d['ES_05_pct']:+6.1f}% | Med={d['median_pct']:+5.1f}% | "
                f"Q90={d['q90_pct']:+5.1f}% | MDD5={d['mdd_q05_pct']:+6.1f}% | Pr(R<0)={d['pr_neg_12m_pct']:4.1f}% | Pr(R<=-20%)={d['pr_loss_20pct_12m_pct']:4.1f}%"
            )

    return {
        "day_by_day_rebound_nov19_to_nov27": day_by_day_bounce,
        "live_cross_asset_scorecard": scorecard,
        "historical_anomaly_tests": anomalies,
        "live_nov27_model_comparison": live_horse_race,
    }


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    print("=" * 82)
    print("ADVERSARIAL QUANTITATIVE CHALLENGER SUITE (AS OF NOVEMBER 28, 2026)")
    print("=" * 82)

    md, sh, mm, mp, cftc, snap = load_all_datasets()
    df_semi = build_semiannual_modeling_panel(mp, sh)

    t1 = run_test1_daily_event_study(md, mm, mp)
    t2 = run_test2_high_cape_survival(sh, mm)
    t3, _ = run_test3_oos_horse_race(df_semi)
    t4 = run_test4_live_nov2026_forensics(md, sh, mm, mp, cftc, snap, df_semi)

    out = {
        "metadata": {
            "script": "code/10_challenger_bull_model.py",
            "as_of_date": "2026-11-27",
            "analysis_date": "2026-11-28",
            "seed": SEED,
        },
        "test1_daily_pullback_bounce_event_study": t1,
        "test2_high_cape_earnings_survival": t2,
        "test3_oos_horse_race_and_backtest": t3,
        "test4_live_nov2026_cross_asset_forensics": t4,
    }

    out_path = OUT_DIR / "challenger_results.json"
    with open(out_path, "w") as f:
        json.dump(clean_json(out), f, indent=2)
    print(f"\n[DONE] Saved full structured adversarial results to: {out_path}")


if __name__ == "__main__":
    main()
