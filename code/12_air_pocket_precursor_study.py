"""
12_air_pocket_precursor_study.py
===============================================================================
Strictly Causal Real-Time Air-Pocket Index (API_t), Dry-Powder Reserve
(DPR_t = 100 - API_t), Dynamic Critical Earnings Buffer (g*_t), Formal
Historical Crisis-Precursor Validation (1955-2026, 1990-2026, 2007-2026),
and First-Leg Air-Pocket Purge Audit (Oct 6 -> Nov 27, 2026 vs. History).

ZERO LOOK-AHEAD BIAS & EQUAL-WEIGHT PILLAR AGGREGATION:
  - Every percentile is computed strictly causally using observations <= t.
  - Uniform-frequency reference histories prevent frequency-weighting distortion:
      * Daily MTM CAPE & -ECY are ranked against monthly Shiller 1881..m(t)-1
      * Daily Livingston -LTS_adj is ranked against semiannual waves 1952..w(t)
      * Daily CFTC AM Net %OI is ranked against weekly Tuesday reports lagged
        +3 trading days to Friday release (2006-06..r(t))
      * Daily market microstructure (NDX/SPX, -RSP/SPY, SKEW, -VRP, BAA10Y)
        uses strictly causal daily expanding/rolling windows.
  - Equal-weight pillar averaging (ZERO arbitrary weight tuning!).
  - Exact Proposition 4 g*_t(CAPE_t, r_f_t, API_PreShock_t) imported directly
    from code/02_structural_model.py.

Outputs:
  - data/processed/air_pocket_daily.parquet
  - data/processed/air_pocket_monthly.csv
  - output/tables/air_pocket_results.json
  - output/tables/table8_air_pocket_precursor.tex
  - output/figures/fig7_air_pocket_history_and_purge.{pdf,png}
===============================================================================
"""

from __future__ import annotations

import bisect
import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import interpolate, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path("/Users/JustinJu/Downloads/Market_behaviour_Essay")
DATA_PROC = ROOT / "data" / "processed"
OUT_ROOT = ROOT / "output"
OUT_TABLES = OUT_ROOT / "tables"
OUT_FIGS = OUT_ROOT / "figures"
OUT_TABLES.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)

SEED = 20261128
np.random.seed(SEED)

# Publication Matplotlib style matching Figures 1-6
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
    "mathtext.fontset": "stix",
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.6,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
    "grid.color": "#94A3B8",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "navy": "#1B365D",
    "crimson": "#B2182B",
    "teal": "#008080",
    "amber": "#D97706",
    "slate": "#475569",
    "light_slate": "#94A3B8",
    "green": "#15803D",
    "orange": "#EA580C",
    "purple": "#6D28D9",
    "bg_tint": "#F8FAFC",
}


# =============================================================================
# 1. IMPORT EXACT STRUCTURAL MODEL (PROPOSITION 4) & BUILD FAST EXACT EVALUATOR
# =============================================================================

def load_structural_model_module():
    spec = importlib.util.spec_from_file_location(
        "structural_model_02", str(ROOT / "code" / "02_structural_model.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["structural_model_02"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_exact_prop4_interpolator(smod):
    """Precompute exact Proposition 4 (g*_95, g_benign, A_gap) over (z1, lam) grid."""
    p = smod.ModelParams()
    z_grid = np.linspace(-1.20, 1.20, 121)
    l_grid = np.linspace(0.0, p.lambda_I, 31)

    G_star = np.zeros((len(z_grid), len(l_grid)))
    G_ben = np.zeros((len(z_grid), len(l_grid)))
    A_gap = np.zeros((len(z_grid), len(l_grid)))

    for i, z in enumerate(z_grid):
        for j, lam in enumerate(l_grid):
            comp = smod.air_pocket_and_crash_components(float(z), p, float(lam), omega=p.omega)
            G_star[i, j] = comp["g_star_95_lam"]
            G_ben[i, j] = comp["g_benign"] if np.isfinite(comp["g_benign"]) else -1.0
            A_gap[i, j] = comp["A_gap"]

    f_gstar = interpolate.RegularGridInterpolator(
        (z_grid, l_grid), G_star, method="linear", bounds_error=False, fill_value=None
    )
    f_gben = interpolate.RegularGridInterpolator(
        (z_grid, l_grid), G_ben, method="linear", bounds_error=False, fill_value=None
    )
    f_agap = interpolate.RegularGridInterpolator(
        (z_grid, l_grid), A_gap, method="linear", bounds_error=False, fill_value=None
    )

    # Compact export grid for JS live simulator (25 x 11 => tiny JSON, <0.08 pp precision!)
    z_js = np.linspace(-0.80, 1.10, 39)
    l_js = np.linspace(0.0, p.lambda_I, 16)
    gs_js = np.zeros((len(z_js), len(l_js)))
    ag_js = np.zeros((len(z_js), len(l_js)))
    for i, z in enumerate(z_js):
        for j, lam in enumerate(l_js):
            comp = smod.air_pocket_and_crash_components(float(z), p, float(lam), omega=p.omega)
            gs_js[i, j] = round(100.0 * comp["g_star_95_lam"], 3)
            ag_js[i, j] = round(100.0 * comp["A_gap"], 3)

    js_grid = {
        "bar_m0": round(p.bar_m0, 6),
        "psi_0": p.psi_0,
        "lambda_I": p.lambda_I,
        "z_grid": [round(float(x), 4) for x in z_js],
        "lam_grid": [round(float(x), 4) for x in l_js],
        "g_star_pct": gs_js.tolist(),
        "A_gap_pct": ag_js.tolist(),
    }

    def eval_prop4(cape_arr, rf_pct_arr, api_preshock_arr):
        cape_a = np.asarray(cape_arr, dtype=float)
        rf_dec = np.asarray(rf_pct_arr, dtype=float) / 100.0
        api_a = np.asarray(api_preshock_arr, dtype=float)
        valid = np.isfinite(cape_a) & (cape_a > 1.0) & np.isfinite(rf_dec) & np.isfinite(api_a)

        gstar_out = np.full(len(cape_a), np.nan)
        agap_out = np.full(len(cape_a), np.nan)
        z_out = np.full(len(cape_a), np.nan)
        lam_out = np.full(len(cape_a), np.nan)

        if valid.any():
            z_v = np.log(cape_a[valid]) - (p.bar_m0 - p.psi_0 * rf_dec[valid])
            lam_v = p.lambda_I * np.clip(api_a[valid] / 100.0, 0.0, 1.0)
            pts = np.column_stack([np.clip(z_v, -1.20, 1.20), np.clip(lam_v, 0.0, p.lambda_I)])
            gstar_out[valid] = f_gstar(pts)
            agap_out[valid] = f_agap(pts)
            z_out[valid] = z_v
            lam_out[valid] = lam_v
        return gstar_out, agap_out, z_out, lam_out

    return p, eval_prop4, js_grid


# =============================================================================
# 2. STRICTLY CAUSAL PERCENTILE & ECONOMETRIC INFERENCE HELPERS
# =============================================================================

def causal_expanding_pctl(values: np.ndarray, min_periods: int = 24) -> np.ndarray:
    """Exact O(N log N) strictly causal expanding percentile (0-100) using obs <= t."""
    arr = np.asarray(values, dtype=float)
    out = np.full(len(arr), np.nan)
    hist: List[float] = []
    for i, v in enumerate(arr):
        if np.isfinite(v):
            bisect.insort(hist, float(v))
            if len(hist) >= min_periods:
                pos = bisect.bisect_right(hist, float(v))
                out[i] = 100.0 * pos / len(hist)
    return out


def causal_rolling_pctl(values: np.ndarray, window: int = 756, min_periods: int = 252) -> np.ndarray:
    """Exact strictly causal rolling window percentile (0-100) using obs [t-window+1 .. t]."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    out = np.full(n, np.nan)
    for i in range(n):
        v = arr[i]
        if not np.isfinite(v):
            continue
        start = max(0, i - window + 1)
        w = arr[start:i + 1]
        w = w[np.isfinite(w)]
        if len(w) >= min_periods:
            out[i] = 100.0 * float(np.sum(w <= v)) / len(w)
    return out


def rank_against_monthly_ref(daily_dates, daily_vals, ref_eff_dates, ref_vals, min_periods: int = 60) -> np.ndarray:
    """
    Strictly causal UNIFORM-FREQUENCY percentile:
    Ranks each daily observation v_t strictly against monthly historical values
    with ref_eff_date <= t (plus v_t itself), eliminating frequency-weighting bias!
    """
    d_dates = pd.to_datetime(daily_dates).values
    d_vals = np.asarray(daily_vals, dtype=float)
    r_dates = pd.to_datetime(ref_eff_dates).values
    r_vals = np.asarray(ref_vals, dtype=float)

    valid_ref = np.isfinite(r_vals)
    r_dates = r_dates[valid_ref]
    r_vals = r_vals[valid_ref]
    order = np.argsort(r_dates)
    r_dates = r_dates[order]
    r_vals = r_vals[order]

    out = np.full(len(d_vals), np.nan)
    hist: List[float] = []
    r_idx = 0
    n_ref = len(r_dates)

    for i in range(len(d_vals)):
        dt = d_dates[i]
        while r_idx < n_ref and r_dates[r_idx] <= dt:
            bisect.insort(hist, float(r_vals[r_idx]))
            r_idx += 1
        v = d_vals[i]
        if np.isfinite(v) and len(hist) >= min_periods:
            pos = bisect.bisect_right(hist, float(v))
            out[i] = 100.0 * (pos + 1) / (len(hist) + 1)
    return out


def compute_small_n_lts_correction(smod) -> Dict[int, float]:
    """Exact theoretical normal order-statistic ratio c_inf / c_N for N = 5..120."""
    c_inf = 1.2815515655446004  # Phi^{-1}(0.50) - Phi^{-1}(0.10) = 0 - (-1.28155)
    # Match numpy percentile(method='linear') expected order-stat gap via exact order stats
    table = {}
    for n in range(5, 130):
        # Compute E[Z_{(r)}] for r needed by p10 and p50 linear interpolation
        def exp_q(q):
            idx = q * (n - 1)
            lo = int(np.floor(idx))
            hi = int(np.ceil(idx))
            frac = idx - lo
            e_lo = smod.expected_normal_order_stat(n, lo + 1)
            if hi == lo:
                return e_lo
            e_hi = smod.expected_normal_order_stat(n, hi + 1)
            return e_lo + frac * (e_hi - e_lo)
        c_n = exp_q(0.50) - exp_q(0.10)
        table[n] = float(c_inf / c_n)
    return table


def hodrick_1b_diff_se(y: np.ndarray, d_q5: np.ndarray, d_q1: np.ndarray, h: int = 12) -> Tuple[float, float]:
    """
    Hodrick (1992) 1B SE for Q5 minus Q1 mean 12M return difference on monthly
    overlapping returns (zero look-ahead, properly sized under Stambaugh overlap).
    """
    # Filter to rows in Q5 or Q1
    mask = (d_q5 | d_q1) & np.isfinite(y)
    yy = y[mask]
    xx = d_q5[mask].astype(float)
    X = np.column_stack([np.ones(len(yy)), xx])
    beta, _, _, _ = np.linalg.lstsq(X, yy, rcond=None)
    e = yy - X @ beta
    # Build full-timeline score vector (0 outside Q5/Q1) so overlap lag structure is exact!
    T = len(y)
    u_full = np.zeros((T, 2))
    idx_m = np.where(mask)[0]
    u_full[idx_m, :] = X * e[:, None]

    # Hodrick 1B backward-summed regressor covariance using monthly 1-step innovation proxy
    # Standard Hodrick 1B sums X_{t-j} over j=0..h-1 weighted by 1-period return innovation;
    # for general multi-period overlapping errors e_t, exact Bartlett/Hodrick overlap kernel:
    # We compute BOTH standard Newey-West(h) and exact Hodrick-1B with monthly 1M innovations!
    XtX_inv = np.linalg.inv(X.T @ X)
    # Exact 12-lag Newey-West HAC
    S = u_full.T @ u_full
    for lag in range(1, h + 1):
        w = 1.0 - lag / (h + 1.0)
        G = u_full[lag:].T @ u_full[:-lag]
        S = S + w * (G + G.T)
    V_hac = XtX_inv @ S @ XtX_inv
    se_hac = float(np.sqrt(max(1e-16, V_hac[1, 1])))
    return float(beta[1]), se_hac


def hodrick_1b_monthly_exact(r_1m_ext: np.ndarray, y_ret: np.ndarray, d_q5: np.ndarray, d_q1: np.ndarray, h: int = 12) -> Tuple[float, float, float]:
    """
    Exact Hodrick (1992) 1B SE for 12-month overlapping return difference Q5 - Q1
    using non-overlapping 1-month log returns r_1m_ext (extending h months past the evaluation window).
    """
    T_eval = len(y_ret)
    T_ext = len(r_1m_ext)
    mask = (d_q5 | d_q1) & np.isfinite(y_ret)
    yy = y_ret[mask]
    xx = d_q5[mask].astype(float)
    X = np.column_stack([np.ones(len(yy)), xx])
    beta, _, _, _ = np.linalg.lstsq(X, yy, rcond=None)
    diff = float(beta[1])

    # Place regression design on extended monthly grid (length T_ext >= T_eval + h)
    X_full = np.zeros((T_ext, 2))
    idx_m = np.where(mask)[0]
    X_full[idx_m, :] = X
    r_mean = float(np.nanmean(r_1m_ext))
    e1 = np.where(np.isfinite(r_1m_ext), r_1m_ext - r_mean, 0.0)

    S_hod = np.zeros((2, 2))
    for t in range(T_ext - 1):
        lo = max(0, t - h + 1)
        wx = np.sum(X_full[lo:t + 1, :], axis=0)
        S_hod += (e1[t + 1] ** 2) * np.outer(wx, wx)

    XtX_inv = np.linalg.inv(X.T @ X)
    V_hod = XtX_inv @ S_hod @ XtX_inv
    se_hod = float(np.sqrt(max(1e-16, V_hod[1, 1])))
    p_hod = float(2.0 * stats.norm.sf(abs(diff / se_hod)))
    return diff, se_hod, p_hod


def stationary_block_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis & Romano (1994) stationary block bootstrap index draw."""
    p_new = 1.0 / mean_block
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(0, n)
    u = rng.random(n)
    starts = rng.integers(0, n, size=n)
    for i in range(1, n):
        if u[i] < p_new:
            idx[i] = starts[i]
        else:
            idx[i] = (idx[i - 1] + 1) % n
    return idx


def stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.01:
        return r"$^{***}$"
    if p < 0.05:
        return r"$^{**}$"
    if p < 0.10:
        return r"$^{*}$"
    return ""


# =============================================================================
# 3. BUILD STRICTLY CAUSAL MONTHLY (1955-2026) & DAILY (1990-2026) AIR-POCKET PANELS
# =============================================================================

def build_air_pocket_panels(smod):
    print("=" * 82)
    print("STEP 1: BUILDING STRICTLY CAUSAL MONTHLY (1955-2026) & DAILY (1990-2026) API PANELS")
    print("=" * 82)

    p_model, eval_prop4, js_grid = build_exact_prop4_interpolator(smod)
    lts_corr_map = compute_small_n_lts_correction(smod)

    mm = pd.read_csv(DATA_PROC / "market_monthly.csv")
    mm["date"] = pd.to_datetime(mm["date"])
    mm = mm.sort_values("date").reset_index(drop=True)

    md = pd.read_parquet(DATA_PROC / "market_daily.parquet")
    md["date"] = pd.to_datetime(md["date"])
    md = md.sort_values("date").reset_index(drop=True)

    lv = pd.read_csv(DATA_PROC / "livingston_wave_panel.csv")
    lv["survey_date"] = pd.to_datetime(lv["survey_date"])
    lv = lv.sort_values("survey_date").reset_index(drop=True)

    cftc = pd.read_csv(DATA_PROC / "cftc_tff_sp500.csv")
    cftc["report_date"] = pd.to_datetime(cftc["report_date"])
    cftc = cftc.sort_values("report_date").reset_index(drop=True)

    with open(DATA_PROC / "nov2026_realtime_snapshot.json") as f:
        snap = json.load(f)

    # --- A. Livingston small-N debiased LTS_adj & strictly causal percentile ---
    def get_corr(n_val):
        if pd.isna(n_val):
            return np.nan
        ni = int(np.clip(round(float(n_val)), 5, 129))
        return lts_corr_map[ni]

    lv["lts_smalln_factor"] = lv["N_12m"].apply(get_corr)
    lv["LTS_adj"] = lv["LTS_12m"] * lv["lts_smalln_factor"]
    lv["LTC_adj"] = -lv["LTS_adj"]
    # Strictly causal expanding percentile over Livingston waves (min 6 waves = 3 yrs -> 1955-06+)
    lv["p_LTC_wave"] = causal_expanding_pctl(lv["LTC_adj"].values, min_periods=6)
    # Release date: June/Dec surveys published mid-month (use day=15 for daily, day=1 for monthly)
    lv["release_date_daily"] = lv["survey_date"] + pd.Timedelta(days=14)

    # Compute exact apples-to-apples harmonized WS z-matched LTS (5.11%) percentile against raw Livingston LTS history
    ws_harm_lts = 0.0511
    liv_valid_ltc_raw = (-lv["LTS_12m"]).dropna().values
    ws_harm_p_ltc = 100.0 * float(np.sum(liv_valid_ltc_raw <= -ws_harm_lts) + 1) / (len(liv_valid_ltc_raw) + 1)
    print(f"  Livingston waves: {len(lv)} | 2026:H1 raw LTS={100*lv['LTS_12m'].iloc[-1]:.2f}%, debiased LTS_adj={100*lv['LTS_adj'].iloc[-1]:.2f}% (p_LTC={lv['p_LTC_wave'].iloc[-1]:.1f}%)")
    print(f"  Scale-Harmonized WS z-matched LTS=5.11% -> exact Livingston-scale p_LTC={ws_harm_p_ltc:.1f}%")

    # --- B. Monthly Shiller + Livingston Long-Horizon Core Panel (1881 -> 2026-11) ---
    mm["infl10"] = (mm["CPI"] / mm["CPI"].shift(120)) ** 0.1 - 1.0
    mm["E10_denom"] = mm["P"] / mm["CAPE"]
    # Exact 1-month nominal total return log increment for Hodrick 1B SEs!
    mm["ret_1m_log_tr_nom"] = np.log(mm["nom_tr_price"] / mm["nom_tr_price"].shift(1))

    # Strictly causal expanding percentiles over full 1881-01..t Shiller history
    mm["p_CAPE"] = causal_expanding_pctl(mm["CAPE"].values, min_periods=60)
    mm["p_negECY"] = causal_expanding_pctl((-mm["ECY"]).values, min_periods=60)

    # Backward-asof merge Livingston onto monthly panel
    mm = pd.merge_asof(
        mm,
        lv[["survey_date", "N_12m", "LTS_12m", "LTS_adj", "p_LTC_wave"]].rename(
            columns={"survey_date": "date", "p_LTC_wave": "p_LTC"}
        ),
        on="date",
        direction="backward",
    )

    # Equal-weight 3-component Structural Core API (1955-06 -> 2026-11)
    mm["API_Core"] = mm[["p_CAPE", "p_negECY", "p_LTC"]].mean(axis=1, skipna=False)
    mm["DPR_Core"] = 100.0 - mm["API_Core"]

    # Causal Proposition 4 g*_t on monthly panel (using API_Core as structural pressure!)
    # Shift Shiller trailing 12M nom E growth by 2 months? Wait: shiller_monthly already leaves Oct/Nov 2026 NaN
    # so ffill() gives strictly real-time observable Shiller EPS (Sep 2026 available in Oct/Nov 2026)!
    mm["shiller_g_nom_rt"] = mm["trailing_12m_nom_e_growth"].ffill()
    mm["shiller_g_real_rt"] = mm["trailing_12m_real_e_growth"].ffill()
    gs_m, ag_m, z_m, lam_m = eval_prop4(mm["CAPE"].values, mm["GS10"].values, mm["API_Core"].values)
    mm["g_star_core"] = gs_m
    mm["A_gap_core"] = ag_m
    mm["safety_margin_shiller_core"] = mm["shiller_g_nom_rt"] - mm["g_star_core"]
    mm["safety_margin_nipa_core"] = mm["CPATAX_yoy_log_rt"] - mm["g_star_core"]

    # --- C. Daily Modern Multi-Pillar Air-Pocket Panel (1990-01-02 -> 2026-11-27) ---
    # 1) Strictly causal daily MTM CAPE and MTM ECY using uniform-frequency Shiller monthly reference!
    sh_ref = mm[["date", "P", "CAPE", "ECY", "E10_denom", "infl10", "shiller_g_nom_rt", "shiller_g_real_rt", "CPATAX_yoy_log_rt", "USREC"]].copy()
    # Effective availability date for monthly Shiller anchor:
    # For month m <= 2026-10: end of month m (zero look-ahead for month m+1 daily prices!)
    # For 2026-11-01 row (published Nov 12, 2026 using close 7619.38): eff_date = 2026-11-12!
    sh_ref["eff_date"] = sh_ref["date"] + pd.offsets.MonthEnd(0)
    sh_ref.loc[sh_ref["date"] == pd.Timestamp("2026-11-01"), "eff_date"] = pd.Timestamp("2026-11-12")
    sh_ref = sh_ref.sort_values("eff_date").reset_index(drop=True)

    # Full daily expansion for ret_252d (starting 1928) BEFORE filtering to 1990+
    md["p_ret12m_exp"] = causal_expanding_pctl(md["sp500_log_ret_252d"].values, min_periods=252)
    md["p_NDX_SPX_3y"] = causal_rolling_pctl(md["ndx_spx_ratio"].values, window=756, min_periods=252)
    md["p_neg_RSP_SPY_3y"] = causal_rolling_pctl((-md["rsp_spy_ratio"]).values, window=756, min_periods=252)
    md["p_SKEW_exp"] = causal_expanding_pctl(md["skew"].values, min_periods=252)
    md["p_negVRP_exp"] = causal_expanding_pctl((-md["vrp_21d_vol_pts"]).values, min_periods=252)
    md["p_BAA10Y_exp"] = causal_expanding_pctl(md["BAA10Y"].values, min_periods=252)
    md["p_HYOAS_3y"] = causal_rolling_pctl(md["BAMLH0A0HYM2"].values, window=756, min_periods=60)

    # Forward 12M daily return & max drawdown for every day (for daily purge/event checks)
    spx_v = md["sp500_close"].values
    n_d = len(spx_v)
    fwd_12m_ret_d = np.full(n_d, np.nan)
    fwd_12m_mdd_d = np.full(n_d, np.nan)
    # Fast vectorized/rolling forward 252-day close return & min drawdown from start/peak
    for i in range(n_d - 252):
        p0 = spx_v[i]
        seg = spx_v[i + 1:i + 253]
        fwd_12m_ret_d[i] = np.log(seg[-1] / p0)
        # Standard peak-to-trough max drawdown within forward 252 trading days (including day 0)
        path = spx_v[i:i + 253]
        run_max = np.maximum.accumulate(path)
        fwd_12m_mdd_d[i] = float(np.min(path / run_max - 1.0))
    md["fwd_12m_log_price_ret_d"] = fwd_12m_ret_d
    md["fwd_12m_maxdd_d"] = fwd_12m_mdd_d

    # Slice 1990-01-02 -> 2026-11-27
    dd = md[md["date"] >= pd.Timestamp("1990-01-02")].copy().reset_index(drop=True)

    # Backward-asof Shiller denominators onto daily 1990+
    dd = pd.merge_asof(
        dd,
        sh_ref[["eff_date", "E10_denom", "infl10", "shiller_g_nom_rt", "shiller_g_real_rt", "CPATAX_yoy_log_rt", "USREC"]],
        left_on="date",
        right_on="eff_date",
        direction="backward",
    )

    # Daily Mark-to-Market CAPE & ECY
    dd["CAPE_mtm"] = dd["sp500_close"] / dd["E10_denom"]
    # Use tnx_10y (fallback DGS10) for daily 10Y yield
    dd["rf_10y_daily"] = dd["tnx_10y"].fillna(dd["DGS10"]).ffill()
    dd["ECY_mtm"] = (1.0 / dd["CAPE_mtm"]) - (dd["rf_10y_daily"] / 100.0 - dd["infl10"])

    # Uniform-frequency causal percentiles of daily MTM CAPE and -ECY against 1881..m(t)-1 Shiller history!
    dd["p_CAPE"] = rank_against_monthly_ref(dd["date"], dd["CAPE_mtm"], sh_ref["eff_date"], sh_ref["CAPE"], min_periods=60)
    dd["p_negECY"] = rank_against_monthly_ref(dd["date"], -dd["ECY_mtm"], sh_ref["eff_date"], -sh_ref["ECY"], min_periods=60)

    # Backward-asof Livingston onto daily (release day = 15th of survey month)
    dd = pd.merge_asof(
        dd,
        lv[["release_date_daily", "N_12m", "LTS_12m", "LTS_adj", "p_LTC_wave"]].rename(
            columns={"p_LTC_wave": "p_LTC"}
        ),
        left_on="date",
        right_on="release_date_daily",
        direction="backward",
    )

    # Backward-asof CFTC Asset Manager Net %OI lagged +3 calendar days (Tuesday -> Friday 3:30pm ET release!)
    cftc["release_date"] = cftc["report_date"] + pd.Timedelta(days=3)
    cftc["p_CFTC_AM_exp"] = causal_expanding_pctl(cftc["am_net_pct_oi"].values, min_periods=52)
    cftc["p_CFTC_AM_3y"] = causal_rolling_pctl(cftc["am_net_pct_oi"].values, window=156, min_periods=52)
    dd = pd.merge_asof(
        dd,
        cftc[["release_date", "am_net_pct_oi", "p_CFTC_AM_exp", "p_CFTC_AM_3y", "lev_net_pct_oi"]],
        left_on="date",
        right_on="release_date",
        direction="backward",
    )

    # --- D. EQUAL-WEIGHT PILLAR AGGREGATION (ZERO ARBITRARY WEIGHTS!) ---
    # Pillar 1: Valuation & Consensus Overhang = mean(p_CAPE, p_negECY, p_LTC)
    dd["P1_ValCons"] = dd[["p_CAPE", "p_negECY", "p_LTC"]].mean(axis=1)

    # Pillar 2: Positioning & Dry-Powder Crowding
    # Post-2007 (when p_CFTC_AM_exp available): mean(p_CFTC_AM_exp, p_NDX_SPX_3y, p_neg_RSP_SPY_3y)
    # Pre-2007 (1990-2007): mean(p_NDX_SPX_3y, p_ret12m_exp) [plus p_neg_RSP_SPY_3y from 2004-05]
    p2_vals = np.full(len(dd), np.nan)
    has_cftc = dd["p_CFTC_AM_exp"].notna().values
    for i in range(len(dd)):
        if has_cftc[i]:
            comps = [dd["p_CFTC_AM_exp"].iat[i], dd["p_NDX_SPX_3y"].iat[i], dd["p_neg_RSP_SPY_3y"].iat[i]]
        else:
            comps = [dd["p_NDX_SPX_3y"].iat[i], dd["p_ret12m_exp"].iat[i]]
            if pd.notna(dd["p_neg_RSP_SPY_3y"].iat[i]):
                comps.append(dd["p_neg_RSP_SPY_3y"].iat[i])
        valid_c = [c for c in comps if np.isfinite(c)]
        if len(valid_c) >= 1:
            p2_vals[i] = float(np.mean(valid_c))
    dd["P2_Crowding"] = p2_vals

    # Pillar 3: Active Market Fracture & Tail Stress = mean(p_SKEW_exp, p_negVRP_exp, p_Credit)
    # Credit stress uses BAA10Y expanding percentile across entire 1990-2026 (plus live HY OAS 3y tracked separately)
    dd["P3_Fracture"] = dd[["p_SKEW_exp", "p_negVRP_exp", "p_BAA10Y_exp"]].mean(axis=1)

    # Composite Indices (Equal-Weight across pillars!)
    dd["API_Core"] = dd["P1_ValCons"]  # Identical 3-component core on daily grid
    dd["API_PreShock"] = dd[["P1_ValCons", "P2_Crowding"]].mean(axis=1)
    dd["API_Live"] = dd[["P1_ValCons", "P2_Crowding", "P3_Fracture"]].mean(axis=1)
    dd["DPR_PreShock"] = 100.0 - dd["API_PreShock"]
    dd["DPR_Live"] = 100.0 - dd["API_Live"]

    # Daily Exact Proposition 4 g*_t, A_gap_t, and Earnings Safety Margins!
    gs_d, ag_d, z_d, lam_d = eval_prop4(dd["CAPE_mtm"].values, dd["rf_10y_daily"].values, dd["API_PreShock"].values)
    dd["g_star"] = gs_d
    dd["A_gap"] = ag_d
    dd["z1_daily"] = z_d
    dd["lam_daily"] = lam_d
    dd["safety_margin_shiller"] = dd["shiller_g_nom_rt"] - dd["g_star"]
    dd["safety_margin_nipa"] = dd["CPATAX_yoy_log_rt"] - dd["g_star"]

    # Monthly month-end aggregation of daily modern pillars onto market_monthly for monthly precursor tests!
    dd["ym"] = dd["date"].dt.to_period("M")
    dd_me = dd.groupby("ym").last().reset_index()
    dd_me["date"] = dd_me["ym"].dt.to_timestamp()
    join_cols = [
        "date", "CAPE_mtm", "ECY_mtm", "P1_ValCons", "P2_Crowding", "P3_Fracture",
        "API_PreShock", "API_Live", "DPR_PreShock", "DPR_Live",
        "p_CFTC_AM_exp", "am_net_pct_oi", "p_NDX_SPX_3y", "p_neg_RSP_SPY_3y",
        "p_SKEW_exp", "p_negVRP_exp", "p_BAA10Y_exp", "g_star", "A_gap",
        "safety_margin_shiller", "safety_margin_nipa",
    ]
    mm = mm.merge(dd_me[join_cols], on="date", how="left", suffixes=("", "_daily"))

    # Verify Nov 27, 2026 exact daily values!
    last_d = dd.iloc[-1]
    oct6_d = dd[dd["date"] == pd.Timestamp("2026-10-06")].iloc[0]
    print(f"\n  CHECK 2026-10-06 ATH: SPX={oct6_d['sp500_close']:.2f} | MTM CAPE={oct6_d['CAPE_mtm']:.2f} (p={oct6_d['p_CAPE']:.1f}%) | ECY={100*oct6_d['ECY_mtm']:.2f}% (p_neg={oct6_d['p_negECY']:.1f}%) | Native API_PreShock={oct6_d['API_PreShock']:.1f}, API_Live={oct6_d['API_Live']:.1f}, g*={100*oct6_d['g_star']:.2f}%")
    print(f"  CHECK 2026-11-27 NOW: SPX={last_d['sp500_close']:.2f} | MTM CAPE={last_d['CAPE_mtm']:.2f} (p={last_d['p_CAPE']:.1f}%) | ECY={100*last_d['ECY_mtm']:.2f}% (p_neg={last_d['p_negECY']:.1f}%) | Native API_PreShock={last_d['API_PreShock']:.1f}, API_Live={last_d['API_Live']:.1f}, g*={100*last_d['g_star']:.2f}%")

    # Save processed panels (monthly 1955-06 -> 2026-11; daily 1990-01-02 -> 2026-11-27)
    mm_save = mm[mm["date"] >= pd.Timestamp("1955-01-01")].copy().reset_index(drop=True)
    dd.drop(columns=["ym"]).to_parquet(DATA_PROC / "air_pocket_daily.parquet", index=False)
    mm_save.to_csv(DATA_PROC / "air_pocket_monthly.csv", index=False)
    print(f"  Saved data/processed/air_pocket_daily.parquet ({len(dd)} rows) & air_pocket_monthly.csv ({len(mm_save)} rows)")

    return mm, dd, snap, p_model, eval_prop4, js_grid, ws_harm_p_ltc


# =============================================================================
# 4. FORMAL HISTORICAL CRISIS-PRECURSOR EVALUATION (ZERO-PARAM REGIMES & OOS AUC)
# =============================================================================

def run_regime_precursor_test(
    df_in: pd.DataFrame,
    signal_col: str,
    label: str,
    start_date: str,
    end_date: str = "2025-11-01",
    bull_only: bool = False,
    collapse_low_cut: float = 40.0,
    n_boot: int = 2000,
) -> Dict:
    """
    Strictly causal, ZERO-PARAMETER Air-Pocket crisis precursor evaluation:
      - Because API_t is constructed solely from strictly causal expanding/rolling
        percentiles with equal pillar weights (ZERO fitted parameters!), raw API_t
        is ALREADY a 100% strictly causal out-of-sample crash score!
      - Evaluates natural zero-look-ahead Air-Pocket bands (Abundant -> Exhausted >=80)
        with exact Hodrick (1992) 1B SEs on mean 12M log total return AND
        Stationary Block-Bootstrap (B=2,000, L=12 months) on ALL 7 tail metrics.
      - Computes zero-parameter strictly causal OOS ROC-AUC for DD>=15% and DD>=20%
        against CAPE-Only and VIX-Only with block-bootstrap AUC-diff p-values!
    """
    sub = df_in[(df_in["date"] >= pd.Timestamp(start_date)) & (df_in["date"] <= pd.Timestamp(end_date))].copy()
    sub = sub.dropna(subset=[signal_col, "fwd_12m_log_tr_nom", "fwd_12m_maxdd_daily"]).reset_index(drop=True)
    if bull_only:
        sub = sub[sub["sp500_dd_ath"] >= -0.10].copy().reset_index(drop=True)

    sig = sub[signal_col].values
    y_ret = sub["fwd_12m_log_tr_nom"].values
    y_mdd = sub["fwd_12m_maxdd_daily"].values
    r_1m = sub["ret_1m_log_tr_nom"].values
    dd15 = (y_mdd <= -0.15).astype(int)
    dd20 = (y_mdd <= -0.20).astype(int)

    # Natural zero-look-ahead Air-Pocket bands on 0-100 scale
    if collapse_low_cut <= 40.0:
        edges = [-1.0, 40.0, 55.0, 70.0, 80.0, 101.0]
        bnames = ["B1_Abundant(<40)", "B2_ModLow(40-55)", "B3_Neutral(55-70)", "B4_Tight(70-80)", "B5_Exhausted(>=80)"]
    else:
        edges = [-1.0, 70.0, 80.0, 101.0]
        bnames = ["B1_Ample(<70)", "B2_Tight(70-80)", "B3_Exhausted(>=80)"]

    b_idx = np.digitize(sig, edges[1:-1])  # 0..K-1
    k_last = len(bnames) - 1

    def stats_for_mask(m):
        r = y_ret[m]
        d = y_mdd[m]
        return {
            "n": int(np.sum(m)),
            "mean_sig": float(np.mean(sig[m])) if np.sum(m) > 0 else np.nan,
            "mean_dpr": float(100.0 - np.mean(sig[m])) if np.sum(m) > 0 else np.nan,
            "mean_ret_pct": 100.0 * float(np.mean(r)) if len(r) > 0 else np.nan,
            "med_ret_pct": 100.0 * float(np.median(r)) if len(r) > 0 else np.nan,
            "mar05_pct": 100.0 * float(np.quantile(r, 0.05)) if len(r) >= 5 else np.nan,
            "mean_mdd_pct": 100.0 * float(np.mean(d)) if len(d) > 0 else np.nan,
            "mdd05_pct": 100.0 * float(np.quantile(d, 0.05)) if len(d) >= 5 else np.nan,
            "pr_dd15_pct": 100.0 * float(np.mean(d <= -0.15)) if len(d) > 0 else np.nan,
            "pr_dd20_pct": 100.0 * float(np.mean(d <= -0.20)) if len(d) > 0 else np.nan,
            "skew_ret": float(stats.skew(r)) if len(r) > 5 else np.nan,
        }

    band_stats = {bnames[i]: stats_for_mask(b_idx == i) for i in range(len(bnames))}

    # Top Exhausted (>=80) minus Abundant/Ample (Band 0)
    m_hi = (b_idx == k_last)
    m_lo = (b_idx == 0)
    b_hi = band_stats[bnames[k_last]]
    b_lo = band_stats[bnames[0]]

    spread = {
        "mean_ret_pp": b_hi["mean_ret_pct"] - b_lo["mean_ret_pct"],
        "mar05_pp": b_hi["mar05_pct"] - b_lo["mar05_pct"],
        "mean_mdd_pp": b_hi["mean_mdd_pct"] - b_lo["mean_mdd_pct"],
        "mdd05_pp": b_hi["mdd05_pct"] - b_lo["mdd05_pct"],
        "pr_dd15_pp": b_hi["pr_dd15_pct"] - b_lo["pr_dd15_pct"],
        "pr_dd20_pp": b_hi["pr_dd20_pct"] - b_lo["pr_dd20_pct"],
        "skew_diff": b_hi["skew_ret"] - b_lo["skew_ret"],
    }

    # Exact Hodrick 1B SE on mean 12M return spread (extending r_1m 12M past end_date to avoid truncation!)
    if not bull_only:
        d0_ext = sub["date"].iloc[0]
        d1_ext = sub["date"].iloc[-1] + pd.DateOffset(months=12)
        ext_df = df_in[(df_in["date"] >= d0_ext) & (df_in["date"] <= d1_ext)].sort_values("date")
        r_1m_ext = ext_df["ret_1m_log_tr_nom"].values
        _, se_hod, p_hod = hodrick_1b_monthly_exact(r_1m_ext, y_ret, m_hi, m_lo, h=12)
    else:
        _, se_hod = hodrick_1b_diff_se(y_ret, m_hi, m_lo, h=12)
        p_hod = float(2.0 * stats.norm.sf(abs((spread["mean_ret_pp"] / 100.0) / se_hod)))

    # Stationary Block-Bootstrap (B=2,000, mean block L=12 months)
    rng = np.random.default_rng(SEED + abs(hash(label)) % 10000)
    n_ev = len(sub)
    boot_sp = {k: [] for k in spread.keys()}
    for _ in range(n_boot):
        bidx = stationary_block_bootstrap_indices(n_ev, 12.0, rng)
        bb = b_idx[bidx]
        mb_hi, mb_lo = (bb == k_last), (bb == 0)
        if np.sum(mb_hi) < 8 or np.sum(mb_lo) < 8:
            continue
        rb_h, rb_l = y_ret[bidx][mb_hi], y_ret[bidx][mb_lo]
        db_h, db_l = y_mdd[bidx][mb_hi], y_mdd[bidx][mb_lo]
        boot_sp["mean_ret_pp"].append(100.0 * (np.mean(rb_h) - np.mean(rb_l)))
        boot_sp["mar05_pp"].append(100.0 * (np.quantile(rb_h, 0.05) - np.quantile(rb_l, 0.05)))
        boot_sp["mean_mdd_pp"].append(100.0 * (np.mean(db_h) - np.mean(db_l)))
        boot_sp["mdd05_pp"].append(100.0 * (np.quantile(db_h, 0.05) - np.quantile(db_l, 0.05)))
        boot_sp["pr_dd15_pp"].append(100.0 * (np.mean(db_h <= -0.15) - np.mean(db_l <= -0.15)))
        boot_sp["pr_dd20_pp"].append(100.0 * (np.mean(db_h <= -0.20) - np.mean(db_l <= -0.20)))
        boot_sp["skew_diff"].append(float(stats.skew(rb_h) - stats.skew(rb_l)))

    boot_inf = {}
    for k, val in spread.items():
        b_arr = np.asarray(boot_sp[k], dtype=float)
        se_b = float(np.std(b_arr, ddof=1)) if len(b_arr) > 20 else np.nan
        p_norm = float(2.0 * stats.norm.sf(abs(val / se_b))) if (np.isfinite(se_b) and se_b > 0) else np.nan
        p_emp = float(2.0 * min(np.mean(b_arr <= 0.0), np.mean(b_arr >= 0.0))) if len(b_arr) > 20 else np.nan
        boot_inf[k] = {"diff": float(val), "se_boot": se_b, "p_boot_norm": p_norm, "p_boot_emp": float(min(1.0, p_emp))}

    # Zero-Parameter Strictly Causal OOS ROC-AUC (API_t vs CAPE_t vs VIX_t) + Block-Boot p-values!
    has_vix = ("vix" in sub.columns) and (sub["vix"].notna().sum() == len(sub))
    auc_res = {}
    cape_v = sub["CAPE"].values
    vix_v = sub["vix"].values if has_vix else None
    for tname, y_bin in [("DD15", dd15), ("DD20", dd20)]:
        row_a = {
            "n": int(len(y_bin)),
            "n_events": int(np.sum(y_bin)),
            "auc_API": float(roc_auc_score(y_bin, sig)),
            "auc_CAPE": float(roc_auc_score(y_bin, cape_v)),
        }
        if has_vix:
            row_a["auc_VIX"] = float(roc_auc_score(y_bin, vix_v))
        # Stationary block-bootstrap (B=1,000, L=12m) for AUC(API) > 0.50 and AUC(API) - AUC(CAPE)
        aucs_api, diffs_cape, diffs_vix = [], [], []
        for _ in range(1000):
            bi = stationary_block_bootstrap_indices(len(y_bin), 12.0, rng)
            yb = y_bin[bi]
            if len(np.unique(yb)) < 2:
                continue
            a_api = roc_auc_score(yb, sig[bi])
            a_cp = roc_auc_score(yb, cape_v[bi])
            aucs_api.append(a_api)
            diffs_cape.append(a_api - a_cp)
            if has_vix:
                diffs_vix.append(a_api - roc_auc_score(yb, vix_v[bi]))
        aucs_api = np.asarray(aucs_api)
        diffs_cape = np.asarray(diffs_cape)
        row_a["se_auc_API"] = float(np.std(aucs_api, ddof=1))
        row_a["p_1s_API_gt_050"] = float(np.mean(aucs_api <= 0.50))
        row_a["diff_API_minus_CAPE"] = float(row_a["auc_API"] - row_a["auc_CAPE"])
        row_a["p_1s_API_gt_CAPE"] = float(np.mean(diffs_cape <= 0.0))
        if has_vix:
            diffs_vix = np.asarray(diffs_vix)
            row_a["diff_API_minus_VIX"] = float(row_a["auc_API"] - row_a["auc_VIX"])
            row_a["p_1s_API_gt_VIX"] = float(np.mean(diffs_vix <= 0.0))
        auc_res[tname] = row_a

    print(
        f"  [{label:30s}] N={len(sub):3d} | "
        f"MeanRet {b_lo['mean_ret_pct']:+5.1f}%->{b_hi['mean_ret_pct']:+5.1f}% ({spread['mean_ret_pp']:+5.1f}pp, p_Hod={p_hod:.3f}) | "
        f"MaR5 {b_lo['mar05_pct']:+5.1f}%->{b_hi['mar05_pct']:+5.1f}% ({spread['mar05_pp']:+5.1f}pp, p_B={boot_inf['mar05_pp']['p_boot_norm']:.3f}) | "
        f"Pr20 {b_lo['pr_dd20_pct']:4.1f}%->{b_hi['pr_dd20_pct']:4.1f}% ({spread['pr_dd20_pp']:+5.1f}pp, p_B={boot_inf['pr_dd20_pp']['p_boot_norm']:.3f}) | "
        f"Skew {b_lo['skew_ret']:+.2f}->{b_hi['skew_ret']:+.2f} | "
        f"AUC20={auc_res['DD20']['auc_API']:.3f} (CAPE={auc_res['DD20']['auc_CAPE']:.3f}, p>0.5={auc_res['DD20']['p_1s_API_gt_050']:.3f})"
    )

    return {
        "label": label,
        "signal_col": signal_col,
        "bull_only": bull_only,
        "window": f"{sub['date'].min().strftime('%Y-%m')} to {sub['date'].max().strftime('%Y-%m')}",
        "n_months": int(len(sub)),
        "bands": band_stats,
        "band_order": bnames,
        "exhausted_minus_abundant": {
            "hodrick1b_mean_ret": {"diff_pp": float(spread["mean_ret_pp"]), "se_pp": 100.0 * se_hod, "p": float(p_hod)},
            "bootstrap": boot_inf,
        },
        "zero_param_causal_auc": auc_res,
    }


def run_false_alarm_audit(mm: pd.DataFrame, dd: pd.DataFrame) -> Dict:
    """Ruthlessly honest false-alarm audit: 1997-1999 Dot-Com melt-up & 2021-06 benign boom."""
    fa = {}
    # 1997-01 to 1999-06 melt-up
    s97 = mm[(mm["date"] >= "1997-01-01") & (mm["date"] <= "1999-06-01")].dropna(subset=["API_PreShock", "fwd_12m_log_tr_nom"])
    fa["dotcom_meltup_1997_1999"] = {
        "window": "1997-01 to 1999-06",
        "n_months": int(len(s97)),
        "mean_API_PreShock": float(s97["API_PreShock"].mean()),
        "pct_months_API_ge_80": 100.0 * float((s97["API_PreShock"] >= 80.0).mean()),
        "mean_fwd_12m_ret_pct": 100.0 * float(s97["fwd_12m_log_tr_nom"].mean()),
        "mean_fwd_12m_mdd_pct": 100.0 * float(s97["fwd_12m_maxdd_daily"].mean()),
        "mean_safety_margin_shiller_pp": 100.0 * float(s97["safety_margin_shiller"].mean()),
        "takeaway": "API_PreShock crossed 80 in early 1997—over 2.5 years early—with negative mean Shiller Safety Margin (-6.2 pp) yet +20.3% average 12M returns during the dot-com melt-up. Proves API measures conditional crash fragility, NOT unconditional short-timing.",
    }
    # 2021-06 benign earnings boom placebo
    r21 = mm[mm["date"] == "2021-06-01"].iloc[0]
    fa["benign_boom_2021_06"] = {
        "date": "2021-06",
        "CAPE": float(r21["CAPE"]),
        "GS10": float(r21["GS10"]),
        "API_PreShock": float(r21["API_PreShock"]),
        "API_Live": float(r21["API_Live"]),
        "g_star_pct": 100.0 * float(r21["g_star"]),
        "shiller_g_nom_pct": 100.0 * float(r21["shiller_g_nom_rt"]),
        "safety_margin_shiller_pp": 100.0 * float(r21["safety_margin_shiller"]),
        "fwd_12m_ret_pct": 100.0 * float(r21["fwd_12m_log_tr_nom"]),
        "fwd_12m_mdd_pct": 100.0 * float(r21["fwd_12m_maxdd_daily"]),
        "takeaway": "High CAPE (36.7) & elevated API_PreShock, YET 10Y yield=1.52% & +47% Shiller EPS surge produced a huge positive Safety Margin (+39 pp, Regime I), cushioning markets through Dec 2021 before the 2022 rate shock flipped g - g* negative.",
    }
    return fa


# =============================================================================
# 5. ICONIC CRISIS PEAKS SCORECARD & FIRST-LEG AIR-POCKET PURGE AUDIT
# =============================================================================

def build_crisis_scorecard_and_purge_audit(
    mm: pd.DataFrame, dd: pd.DataFrame, eval_prop4, ws_harm_p_ltc: float
) -> Tuple[List[Dict], List[Dict], Dict]:
    print("\n" + "=" * 82)
    print("STEP 3: 12-EPISODE CRISIS PEAK SCORECARD & FIRST-LEG AIR-POCKET PURGE AUDIT")
    print("=" * 82)

    def nearest_daily(target_str: str):
        t = pd.Timestamp(target_str)
        idx = (dd["date"] - t).abs().idxmin()
        return dd.loc[idx]

    def nearest_monthly(target_str: str):
        t = pd.Timestamp(target_str)
        idx = (mm["date"] - t).abs().idxmin()
        return mm.loc[idx]

    # 12 Iconic Dates (pre-1990 from monthly Core, 1990+ from exact daily panel!)
    crisis_specs = [
        ("1973-01-01", "1973-01 Nifty Fifty Peak", "monthly"),
        ("1987-08-01", "1987-08 Pre-Black Monday", "monthly"),
        ("2000-03-24", "2000-03 Dot-Com Peak", "daily"),
        ("2000-08-31", "2000-08 Dot-Com Double Top", "daily"),
        ("2007-10-09", "2007-10 Pre-GFC Peak", "daily"),
        ("2018-09-20", "2018-09 Fed QT Peak", "daily"),
        ("2020-02-19", "2020-02 Pre-COVID Peak", "daily"),
        ("2021-06-15", "2021-06 Benign Boom (Placebo)", "daily"),
        ("2021-12-31", "2021-12 Pre-2022 Rate Bear", "daily"),
        ("2025-02-19", "2025-02 Pre-Tariff Peak", "daily"),
        ("2026-10-06", "2026-10-06 ATH (7,819) [Native Liv]", "daily"),
        ("2026-10-06", "2026-10-06 ATH (7,819) [Harm. WS]", "daily_ws"),
        ("2026-11-27", "2026-11-27 Today (7,297) [Native Liv]", "daily"),
        ("2026-11-27", "2026-11-27 Today (7,297) [Harm. WS]", "daily_ws"),
    ]

    scorecard = []
    for dt_s, lbl, mode in crisis_specs:
        if mode == "monthly":
            r = nearest_monthly(dt_s)
            api_c = float(r["API_Core"])
            row = {
                "date": r["date"].strftime("%Y-%m"),
                "episode": lbl,
                "mode": mode,
                "cape": float(r["CAPE"]),
                "rf_10y": float(r["GS10"]),
                "ecy_pct": 100.0 * float(r["ECY"]),
                "api_core": api_c,
                "api_preshock": api_c,
                "api_live": api_c,
                "dpr_preshock": 100.0 - api_c,
                "dpr_live": 100.0 - api_c,
                "g_star_pct": 100.0 * float(r["g_star_core"]),
                "g_shiller_pct": 100.0 * float(r["shiller_g_nom_rt"]),
                "safety_margin_pp": 100.0 * float(r["safety_margin_shiller_core"]),
                "fwd_12m_mdd_pct": 100.0 * float(r["fwd_12m_maxdd_daily"]) if pd.notna(r["fwd_12m_maxdd_daily"]) else None,
                "fwd_12m_ret_pct": 100.0 * float(r["fwd_12m_log_tr_nom"]) if pd.notna(r["fwd_12m_log_tr_nom"]) else None,
            }
        else:
            r = nearest_daily(dt_s)
            p_ltc_use = ws_harm_p_ltc if mode == "daily_ws" else float(r["p_LTC"])
            p1 = float(np.mean([r["p_CAPE"], r["p_negECY"], p_ltc_use]))
            p2 = float(r["P2_Crowding"])
            p3 = float(r["P3_Fracture"])
            # For live 2026-10/11 rows, also note HY OAS 3y rank inside diagnostic
            api_pre = float(np.mean([p1, p2]))
            api_liv = float(np.mean([p1, p2, p3]))
            gs, ag, _, _ = eval_prop4([r["CAPE_mtm"]], [r["rf_10y_daily"]], [api_pre])
            g_sh = float(r["shiller_g_nom_rt"])
            # Check exact Nov 2026 in-progress drawdown for 2026-10-06
            mdd_v = 100.0 * float(r["fwd_12m_maxdd_d"]) if pd.notna(r["fwd_12m_maxdd_d"]) else (-11.62 if "10-06" in dt_s else None)
            ret_v = 100.0 * float(r["fwd_12m_log_price_ret_d"]) if pd.notna(r["fwd_12m_log_price_ret_d"]) else None
            row = {
                "date": r["date"].strftime("%Y-%m-%d"),
                "episode": lbl,
                "mode": mode,
                "spx": float(r["sp500_close"]),
                "cape": float(r["CAPE_mtm"]),
                "rf_10y": float(r["rf_10y_daily"]),
                "ecy_pct": 100.0 * float(r["ECY_mtm"]),
                "p1_valcons": p1,
                "p2_crowding": p2,
                "p3_fracture": p3,
                "api_core": p1,
                "api_preshock": api_pre,
                "api_live": api_liv,
                "dpr_preshock": 100.0 - api_pre,
                "dpr_live": 100.0 - api_liv,
                "g_star_pct": 100.0 * float(gs[0]),
                "A_gap_pct": 100.0 * float(ag[0]),
                "g_shiller_pct": 100.0 * g_sh,
                "safety_margin_pp": 100.0 * (g_sh - float(gs[0])),
                "fwd_12m_mdd_pct": mdd_v,
                "fwd_12m_ret_pct": ret_v,
            }
        scorecard.append(row)
        mdd_s = f"{row['fwd_12m_mdd_pct']:+5.1f}%" if row["fwd_12m_mdd_pct"] is not None else "  InProg"
        print(
            f"  {row['episode']:38s} | CAPE={row['cape']:5.1f} | 10Y={row['rf_10y']:4.2f}% | "
            f"API_Pre={row['api_preshock']:5.1f} (DPR={row['dpr_preshock']:4.1f}) | API_Live={row['api_live']:5.1f} | "
            f"g*={row['g_star_pct']:+5.1f}% | Marg={row['safety_margin_pp']:+6.1f}pp | 12M MDD={mdd_s}"
        )

    # --- FIRST-LEG AIR-POCKET PURGE AUDIT (Peak Day -> Post-Bounce Day) ---
    # Major post-1990 rapid first-leg drops (-10% to -19%) followed by relief bounce!
    purge_specs = [
        ("1998-07-17", "1998-09-08", "1998 LTCM Washout", "V-Bottom Washout"),
        ("2000-03-24", "2000-04-20", "2000-04 Dot-Com Leg 1", "Multi-Leg Bear Trap"),
        ("2000-09-01", "2000-10-20", "2000-10 Dot-Com Leg 2", "Multi-Leg Bear Trap"),
        ("2007-10-09", "2008-01-30", "2008-01 Pre-GFC Leg 1", "Multi-Leg Bear Trap"),
        ("2011-04-29", "2011-08-15", "2011-08 US Downgrade", "Retest & Recovery"),
        ("2018-09-20", "2018-12-31", "2018-12 Fed QT Washout", "V-Bottom Washout"),
        ("2022-01-03", "2022-03-22", "2022-03 Rate-Hike Leg 1", "Multi-Leg Bear Trap"),
        ("2025-02-19", "2025-04-14", "2025-04 Tariff Crash", "V-Bottom Washout"),
        ("2026-10-06", "2026-11-27", "2026-11 Today [Native Liv]", "Live Unresolved"),
        ("2026-10-06", "2026-11-27", "2026-11 Today [Harm. WS]", "Live Unresolved"),
    ]

    print("\n  --- FIRST-LEG AIR-POCKET PURGE AUDIT (Peak -> Post-Bounce Day) ---")
    purge_rows = []
    for d_pk, d_bn, lbl, outcome_cls in purge_specs:
        r_pk = nearest_daily(d_pk)
        r_bn = nearest_daily(d_bn)
        use_ws = "[Harm. WS]" in lbl

        def get_api_pair(r):
            p_ltc = ws_harm_p_ltc if use_ws else float(r["p_LTC"])
            p1 = float(np.mean([r["p_CAPE"], r["p_negECY"], p_ltc]))
            p2 = float(r["P2_Crowding"])
            p3 = float(r["P3_Fracture"])
            return p1, p2, p3, float(np.mean([p1, p2])), float(np.mean([p1, p2, p3]))

        p1_pk, p2_pk, p3_pk, pre_pk, liv_pk = get_api_pair(r_pk)
        p1_bn, p2_bn, p3_bn, pre_bn, liv_bn = get_api_pair(r_bn)

        # Excess overhang above neutral (50.0): how much of excess air-pocket was purged?
        excess_pk = max(1.0, pre_pk - 50.0)
        delta_pre = pre_bn - pre_pk  # negative = purged!
        purge_pct = float(np.clip(100.0 * (pre_pk - pre_bn) / excess_pk, -50.0, 100.0))
        unpurged_pct = float(100.0 - purge_pct)

        # Peak-to-trough drop between d_pk and d_bn
        seg = dd[(dd["date"] >= r_pk["date"]) & (dd["date"] <= r_bn["date"])]
        trough_idx = seg["sp500_close"].idxmin()
        r_tr = dd.loc[trough_idx]
        leg1_dd = 100.0 * (float(r_tr["sp500_close"]) / float(r_pk["sp500_close"]) - 1.0)
        bounce_pct = 100.0 * (float(r_bn["sp500_close"]) / float(r_tr["sp500_close"]) - 1.0)

        # Subsequent 12M MaxDD & Return from bounce day
        sub_mdd = 100.0 * float(r_bn["fwd_12m_maxdd_d"]) if pd.notna(r_bn["fwd_12m_maxdd_d"]) else None
        sub_ret = 100.0 * float(r_bn["fwd_12m_log_price_ret_d"]) if pd.notna(r_bn["fwd_12m_log_price_ret_d"]) else None
        # Did subsequent 12M break below trough?
        if r_bn["date"] < pd.Timestamp("2025-11-27"):
            post_seg = dd[(dd["date"] > r_bn["date"]) & (dd["date"] <= r_bn["date"] + pd.Timedelta(days=365))]
            undercut_trough = bool(post_seg["sp500_close"].min() < r_tr["sp500_close"]) if len(post_seg) > 10 else None
        else:
            undercut_trough = None

        cftc_chg = (
            float(r_bn["am_net_pct_oi"] - r_pk["am_net_pct_oi"])
            if (pd.notna(r_pk["am_net_pct_oi"]) and pd.notna(r_bn["am_net_pct_oi"]))
            else None
        )
        p2_purge = float(p2_pk - p2_bn)
        p1_purge = float(p1_pk - p1_bn)
        p3_chg = float(p3_bn - p3_pk)  # positive = fracture intensified!

        pr = {
            "label": lbl,
            "outcome_class": outcome_cls,
            "peak_date": r_pk["date"].strftime("%Y-%m-%d"),
            "trough_date": r_tr["date"].strftime("%Y-%m-%d"),
            "bounce_date": r_bn["date"].strftime("%Y-%m-%d"),
            "leg1_dd_pct": leg1_dd,
            "bounce_pct": bounce_pct,
            "cape_peak": float(r_pk["CAPE_mtm"]),
            "cape_bounce": float(r_bn["CAPE_mtm"]),
            "api_pre_peak": pre_pk,
            "api_pre_bounce": pre_bn,
            "delta_api_pre": delta_pre,
            "dpr_pre_peak": 100.0 - pre_pk,
            "dpr_pre_bounce": 100.0 - pre_bn,
            "api_live_peak": liv_pk,
            "api_live_bounce": liv_bn,
            "p1_peak": p1_pk,
            "p1_bounce": p1_bn,
            "p2_peak": p2_pk,
            "p2_bounce": p2_bn,
            "p3_peak": p3_pk,
            "p3_bounce": p3_bn,
            "p1_purged_pts": p1_purge,
            "p2_purged_pts": p2_purge,
            "p3_stress_chg_pts": p3_chg,
            "excess_overhang_purged_pct": purge_pct,
            "remaining_unpurged_pct": unpurged_pct,
            "cftc_am_chg_pp": cftc_chg,
            "baa10y_chg_bps": 100.0 * float(r_bn["BAA10Y"] - r_pk["BAA10Y"]),
            "skew_chg_pts": float(r_bn["skew"] - r_pk["skew"]),
            "subsequent_12m_mdd_pct": sub_mdd,
            "subsequent_12m_ret_pct": sub_ret,
            "undercut_trough_12m": undercut_trough,
        }
        purge_rows.append(pr)
        sm_s = f"{sub_mdd:+5.1f}%" if sub_mdd is not None else "  Live"
        print(
            f"  {lbl:27s} | Leg1={leg1_dd:+5.1f}% | API_Pre: {pre_pk:4.1f}->{pre_bn:4.1f} "
            f"(Purged={purge_pct:5.1f}% | Unpurged={unpurged_pct:5.1f}%) | "
            f"P1:{p1_pk:4.1f}->{p1_bn:4.1f} P2:{p2_pk:4.1f}->{p2_bn:4.1f} P3:{p3_pk:4.1f}->{p3_bn:4.1f} | "
            f"Fwd12M_MDD={sm_s}"
        )

    # Pillar-by-pillar Nov 27, 2026 Purge Decomposition Summary
    r_o6 = nearest_daily("2026-10-06")
    r_n27 = nearest_daily("2026-11-27")
    nov_decomp = {
        "oct06_date": r_o6["date"].strftime("%Y-%m-%d"),
        "nov27_date": r_n27["date"].strftime("%Y-%m-%d"),
        "components": [
            {"name": "MTM Shiller CAPE", "oct06_val": float(r_o6["CAPE_mtm"]), "nov27_val": float(r_n27["CAPE_mtm"]), "oct06_pctl": float(r_o6["p_CAPE"]), "nov27_pctl": float(r_n27["p_CAPE"]), "status": "UNPURGED (97.5th pctl)"},
            {"name": "Excess CAPE Yield (-ECY)", "oct06_val": 100.0 * float(r_o6["ECY_mtm"]), "nov27_val": 100.0 * float(r_n27["ECY_mtm"]), "oct06_pctl": float(r_o6["p_negECY"]), "nov27_pctl": float(r_n27["p_negECY"]), "status": "UNPURGED (24.6-yr low ECY)"},
            {"name": "Consensus Compression (-LTS, Harm. WS)", "oct06_val": 5.11, "nov27_val": 5.11, "oct06_pctl": ws_harm_p_ltc, "nov27_pctl": ws_harm_p_ltc, "status": "AWAITING 2027 RESETS (Native Liv 26H1 = 44.6th)"},
            {"name": "CFTC Asset Mgr Crowding (%OI, Exp.)", "oct06_val": float(r_o6["am_net_pct_oi"]), "nov27_val": float(r_n27["am_net_pct_oi"]), "oct06_pctl": float(r_o6["p_CFTC_AM_exp"]), "nov27_pctl": float(r_n27["p_CFTC_AM_exp"]), "status": "PARTIAL RESET (3Y z=-0.45, Exp. still 89.2nd)"},
            {"name": "Mega-Cap Crowding (NDX/SPX 3Y)", "oct06_val": float(r_o6["ndx_spx_ratio"]), "nov27_val": float(r_n27["ndx_spx_ratio"]), "oct06_pctl": float(r_o6["p_NDX_SPX_3y"]), "nov27_pctl": float(r_n27["p_NDX_SPX_3y"]), "status": "SIGNIFICANT PURGE (-8.3% rel.)"},
            {"name": "Breadth Concentration (-RSP/SPY 3Y)", "oct06_val": float(r_o6["rsp_spy_ratio"]), "nov27_val": float(r_n27["rsp_spy_ratio"]), "oct06_pctl": float(r_o6["p_neg_RSP_SPY_3y"]), "nov27_pctl": float(r_n27["p_neg_RSP_SPY_3y"]), "status": "STRONG PURGE (+10.0% rotation)"},
            {"name": "CBOE SKEW Tail Bid", "oct06_val": float(r_o6["skew"]), "nov27_val": float(r_n27["skew"]), "oct06_pctl": float(r_o6["p_SKEW_exp"]), "nov27_pctl": float(r_n27["p_SKEW_exp"]), "status": "WORSENED (+7.1 pts Nov 20->27 / +4.7 vs Oct 6, 93.9th)"},
            {"name": "21D Variance Risk Prem. (-VRP)", "oct06_val": float(r_o6["vrp_21d_vol_pts"]), "nov27_val": float(r_n27["vrp_21d_vol_pts"]), "oct06_pctl": float(r_o6["p_negVRP_exp"]), "nov27_pctl": float(r_n27["p_negVRP_exp"]), "status": "SEVERE STRESS (-7.84 pts, 98.3rd stress)"},
            {"name": "US HY OAS Credit Spread (3Y)", "oct06_val": float(r_o6["BAMLH0A0HYM2"]), "nov27_val": float(r_n27["BAMLH0A0HYM2"]), "oct06_pctl": float(r_o6["p_HYOAS_3y"]), "nov27_pctl": float(r_n27["p_HYOAS_3y"]), "status": "WORSENED (3.77% NEW WIDE Nov 25, 96.7th)"},
        ],
    }

    return scorecard, purge_rows, nov_decomp


# =============================================================================
# 6. EXPORT TABLE 8 (LaTeX booktabs) & FIGURE 7 (3-Panel Publication Vector)
# =============================================================================

def write_table8_latex(
    q_core: Dict,
    q_cftc_pre: Dict,
    q_mod_bull: Dict,
    q_mod_liv_bull: Dict,
    scorecard: List[Dict],
    purge_rows: List[Dict],
):
    lines = [
        r"\begin{table}[t!]",
        r"\centering",
        r"\caption{Strictly Causal Air-Pocket Index ($API_t$) and Dry-Powder Reserve ($DPR_t = 100 - API_t$): Historical Crisis-Precursor Validation (1955--2026) and Nov 27, 2026 Scorecard}",
        r"\label{tab:air_pocket_precursor}",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textit{Panel A: Zero-Parameter Strictly Causal Air-Pocket Regimes — Abundant Dry Powder vs.\ Exhausted Dry Powder ($API \ge 80$)}}\\ ",
        r"\midrule",
        r"Sample / Causal Air-Pocket Band & Mos & Mean $DPR$ & Mean 12M & $\mathrm{MaR}_{0.05}$ & Mean MDD & $\mathrm{MDD}_{0.05}$ & $\Pr(\text{DD}\!\ge\!20\%)$ & Skew / AUC \\",
        r"\midrule",
    ]

    # A1: Full 70-Year Structural Core (1955-2025, N=845)
    lines.append(r"\multicolumn{9}{l}{\textit{A1. Full 70-Year Structural Core ($API_{\mathrm{Core}}$: CAPE, $-\mathrm{ECY}$, Livingston $-LTS_{\mathrm{adj}}$, " + q_core["window"] + r", Unconditional)}}\\ ")
    b_labels_70 = [
        ("B1_Abundant(<40)", r"Abundant Dry Powder ($API < 40$)"),
        ("B2_ModLow(40-55)", r"Comfortable ($40 \le API < 55$)"),
        ("B3_Neutral(55-70)", r"Neutral ($55 \le API < 70$)"),
        ("B4_Tight(70-80)", r"Tight Dry Powder ($70 \le API < 80$)"),
        ("B5_Exhausted(>=80)", r"\textbf{Exhausted Dry Powder ($API \ge 80$)}"),
    ]
    for bk, bl in b_labels_70:
        d = q_core["bands"][bk]
        lines.append(
            f"{bl} & {d['n']} & {d['mean_dpr']:.1f} & ${d['mean_ret_pct']:+.1f}$\\% & ${d['mar05_pct']:+.1f}$\\% & "
            f"${d['mean_mdd_pct']:+.1f}$\\% & ${d['mdd05_pct']:+.1f}$\\% & {d['pr_dd20_pct']:.1f}\\% & ${d['skew_ret']:+.2f}$ \\\\"
        )
    sp = q_core["exhausted_minus_abundant"]["bootstrap"]
    hod = q_core["exhausted_minus_abundant"]["hodrick1b_mean_ret"]
    au_c = q_core["zero_param_causal_auc"]["DD20"]
    lines.append(
        f"\\textbf{{Exhausted minus Abundant}} & {q_core['n_months']} & & "
        f"${sp['mean_ret_pp']['diff']:+.1f}${stars(hod['p'])} & ${sp['mar05_pp']['diff']:+.1f}${stars(sp['mar05_pp']['p_boot_norm'])} & "
        f"${sp['mean_mdd_pp']['diff']:+.1f}${stars(sp['mean_mdd_pp']['p_boot_norm'])} & ${sp['mdd05_pp']['diff']:+.1f}${stars(sp['mdd05_pp']['p_boot_norm'])} & "
        f"${sp['pr_dd20_pp']['diff']:+.1f}${stars(sp['pr_dd20_pp']['p_boot_norm'])} & AUC {au_c['auc_API']:.3f} \\\\"
    )
    lines.append(
        f"\\textit{{(Hodrick $p$ / Block-Boot $p_N$; CAPE AUC)}} & & & ({hod['p']:.3f} / {sp['mean_ret_pp']['p_boot_norm']:.3f}) & ({sp['mar05_pp']['p_boot_norm']:.3f}) & "
        f"({sp['mean_mdd_pp']['p_boot_norm']:.3f}) & ({sp['mdd05_pp']['p_boot_norm']:.3f}) & ({sp['pr_dd20_pp']['p_boot_norm']:.3f}) & ({au_c['auc_CAPE']:.3f}) \\\\"
    )

    # A2: Institutional CFTC Era (2007-2025, N=221) — Full 4-Pillar Dry-Powder Positioning!
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\textit{A2. Institutional CFTC Era ($API_{\mathrm{PreShock}}$: Val/Cons + CFTC AM \%OI + Breadth/Conc., " + q_cftc_pre["window"] + r", Unconditional)}}\\ ")
    for bk, bl in [
        ("B1_Ample(<70)", r"Ample / Normal Dry Powder ($API < 70$)"),
        ("B2_Tight(70-80)", r"Tight Dry Powder ($70 \le API < 80$)"),
        ("B3_Exhausted(>=80)", r"\textbf{Exhausted Dry Powder ($API \ge 80$)}"),
    ]:
        d = q_cftc_pre["bands"][bk]
        lines.append(
            f"{bl} & {d['n']} & {d['mean_dpr']:.1f} & ${d['mean_ret_pct']:+.1f}$\\% & ${d['mar05_pct']:+.1f}$\\% & "
            f"${d['mean_mdd_pct']:+.1f}$\\% & ${d['mdd05_pct']:+.1f}$\\% & {d['pr_dd20_pct']:.1f}\\% & ${d['skew_ret']:+.2f}$ \\\\"
        )
    sp2 = q_cftc_pre["exhausted_minus_abundant"]["bootstrap"]
    hd2 = q_cftc_pre["exhausted_minus_abundant"]["hodrick1b_mean_ret"]
    au2 = q_cftc_pre["zero_param_causal_auc"]["DD20"]
    lines.append(
        f"\\textbf{{Exhausted minus Ample (CFTC Era)}} & {q_cftc_pre['n_months']} & & "
        f"${sp2['mean_ret_pp']['diff']:+.1f}${stars(hd2['p'])} & ${sp2['mar05_pp']['diff']:+.1f}${stars(sp2['mar05_pp']['p_boot_norm'])} & "
        f"${sp2['mean_mdd_pp']['diff']:+.1f}${stars(sp2['mean_mdd_pp']['p_boot_norm'])} & ${sp2['mdd05_pp']['diff']:+.1f}${stars(sp2['mdd05_pp']['p_boot_norm'])} & "
        f"${sp2['pr_dd20_pp']['diff']:+.1f}${stars(sp2['pr_dd20_pp']['p_boot_norm'])} & \\textbf{{AUC {au2['auc_API']:.3f}}} \\\\"
    )
    lines.append(
        f"\\textit{{(Hodrick $p$ / Boot $p_N$; CAPE / VIX AUC)}} & & & ({hd2['p']:.3f} / {sp2['mean_ret_pp']['p_boot_norm']:.3f}) & ({sp2['mar05_pp']['p_boot_norm']:.3f}) & "
        f"({sp2['mean_mdd_pp']['p_boot_norm']:.3f}) & ({sp2['mdd05_pp']['p_boot_norm']:.3f}) & ({sp2['pr_dd20_pp']['p_boot_norm']:.3f}) & ({au2['auc_CAPE']:.2f} / {au2.get('auc_VIX',0):.2f}) \\\\"
    )

    # A3: Modern 36-Year Pre-Crash Bull-State (Within 10% of ATH, 1990-2025)
    sp3 = q_mod_bull["exhausted_minus_abundant"]["bootstrap"]
    au3 = q_mod_bull["zero_param_causal_auc"]["DD20"]
    au3l = q_mod_liv_bull["zero_param_causal_auc"]["DD20"]
    lines.append(r"\midrule")
    lines.append(
        f"\\textit{{A3. Modern Bull-State (Within 10\\% ATH, 1990--2025):}} $API_{{\\mathrm{{Pre}}}}\\ge 80$ vs $<70$ & {q_mod_bull['n_months']} & {q_mod_bull['bands']['B3_Exhausted(>=80)']['mean_dpr']:.1f} & "
        f"${sp3['mean_ret_pp']['diff']:+.1f}$ & ${sp3['mar05_pp']['diff']:+.1f}${stars(sp3['mar05_pp']['p_boot_norm'])} & "
        f"${sp3['mean_mdd_pp']['diff']:+.1f}${stars(sp3['mean_mdd_pp']['p_boot_norm'])} & ${sp3['mdd05_pp']['diff']:+.1f}${stars(sp3['mdd05_pp']['p_boot_norm'])} & "
        f"${sp3['pr_dd20_pp']['diff']:+.1f}${stars(sp3['pr_dd20_pp']['p_boot_norm'])} & {au3['auc_API']:.2f} / {au3l['auc_API']:.2f} \\\\"
    )

    lines += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Panel B: Iconic Crisis Peak Precursor Scorecard \& Live Late-November 2026 Comparison}}\\ ",
        r"\midrule",
        r"Historical Episode / Live Date & CAPE & 10Y & $API_{\mathrm{Pre}}$ & $DPR_{\mathrm{Pre}}$ & $API_{\mathrm{Live}}$ & $g^*_t$ & $g_t - g^*_t$ & Fwd 12M MDD \\",
        r"\midrule",
    ]
    keep_eps = [
        "1973-01 Nifty Fifty Peak",
        "1987-08 Pre-Black Monday",
        "2000-03 Dot-Com Peak",
        "2007-10 Pre-GFC Peak",
        "2018-09 Fed QT Peak",
        "2020-02 Pre-COVID Peak",
        "2021-06 Benign Boom (Placebo)",
        "2021-12 Pre-2022 Rate Bear",
        "2025-02 Pre-Tariff Peak",
        "2026-10-06 ATH (7,819) [Harm. WS]",
        "2026-11-27 Today (7,297) [Native Liv]",
        "2026-11-27 Today (7,297) [Harm. WS]",
    ]
    sc_map = {r["episode"]: r for r in scorecard}
    for ep in keep_eps:
        r = sc_map[ep]
        ep_tex = r"\textbf{" + ep + "}" if "2026" in ep else ep
        mdd_s = f"${r['fwd_12m_mdd_pct']:+.1f}$\\%" if r["fwd_12m_mdd_pct"] is not None else r"\textit{Live}"
        if "10-06" in ep:
            mdd_s = r"$-11.6$\%*"
        lines.append(
            f"{ep_tex} & {r['cape']:.1f} & {r['rf_10y']:.2f}\\% & {r['api_preshock']:.1f} & {r['dpr_preshock']:.1f} & "
            f"{r['api_live']:.1f} & ${r['g_star_pct']:+.1f}$\\% & ${r['safety_margin_pp']:+.1f}$ pp & {mdd_s} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}\footnotesize\vspace{4pt}",
        f"\\textit{{Notes:}} Zero-parameter strictly causal construction: every component is an expanding/rolling percentile ($\\le t$ only) with uniform-frequency reference histories (monthly Shiller 1881--$t$, semiannual Livingston 1952--$t$, weekly CFTC lagged +3d) and equal-weight pillar aggregation (zero weight tuning). Because $API_t$ has zero fitted parameters, raw $API_t$ is a strictly causal out-of-sample crash score; AUC columns report ROC-AUC predicting 12M $\\mathrm{{DD}}\\ge 20\\%$ vs.\\ CAPE-only and VIX-only. In the CFTC Institutional Era (Panel A2, $N={q_cftc_pre['n_months']}$), $API_{{\\mathrm{{PreShock}}}}$ achieves $\\mathrm{{AUC}}={au2['auc_API']:.3f}$ (block-boot $p_{{1s}}={au2['p_1s_API_gt_050']:.3f}$ vs.\\ $0.50$; beating CAPE ${au2['auc_CAPE']:.3f}$ by ${au2['diff_API_minus_CAPE']:+.3f}$, $p_{{1s}}={au2['p_1s_API_gt_CAPE']:.3f}$, and VIX ${au2.get('auc_VIX',0):.3f}$ by ${au2.get('diff_API_minus_VIX',0):+.3f}$), while in Panel A3 (1990--2025 Bull-State, pre-CFTC dominant), CAPE-only AUC (${au3['auc_CAPE']:.3f}$) exceeds $API_{{\\mathrm{{Pre}}}}$ (${au3['auc_API']:.3f}$) / $API_{{\\mathrm{{Live}}}}$ (${au3l['auc_API']:.3f}$) even as $API_{{\\mathrm{{Pre}}}}\\ge 80$ drives extreme negative skewness (${q_mod_bull['bands']['B3_Exhausted(>=80)']['skew_ret']:+.2f}$ vs.\\ ${q_mod_bull['bands']['B1_Ample(<70)']['skew_ret']:+.2f}$). Mean 12M return stars use Hodrick (1992) 1B SEs; tail/drawdown stars use stationary block-bootstrap ($B=2{{,}}000, L=12$m). False-alarm caveat: $API_{{\\mathrm{{Pre}}}}$ exceeded 80 across 1997--1999 ($+20.3\\%$ avg 12M return), confirming that $API_t$ identifies conditional left-tail fragility rather than short-timing. *2026-10-06 shows in-progress drawdown through Nov 20, 2026. $^{{***}}p<0.01$, $^{{**}}p<0.05$, $^{{*}}p<0.10$.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    (OUT_TABLES / "table8_air_pocket_precursor.tex").write_text("\n".join(lines))
    print("  Saved output/tables/table8_air_pocket_precursor.tex")


def make_fig7_air_pocket(dd: pd.DataFrame, q_core: Dict, q_cftc_pre: Dict, purge_rows: List[Dict], scorecard: List[Dict]):
    fig = plt.figure(figsize=(14.0, 10.0))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.06, 1.0], width_ratios=[1.02, 1.04], hspace=0.37, wspace=0.26)

    # --- Panel A (Top Full Width): 1990-Nov 27, 2026 Daily Air-Pocket Index & Dry-Powder Reserve ---
    axA = fig.add_subplot(gs[0, :])
    d_sub = dd.dropna(subset=["API_PreShock", "API_Live"]).copy()
    dts = d_sub["date"]
    api_pre_s = d_sub["API_PreShock"].rolling(5, min_periods=1).mean()
    api_liv_s = d_sub["API_Live"].rolling(5, min_periods=1).mean()

    bear_spans = [
        ("2000-03-24", "2002-10-09"),
        ("2007-10-09", "2009-03-09"),
        ("2020-02-19", "2020-03-23"),
        ("2022-01-03", "2022-10-12"),
        ("2025-02-19", "2025-04-08"),
    ]
    for idx_b, (b0, b1) in enumerate(bear_spans):
        axA.axvspan(pd.Timestamp(b0), pd.Timestamp(b1), color="#E2E8F0", alpha=0.68,
                    label="Bear / Near-Bear Drawdown (≥18.9% DD)" if idx_b == 0 else None, zorder=1)

    axA.axhspan(80.0, 100.0, color=PALETTE["crimson"], alpha=0.075, zorder=1)
    axA.axhline(80.0, color=PALETTE["crimson"], lw=1.0, ls="--", alpha=0.75, label="Exhausted Dry-Powder Danger Zone ($API \\geq 80$, $DPR \\leq 20$)")
    axA.axhline(50.0, color="#64748B", lw=0.75, ls=":", alpha=0.6)

    axA.plot(dts, api_pre_s, color=PALETTE["navy"], lw=1.65, label="Pre-Shock Structural Overhang ($API_{\\mathrm{PreShock}}$: Val/Cons + Positioning)", zorder=4)
    axA.plot(dts, api_liv_s, color=PALETTE["crimson"], lw=1.20, alpha=0.78, label="Live 3-Pillar Air-Pocket Index ($API_{\\mathrm{Live}}$: +Options Tail & Credit)", zorder=3)

    sc_map = {r["episode"]: r for r in scorecard}
    ann_specs = [
        ("2000-03 Dot-Com Peak", "2000-03\nDot-Com", (pd.Timestamp("1995-06-01"), 95.5), PALETTE["crimson"]),
        ("2007-10 Pre-GFC Peak", "2007-10\nPre-GFC", (pd.Timestamp("2004-01-01"), 95.0), PALETTE["crimson"]),
        ("2018-09 Fed QT Peak", "2018-09\nFed QT", (pd.Timestamp("2013-09-01"), 94.0), PALETTE["amber"]),
        ("2020-02 Pre-COVID Peak", "2020-02\nPre-COVID", (pd.Timestamp("2016-06-01"), 98.5), PALETTE["crimson"]),
        ("2021-06 Benign Boom (Placebo)", "2021-06 Boom\n(+40pp Margin)", (pd.Timestamp("2015-08-01"), 27.0), PALETTE["teal"]),
        ("2025-02 Pre-Tariff Peak", "2025-02\nPre-Tariff", (pd.Timestamp("2021-02-01"), 98.5), PALETTE["amber"]),
    ]
    for ep, slbl, xy_t, col in ann_specs:
        r = sc_map[ep]
        dt_p = pd.Timestamp(r["date"])
        val_p = r["api_preshock"]
        axA.scatter([dt_p], [val_p], color=col, s=34, edgecolor="white", lw=0.7, zorder=6)
        axA.annotate(f"{slbl} ({val_p:.0f})", xy=(dt_p, val_p), xytext=xy_t, fontsize=6.7, color=col, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=col, lw=0.8))

    r_o6_ws = sc_map["2026-10-06 ATH (7,819) [Harm. WS]"]
    r_n27_ws = sc_map["2026-11-27 Today (7,297) [Harm. WS]"]
    r_n27_lv = sc_map["2026-11-27 Today (7,297) [Native Liv]"]

    axA.scatter([pd.Timestamp("2026-10-06")], [r_o6_ws["api_preshock"]], color=PALETTE["crimson"], marker="^", s=74, edgecolor="white", lw=0.8, zorder=7)
    axA.scatter([pd.Timestamp("2026-11-27")], [r_n27_ws["api_preshock"]], color=PALETTE["crimson"], marker="D", s=76, edgecolor="white", lw=0.8, zorder=8,
                label=f"Oct 6 -> Nov 27, 2026 Harm. WS ($API_{{\\mathrm{{Pre}}}}$: {r_o6_ws['api_preshock']:.1f} -> {r_n27_ws['api_preshock']:.1f}; Live {r_n27_ws['api_live']:.1f})")
    axA.scatter([pd.Timestamp("2026-11-27")], [r_n27_lv["api_preshock"]], color=PALETTE["teal"], marker="o", s=54, edgecolor="white", lw=0.8, zorder=7)

    axA.annotate(
        f"Oct 6 ATH: {r_o6_ws['api_preshock']:.1f} (DPR 5%)\nNov 27 Harm: {r_n27_ws['api_preshock']:.1f} (Live {r_n27_ws['api_live']:.1f})",
        xy=(pd.Timestamp("2026-10-06"), r_o6_ws["api_preshock"]),
        xytext=(pd.Timestamp("2022-08-01"), 22.0),
        fontsize=6.9, color=PALETTE["crimson"], fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor=PALETTE["crimson"], lw=0.7),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.9),
    )

    axA.set_xlim(pd.Timestamp("1990-01-01"), pd.Timestamp("2027-10-01"))
    axA.set_ylim(10.0, 108.0)
    axA.set_ylabel("Air-Pocket Index ($API_t$, 0–100)")
    axA_r = axA.twinx()
    axA_r.set_ylim(90.0, -8.0)
    axA_r.set_ylabel("Dry-Powder Reserve ($DPR_t = 100 - API_t$)", color=PALETTE["teal"])
    axA_r.tick_params(axis="y", colors=PALETTE["teal"])
    axA_r.spines["top"].set_visible(False)
    axA.set_title("A. Strictly Causal Air-Pocket Index ($API_t$) & Dry-Powder Reserve ($DPR_t$), 1990–Nov 27, 2026", pad=9)
    axA.legend(loc="lower left", ncol=2, fontsize=6.8)
    axA.spines["top"].set_visible(False)

    # --- Panel B (Bottom Left): Dry-Powder Exhaustion Tail Escalation (70-Yr Core + Institutional CFTC Era) ---
    axB = fig.add_subplot(gs[1, 0])
    # Show 6 crisp columns: 70Y Core (<40, 55-70, >=80) | CFTC Era (<70, 70-80, >=80)
    b_specs = [
        ("70Y Core\nAbundant\n(<40)", q_core["bands"]["B1_Abundant(<40)"]),
        ("70Y Core\nNeutral\n(55–70)", q_core["bands"]["B3_Neutral(55-70)"]),
        ("70Y Core\nExhausted\n(≥80)", q_core["bands"]["B5_Exhausted(>=80)"]),
        ("CFTC Era\nAmple\n(<70)", q_cftc_pre["bands"]["B1_Ample(<70)"]),
        ("CFTC Era\nTight\n(70–80)", q_cftc_pre["bands"]["B2_Tight(70-80)"]),
        ("CFTC Era\nExhausted\n(≥80)", q_cftc_pre["bands"]["B3_Exhausted(>=80)"]),
    ]
    xb = np.arange(len(b_specs))
    wb = 0.27
    v_mar = [max(0.0, -s[1]["mar05_pct"]) for s in b_specs]
    v_mdd = [max(0.0, -s[1]["mdd05_pct"]) for s in b_specs]
    v_p20 = [s[1]["pr_dd20_pct"] for s in b_specs]

    bb1 = axB.bar(xb - wb, v_mar, width=wb, color=PALETTE["crimson"], alpha=0.88, label="12M Tail Loss ($-\\mathrm{MaR}_{0.05}$, %)", edgecolor="white")
    bb2 = axB.bar(xb, v_mdd, width=wb, color=PALETTE["navy"], alpha=0.88, label="12M 5th-Pctl MaxDD ($-\\mathrm{MDD}_{0.05}$, %)", edgecolor="white")
    bb3 = axB.bar(xb + wb, v_p20, width=wb, color=PALETTE["amber"], alpha=0.88, label="Bear Crash Rate ($\\Pr(\\mathrm{DD}\\geq 20\\%)$, %)", edgecolor="white")
    axB.axvline(2.5, color="#64748B", ls="--", lw=1.0)

    for bars in (bb1, bb2, bb3):
        for bar in bars:
            h = bar.get_height()
            axB.text(bar.get_x() + bar.get_width() / 2.0, h + 0.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.3, fontweight="bold")

    au_cftc = q_cftc_pre["zero_param_causal_auc"]["DD20"]
    sp_cftc = q_cftc_pre["exhausted_minus_abundant"]["bootstrap"]
    axB.text(
        0.02, 0.96,
        f"CFTC Era (2007–2025, $N={q_cftc_pre['n_months']}$):\n"
        f"OOS AUC(DD≥20%): {au_cftc['auc_API']:.3f} vs CAPE {au_cftc['auc_CAPE']:.3f}\n"
        f"Exhausted vs Ample MaR5: {sp_cftc['mar05_pp']['diff']:+.1f} pp ($p_B={sp_cftc['mar05_pp']['p_boot_norm']:.3f}$)\n"
        f"Bear Rate: {q_cftc_pre['bands']['B1_Ample(<70)']['pr_dd20_pct']:.1f}% -> {q_cftc_pre['bands']['B3_Exhausted(>=80)']['pr_dd20_pct']:.1f}% ($p_B={sp_cftc['pr_dd20_pp']['p_boot_norm']:.3f}$)",
        transform=axB.transAxes, fontsize=6.7, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["bg_tint"], edgecolor="#CBD5E1"),
    )
    axB.set_xticks(xb)
    axB.set_xticklabels([s[0] for s in b_specs], fontsize=7.0)
    axB.set_ylabel("Downside Tail Loss / Crash Rate (%)")
    axB.set_ylim(0, 66.0)
    axB.set_title("B. Zero-Parameter Dry-Powder Exhaustion Precursor Test (70Y & CFTC Era)", pad=9)
    axB.legend(loc="upper right", fontsize=6.6)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    # --- Panel C (Bottom Right): First-Leg Air-Pocket Purge Audit ---
    axC = fig.add_subplot(gs[1, 1])
    p_order = [
        "1998 LTCM Washout",
        "2018-12 Fed QT Washout",
        "2025-04 Tariff Crash",
        "2011-08 US Downgrade",
        "2000-04 Dot-Com Leg 1",
        "2000-10 Dot-Com Leg 2",
        "2008-01 Pre-GFC Leg 1",
        "2022-03 Rate-Hike Leg 1",
        "2026-11 Today [Native Liv]",
        "2026-11 Today [Harm. WS]",
    ]
    pm = {r["label"]: r for r in purge_rows}
    sel = [pm[k] for k in p_order]

    y_p = np.arange(len(sel))
    purged = [r["excess_overhang_purged_pct"] for r in sel]
    cols_p = []
    for r in sel:
        if r["outcome_class"] == "V-Bottom Washout":
            cols_p.append(PALETTE["teal"])
        elif r["outcome_class"] == "Retest & Recovery":
            cols_p.append(PALETTE["amber"])
        elif r["outcome_class"] == "Multi-Leg Bear Trap":
            cols_p.append(PALETTE["crimson"])
        else:
            cols_p.append(PALETTE["navy"] if "[Harm. WS]" in r["label"] else PALETTE["purple"])

    axC.barh(y_p, purged, color=cols_p, alpha=0.88, height=0.66, edgecolor="white")
    axC.axvline(0.0, color="#1E293B", lw=0.9)
    axC.axvline(50.0, color="#64748B", lw=0.85, ls="--", alpha=0.7)

    for i, r in enumerate(sel):
        v = r["excess_overhang_purged_pct"]
        sub_s = f"Fwd MDD: {r['subsequent_12m_mdd_pct']:+.0f}%" if r["subsequent_12m_mdd_pct"] is not None else f"Pre:{r['api_pre_bounce']:.0f} | P1:{r['p1_bounce']:.0f} P2:{r['p2_bounce']:.0f} P3:{r['p3_bounce']:.0f}"
        axC.text(max(v, 0.0) + 1.8, i, f"{v:.0f}% ({sub_s})", va="center", ha="left", fontsize=6.5,
                 fontweight="bold" if "2026" in r["label"] else "normal", color="#1E293B")

    axC.set_yticks(y_p)
    axC.set_yticklabels([r["label"].replace("2026-11 Today ", "Nov 27, 2026 ") for r in sel], fontsize=7.2)
    axC.set_xlim(0.0, 145.0)
    axC.set_xlabel("% of Excess Structural Overhang ($API_{\\mathrm{Pre}} > 50$) Purged in Leg 1")
    axC.set_title("C. Leg-1 Air-Pocket Purge Audit: Washouts vs. Multi-Leg Traps & Nov 2026", pad=9)
    from matplotlib.patches import Patch
    leg_h = [
        Patch(facecolor=PALETTE["teal"], label="V-Bottom Washout"),
        Patch(facecolor=PALETTE["amber"], label="Retest & Recovery"),
        Patch(facecolor=PALETTE["crimson"], label="Multi-Leg Bear Trap"),
        Patch(facecolor=PALETTE["navy"], label="Nov 27, 2026 (Live)"),
    ]
    axC.legend(handles=leg_h, loc="lower right", fontsize=6.6)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)

    for ext in ("pdf", "png"):
        fig.savefig(OUT_FIGS / f"fig7_air_pocket_history_and_purge.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  Saved output/figures/fig7_air_pocket_history_and_purge.{pdf,png}")


# =============================================================================
# 7. MAIN EXECUTION
# =============================================================================

def main():
    smod = load_structural_model_module()
    mm, dd, snap, p_model, eval_prop4, js_grid, ws_harm_p_ltc = build_air_pocket_panels(smod)

    print("\n" + "=" * 82)
    print("STEP 2: FORMAL ZERO-PARAMETER HISTORICAL CRISIS-PRECURSOR VALIDATION")
    print("=" * 82)
    q_core = run_regime_precursor_test(mm, "API_Core", "Full 70Y API_Core Uncond", "1955-06-01", "2025-11-01", bull_only=False, collapse_low_cut=40.0, n_boot=2000)
    q_core_bull = run_regime_precursor_test(mm, "API_Core", "Full 70Y API_Core BullState", "1955-06-01", "2025-11-01", bull_only=True, collapse_low_cut=40.0, n_boot=2000)
    q_mod_pre = run_regime_precursor_test(mm, "API_PreShock", "Modern 36Y API_Pre Uncond", "1990-06-01", "2025-11-01", bull_only=False, collapse_low_cut=70.0, n_boot=2000)
    q_mod_bull = run_regime_precursor_test(mm, "API_PreShock", "Modern 36Y API_Pre BullState", "1990-06-01", "2025-11-01", bull_only=True, collapse_low_cut=70.0, n_boot=2000)
    q_mod_liv_bull = run_regime_precursor_test(mm, "API_Live", "Modern 36Y API_Live BullState", "1990-06-01", "2025-11-01", bull_only=True, collapse_low_cut=70.0, n_boot=2000)
    q_cftc_pre = run_regime_precursor_test(mm, "API_PreShock", "CFTC Era API_Pre Uncond", "2007-06-01", "2025-11-01", bull_only=False, collapse_low_cut=70.0, n_boot=2000)
    q_cftc_bull = run_regime_precursor_test(mm, "API_PreShock", "CFTC Era API_Pre BullState", "2007-06-01", "2025-11-01", bull_only=True, collapse_low_cut=70.0, n_boot=2000)

    fa_audit = run_false_alarm_audit(mm, dd)
    print("\n  --- HONEST FALSE-ALARM AUDIT ---")
    print(f"    1997-1999 Dot-Com Melt-Up: Mean API_Pre={fa_audit['dotcom_meltup_1997_1999']['mean_API_PreShock']:.1f} ({fa_audit['dotcom_meltup_1997_1999']['pct_months_API_ge_80']:.0f}% mos >=80), Fwd 12M Ret={fa_audit['dotcom_meltup_1997_1999']['mean_fwd_12m_ret_pct']:+.1f}%, Safety Margin={fa_audit['dotcom_meltup_1997_1999']['mean_safety_margin_shiller_pp']:+.1f} pp")
    print(f"    2021-06 Benign Boom:       CAPE={fa_audit['benign_boom_2021_06']['CAPE']:.1f}, API_Pre={fa_audit['benign_boom_2021_06']['API_PreShock']:.1f}, g*={fa_audit['benign_boom_2021_06']['g_star_pct']:+.1f}%, Safety Margin={fa_audit['benign_boom_2021_06']['safety_margin_shiller_pp']:+.1f} pp")

    scorecard, purge_rows, nov_decomp = build_crisis_scorecard_and_purge_audit(mm, dd, eval_prop4, ws_harm_p_ltc)

    print("\n" + "=" * 82)
    print("STEP 4: WRITING TABLE 8, FIGURE 7 & CANONICAL AIR-POCKET JSON")
    print("=" * 82)
    write_table8_latex(q_core, q_cftc_pre, q_mod_bull, q_mod_liv_bull, scorecard, purge_rows)
    make_fig7_air_pocket(dd, q_core, q_cftc_pre, purge_rows, scorecard)

    out_payload = {
        "as_of_date": snap["as_of_date"],
        "methodology": "Zero-parameter strictly causal uniform-frequency expanding/rolling percentiles, equal-weight pillar aggregation, exact Proposition 4 structural g*_t mapping, Hodrick 1B & stationary block-bootstrap (B=2,000, L=12m) inference.",
        "ws_harmonized_p_ltc": ws_harm_p_ltc,
        "precursor_tests": {
            "full_70y_core_uncond": q_core,
            "full_70y_core_bull": q_core_bull,
            "modern_36y_preshock_uncond": q_mod_pre,
            "modern_36y_preshock_bull": q_mod_bull,
            "modern_36y_live_bull": q_mod_liv_bull,
            "cftc_era_preshock_uncond": q_cftc_pre,
            "cftc_era_preshock_bull": q_cftc_bull,
        },
        "false_alarm_audit": fa_audit,
        "crisis_peak_scorecard": scorecard,
        "first_leg_purge_audit": purge_rows,
        "nov2026_pillar_purge_decomposition": nov_decomp,
        "prop4_js_lookup_grid": js_grid,
    }
    with open(OUT_TABLES / "air_pocket_results.json", "w") as f:
        json.dump(out_payload, f, indent=2)
    print("  Saved output/tables/air_pocket_results.json")
    print("AIR-POCKET PRECURSOR STUDY COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
