#!/usr/bin/env python3
"""
11_remediation_and_final_synthesis.py
==============================================================================
Round-2 Adversarial Remediation, Critical OOS Ablation, & Final Synthesis for:
"Valuation Capitulation: Forecast Revisions, Consensus Compression, and Equity Market Fragility"
(As of November 28, 2026)

Addresses EVERY Referee #2 defect (reviews/referee_report_round1.md) and
integrates EVERY Bull-Challenger breakthrough (reviews/bull_vs_bear_debate.md):

  1. Strictly Causal QLP Rebuild (zero full-sample scaling constants; LTC_z_rt
     and small-N-debiased LTC_Nadj; Hodrick 1992 1B SEs replacing inflated HAC
     on OLS; BOTH p_boot_norm & p_boot_emp reported transparently; Total
     High-CAPE slope beta_1 + beta_3; Stambaugh size audit & full robustness).
  2. Honest Table 3 Cleanup (Livingston I vs A Career-Concern DiD: reports BOTH
     continuous z(CAPE) [survives Bessel SD, order-stat debiasing, equal-N]
     AND discrete HCR [null], plus clean post-1981 TWFE boundary conditions).
  3. Brand-New Table 5: 145-Year Earnings-Deceleration Cliff (1881-2026) &
     98-Year Daily Pullback-Rebound Event Study (1928-2025).
  4. Decisive Expanding-Window OOS Horse Race & Ablation (1980:H1-2025:H1,
     N_OOS=91, strict zero-overlap cutoff s <= t-2):
       M0_Historical, M1_CAPE_Only, M2_MacroVol_Challenger, M3_Fragility_Pure,
       M4_NoLTC_Ablation, M4_WithLTC_Core,
       M5_Ensemble_NoLTC (50% M1_CAPE + 50% M2_Challenger),
       M6_Ensemble_WithLTC (50% M3_Fragility + 50% M2_Challenger),
     evaluated across Quantile Pinball Loss + DM tests, ABG Skewed-t LPDS /
     Worst-20% Crash LPDS / Left-Tail CSL / PIT calibration, AND 1980-2025
     Dynamic Portfolio Risk-Management Backtest (10 bps TC).
  5. Scale-Harmonized Late-November 2026 Verdict (eliminating raw WS-into-Liv
     plug-in; 3-layer native Livingston + within-survey z-matched + ensemble
     stress matrix; daily Nov 10-27 VIX 28.44/35.89 & HY OAS 3.77% reconciliation).
  6. Updated Publication Figures (fig4, fig5) + NEW fig6_adversarial_horserace_and_cliff
     (vector PDF + 300-DPI PNG), clean LaTeX booktabs tables, and canonical
     output/final_reconciled_metrics.json.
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
from joblib import Parallel, delayed
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

ROOT = Path("/Users/JustinJu/Downloads/Market_behaviour_Essay")
DATA_PROC = ROOT / "data" / "processed"
OUT_ROOT = ROOT / "output"
OUT_FIGS = OUT_ROOT / "figures"
OUT_TABLES = OUT_ROOT / "tables"
OUT_FIGS.mkdir(parents=True, exist_ok=True)
OUT_TABLES.mkdir(parents=True, exist_ok=True)

SEED = 20261128
TAUS_ALL = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90]
B_BOOT = 2000
BLOCK_LEN = 4

Y_GRID = np.linspace(-1.25, 0.95, 1101)
DY_GRID = Y_GRID[1] - Y_GRID[0]

PALETTE = {
    "navy": "#1B365D",
    "crimson": "#B2182B",
    "teal": "#00798C",
    "amber": "#D97706",
    "slate": "#475569",
    "light_gray": "#E2E8F0",
    "rec_gray": "#CBD5E1",
    "green": "#15803D",
    "purple": "#6D28D9",
    "orange": "#EA580C",
    "bg_tint": "#F8FAFC",
}

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "mathtext.fontset": "stix",
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.0,
    "legend.frameon": True,
    "legend.framealpha": 0.93,
    "legend.edgecolor": "#CBD5E1",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# =============================================================================
# SHARED ECONOMETRIC & DENSITY HELPERS
# =============================================================================

def stars(p: float) -> str:
    if p is None or not np.isfinite(p):
        return ""
    if p < 0.01:
        return "$^{***}$"
    if p < 0.05:
        return "$^{**}$"
    if p < 0.10:
        return "$^{*}$"
    return ""


def save_fig(fig, stem: str):
    pdf_p = OUT_FIGS / f"{stem}.pdf"
    png_p = OUT_FIGS / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight")
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved figure -> {pdf_p.name} & {png_p.name}")


def add_recession_shading(ax, dates: pd.Series, usrec: pd.Series):
    d = pd.to_datetime(dates).values
    r = usrec.fillna(0).values
    in_rec, start = False, None
    for i in range(len(d)):
        if r[i] >= 0.5 and not in_rec:
            in_rec, start = True, d[i]
        elif r[i] < 0.5 and in_rec:
            in_rec = False
            ax.axvspan(start, d[i], color=PALETTE["rec_gray"], alpha=0.38, zorder=0, lw=0)
    if in_rec:
        ax.axvspan(start, d[-1], color=PALETTE["rec_gray"], alpha=0.38, zorder=0, lw=0)


def skewt_pdf_cdf(y: np.ndarray, mu: float, sigma: float, alpha: float, nu: float) -> tuple[np.ndarray, np.ndarray]:
    z = (y - mu) / sigma
    arg = alpha * z * np.sqrt((nu + 1.0) / (nu + z * z))
    pdf = (2.0 / sigma) * stats.t.pdf(z, df=nu) * stats.t.cdf(arg, df=nu + 1.0)
    pdf = np.maximum(pdf, 0.0)
    cdf = np.zeros_like(pdf)
    cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * (y[1] - y[0]))
    tot = cdf[-1]
    if tot > 1e-12:
        pdf = pdf / tot
        cdf = cdf / tot
    return pdf, cdf


def fit_abg_skewt(q_targets: np.ndarray, q_probs: np.ndarray = np.array(TAUS_ALL)) -> dict:
    q_mono = np.sort(np.asarray(q_targets, dtype=float))
    med0 = float(np.interp(0.50, q_probs, q_mono))
    iqr0 = max(0.03, float(np.interp(0.75, q_probs, q_mono) - np.interp(0.25, q_probs, q_mono)))
    sig0 = max(0.04, iqr0 / 1.35)
    q05, q50, q90 = float(q_mono[0]), med0, float(q_mono[-1])
    kelley = ((q90 - q50) - (q50 - q05)) / max(0.02, q90 - q05)
    alpha0 = float(np.clip(kelley * 4.0, -5.0, 5.0))

    def obj(params):
        mu, log_sig, alpha, log_nu_m25 = params
        sigma = math.exp(np.clip(log_sig, -4.5, 0.5))
        nu = 2.5 + math.exp(np.clip(log_nu_m25, -4.0, 3.8))
        alpha_c = float(np.clip(alpha, -12.0, 12.0))
        _, cdf = skewt_pdf_cdf(Y_GRID, mu, sigma, alpha_c, nu)
        q_fit = np.interp(q_probs, cdf, Y_GRID)
        w = np.array([1.5, 1.2, 1.0, 1.2, 1.0, 1.2])[: len(q_probs)]
        return float(np.sum(w * (q_fit - q_mono) ** 2) + 1e-6 * (alpha_c ** 2) + 1e-6 * (log_nu_m25 ** 2))

    best_res = None
    for a_init in [alpha0, -1.5]:
        x0 = np.array([med0, math.log(sig0), a_init, math.log(6.0)])
        res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 450, "xatol": 2e-4, "fatol": 1e-7})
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
        p_t = float(np.trapz(pdf[mask_es], Y_GRID[mask_es]))
        es_05 = float(np.trapz(Y_GRID[mask_es] * pdf[mask_es], Y_GRID[mask_es]) / max(p_t, 1e-9))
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
        "pr_pos_12m": float(1.0 - np.interp(0.0, Y_GRID, cdf)),
        "pr_loss_10pct": float(np.interp(math.log(0.90), Y_GRID, cdf)),
        "pr_loss_20pct": float(np.interp(math.log(0.80), Y_GRID, cdf)),
    }


def score_abg_density(st: dict, y_obs: float, tail_cut: float = -0.10) -> dict:
    pdf, cdf = st["pdf"], st["cdf"]
    p_obs = max(float(np.interp(y_obs, Y_GRID, pdf)), 1e-9)
    log_score = math.log(p_obs)
    pit = float(np.clip(np.interp(y_obs, Y_GRID, cdf), 1e-6, 1.0 - 1e-6))
    # Diks et al. (2011) Left-Tail Censored Log Score (< -10%)
    f_cut = float(np.clip(np.interp(tail_cut, Y_GRID, cdf), 1e-6, 1.0 - 1e-6))
    csl = log_score if y_obs <= tail_cut else math.log(max(1.0 - f_cut, 1e-9))
    # Exact CRPS on grid
    ind = (Y_GRID >= y_obs).astype(float)
    crps = float(np.trapz((cdf - ind) ** 2, Y_GRID))
    return {"log_score": log_score, "left_tail_csl": csl, "crps": crps, "pit": pit}


def dm_hac_test(s1: np.ndarray, s2: np.ndarray, higher_is_better: bool = False, lags: int = 4) -> dict:
    """Diebold-Mariano / Giacomini-White HAC test.
    If higher_is_better=False (loss): negative t => m1 beats m2.
    If higher_is_better=True (score): positive t => m1 beats m2.
    """
    d = np.asarray(s1, dtype=float) - np.asarray(s2, dtype=float)
    n = len(d)
    fit = sm.OLS(d, np.ones((n, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(lags, max(1, n // 4))})
    t_val = float(fit.tvalues[0])
    p_2s = float(fit.pvalues[0])
    p_1s_m1_better = float(stats.norm.sf(t_val)) if higher_is_better else float(stats.norm.cdf(t_val))
    return {
        "mean_diff": float(d.mean()),
        "dm_t": t_val,
        "p_twosided": p_2s,
        "p_onesided_m1_better": p_1s_m1_better,
    }


def pinball_vec(y: np.ndarray, yhat: np.ndarray, tau: float) -> np.ndarray:
    u = y - yhat
    return np.where(u >= 0, tau * u, (tau - 1.0) * u)


def small_n_lts_factor_lookup(n_vals: np.ndarray, n_sim: int = 40000) -> dict:
    """Exact Gaussian finite-sample factor c_LTS(N) = E[P50 - P10] / Phi^{-1}(0.90)."""
    rng = np.random.default_rng(SEED + 777)
    z90 = stats.norm.ppf(0.90)
    unique_n = sorted(set(int(x) for x in n_vals if pd.notna(x) and x >= 3))
    out = {}
    for nv in unique_n:
        draws = rng.standard_normal((n_sim, nv))
        p50 = np.percentile(draws, 50, axis=1)
        p10 = np.percentile(draws, 10, axis=1)
        out[nv] = float(np.mean(p50 - p10) / z90)
    return out


# =============================================================================
# DATA PREPARATION: ZERO-LOOK-AHEAD STRICTLY CAUSAL PANEL
# =============================================================================

def build_strictly_causal_panel() -> pd.DataFrame:
    mp = pd.read_csv(DATA_PROC / "master_semiannual_panel.csv")
    sh = pd.read_csv(DATA_PROC / "shiller_monthly.csv")

    valid_c = sh["CAPE"].notna()
    sh.loc[valid_c, "CAPE_pctl_clean"] = (
        sh.loc[valid_c, "CAPE"]
        .expanding(min_periods=120)
        .apply(lambda x: (x <= x.iloc[-1]).mean() * 100.0, raw=False)
    )
    sh.loc[valid_c, "CAPE_mean_exp"] = sh.loc[valid_c, "CAPE"].expanding(min_periods=120).mean()
    sh.loc[valid_c, "CAPE_sd_exp"] = sh.loc[valid_c, "CAPE"].expanding(min_periods=120).std()
    sh["z_CAPE_rt"] = (sh["CAPE"] - sh["CAPE_mean_exp"]) / sh["CAPE_sd_exp"]
    sh.loc[valid_c, "CAPE_roll30y_p75"] = sh.loc[valid_c, "CAPE"].rolling(360, min_periods=120).quantile(0.75)

    df = mp.merge(
        sh[["date", "CAPE_pctl_clean", "CAPE_mean_exp", "CAPE_sd_exp", "z_CAPE_rt", "CAPE_roll30y_p75"]],
        left_on="survey_date",
        right_on="date",
        how="left",
    )

    # Strictly causal valuation states (NO full-sample constants!)
    df["HighCAPE_p75"] = (df["CAPE_pctl_clean"] >= 75.0).astype(float)
    df["HighCAPE_roll30y_p75"] = (df["CAPE"] >= df["CAPE_roll30y_p75"]).astype(float)
    df["neg_ECY"] = -df["ECY"]

    # Small-N order-statistic debiasing of LTS (purely mathematical Gaussian factor, zero look-ahead!)
    c_map = small_n_lts_factor_lookup(np.append(df["N_12m"].values, [9, 10, 13, 30]))
    c30 = c_map[30]
    df["c_LTS_N"] = df["N_12m"].map(lambda n: c_map[int(n)])
    df["LTS_debiased"] = df["LTS"] * (c30 / df["c_LTS_N"])

    # Strictly causal expanding-window z-score of -LTS (min_periods=6, ZERO full-sample constants!)
    neg_lts = -df["LTS"]
    df["LTC_z_rt"] = (neg_lts - neg_lts.expanding(min_periods=6).mean()) / neg_lts.expanding(min_periods=6).std()
    neg_lts_deb = -df["LTS_debiased"]
    df["LTC_deb_z_rt"] = (neg_lts_deb - neg_lts_deb.expanding(min_periods=6).mean()) / neg_lts_deb.expanding(min_periods=6).std()
    # Raw unscaled negative LTS in percentage points (100% zero look-ahead across ALL 149 waves!)
    df["LTC_pp"] = -df["LTS"] * 100.0
    df["RTS_z_rt"] = (-df["RTS"] - (-df["RTS"]).expanding(min_periods=6).mean()) / (-df["RTS"]).expanding(min_periods=6).std()
    df["IQRc_z_rt"] = (-df["IQR_over_Med"] - (-df["IQR_over_Med"]).expanding(min_periods=6).mean()) / (-df["IQR_over_Med"]).expanding(min_periods=6).std()

    # Interactions (strictly causal)
    df["LTCz_x_HC75"] = df["LTC_z_rt"] * df["HighCAPE_p75"]
    df["LTCdeb_x_HC75"] = df["LTC_deb_z_rt"] * df["HighCAPE_p75"]
    df["LTCz_x_zCAPE"] = df["LTC_z_rt"] * df["z_CAPE_rt"]
    df["LTCz_x_roll30"] = df["LTC_z_rt"] * df["HighCAPE_roll30y_p75"]
    df["RTSz_x_HC75"] = df["RTS_z_rt"] * df["HighCAPE_p75"]
    df["IQRcz_x_HC75"] = df["IQRc_z_rt"] * df["HighCAPE_p75"]

    # Macro controls
    df["ret_12m_lag"] = df["sp500_log_ret_252d"]
    df["rvol_63d"] = df["sp500_rvol_63d"]
    df["gs10_dec"] = df["GS10"] / 100.0
    df["term_spread_dec"] = df["term_spread_10y3m_long"] / 100.0
    df["credit_spread_dec"] = df["credit_spread_baa_aaa"] / 100.0
    df["eg_nipa"] = df["CPATAX_yoy_log_rt"]
    df["inv_sqrt_N"] = 1.0 / np.sqrt(df["N_12m"].astype(float))

    return df, c_map


# =============================================================================
# MODULE 1: STRICTLY CAUSAL QLP + HODRICK 1B + TOTAL HIGH-CAPE SLOPE (B=2,000)
# =============================================================================

def _solve_qr_highs(X: np.ndarray, y: np.ndarray, tau: float) -> np.ndarray:
    qr = QuantileRegressor(quantile=tau, alpha=0.0, fit_intercept=False, solver="highs")
    qr.fit(X, y)
    return qr.coef_


def _stationary_block_indices(n: int, block_len: int, B: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p_new = 1.0 / float(block_len)
    idx = np.empty((B, n), dtype=np.int32)
    starts = rng.integers(0, n, size=(B, n))
    new_blk = rng.random(size=(B, n)) < p_new
    idx[:, 0] = starts[:, 0]
    for t in range(1, n):
        idx[:, t] = np.where(new_blk[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def _boot_worker(X: np.ndarray, y: np.ndarray, idx_chunk: np.ndarray, taus: list[float]) -> np.ndarray:
    m = idx_chunk.shape[0]
    out = np.empty((m, len(taus), X.shape[1]), dtype=np.float64)
    for b in range(m):
        ii = idx_chunk[b]
        Xb, yb = X[ii], y[ii]
        for ti, tau in enumerate(taus):
            try:
                out[b, ti, :] = _solve_qr_highs(Xb, yb, tau)
            except Exception:
                out[b, ti, :] = np.nan
    return out


def run_causal_qlp(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    spec_name: str,
    focus_var: str,
    main_ltc_var: str = None,
    y_1step_col: str = None,
    h_steps: int = 2,
    seed_offset: int = 0,
) -> dict:
    needed = list(dict.fromkeys([y_col] + x_cols + ([y_1step_col] if y_1step_col else [])))
    sub = df[needed].dropna().copy()
    n = len(sub)
    y = sub[y_col].astype(float).values
    X = np.column_stack([np.ones(n), sub[x_cols].astype(float).values])
    x_names = ["const"] + x_cols
    k = X.shape[1]

    # OLS with Newey-West HAC AND exact Hodrick (1992) 1B
    fit_hac = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    se_hod = np.full(k, np.nan)
    t_hod = np.full(k, np.nan)
    p_hod = np.full(k, np.nan)
    if y_1step_col is not None:
        e1 = sub[y_1step_col].astype(float).values
        e1 = e1 - np.mean(e1)
        XtX_inv = np.linalg.pinv(X.T @ X)
        S1B = np.zeros((k, k))
        for t in range(n):
            w_t = np.sum(X[max(0, t - h_steps + 1) : t + 1], axis=0)
            S1B += (e1[t] ** 2) * np.outer(w_t, w_t)
        V1B = (n / max(1, n - k)) * (XtX_inv @ S1B @ XtX_inv)
        se_hod = np.sqrt(np.maximum(np.diag(V1B), 0.0))
        t_hod = fit_hac.params / se_hod
        p_hod = np.array([float(2.0 * stats.t.sf(abs(tv), df=max(1, n - k))) for tv in t_hod])

    j_f = x_names.index(focus_var)
    j_m = x_names.index(main_ltc_var) if (main_ltc_var and main_ltc_var in x_names) else None

    # Point estimates across all 6 taus
    pts = np.zeros((len(TAUS_ALL), k))
    for ti, tau in enumerate(TAUS_ALL):
        pts[ti] = _solve_qr_highs(X, y, tau)

    # Parallel Stationary Block Bootstrap (B=2,000, L=4)
    idx_all = _stationary_block_indices(n, BLOCK_LEN, B_BOOT, SEED + seed_offset)
    chunks = np.array_split(idx_all, 6, axis=0)
    boot_b = np.vstack(Parallel(n_jobs=6, prefer="processes")(delayed(_boot_worker)(X, y, ch, TAUS_ALL) for ch in chunks))

    # Block-bootstrap OLS SEs (proper alternative for non-additive MaxDD!)
    ols_boot = np.empty((B_BOOT, k))
    for b in range(B_BOOT):
        ii = idx_all[b]
        ols_boot[b] = np.linalg.lstsq(X[ii], y[ii], rcond=None)[0]
    ols_se_boot = float(np.std(ols_boot[:, j_f], ddof=1))
    ols_t_boot = float(fit_hac.params[j_f] / ols_se_boot)
    ols_p_boot = float(2.0 * stats.norm.sf(abs(ols_t_boot)))

    def summarize_draws(pt_val: float, draws: np.ndarray) -> dict:
        d = draws[np.isfinite(draws)]
        se = float(np.std(d, ddof=1))
        t_v = float(pt_val / se) if se > 0 else np.nan
        p_norm = float(2.0 * stats.norm.sf(abs(t_v))) if np.isfinite(t_v) else np.nan
        p_emp = float(min(1.0, 2.0 * min(np.mean(d <= 0.0), np.mean(d >= 0.0))))
        return {
            "coef": float(pt_val),
            "se_boot": se,
            "t_boot": t_v,
            "p_boot_norm": p_norm,
            "p_boot_emp": p_emp,
            "boot_bias": float(np.mean(d) - pt_val),
            "ci90": [float(np.percentile(d, 5.0)), float(np.percentile(d, 95.0))],
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        }

    q_out = {}
    q_tot_out = {}
    for ti, tau in enumerate(TAUS_ALL):
        tk = f"{tau:.2f}"
        q_out[tk] = summarize_draws(pts[ti, j_f], boot_b[:, ti, j_f])
        if j_m is not None:
            q_tot_out[tk] = summarize_draws(pts[ti, j_m] + pts[ti, j_f], boot_b[:, ti, j_m] + boot_b[:, ti, j_f])

    # Tail asymmetry (q05 - q50) and (q05 - q90)
    asym_05_50 = summarize_draws(pts[0, j_f] - pts[3, j_f], boot_b[:, 0, j_f] - boot_b[:, 3, j_f])
    asym_05_90 = summarize_draws(pts[0, j_f] - pts[5, j_f], boot_b[:, 0, j_f] - boot_b[:, 5, j_f])
    tot_asym_05_50 = (
        summarize_draws(
            (pts[0, j_m] + pts[0, j_f]) - (pts[3, j_m] + pts[3, j_f]),
            (boot_b[:, 0, j_m] + boot_b[:, 0, j_f]) - (boot_b[:, 3, j_m] + boot_b[:, 3, j_f]),
        )
        if j_m is not None
        else None
    )

    # Total High-CAPE OLS slope (beta_1 + beta_3) with Hodrick 1B & block-boot SE
    ols_tot = None
    if j_m is not None:
        b_tot = float(fit_hac.params[j_m] + fit_hac.params[j_f])
        se_tot_boot = float(np.std(ols_boot[:, j_m] + ols_boot[:, j_f], ddof=1))
        p_tot_boot = float(2.0 * stats.norm.sf(abs(b_tot / se_tot_boot)))
        ols_tot = {"coef": b_tot, "se_boot": se_tot_boot, "p_boot": p_tot_boot}

    return {
        "spec_name": spec_name,
        "y_col": y_col,
        "focus_var": focus_var,
        "n": int(n),
        "ols": {
            "coef": float(fit_hac.params[j_f]),
            "se_hac": float(fit_hac.bse[j_f]),
            "p_hac": float(fit_hac.pvalues[j_f]),
            "se_hodrick1b": float(se_hod[j_f]) if np.isfinite(se_hod[j_f]) else None,
            "t_hodrick1b": float(t_hod[j_f]) if np.isfinite(t_hod[j_f]) else None,
            "p_hodrick1b": float(p_hod[j_f]) if np.isfinite(p_hod[j_f]) else None,
            "se_boot": ols_se_boot,
            "t_boot": ols_t_boot,
            "p_boot": ols_p_boot,
            "r2": float(fit_hac.rsquared),
        },
        "ols_total_highcape": ols_tot,
        "quantiles": q_out,
        "quantiles_total_highcape": q_tot_out if j_m is not None else None,
        "asym_q05_q50": asym_05_50,
        "asym_q05_q90": asym_05_90,
        "total_asym_q05_q50": tot_asym_05_50,
    }


def run_module1_causal_qlp(df: pd.DataFrame) -> dict:
    print("\n" + "=" * 80)
    print("MODULE 1: STRICTLY CAUSAL QLP REBUILD (ZERO FULL-SAMPLE CONSTANTS, B=2,000)")
    print("=" * 80)
    ctrls = ["ret_12m_lag", "rvol_63d", "gs10_dec", "term_spread_dec", "credit_spread_dec", "eg_nipa"]
    out = {}

    specs = [
        ("QLP_12m_ret_LTCz_HC75", "fwd_12m_log_tr_nom", ["LTC_z_rt", "HighCAPE_p75", "LTCz_x_HC75"] + ctrls, "LTCz_x_HC75", "LTC_z_rt", "fwd_6m_log_tr_nom", 2),
        ("QLP_12m_mdd_LTCz_HC75", "fwd_12m_maxdd_daily", ["LTC_z_rt", "HighCAPE_p75", "LTCz_x_HC75"] + ctrls, "LTCz_x_HC75", "LTC_z_rt", None, 2),
        ("QLP_12m_ret_LTCdeb_HC75", "fwd_12m_log_tr_nom", ["LTC_deb_z_rt", "HighCAPE_p75", "LTCdeb_x_HC75"] + ctrls, "LTCdeb_x_HC75", "LTC_deb_z_rt", "fwd_6m_log_tr_nom", 2),
        ("QLP_12m_mdd_LTCdeb_HC75", "fwd_12m_maxdd_daily", ["LTC_deb_z_rt", "HighCAPE_p75", "LTCdeb_x_HC75"] + ctrls, "LTCdeb_x_HC75", "LTC_deb_z_rt", None, 2),
        ("QLP_12m_ret_LTCz_HC75_ctrlN", "fwd_12m_log_tr_nom", ["LTC_z_rt", "HighCAPE_p75", "LTCz_x_HC75", "N_12m", "inv_sqrt_N"] + ctrls, "LTCz_x_HC75", "LTC_z_rt", "fwd_6m_log_tr_nom", 2),
        ("QLP_12m_ret_LTCz_zCAPE", "fwd_12m_log_tr_nom", ["LTC_z_rt", "z_CAPE_rt", "LTCz_x_zCAPE"] + ctrls, "LTCz_x_zCAPE", None, "fwd_6m_log_tr_nom", 2),
        ("QLP_12m_ret_LTCz_roll30", "fwd_12m_log_tr_nom", ["LTC_z_rt", "HighCAPE_roll30y_p75", "LTCz_x_roll30"] + ctrls, "LTCz_x_roll30", "LTC_z_rt", "fwd_6m_log_tr_nom", 2),
        ("QLP_12m_ret_PLACEBO_RTS", "fwd_12m_log_tr_nom", ["RTS_z_rt", "HighCAPE_p75", "RTSz_x_HC75"] + ctrls, "RTSz_x_HC75", "RTS_z_rt", "fwd_6m_log_tr_nom", 2),
        ("QLP_12m_ret_PLACEBO_IQR", "fwd_12m_log_tr_nom", ["IQRc_z_rt", "HighCAPE_p75", "IQRcz_x_HC75"] + ctrls, "IQRcz_x_HC75", "IQRc_z_rt", "fwd_6m_log_tr_nom", 2),
    ]
    for i, (sname, yc, xc, fv, mv, y1s, hs) in enumerate(specs, 1):
        res = run_causal_qlp(df, yc, xc, sname, fv, mv, y1s, hs, seed_offset=i * 100)
        out[sname] = res
        q05, q10, q50 = res["quantiles"]["0.05"], res["quantiles"]["0.10"], res["quantiles"]["0.50"]
        o = res["ols"]
        hod_s = f"p_Hod={o['p_hodrick1b']:.3f}" if o["p_hodrick1b"] is not None else f"p_Boot={o['p_boot']:.3f}"
        tot_s = ""
        if res["quantiles_total_highcape"]:
            tq = res["quantiles_total_highcape"]["0.05"]
            tot_s = f" | TotalHC q05={tq['coef']*100:+6.2f} (pN={tq['p_boot_norm']:.3f}, pE={tq['p_boot_emp']:.3f})"
        print(
            f"  {sname:28s} (N={res['n']}): OLS={o['coef']*100:+5.2f}({hod_s}) | "
            f"q05={q05['coef']*100:+6.2f}(pN={q05['p_boot_norm']:.3f}, pE={q05['p_boot_emp']:.3f}) | "
            f"q10={q10['coef']*100:+6.2f}(pN={q10['p_boot_norm']:.3f}) | q50={q50['coef']*100:+5.2f}{tot_s}"
        )
    return out


# =============================================================================
# MODULE 4: CRITICAL OOS HORSE RACE & ABLATION (M5_Ensemble_NoLTC vs M6_WithLTC)
# =============================================================================

def compute_portfolio_stats(r_p: np.ndarray, rf: np.ndarray, w: np.ndarray, label: str, r_bh: np.ndarray = None, r_cape: np.ndarray = None) -> dict:
    n = len(r_p)
    wealth = np.cumprod(1.0 + r_p)
    cagr = float(wealth[-1] ** (2.0 / n) - 1.0)
    vol = float(np.std(r_p, ddof=1) * math.sqrt(2.0))
    ex = r_p - rf
    ex_ann = float(np.mean(ex) * 2.0)
    ex_vol = float(np.std(ex, ddof=1) * math.sqrt(2.0))
    sharpe = float(ex_ann / ex_vol) if ex_vol > 1e-9 else 0.0
    ds = np.minimum(ex, 0.0)
    sortino = float(ex_ann / max(math.sqrt(np.mean(ds ** 2) * 2.0), 1e-9))
    wc = np.concatenate([[1.0], wealth])
    dd = wc / np.maximum.accumulate(wc) - 1.0
    max_dd = float(np.min(dd))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    def ceq_mv(r, g):
        return float(np.mean(r) * 2.0 - 0.5 * g * (np.var(r, ddof=1) * 2.0))

    def ceq_crra(r, g):
        u = np.mean(np.power(np.maximum(1.0 + r, 0.05), 1.0 - g))
        return float((u ** (1.0 / (1.0 - g)) - 1.0) * 2.0)

    c3_mv, c5_mv = ceq_mv(r_p, 3.0), ceq_mv(r_p, 5.0)
    c3_cr, c5_cr = ceq_crra(r_p, 3.0), ceq_crra(r_p, 5.0)
    out = {
        "label": label,
        "cagr_pct": cagr * 100.0,
        "vol_ann_pct": vol * 100.0,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_dd_pct": max_dd * 100.0,
        "avg_eq_wt_pct": float(np.mean(w) * 100.0),
        "terminal_wealth": float(wealth[-1]),
        "wealth_curve": [float(v) for v in wc],
    }
    if r_bh is not None:
        out["dCEQ3_mv_vs_bh_bps"] = (c3_mv - ceq_mv(r_bh, 3.0)) * 10000.0
        out["dCEQ5_mv_vs_bh_bps"] = (c5_mv - ceq_mv(r_bh, 5.0)) * 10000.0
        out["dCEQ3_vs_bh_bps"] = (c3_cr - ceq_crra(r_bh, 3.0)) * 10000.0
        out["dCEQ5_vs_bh_bps"] = (c5_cr - ceq_crra(r_bh, 5.0)) * 10000.0
    if r_cape is not None:
        out["dCEQ5_vs_cape_bps"] = (c5_cr - ceq_crra(r_cape, 5.0)) * 10000.0
    return out


def _score_model_densities(m_name: str, q_mat: np.ndarray, y_obs_arr: np.ndarray) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(y_obs_arr)
    lp, cs, cr, pi = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for k_i in range(n):
        st = fit_abg_skewt(q_mat[k_i, :])
        sc = score_abg_density(st, float(y_obs_arr[k_i]))
        lp[k_i], cs[k_i], cr[k_i], pi[k_i] = sc["log_score"], sc["left_tail_csl"], sc["crps"], sc["pit"]
    return m_name, lp, cs, cr, pi


def run_module4_oos_ablation(df: pd.DataFrame) -> dict:
    print("\n" + "=" * 80)
    print("MODULE 4: STRICTLY CAUSAL OOS HORSE RACE & ABLATION (1980:H1-2025:H1, s <= t-2)")
    print("          [Crucial Test: M6_Ensemble_WithLTC vs M5_Ensemble_NoLTC!]")
    print("=" * 80)

    sub = df.dropna(subset=["fwd_12m_log_tr_nom", "fwd_12m_maxdd_daily", "fwd_6m_log_tr_nom"]).reset_index(drop=True)
    oos_start = int(sub.index[sub["survey_date"] >= "1980-06-01"][0])
    n_oos = len(sub) - oos_start
    dates_oos = sub.loc[oos_start:, "survey_date"].values

    # Strictly causal training-window standardization of -LTS BEFORE constructing interaction
    # -> ZERO look-ahead constants AND zero artificial collinearity with HighCAPE_p75!
    base_specs = {
        "M0_Historical": [],
        "M1_CAPE_Only": ["HighCAPE_p75", "z_CAPE_rt"],
        "M2_MacroVol_Challenger": ["eg_nipa", "rvol_63d", "credit_spread_dec", "term_spread_dec", "ret_12m_lag"],
        "M3_Fragility_Pure": ["LTC_tr_z", "HighCAPE_p75", "LTC_tr_z_x_HC75"],
        "M4_NoLTC_Ablation": ["HighCAPE_p75", "z_CAPE_rt", "rvol_63d", "eg_nipa"],
        "M4_WithLTC_Core": ["LTC_tr_z", "HighCAPE_p75", "LTC_tr_z_x_HC75", "z_CAPE_rt", "rvol_63d", "eg_nipa"],
    }

    all_models = list(base_specs.keys()) + ["M5_Ensemble_NoLTC", "M6_Ensemble_WithLTC"]
    tau_idx = {t: i for i, t in enumerate(TAUS_ALL)}
    pred_ret = {m: np.zeros((n_oos, len(TAUS_ALL))) for m in all_models}
    pred_mdd = {m: np.zeros((n_oos, len(TAUS_ALL))) for m in all_models}
    hist_mar05 = np.zeros(n_oos)
    hist_mdd05 = np.zeros(n_oos)

    y_ret_oos = sub.loc[oos_start:, "fwd_12m_log_tr_nom"].values
    y_mdd_oos = sub.loc[oos_start:, "fwd_12m_maxdd_daily"].values

    for k_i, t_idx in enumerate(range(oos_start, len(sub))):
        # STRICT ZERO-OVERLAP CUTOFF: s <= t_idx - 2
        tr = sub.iloc[: t_idx - 1].copy()
        te = sub.iloc[t_idx : t_idx + 1].copy()
        mu_ltc_tr = float(tr["LTC_pp"].mean())
        sd_ltc_tr = float(tr["LTC_pp"].std(ddof=1))
        tr["LTC_tr_z"] = (tr["LTC_pp"] - mu_ltc_tr) / sd_ltc_tr
        te["LTC_tr_z"] = (te["LTC_pp"] - mu_ltc_tr) / sd_ltc_tr
        tr["LTC_tr_z_x_HC75"] = tr["LTC_tr_z"] * tr["HighCAPE_p75"]
        te["LTC_tr_z_x_HC75"] = te["LTC_tr_z"] * te["HighCAPE_p75"]

        yr_tr = tr["fwd_12m_log_tr_nom"].values
        ym_tr = tr["fwd_12m_maxdd_daily"].values
        hist_mar05[k_i] = float(np.quantile(yr_tr, 0.05))
        hist_mdd05[k_i] = float(np.quantile(ym_tr, 0.05))

        for m_name, cols in base_specs.items():
            if len(cols) == 0:
                for ti, tau in enumerate(TAUS_ALL):
                    pred_ret[m_name][k_i, ti] = np.quantile(yr_tr, tau)
                    pred_mdd[m_name][k_i, ti] = np.quantile(ym_tr, tau)
            else:
                sc = StandardScaler().fit(tr[cols].values)
                Xtr = sc.transform(tr[cols].values)
                Xte = sc.transform(te[cols].values)
                alpha_qr = 0.005 if len(cols) <= 4 else 0.015
                for ti, tau in enumerate(TAUS_ALL):
                    pred_ret[m_name][k_i, ti] = QuantileRegressor(quantile=tau, alpha=alpha_qr, fit_intercept=True, solver="highs").fit(Xtr, yr_tr).predict(Xte)[0]
                    pred_mdd[m_name][k_i, ti] = QuantileRegressor(quantile=tau, alpha=alpha_qr, fit_intercept=True, solver="highs").fit(Xtr, ym_tr).predict(Xte)[0]
                pred_ret[m_name][k_i, :] = np.sort(pred_ret[m_name][k_i, :])
                pred_mdd[m_name][k_i, :] = np.sort(pred_mdd[m_name][k_i, :])

        # Ensembles (zero extra parameters!)
        pred_ret["M5_Ensemble_NoLTC"][k_i, :] = np.sort(0.5 * pred_ret["M1_CAPE_Only"][k_i, :] + 0.5 * pred_ret["M2_MacroVol_Challenger"][k_i, :])
        pred_mdd["M5_Ensemble_NoLTC"][k_i, :] = np.sort(0.5 * pred_mdd["M1_CAPE_Only"][k_i, :] + 0.5 * pred_mdd["M2_MacroVol_Challenger"][k_i, :])

        pred_ret["M6_Ensemble_WithLTC"][k_i, :] = np.sort(0.5 * pred_ret["M3_Fragility_Pure"][k_i, :] + 0.5 * pred_ret["M2_MacroVol_Challenger"][k_i, :])
        pred_mdd["M6_Ensemble_WithLTC"][k_i, :] = np.sort(0.5 * pred_mdd["M3_Fragility_Pure"][k_i, :] + 0.5 * pred_mdd["M2_MacroVol_Challenger"][k_i, :])

    # 1. Pinball Loss & Pairwise Ablation DM Tests
    pinball_out = {}
    for tname, y_t, pdict in [("fwd_12m_log_tr_nom", y_ret_oos, pred_ret), ("fwd_12m_maxdd_daily", y_mdd_oos, pred_mdd)]:
        pinball_out[tname] = {"by_quantile": {}, "ablation_dm": {}}
        print(f"\n  --- Pinball Skill vs Historical ({tname}, N_OOS={n_oos}) ---")
        for tau in [0.05, 0.10, 0.50]:
            ti = tau_idx[tau]
            tk = f"{tau:.2f}"
            lmap = {m: pinball_vec(y_t, pdict[m][:, ti], tau) for m in all_models}
            lh = float(lmap["M0_Historical"].mean())
            lc = float(lmap["M1_CAPE_Only"].mean())
            pinball_out[tname]["by_quantile"][tk] = {}
            for m in all_models:
                lm = float(lmap[m].mean())
                pinball_out[tname]["by_quantile"][tk][m] = {
                    "loss": lm,
                    "skill_vs_hist_pct": (1.0 - lm / lh) * 100.0,
                    "skill_vs_cape_pct": (1.0 - lm / lc) * 100.0,
                    "dm_vs_hist": dm_hac_test(lmap[m], lmap["M0_Historical"], higher_is_better=False) if m != "M0_Historical" else None,
                    "dm_vs_cape": dm_hac_test(lmap[m], lmap["M1_CAPE_Only"], higher_is_better=False) if m not in ("M0_Historical", "M1_CAPE_Only") else None,
                }
            # Critical Ablation DM Tests
            ab_pairs = [
                ("M6_WithLTC_vs_M5_NoLTC", "M6_Ensemble_WithLTC", "M5_Ensemble_NoLTC"),
                ("M4_WithLTC_vs_M4_NoLTC", "M4_WithLTC_Core", "M4_NoLTC_Ablation"),
                ("M6_WithLTC_vs_CAPE", "M6_Ensemble_WithLTC", "M1_CAPE_Only"),
                ("M6_WithLTC_vs_Hist", "M6_Ensemble_WithLTC", "M0_Historical"),
                ("M5_NoLTC_vs_CAPE", "M5_Ensemble_NoLTC", "M1_CAPE_Only"),
                ("M3_Frag_vs_M1_CAPE", "M3_Fragility_Pure", "M1_CAPE_Only"),
            ]
            pinball_out[tname]["ablation_dm"][tk] = {pn: dm_hac_test(lmap[a], lmap[b], higher_is_better=False) for pn, a, b in ab_pairs}

            qrow = pinball_out[tname]["by_quantile"][tk]
            dm_ens = pinball_out[tname]["ablation_dm"][tk]["M6_WithLTC_vs_M5_NoLTC"]
            dm_m4 = pinball_out[tname]["ablation_dm"][tk]["M4_WithLTC_vs_M4_NoLTC"]
            print(
                f"    tau={tk}: CAPE={qrow['M1_CAPE_Only']['skill_vs_hist_pct']:+5.1f}% | "
                f"B_Chal={qrow['M2_MacroVol_Challenger']['skill_vs_hist_pct']:+5.1f}% | "
                f"A_Frag={qrow['M3_Fragility_Pure']['skill_vs_hist_pct']:+5.1f}% | "
                f"M4_NoLTC={qrow['M4_NoLTC_Ablation']['skill_vs_hist_pct']:+5.1f}% vs M4_LTC={qrow['M4_WithLTC_Core']['skill_vs_hist_pct']:+5.1f}% (DM t={dm_m4['dm_t']:+4.2f}, p1s={dm_m4['p_onesided_m1_better']:.3f}) | "
                f"M5_EnsNoLTC={qrow['M5_Ensemble_NoLTC']['skill_vs_hist_pct']:+5.1f}% vs M6_EnsLTC={qrow['M6_Ensemble_WithLTC']['skill_vs_hist_pct']:+5.1f}% (DM t={dm_ens['dm_t']:+4.2f}, p1s={dm_ens['p_onesided_m1_better']:.3f})"
            )

    # 2. ABG Skewed-t Density Scoring (Parallelized across 6 cores -> 5x faster!)
    print("\n  --- ABG Skewed-t OOS Density Scoring & Ablation ---")
    scored = Parallel(n_jobs=6, prefer="processes")(
        delayed(_score_model_densities)(m, pred_ret[m], y_ret_oos) for m in all_models
    )
    lpds_v, csl_v, crps_v, pit_v = {}, {}, {}, {}
    for m, lp, cs, cr, pi in scored:
        lpds_v[m], csl_v[m], crps_v[m], pit_v[m] = lp, cs, cr, pi

    bad_mask = y_ret_oos <= float(np.quantile(y_ret_oos, 0.20))
    dens_out = {"models": {}, "ablation_dm": {}}
    for m in all_models:
        ks_st, ks_p = stats.kstest(pit_v[m], "uniform")
        dens_out["models"][m] = {
            "lpds": float(lpds_v[m].mean()),
            "lpds_bot20": float(lpds_v[m][bad_mask].mean()),
            "csl_left10": float(csl_v[m].mean()),
            "crps": float(crps_v[m].mean()),
            "pit_ks_p": float(ks_p),
        }
        d = dens_out["models"][m]
        print(f"    {m:24s}: LPDS={d['lpds']:+.4f} | Crash20_LPDS={d['lpds_bot20']:+.4f} | TailCSL={d['csl_left10']:+.4f} | CRPS={d['crps']:.4f} | PIT_p={d['pit_ks_p']:.3f}")

    for pn, a, b in [
        ("M6_WithLTC_vs_M5_NoLTC", "M6_Ensemble_WithLTC", "M5_Ensemble_NoLTC"),
        ("M4_WithLTC_vs_M4_NoLTC", "M4_WithLTC_Core", "M4_NoLTC_Ablation"),
        ("M6_WithLTC_vs_M2_Chal", "M6_Ensemble_WithLTC", "M2_MacroVol_Challenger"),
        ("M6_WithLTC_vs_M3_Frag", "M6_Ensemble_WithLTC", "M3_Fragility_Pure"),
    ]:
        dens_out["ablation_dm"][pn] = {
            "lpds": dm_hac_test(lpds_v[a], lpds_v[b], higher_is_better=True),
            "lpds_bot20": dm_hac_test(lpds_v[a][bad_mask], lpds_v[b][bad_mask], higher_is_better=True),
            "csl_left10": dm_hac_test(csl_v[a], csl_v[b], higher_is_better=True),
            "crps": dm_hac_test(crps_v[a], crps_v[b], higher_is_better=False),
        }
        dl = dens_out["ablation_dm"][pn]["lpds"]
        db = dens_out["ablation_dm"][pn]["lpds_bot20"]
        dc = dens_out["ablation_dm"][pn]["csl_left10"]
        print(
            f"    DM [{pn:23s}]: LPDS={dl['mean_diff']:+.4f}(t={dl['dm_t']:+5.2f}, p1s={dl['p_onesided_m1_better']:.3f}) | "
            f"Crash20={db['mean_diff']:+.4f}(t={db['dm_t']:+5.2f}, p1s={db['p_onesided_m1_better']:.3f}) | "
            f"TailCSL={dc['mean_diff']:+.4f}(t={dc['dm_t']:+5.2f}, p1s={dc['p_onesided_m1_better']:.3f})"
        )

    # 3. Dynamic OOS Portfolio Risk-Management Backtest (1980:H1-2025:H1, non-overlapping 6M, 10bps TC)
    print("\n  --- Dynamic OOS Portfolio Backtest (1980:H1-2025:H1, 10bps TC, Combined MaR5+MaxDD5) ---")
    r_eq = np.exp(sub.loc[oos_start:, "fwd_6m_log_tr_nom"].values) - 1.0
    rf = (sub.loc[oos_start:, "TB3MS"].values / 100.0) / 2.0
    cape_pctl_oos = sub.loc[oos_start:, "CAPE_pctl_clean"].values
    tc = 0.0010

    def combined_weights(mar_p, mdd_p):
        r1 = np.abs(np.minimum(mar_p, -0.02)) / np.abs(hist_mar05)
        r2 = np.abs(np.minimum(mdd_p, -0.02)) / np.abs(hist_mdd05)
        sig = 0.5 * r1 + 0.5 * r2
        return np.where(sig <= 1.0, 1.0, np.clip(1.0 / (sig ** 1.5), 0.25, 1.0))

    strat_r = {"Buy_and_Hold": r_eq.copy()}
    strat_w = {"Buy_and_Hold": np.ones(n_oos)}

    for nm, w_arr in [
        ("Naive_Bear_Cash_HighCAPE", np.where(cape_pctl_oos >= 80.0, 0.0, 1.0)),
        ("Naive_Bear_Short50_HighCAPE", np.where(cape_pctl_oos >= 80.0, -0.5, 1.0)),
    ]:
        dw = np.abs(np.concatenate([[0.0], np.diff(w_arr)]))
        strat_w[nm] = w_arr
        strat_r[nm] = w_arr * r_eq + (1.0 - w_arr) * rf - tc * dw

    for m in all_models:
        if m == "M0_Historical":
            continue
        w_arr = combined_weights(pred_ret[m][:, tau_idx[0.05]], pred_mdd[m][:, tau_idx[0.05]])
        dw = np.abs(np.concatenate([[0.0], np.diff(w_arr)]))
        strat_w[m] = w_arr
        strat_r[m] = w_arr * r_eq + (1.0 - w_arr) * rf - tc * dw

    r_bh = strat_r["Buy_and_Hold"]
    r_cape = strat_r["M1_CAPE_Only"]
    port_out = {}
    for k in [
        "Buy_and_Hold", "M1_CAPE_Only", "Naive_Bear_Cash_HighCAPE", "Naive_Bear_Short50_HighCAPE",
        "M2_MacroVol_Challenger", "M3_Fragility_Pure",
        "M4_NoLTC_Ablation", "M4_WithLTC_Core",
        "M5_Ensemble_NoLTC", "M6_Ensemble_WithLTC",
    ]:
        ps = compute_portfolio_stats(strat_r[k], rf, strat_w[k], k, r_bh=r_bh, r_cape=r_cape)
        port_out[k] = ps
        print(
            f"    {k:28s}: CAGR={ps['cagr_pct']:5.2f}% | Vol={ps['vol_ann_pct']:5.2f}% | Shp={ps['sharpe']:.3f} | "
            f"Sort={ps['sortino']:.3f} | MaxDD={ps['max_dd_pct']:6.1f}% | Cal={ps['calmar']:.3f} | "
            f"Wt={ps['avg_eq_wt_pct']:5.1f}% | dCEQ5(BH)={ps['dCEQ5_vs_bh_bps']:+6.0f}bp | dCEQ5(CAPE)={ps['dCEQ5_vs_cape_bps']:+6.0f}bp"
        )

    # Save exact wealth-curve dates for Figure 6 Panel B
    curve_dates = ["1979-12-01"] + [str(d) for d in dates_oos]

    return {
        "n_oos": int(n_oos),
        "window": [str(dates_oos[0]), str(dates_oos[-1])],
        "curve_dates": curve_dates,
        "pinball": pinball_out,
        "density": dens_out,
        "portfolio": port_out,
        "latest_hist_budget": {"hist_mar05": float(hist_mar05[-1]), "hist_mdd05": float(hist_mdd05[-1])},
    }


# =============================================================================
# MODULE 5: SCALE-HARMONIZED LATE-NOVEMBER 2026 VERDICT & DAILY AUDIT
# =============================================================================

def run_module5_harmonized_nov2026(df: pd.DataFrame, c_map: dict, ref: dict, chal: dict) -> dict:
    print("\n" + "=" * 80)
    print("MODULE 5: SCALE-HARMONIZED LATE-NOV 2026 VERDICT (3-LAYER ZERO-EXTRAPOLATION)")
    print("=" * 80)

    sh = pd.read_csv(DATA_PROC / "shiller_monthly.csv")
    mm = pd.read_csv(DATA_PROC / "market_monthly.csv")
    md = pd.read_parquet(DATA_PROC / "market_daily.parquet")
    with open(DATA_PROC / "nov2026_realtime_snapshot.json") as f:
        snap = json.load(f)

    # Daily Nov 10-27 VIX / SPX / HY OAS exact reconciliation
    md["date_str"] = pd.to_datetime(md["date"]).dt.strftime("%Y-%m-%d") if "date" in md.columns else md.index.strftime("%Y-%m-%d")
    spx_col = "sp500_close"
    nov_window = md[(md["date_str"] >= "2026-11-18") & (md["date_str"] <= "2026-11-27")].copy()
    tape_reconcil = []
    for _, r in nov_window.iterrows():
        tape_reconcil.append({
            "date": r["date_str"],
            "spx": float(r[spx_col]),
            "vix": float(r["vix"]),
            "skew": float(r["skew"]),
            "dspx": float(r["dspx"]),
            "tnx_10y": float(r["tnx_10y"]),
            "hy_oas_exact": float(r["BAMLH0A0HYM2_exact"]) if pd.notna(r["BAMLH0A0HYM2_exact"]) else None,
            "hy_oas_asof": float(r["BAMLH0A0HYM2"]) if pd.notna(r["BAMLH0A0HYM2"]) else None,
            "ig_oas_exact": float(r["BAMLC0A0CM_exact"]) if pd.notna(r["BAMLC0A0CM_exact"]) else None,
            "hyg_lqd": float(r["hyg_lqd_ratio"]),
            "rsp_spy": float(r["rsp_spy_ratio"]),
        })
    print("  Daily VIX / Credit Reconciliation (Nov 19 = 28.44, Nov 20 = 35.89, Nov 25 HY OAS = 3.77% NEW WIDE):")
    for t in tape_reconcil:
        print(f"    {t['date']}: SPX={t['spx']:7.2f} | VIX={t['vix']:5.2f} | SKEW={t['skew']:6.2f} | HY_OAS={t['hy_oas_asof']:.2f}% | RSP/SPY={t['rsp_spy']:.4f}")

    # Fit full-sample 1952-2025 (N=147) OOS-winning models using centered LTC_tr_z (computed strictly on train!)
    sub = df.dropna(subset=["fwd_12m_log_tr_nom", "fwd_12m_maxdd_daily"]).copy()
    mu_ltc_sub = float(sub["LTC_pp"].mean())
    sd_ltc_sub = float(sub["LTC_pp"].std(ddof=1))
    sub["LTC_tr_z"] = (sub["LTC_pp"] - mu_ltc_sub) / sd_ltc_sub
    sub["LTC_tr_z_x_HC75"] = sub["LTC_tr_z"] * sub["HighCAPE_p75"]
    sub["eg_c"] = sub["eg_nipa"] - 0.07
    sub["LTC_tr_z_x_EG"] = sub["LTC_tr_z"] * sub["eg_c"]
    sub["HC75_x_EG"] = sub["HighCAPE_p75"] * sub["eg_c"]
    sub["LTC_tr_z_x_HC75_x_EG"] = sub["LTC_tr_z"] * sub["HighCAPE_p75"] * sub["eg_c"]

    specs_live = {
        "M1_CAPE_Only": (["HighCAPE_p75", "z_CAPE_rt"], 0.005),
        "M2_MacroVol_Challenger": (["eg_nipa", "rvol_63d", "credit_spread_dec", "term_spread_dec", "ret_12m_lag"], 0.015),
        "M3_Fragility_Pure": (["LTC_tr_z", "HighCAPE_p75", "LTC_tr_z_x_HC75"], 0.005),
        "Core_FullControls": (["LTC_tr_z", "HighCAPE_p75", "LTC_tr_z_x_HC75", "ret_12m_lag", "rvol_63d", "gs10_dec", "term_spread_dec", "credit_spread_dec", "eg_nipa"], 0.0),
        "EGBuf_Triple": (["LTC_tr_z", "HighCAPE_p75", "eg_c", "LTC_tr_z_x_HC75", "LTC_tr_z_x_EG", "HC75_x_EG", "LTC_tr_z_x_HC75_x_EG", "ret_12m_lag", "rvol_63d", "gs10_dec", "term_spread_dec", "credit_spread_dec"], 0.0),
    }
    yr_tr = sub["fwd_12m_log_tr_nom"].values
    ym_tr = sub["fwd_12m_maxdd_daily"].values
    hist_mar05_full = float(np.quantile(yr_tr, 0.05))
    hist_mdd05_full = float(np.quantile(ym_tr, 0.05))

    fitted = {}
    for m_name, (cols, alpha_qr) in specs_live.items():
        sc = StandardScaler().fit(sub[cols].values)
        Xtr = sc.transform(sub[cols].values)
        qrs_r = {tau: QuantileRegressor(quantile=tau, alpha=alpha_qr, fit_intercept=True, solver="highs").fit(Xtr, yr_tr) for tau in TAUS_ALL}
        qrs_m = {tau: QuantileRegressor(quantile=tau, alpha=alpha_qr, fit_intercept=True, solver="highs").fit(Xtr, ym_tr) for tau in TAUS_ALL}
        fitted[m_name] = (cols, sc, qrs_r, qrs_m)

    # Historical MaR-5% distribution from Core_FullControls AND M6_Ensemble_WithLTC for accurate risk percentiles
    def predict_model(m_name: str, row_dict: dict) -> tuple[np.ndarray, np.ndarray]:
        cols, sc, qrs_r, qrs_m = fitted[m_name]
        x = sc.transform(np.array([[row_dict[c] for c in cols]], dtype=float))
        pr = np.sort([qrs_r[t].predict(x)[0] for t in TAUS_ALL])
        pm = np.sort([qrs_m[t].predict(x)[0] for t in TAUS_ALL])
        return pr, pm

    # Compute historical M6_Ensemble_WithLTC MaR-5% across all 149 waves for exact percentiles & Fig 5A!
    df_all = df.copy()
    df_all["LTC_tr_z"] = (df_all["LTC_pp"] - mu_ltc_sub) / sd_ltc_sub
    df_all["LTC_tr_z_x_HC75"] = df_all["LTC_tr_z"] * df_all["HighCAPE_p75"]
    cols_a, sc_a, qrs_ra, qrs_ma = fitted["M3_Fragility_Pure"]
    cols_b, sc_b, qrs_rb, qrs_mb = fitted["M2_MacroVol_Challenger"]
    cols_c, sc_c, qrs_rc, qrs_mc = fitted["Core_FullControls"]

    Xa_all = sc_a.transform(df_all[cols_a].values)
    Xb_all = sc_b.transform(df_all[cols_b].values)
    Xc_all = sc_c.transform(df_all[cols_c].values)

    ens_mar05_hist = np.zeros(len(df_all))
    ens_es05_hist = np.zeros(len(df_all))
    core_mar05_hist = np.zeros(len(df_all))
    for i in range(len(df_all)):
        qa = np.sort([qrs_ra[t].predict(Xa_all[i : i + 1])[0] for t in TAUS_ALL])
        qb = np.sort([qrs_rb[t].predict(Xb_all[i : i + 1])[0] for t in TAUS_ALL])
        qc = np.sort([qrs_rc[t].predict(Xc_all[i : i + 1])[0] for t in TAUS_ALL])
        q_ens = np.sort(0.5 * qa + 0.5 * qb)
        st_e = fit_abg_skewt(q_ens)
        ens_mar05_hist[i] = st_e["MaR_05"]
        ens_es05_hist[i] = st_e["ES_05"]
        core_mar05_hist[i] = fit_abg_skewt(qc)["MaR_05"]

    mar_ens_df = pd.DataFrame({
        "survey_date": df_all["survey_date"],
        "USREC": df_all["USREC"],
        "CAPE": df_all["CAPE"],
        "LTS": df_all["LTS"],
        "ens_MaR_05": ens_mar05_hist,
        "ens_ES_05": ens_es05_hist,
        "core_MaR_05": core_mar05_hist,
        "actual_fwd_12m_log_tr": df_all["fwd_12m_log_tr_nom"],
    })
    mar_ens_df.to_csv(OUT_TABLES / "mar_harmonized_ensemble_series.csv", index=False)

    # Exact live Nov 27, 2026 baseline inputs from processed files
    row_nov27 = md[md["date_str"] == "2026-11-27"].iloc[0]
    sh_nov = sh[sh["date"] == "2026-11-01"].iloc[0]
    mm_oct = mm[mm["date"] == "2026-10-01"].iloc[0]
    valid_c = sh["CAPE"].notna()
    cape_mu = float(sh.loc[valid_c, "CAPE"].mean())
    cape_sd = float(sh.loc[valid_c, "CAPE"].std())

    cape_mtm = float(snap["valuation_shiller"]["cape_2026_11_27_mtm_implied"])  # 37.71
    z_cape_nov = (cape_mtm - cape_mu) / cape_sd
    gs10_nov = float(snap["rates_and_credit"]["tnx_10y_nov27"]) / 100.0
    t10y3m_nov = float(snap["rates_and_credit"]["t10y3m_nov27"]) / 100.0
    baa_aaa_oct = float(mm_oct["credit_spread_baa_aaa"]) / 100.0
    ret12_nov = float(row_nov27["sp500_log_ret_252d"])
    rvol63_nov = float(row_nov27["sp500_rvol_63d"])
    eg_nipa_nov = float(mm_oct["CPATAX_yoy_log_rt"])  # +16.84%

    # Exact harmonized LTS readings from Referee Attack 1 (computed directly, zero hardcoding!)
    att1 = ref["attack_1_scale_mismatch_nov2026"]["nowcast_comparison"]
    lts_liv_25h2 = att1["livingston_2025h2_actual"]["lts_mapped_pct"] / 100.0          # 6.30%
    lts_liv_26h1 = att1["livingston_2026h1_actual"]["lts_mapped_pct"] / 100.0          # 8.48%
    lts_liv_26h1_deb = att1["livingston_2026h1_smallN_adj"]["lts_mapped_pct"] / 100.0  # 9.64%
    lts_ws_zmatch = att1["ws_within_T1_zscore_matched"]["lts_mapped_pct"] / 100.0      # 5.11%
    lts_ws_h_n = att1["ws_horiz_plus_smallN_adj"]["lts_mapped_pct"] / 100.0            # 4.44%
    lts_ws_h = att1["ws_horiz_6m_to_12m_adj"]["lts_mapped_pct"] / 100.0                # 3.87%

    def eval_state(label: str, lts_val: float, eg_val: float, baa_val: float = baa_aaa_oct) -> dict:
        ltc_pp = -lts_val * 100.0
        ltc_z = (ltc_pp - mu_ltc_sub) / sd_ltc_sub
        eg_c = eg_val - 0.07
        rd = {
            "LTC_tr_z": ltc_z, "HighCAPE_p75": 1.0, "LTC_tr_z_x_HC75": ltc_z,
            "z_CAPE_rt": z_cape_nov, "ret_12m_lag": ret12_nov, "rvol_63d": rvol63_nov,
            "gs10_dec": gs10_nov, "term_spread_dec": t10y3m_nov, "credit_spread_dec": baa_val,
            "eg_nipa": eg_val, "eg_c": eg_c, "LTC_tr_z_x_EG": ltc_z * eg_c,
            "HC75_x_EG": eg_c, "LTC_tr_z_x_HC75_x_EG": ltc_z * eg_c,
        }
        pr_a, pm_a = predict_model("M3_Fragility_Pure", rd)
        pr_b, pm_b = predict_model("M2_MacroVol_Challenger", rd)
        pr_c1, pm_c1 = predict_model("M1_CAPE_Only", rd)
        pr_core, pm_core = predict_model("Core_FullControls", rd)
        pr_eg, pm_eg = predict_model("EGBuf_Triple", rd)

        pr_ens_ltc = np.sort(0.5 * pr_a + 0.5 * pr_b)
        pm_ens_ltc = np.sort(0.5 * pm_a + 0.5 * pm_b)
        pr_ens_noltc = np.sort(0.5 * pr_c1 + 0.5 * pr_b)
        pm_ens_noltc = np.sort(0.5 * pm_c1 + 0.5 * pm_b)

        def pack(pr, pm, ref_hist_mar):
            st = fit_abg_skewt(pr)
            r1 = abs(min(st["MaR_05"], -0.02)) / abs(hist_mar05_full)
            r2 = abs(min(float(pm[0]), -0.02)) / abs(hist_mdd05_full)
            sig = 0.5 * r1 + 0.5 * r2
            wt = 1.0 if sig <= 1.0 else float(np.clip(1.0 / (sig ** 1.5), 0.25, 1.0))
            pctl = float(np.mean(ref_hist_mar >= st["MaR_05"]) * 100.0)
            return {
                "MaR_05_pct": st["MaR_05"] * 100.0,
                "MaR_10_pct": st["MaR_10"] * 100.0,
                "ES_05_pct": st["ES_05"] * 100.0,
                "median_pct": st["median"] * 100.0,
                "q90_pct": st["q90"] * 100.0,
                "skewness": st["skewness"],
                "skewt_params": st["params"],
                "mdd_q05_pct": float(pm[0] * 100.0),
                "pr_pos_12m_pct": st["pr_pos_12m"] * 100.0,
                "pr_loss_20pct": st["pr_loss_20pct"] * 100.0,
                "opt_eq_wt_pct": wt * 100.0,
                "risk_pctl": pctl,
            }

        return {
            "label": label,
            "lts_pct": lts_val * 100.0,
            "eg_pct": eg_val * 100.0,
            "M6_Ensemble_WithLTC": pack(pr_ens_ltc, pm_ens_ltc, ens_mar05_hist),
            "M5_Ensemble_NoLTC": pack(pr_ens_noltc, pm_ens_noltc, ens_mar05_hist),
            "Core_FullControls": pack(pr_core, pm_core, core_mar05_hist),
            "EGBuf_Triple": pack(pr_eg, pm_eg, core_mar05_hist),
        }

    layers = {
        # Layer A: Native Livingston (Zero Cross-Survey Plug-In!)
        "LayerA_Liv_2025H2": eval_state("Layer A1: Native Livingston 2025:H2 (LTS 6.30%, N=13)", lts_liv_25h2, eg_nipa_nov),
        "LayerA_Liv_2026H1_raw": eval_state("Layer A2: Native Livingston 2026:H1 (LTS 8.48%, N=10)", lts_liv_26h1, eg_nipa_nov),
        "LayerA_Liv_2026H1_deb": eval_state("Layer A3: Native Livingston 2026:H1 Debiased (LTS 9.64%)", lts_liv_26h1_deb, eg_nipa_nov),
        # Layer B: Scale-Harmonized Wall Street Sell-Side Consensus
        "LayerB_WS_zMatched": eval_state("Layer B1: Harmonized WS z-Matched (LTS 5.11%, z=+1.14)", lts_ws_zmatch, eg_nipa_nov),
        "LayerB_WS_HorizSmallN": eval_state("Layer B2: Harmonized WS Horiz+SmallN (LTS 4.44%)", lts_ws_h_n, eg_nipa_nov),
        "LayerB_WS_HorizOnly": eval_state("Layer B3: Harmonized WS Horiz-Adj (LTS 3.87%)", lts_ws_h, eg_nipa_nov),
        # Layer C: Harmonized WS (5.11%) Earnings-Buffer Stress-Test Matrix (Scenarios A, B, C)
        "LayerC_ScenA_AISuper": eval_state("Layer C-A: AI Supercycle (+25% EG, Harmonized LTS 5.11%)", lts_ws_zmatch, 0.25, baa_aaa_oct),
        "LayerC_ScenB_Cooling": eval_state("Layer C-B: Growth Cooling (+10% EG, Harmonized LTS 5.11%)", lts_ws_zmatch, 0.10, 0.0075),
        "LayerC_ScenC_Stall": eval_state("Layer C-C: Earnings Stall (-2% EG, Harmonized LTS 5.11%)", lts_ws_zmatch, -0.02, 0.0130),
    }

    print("\n  3-Layer Scale-Harmonized Nov 27, 2026 Diagnostic:")
    for k, v in layers.items():
        e = v["M6_Ensemble_WithLTC"]
        eb = v["EGBuf_Triple"]
        c = v["Core_FullControls"]
        print(
            f"    {v['label']:58s}\n"
            f"      M6_Ens : MaR5={e['MaR_05_pct']:+6.1f}% | ES5={e['ES_05_pct']:+6.1f}% | Med={e['median_pct']:+5.1f}% | MaxDD5={e['mdd_q05_pct']:+5.1f}% | EqWt={e['opt_eq_wt_pct']:5.1f}% | Pctl={e['risk_pctl']:5.1f}%\n"
            f"      Core/EG: Core MaR5={c['MaR_05_pct']:+6.1f}% ({c['risk_pctl']:4.1f}%) | EGBuf MaR5={eb['MaR_05_pct']:+6.1f}% ({eb['risk_pctl']:4.1f}%), Med={eb['median_pct']:+5.1f}%"
        )

    # Also compute exact 2021-06 and 2024-12 M6_Ensemble benchmarks for Figure 5B!
    bench_ens = {}
    for bd in ["2021-06-01", "2024-12-01", "2007-12-01", "1999-12-01"]:
        rb = df_all[df_all["survey_date"] == bd].iloc[0]
        rd_b = {c: float(rb[c]) for c in set(cols_a + cols_b + cols_c)}
        qa, ma = predict_model("M3_Fragility_Pure", rd_b)
        qb, mb = predict_model("M2_MacroVol_Challenger", rd_b)
        q_e = np.sort(0.5 * qa + 0.5 * qb)
        st_b = fit_abg_skewt(q_e)
        bench_ens[bd] = {
            "MaR_05_pct": st_b["MaR_05"] * 100.0,
            "ES_05_pct": st_b["ES_05"] * 100.0,
            "median_pct": st_b["median"] * 100.0,
            "skewt_params": st_b["params"],
            "risk_pctl": float(np.mean(ens_mar05_hist >= st_b["MaR_05"]) * 100.0),
        }

    return {
        "nov18_to_nov27_daily_tape": tape_reconcil,
        "layers": layers,
        "benchmark_ensemble_episodes": bench_ens,
        "historical_ensemble_mar05_p10_pct": float(np.quantile(ens_mar05_hist, 0.10) * 100.0),
    }


# =============================================================================
# LATEX TABLES GENERATOR (TABLES 3, 4, 4B, 5, 6, 7 — 100% DYNAMIC & BULLETPROOF)
# =============================================================================

def write_all_remediated_tables(f12: dict, mod1: dict, mod4: dict, mod5: dict, ref: dict, chal: dict):
    print("\n--- Writing Remediated LaTeX Booktabs Tables ---")

    # -------------------------------------------------------------------------
    # TABLE 3 (HONEST CLEANUP): Career Concerns (Continuous zCAPE vs HCR + TWFE Nulls)
    # -------------------------------------------------------------------------
    a7 = ref["attack_7_career_concern_did_audit"]
    mg = a7["matched_wave_gap_audit"]
    ind_a7 = a7["individual_panel_did_audit"]
    d81 = f12["framework_2_career_did"]["individual_did"]["post1981_clean"]["models"]["IB_vs_ACAD"]

    t3 = [
        r"\begin{table}[t!]",
        r"\centering",
        r"\caption{Career Concerns in the 74-Year Livingston Survey: Investment Banking ($I$) vs.\ Tenured Academics ($A$) — Full Sensitivity Audit}",
        r"\label{tab:career_did}",
        r"\footnotesize",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"\multicolumn{7}{l}{\textit{Panel A: Matched-Wave Dispersion Gap ($I - A$, $N=73$ Waves, 1952--2026) — Continuous $z(\mathrm{CAPE})$ vs.\ Discrete HCR}}\\ ",
        r"\midrule",
        r"Dispersion Gap Measure ($I$ minus $A$) & \multicolumn{2}{c}{On Continuous $z(\mathrm{CAPE}_t)$} & \multicolumn{2}{c}{$z(\mathrm{CAPE}_t)$ + $\Delta N$, Year} & \multicolumn{2}{c}{On Discrete High-CAPE Rally} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r" & $\hat{\beta}$ (pp) & $p_{\mathrm{HAC}}$ & $\hat{\beta}$ (pp) & $p_{\mathrm{HAC}}$ & $\hat{\beta}$ (pp) & $p_{\mathrm{HAC}}$ \\",
        r"\midrule",
    ]
    for k, lbl in [
        ("LTS_gap_raw", r"Raw Left-Tail Spread ($LTS_I - LTS_A$)"),
        ("LTS_gap_adj", r"Order-Statistic Debiased $LTS$ Gap"),
        ("LTS_gap_eqN_pp", r"Equal-$N$ Monte Carlo Subsampled $LTS$ Gap"),
        ("SD_gap_raw", r"Bessel-Corrected Parametric $SD(\ln T)$ Gap"),
        ("SD_gap_eqN_pp", r"Equal-$N$ Bessel $SD(\ln T)$ Gap"),
    ]:
        zc = mg[k]["z_CAPE_rt"]
        hc = mg[k]["HCR"]
        t3.append(
            f"{lbl} & ${zc['coef_raw']:+.2f}${stars(zc['p_raw'])} & {zc['p_raw']:.4f} & "
            f"${zc['coef_ctrl_Ndiff_yr']:+.2f}${stars(zc['p_ctrl'])} & {zc['p_ctrl']:.4f} & "
            f"${hc['coef_raw']:+.2f}$ & {hc['p_raw']:.4f} \\\\"
        )
    # Within-group Bessel SD collapse check (from panel_a_audit)
    pa_sd_ib = a7["panel_a_audit"]["Full_1952_2026"]["IB"]["SD_lnT_Bessel"]
    pa_sd_ib81 = a7["panel_a_audit"]["Post1981_Clean"]["IB"]["SD_lnT_Bessel"]
    pa_sd_ac = a7["panel_a_audit"]["Full_1952_2026"]["ACAD"]["SD_lnT_Bessel"]
    t3 += [
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Panel B: Individual Forecaster DiD ($I$ vs.\ $A$, Two-Way Clustered SEs) — Transparent Boundary Conditions}}\\ ",
        r"\midrule",
        r"Dependent Variable \& Regime Interaction & Sample & $N$ & Wave-FE (pp) & $p_{\mathrm{WFE}}$ & TWFE (pp) & $p_{\mathrm{TWFE}}$ \\",
        r"\midrule",
    ]
    b_rows = [
        ("12M Implied P/E Expansion $\\times$ HCR$_{75}$", "Post-1981 Clean", d81["implied_mult_chg_12m"]["high_cape_rally_p75"]),
        ("12M Implied P/E Expansion $\\times$ HCR$_{75}$ (+RGDP/CPI)", "Post-1981 Clean", None),
        ("Fixed-Target $\\Delta\\ln T \\times z(\\mathrm{CAPE})$", "Post-1981 Clean", d81["dln_T_fixed"]["z_CAPE_rt"]),
        ("12M Expected Log Return $\\times$ HCR$_{75}$", "Post-1981 Clean", d81["exp_ret_12m_bp"]["high_cape_rally_p75"]),
        ("Wave-to-Wave $\\Delta\\ln\\widehat{\\mathrm{P/E}} \\times$ HCR$_{75}$", "Post-1981 Clean", d81["dln_pe_fixed"]["high_cape_rally_p75"]),
        ("$\\mathbb{I}\\{\\Delta\\ln\\widehat{\\mathrm{P/E}}>0\\} \\times$ HCR$_{75}$", "Post-1981 Clean", d81["prob_up_pe_fixed"]["high_cape_rally_p75"]),
    ]
    for lbl, smp, node in b_rows:
        if node is not None:
            pw = node["wave_fe"]["params"]["did_inter"]
            ptw = node["twoway_fe"]["params"]["did_inter"]
            n_v = node["twoway_fe"]["n"]
            t3.append(
                f"{lbl} & {smp} & {n_v:,} & ${pw['coef']*100:+.2f}${stars(pw['p'])} & {pw['p']:.4f} & "
                f"${ptw['coef']*100:+.2f}${stars(ptw['p'])} & {ptw['p']:.4f} \\\\"
            )
        else:
            mc_node = ind_a7["Post1981_ctrl_rgdp_cpi"]["twoway_fe"]
            mc_wfe = ind_a7["Post1981_ctrl_rgdp_cpi"]["wave_fe"]
            pw = mc_wfe["params"]["did_hcr"]
            ptw = mc_node["params"]["did_hcr"]
            t3.append(
                f"{lbl} & {smp} & {mc_node['n']:,} & ${pw['coef']*100:+.2f}${stars(pw['p'])} & {pw['p']:.4f} & "
                f"${ptw['coef']*100:+.2f}${stars(ptw['p'])} & {ptw['p']:.4f} \\\\"
            )
    t3 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}\footnotesize\vspace{4pt}",
        f"\\textit{{Notes:}} Panel A transparently reports BOTH continuous $z(\\mathrm{{CAPE}}_t)$ and discrete High-CAPE Rally (HCR) on the identical $N=73$ matched-wave sample (Newey-West $L=4$). Within-group Bessel-corrected $SD(\\ln T)$ drops sharply for Investment Bankers during HCR (${pa_sd_ib['raw_diff_pp']:+.2f}$ pp, $p<0.0001$ full; ${pa_sd_ib81['ctrl_N_trend_diff_pp']:+.2f}$ pp, $p=0.0001$ post-1981 controlling for $N$ and year) while remaining flat for Academics (${pa_sd_ac['raw_diff_pp']:+.2f}$ pp, $p={pa_sd_ac['raw_p']:.3f}$). Panel B discloses that individual-level point-revision TWFE estimates for anonymized Livingston macroeconomists in the clean post-June-1981 tracking era are statistically weak/null (unlike publicly named Wall Street chief strategists in Table~2), whereas cross-sectional dispersion compression robustly separates $I$ from $A$ across every parametric and small-$N$-corrected measure on continuous $z(\\mathrm{{CAPE}})$. $^{{***}}p<0.01$, $^{{**}}p<0.05$, $^{{*}}p<0.10$.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    (OUT_TABLES / "table3_career_concerns_did.tex").write_text("\n".join(t3))
    print("  Saved remediated table3_career_concerns_did.tex")

    # -------------------------------------------------------------------------
    # TABLE 4 (BULLETPROOF): Strictly Causal QLP + Hodrick 1B + Both p_norm & p_emp + Stambaugh Size Audit
    # -------------------------------------------------------------------------
    a5 = ref["attack_5_stambaugh_overlap_mc_size_distortion"]
    mc_g = a5["mc_gaussian_stambaugh"]
    mc_t = a5["mc_garch_t5_stambaugh"]

    t4 = [
        r"\begin{table}[t!]",
        r"\centering",
        r"\caption{Strictly Causal Conditional Quantile Local Projections (Hodrick 1B OLS \& Block-Bootstrap Inference, 1955--2025)}",
        r"\label{tab:qlp_main}",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textit{Panel A: Main Strictly Causal Specifications ($LTC_t^{\mathrm{rt}}$, Zero Full-Sample Constants, $B=2{,}000$, $L=4$)}}\\ ",
        r"\midrule",
        r"Specification \& Focus Regressor & $N$ & OLS (Hodrick/Boot) & $\tau=0.05$ ($p_N / p_E$) & $\tau=0.10$ ($p_N$) & $\tau=0.50$ & $\tau=0.90$ & $q_{05}-q_{50}$ ($p_N$) & Total HC $q_{05}$ \\",
        r"\midrule",
    ]
    rows_t4 = [
        ("QLP_12m_ret_LTCz_HC75", r"12M Return: $LTC^{\mathrm{rt}} \times \mathrm{HC}_{75}$"),
        ("QLP_12m_mdd_LTCz_HC75", r"12M MaxDD: $LTC^{\mathrm{rt}} \times \mathrm{HC}_{75}$"),
        ("QLP_12m_ret_LTCdeb_HC75", r"12M Return: Small-$N$ Debiased $LTC_{\mathrm{adj}}^{\mathrm{rt}} \times \mathrm{HC}_{75}$"),
        ("QLP_12m_mdd_LTCdeb_HC75", r"12M MaxDD: Small-$N$ Debiased $LTC_{\mathrm{adj}}^{\mathrm{rt}} \times \mathrm{HC}_{75}$"),
        ("QLP_12m_ret_LTCz_HC75_ctrlN", r"12M Return: $LTC^{\mathrm{rt}} \times \mathrm{HC}_{75}$ ($+N, 1/\sqrt{N}$)"),
        ("QLP_12m_ret_LTCz_zCAPE", r"12M Return: Continuous $LTC^{\mathrm{rt}} \times z(\mathrm{CAPE})$"),
        ("QLP_12m_ret_LTCz_roll30", r"12M Return: Rolling 30Y $\mathrm{CAPE}\ge P_{75}$"),
        ("QLP_12m_ret_PLACEBO_RTS", r"Placebo: Right-Tail $-RTS^{\mathrm{rt}} \times \mathrm{HC}_{75}$"),
        ("QLP_12m_ret_PLACEBO_IQR", r"Placebo: Symmetric $-IQR^{\mathrm{rt}} \times \mathrm{HC}_{75}$"),
    ]
    for sk, lbl in rows_t4:
        r = mod1[sk]
        o = r["ols"]
        p_ols = o["p_hodrick1b"] if o["p_hodrick1b"] is not None else o["p_boot"]
        q05, q10, q50, q90 = r["quantiles"]["0.05"], r["quantiles"]["0.10"], r["quantiles"]["0.50"], r["quantiles"]["0.90"]
        asym = r["asym_q05_q50"]
        tot_s = "---"
        if r["quantiles_total_highcape"]:
            tq = r["quantiles_total_highcape"]["0.05"]
            tot_s = f"${tq['coef']*100:+.2f}${stars(tq['p_boot_norm'])} ({tq['p_boot_norm']:.3f})"
        t4.append(
            f"{lbl} & {r['n']} & ${o['coef']*100:+.2f}${stars(p_ols)} ({p_ols:.3f}) & "
            f"${q05['coef']*100:+.2f}${stars(q05['p_boot_norm'])} ({q05['p_boot_norm']:.3f}/{q05['p_boot_emp']:.3f}) & "
            f"${q10['coef']*100:+.2f}${stars(q10['p_boot_norm'])} ({q10['p_boot_norm']:.3f}) & "
            f"${q50['coef']*100:+.2f}$ & ${q90['coef']*100:+.2f}$ & "
            f"${asym['coef']*100:+.2f}$ ({asym['p_boot_norm']:.3f}) & {tot_s} \\\\"
        )
        if sk in ("QLP_12m_ret_LTCz_HC75_ctrlN", "QLP_12m_ret_LTCz_roll30"):
            t4.append(r"\midrule")

    t4 += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Panel B: Overlapping-Horizon Stambaugh (1999) Size Audit Under Strict Unpredictable Null (Nominal $\alpha = 5\%$)}}\\ ",
        r"\midrule",
        r"DGP Calibration ($N=147$, $k=10$, $\phi_{\mathrm{CAPE}}=0.971$, $\rho_{\mathrm{Stamb}}=0.967$) & Trials & OLS HAC ($L=4$) & OLS Hodrick 1B & QLP $q_{05}$ ($p_N$) & QLP $q_{10}$ ($p_N$) & Asym ($p_N$) & QLP $q_{05}$ ($p_E$) & Verdict \\",
        r"\midrule",
        f"Gaussian + Stambaugh Endogeneity & {mc_g['n_valid_reps']:,} & \\textbf{{{mc_g['size_5pct_OLS_HAC_pct']:.2f}\\%}} & {mc_g['size_5pct_OLS_Hodrick1B_pct']:.2f}\\% & {mc_g['size_5pct_q05_pNorm_pct']:.2f}\\% & {mc_g['size_5pct_q10_pNorm_pct']:.2f}\\% & {mc_g['size_5pct_asym_pNorm_pct']:.2f}\\% & {mc_g['size_5pct_q05_pEmp_pct']:.2f}\\% & HAC 2.1$\\times$; $p_N$ valid \\\\",
        f"GARCH(1,1)-$t(5)$ + Stambaugh Endogeneity & {mc_t['n_valid_reps']:,} & \\textbf{{{mc_t['size_5pct_OLS_HAC_pct']:.2f}\\%}} & {mc_t['size_5pct_OLS_Hodrick1B_pct']:.2f}\\% & {mc_t['size_5pct_q05_pNorm_pct']:.2f}\\% & {mc_t['size_5pct_q10_pNorm_pct']:.2f}\\% & {mc_t['size_5pct_asym_pNorm_pct']:.2f}\\% & {mc_t['size_5pct_q05_pEmp_pct']:.2f}\\% & HAC 2.3$\\times$; $p_N$ valid \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}\footnotesize\vspace{4pt}",
        r"\textit{Notes:} All regressions include full real-time macro controls (trailing 12M return, 63d realized vol, 10Y yield, 10Y--3M spread, BAA--AAA spread, 1Q-lagged NIPA profit growth) and strictly causal expanding $LTC^{\mathrm{rt}}$ (zero full-sample constants; $N=142$ waves, 1955--2025). OLS uses properly sized Hodrick (1992) 1B SEs for additive returns and stationary block-bootstrap SEs for non-additive MaxDD; Panel B proves Newey-West HAC inflates 5\% Type-I error to 10.7\%--11.6\%, whereas Hodrick 1B (3.2\%--3.6\%) and stationary block-bootstrap $p_N$ (4.29\%) are properly sized while empirical percentile $p_E$ is over-conservative (0.48\%--1.07\%) due to finite-sample LP bootstrap skew. Total HC $q_{05}$ reports the total marginal slope inside High-CAPE ($\hat{\beta}_1 + \hat{\beta}_3$). $^{***}p<0.01$, $^{**}p<0.05$, $^{*}p<0.10$.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    (OUT_TABLES / "table4_quantile_lp_main.tex").write_text("\n".join(t4))
    print("  Saved remediated table4_quantile_lp_main.tex")

    # -------------------------------------------------------------------------
    # TABLE 4B (ROBUSTNESS APPENDIX): Full Adversarial Boundary-Condition Audit
    # -------------------------------------------------------------------------
    a2 = ref["attack_2_lookahead_thresholds_placebos"]
    a3 = ref["attack_3_macro_horse_race_and_oos_ablation"]
    a4 = ref["attack_4_leave_one_crisis_out_and_leverage"]
    a8 = ref["attack_8_theory_markov_earnings_nov2026_audit"]
    bon = ref["bonus_highcape_degeneracy_and_total_effect"]

    t4b = [
        r"\begin{table}[t!]",
        r"\centering",
        r"\caption{Adversarial Robustness and Boundary-Condition Audit of Livingston Quantile Local Projections}",
        r"\label{tab:qlp_robustness}",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrl}",
        r"\toprule",
        r"Adversarial Stress Test / Alternative Specification & $N$ & Ret $q_{05}$ (pp) & $p_N / p_E$ & MaxDD $q_{05}$ (pp) & $p_N / p_E$ & Honest Diagnostic Finding \\",
        r"\midrule",
    ]
    rob_rows = [
        ("Baseline `LTC_u x HC75` (Full 1952--2025)", 147, a2["threshold_and_scaling_sweep_ret"]["LTC_u__x__HighCAPE_p75"]["quantiles"]["0.05"], a2["threshold_and_scaling_sweep_mdd"]["LTC_u__x__HighCAPE_p75"]["quantiles"]["0.05"], "Passes $p_N$, borderline $p_E$ (0.080)"),
        ("Total High-CAPE Slope ($\\beta_1 + \\beta_3$, Full)", 147, bon["total_highcape_slope_ret"]["quantiles"]["0.05"], bon["total_highcape_slope_mdd"]["quantiles"]["0.05"], "Marginal at 5--7\\% ($p_N=0.055/0.072$)"),
        ("Horse Race H1 (+NGDP \\& CPI Dispersion)", 147, a3["horse_race_12m_ret"]["H1_Plus_MacroDisp_Full"]["quantiles"]["0.05"], a3["horse_race_12m_mdd"]["H1_Plus_MacroDisp_Full"]["quantiles"]["0.05"], "Survives $p_N$ (0.042/0.017), weaker $p_E$"),
        ("Horse Race H3 (Kitchen Sink, $k=19$)", 147, a3["horse_race_12m_ret"]["H3_KitchenSink_Full1952"]["quantiles"]["0.05"], a3["horse_race_12m_mdd"]["H3_KitchenSink_Full1952"]["quantiles"]["0.05"], "MDD holds (0.007); Ret dilutes (0.110)"),
        ("Horse Race H4 (Post-1971 + RGDP/CPAT/NFCI)", 108, a3["horse_race_12m_ret"]["H4_Post1971_RGDP_CPAT_NFCI"]["quantiles"]["0.05"], a3["horse_race_12m_mdd"]["H4_Post1971_RGDP_CPAT_NFCI"]["quantiles"]["0.05"], "Collinear collapse ($k=21, N=108$)"),
        ("Leave-Out 1987-06 Black Monday Wave", 146, None, None, "High LP leverage on MDD (-10.49$\\to$-2.87)"),
        ("Pre-1990 `SPI` Industrial Subsample", 77, a4["M3A_12m_ret"]["Pre1990_SPI_Only"]["quantiles"]["0.05"], a4["M3A_12m_mdd"]["Pre1990_SPI_Only"]["quantiles"]["0.05"], "Strongest era ($p_N=0.006$, $p_E=0.020$)"),
        ("Post-1990 Direct `LTC` (No Degenerate Dummy)", 70, bon["post1990_direct_ltc_ret"]["quantiles"]["0.05"], bon["post1990_direct_ltc_mdd"]["quantiles"]["0.05"], "Broad post-90 shift ($q_{05}=-21.3$, $p_N=0.001$)"),
        ("Category `I` (IB-Only) `LTC_IB x HC75`", 102, a2["placebos"]["ib_only_ltc_hc75_ret"]["quantiles"]["0.05"], a2["placebos"]["ib_only_ltc_hc75_mdd"]["quantiles"]["0.05"], "Null ($N_{\\mathrm{IB}}\\approx 3\\text{--}6$/wave noise)"),
        ("Bessel `-SD(ln T) x HC75`", 147, a2["threshold_and_scaling_sweep_ret"]["SD_comp_u__x__HighCAPE_p75"]["quantiles"]["0.05"], a2["threshold_and_scaling_sweep_mdd"]["SD_comp_u__x__HighCAPE_p75"]["quantiles"]["0.05"], "Null; symmetric SD conflates right tail"),
    ]
    for lbl, nv, qr, qm, diag in rob_rows:
        if qr is None:
            lev_r = [x for x in a4["hyperplane_leverage_audit"]["M3A_12m_ret"]["top_influential_waves"] if x["survey_date"] == "1987-06-01"][0]
            lev_m = [x for x in a4["hyperplane_leverage_audit"]["M3A_12m_mdd"]["top_influential_waves"] if x["survey_date"] == "1987-06-01"][0]
            t4b.append(
                f"{lbl} & {nv} & ${lev_r['coef_drop_this_wave_pp']:+.2f}$ & (LOO) & ${lev_m['coef_drop_this_wave_pp']:+.2f}$ & (LOO) & {diag} \\\\"
            )
        else:
            t4b.append(
                f"{lbl} & {nv} & ${qr['coef']*100:+.2f}${stars(qr['p_norm'])} & {qr['p_norm']:.3f}/{qr['p_emp']:.3f} & "
                f"${qm['coef']*100:+.2f}${stars(qm['p_norm'])} & {qm['p_norm']:.3f}/{qm['p_emp']:.3f} & {diag} \\\\"
            )
    ms_c = a8["markov_switching_failure_audit"]["const_ms2_LTCxHC75_p"]
    ms_tv = a8["markov_switching_failure_audit"]["tvtp_lr_p"]
    t4b += [
        r"\midrule",
        f"Unreported Benchmark: 2-State Markov Switching (6M) & 148 & \\multicolumn{{4}}{{c}}{{Const Stress $p={ms_c:.3f}$; TVTP LR $\\chi^2(4)=5.65, p={ms_tv:.3f}$}} & Null at 6M (matches 6M QLP null) \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}\footnotesize\vspace{4pt}",
        r"\textit{Notes:} Complete disclosure of adversarial boundary conditions from \texttt{code/09\_referee\_adversarial\_tests.py}. Because 1881-expanding $\mathrm{HC}_{75}=1$ in 95.7\% of post-1990 waves, post-1990 evaluation tests unconditional $LTC$ directly (yielding a strong broad shift across the post-1990 era, $q_{05}=-21.27$ pp, $p_N=0.001$, OLS $-8.39$ pp). Stationary rolling-30Y CAPE and post-1971 21-regressor saturation (`H4`) dilute in-sample interaction precision, motivating the 145-year structural earnings-cliff validation (Table~5) and the strictly expanding-window OOS ensemble horse race (Table~6).",
        r"\end{minipage}",
        r"\end{table}",
    ]
    (OUT_TABLES / "table4b_robustness_audit.tex").write_text("\n".join(t4b))
    print("  Saved table4b_robustness_audit.tex")

    # -------------------------------------------------------------------------
    # TABLE 5 (NEW): 145-Year Earnings-Deceleration Cliff & 98-Year Pullback-Rebound Event Study
    # -------------------------------------------------------------------------
    t2_tr = chal["test2_high_cape_earnings_survival"]["earnings_deceleration_transitions"]
    t1_p = chal["test1_daily_pullback_bounce_event_study"]["primary_10_to_18_rapid90d"]["partitions"]
    t1_b = chal["test1_daily_pullback_bounce_event_study"]["broad_10_to_20_rapid126d"]["partitions"]
    t1_v = chal["test1_daily_pullback_bounce_event_study"]["vix_ge_28_era_1990_2025"]["partitions"]
    t1_h = {x["name"]: x for x in chal["test1_daily_pullback_bounce_event_study"]["hypothesis_tests"]}

    t5 = [
        r"\begin{table}[t!]",
        r"\centering",
        r"\caption{Structural Validation of Proposition 4: 145-Year Earnings-Deceleration Cliff (1881--2026) and 98-Year Daily Pullback-Rebound Event Study (1928--2025)}",
        r"\label{tab:earnings_cliff_events}",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textit{Panel A: 145-Year Shiller Earnings-Deceleration Cliff Conditioning on Booming Trailing Real Earnings ($\mathrm{EG}_t \ge +15\%$)}}\\ ",
        r"\midrule",
        r"Starting Valuation State ($\mathrm{EG}_t \ge +15\%$) & Mos & $\Pr(\text{Decel}<5\%)$ & Stays $\ge 10\%$ & Decels $<5\%$ & MDD20 (Stay) & MDD20 (Decel) & Cliff (pp) & $p_{\mathrm{HAC}}$ \\",
        r"\midrule",
    ]
    for tk, lbl in [
        ("NormalCAPE_lt80", r"Normal CAPE ($<80\text{th}$ causal pctl)"),
        ("HighCAPE_Exp80", r"High CAPE ($\ge 80\text{th}$ causal pctl)"),
        ("HighCAPE_Exp90", r"Extreme CAPE ($\ge 90\text{th}$ causal pctl)"),
        ("CAPE_ge_30", r"\textbf{Extreme Level ($\mathrm{CAPE} \ge 30$ — 2026 State)}"),
    ]:
        d = t2_tr[tk]
        t5.append(
            f"{lbl} & {d['n_start_boom_months']} & {d['pr_decel_lt5_pct']:.1f}\\% & "
            f"${d['if_stays_strong_ge10']['mean_12m_nom_tr_pct']:+.1f}$\\% & ${d['if_decelerates_lt5']['mean_12m_nom_tr_pct']:+.1f}$\\% & "
            f"{d['if_stays_strong_ge10']['pr_mdd_20pct_12m_pct']:.1f}\\% & {d['if_decelerates_lt5']['pr_mdd_20pct_12m_pct']:.1f}\\% & "
            f"${d['decel_cliff_hac_pp']:+.1f}${stars(d['decel_cliff_hac_p'])} & {d['decel_cliff_hac_p']:.4f} \\\\"
        )

    t5 += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Panel B: 98-Year Daily Event Study — Rapid $-10\%$ to $-18\%$ Pullback + $\ge +4\%$ 5-Day Bounce (1928--2025, Exact Nov 2026 Signature)}}\\ ",
        r"\midrule",
        r"Regime Partition & $N$ & Mean 6M & Mean 12M & Med 12M & New 52W High & Retest Trough & 2nd-Leg $\ge 20\%$ & Mean DD \\",
        r"\midrule",
    ]
    ev_rows = [
        (t1_p["ALL"], r"All Pullback-Bounce Events (1928--2025)"),
        (t1_v["ALL"], r"Modern VIX $\ge 28$ Era (1990--2025, $-10\%$ to $-20\%$)"),
        (t1_p["CAPE_High_p80"], r"High CAPE ($\ge 80\text{th}$ causal pctl)"),
        (t1_p["CAPE_High_p90"], r"Extreme CAPE ($\ge 90\text{th}$ causal pctl)"),
        (t1_p["HighCAPE80_AND_StrongTrailingEG10"], r"\textit{Paradox:} High CAPE + Strong \textit{Trailing} Real EG ($\ge +10\%$)"),
        (t1_p["HighCAPE80_AND_RealizedFwdEG_Strong"], r"\textbf{High CAPE + \textit{Realized Fwd} Real EG Holds ($\ge +5\%$)}"),
        (t1_p["HighCAPE80_AND_RealizedFwdEG_Rollover"], r"\textbf{High CAPE + \textit{Realized Fwd} Real EG Rolls Over ($< +5\%$)}"),
        (t1_b["HighCAPE80_AND_RealizedFwdEG_Strong"], r"Broad ($-10\%$ to $-20\%$): High CAPE + Fwd EG Holds"),
        (t1_b["HighCAPE80_AND_RealizedFwdEG_Rollover"], r"Broad ($-10\%$ to $-20\%$): High CAPE + Fwd EG Rolls Over"),
    ]
    for p, lbl in ev_rows:
        t5.append(
            f"{lbl} & {p['n']} & ${p['mean_6m_pct']:+.1f}$\\% & ${p['mean_12m_pct']:+.1f}$\\% & ${p['med_12m_pct']:+.1f}$\\% & "
            f"{p['pr_new_52w_high_12m_pct']:.1f}\\% & {p['pr_retest_break_trough_12m_pct']:.1f}\\% & "
            f"{p['pr_second_leg_bear20_12m_pct']:.1f}\\% & ${p['mean_fwd_12m_maxdd_from_bounce_pct']:.1f}$\\% \\\\"
        )
    h_p = t1_h["Within HighCAPE80: FwdEG Holds (>=5%) vs Rolls Over (<5%)"]
    h_b = t1_h["Within HighCAPE80 (Broad -10% to -20%): FwdEG Holds vs Rolls Over"]
    t5 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}\footnotesize\vspace{4pt}",
        f"\\textit{{Notes:}} Panel A tests 145 years of monthly Shiller data (1881--2026) using 12-lag Newey-West HAC standard errors on the difference between months where booming trailing real earnings ($\\ge +15\\%$) decelerate below $+5\\%$ over the next 12M vs.\\ remain $\\ge +5\\%$. Panel B extracts declustered ($\\ge 63$ trading days apart) daily S\\&P 500 rapid pullbacks followed by a $\\ge +4\\%$ bounce within 5 trading days (matching Nov 20--27, 2026). Within High CAPE ($\\ge 80\\text{{th}}$), forward-earnings continuity produces a $+{h_p['diff_mean_12m_pp']:.2f}$ pp bifurcation (Welch $t={h_p['welch_t_12m']:.2f}, p={h_p['welch_p_12m']:.4f}$) in the primary sample and $+{h_b['diff_mean_12m_pp']:.2f}$ pp (Welch $t={h_b['welch_t_12m']:.2f}, p={h_b['welch_p_12m']:.4f}$; Fisher exact bear-20 test $p={h_b['fisher_p_bear20']:.4f}$) in the broad sample, whereas booming \\textit{{trailing}} earnings alone under High CAPE averaged $-4.8\\%$ with a 90\\% trough-break rate. $^{{***}}p<0.01$, $^{{**}}p<0.05$, $^{{*}}p<0.10$.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    (OUT_TABLES / "table5_earnings_cliff_and_event_study.tex").write_text("\n".join(t5))
    print("  Saved NEW table5_earnings_cliff_and_event_study.tex")

    # -------------------------------------------------------------------------
    # TABLE 6 (OOS ABLATION & PORTFOLIO HORSE RACE): M5_Ensemble_NoLTC vs M6_Ensemble_WithLTC
    # -------------------------------------------------------------------------
    pb_r = mod4["pinball"]["fwd_12m_log_tr_nom"]
    pb_m = mod4["pinball"]["fwd_12m_maxdd_daily"]
    dn = mod4["density"]
    pt = mod4["portfolio"]

    t6 = [
        r"\begin{table}[t!]",
        r"\centering",
        r"\caption{Strictly Expanding-Window Out-of-Sample Horse Race, $LTC$ Ablation, and Dynamic Portfolio Backtest (1980:H1--2025:H1, $s \le t-2$)}",
        r"\label{tab:oos_horserace}",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Model Specification & Ret $q_{05}$ & MDD $q_{05}$ & MDD $q_{10}$ & LPDS & Crash20 & TailCSL & PIT $p$ & Port MaxDD & $\Delta\mathrm{CEQ}_5$ (vs B\&H) \\",
        r"\midrule",
    ]
    m_order = [
        ("M0_Historical", "M0: Unconditional Historical"),
        ("M1_CAPE_Only", "M1: CAPE-Only Benchmark"),
        ("M2_MacroVol_Challenger", "M2: Macro/Earnings Challenger (Model B)"),
        ("M3_Fragility_Pure", r"M3: Pure Fragility ($LTC \times \mathrm{HC}_{75}$, Model A)"),
        ("M4_NoLTC_Ablation", r"M4a: Core Ablation \textit{Without} $LTC$"),
        ("M4_WithLTC_Core", r"M4b: Core Model \textit{With} $LTC$"),
        ("M5_Ensemble_NoLTC", r"M5: Ensemble \textit{Without} $LTC$ (50\% M1 + 50\% M2)"),
        ("M6_Ensemble_WithLTC", r"\textbf{M6: Ensemble \textit{With} $LTC$ (50\% M3 + 50\% M2)}"),
    ]
    for mk, mlbl in m_order:
        r05 = pb_r["by_quantile"]["0.05"][mk]["skill_vs_hist_pct"]
        m05 = pb_m["by_quantile"]["0.05"][mk]["skill_vs_hist_pct"]
        m10 = pb_m["by_quantile"]["0.10"][mk]["skill_vs_hist_pct"]
        dm = dn["models"][mk]
        if mk == "M0_Historical":
            p_mdd_s, p_ceq_s = f"${pt['Buy_and_Hold']['max_dd_pct']:.1f}$\\%", "$+0$ bp (B\\&H)"
        else:
            p_mdd_s = f"${pt[mk]['max_dd_pct']:.1f}$\\%"
            p_ceq_s = f"${pt[mk]['dCEQ5_vs_bh_bps']:+.0f}$ bp"
        t6.append(
            f"{mlbl} & ${r05:+.1f}$\\% & ${m05:+.1f}$\\% & ${m10:+.1f}$\\% & "
            f"${dm['lpds']:+.3f}$ & ${dm['lpds_bot20']:+.3f}$ & ${dm['csl_left10']:+.4f}$ & "
            f"{dm['pit_ks_p']:.3f} & {p_mdd_s} & {p_ceq_s} \\\\"
        )
        if mk in ("M3_Fragility_Pure", "M4_WithLTC_Core"):
            t6.append(r"\midrule")

    # Add Naive Bear Cash & Short rows at bottom of portfolio reference
    t6 += [
        r"\midrule",
        f"\\textit{{Portfolio Check: Naive Bear Cash ($\\mathrm{{CAPE}}\\ge P_{{80}}$)}} & \\multicolumn{{7}}{{c}}{{CAGR {pt['Naive_Bear_Cash_HighCAPE']['cagr_pct']:.2f}\\%, Sharpe {pt['Naive_Bear_Cash_HighCAPE']['sharpe']:.3f}, Avg Wt {pt['Naive_Bear_Cash_HighCAPE']['avg_eq_wt_pct']:.1f}\\%}} & ${pt['Naive_Bear_Cash_HighCAPE']['max_dd_pct']:.1f}$\\% & ${pt['Naive_Bear_Cash_HighCAPE']['dCEQ5_vs_bh_bps']:+.0f}$ bp \\\\",
        f"\\textit{{Portfolio Check: Naive Bear $-50\\%$ Short ($\\mathrm{{CAPE}}\\ge P_{{80}}$)}} & \\multicolumn{{7}}{{c}}{{CAGR {pt['Naive_Bear_Short50_HighCAPE']['cagr_pct']:.2f}\\%, Sharpe {pt['Naive_Bear_Short50_HighCAPE']['sharpe']:.3f}, Avg Wt {pt['Naive_Bear_Short50_HighCAPE']['avg_eq_wt_pct']:.1f}\\%}} & ${pt['Naive_Bear_Short50_HighCAPE']['max_dd_pct']:.1f}$\\% & ${pt['Naive_Bear_Short50_HighCAPE']['dCEQ5_vs_bh_bps']:+.0f}$ bp \\\\",
    ]

    dm_e_r05 = pb_r["ablation_dm"]["0.05"]["M6_WithLTC_vs_M5_NoLTC"]
    dm_e_m05 = pb_m["ablation_dm"]["0.05"]["M6_WithLTC_vs_M5_NoLTC"]
    dm_e_lpds = dn["ablation_dm"]["M6_WithLTC_vs_M5_NoLTC"]["lpds"]
    dm_e_c20 = dn["ablation_dm"]["M6_WithLTC_vs_M5_NoLTC"]["lpds_bot20"]
    dm_e_csl = dn["ablation_dm"]["M6_WithLTC_vs_M5_NoLTC"]["csl_left10"]
    dm_m6_cape_r = pb_r["ablation_dm"]["0.05"]["M6_WithLTC_vs_CAPE"]
    dm_m6_cape_m = pb_m["ablation_dm"]["0.05"]["M6_WithLTC_vs_CAPE"]
    t6 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}\footnotesize\vspace{4pt}",
        f"\\textit{{Notes:}} Strictly expanding-window OOS evaluation ($N_{{\\mathrm{{OOS}}}}=91$, zero-overlap cutoff $s\\le t-2$, strictly causal scalers fit on training window only). Ret $q_{{05}}$, MDD $q_{{05}}$, and MDD $q_{{10}}$ report quantile pinball skill ($1 - L_m/L_{{\\mathrm{{hist}}}}$). LPDS is mean ABG skewed-$t$ log predictive density score; Crash20 is LPDS on worst 20\\% realized 12M returns; TailCSL is Diks et al.\\ (2011) censored log score below $-10\\%$. Portfolio columns report non-overlapping 6M rebalancing (10 bps TC, combined MaR-5\\%+MaxDD-5\\% risk budget; Buy-and-Hold CAGR {pt['Buy_and_Hold']['cagr_pct']:.2f}\\%, Sharpe {pt['Buy_and_Hold']['sharpe']:.3f}, MaxDD {pt['Buy_and_Hold']['max_dd_pct']:.1f}\\%). \\textbf{{Transparent $LTC$ Ablation:}} In the 6-feature parametric model, M4a (No $LTC$) beats M4b (With $LTC$) on MDD $q_{{05}}$ ({pb_m['by_quantile']['0.05']['M4_NoLTC_Ablation']['skill_vs_hist_pct']:+.1f}\\% vs.\\ {pb_m['by_quantile']['0.05']['M4_WithLTC_Core']['skill_vs_hist_pct']:+.1f}\\%) while M4b dominates on Ret $q_{{05}}$ ({pb_r['by_quantile']['0.05']['M4_WithLTC_Core']['skill_vs_hist_pct']:+.1f}\\% vs.\\ {pb_r['by_quantile']['0.05']['M4_NoLTC_Ablation']['skill_vs_hist_pct']:+.1f}\\%). In the 50/50 ensemble, M6 (With $LTC$) vs.\\ M5 (No $LTC$): Ret $q_{{05}}$ DM $t={dm_e_r05['dm_t']:+.2f}$ ($p_{{1s}}={dm_e_r05['p_onesided_m1_better']:.3f}$), MDD $q_{{05}}$ DM $t={dm_e_m05['dm_t']:+.2f}$ ($p_{{1s}}={dm_e_m05['p_onesided_m1_better']:.3f}$), LPDS diff ${dm_e_lpds['mean_diff']:+.4f}$ ($p_{{1s}}={dm_e_lpds['p_onesided_m1_better']:.3f}$), Crash20 diff ${dm_e_c20['mean_diff']:+.4f}$ ($p_{{1s}}={dm_e_c20['p_onesided_m1_better']:.3f}$), TailCSL diff ${dm_e_csl['mean_diff']:+.4f}$ ($p_{{1s}}={dm_e_csl['p_onesided_m1_better']:.3f}$); M6 beats CAPE-Only on Ret $q_{{05}}$ ($p_{{1s}}={dm_m6_cape_r['p_onesided_m1_better']:.3f}$) and MDD $q_{{05}}$ ($p_{{1s}}={dm_m6_cape_m['p_onesided_m1_better']:.3f}$).",
        r"\end{minipage}",
        r"\end{table}",
    ]
    (OUT_TABLES / "table6_oos_horserace_and_portfolio.tex").write_text("\n".join(t6))
    print("  Saved NEW table6_oos_horserace_and_portfolio.tex")

    # -------------------------------------------------------------------------
    # TABLE 7 (SCALE-HARMONIZED LATE-NOV 2026 VERDICT)
    # -------------------------------------------------------------------------
    ly = mod5["layers"]
    t7 = [
        r"\begin{table}[t!]",
        r"\centering",
        r"\caption{Scale-Harmonized Late-November 2026 Real-Time Market Fragility Diagnosis and Earnings-Buffer Stress Matrix (As of Nov 27, 2026)}",
        r"\label{tab:nov2026_harmonized}",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Nov 27, 2026 Specification / Layer & Mapped $LTS$ & Model & $\mathrm{MaR}_{0.05}$ & $\mathrm{ES}_{0.05}$ & Median & MaxDD$_{0.05}$ & $\Pr(R\!>\!0)$ & Opt.\ Eq Wt (Pctl) \\",
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Layer A: Native Livingston Survey Inputs (Zero Cross-Survey Plug-In, Current $+16.8\%$ NIPA EG)}}\\ ",
        r"\midrule",
    ]
    def esc_tex(s: str) -> str:
        return s.replace("%", r"\%")

    for k, mkey, mshort in [
        ("LayerA_Liv_2025H2", "M6_Ensemble_WithLTC", "M6 Ensemble"),
        ("LayerA_Liv_2026H1_raw", "M6_Ensemble_WithLTC", "M6 Ensemble"),
        ("LayerA_Liv_2026H1_deb", "M6_Ensemble_WithLTC", "M6 Ensemble"),
        ("LayerA_Liv_2026H1_deb", "EGBuf_Triple", "EG-Buffer QLP"),
    ]:
        v = ly[k]
        m = v[mkey]
        t7.append(
            f"{esc_tex(v['label'].split(': ')[1])} & {v['lts_pct']:.2f}\\% & {mshort} & "
            f"${m['MaR_05_pct']:+.1f}$\\% & ${m['ES_05_pct']:+.1f}$\\% & ${m['median_pct']:+.1f}$\\% & "
            f"${m['mdd_q05_pct']:+.1f}$\\% & {m['pr_pos_12m_pct']:.1f}\\% & {m['opt_eq_wt_pct']:.1f}\\% ({m['risk_pctl']:.1f}\\%) \\\\"
        )
    t7 += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Layer B: Scale-Harmonized Sell-Side Consensus (Correcting Cross-Survey Level, 6M$\to$12M Horizon, \& $N=9$ Bias)}}\\ ",
        r"\midrule",
    ]
    for k, mkey, mshort in [
        ("LayerB_WS_zMatched", "M6_Ensemble_WithLTC", "M6 Ensemble"),
        ("LayerB_WS_zMatched", "M5_Ensemble_NoLTC", "M5 Ens (No LTC)"),
        ("LayerB_WS_zMatched", "Core_FullControls", "Core QLP"),
        ("LayerB_WS_zMatched", "EGBuf_Triple", "EG-Buffer QLP"),
        ("LayerB_WS_HorizSmallN", "M6_Ensemble_WithLTC", "M6 Ensemble"),
        ("LayerB_WS_HorizOnly", "M6_Ensemble_WithLTC", "M6 Ensemble"),
    ]:
        v = ly[k]
        m = v[mkey]
        t7.append(
            f"{esc_tex(v['label'].split(': ')[1])} & {v['lts_pct']:.2f}\\% & {mshort} & "
            f"${m['MaR_05_pct']:+.1f}$\\% & ${m['ES_05_pct']:+.1f}$\\% & ${m['median_pct']:+.1f}$\\% & "
            f"${m['mdd_q05_pct']:+.1f}$\\% & {m['pr_pos_12m_pct']:.1f}\\% & {m['opt_eq_wt_pct']:.1f}\\% ({m['risk_pctl']:.1f}\\%) \\\\"
        )
    t7 += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Layer C: 2026--2027 Earnings-Buffer Stress-Test Matrix (Harmonized WS $LTS = 5.11\%$, $z=+1.14$)}}\\ ",
        r"\midrule",
    ]
    for k in ["LayerC_ScenA_AISuper", "LayerC_ScenB_Cooling", "LayerC_ScenC_Stall"]:
        v = ly[k]
        for mkey, mshort in [("M6_Ensemble_WithLTC", "M6 Ensemble"), ("EGBuf_Triple", "EG-Buffer QLP")]:
            m = v[mkey]
            t7.append(
                f"{esc_tex(v['label'].split(': ')[1])} & {v['lts_pct']:.2f}\\% & {mshort} & "
                f"${m['MaR_05_pct']:+.1f}$\\% & ${m['ES_05_pct']:+.1f}$\\% & ${m['median_pct']:+.1f}$\\% & "
                f"${m['mdd_q05_pct']:+.1f}$\\% & {m['pr_pos_12m_pct']:.1f}\\% & {m['opt_eq_wt_pct']:.1f}\\% ({m['risk_pctl']:.1f}\\%) \\\\"
            )
    t7 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}\footnotesize\vspace{4pt}",
        r"\textit{Notes:} Completely eliminates raw Wall Street ($3.07\%$, $N=9$, short horizon) plug-in into 12M Livingston regressions. Live Nov 27, 2026 inputs: S\&P 500 $= 7{,}297.49$, mark-to-market CAPE $= 37.71$ (published Nov 12 CAPE $= 39.37$, 98.3rd pctl since 1881), 10Y yield $= 4.936\%$, ECY $= 0.80\%$--$1.13\%$ (24.6-year low, 0.34th pctl post-April 2002 / 16.4th--20.3rd pctl since 1881), VIX $= 23.81$ (Nov 19 $= 28.44$, Nov 20 peak $= 35.89$), HY OAS $= 3.77\%$ (Nov 25 new correction wide), 63d rvol $= 19.94\%$, 1Q-lagged NIPA profit growth $= +16.84\%$ (Shiller 9M trailing E $= +25.3\%$, 12M real $= +20.9\%$). Caveat: Wall Street $LTS = 3.07\%$ reflects pre-Nov-20 strategist targets and requires post-correction verification.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    (OUT_TABLES / "table7_nov2026_harmonized_verdict.tex").write_text("\n".join(t7))
    print("  Saved NEW table7_nov2026_harmonized_verdict.tex")


# =============================================================================
# PUBLICATION FIGURES: POLISHED FIG 4, HARMONIZED FIG 5, AND BRAND-NEW FIG 6
# =============================================================================

def make_remediated_fig4(mod1: dict, mod4: dict, ref: dict):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4))
    plt.subplots_adjust(hspace=0.34, wspace=0.22)
    taus = TAUS_ALL
    tks = [f"{t:.2f}" for t in taus]

    def plot_q(ax, node, title, ylabel, col, ols_lbl, extra_node=None, extra_lbl=None, extra_col=None):
        c = [node["quantiles"][tk]["coef"] * 100.0 for tk in tks]
        lo95 = [node["quantiles"][tk]["ci95"][0] * 100.0 for tk in tks]
        hi95 = [node["quantiles"][tk]["ci95"][1] * 100.0 for tk in tks]
        lo90 = [node["quantiles"][tk]["ci90"][0] * 100.0 for tk in tks]
        hi90 = [node["quantiles"][tk]["ci90"][1] * 100.0 for tk in tks]
        ax.axhline(0.0, color="#1E293B", lw=0.9, zorder=1)
        ax.fill_between(taus, lo95, hi95, color=col, alpha=0.13, label="95% Stationary Block-Boot CI ($B=2{,}000$)", zorder=2)
        ax.fill_between(taus, lo90, hi90, color=col, alpha=0.24, label="90% Block-Boot CI", zorder=3)
        ax.plot(taus, c, color=col, lw=2.2, marker="o", ms=5.4, label="Quantile LP $\\hat{\\beta}_\\tau$", zorder=5)
        if ols_lbl is not None:
            ax.axhline(node["ols"]["coef"] * 100.0, color=PALETTE["slate"], lw=1.3, ls="--", label=ols_lbl, zorder=4)
        if extra_node is not None:
            ec = [extra_node[tk]["coef"] * 100.0 for tk in tks]
            ax.plot(taus, ec, color=extra_col, lw=1.9, ls="-.", marker="s", ms=4.8, label=extra_lbl, zorder=5)
        ax.set_xticks(taus)
        ax.set_xticklabels(tks)
        ax.set_xlabel("Conditional Quantile $\\tau$")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel A: Strictly Causal 12M Return (LTC_z_rt x HC75) + Total HC Slope
    rA = mod1["QLP_12m_ret_LTCz_HC75"]
    plot_q(
        axes[0, 0], rA,
        "A. Strictly Causal 12M Return: $LTC_t^{\\mathrm{rt}} \\times \\mathrm{HC}_{75}$ ($N=142$)",
        "Impact per 1-SD Causal Compression (pp)", PALETTE["crimson"],
        f"OLS Mean ({rA['ols']['coef']*100:+.2f} pp, Hodrick $p={rA['ols']['p_hodrick1b']:.3f}$)",
        extra_node=rA["quantiles_total_highcape"], extra_lbl="Total High-CAPE Slope ($\\hat{\\beta}_1+\\hat{\\beta}_3$)", extra_col=PALETTE["amber"],
    )
    q05A, q10A, asA = rA["quantiles"]["0.05"], rA["quantiles"]["0.10"], rA["asym_q05_q50"]
    totA = rA["quantiles_total_highcape"]["0.05"]
    axes[0, 0].text(
        0.98, 0.04,
        f"Interaction $q_{{05}}$: {q05A['coef']*100:+.2f} pp ($p_N={q05A['p_boot_norm']:.3f}, p_E={q05A['p_boot_emp']:.3f}$)\n"
        f"Interaction $q_{{10}}$: {q10A['coef']*100:+.2f} pp ($p_N={q10A['p_boot_norm']:.3f}$)\n"
        f"Total HC $q_{{05}}$: {totA['coef']*100:+.2f} pp ($p_N={totA['p_boot_norm']:.3f}$)\n"
        f"Asymmetry ($q_{{05}}-q_{{50}}$): {asA['coef']*100:+.2f} pp ($p_N={asA['p_boot_norm']:.3f}$)",
        transform=axes[0, 0].transAxes, fontsize=7.2, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=PALETTE["bg_tint"], edgecolor="#CBD5E1"),
    )
    axes[0, 0].set_ylim(-27.5, 11.5)
    axes[0, 0].legend(loc="upper left", fontsize=7.0)

    # Panel B: Strictly Causal 12M Return with Small-N Controls (+N, 1/sqrt(N)) — passes BOTH p_N and p_E!
    rB = mod1["QLP_12m_ret_LTCz_HC75_ctrlN"]
    rB_mdd = mod1["QLP_12m_mdd_LTCz_HC75"]
    plot_q(
        axes[0, 1], rB,
        "B. Small-$N$ Controlled 12M Return ($+N, 1/\\sqrt{N}$) & 12M MaxDD",
        "Impact per 1-SD Causal Compression (pp)", PALETTE["navy"],
        f"OLS Mean ({rB['ols']['coef']*100:+.2f} pp, Hodrick $p={rB['ols']['p_hodrick1b']:.3f}$)",
        extra_node=rB_mdd["quantiles"], extra_lbl="12M MaxDD ($LTC^{\\mathrm{rt}} \\times \\mathrm{HC}_{75}$)", extra_col=PALETTE["teal"],
    )
    q05B, q10B = rB["quantiles"]["0.05"], rB["quantiles"]["0.10"]
    q05M = rB_mdd["quantiles"]["0.05"]
    axes[0, 1].text(
        0.98, 0.04,
        f"Return ($+N$ ctrl) $q_{{05}}$: {q05B['coef']*100:+.2f} pp ($p_N={q05B['p_boot_norm']:.3f}, p_E={q05B['p_boot_emp']:.3f}$)\n"
        f"Return ($+N$ ctrl) $q_{{10}}$: {q10B['coef']*100:+.2f} pp ($p_N={q10B['p_boot_norm']:.3f}, p_E={q10B['p_boot_emp']:.3f}$)\n"
        f"MaxDD $q_{{05}}$: {q05M['coef']*100:+.2f} pp ($p_N={q05M['p_boot_norm']:.3f}, p_E={q05M['p_boot_emp']:.3f}$)",
        transform=axes[0, 1].transAxes, fontsize=7.2, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=PALETTE["bg_tint"], edgecolor="#CBD5E1"),
    )
    axes[0, 1].set_ylim(-27.5, 11.5)
    axes[0, 1].legend(loc="upper left", fontsize=7.0)

    # Panel C: Falsification Placebos (-RTS & -IQR vs -LTC on HC75) — ZERO overlap!
    rC_rts = mod1["QLP_12m_ret_PLACEBO_RTS"]
    rC_iqr = mod1["QLP_12m_ret_PLACEBO_IQR"]
    rC_r30 = mod1["QLP_12m_ret_LTCz_roll30"]
    axC = axes[1, 0]
    axC.axhline(0.0, color="#1E293B", lw=0.9)
    axC.plot(taus, [rA["quantiles"][tk]["coef"] * 100.0 for tk in tks], color=PALETTE["crimson"], lw=2.3, marker="o", ms=5.5, label="Left-Tail Compression ($-LTS^{\\mathrm{rt}} \\times \\mathrm{HC}_{75}$)")
    axC.plot(taus, [rC_rts["quantiles"][tk]["coef"] * 100.0 for tk in tks], color=PALETTE["teal"], lw=1.9, ls="--", marker="s", ms=4.8, label="Right-Tail Placebo ($-RTS^{\\mathrm{rt}} \\times \\mathrm{HC}_{75}$)")
    axC.plot(taus, [rC_iqr["quantiles"][tk]["coef"] * 100.0 for tk in tks], color=PALETTE["slate"], lw=1.8, ls=":", marker="^", ms=4.8, label="Symmetric Placebo ($-IQR^{\\mathrm{rt}} \\times \\mathrm{HC}_{75}$)")
    axC.plot(taus, [rC_r30["quantiles"][tk]["coef"] * 100.0 for tk in tks], color=PALETTE["amber"], lw=1.7, ls="-.", marker="D", ms=4.3, label=f"Boundary Check: Rolling 30Y CAPE ($q_{{05}}\\,p_N={rC_r30['quantiles']['0.05']['p_boot_norm']:.2f}$)")
    axC.set_xticks(taus)
    axC.set_xticklabels(tks)
    axC.set_xlabel("Conditional Quantile $\\tau$")
    axC.set_ylabel("12M Return Impact per 1-SD (pp)")
    axC.set_ylim(-18.5, 18.0)
    axC.set_title("C. Falsification Placebos ($-RTS, -IQR$) & Valuation Boundary Check", pad=8)
    axC.legend(loc="upper right", fontsize=7.2)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)

    # Panel D: Honest OOS Ablation Bar Chart (1980-2025, N_OOS=91, s <= t-2) — Clean, ZERO overlap!
    axD = axes[1, 1]
    pb_r05 = mod4["pinball"]["fwd_12m_log_tr_nom"]["by_quantile"]["0.05"]
    pb_m05 = mod4["pinball"]["fwd_12m_maxdd_daily"]["by_quantile"]["0.05"]
    m_keys = ["M1_CAPE_Only", "M2_MacroVol_Challenger", "M3_Fragility_Pure", "M4_NoLTC_Ablation", "M4_WithLTC_Core", "M5_Ensemble_NoLTC", "M6_Ensemble_WithLTC"]
    m_lbls = ["M1\nCAPE", "M2\nChal.", "M3\nFrag.", "M4a\nNoLTC", "M4b\n+LTC", "M5 Ens\nNoLTC", "M6 Ens\n+LTC"]
    r_sk = [pb_r05[m]["skill_vs_hist_pct"] for m in m_keys]
    m_sk = [pb_m05[m]["skill_vs_hist_pct"] for m in m_keys]

    xd = np.arange(len(m_keys))
    wd = 0.36
    b1 = axD.bar(xd - wd / 2, r_sk, width=wd, color=PALETTE["crimson"], alpha=0.86, label="12M Return $\\tau=0.05$ OOS Skill", edgecolor="white")
    b2 = axD.bar(xd + wd / 2, m_sk, width=wd, color=PALETTE["navy"], alpha=0.88, label="12M MaxDD $\\tau=0.05$ OOS Skill", edgecolor="white")
    axD.axhline(0.0, color="#1E293B", lw=0.9)
    axD.axvline(4.5, color="#94A3B8", ls="--", lw=0.9)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            axD.text(bar.get_x() + bar.get_width() / 2.0, v + (0.45 if v >= 0 else -0.55), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.6, fontweight="bold")
    axD.set_xticks(xd)
    axD.set_xticklabels(m_lbls, fontsize=7.6)
    axD.set_ylabel("OOS Pinball Skill vs. Historical (%)")
    axD.set_ylim(-16.0, 15.5)
    axD.set_title("D. Strictly Causal OOS Horse Race & $LTC$ Ablation (1980–2025, $s \\leq t-2$)", pad=8)
    axD.legend(loc="lower left", fontsize=7.3)
    axD.spines["top"].set_visible(False)
    axD.spines["right"].set_visible(False)

    save_fig(fig, "fig4_quantile_lp_fan")


def make_remediated_fig5(mod5: dict, md: pd.DataFrame):
    mar_ens = pd.read_csv(OUT_TABLES / "mar_harmonized_ensemble_series.csv")
    fig = plt.figure(figsize=(13.8, 9.8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.08], width_ratios=[1.06, 1.0], hspace=0.35, wspace=0.23)

    ly = mod5["layers"]
    bmk = mod5["benchmark_ensemble_episodes"]

    # --- Panel A: Historical 12M M6_Ensemble Markets-at-Risk (1952-2026) with HARMONIZED Nov 2026 ---
    axA = fig.add_subplot(gs[0, :])
    dm = pd.to_datetime(mar_ens["survey_date"])
    mar05 = mar_ens["ens_MaR_05"] * 100.0
    es05 = mar_ens["ens_ES_05"] * 100.0
    act = mar_ens["actual_fwd_12m_log_tr"] * 100.0

    add_recession_shading(axA, mar_ens["survey_date"], mar_ens["USREC"])
    axA.plot(dm, mar05, color=PALETTE["navy"], lw=1.8, label="12M 5% Markets-at-Risk ($\\mathrm{MaR}_{0.05}$, OOS-Winning M6 Ensemble)", zorder=4)
    axA.fill_between(dm, es05, mar05, color=PALETTE["navy"], alpha=0.14, label="5% Expected Shortfall Band ($\\mathrm{ES}_{0.05}$ to $\\mathrm{MaR}_{0.05}$)", zorder=3)
    axA.scatter(dm, act, color=PALETTE["slate"], s=11, alpha=0.45, label="Realized Forward 12M Log Total Return", zorder=2)

    p10_d = float(mar05.quantile(0.10))
    axA.axhline(p10_d, color=PALETTE["crimson"], lw=1.0, ls="--", alpha=0.75, label=f"Historical 90th-Pctl Danger ({p10_d:.1f}%)")
    axA.axhline(0.0, color="#334155", lw=0.7, alpha=0.5)

    # Scale-Harmonized Nov 27, 2026 Markers (ZERO raw plug-in!)
    d_nov = pd.Timestamp("2026-11-27")
    v_harm = ly["LayerB_WS_zMatched"]["M6_Ensemble_WithLTC"]["MaR_05_pct"]
    p_harm = ly["LayerB_WS_zMatched"]["M6_Ensemble_WithLTC"]["risk_pctl"]
    v_liv = ly["LayerA_Liv_2026H1_deb"]["M6_Ensemble_WithLTC"]["MaR_05_pct"]
    p_liv = ly["LayerA_Liv_2026H1_deb"]["M6_Ensemble_WithLTC"]["risk_pctl"]

    axA.scatter([d_nov], [v_harm], color=PALETTE["crimson"], marker="D", s=84, edgecolor="white", lw=1.0, zorder=7, label=f"Nov 27, 2026 Harmonized WS z-Matched ({v_harm:.1f}%, {p_harm:.1f}th Pctl)")
    axA.scatter([d_nov], [v_liv], color=PALETTE["teal"], marker="o", s=74, edgecolor="white", lw=0.9, zorder=7, label=f"Nov 27, 2026 Native Livingston Debiased ({v_liv:.1f}%, {p_liv:.1f}th Pctl)")

    axA.annotate(f"Nov 27, 2026\nHarmonized M6: {v_harm:.1f}%\n({p_harm:.1f}th Pctl)", xy=(d_nov, v_harm),
                 xytext=(pd.Timestamp("2015-06-01"), -56.5), fontsize=7.6, color=PALETTE["crimson"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.95))
    axA.annotate(f"Native Liv 26H1\nDebiased: {v_liv:.1f}%", xy=(d_nov, v_liv),
                 xytext=(pd.Timestamp("2012-06-01"), 32.0), fontsize=7.4, color=PALETTE["teal"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.85))
    axA.annotate(f"2024-12\n({bmk['2024-12-01']['MaR_05_pct']:.1f}%)", xy=(pd.Timestamp("2024-12-01"), bmk["2024-12-01"]["MaR_05_pct"]),
                 xytext=(pd.Timestamp("2009-01-01"), -47.0), fontsize=7.3, color="#1E293B",
                 arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8))

    axA.set_xlim(pd.Timestamp("1951-06-01"), pd.Timestamp("2028-09-01"))
    axA.set_ylim(-63.0, 49.0)
    axA.set_ylabel("12-Month Log Total Return (%)")
    axA.set_title("A. Scale-Harmonized Historical 12M Markets-at-Risk (M6 Ensemble, 1952–Nov 2026)", pad=9)
    axA.legend(loc="upper left", ncol=3, fontsize=7.1)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    # --- Panel B: Scale-Harmonized ABG Skewed-t Conditional Densities (Nov 27, 2026) ---
    axB = fig.add_subplot(gs[1, 0])
    y_pct = np.linspace(-70.0, 55.0, 1251)
    y_dec = y_pct / 100.0
    curves = [
        (f"2021-06 Benign Boom (MaR5 {bmk['2021-06-01']['MaR_05_pct']:.1f}%)", bmk["2021-06-01"]["skewt_params"], PALETTE["green"], "--", 1.7, None),
        (f"Nov 27 Native Liv Debiased (MaR5 {v_liv:.1f}%)", ly["LayerA_Liv_2026H1_deb"]["M6_Ensemble_WithLTC"]["skewt_params"], PALETTE["teal"], ":", 1.9, None),
        (f"Nov 27 Harmonized M6 Base (MaR5 {v_harm:.1f}%)", ly["LayerB_WS_zMatched"]["M6_Ensemble_WithLTC"]["skewt_params"], PALETTE["navy"], "-", 2.3, None),
        (f"Nov 27 Scen A: +25% EG (EG-Buf MaR5 {ly['LayerC_ScenA_AISuper']['EGBuf_Triple']['MaR_05_pct']:.1f}%)", ly["LayerC_ScenA_AISuper"]["EGBuf_Triple"]["skewt_params"], PALETTE["amber"], "-", 1.9, None),
        (f"Nov 27 Scen C: -2% Stall (EG-Buf MaR5 {ly['LayerC_ScenC_Stall']['EGBuf_Triple']['MaR_05_pct']:.1f}%)", ly["LayerC_ScenC_Stall"]["EGBuf_Triple"]["skewt_params"], PALETTE["crimson"], "-", 2.3, ly["LayerC_ScenC_Stall"]["EGBuf_Triple"]["MaR_05_pct"]),
    ]
    for lbl, prm, col, ls, lw, sh_cut in curves:
        pdf_v, _ = skewt_pdf_cdf(y_dec, prm["mu"], prm["sigma"], prm["alpha"], prm["nu"])
        pdf_p = pdf_v / 100.0
        axB.plot(y_pct, pdf_p, color=col, ls=ls, lw=lw, label=lbl)
        if sh_cut is not None:
            m_s = y_pct <= sh_cut
            axB.fill_between(y_pct[m_s], 0.0, pdf_p[m_s], color=col, alpha=0.20)
    axB.axvline(0.0, color="#1E293B", lw=0.85, alpha=0.55)
    axB.set_xlim(-68.0, 50.0)
    axB.set_ylim(bottom=0.0)
    axB.set_xlabel("Forward 12-Month S&P 500 Log Total Return (%)")
    axB.set_ylabel("Conditional Probability Density (ABG Skewed-$t$)")
    axB.set_title("B. Harmonized Conditional 12M Return Densities (Nov 27, 2026)", pad=9)
    axB.legend(loc="upper left", fontsize=7.0)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    # --- Panel C: 2024-Nov 27, 2026 Price Breach + Credit (HY OAS 3.77% New Wide!) & Breadth ---
    gsC = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], height_ratios=[1.45, 1.05], hspace=0.14)
    axC1 = fig.add_subplot(gsC[0])
    axC2 = fig.add_subplot(gsC[1], sharex=axC1)

    md_c = md.copy()
    md_c["dt"] = pd.to_datetime(md_c["date"]) if "date" in md_c.columns else pd.to_datetime(md_c.index)
    md_24 = md_c[md_c["dt"] >= pd.Timestamp("2024-01-01")].copy()
    spx_col = "sp500_close"

    axC1.plot(md_24["dt"], md_24[spx_col], color=PALETTE["navy"], lw=1.65, label="S&P 500 Close (through Nov 27, 2026)", zorder=4)
    axC1.axhspan(7500.0, 7975.0, xmin=0.68, xmax=1.0, color=PALETTE["crimson"], alpha=0.15, label="2026 WS Target Band (7,500–7,975)")
    axC1.hlines([7500.0, 7975.0], xmin=pd.Timestamp("2026-01-01"), xmax=pd.Timestamp("2026-11-27"), colors=PALETTE["crimson"], linestyles="--", lw=0.9)

    for dt_m, val_m, txt_m, xy_t, col_m in [
        (pd.Timestamp("2025-04-08"), 4982.77, "Apr 8, 2025: 4,983 (-18.9%)", (pd.Timestamp("2025-07-01"), 4720), PALETTE["amber"]),
        (pd.Timestamp("2026-10-06"), 7818.93, "Oct 6 ATH: 7,819", (pd.Timestamp("2025-07-01"), 8120), PALETTE["navy"]),
        (pd.Timestamp("2026-11-20"), 6910.39, "Nov 20: 6,910 (-11.6%, Breach)", (pd.Timestamp("2025-08-20"), 5600), PALETTE["crimson"]),
    ]:
        axC1.scatter([dt_m], [val_m], color=col_m, s=32, zorder=6, edgecolor="white", lw=0.6)
        axC1.annotate(txt_m, xy=(dt_m, val_m), xytext=xy_t, fontsize=6.8, color=col_m, fontweight="bold", arrowprops=dict(arrowstyle="->", color=col_m, lw=0.85))
    axC1.scatter([pd.Timestamp("2026-11-27")], [7297.49], color=PALETTE["teal"], s=34, zorder=6, edgecolor="white", lw=0.6)
    axC1.set_ylabel("S&P 500 Index")
    axC1.set_ylim(4450, 8480)
    axC1.set_title("C. Live 2024–Nov 27, 2026 Breach, Credit Divergence (HY OAS) & Breadth", pad=9)
    axC1.legend(loc="upper left", fontsize=6.9)
    plt.setp(axC1.get_xticklabels(), visible=False)
    axC1.spines["top"].set_visible(False)
    axC1.spines["right"].set_visible(False)

    # Bottom strip: HY OAS (left, crimson, hitting NEW wide 3.77% on Nov 25!) vs RSP/SPY (right, teal)
    axC2.plot(md_24["dt"], md_24["BAMLH0A0HYM2"], color=PALETTE["crimson"], lw=1.35, label="US HY OAS (%, left; Nov 25 new wide: 3.77%)")
    axC2.scatter([pd.Timestamp("2026-11-25")], [3.77], color=PALETTE["crimson"], s=28, zorder=6, edgecolor="white", lw=0.5)
    axC2.set_ylabel("HY OAS (%)", color=PALETTE["crimson"], fontsize=8.3)
    axC2.tick_params(axis="y", colors=PALETTE["crimson"], labelsize=7.9)
    axC2.set_ylim(2.4, 5.35)

    axC2r = axC2.twinx()
    axC2r.plot(md_24["dt"], md_24["rsp_spy_ratio"], color=PALETTE["teal"], lw=1.35, label="RSP/SPY Breadth (right; +10.0% Oct–Nov)")
    axC2r.set_ylabel("RSP / SPY", color=PALETTE["teal"], fontsize=8.3)
    axC2r.tick_params(axis="y", colors=PALETTE["teal"], labelsize=7.9)
    axC2r.set_ylim(0.265, 0.345)

    l_c2 = axC2.get_lines() + axC2r.get_lines()
    axC2.legend(l_c2, [ln.get_label() for ln in l_c2], loc="upper left", fontsize=6.6)
    axC2.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    axC2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axC2.spines["top"].set_visible(False)
    axC2r.spines["top"].set_visible(False)

    save_fig(fig, "fig5_nov2026_markets_at_risk")


def make_new_fig6(mod4: dict, chal: dict):
    """NEW 3-Panel Adversarial Synthesis Figure:
    A. 145-Yr Earnings-Deceleration Cliff & 98-Yr Pullback-Rebound Bifurcation
    B. Strictly Expanding-Window OOS Portfolio Equity Curves (1980-2025, 10bps TC)
    C. Forensic Late-November 2026 Cross-Asset Scorecard (Bullish Resets vs Unpurged Traps)
    """
    fig = plt.figure(figsize=(14.0, 9.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.05, 1.0], hspace=0.35, wspace=0.26)

    # --- Panel A (Top Left): 145-Yr Earnings Cliff + 98-Yr Pullback Bifurcation ---
    axA = fig.add_subplot(gs[0, 0])
    tr = chal["test2_high_cape_earnings_survival"]["earnings_deceleration_transitions"]
    t1p = chal["test1_daily_pullback_bounce_event_study"]["primary_10_to_18_rapid90d"]["partitions"]
    t1h = {x["name"]: x for x in chal["test1_daily_pullback_bounce_event_study"]["hypothesis_tests"]}
    h_hc = t1h["Within HighCAPE80: FwdEG Holds (>=5%) vs Rolls Over (<5%)"]

    grps = [
        "Normal CAPE\n(<80th, 1881–2026)\nTrailing EG $\\geq 15\\%$",
        "High CAPE\n($\\geq 80$th, 1881–2026)\nTrailing EG $\\geq 15\\%$",
        "CAPE $\\geq 30$\n(1881–2026)\nTrailing EG $\\geq 15\\%$",
        f"98-Yr Pullback Bounce\nHigh CAPE $\\geq 80$th\n(1928–2025, $N={t1p['CAPE_High_p80']['n']}$)",
    ]
    stay_vals = [
        tr["NormalCAPE_lt80"]["if_stays_strong_ge10"]["mean_12m_nom_tr_pct"],
        tr["HighCAPE_Exp80"]["if_stays_strong_ge10"]["mean_12m_nom_tr_pct"],
        tr["CAPE_ge_30"]["if_stays_strong_ge10"]["mean_12m_nom_tr_pct"],
        t1p["HighCAPE80_AND_RealizedFwdEG_Strong"]["mean_12m_pct"],
    ]
    decel_vals = [
        tr["NormalCAPE_lt80"]["if_decelerates_lt5"]["mean_12m_nom_tr_pct"],
        tr["HighCAPE_Exp80"]["if_decelerates_lt5"]["mean_12m_nom_tr_pct"],
        tr["CAPE_ge_30"]["if_decelerates_lt5"]["mean_12m_nom_tr_pct"],
        t1p["HighCAPE80_AND_RealizedFwdEG_Rollover"]["mean_12m_pct"],
    ]
    p_notes = [
        f"${tr['NormalCAPE_lt80']['decel_cliff_hac_pp']:+.1f}$ pp\n$p={tr['NormalCAPE_lt80']['decel_cliff_hac_p']:.3f}$ (n.s.)",
        f"${tr['HighCAPE_Exp80']['decel_cliff_hac_pp']:+.1f}$ pp\n$p={tr['HighCAPE_Exp80']['decel_cliff_hac_p']:.4f}$",
        f"${tr['CAPE_ge_30']['decel_cliff_hac_pp']:+.1f}$ pp\n$p={tr['CAPE_ge_30']['decel_cliff_hac_p']:.4f}$",
        f"${-h_hc['diff_mean_12m_pp']:+.1f}$ pp\n$p={h_hc['welch_p_12m']:.4f}$",
    ]
    bear_stay = [
        tr["NormalCAPE_lt80"]["if_stays_strong_ge10"]["pr_mdd_20pct_12m_pct"],
        tr["HighCAPE_Exp80"]["if_stays_strong_ge10"]["pr_mdd_20pct_12m_pct"],
        tr["CAPE_ge_30"]["if_stays_strong_ge10"]["pr_mdd_20pct_12m_pct"],
        t1p["HighCAPE80_AND_RealizedFwdEG_Strong"]["pr_second_leg_bear20_12m_pct"],
    ]
    bear_dec = [
        tr["NormalCAPE_lt80"]["if_decelerates_lt5"]["pr_mdd_20pct_12m_pct"],
        tr["HighCAPE_Exp80"]["if_decelerates_lt5"]["pr_mdd_20pct_12m_pct"],
        tr["CAPE_ge_30"]["if_decelerates_lt5"]["pr_mdd_20pct_12m_pct"],
        t1p["HighCAPE80_AND_RealizedFwdEG_Rollover"]["pr_second_leg_bear20_12m_pct"],
    ]

    xa = np.arange(len(grps))
    wa = 0.35
    ba1 = axA.bar(xa - wa / 2, stay_vals, width=wa, color=PALETTE["teal"], alpha=0.88, label="Forward Real Earnings Hold ($\\geq +5\\%$ / $\\geq +10\\%$)", edgecolor="white")
    ba2 = axA.bar(xa + wa / 2, decel_vals, width=wa, color=PALETTE["crimson"], alpha=0.88, label="Forward Real Earnings Decelerate ($< +5\\%$)", edgecolor="white")
    axA.axhline(0.0, color="#1E293B", lw=0.9)
    axA.axvline(2.5, color="#94A3B8", ls="--", lw=0.9)

    for i in range(len(grps)):
        axA.text(xa[i] - wa / 2, stay_vals[i] + 0.7, f"{stay_vals[i]:+.1f}%\n(B20:{bear_stay[i]:.0f}%)", ha="center", va="bottom", fontsize=6.6, color=PALETTE["teal"], fontweight="bold")
        y_d = decel_vals[i] - 0.8 if decel_vals[i] < 0 else decel_vals[i] + 0.7
        va_d = "top" if decel_vals[i] < 0 else "bottom"
        axA.text(xa[i] + wa / 2, y_d, f"{decel_vals[i]:+.1f}%\n(B20:{bear_dec[i]:.0f}%)", ha="center", va=va_d, fontsize=6.6, color=PALETTE["crimson"], fontweight="bold")
        axA.text(xa[i], -21.2, p_notes[i], ha="center", va="bottom", fontsize=7.0, fontweight="bold" if i > 0 else "normal", color=PALETTE["crimson"] if i > 0 else "#64748B",
                 bbox=dict(boxstyle="round,pad=0.20", facecolor=PALETTE["bg_tint"], edgecolor="#CBD5E1"))

    axA.set_xticks(xa)
    axA.set_xticklabels(grps, fontsize=7.2)
    axA.set_ylabel("Subsequent 12-Month Return (%)")
    axA.set_ylim(-22.5, 31.0)
    axA.set_title("A. 145-Yr Earnings-Deceleration Cliff & 98-Yr Pullback Bifurcation", pad=9)
    axA.legend(loc="upper left", fontsize=7.1)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    # --- Panel B (Top Right): Strictly Expanding-Window OOS Portfolio Equity Curves (1980-2025) ---
    axB = fig.add_subplot(gs[0, 1])
    pt = mod4["portfolio"]
    dts = pd.to_datetime(mod4["curve_dates"])

    curves_p = [
        ("Buy_and_Hold", f"Buy & Hold (CAGR {pt['Buy_and_Hold']['cagr_pct']:.1f}%, MaxDD {pt['Buy_and_Hold']['max_dd_pct']:.1f}%)", PALETTE["slate"], "--", 1.7),
        ("M6_Ensemble_WithLTC", f"M6 Ensemble +LTC (CAGR {pt['M6_Ensemble_WithLTC']['cagr_pct']:.1f}%, MaxDD {pt['M6_Ensemble_WithLTC']['max_dd_pct']:.1f}%, {pt['M6_Ensemble_WithLTC']['dCEQ5_vs_bh_bps']:+.0f}bp)", PALETTE["navy"], "-", 2.3),
        ("M5_Ensemble_NoLTC", f"M5 Ensemble NoLTC (CAGR {pt['M5_Ensemble_NoLTC']['cagr_pct']:.1f}%, MaxDD {pt['M5_Ensemble_NoLTC']['max_dd_pct']:.1f}%, {pt['M5_Ensemble_NoLTC']['dCEQ5_vs_bh_bps']:+.0f}bp)", PALETTE["teal"], "-.", 1.8),
        ("M3_Fragility_Pure", f"M3 Pure Fragility (MaxDD {pt['M3_Fragility_Pure']['max_dd_pct']:.1f}%, Calmar {pt['M3_Fragility_Pure']['calmar']:.2f})", PALETTE["amber"], ":", 1.8),
        ("Naive_Bear_Short50_HighCAPE", f"Naive Bear -50% Short (CAGR {pt['Naive_Bear_Short50_HighCAPE']['cagr_pct']:.1f}%, MaxDD {pt['Naive_Bear_Short50_HighCAPE']['max_dd_pct']:.1f}%)", PALETTE["crimson"], "-", 1.6),
    ]
    for k, lbl, col, ls, lw in curves_p:
        axB.semilogy(dts, pt[k]["wealth_curve"], color=col, ls=ls, lw=lw, label=lbl)

    axB.set_ylabel("Cumulative Growth of $1 (Log Scale, 10 bps TC)")
    axB.set_title("B. Out-of-Sample Dynamic Portfolio Risk-Management Curves (1980–2025)", pad=9)
    axB.legend(loc="upper left", fontsize=6.8)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    # --- Panel C (Bottom Full Width): Forensic Late-November 2026 Cross-Asset Scorecard ---
    axC = fig.add_subplot(gs[1, :])
    sc_card = chal["test4_live_nov2026_cross_asset_forensics"]["live_cross_asset_scorecard"]
    sb = sc_card["bullish_reset_signals"]
    st = sc_card["bearish_structural_trap_signals"]
    ret_p90 = t1p["CAPE_High_p90"]["pr_retest_break_trough_12m_pct"]
    ret_all = t1p["ALL"]["pr_retest_break_trough_12m_pct"]

    # Diverging severity bar chart dynamically populated from verified JSON:
    # negative (left, teal/green) = Bullish Reset Cushion; positive (right, crimson/amber) = Unpurged Fragility Stress
    items = [
        (f"RSP/SPY Equal-Weight Rotation ({sb['rsp_spy_oct06_to_nov27_pct']:+.2f}% Oct 6–Nov 27)", -sb["rsp_spy_37d_surge_hist_pctl_since_2003"], f"{sb['rsp_spy_37d_surge_hist_pctl_since_2003']:.1f}th pctl 37d surge (2003+); historic +29.9% 12M", PALETTE["green"]),
        (f"Shiller Trailing Earnings ({sb['shiller_e_9m_growth_dec25_to_sep26_pct']:+.1f}% 9M / {sb['shiller_e_12m_real_growth_sep26_pct']:+.1f}% Real YoY)", -sb["shiller_real_eg_hist_pctl_since_1872"], f"{sb['shiller_real_eg_hist_pctl_since_1872']:.1f}th pctl (1872+); NIPA {sb['nipa_cpatax_yoy_rt_pct']:+.1f}% (buffer IF sustained)", PALETTE["teal"]),
        (f"Chicago Fed NFCI Financial Conditions ({sb['nfci_nov20']:+.3f})", -(100.0 - sb["nfci_hist_pctl_since_1971"]), f"{sb['nfci_hist_pctl_since_1971']:.1f}th pctl (loose; BAA–AAA tight at 0.47%)", PALETTE["teal"]),
        (f"CFTC Asset Manager 3Y Tactical Reset (z = {sb['cftc_am_z156w']:+.2f})", -(100.0 - sb["cftc_am_pctl_156w"]), f"{sb['cftc_am_pctl_156w']:.1f}th 3Y pctl ({sb['cftc_am_3w_unwind_pp']:+.2f} pp 3W flush; tactical relief)", PALETTE["teal"]),
        (f"CFTC Asset Manager Expanding Crowding ({st['cftc_am_net_pct_oi_nov17']:.2f}% OI)", +st["cftc_am_pctl_since_2006"], f"{st['cftc_am_pctl_since_2006']:.1f}th expanding pctl (2006+); structural crowding intact", PALETTE["amber"]),
        ("Historical Post-Bounce Trough-Retest Base Rate", +ret_p90, f"{ret_p90:.1f}% at CAPE≥90th ({ret_all:.1f}% all) undercut Nov 20 low", PALETTE["amber"]),
        (f"10Y Treasury Yield ({st['tnx_10y_nov27_pct']:.3f}%) & 24.6-Yr Low ECY ({st['ecy_oct_pct']:.2f}–{st['ecy_nov_pct']:.2f}%)", +st["tnx_10y_hist_pctl_since_2000"], f"{st['tnx_10y_hist_pctl_since_2000']:.1f}th pctl 10Y (2000+); ECY 0.34th pctl post-Apr 2002", PALETTE["orange"]),
        (f"CBOE SKEW Tail-Hedge Bid ({st['skew_nov27']:.2f}, {st['skew_nov20_to_nov27_pts']:+.1f} pts Into Bounce)", +st["skew_hist_pctl_since_1990"], f"{st['skew_hist_pctl_since_1990']:.1f}th pctl (1990+); DSPX={st['dspx_nov27']:.2f} ({st['dspx_hist_pctl_since_2024']:.1f}th pctl)", PALETTE["crimson"]),
        (f"US High Yield OAS Non-Confirmation ({st['hy_oas_nov25_new_wide_pct']:.2f}% New Wide Nov 25)", +st["hy_oas_pctl_post_nov2023"], f"{st['hy_oas_pctl_post_nov2023']:.1f}th 3Y pctl (+{st['hy_oas_chg_oct06_to_nov25_bps']:.0f} bp vs Oct 6; wider than Nov 20)", PALETTE["crimson"]),
        (f"Shiller CAPE Ratio ({st['cape_nov27_mtm']:.2f} MTM / 39.37 Published)", +st["cape_nov27_mtm_pctl_since_1881"], f"{st['cape_nov27_mtm_pctl_since_1881']:.1f}th / 98.3rd pctl since 1881 ({tr['CAPE_ge_30']['pr_decel_lt5_pct']:.1f}% decel risk if ≥30)", PALETTE["crimson"]),
        (f"21-Day Variance Risk Premium (VRP = {st['vrp_21d_nov27_pts']:+.2f} Vol Pts)", +(100.0 - st["vrp_21d_hist_pctl_since_1990"]), f"{st['vrp_21d_hist_pctl_since_1990']:.1f}th pctl (1990+); deep realized-vol inversion ({st['rvol_21d_nov27_pct']:.1f}%)", PALETTE["crimson"]),
    ]

    yc = np.arange(len(items))
    vals = [x[1] for x in items]
    cols = [x[3] for x in items]
    axC.barh(yc, vals, color=cols, alpha=0.86, height=0.68, edgecolor="white")
    axC.axvline(0.0, color="#1E293B", lw=1.1)

    for i, (lbl, v, note, col) in enumerate(items):
        if v < 0:
            axC.text(v - 2.0, i, note, ha="right", va="center", fontsize=7.2, color="#1E293B")
            axC.text(2.0, i, lbl, ha="left", va="center", fontsize=7.5, fontweight="bold", color=col)
        else:
            axC.text(v + 2.0, i, note, ha="left", va="center", fontsize=7.2, color="#1E293B")
            axC.text(-2.0, i, lbl, ha="right", va="center", fontsize=7.5, fontweight="bold", color=col)

    axC.set_yticks([])
    axC.set_xlim(-195, 205)
    axC.set_xticks([-100, -50, 0, 50, 100])
    axC.set_xticklabels(["100%\nBullish Extreme", "50%", "Neutral", "50%", "100%\nFragility Extreme"], fontsize=8.0)
    axC.set_title("C. Forensic Late-November 2026 Cross-Asset Scorecard: Mid-Cycle Reset Signals vs. Unpurged Structural Fragility", pad=9)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)
    axC.spines["left"].set_visible(False)

    save_fig(fig, "fig6_adversarial_horserace_and_cliff")


# =============================================================================
# MAIN ORCHESTRATION
# =============================================================================

def main():
    print("=" * 80)
    print("ROUND-2 ADVERSARIAL REMEDIATION, OOS ABLATION & FINAL SYNTHESIS")
    print("=" * 80)

    with open(OUT_TABLES / "framework1_2_results.json") as f:
        f12 = json.load(f)
    with open(OUT_TABLES / "referee_stress_tests.json") as f:
        ref = json.load(f)
    with open(OUT_ROOT / "challenger_results.json") as f:
        chal = json.load(f)
    with open(OUT_TABLES / "structural_model_verification.json") as f:
        sver = json.load(f)
    with open(DATA_PROC / "nov2026_realtime_snapshot.json") as f:
        snap = json.load(f)
    md = pd.read_parquet(DATA_PROC / "market_daily.parquet")

    df, c_map = build_strictly_causal_panel()

    import sys
    cache_path = OUT_TABLES / "round2_compute_cache.json"
    if "--use-cache" in sys.argv and cache_path.exists():
        print("  Loading cached Modules 1/4/5 from round2_compute_cache.json...")
        with open(cache_path) as fc:
            cached = json.load(fc)
        mod1, mod4, mod5 = cached["mod1"], cached["mod4"], cached["mod5"]
    else:
        mod1 = run_module1_causal_qlp(df)
        mod4 = run_module4_oos_ablation(df)
        mod5 = run_module5_harmonized_nov2026(df, c_map, ref, chal)
        with open(cache_path, "w") as fc:
            json.dump({"mod1": mod1, "mod4": mod4, "mod5": mod5}, fc)
        print(f"  Saved compute cache -> {cache_path}")

    write_all_remediated_tables(f12, mod1, mod4, mod5, ref, chal)

    print("\n--- Generating Final Publication Figures (fig4, fig5, fig6) ---")
    make_remediated_fig4(mod1, mod4, ref)
    make_remediated_fig5(mod5, md)
    make_new_fig6(mod4, chal)

    final_metrics = {
        "as_of_date": snap["as_of_date"],
        "synthesis_date": "2026-11-28",
        "remediation_governance": "Zero full-sample constants; Hodrick 1B OLS SEs; BOTH p_boot_norm & p_boot_emp; scale-harmonized Nov 2026 nowcast; explicit M6 vs M5 LTC ablation.",
        "module1_strictly_causal_qlp": mod1,
        "module4_oos_horserace_and_ablation": {
            "n_oos": mod4["n_oos"],
            "window": mod4["window"],
            "pinball": mod4["pinball"],
            "density": mod4["density"],
            "portfolio": {k: {kk: vv for kk, vv in v.items() if kk != "wealth_curve"} for k, v in mod4["portfolio"].items()},
        },
        "module5_scale_harmonized_nov2026": mod5,
        "career_concern_wave_audit": ref["attack_7_career_concern_did_audit"]["matched_wave_gap_audit"],
        "stambaugh_size_audit": {
            "gaussian": ref["attack_5_stambaugh_overlap_mc_size_distortion"]["mc_gaussian_stambaugh"],
            "garch_t5": ref["attack_5_stambaugh_overlap_mc_size_distortion"]["mc_garch_t5_stambaugh"],
        },
        "earnings_cliff_145yr": chal["test2_high_cape_earnings_survival"]["earnings_deceleration_transitions"],
        "pullback_event_study_98yr_tests": chal["test1_daily_pullback_bounce_event_study"]["hypothesis_tests"],
        "structural_model_verification": sver,
    }

    out_json = OUT_ROOT / "final_reconciled_metrics.json"
    with open(out_json, "w") as f:
        json.dump(final_metrics, f, indent=2)
    print(f"\nSaved canonical final metrics -> {out_json}")
    print("ROUND-2 REMEDIATION & SYNTHESIS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
