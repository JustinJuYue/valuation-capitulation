#!/usr/bin/env python3
"""
06_quantile_lp_and_tail_risk.py
==============================================================================
Model Framework 3 for:
"Valuation Capitulation: Forecast Revisions, Consensus Compression, and Equity Market Fragility"
(As of November 28, 2026)

FRAMEWORK 3: Conditional Quantile Local Projections (Jorda 2005; ABG 2019)
  - Strictly causal, zero-look-ahead state variables on master_semiannual_panel.csv
    (1952:H1-2025:H2: 147 complete 12M waves, 148 complete 6M waves;
     post-1971 VCI sample: 102 complete 12M waves; post-1981 & post-1990 SPIF subsamples).
  - Quantile Local Projections across tau in {0.05, 0.10, 0.25, 0.50, 0.75, 0.90}
    plus OLS mean regressions for h in {6M, 12M} predicting BOTH:
      (a) Cumulative forward log total return (fwd_6m_log_tr_nom, fwd_12m_log_tr_nom)
      (b) Forward peak-to-trough Maximum Daily Drawdown (fwd_6m_maxdd_daily, fwd_12m_maxdd_daily)
  - Overlapping-horizon inference:
      * Stationary / Circular Block Bootstrap (B=2,000, block length L=4 semiannual waves)
        for all quantile regression SEs, 90%/95% CIs, two-sided p-values, AND
        joint tail-asymmetry tests (beta_0.05 - beta_0.50, beta_0.10 - beta_0.50,
        beta_0.05 - beta_0.90).
      * Newey-West HAC (lags=4) AND Hodrick (1992) 1B standard errors for OLS.
  - Explicit tests of:
      * Model 3A: Left-Tail Compression (LTC) x High-CAPE (binary p75, continuous z_CAPE_rt,
                  Excess CAPE Yield -ECY, strictly expanding z(LTC)_rt)
      * Model 3B: Valuation Capitulation Index (VCI_EB_rt) & Bear Capitulation (BC_EB_rt) x High-CAPE
      * Model 3C: Earnings-Growth Buffer Triple Interaction (LTC x HighCAPE x EarningsGrowth, H3/Prop 4)
      * Model 3D: Subsample robustness (Post-1981, Post-1990 SPIF), IQR compression,
                  and Right-Tail Spread (-RTS) falsification/placebo test.

Outputs:
  - output/tables/framework3_qlp_results.json
==============================================================================
"""

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.linear_model import QuantileRegressor
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

ROOT = Path("/Users/JustinJu/Downloads/Market_behaviour_Essay")
DATA_PROC = ROOT / "data" / "processed"
OUT_TABLES = ROOT / "output" / "tables"
OUT_TABLES.mkdir(parents=True, exist_ok=True)

SEED = 20261128
TAUS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90]
B_BOOT = 2000
BLOCK_LEN = 4  # 4 semiannual waves = 2 years


# =============================================================================
# DATA PREPARATION: STRICTLY CAUSAL STATE VARIABLES
# =============================================================================

def build_causal_panel() -> pd.DataFrame:
    mp = pd.read_csv(DATA_PROC / "master_semiannual_panel.csv")
    sh = pd.read_csv(DATA_PROC / "shiller_monthly.csv")

    # Strictly causal expanding CAPE percentile & z-score on valid Shiller CAPE (1881-01 onward)
    valid_c = sh["CAPE"].notna()
    sh.loc[valid_c, "CAPE_pctl_clean"] = (
        sh.loc[valid_c, "CAPE"]
        .expanding(min_periods=120)
        .apply(lambda x: (x <= x.iloc[-1]).mean() * 100.0, raw=False)
    )
    sh.loc[valid_c, "CAPE_mean_exp"] = sh.loc[valid_c, "CAPE"].expanding(min_periods=120).mean()
    sh.loc[valid_c, "CAPE_sd_exp"] = sh.loc[valid_c, "CAPE"].expanding(min_periods=120).std()
    sh["z_CAPE_rt"] = (sh["CAPE"] - sh["CAPE_mean_exp"]) / sh["CAPE_sd_exp"]
    sh["ln_CAPE"] = np.log(sh["CAPE"])

    df = mp.merge(
        sh[["date", "CAPE_pctl_clean", "z_CAPE_rt", "ln_CAPE"]],
        left_on="survey_date",
        right_on="date",
        how="left",
    )

    # Strictly causal valuation states
    df["HighCAPE_p75"] = (df["CAPE_pctl_clean"] >= 75.0).astype(float)
    df["HighCAPE_p80"] = (df["CAPE_pctl_clean"] >= 80.0).astype(float)
    df["neg_ECY_u"] = -(df["ECY"] - 0.035) / 0.025  # fixed scaling: +1 = 2.5pp lower ECY (pricier)

    # Left-Tail Compression (higher = thinner left tail / fewer bears)
    # Fixed zero-look-ahead scaling: 1 unit = 3.5pp (~1 SD) compression below neutral 9% LTS
    df["LTC_raw"] = -df["LTS"]
    df["LTC_u"] = (0.090 - df["LTS"]) / 0.035
    df["RTS_u"] = (0.080 - df["RTS"]) / 0.035  # Right-tail compression placebo
    df["IQR_comp_u"] = (0.085 - df["IQR_over_Med"]) / 0.033

    # Strictly causal expanding z-score of -LTS (zero look-ahead, min_periods=6 waves)
    ltc_s = -df["LTS"]
    df["LTC_z_rt"] = (ltc_s - ltc_s.expanding(min_periods=6).mean()) / ltc_s.expanding(min_periods=6).std()

    # Strictly causal real-time VCI_EB_rt and BC_EB_rt scaled to ~1 SD (fixed 5pp / 4pp units, zero look-ahead)
    df["VCI_EB_u"] = df["VCI_EB_rt"] / 0.05  # 1 unit = +5 pp EB-shrunk VCI
    df["BC_EB_u"] = df["BC_EB_rt"] / 0.04    # 1 unit = +4 pp EB-shrunk BC
    df["VCI_12m_u"] = df["VCI_EB_12m"] / 0.05

    # Macro controls (100% non-null across all 149 waves)
    df["ret_12m_lag"] = df["sp500_log_ret_252d"]
    df["rvol_63d"] = df["sp500_rvol_63d"]
    df["gs10_dec"] = df["GS10"] / 100.0
    df["term_spread_dec"] = df["term_spread_10y3m_long"] / 100.0
    df["credit_spread_dec"] = df["credit_spread_baa_aaa"] / 100.0

    # Earnings growth buffer proxies (strictly causal)
    df["eg_nipa"] = df["CPATAX_yoy_log_rt"]  # 1Q-lagged NIPA Corp Profits YoY log growth
    df["eg_nipa_u"] = (df["eg_nipa"] - 0.07) / 0.10  # fixed scaling: 1 unit = +10pp profit growth
    df["eg_shiller_w"] = df["trailing_12m_real_e_growth"].clip(-0.50, 0.50)
    df["eg_shiller_u"] = (df["eg_shiller_w"] - 0.05) / 0.20

    return df


# =============================================================================
# ECONOMETRIC ENGINES: HODRICK 1B, NEWEY-WEST, FAST HIGHS QUANTILE + BLOCK BOOT
# =============================================================================

def fit_ols_hac_hodrick(
    y: np.ndarray,
    X: np.ndarray,
    x_names: list[str],
    y_1step: np.ndarray = None,
    h_steps: int = 2,
    nw_lags: int = 4,
) -> dict:
    """
    OLS with Newey-West HAC SEs AND exact Hodrick (1992) 1B SEs (for overlapping
    h_steps cumulative returns where y_1step is the 1-step non-overlapping return).
    """
    n, k = X.shape
    fit_hac = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": min(nw_lags, max(1, n // 4))})
    beta = fit_hac.params
    se_hac = fit_hac.bse
    t_hac = fit_hac.tvalues
    p_hac = fit_hac.pvalues
    r2 = float(fit_hac.rsquared)
    adj_r2 = float(fit_hac.rsquared_adj)

    # Hodrick (1992) 1B SEs (Ang & Bekaert 2007 RFS)
    se_hod = np.full(k, np.nan)
    t_hod = np.full(k, np.nan)
    p_hod = np.full(k, np.nan)
    if y_1step is not None and len(y_1step) == n:
        # 1-step innovation e_{t+1} = y_{1step, t} - mean(y_1step)
        e1 = y_1step - np.mean(y_1step)
        # Moving sum w_t = sum_{j=0}^{h_steps-1} X_{t-j}
        XtX_inv = np.linalg.pinv(X.T @ X)
        S_1B = np.zeros((k, k), dtype=np.float64)
        for t in range(n):
            w_t = np.zeros(k, dtype=np.float64)
            for j in range(min(h_steps, t + 1)):
                w_t += X[t - j]
            S_1B += (e1[t] ** 2) * np.outer(w_t, w_t)
        # Scale adjustment if y is non-additive (e.g., max drawdown): exact for additive log returns
        V_1B = (n / max(1, n - k)) * (XtX_inv @ S_1B @ XtX_inv)
        se_hod = np.sqrt(np.maximum(np.diag(V_1B), 0.0))
        t_hod = np.where(se_hod > 0, beta / se_hod, np.nan)
        p_hod = np.array([float(2.0 * stats.t.sf(abs(tv), df=max(1, n - k))) if np.isfinite(tv) else np.nan for tv in t_hod])

    params = {}
    for j, name in enumerate(x_names):
        params[name] = {
            "coef": float(beta[j]),
            "se_hac": float(se_hac[j]),
            "t_hac": float(t_hac[j]),
            "p_hac": float(p_hac[j]),
            "se_hodrick1b": float(se_hod[j]) if np.isfinite(se_hod[j]) else None,
            "t_hodrick1b": float(t_hod[j]) if np.isfinite(t_hod[j]) else None,
            "p_hodrick1b": float(p_hod[j]) if np.isfinite(p_hod[j]) else None,
        }
    return {"n": int(n), "r2": r2, "adj_r2": adj_r2, "params": params}


def _solve_qr_highs(X: np.ndarray, y: np.ndarray, tau: float) -> np.ndarray:
    """Exact linear-programming quantile regression via HiGHS solver."""
    qr = QuantileRegressor(quantile=tau, alpha=0.0, fit_intercept=False, solver="highs")
    qr.fit(X, y)
    return qr.coef_


def _pinball_loss(y: np.ndarray, yhat: np.ndarray, tau: float) -> float:
    u = y - yhat
    return float(np.mean(np.where(u >= 0, tau * u, (tau - 1.0) * u)))


def _stationary_block_indices(n: int, block_len: int, B: int, seed: int) -> np.ndarray:
    """
    Politis & Romano (1994) Stationary Block Bootstrap indices with circular wrap-around
    and geometric block length with mean = block_len (p = 1/block_len).
    Fully deterministic given seed.
    """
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
    """Run quantile fits for a chunk of bootstrap index rows across all taus."""
    m = idx_chunk.shape[0]
    n_t = len(taus)
    k = X.shape[1]
    out = np.empty((m, n_t, k), dtype=np.float64)
    for b in range(m):
        ii = idx_chunk[b]
        Xb = X[ii]
        yb = y[ii]
        for ti, tau in enumerate(taus):
            try:
                out[b, ti, :] = _solve_qr_highs(Xb, yb, tau)
            except Exception:
                out[b, ti, :] = np.nan
    return out


def run_qlp_spec(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    spec_name: str,
    y_1step_col: str = None,
    h_steps: int = 2,
    taus: list[float] = TAUS,
    B: int = B_BOOT,
    block_len: int = BLOCK_LEN,
    seed_offset: int = 0,
    key_vars: list[str] = None,
) -> dict:
    """
    Estimate full QLP specification across taus + OLS (HAC & Hodrick 1B) with
    Stationary Block Bootstrap (B=2,000, L=4) and joint tail-asymmetry tests.
    """
    needed = list(dict.fromkeys([y_col] + x_cols + ([y_1step_col] if y_1step_col else [])))
    sub = df[needed].dropna().copy()
    n = len(sub)
    if n < 30:
        return {"spec_name": spec_name, "n": int(n), "error": "Insufficient observations"}

    y = sub[y_col].astype(float).values
    X_raw = sub[x_cols].astype(float).values
    X = np.column_stack([np.ones(n), X_raw])
    x_names = ["const"] + x_cols
    k = X.shape[1]

    y_1step = sub[y_1step_col].astype(float).values if y_1step_col else None
    ols_res = fit_ols_hac_hodrick(y, X, x_names, y_1step=y_1step, h_steps=h_steps, nw_lags=4)

    # Point estimates across all taus + Koenker-Machado pseudo-R1
    point_betas = np.zeros((len(taus), k), dtype=np.float64)
    pseudo_r1 = {}
    for ti, tau in enumerate(taus):
        b_hat = _solve_qr_highs(X, y, tau)
        point_betas[ti, :] = b_hat
        loss_mod = _pinball_loss(y, X @ b_hat, tau)
        q_const = np.quantile(y, tau)
        loss_null = _pinball_loss(y, np.full(n, q_const), tau)
        pseudo_r1[f"{tau:.2f}"] = float(1.0 - loss_mod / loss_null) if loss_null > 0 else np.nan

    # Stationary Block Bootstrap across parallel cores (jointly across ALL taus per draw!)
    idx_all = _stationary_block_indices(n, block_len, B, SEED + seed_offset)
    n_jobs = 6
    chunks = np.array_split(idx_all, n_jobs, axis=0)
    boot_parts = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_boot_worker)(X, y, ch, taus) for ch in chunks
    )
    boot_betas = np.vstack(boot_parts)  # shape (B, len(taus), k)

    # Also compute block-bootstrap OLS SEs for complete comparability
    ols_boot = np.empty((B, k), dtype=np.float64)
    for b in range(B):
        ii = idx_all[b]
        Xb = X[ii]
        yb = y[ii]
        ols_boot[b] = np.linalg.lstsq(Xb, yb, rcond=None)[0]
    ols_boot_se = np.nanstd(ols_boot, axis=0, ddof=1)
    for j, name in enumerate(x_names):
        b0 = ols_res["params"][name]["coef"]
        se_b = float(ols_boot_se[j])
        # Centered bootstrap p-value
        diffs_b = ols_boot[:, j] - b0
        p_b = float(np.mean(np.abs(diffs_b) >= abs(b0)))
        ols_res["params"][name]["se_boot"] = se_b
        ols_res["params"][name]["p_boot"] = p_b

    # Summarize quantile coefficients
    qr_summary = {}
    for ti, tau in enumerate(taus):
        t_key = f"{tau:.2f}"
        qr_summary[t_key] = {"pseudo_r1": pseudo_r1[t_key], "params": {}}
        for j, name in enumerate(x_names):
            b0 = float(point_betas[ti, j])
            draws = boot_betas[:, ti, j]
            draws = draws[np.isfinite(draws)]
            se_b = float(np.std(draws, ddof=1))
            ci95 = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
            ci90 = [float(np.percentile(draws, 5.0)), float(np.percentile(draws, 95.0))]
            t_b = b0 / se_b if se_b > 0 else np.nan
            p_norm = float(2.0 * stats.norm.sf(abs(t_b))) if np.isfinite(t_b) else np.nan
            # Bootstrap empirical two-sided p-value (Hall & Wilson / percentile inversion)
            p_emp = float(2.0 * min(np.mean(draws <= 0.0), np.mean(draws >= 0.0)))
            qr_summary[t_key]["params"][name] = {
                "coef": b0,
                "se_boot": se_b,
                "t_boot": float(t_b),
                "p_boot_norm": p_norm,
                "p_boot_emp": min(1.0, p_emp),
                "ci90": ci90,
                "ci95": ci95,
            }

    # Joint Block-Bootstrap Tail Asymmetry Tests for key variables
    if key_vars is None:
        key_vars = x_cols[:3]
    asymmetry = {}
    tau_to_idx = {f"{t:.2f}": i for i, t in enumerate(taus)}
    for v in key_vars:
        if v not in x_names:
            continue
        j = x_names.index(v)
        asymmetry[v] = {}
        for label, t_lo, t_hi in [("q05_minus_q50", "0.05", "0.50"), ("q10_minus_q50", "0.10", "0.50"), ("q05_minus_q90", "0.05", "0.90")]:
            if t_lo not in tau_to_idx or t_hi not in tau_to_idx:
                continue
            i_lo, i_hi = tau_to_idx[t_lo], tau_to_idx[t_hi]
            diff_hat = float(point_betas[i_lo, j] - point_betas[i_hi, j])
            diff_draws = boot_betas[:, i_lo, j] - boot_betas[:, i_hi, j]
            diff_draws = diff_draws[np.isfinite(diff_draws)]
            se_d = float(np.std(diff_draws, ddof=1))
            t_d = diff_hat / se_d if se_d > 0 else np.nan
            p_d_norm = float(2.0 * stats.norm.sf(abs(t_d))) if np.isfinite(t_d) else np.nan
            p_d_emp = float(2.0 * min(np.mean(diff_draws <= 0.0), np.mean(diff_draws >= 0.0)))
            asymmetry[v][label] = {
                "diff": diff_hat,
                "se_boot": se_d,
                "t_boot": float(t_d),
                "p_boot_norm": p_d_norm,
                "p_boot_emp": min(1.0, p_d_emp),
                "ci95": [float(np.percentile(diff_draws, 2.5)), float(np.percentile(diff_draws, 97.5))],
            }

    return {
        "spec_name": spec_name,
        "y_col": y_col,
        "x_cols": x_cols,
        "n": int(n),
        "B_boot": int(B),
        "block_len": int(block_len),
        "ols": ols_res,
        "quantiles": qr_summary,
        "tail_asymmetry": asymmetry,
    }


def _print_qlp_headline(res: dict, focus_var: str):
    """Print crisp summary of a QLP specification for focus_var across quantiles + OLS + asymmetry."""
    if "error" in res:
        print(f"  [{res['spec_name']}] ERROR: {res['error']}")
        return
    n = res["n"]
    o = res["ols"]["params"][focus_var]
    hod_str = f"t_Hod={o['t_hodrick1b']:+5.2f}(p={o['p_hodrick1b']:.3f})" if o["t_hodrick1b"] is not None else "Hod=N/A"
    print(f"\n  [{res['spec_name']}] (y={res['y_col']}, N={n}, focus={focus_var})")
    print(f"    OLS : coef={o['coef']*100:+6.2f}pp | t_HAC={o['t_hac']:+5.2f}(p={o['p_hac']:.3f}) | {hod_str} | R2={res['ols']['r2']:.3f}")
    q_line = "    QLP : "
    for t_key in ["0.05", "0.10", "0.25", "0.50", "0.75", "0.90"]:
        qp = res["quantiles"][t_key]["params"][focus_var]
        star = "***" if qp["p_boot_norm"] < 0.01 else ("**" if qp["p_boot_norm"] < 0.05 else ("*" if qp["p_boot_norm"] < 0.10 else ""))
        q_line += f"q{t_key[2:]}={qp['coef']*100:+5.2f}{star}({qp['p_boot_norm']:.3f}) | "
    print(q_line.rstrip(" | "))
    if focus_var in res["tail_asymmetry"]:
        asym = res["tail_asymmetry"][focus_var]
        a05 = asym["q05_minus_q50"]
        a10 = asym["q10_minus_q50"]
        a90 = asym["q05_minus_q90"]
        print(
            f"    Asym: (q05-q50)={a05['diff']*100:+5.2f}pp (p={a05['p_boot_norm']:.4f}, emp={a05['p_boot_emp']:.4f}) | "
            f"(q10-q50)={a10['diff']*100:+5.2f}pp (p={a10['p_boot_norm']:.4f}) | "
            f"(q05-q90)={a90['diff']*100:+5.2f}pp (p={a90['p_boot_norm']:.4f})"
        )


def main():
    print("=" * 78)
    print("FRAMEWORK 3: CONDITIONAL QUANTILE LOCAL PROJECTIONS (B=2,000 BLOCK BOOTSTRAP)")
    print("=" * 78)

    df = build_causal_panel()
    controls = ["ret_12m_lag", "rvol_63d", "gs10_dec", "term_spread_dec", "credit_spread_dec", "eg_nipa"]

    # Create explicit interaction columns
    df["LTC_x_HighCAPE75"] = df["LTC_u"] * df["HighCAPE_p75"]
    df["LTC_x_HighCAPE80"] = df["LTC_u"] * df["HighCAPE_p80"]
    df["LTC_x_zCAPE"] = df["LTC_u"] * df["z_CAPE_rt"]
    df["LTC_x_negECY"] = df["LTC_u"] * df["neg_ECY_u"]
    df["LTCzrt_x_HighCAPE75"] = df["LTC_z_rt"] * df["HighCAPE_p75"]
    df["LTCzrt_x_zCAPE"] = df["LTC_z_rt"] * df["z_CAPE_rt"]

    df["VCI_x_HighCAPE75"] = df["VCI_EB_u"] * df["HighCAPE_p75"]
    df["VCI_x_zCAPE"] = df["VCI_EB_u"] * df["z_CAPE_rt"]
    df["BC_x_HighCAPE75"] = df["BC_EB_u"] * df["HighCAPE_p75"]
    df["BC_x_zCAPE"] = df["BC_EB_u"] * df["z_CAPE_rt"]

    df["IQRc_x_HighCAPE75"] = df["IQR_comp_u"] * df["HighCAPE_p75"]
    df["IQRc_x_zCAPE"] = df["IQR_comp_u"] * df["z_CAPE_rt"]
    df["RTS_x_HighCAPE75"] = df["RTS_u"] * df["HighCAPE_p75"]
    df["RTS_x_zCAPE"] = df["RTS_u"] * df["z_CAPE_rt"]

    # Earnings-Growth Buffer Triple Interactions (Proposition 4 / H3)
    df["LTC_x_EGnipa"] = df["LTC_u"] * df["eg_nipa_u"]
    df["HighCAPE75_x_EGnipa"] = df["HighCAPE_p75"] * df["eg_nipa_u"]
    df["LTC_x_HighCAPE75_x_EGnipa"] = df["LTC_u"] * df["HighCAPE_p75"] * df["eg_nipa_u"]

    df["zCAPE_x_EGnipa"] = df["z_CAPE_rt"] * df["eg_nipa_u"]
    df["LTC_x_zCAPE_x_EGnipa"] = df["LTC_u"] * df["z_CAPE_rt"] * df["eg_nipa_u"]

    df["LTC_x_EGshil"] = df["LTC_u"] * df["eg_shiller_u"]
    df["HighCAPE75_x_EGshil"] = df["HighCAPE_p75"] * df["eg_shiller_u"]
    df["LTC_x_HighCAPE75_x_EGshil"] = df["LTC_u"] * df["HighCAPE_p75"] * df["eg_shiller_u"]

    results = {}
    seed_i = 0

    def add_spec(key, frame, y_col, x_cols, focus_vars, y_1step=None, h_steps=2):
        nonlocal seed_i
        seed_i += 1
        res = run_qlp_spec(
            frame, y_col, x_cols, key,
            y_1step_col=y_1step, h_steps=h_steps,
            key_vars=focus_vars, seed_offset=seed_i * 100,
        )
        results[key] = res
        _print_qlp_headline(res, focus_vars[0])
        return res

    # =========================================================================
    # MODEL 3A: FULL-SAMPLE LEFT-TAIL COMPRESSION x HIGH-CAPE (1952-2025)
    # =========================================================================
    print("\n--- MODEL 3A: FULL-SAMPLE LEFT-TAIL COMPRESSION (1952-2025) ---")
    x_3a_bin = ["LTC_u", "HighCAPE_p75", "LTC_x_HighCAPE75"] + controls
    add_spec("M3A_12m_ret_bin75", df, "fwd_12m_log_tr_nom", x_3a_bin, ["LTC_x_HighCAPE75", "LTC_u", "HighCAPE_p75"], y_1step="fwd_6m_log_tr_nom", h_steps=2)
    add_spec("M3A_12m_mdd_bin75", df, "fwd_12m_maxdd_daily", x_3a_bin, ["LTC_x_HighCAPE75", "LTC_u", "HighCAPE_p75"], y_1step=None, h_steps=2)
    add_spec("M3A_6m_ret_bin75", df, "fwd_6m_log_tr_nom", x_3a_bin, ["LTC_x_HighCAPE75", "LTC_u", "HighCAPE_p75"], y_1step="fwd_6m_log_tr_nom", h_steps=1)
    add_spec("M3A_6m_mdd_bin75", df, "fwd_6m_maxdd_daily", x_3a_bin, ["LTC_x_HighCAPE75", "LTC_u", "HighCAPE_p75"], y_1step=None, h_steps=1)

    # Continuous z_CAPE_rt (no threshold cutoff!)
    x_3a_cont = ["LTC_u", "z_CAPE_rt", "LTC_x_zCAPE"] + controls
    add_spec("M3A_12m_ret_zCAPE", df, "fwd_12m_log_tr_nom", x_3a_cont, ["LTC_x_zCAPE", "LTC_u", "z_CAPE_rt"], y_1step="fwd_6m_log_tr_nom", h_steps=2)
    add_spec("M3A_12m_mdd_zCAPE", df, "fwd_12m_maxdd_daily", x_3a_cont, ["LTC_x_zCAPE", "LTC_u", "z_CAPE_rt"], y_1step=None, h_steps=2)
    add_spec("M3A_6m_ret_zCAPE", df, "fwd_6m_log_tr_nom", x_3a_cont, ["LTC_x_zCAPE", "LTC_u", "z_CAPE_rt"], y_1step="fwd_6m_log_tr_nom", h_steps=1)
    add_spec("M3A_6m_mdd_zCAPE", df, "fwd_6m_maxdd_daily", x_3a_cont, ["LTC_x_zCAPE", "LTC_u", "z_CAPE_rt"], y_1step=None, h_steps=1)

    # Excess CAPE Yield (-ECY) & Strictly Expanding z(LTC)_rt
    x_3a_ecy = ["LTC_u", "neg_ECY_u", "LTC_x_negECY"] + controls
    add_spec("M3A_12m_ret_negECY", df, "fwd_12m_log_tr_nom", x_3a_ecy, ["LTC_x_negECY", "LTC_u", "neg_ECY_u"], y_1step="fwd_6m_log_tr_nom", h_steps=2)
    add_spec("M3A_12m_mdd_negECY", df, "fwd_12m_maxdd_daily", x_3a_ecy, ["LTC_x_negECY", "LTC_u", "neg_ECY_u"], y_1step=None, h_steps=2)

    x_3a_zrt = ["LTC_z_rt", "z_CAPE_rt", "LTCzrt_x_zCAPE"] + controls
    add_spec("M3A_12m_ret_LTCzrt_zCAPE", df, "fwd_12m_log_tr_nom", x_3a_zrt, ["LTCzrt_x_zCAPE", "LTC_z_rt", "z_CAPE_rt"], y_1step="fwd_6m_log_tr_nom", h_steps=2)
    add_spec("M3A_12m_mdd_LTCzrt_zCAPE", df, "fwd_12m_maxdd_daily", x_3a_zrt, ["LTCzrt_x_zCAPE", "LTC_z_rt", "z_CAPE_rt"], y_1step=None, h_steps=2)

    # =========================================================================
    # MODEL 3B: VALUATION CAPITULATION (VCI_EB_rt) & BEAR CAPITULATION (BC_EB_rt)
    # =========================================================================
    print("\n--- MODEL 3B: VALUATION CAPITULATION INDEX (1971-2025) & BC_EB_rt (1952-2025) ---")
    df_vci = df[(df["sp_level_break"] == 0) & (df["cpat_level_break"] == 0)].copy()
    x_3b_vci_bin = ["VCI_EB_u", "LTC_u", "HighCAPE_p75", "VCI_x_HighCAPE75", "LTC_x_HighCAPE75"] + controls
    add_spec("M3B_12m_ret_VCI_LTC_bin75", df_vci, "fwd_12m_log_tr_nom", x_3b_vci_bin, ["VCI_x_HighCAPE75", "LTC_x_HighCAPE75", "VCI_EB_u"], y_1step="fwd_6m_log_tr_nom", h_steps=2)
    add_spec("M3B_12m_mdd_VCI_LTC_bin75", df_vci, "fwd_12m_maxdd_daily", x_3b_vci_bin, ["VCI_x_HighCAPE75", "LTC_x_HighCAPE75", "VCI_EB_u"], y_1step=None, h_steps=2)

    x_3b_vci_cont = ["VCI_EB_u", "LTC_u", "z_CAPE_rt", "VCI_x_zCAPE", "LTC_x_zCAPE"] + controls
    add_spec("M3B_12m_ret_VCI_LTC_zCAPE", df_vci, "fwd_12m_log_tr_nom", x_3b_vci_cont, ["VCI_x_zCAPE", "LTC_x_zCAPE", "VCI_EB_u"], y_1step="fwd_6m_log_tr_nom", h_steps=2)
    add_spec("M3B_12m_mdd_VCI_LTC_zCAPE", df_vci, "fwd_12m_maxdd_daily", x_3b_vci_cont, ["VCI_x_zCAPE", "LTC_x_zCAPE", "VCI_EB_u"], y_1step=None, h_steps=2)
    add_spec("M3B_6m_ret_VCI_LTC_zCAPE", df_vci, "fwd_6m_log_tr_nom", x_3b_vci_cont, ["VCI_x_zCAPE", "LTC_x_zCAPE", "VCI_EB_u"], y_1step="fwd_6m_log_tr_nom", h_steps=1)

    # Full-sample BC_EB_rt (1952-2025, N=143)
    df_bc = df[df["sp_level_break"] == 0].copy()
    x_3b_bc = ["BC_EB_u", "LTC_u", "z_CAPE_rt", "BC_x_zCAPE", "LTC_x_zCAPE"] + controls
    add_spec("M3B_12m_ret_BC_LTC_zCAPE", df_bc, "fwd_12m_log_tr_nom", x_3b_bc, ["BC_x_zCAPE", "LTC_x_zCAPE", "BC_EB_u"], y_1step="fwd_6m_log_tr_nom", h_steps=2)
    add_spec("M3B_12m_mdd_BC_LTC_zCAPE", df_bc, "fwd_12m_maxdd_daily", x_3b_bc, ["BC_x_zCAPE", "LTC_x_zCAPE", "BC_EB_u"], y_1step=None, h_steps=2)

    # =========================================================================
    # MODEL 3C: EARNINGS-GROWTH BUFFER TRIPLE INTERACTION (PROPOSITION 4 / H3)
    # =========================================================================
    print("\n--- MODEL 3C: EARNINGS-GROWTH BUFFER TRIPLE INTERACTION (H3 / PROP 4) ---")
    ctrl_no_eg = ["ret_12m_lag", "rvol_63d", "gs10_dec", "term_spread_dec", "credit_spread_dec"]
    x_3c_nipa_bin = [
        "LTC_u", "HighCAPE_p75", "eg_nipa_u",
        "LTC_x_HighCAPE75", "LTC_x_EGnipa", "HighCAPE75_x_EGnipa",
        "LTC_x_HighCAPE75_x_EGnipa",
    ] + ctrl_no_eg
    add_spec("M3C_12m_ret_EGnipa_bin75", df, "fwd_12m_log_tr_nom", x_3c_nipa_bin, ["LTC_x_HighCAPE75_x_EGnipa", "LTC_x_HighCAPE75", "eg_nipa_u"], y_1step="fwd_6m_log_tr_nom", h_steps=2)
    add_spec("M3C_12m_mdd_EGnipa_bin75", df, "fwd_12m_maxdd_daily", x_3c_nipa_bin, ["LTC_x_HighCAPE75_x_EGnipa", "LTC_x_HighCAPE75", "eg_nipa_u"], y_1step=None, h_steps=2)

    x_3c_nipa_cont = [
        "LTC_u", "z_CAPE_rt", "eg_nipa_u",
        "LTC_x_zCAPE", "LTC_x_EGnipa", "zCAPE_x_EGnipa",
        "LTC_x_zCAPE_x_EGnipa",
    ] + ctrl_no_eg
    add_spec("M3C_12m_ret_EGnipa_zCAPE", df, "fwd_12m_log_tr_nom", x_3c_nipa_cont, ["LTC_x_zCAPE_x_EGnipa", "LTC_x_zCAPE", "eg_nipa_u"], y_1step="fwd_6m_log_tr_nom", h_steps=2)
    add_spec("M3C_12m_mdd_EGnipa_zCAPE", df, "fwd_12m_maxdd_daily", x_3c_nipa_cont, ["LTC_x_zCAPE_x_EGnipa", "LTC_x_zCAPE", "eg_nipa_u"], y_1step=None, h_steps=2)

    x_3c_shil_bin = [
        "LTC_u", "HighCAPE_p75", "eg_shiller_u",
        "LTC_x_HighCAPE75", "LTC_x_EGshil", "HighCAPE75_x_EGshil",
        "LTC_x_HighCAPE75_x_EGshil",
    ] + ctrl_no_eg
    add_spec("M3C_12m_ret_EGshil_bin75", df, "fwd_12m_log_tr_nom", x_3c_shil_bin, ["LTC_x_HighCAPE75_x_EGshil", "LTC_x_HighCAPE75", "eg_shiller_u"], y_1step="fwd_6m_log_tr_nom", h_steps=2)
    add_spec("M3C_12m_mdd_EGshil_bin75", df, "fwd_12m_maxdd_daily", x_3c_shil_bin, ["LTC_x_HighCAPE75_x_EGshil", "LTC_x_HighCAPE75", "eg_shiller_u"], y_1step=None, h_steps=2)

    # =========================================================================
    # MODEL 3D: SUBSAMPLE ROBUSTNESS, IQR COMPRESSION & RIGHT-TAIL PLACEBO
    # =========================================================================
    print("\n--- MODEL 3D: SUBSAMPLES (POST-1981, POST-1990), IQR & RIGHT-TAIL PLACEBO ---")
    df_81 = df[df["survey_date"] >= "1981-06-01"].copy()
    df_90 = df[df["survey_date"] >= "1990-12-01"].copy()
    add_spec("M3D_post1981_12m_ret_zCAPE", df_81, "fwd_12m_log_tr_nom", x_3a_cont, ["LTC_x_zCAPE", "LTC_u", "z_CAPE_rt"], y_1step="fwd_6m_log_tr_nom", h_steps=2)
    add_spec("M3D_post1981_12m_mdd_zCAPE", df_81, "fwd_12m_maxdd_daily", x_3a_cont, ["LTC_x_zCAPE", "LTC_u", "z_CAPE_rt"], y_1step=None, h_steps=2)
    add_spec("M3D_post1990_12m_ret_zCAPE", df_90, "fwd_12m_log_tr_nom", x_3a_cont, ["LTC_x_zCAPE", "LTC_u", "z_CAPE_rt"], y_1step="fwd_6m_log_tr_nom", h_steps=2)
    add_spec("M3D_post1990_12m_mdd_zCAPE", df_90, "fwd_12m_maxdd_daily", x_3a_cont, ["LTC_x_zCAPE", "LTC_u", "z_CAPE_rt"], y_1step=None, h_steps=2)

    # IQR Compression robustness
    x_iqr = ["IQR_comp_u", "z_CAPE_rt", "IQRc_x_zCAPE"] + controls
    add_spec("M3D_IQRcomp_12m_ret_zCAPE", df, "fwd_12m_log_tr_nom", x_iqr, ["IQRc_x_zCAPE", "IQR_comp_u", "z_CAPE_rt"], y_1step="fwd_6m_log_tr_nom", h_steps=2)
    add_spec("M3D_IQRcomp_12m_mdd_zCAPE", df, "fwd_12m_maxdd_daily", x_iqr, ["IQRc_x_zCAPE", "IQR_comp_u", "z_CAPE_rt"], y_1step=None, h_steps=2)

    # Right-Tail Spread Placebo (Falsification test!)
    x_rts = ["RTS_u", "z_CAPE_rt", "RTS_x_zCAPE"] + controls
    add_spec("M3D_PLACEBO_RTS_12m_ret_zCAPE", df, "fwd_12m_log_tr_nom", x_rts, ["RTS_x_zCAPE", "RTS_u", "z_CAPE_rt"], y_1step="fwd_6m_log_tr_nom", h_steps=2)
    add_spec("M3D_PLACEBO_RTS_12m_mdd_zCAPE", df, "fwd_12m_maxdd_daily", x_rts, ["RTS_x_zCAPE", "RTS_u", "z_CAPE_rt"], y_1step=None, h_steps=2)

    out_path = OUT_TABLES / "framework3_qlp_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Framework 3 QLP results -> {out_path}")


if __name__ == "__main__":
    main()
