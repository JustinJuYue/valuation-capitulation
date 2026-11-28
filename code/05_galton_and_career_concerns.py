#!/usr/bin/env python3
"""
05_galton_and_career_concerns.py
==============================================================================
Model Frameworks 1 & 2 for:
"Valuation Capitulation: Forecast Revisions, Consensus Compression, and Equity Market Fragility"
(As of November 28, 2026)

FRAMEWORK 1: Galton's Fallacy Identification
  1A. 20,000-trial calibrated Monte Carlo (baseline N=16, rho=0.64 + 4x4 grid
      over N in {12,16,30,50} and rho in {0.30,0.50,0.64,0.80} + power under H1)
      comparing BC_ln_naive, BC_IV (t-2 lagged rank), and BC_EB (Empirical Bayes).
  1B. 74-Year Philadelphia Fed Livingston Survey empirical verification
      (145 semiannual waves, 1952:H2-2026:H1, excluding structural break waves
      1957-06-01, 1990-06-01, and 2006-06-01 for CPAT/VCI), including
      forecaster-level panel OLS vs. t-2 2SLS IV regressions with Wave FE
      and two-way clustered SEs.
  1C. Full Econometric Audit of the 2008 & 2019-2026 Named Wall Street
      Strategist Panel (exact log decompositions, permutation & bootstrap tests)
      and direct Sell-Side vs. Buy-Side (Dahlquist & Ibert 2026 JFE) divergence.

FRAMEWORK 2: 74-Year Livingston Career-Concern Difference-in-Differences
  2A. Individual-level DiD comparing Investment Banking (I) vs. Academic (A),
      and Financial (I+B) vs. Non-Sell-Side (A+G+F+L), across full sample
      (1952-2026) and clean affiliation-tracking era (1981:H2-2026:H1), with
      Wave FE and Forecaster+Wave Two-Way FE and Cameron-Gelbach-Miller (2011)
      two-way clustered SEs.
  2B. Wave-level dispersion compression by affiliation (LTS_IB vs LTS_ACAD,
      IQR_IB vs IQR_ACAD, FIN vs ACAD) during High-CAPE rallies with HAC SEs.

Outputs:
  - output/tables/framework1_2_results.json
  - Summary console report for full transparency.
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

warnings.filterwarnings("ignore")

ROOT = Path("/Users/JustinJu/Downloads/Market_behaviour_Essay")
DATA_PROC = ROOT / "data" / "processed"
OUT_TABLES = ROOT / "output" / "tables"
OUT_TABLES.mkdir(parents=True, exist_ok=True)

SEED = 20261128


# =============================================================================
# UTILITY FUNCTIONS: EXACT TWO-WAY CLUSTERED OLS, 2SLS IV, HAC SEs
# =============================================================================

def nw_mean_test(series: pd.Series, lags: int = 4) -> dict:
    """Mean, median, SD, OLS & Newey-West HAC SE/t/p, fraction positive."""
    s = pd.Series(series).dropna().astype(float)
    n = len(s)
    if n < 3:
        return {"n": int(n), "mean": np.nan}
    x = np.ones((n, 1))
    res_ols = sm.OLS(s.values, x).fit()
    res_hac = sm.OLS(s.values, x).fit(cov_type="HAC", cov_kwds={"maxlags": min(lags, max(1, n // 4))})
    mean_v = float(s.mean())
    med_v = float(s.median())
    sd_v = float(s.std(ddof=1))
    se_ols = float(res_ols.bse[0])
    t_ols = float(res_ols.tvalues[0])
    p_ols = float(res_ols.pvalues[0])
    se_hac = float(res_hac.bse[0])
    t_hac = float(res_hac.tvalues[0])
    p_hac = float(res_hac.pvalues[0])
    frac_pos = float((s > 0).mean())
    return {
        "n": int(n),
        "mean": mean_v,
        "median": med_v,
        "sd": sd_v,
        "se_ols": se_ols,
        "t_ols": t_ols,
        "p_ols": p_ols,
        "se_hac": se_hac,
        "t_hac": t_hac,
        "p_hac": p_hac,
        "frac_pos": frac_pos,
    }


def _cluster_meat(X: np.ndarray, e: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute sum_g (X_g' e_g)(X_g' e_g)' and number of clusters G."""
    # Fast vectorized grouping via factorize + bincount / add.at
    codes, uniques = pd.factorize(clusters)
    G = len(uniques)
    k = X.shape[1]
    Xe = X * e[:, None]
    S = np.zeros((G, k), dtype=np.float64)
    np.add.at(S, codes, Xe)
    meat = S.T @ S
    return meat, G


def panel_fe_ols(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    fe_cols: list[str],
    cluster_cols: list[str],
) -> dict:
    """
    Exact OLS with categorical fixed effects (projected out via Frisch-Waugh-Lovell
    using exact dummy matrix QR/lstsq) and one-way or two-way Cameron-Gelbach-Miller (2011)
    clustered standard errors.
    """
    needed = list(dict.fromkeys([y_col] + x_cols + fe_cols + cluster_cols))
    sub = df[needed].dropna().copy()
    n = len(sub)
    if n < 20:
        return {"n": int(n), "error": "Insufficient observations"}

    # Build FE dummy matrix (drop first category for each FE beyond first to avoid exact collinearity)
    y = sub[y_col].astype(float).values
    X_raw = sub[x_cols].astype(float).values

    fe_blocks = []
    for idx_f, fc in enumerate(fe_cols):
        dum = pd.get_dummies(sub[fc], drop_first=(idx_f > 0), dtype=float).values
        fe_blocks.append(dum)

    if fe_blocks:
        D = np.hstack(fe_blocks)
        # Project y and X_raw onto orthogonal complement of col(D) using SVD/lstsq
        # Exact rank of D
        Q, R = np.linalg.qr(D, mode="reduced")
        # Handle any rank deficiency in D cleanly
        diag_r = np.abs(np.diag(R))
        rank_D = int(np.sum(diag_r > 1e-10 * (diag_r.max() if len(diag_r) else 1.0)))
        if rank_D < D.shape[1]:
            U, s_vals, _ = np.linalg.svd(D, full_matrices=False)
            keep = s_vals > 1e-10 * s_vals[0]
            Q = U[:, keep]
            rank_D = int(keep.sum())
        y_tilde = y - Q @ (Q.T @ y)
        X_tilde = X_raw - Q @ (Q.T @ X_raw)
    else:
        rank_D = 1
        y_tilde = y - y.mean()
        X_tilde = X_raw - X_raw.mean(axis=0, keepdims=True)

    # Check collinearity of X_tilde (e.g., time-invariant regressor absorbed by forecaster FE)
    col_norms = np.linalg.norm(X_tilde, axis=0)
    keep_x = col_norms > 1e-8
    kept_names = [x_cols[j] for j in range(len(x_cols)) if keep_x[j]]
    X_use = X_tilde[:, keep_x]
    k = X_use.shape[1]
    if k == 0:
        return {"n": int(n), "error": "All regressors absorbed by fixed effects"}

    XtX_inv = np.linalg.pinv(X_use.T @ X_use)
    beta = XtX_inv @ (X_use.T @ y_tilde)
    e = y_tilde - X_use @ beta

    # Total R^2 (including FE) and within R^2
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ss_res = float(np.sum(e ** 2))
    ss_within = float(np.sum(y_tilde ** 2))
    r2_total = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    r2_within = 1.0 - ss_res / ss_within if ss_within > 0 else np.nan

    # Degrees of freedom for small-sample correction
    dof_resid = max(1, n - rank_D - k)

    # Clustered variance (1-way or 2-way CGM 2011)
    if len(cluster_cols) == 1:
        c1 = sub[cluster_cols[0]].values
        meat1, G1 = _cluster_meat(X_use, e, c1)
        scale1 = (G1 / max(1, G1 - 1)) * ((n - 1) / dof_resid)
        V = scale1 * (XtX_inv @ meat1 @ XtX_inv)
        G_min = G1
        cluster_counts = {cluster_cols[0]: int(G1)}
    elif len(cluster_cols) == 2:
        c1 = sub[cluster_cols[0]].values
        c2 = sub[cluster_cols[1]].values
        c12 = sub[cluster_cols[0]].astype(str) + "__" + sub[cluster_cols[1]].astype(str)
        meat1, G1 = _cluster_meat(X_use, e, c1)
        meat2, G2 = _cluster_meat(X_use, e, c2)
        meat12, G12 = _cluster_meat(X_use, e, c12.values)
        # Standard CGM small-sample adjustment
        s1 = G1 / max(1, G1 - 1)
        s2 = G2 / max(1, G2 - 1)
        s12 = G12 / max(1, G12 - 1)
        adj = (n - 1) / dof_resid
        V = adj * XtX_inv @ (s1 * meat1 + s2 * meat2 - s12 * meat12) @ XtX_inv
        # Ensure PSD (Cameron-Gelbach-Miller eigenvalue truncation if finite-sample negative)
        eigvals, eigvecs = np.linalg.eigh(V)
        if np.any(eigvals < 0):
            V_psd = eigvecs @ np.diag(np.maximum(eigvals, 1e-16)) @ eigvecs.T
            V = V_psd
        G_min = min(G1, G2)
        cluster_counts = {cluster_cols[0]: int(G1), cluster_cols[1]: int(G2)}
    else:
        s2_hom = ss_res / dof_resid
        V = s2_hom * XtX_inv
        G_min = dof_resid
        cluster_counts = {}

    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    t_vals = np.where(se > 0, beta / se, np.nan)
    df_t = max(1, G_min - 1)
    p_vals = [float(2.0 * stats.t.sf(abs(tv), df=df_t)) if np.isfinite(tv) else np.nan for tv in t_vals]

    out_params = {}
    for j, name in enumerate(kept_names):
        out_params[name] = {
            "coef": float(beta[j]),
            "se": float(se[j]),
            "t": float(t_vals[j]),
            "p": float(p_vals[j]),
        }

    return {
        "n": int(n),
        "rank_fe": int(rank_D),
        "df_t": int(df_t),
        "clusters": cluster_counts,
        "r2_total": float(r2_total),
        "r2_within": float(r2_within),
        "params": out_params,
    }


def panel_fe_iv_2sls(
    df: pd.DataFrame,
    y_col: str,
    endog_col: str,
    instr_col: str,
    fe_col: str,
    cluster_cols: list[str],
) -> dict:
    """
    Exact 2SLS with 1-way wave fixed effects (within-wave demeaning) and
    one-way or two-way clustered standard errors + first-stage F-stat.
    """
    needed = list(dict.fromkeys([y_col, endog_col, instr_col, fe_col] + cluster_cols))
    sub = df[needed].dropna().copy()
    n = len(sub)
    if n < 30:
        return {"n": int(n), "error": "Insufficient obs"}

    # Exact within-wave demeaning
    grp = sub.groupby(fe_col)
    y = (sub[y_col] - grp[y_col].transform("mean")).astype(float).values
    x = (sub[endog_col] - grp[endog_col].transform("mean")).astype(float).values
    z = (sub[instr_col] - grp[instr_col].transform("mean")).astype(float).values
    n_fe = int(sub[fe_col].nunique())

    # First stage: x on z
    pi_hat = float((z @ x) / (z @ z))
    x_hat = pi_hat * z
    v_fs = x - x_hat

    # Reduced form: y on z
    rf_hat = float((z @ y) / (z @ z))
    e_rf = y - rf_hat * z

    # 2SLS: beta = (z' y) / (z' x)
    beta_iv = float((z @ y) / (z @ x))
    u_iv = y - beta_iv * x  # Structural residual using actual x (NOT x_hat!)

    # Clustered SE helper for single demeaned regressor
    def _clustered_se_1d(reg: np.ndarray, resid: np.ndarray, denom: float) -> tuple[float, int]:
        dof = max(1, n - n_fe - 1)
        R_mat = reg[:, None]
        if len(cluster_cols) == 1:
            meat1, G1 = _cluster_meat(R_mat, resid, sub[cluster_cols[0]].values)
            var_v = (G1 / max(1, G1 - 1)) * ((n - 1) / dof) * float(meat1[0, 0]) / (denom ** 2)
            return math.sqrt(max(var_v, 0.0)), G1
        else:
            c1 = sub[cluster_cols[0]].values
            c2 = sub[cluster_cols[1]].values
            c12 = (sub[cluster_cols[0]].astype(str) + "__" + sub[cluster_cols[1]].astype(str)).values
            m1, G1 = _cluster_meat(R_mat, resid, c1)
            m2, G2 = _cluster_meat(R_mat, resid, c2)
            m12, G12 = _cluster_meat(R_mat, resid, c12)
            adj = (n - 1) / dof
            meat = (G1 / max(1, G1 - 1)) * m1[0, 0] + (G2 / max(1, G2 - 1)) * m2[0, 0] - (G12 / max(1, G12 - 1)) * m12[0, 0]
            var_v = adj * max(float(meat), 1e-16) / (denom ** 2)
            return math.sqrt(var_v), min(G1, G2)

    se_fs, G_min = _clustered_se_1d(z, v_fs, float(z @ z))
    t_fs = pi_hat / se_fs if se_fs > 0 else np.nan
    F_fs = t_fs ** 2

    se_rf, _ = _clustered_se_1d(z, e_rf, float(z @ z))
    t_rf = rf_hat / se_rf if se_rf > 0 else np.nan
    p_rf = float(2.0 * stats.t.sf(abs(t_rf), df=max(1, G_min - 1)))

    # 2SLS SE: (z'x)^(-1) * Var(z' u_iv) * (z'x)^(-1)
    se_iv, _ = _clustered_se_1d(z, u_iv, float(z @ x))
    t_iv = beta_iv / se_iv if se_iv > 0 else np.nan
    p_iv = float(2.0 * stats.t.sf(abs(t_iv), df=max(1, G_min - 1)))

    # Also compute exact OLS on the SAME sample for direct comparison
    beta_ols = float((x @ y) / (x @ x))
    u_ols = y - beta_ols * x
    se_ols, _ = _clustered_se_1d(x, u_ols, float(x @ x))
    t_ols = beta_ols / se_ols if se_ols > 0 else np.nan
    p_ols = float(2.0 * stats.t.sf(abs(t_ols), df=max(1, G_min - 1)))

    return {
        "n": int(n),
        "n_waves": int(n_fe),
        "G_min": int(G_min),
        "first_stage_coef": float(pi_hat),
        "first_stage_se": float(se_fs),
        "first_stage_F": float(F_fs),
        "reduced_form_coef": float(rf_hat),
        "reduced_form_se": float(se_rf),
        "reduced_form_t": float(t_rf),
        "reduced_form_p": float(p_rf),
        "iv_beta": float(beta_iv),
        "iv_se": float(se_iv),
        "iv_t": float(t_iv),
        "iv_p": float(p_iv),
        "ols_same_sample_beta": float(beta_ols),
        "ols_same_sample_se": float(se_ols),
        "ols_same_sample_t": float(t_ols),
        "ols_same_sample_p": float(p_ols),
        "implied_rho_ols": float(1.0 + beta_ols),
    }


# =============================================================================
# PART 1A: GALTON'S FALLACY MONTE CARLO (20,000 TRIALS + SENSITIVITY GRID)
# =============================================================================

def run_galton_mc_cell(
    N: int,
    rho: float,
    sigma_y: float = 0.05,
    n_trials: int = 20000,
    convergence_gamma: float = 0.0,
    rng: np.random.Generator = None,
) -> dict:
    """
    Vectorized Monte Carlo of BC_ln_naive, BC_IV (t-2 sort), and BC_EB.
    DGP:
      y_{i,t-2} = mu_i + eps_{i,t-2}
      y_{i,t-1} = mu_i + eps_{i,t-1}
      y_{i,t}   = (1 - gamma) * mu_i + eps_{i,t}
    Under H0 (gamma=0), true convergence = 0.
    Under H1 (gamma>0), persistent beliefs converge by fraction gamma toward consensus.
    """
    if rng is None:
        rng = np.random.default_rng(SEED)

    sigma_mu = sigma_y * math.sqrt(rho)
    sigma_eps = sigma_y * math.sqrt(1.0 - rho)
    q = max(2, N // 4)  # exact bottom & top quartile counts

    mu = rng.normal(0.0, sigma_mu, size=(n_trials, N))
    e_m2 = rng.normal(0.0, sigma_eps, size=(n_trials, N))
    e_m1 = rng.normal(0.0, sigma_eps, size=(n_trials, N))
    e_0 = rng.normal(0.0, sigma_eps, size=(n_trials, N))

    y_m2 = mu + e_m2
    y_m1 = mu + e_m1
    y_0 = (1.0 - convergence_gamma) * mu + e_0

    # Demean within each cross-section
    y_m2_dm = y_m2 - y_m2.mean(axis=1, keepdims=True)
    y_m1_dm = y_m1 - y_m1.mean(axis=1, keepdims=True)
    dln = y_0 - y_m1  # revision from t-1 to t

    # Estimate pooled rho_hat across all trials (as in panel estimation)
    cov_pool = np.mean(np.sum(y_m1_dm * y_m2_dm, axis=1) / (N - 1))
    var_pool = np.mean(np.sum(y_m2_dm ** 2, axis=1) / (N - 1))
    rho_hat_pool = float(cov_pool / var_pool)

    # EB-adjusted revisions: dln + (1 - rho_hat) * y_{t-1, dm}
    dln_eb_exact = dln + (1.0 - rho) * y_m1_dm
    dln_eb_pool = dln + (1.0 - rho_hat_pool) * y_m1_dm

    # Sort indices for t-1 (naive & EB) and t-2 (IV)
    idx_m1 = np.argsort(y_m1_dm, axis=1)
    idx_m2 = np.argsort(y_m2_dm, axis=1)

    rows = np.arange(n_trials)[:, None]
    q1_m1 = idx_m1[:, :q]
    q4_m1 = idx_m1[:, -q:]
    q1_m2 = idx_m2[:, :q]
    q4_m2 = idx_m2[:, -q:]

    def _stats_from_groups(vals: np.ndarray, g1: np.ndarray, g4: np.ndarray, true_val: float = 0.0) -> dict:
        v1 = vals[rows, g1]
        v4 = vals[rows, g4]
        m1 = v1.mean(axis=1)
        m4 = v4.mean(axis=1)
        diff = m1 - m4  # in decimal; convert to pp (*100)
        # Cross-sectional Welch t-stat within each trial (testing H0: diff = 0)
        s1 = v1.var(axis=1, ddof=1)
        s4 = v4.var(axis=1, ddof=1)
        se_diff = np.sqrt((s1 + s4) / q)
        t_stat = np.where(se_diff > 0, diff / se_diff, 0.0)
        # Welch df approx 2*(q-1)
        df_w = 2 * (q - 1)
        t_crit_2s = stats.t.ppf(0.975, df=df_w)
        t_crit_1s = stats.t.ppf(0.95, df=df_w)
        # Exact theoretical finite-sample order-stat factor omega_N = E[Z_{(top)} - Z_{(bot)}]
        return {
            "mean_pp": float(diff.mean() * 100.0),
            "bias_pp": float((diff.mean() - true_val) * 100.0),
            "sd_pp": float(diff.std(ddof=1) * 100.0),
            "rmse_pp": float(np.sqrt(np.mean((diff - true_val) ** 2)) * 100.0),
            "frac_pos_pct": float((diff > 0).mean() * 100.0),
            "type1_5pct_twosided_pct": float((np.abs(t_stat) > t_crit_2s).mean() * 100.0),
            "type1_5pct_onesided_pos_pct": float((t_stat > t_crit_1s).mean() * 100.0),
        }

    # Exact analytical order-stat expectation of standard normal top-q minus bottom-q mean
    # Compute via exact expected normal order statistics approximation (or high-precision MC)
    z_std = rng.standard_normal((50000, N))
    z_sorted = np.sort(z_std, axis=1)
    omega_N = float((z_sorted[:, -q:].mean(axis=1) - z_sorted[:, :q].mean(axis=1)).mean())
    analytical_bias_naive_pp = float((1.0 - rho) * sigma_y * omega_N * 100.0)
    # True target convergence under H1 for IV/EB (sorted on mu_i vs y_{t-1})
    true_h1_pp = float(convergence_gamma * rho * sigma_y * omega_N * 100.0)

    return {
        "N": int(N),
        "q": int(q),
        "rho": float(rho),
        "sigma_y_pp": float(sigma_y * 100.0),
        "sigma_mu_pp": float(sigma_mu * 100.0),
        "sigma_eps_pp": float(sigma_eps * 100.0),
        "convergence_gamma": float(convergence_gamma),
        "n_trials": int(n_trials),
        "omega_N": omega_N,
        "analytical_naive_bias_pp": analytical_bias_naive_pp,
        "true_H1_target_pp": true_h1_pp,
        "rho_hat_pool": rho_hat_pool,
        "BC_ln_naive": _stats_from_groups(dln, q1_m1, q4_m1, true_val=true_h1_pp / 100.0),
        "BC_IV": _stats_from_groups(dln, q1_m2, q4_m2, true_val=true_h1_pp / 100.0),
        "BC_EB_exact": _stats_from_groups(dln_eb_exact, q1_m1, q4_m1, true_val=true_h1_pp / 100.0),
        "BC_EB_pooled": _stats_from_groups(dln_eb_pool, q1_m1, q4_m1, true_val=true_h1_pp / 100.0),
    }


def run_framework_1a_mc() -> dict:
    print("\n" + "=" * 78)
    print("FRAMEWORK 1A: GALTON'S FALLACY MONTE CARLO (20,000 TRIALS + 4x4 GRID)")
    print("=" * 78)
    rng = np.random.default_rng(SEED)

    # Baseline N=16, sigma_mu=4%, sigma_eps=3% (rho=0.64, sigma_y=5%)
    baseline_h0 = run_galton_mc_cell(N=16, rho=0.64, sigma_y=0.05, n_trials=20000, convergence_gamma=0.0, rng=rng)
    # Power under H1: gamma = 0.35 genuine convergence
    baseline_h1 = run_galton_mc_cell(N=16, rho=0.64, sigma_y=0.05, n_trials=20000, convergence_gamma=0.35, rng=rng)

    print(f"Baseline H0 (N=16, rho=0.64, sigma_y=5%, 20,000 trials):")
    print(f"  Analytical Galton Bias = +{baseline_h0['analytical_naive_bias_pp']:.2f} pp (omega_16 = {baseline_h0['omega_N']:.4f})")
    for k in ["BC_ln_naive", "BC_IV", "BC_EB_exact", "BC_EB_pooled"]:
        st = baseline_h0[k]
        print(f"  {k:14s}: Mean={st['mean_pp']:+6.2f} pp | SD={st['sd_pp']:5.2f} | RMSE={st['rmse_pp']:5.2f} | "
              f"Pos={st['frac_pos_pct']:5.1f}% | TypeI(5%,2s)={st['type1_5pct_twosided_pct']:5.2f}% | TypeI(5%,1s+)={st['type1_5pct_onesided_pos_pct']:5.2f}%")

    print(f"\nPower under H1 (gamma=0.35 genuine convergence, true effect={baseline_h1['true_H1_target_pp']:+.2f} pp):")
    for k in ["BC_ln_naive", "BC_IV", "BC_EB_exact", "BC_EB_pooled"]:
        st = baseline_h1[k]
        print(f"  {k:14s}: Mean={st['mean_pp']:+6.2f} pp | Bias={st['bias_pp']:+6.2f} | SD={st['sd_pp']:5.2f} | "
              f"Pos={st['frac_pos_pct']:5.1f}% | Reject(5%,1s+)={st['type1_5pct_onesided_pos_pct']:5.2f}%")

    # Sensitivity grid: N in {12, 16, 30, 50} x rho in {0.30, 0.50, 0.64, 0.80}
    grid_rows = []
    for N_val in [12, 16, 30, 50]:
        for rho_val in [0.30, 0.50, 0.64, 0.80]:
            cell = run_galton_mc_cell(N=N_val, rho=rho_val, sigma_y=0.05, n_trials=20000, convergence_gamma=0.0, rng=rng)
            grid_rows.append(cell)
            print(
                f"  Grid N={N_val:2d}, rho={rho_val:.2f}: "
                f"Naive={cell['BC_ln_naive']['mean_pp']:+5.2f}pp (Pos={cell['BC_ln_naive']['frac_pos_pct']:5.1f}%, T1_2s={cell['BC_ln_naive']['type1_5pct_twosided_pct']:5.1f}%) | "
                f"IV={cell['BC_IV']['mean_pp']:+5.2f}pp (RMSE={cell['BC_IV']['rmse_pp']:4.2f}, T1_2s={cell['BC_IV']['type1_5pct_twosided_pct']:4.1f}%) | "
                f"EB={cell['BC_EB_pooled']['mean_pp']:+5.2f}pp (RMSE={cell['BC_EB_pooled']['rmse_pp']:4.2f}, T1_2s={cell['BC_EB_pooled']['type1_5pct_twosided_pct']:4.1f}%)"
            )

    return {
        "baseline_H0": baseline_h0,
        "baseline_H1_gamma35": baseline_h1,
        "sensitivity_grid": grid_rows,
    }


# =============================================================================
# PART 1B: 74-YEAR LIVINGSTON GALTON EMPIRICAL AUDIT + FORECASTER PANEL IV
# =============================================================================

def run_framework_1b_livingston(mp: pd.DataFrame, ind: pd.DataFrame) -> dict:
    print("\n" + "=" * 78)
    print("FRAMEWORK 1B: 74-YEAR LIVINGSTON GALTON VERIFICATION & PANEL 2SLS IV")
    print("=" * 78)

    # Wave-level summary (structural breaks already nulled in processed file, double-check explicitly)
    mp_sp = mp[mp["sp_level_break"] == 0].copy()
    mp_vci = mp[(mp["sp_level_break"] == 0) & (mp["cpat_level_break"] == 0)].copy()

    wave_metrics = {}
    metric_specs = [
        ("BC_ln_naive", mp_sp, "Fixed-target Naive BC"),
        ("BC_EB", mp_sp, "Fixed-target EB BC (full-sample rho)"),
        ("BC_EB_rt", mp_sp, "Fixed-target EB BC (strictly causal rt rho)"),
        ("BC_IV", mp_sp, "Fixed-target t-2 IV BC"),
        ("BC_ln_naive_12m", mp_sp, "Constant-horizon 12M Naive BC"),
        ("BC_EB_12m", mp_sp, "Constant-horizon 12M EB BC"),
        ("BC_EB_12m_rt", mp_sp, "Constant-horizon 12M EB BC (rt)"),
        ("BC_IV_12m", mp_sp, "Constant-horizon 12M t-2 IV BC"),
        ("VCI", mp_vci, "Fixed-target Naive VCI (1971-2025)"),
        ("VCI_EB", mp_vci, "Fixed-target EB VCI"),
        ("VCI_EB_rt", mp_vci, "Fixed-target EB VCI (rt)"),
        ("VCI_IV", mp_vci, "Fixed-target t-2 IV VCI"),
        ("VCI_12m", mp_vci, "Constant-horizon 12M Naive VCI"),
        ("VCI_EB_12m", mp_vci, "Constant-horizon 12M EB VCI"),
        ("VCI_IV_12m", mp_vci, "Constant-horizon 12M t-2 IV VCI"),
    ]

    for col, frame, label in metric_specs:
        st = nw_mean_test(frame[col] * 100.0, lags=4)  # report in percentage points!
        st["label"] = label
        wave_metrics[col] = st
        print(
            f"  {col:18s} (N={st['n']:3d}): Mean={st['mean']:+6.2f} pp | Med={st['median']:+6.2f} | "
            f"SD={st['sd']:5.2f} | t_HAC={st['t_hac']:+6.2f} (p={st['p_hac']:.4f}) | Pos={st['frac_pos']*100:5.1f}%"
        )

    # Individual forecaster-level panel regressions (OLS vs t-2 IV 2SLS)
    ind_clean = ind[(ind["sp_level_break"] == 0) & (ind["keypunch_outlier_flag"] == 0)].copy()
    ind_pe = ind_clean[ind_clean["cpat_level_break"] == 0].copy()

    # 1. Fixed-target dln_T_fixed on lag_y_12m (Full OLS + 2SLS on t-2 IV sample)
    ols_fixed_full = panel_fe_ols(
        ind_clean, "dln_T_fixed", ["lag_y_12m"], ["survey_date"], ["forecaster_id", "survey_date"]
    )
    ols_fixed_fclust = panel_fe_ols(
        ind_clean, "dln_T_fixed", ["lag_y_12m"], ["survey_date"], ["forecaster_id"]
    )
    iv_fixed = panel_fe_iv_2sls(
        ind_clean, "dln_T_fixed", "lag_y_12m", "lag2_y_12m", "survey_date", ["forecaster_id", "survey_date"]
    )

    # 2. Constant-horizon dln_T_12m on lag_y_12m
    ols_12m_full = panel_fe_ols(
        ind_clean, "dln_T_12m", ["lag_y_12m"], ["survey_date"], ["forecaster_id", "survey_date"]
    )
    iv_12m = panel_fe_iv_2sls(
        ind_clean, "dln_T_12m", "lag_y_12m", "lag2_y_12m", "survey_date", ["forecaster_id", "survey_date"]
    )

    # 3. Valuation multiple revision dln_pe_fixed on lag_y_mult_12m (instrumented by lag2_y_mult_12m)
    ols_pe_full = panel_fe_ols(
        ind_pe, "dln_pe_fixed", ["lag_y_mult_12m"], ["survey_date"], ["forecaster_id", "survey_date"]
    )
    iv_pe = panel_fe_iv_2sls(
        ind_pe, "dln_pe_fixed", "lag_y_mult_12m", "lag2_y_mult_12m", "survey_date", ["forecaster_id", "survey_date"]
    )

    # 4. Also post-1990 SPIF S&P 500 subsample check
    ind_90 = ind_clean[ind_clean["survey_date"] >= "1990-12-01"].copy()
    ols_fixed_90 = panel_fe_ols(
        ind_90, "dln_T_fixed", ["lag_y_12m"], ["survey_date"], ["forecaster_id", "survey_date"]
    )
    iv_fixed_90 = panel_fe_iv_2sls(
        ind_90, "dln_T_fixed", "lag_y_12m", "lag2_y_12m", "survey_date", ["forecaster_id", "survey_date"]
    )

    print("\n  --- Individual Forecaster Panel: OLS vs. t-2 2SLS IV (Wave FE, Two-Way Clustered SEs) ---")
    b_ols = ols_fixed_full["params"]["lag_y_12m"]
    print(f"  Fixed-target OLS (N={ols_fixed_full['n']}): beta={b_ols['coef']:+.4f} (SE={b_ols['se']:.4f}, t={b_ols['t']:+.2f}, p={b_ols['p']:.4e}) -> rho_hat={1+b_ols['coef']:.4f}")
    print(f"  Fixed-target IV  (N={iv_fixed['n']}, F_1st={iv_fixed['first_stage_F']:.1f}): beta_IV={iv_fixed['iv_beta']:+.4f} (SE={iv_fixed['iv_se']:.4f}, t={iv_fixed['iv_t']:+.2f}, p={iv_fixed['iv_p']:.4f}) [Same-sample OLS={iv_fixed['ols_same_sample_beta']:+.4f}]")
    b12 = ols_12m_full["params"]["lag_y_12m"]
    print(f"  Const-12M    OLS (N={ols_12m_full['n']}): beta={b12['coef']:+.4f} (SE={b12['se']:.4f}, t={b12['t']:+.2f}, p={b12['p']:.4e}) -> rho_hat={1+b12['coef']:.4f}")
    print(f"  Const-12M    IV  (N={iv_12m['n']}, F_1st={iv_12m['first_stage_F']:.1f}): beta_IV={iv_12m['iv_beta']:+.4f} (SE={iv_12m['iv_se']:.4f}, t={iv_12m['iv_t']:+.2f}, p={iv_12m['iv_p']:.4f}) [Same-sample OLS={iv_12m['ols_same_sample_beta']:+.4f}]")
    bpe = ols_pe_full["params"]["lag_y_mult_12m"]
    print(f"  dln(P/E)     OLS (N={ols_pe_full['n']}): beta={bpe['coef']:+.4f} (SE={bpe['se']:.4f}, t={bpe['t']:+.2f}, p={bpe['p']:.4e}) -> rho_pe={1+bpe['coef']:.4f}")
    print(f"  dln(P/E)     IV  (N={iv_pe['n']}, F_1st={iv_pe['first_stage_F']:.1f}): beta_IV={iv_pe['iv_beta']:+.4f} (SE={iv_pe['iv_se']:.4f}, t={iv_pe['iv_t']:+.2f}, p={iv_pe['iv_p']:.4f})")
    print(f"  Post-1990    OLS (N={ols_fixed_90['n']}): beta={ols_fixed_90['params']['lag_y_12m']['coef']:+.4f} -> rho_hat={1+ols_fixed_90['params']['lag_y_12m']['coef']:.4f} | IV (N={iv_fixed_90['n']}, F={iv_fixed_90['first_stage_F']:.1f}): beta_IV={iv_fixed_90['iv_beta']:+.4f} (p={iv_fixed_90['iv_p']:.4f})")

    # Horizon-shrinking dispersion ratio: SD_ln_6m / SD_ln_12m across 149 waves
    horiz_ratio = (mp["SD_ln_6m"] / mp["SD_ln_12m"]).dropna()
    horiz_iqr_ratio = (mp["IQR_over_Med_6m"] / mp["IQR_over_Med_12m"]).dropna()
    print(f"  Horizon-shrinking check (149 waves): mean SD_6m/SD_12m = {horiz_ratio.mean():.4f} (median {horiz_ratio.median():.4f}), IQR_6m/IQR_12m = {horiz_iqr_ratio.mean():.4f}")

    return {
        "wave_level_galton": wave_metrics,
        "horizon_shrinking_ratio": {
            "n_waves": int(len(horiz_ratio)),
            "sd_6m_over_12m_mean": float(horiz_ratio.mean()),
            "sd_6m_over_12m_median": float(horiz_ratio.median()),
            "iqr_6m_over_12m_mean": float(horiz_iqr_ratio.mean()),
        },
        "panel_regs": {
            "fixed_target_ols_twoway": ols_fixed_full,
            "fixed_target_ols_forecaster_cluster": ols_fixed_fclust,
            "fixed_target_iv_2sls": iv_fixed,
            "const_12m_ols_twoway": ols_12m_full,
            "const_12m_iv_2sls": iv_12m,
            "dln_pe_ols_twoway": ols_pe_full,
            "dln_pe_iv_2sls": iv_pe,
            "post1990_fixed_ols": ols_fixed_90,
            "post1990_fixed_iv": iv_fixed_90,
        },
    }


# =============================================================================
# PART 1C: WALL STREET PANEL AUDIT + DAHLQUIST-IBERT BUY-SIDE DIVERGENCE
# =============================================================================

def run_framework_1c_ws_and_buyside() -> dict:
    print("\n" + "=" * 78)
    print("FRAMEWORK 1C: WALL STREET STRATEGIST PANEL AUDIT & BUY-SIDE DIVERGENCE")
    print("=" * 78)
    ws_coh = pd.read_csv(DATA_PROC / "ws_strategist_cohorts.csv")
    ws_cases = pd.read_csv(DATA_PROC / "ws_strategist_cases.csv")
    di_dec = pd.read_csv(DATA_PROC / "dahlquist_ibert_decomp_panel.csv")
    di_sum = pd.read_csv(DATA_PROC / "dahlquist_ibert_summary.csv")

    # 1. Exact decomposition verification on ws_strategist_cases
    max_resid = float(ws_cases["identity_residual"].abs().max())
    cases_2021 = ws_cases[ws_cases["year"] == 2021]["dln_PE_exact"].values * 100.0
    cases_2024 = ws_cases[ws_cases["year"] == 2024]["dln_PE_exact"].values * 100.0
    cases_2021_eps = ws_cases[ws_cases["year"] == 2021]["dln_EPS_exact"].values * 100.0
    cases_2024_eps = ws_cases[ws_cases["year"] == 2024]["dln_EPS_exact"].values * 100.0

    # Exact permutation test on named cases (2024 vs 2021: 5 vs 3 -> C(8,3)=56 exact permutations!)
    combined = np.concatenate([cases_2024, cases_2021])
    obs_diff = float(cases_2024.mean() - cases_2021.mean())
    from itertools import combinations
    perm_diffs = []
    n_tot = len(combined)
    idx_all = set(range(n_tot))
    for grp24 in combinations(range(n_tot), len(cases_2024)):
        grp21 = list(idx_all - set(grp24))
        perm_diffs.append(combined[list(grp24)].mean() - combined[grp21].mean())
    perm_diffs = np.array(perm_diffs)
    exact_perm_p_2s = float(np.mean(np.abs(perm_diffs) >= abs(obs_diff) - 1e-12))
    exact_perm_p_1s = float(np.mean(perm_diffs >= obs_diff - 1e-12))
    welch_cases = stats.ttest_ind(cases_2024, cases_2021, equal_var=False)
    mwu_cases = stats.mannwhitneyu(cases_2024, cases_2021, alternative="two-sided")

    # Bootstrap CI (10,000 draws) on named cases 2024 - 2021 dln_PE
    rng = np.random.default_rng(SEED + 101)
    boot_diffs = [
        rng.choice(cases_2024, len(cases_2024), replace=True).mean()
        - rng.choice(cases_2021, len(cases_2021), replace=True).mean()
        for _ in range(10000)
    ]
    boot_ci = [float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))]

    # Cohort-level summary & correlations
    coh_records = ws_coh[
        ["cohort_id", "year", "matched_N", "eps_N", "med_target_T0", "med_target_T1",
         "iqr_over_med_T0", "iqr_over_med_T1", "lts_T0", "lts_T1",
         "mean_dln_eps", "mean_dln_pe", "naive_bc_ln", "eb_bc",
         "initial_cape", "subsequent_cy_ret", "subsequent_max_dd"]
    ].to_dict(orient="records")

    # 2. Dahlquist & Ibert (2026 JFE) Buy-Side Institutional Repricing Expectations
    di_annual = {}
    for yr in [2019, 2020, 2021, 2022, 2023, 2024]:
        sub_y = di_dec[di_dec["year"] == yr].dropna(subset=["Repricing"])
        rep = sub_y["Repricing"].values
        eg = sub_y["RealEarningsGrowth"].dropna().values
        eq = sub_y["US_Equity"].dropna().values
        t_rep = stats.ttest_1samp(rep, 0.0) if len(rep) >= 2 else (np.nan, np.nan)
        di_annual[str(yr)] = {
            "n_obs": int(len(rep)),
            "n_providers": int(sub_y["Provider"].nunique()),
            "repricing_mean_pct_yr": float(np.mean(rep)) if len(rep) else np.nan,
            "repricing_median_pct_yr": float(np.median(rep)) if len(rep) else np.nan,
            "repricing_sd_pct_yr": float(np.std(rep, ddof=1)) if len(rep) > 1 else np.nan,
            "repricing_min_pct_yr": float(np.min(rep)) if len(rep) else np.nan,
            "repricing_max_pct_yr": float(np.max(rep)) if len(rep) else np.nan,
            "frac_neg_repricing": float(np.mean(rep < 0)) if len(rep) else np.nan,
            "frac_pos_repricing": float(np.mean(rep > 0)) if len(rep) else np.nan,
            "t_vs_zero": float(t_rep[0]) if len(rep) >= 2 else np.nan,
            "p_vs_zero": float(t_rep[1]) if len(rep) >= 2 else np.nan,
            "real_eg_mean_pct_yr": float(np.mean(eg)) if len(eg) else np.nan,
            "us_equity_mean_pct_yr": float(np.mean(eq)) if len(eq) else np.nan,
        }

    # Direct Formal Contrast: 2024 Sell-Side Multiple Expansion vs 2024 Buy-Side Repricing
    di_2024_rep = di_dec[di_dec["year"] == 2024]["Repricing"].dropna().values  # %/yr (10Y horizon)
    di_2021_rep = di_dec[di_dec["year"] == 2021]["Repricing"].dropna().values
    # Compare 2024 buy-side repricing (mean -1.33%/yr, 0% positive) against 2024 Wall Street cohort mean (+7.62% 1Y) and named 2024 cases (+14.17%)
    ws_2024_cohort_pe = float(ws_coh.loc[ws_coh["cohort_id"] == "2024_bear_capitulation", "mean_dln_pe"].values[0] * 100.0)
    ws_2021_cohort_pe = float(ws_coh.loc[ws_coh["cohort_id"] == "2021_earnings_boom", "mean_dln_pe"].values[0] * 100.0)

    # Test 2024 buy-side vs 0 and vs 2024 sell-side named cases (exact Mann-Whitney & Welch t)
    t_ws24_vs_di24 = stats.ttest_ind(cases_2024, di_2024_rep, equal_var=False)
    mwu_ws24_vs_di24 = stats.mannwhitneyu(cases_2024, di_2024_rep, alternative="greater")
    # Also test 2024 buy-side 10-year cumulative expected repricing (~10 * annual) vs 0
    t_di24_vs_ws24_cohort = stats.ttest_1samp(di_2024_rep, ws_2024_cohort_pe)

    # Buy-side CMA countercyclicality over 1997-2023 (excl. 2024 single obs)
    di_97_23 = di_sum[(di_sum["year"] <= 2023) & (di_sum["cma_n_obs"] >= 3)].dropna(subset=["cma_eq_mean", "cma_cape_mean"])
    r_cma_cape = stats.pearsonr(di_97_23["cma_cape_mean"], di_97_23["cma_eq_mean"])
    di_disp = di_97_23.dropna(subset=["cma_eq_sd", "cma_cape_mean"])
    r_disp_cape = stats.pearsonr(di_disp["cma_cape_mean"], di_disp["cma_eq_sd"])
    # Also Repricing vs CAPE in full decomp panel (2011-2024)
    di_dec_yr = di_sum.dropna(subset=["repricing_mean", "cma_cape_mean"])
    r_rep_cape = stats.pearsonr(di_dec_yr["cma_cape_mean"], di_dec_yr["repricing_mean"]) if len(di_dec_yr) >= 4 else (np.nan, np.nan)

    print(f"  Wall Street Cases Exact Log Identity Max Residual: {max_resid:.2e}")
    print(f"  2024 Named Cases dln(P/E) mean = {cases_2024.mean():+.2f}% (N=5) vs 2021 Named Cases = {cases_2021.mean():+.2f}% (N=3)")
    print(f"    Diff = {obs_diff:+.2f} pp | Welch t={welch_cases.statistic:.2f} (p={welch_cases.pvalue:.4f}) | Exact Perm p(2s)={exact_perm_p_2s:.4f} (1s={exact_perm_p_1s:.4f}) | Boot 95% CI=[{boot_ci[0]:+.2f}, {boot_ci[1]:+.2f}]")
    print(f"  Cohort Table 1 Check: 2021 mean dln(P/E) = {ws_2021_cohort_pe:+.2f}%, 2024 mean dln(P/E) = {ws_2024_cohort_pe:+.2f}%")
    print(f"\n  --- BUY-SIDE vs SELL-SIDE DIVERGENCE (Dahlquist & Ibert 2026 JFE) ---")
    for yr in ["2019", "2020", "2021", "2022", "2023", "2024"]:
        d = di_annual[yr]
        print(f"    DI {yr} (N={d['n_obs']:2d}, {d['n_providers']:2d} inst): Repricing={d['repricing_mean_pct_yr']:+5.2f}%/yr (med {d['repricing_median_pct_yr']:+5.2f}%, SD {d['repricing_sd_pct_yr']:.2f}%), Neg={d['frac_neg_repricing']*100:5.1f}%, Pos={d['frac_pos_repricing']*100:4.1f}%, p(vs 0)={d['p_vs_zero']:.4f}")
    print(f"  2024 Divergence: Sell-Side Cohort dln(P/E) = +{ws_2024_cohort_pe:.2f}% (Named cases +{cases_2024.mean():.2f}%) vs Buy-Side Repricing = {di_2024_rep.mean():+.2f}%/yr ({np.mean(di_2024_rep < 0)*100:.1f}% negative, {np.mean(di_2024_rep > 0)*100:.1f}% positive!)")
    print(f"    Welch t(WS24 cases vs DI24) = {t_ws24_vs_di24.statistic:.2f} (p={t_ws24_vs_di24.pvalue:.4e}) | MWU p(1s)={mwu_ws24_vs_di24.pvalue:.5f}")
    print(f"  Buy-Side Countercyclicality (1997-2023, N={len(di_97_23)} yrs): corr(CAPE, CMA ExpRet) = {r_cma_cape[0]:+.3f} (p={r_cma_cape[1]:.4e}) | corr(CAPE, Repricing) = {r_rep_cape[0]:+.3f} (p={r_rep_cape[1]:.4f})")

    return {
        "ws_identity_max_residual": max_resid,
        "ws_cohorts": coh_records,
        "ws_cases_2024_vs_2021": {
            "mean_2024_dlnPE_pct": float(cases_2024.mean()),
            "mean_2021_dlnPE_pct": float(cases_2021.mean()),
            "mean_2024_dlnEPS_pct": float(cases_2024_eps.mean()),
            "mean_2021_dlnEPS_pct": float(cases_2021_eps.mean()),
            "diff_dlnPE_pp": obs_diff,
            "welch_t": float(welch_cases.statistic),
            "welch_p": float(welch_cases.pvalue),
            "mwu_p": float(mwu_cases.pvalue),
            "exact_perm_p_twosided": exact_perm_p_2s,
            "exact_perm_p_onesided": exact_perm_p_1s,
            "bootstrap_95ci_pp": boot_ci,
            "cohort_2024_dlnPE_pct": ws_2024_cohort_pe,
            "cohort_2021_dlnPE_pct": ws_2021_cohort_pe,
        },
        "dahlquist_ibert_annual": di_annual,
        "sellside_vs_buyside_2024": {
            "ws_2024_cohort_dlnPE_pct": ws_2024_cohort_pe,
            "ws_2024_cases_dlnPE_pct": float(cases_2024.mean()),
            "di_2024_repricing_mean_pct_yr": float(di_2024_rep.mean()),
            "di_2024_frac_neg": float(np.mean(di_2024_rep < 0)),
            "di_2024_frac_pos": float(np.mean(di_2024_rep > 0)),
            "welch_t_cases_vs_di24": float(t_ws24_vs_di24.statistic),
            "welch_p_cases_vs_di24": float(t_ws24_vs_di24.pvalue),
            "mwu_p_onesided": float(mwu_ws24_vs_di24.pvalue),
            "t_di24_vs_ws24_cohort": float(t_di24_vs_ws24_cohort.statistic),
            "p_di24_vs_ws24_cohort": float(t_di24_vs_ws24_cohort.pvalue),
            "buyside_countercyclical_r_cape_expret": float(r_cma_cape[0]),
            "buyside_countercyclical_p_cape_expret": float(r_cma_cape[1]),
            "buyside_r_cape_disp": float(r_disp_cape[0]),
            "buyside_p_cape_disp": float(r_disp_cape[1]),
            "buyside_r_cape_repricing": float(r_rep_cape[0]),
            "buyside_p_cape_repricing": float(r_rep_cape[1]),
        },
    }


# =============================================================================
# FRAMEWORK 2: 74-YEAR LIVINGSTON CAREER-CONCERN DIFFERENCE-IN-DIFFERENCES
# =============================================================================

def run_framework_2_career_did(mp: pd.DataFrame, ind: pd.DataFrame, sh: pd.DataFrame) -> dict:
    print("\n" + "=" * 78)
    print("FRAMEWORK 2: 74-YEAR LIVINGSTON CAREER-CONCERN DIFFERENCE-IN-DIFFERENCES")
    print("=" * 78)

    # Construct strictly causal clean expanding CAPE percentile from Shiller (valid non-null CAPE only!)
    sh_c = sh.copy()
    valid_c = sh_c["CAPE"].notna()
    sh_c.loc[valid_c, "CAPE_pctl_clean"] = (
        sh_c.loc[valid_c, "CAPE"]
        .expanding(min_periods=120)
        .apply(lambda x: (x <= x.iloc[-1]).mean() * 100.0, raw=False)
    )
    sh_c.loc[valid_c, "CAPE_mean_exp"] = sh_c.loc[valid_c, "CAPE"].expanding(min_periods=120).mean()
    sh_c.loc[valid_c, "CAPE_sd_exp"] = sh_c.loc[valid_c, "CAPE"].expanding(min_periods=120).std()
    sh_c["z_CAPE_rt"] = (sh_c["CAPE"] - sh_c["CAPE_mean_exp"]) / sh_c["CAPE_sd_exp"]
    sh_c["ln_CAPE"] = np.log(sh_c["CAPE"])

    mp_reg = mp.merge(
        sh_c[["date", "CAPE_pctl_clean", "z_CAPE_rt", "ln_CAPE"]],
        left_on="survey_date",
        right_on="date",
        how="left",
    )
    mp_reg["high_cape_p75"] = (mp_reg["CAPE_pctl_clean"] >= 75.0).astype(float)
    mp_reg["high_cape_p80"] = (mp_reg["CAPE_pctl_clean"] >= 80.0).astype(float)
    mp_reg["rally_12m"] = (mp_reg["sp500_log_ret_252d"] > 0.0).astype(float)
    mp_reg["high_cape_rally_p75"] = mp_reg["high_cape_p75"] * mp_reg["rally_12m"]
    mp_reg["high_cape_rally_p80"] = mp_reg["high_cape_p80"] * mp_reg["rally_12m"]
    mp_reg["cont_cape_rally"] = mp_reg["z_CAPE_rt"] * mp_reg["sp500_log_ret_252d"]

    # Merge wave-level macro states into individual forecaster panel
    wave_state_cols = [
        "survey_date", "CAPE", "CAPE_pctl_clean", "z_CAPE_rt", "ECY",
        "sp500_log_ret_252d", "sp500_rvol_63d", "high_cape_p75", "high_cape_p80",
        "rally_12m", "high_cape_rally_p75", "high_cape_rally_p80", "cont_cape_rally",
    ]
    ind_str = ind[ind["keypunch_outlier_flag"] == 0].copy()
    ind_str["survey_date"] = pd.to_datetime(ind_str["survey_date"]).dt.strftime("%Y-%m-%d")
    mp_reg["survey_date"] = pd.to_datetime(mp_reg["survey_date"]).dt.strftime("%Y-%m-%d")
    df = ind_str.merge(mp_reg[wave_state_cols], on="survey_date", how="left")
    df["prob_up_pe_fixed"] = np.where(df["dln_pe_fixed"].notna(), (df["dln_pe_fixed"] > 0).astype(float), np.nan)
    df["prob_up_pe_12m"] = np.where(df["dln_pe_12m"].notna(), (df["dln_pe_12m"] > 0).astype(float), np.nan)
    df["prob_up_mult_12m"] = np.where(df["implied_mult_chg_12m"].notna(), (df["implied_mult_chg_12m"] > 0).astype(float), np.nan)

    # Industry group flags
    # Group 1: Direct I (Investment Banking) vs A (Academic)
    # Group 2: Financial (I+B) vs Non-Sell-Side (A, G, F, L)
    # Group 3: Investment Banking (I) vs Non-Sell-Side (A, G, F, L)
    non_sell_codes = {"A", "G", "F", "L"}

    did_results = {}

    sample_defs = [
        ("full_1952_2026", df.copy(), "Full Sample (1952-2026)"),
        ("post1981_clean", df[df["survey_date"] >= "1981-06-01"].copy(), "Post-June-1981 Clean Tracking (1981-2026)"),
    ]

    group_defs = [
        ("IB_vs_ACAD", lambda d: d[d["industry_code"].isin(["I", "A"])].assign(sellside=(lambda x: (x["industry_code"] == "I").astype(float)))),
        ("FIN_vs_ACAD", lambda d: d[d["industry_code"].isin(["I", "B", "A"])].assign(sellside=(lambda x: x["industry_code"].isin(["I", "B"]).astype(float)))),
        ("IB_vs_NONSS", lambda d: d[d["industry_code"].isin(["I"] + list(non_sell_codes))].assign(sellside=(lambda x: (x["industry_code"] == "I").astype(float)))),
        ("FIN_vs_NONSS", lambda d: d[d["industry_code"].isin(["I", "B"] + list(non_sell_codes))].assign(sellside=(lambda x: x["industry_code"].isin(["I", "B"]).astype(float)))),
    ]

    dep_specs = [
        ("exp_ret_12m_bp", "12M Expected Log Return", False, False),
        ("dln_T_fixed", "Fixed-Target Log Revision dln(T)", True, False),
        ("dln_T_12m", "Constant-12M Log Revision dln(T)", True, False),
        ("implied_mult_chg_12m", "12M Implied P/E Expansion (ExpRet - ProfGr)", False, False),
        ("dln_pe_fixed", "Implied Multiple Revision dln(P/E) Fixed", True, True),
        ("dln_pe_12m", "Implied Multiple Revision dln(P/E) 12M", True, True),
        ("prob_up_pe_fixed", "Pr(dln(P/E)_fixed > 0)", True, True),
    ]

    regime_specs = [
        ("high_cape_rally_p75", "HighCAPE(p75) x Rally"),
        ("high_cape_rally_p80", "HighCAPE(p80) x Rally"),
        ("cont_cape_rally", "Continuous z(CAPE) x Trail12MRet"),
        ("z_CAPE_rt", "Continuous z(CAPE)"),
    ]

    for s_key, s_df, s_label in sample_defs:
        did_results[s_key] = {"label": s_label, "models": {}}
        print(f"\n  >>> {s_label} <<<")
        for g_key, g_fn in group_defs:
            g_df = g_fn(s_df)
            did_results[s_key]["models"][g_key] = {}
            for dep_col, dep_label, need_sp_nobreak, need_cpat_nobreak in dep_specs:
                sub = g_df.copy()
                if need_sp_nobreak:
                    sub = sub[sub["sp_level_break"] == 0]
                if need_cpat_nobreak:
                    sub = sub[sub["cpat_level_break"] == 0]
                did_results[s_key]["models"][g_key][dep_col] = {}

                for reg_col, reg_label in regime_specs:
                    sub_r = sub.copy()
                    sub_r["did_inter"] = sub_r["sellside"] * sub_r[reg_col]

                    # Spec A: Wave FE only (identifies baseline sellside level + DiD interaction)
                    res_wfe = panel_fe_ols(
                        sub_r, dep_col, ["sellside", "did_inter"], ["survey_date"], ["forecaster_id", "survey_date"]
                    )
                    # Spec B: Forecaster FE + Wave FE (strict within-forecaster DiD)
                    res_twfe = panel_fe_ols(
                        sub_r, dep_col, ["did_inter"], ["forecaster_id", "survey_date"], ["forecaster_id", "survey_date"]
                    )

                    did_results[s_key]["models"][g_key][dep_col][reg_col] = {
                        "wave_fe": res_wfe,
                        "twoway_fe": res_twfe,
                    }

                    # Print headline specifications concisely
                    if g_key in ("IB_vs_ACAD", "FIN_vs_NONSS") and reg_col in ("high_cape_rally_p75", "cont_cape_rally"):
                        if dep_col in ("exp_ret_12m_bp", "dln_T_fixed", "implied_mult_chg_12m", "dln_pe_fixed", "prob_up_pe_fixed"):
                            p_w = res_wfe.get("params", {}).get("did_inter", {})
                            p_b = res_wfe.get("params", {}).get("sellside", {})
                            p_tw = res_twfe.get("params", {}).get("did_inter", {})
                            if p_tw:
                                scale = 100.0 if dep_col != "prob_up_pe_fixed" else 100.0
                                print(
                                    f"    [{g_key:12s} | {dep_col:20s} | {reg_col:19s}] N={res_twfe['n']:4d} | "
                                    f"WFE: Base={p_b.get('coef',np.nan)*scale:+5.2f}pp(p={p_b.get('p',np.nan):.3f}), "
                                    f"DiD={p_w.get('coef',np.nan)*scale:+5.2f}pp(p={p_w.get('p',np.nan):.3f}) | "
                                    f"TWFE: DiD={p_tw['coef']*scale:+5.2f}pp (SE={p_tw['se']*scale:4.2f}, t={p_tw['t']:+5.2f}, p={p_tw['p']:.4f})"
                                )

    # -------------------------------------------------------------------------
    # PART 2B: WAVE-LEVEL DISPERSION & OPTIMISM GAP BY AFFILIATION
    # -------------------------------------------------------------------------
    print("\n  --- Wave-Level Affiliation Dispersion Compression & Optimism Gap ---")
    wave_aff = {}
    mp_reg["LTS_IB_minus_ACAD"] = (mp_reg["LTS_12m_IB"] - mp_reg["LTS_12m_ACAD"]) * 100.0
    mp_reg["IQR_IB_minus_ACAD"] = (mp_reg["IQR_over_Med_12m_IB"] - mp_reg["IQR_over_Med_12m_ACAD"]) * 100.0
    mp_reg["LTS_FIN_minus_ACAD"] = (mp_reg["LTS_12m_FIN"] - mp_reg["LTS_12m_ACAD"]) * 100.0
    mp_reg["IQR_FIN_minus_ACAD"] = (mp_reg["IQR_over_Med_12m_FIN"] - mp_reg["IQR_over_Med_12m_ACAD"]) * 100.0
    mp_reg["ExpRet_IB_minus_ACAD"] = mp_reg["IB_minus_ACAD_exp_ret_12m"] * 100.0
    mp_reg["ExpRet_FIN_minus_ACAD"] = mp_reg["FIN_minus_ACAD_exp_ret_12m"] * 100.0

    for col in [
        "ExpRet_IB_minus_ACAD", "ExpRet_FIN_minus_ACAD",
        "LTS_IB_minus_ACAD", "IQR_IB_minus_ACAD",
        "LTS_FIN_minus_ACAD", "IQR_FIN_minus_ACAD",
    ]:
        uncond = nw_mean_test(mp_reg[col], lags=4)
        # Regress on high_cape_rally_p75 and z_CAPE_rt (Newey-West HAC, L=4)
        sub_h = mp_reg[[col, "high_cape_rally_p75", "high_cape_p75", "sp500_log_ret_252d", "z_CAPE_rt", "cont_cape_rally"]].dropna()
        reg_dict = {}
        for xname in ["high_cape_rally_p75", "high_cape_p75", "cont_cape_rally", "z_CAPE_rt"]:
            X_m = sm.add_constant(sub_h[[xname]])
            fit = sm.OLS(sub_h[col], X_m).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
            reg_dict[xname] = {
                "n": int(len(sub_h)),
                "const": float(fit.params["const"]),
                "coef": float(fit.params[xname]),
                "se_hac": float(fit.bse[xname]),
                "t_hac": float(fit.tvalues[xname]),
                "p_hac": float(fit.pvalues[xname]),
            }
        # Regime means (Normal vs High-CAPE Rally)
        m_norm = sub_h.loc[sub_h["high_cape_rally_p75"] == 0, col]
        m_hcr = sub_h.loc[sub_h["high_cape_rally_p75"] == 1, col]
        wave_aff[col] = {
            "unconditional": uncond,
            "mean_normal": float(m_norm.mean()),
            "n_normal": int(len(m_norm)),
            "mean_high_cape_rally": float(m_hcr.mean()),
            "n_high_cape_rally": int(len(m_hcr)),
            "hac_regs": reg_dict,
        }
        r_hcr = reg_dict["high_cape_rally_p75"]
        r_zc = reg_dict["z_CAPE_rt"]
        print(
            f"  {col:22s} (N={uncond['n']:3d}): Uncond={uncond['mean']:+5.2f}pp (t_HAC={uncond['t_hac']:+5.2f}, p={uncond['p_hac']:.4f}) | "
            f"HCR_beta={r_hcr['coef']:+5.2f}pp (p={r_hcr['p_hac']:.4f}) | zCAPE_beta={r_zc['coef']:+5.2f}pp (p={r_zc['p_hac']:.4f})"
        )

    # Also compute exact mean LTS and IQR for IB, FIN, ACAD, NON_IB in Normal vs High-CAPE Rally waves
    regime_summary = {}
    for grp_sfx in ["IB", "FIN", "ACAD", "NON_IB"]:
        regime_summary[grp_sfx] = {}
        for met in ["LTS_12m", "IQR_over_Med_12m", "med_exp_ret_12m", "mean_dlnPE_fixed"]:
            c = f"{met}_{grp_sfx}"
            if c not in mp_reg.columns:
                continue
            sub_m = mp_reg[[c, "high_cape_rally_p75", "high_cape_p75"]].dropna()
            s0 = sub_m.loc[sub_m["high_cape_rally_p75"] == 0, c] * 100.0
            s1 = sub_m.loc[sub_m["high_cape_rally_p75"] == 1, c] * 100.0
            X_m = sm.add_constant(sub_m[["high_cape_rally_p75"]])
            fit = sm.OLS(sub_m[c] * 100.0, X_m).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
            regime_summary[grp_sfx][met] = {
                "n_normal": int(len(s0)),
                "mean_normal_pct": float(s0.mean()),
                "n_hcr": int(len(s1)),
                "mean_hcr_pct": float(s1.mean()),
                "diff_hcr_minus_normal_pp": float(fit.params["high_cape_rally_p75"]),
                "se_hac": float(fit.bse["high_cape_rally_p75"]),
                "p_hac": float(fit.pvalues["high_cape_rally_p75"]),
            }

    # Post-1981 wave-level check as well
    mp_81 = mp_reg[mp_reg["survey_date"] >= "1981-06-01"].copy()
    wave_aff_post81 = {}
    for col in ["ExpRet_IB_minus_ACAD", "ExpRet_FIN_minus_ACAD", "LTS_FIN_minus_ACAD", "IQR_FIN_minus_ACAD"]:
        uncond = nw_mean_test(mp_81[col], lags=4)
        sub_h = mp_81[[col, "high_cape_rally_p75", "z_CAPE_rt", "cont_cape_rally"]].dropna()
        fit = sm.OLS(sub_h[col], sm.add_constant(sub_h[["high_cape_rally_p75"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        fit_z = sm.OLS(sub_h[col], sm.add_constant(sub_h[["z_CAPE_rt"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        wave_aff_post81[col] = {
            "unconditional": uncond,
            "hcr_coef": float(fit.params["high_cape_rally_p75"]),
            "hcr_p": float(fit.pvalues["high_cape_rally_p75"]),
            "zcape_coef": float(fit_z.params["z_CAPE_rt"]),
            "zcape_p": float(fit_z.pvalues["z_CAPE_rt"]),
        }

    return {
        "individual_did": did_results,
        "wave_affiliation_gaps": wave_aff,
        "wave_affiliation_gaps_post1981": wave_aff_post81,
        "group_regime_means": regime_summary,
    }


def main():
    mp = pd.read_csv(DATA_PROC / "master_semiannual_panel.csv")
    ind = pd.read_parquet(DATA_PROC / "livingston_individual_sp500.parquet")
    sh = pd.read_csv(DATA_PROC / "shiller_monthly.csv")

    f1a = run_framework_1a_mc()
    f1b = run_framework_1b_livingston(mp, ind)
    f1c = run_framework_1c_ws_and_buyside()
    f2 = run_framework_2_career_did(mp, ind, sh)

    results = {
        "framework_1a_monte_carlo": f1a,
        "framework_1b_livingston_galton": f1b,
        "framework_1c_ws_and_buyside": f1c,
        "framework_2_career_did": f2,
    }

    out_path = OUT_TABLES / "framework1_2_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Framework 1 & 2 results -> {out_path}")


if __name__ == "__main__":
    main()
