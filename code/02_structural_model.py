"""
Structural Equilibrium Model Solver & Verification Suite (Round-2 Upgraded)
Paper: "Valuation Capitulation: Forecast Revisions, Consensus Compression,
        and Equity Market Fragility"

Solves the unified 3-period (t = 0, 1, 2) equilibrium model with:
  - Proposition 1 & Corollary 1.1: Galtonian contamination, t-2 IV / EB identification,
    heteroskedastic-noise EB over-correction, and exact finite-sample passive-attrition
    leakage + Lee (2009) / LOCF attrition bounds.
  - Proposition 2: Asymmetric career concerns & realistic standardized z-score credibility
    costs (kappa in [0.8, 1.5], Delta_m* ~ 14%, Delta_m** ~ 67%, passive exit Delta_m_exit*).
  - Proposition 3: Two-clientele buy-side market — fraction omega in (0, 1) benchmark-tracking
    allocators + fraction (1 - omega) countercyclical Dahlquist-Ibert institutional managers
    under short-sales constraints (limits to arbitrage) — proving air-pocket overhang
    A(lambda, z1; omega), tracking-bear depletion, elasticity collapse, and exact 3-term
    closed-form negative conditional skewness.
  - Proposition 4: Campbell-Shiller CAPE-dependent duration psi(z1), micro-founded
    margin/redemption forced de-leveraging multiplier Phi((Z_2 - Z_bar)/sigma_Z), Critical
    Cash-Flow Buffer g*(CAPE, VCI, LTS, r_f, Delta_r; omega), and Fragility Cliff.
  - Panel C synced directly to ONE unified real-time-observable empirical earnings series
    from data/processed/shiller_monthly.csv (trailing_12m_nom_e_growth) and exact CAPE
    from shiller_monthly.csv + data/processed/nov2026_realtime_snapshot.json.

Outputs:
  - output/tables/structural_model_verification.json
  - output/figures/fig1_structural_model.pdf
  - output/figures/fig1_structural_model.png
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from math import comb
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# 1. MODEL PARAMETERS (ROUND-2 REALISTIC CALIBRATION)
# =============================================================================
@dataclass
class ModelParams:
    # Distribution of valuation-persistence beliefs theta_i ~ Uniform[theta_lo, theta_hi]
    theta_lo: float = 0.05
    theta_hi: float = 0.80

    # Campbell-Shiller fundamental valuation anchor & state-dependent duration:
    #   bar_m(r_f) = bar_m0 - psi_0 * r_f, calibrated so exp(bar_m(r_f0=0.04)) = 21.5
    #   Local duration rises with CAPE stretch: psi(z) = psi_0 * (1 + alpha_psi * max(0, z))
    r_f0: float = 0.04
    r_f: float = 0.04
    psi_0: float = 6.5
    alpha_psi: float = 0.40
    cape_anchor_at_rf0: float = 21.5

    # Realistic strategist forecast ambiguity & credibility parameters (Proposition 2)
    sigma_g: float = 0.065      # 12M GAAP EPS forecast uncertainty (6.5%)
    sigma_m: float = 0.160      # Valuation-multiple ambiguity (16.0%)
    kappa: float = 1.35         # Economically realistic z-score credibility cost in [0.8, 1.5]
    lambda_I: float = 1.50      # Sell-side career-concern weight (Category I; w = 60.0%)
    lambda_A: float = 0.0       # Academic / unconstrained weight (Category A)
    L_bar: float = 3.5          # Firm passive-exit / termination loss boundary

    # Two-clientele buy-side market clearing parameters (Proposition 3)
    omega: float = 0.65         # Fraction of benchmark-tracking / career-constrained buy-side capital
                                # (1 - omega = 0.35 countercyclical Dahlquist-Ibert managers, x_i >= 0)
    A: float = 0.030            # Risk-aversion x return-variance slope (gamma * sigma_R^2)
    x_bar: float = 1.75         # Maximum buy-side exposure cap (> Q = 1)
    Q_supply: float = 1.0       # Aggregate unit equity supply

    # Date t = 2 macro shock, micro-founded redemption cascade & cash-flow buffer (Proposition 4)
    g_bar1: float = 0.08        # Baseline expected forward earnings growth (8%)
    phi_g: float = 2.0          # Multi-year cash-flow persistence multiplier 1/(1 - rho_g), rho_g = 0.50
    delta_bull: float = 0.036   # Positive drift cushion; bull trend breaks iff psi_tilde*dr > delta_bull
    sigma_r: float = 0.006      # 1-SD macro / discount-rate shock (60 bps)
    sigma_g2: float = 0.040     # 1-SD earnings growth uncertainty around trend g (4.0%)
    sigma_Z: float = 0.060      # Cross-fund dispersion in VaR/redemption risk-budget thresholds
    Z_bar0: float = 0.51        # Baseline institutional risk-budget cushion
    beta_L: float = 0.28        # Tracking-bear dry-powder gap-risk cushioning coefficient
    q_fire_base: float = 0.42   # Baseline leveraged-fund forced redemption supply on regime breach
    xi_fire: float = 0.35       # Additional forced liquidation sensitivity on unwinding bear holdings
    eta_deep: float = 1.60      # Deep-book liquidity absorption slope for forced de-leveraging

    # Baseline high-CAPE evaluation point (z1 = 0.56 => CAPE = 37.6, matching 2025/Nov 2026)
    z1_bench: float = 0.56

    @property
    def bar_m0(self) -> float:
        return float(np.log(self.cape_anchor_at_rf0) + self.psi_0 * self.r_f0)

    @property
    def bar_m(self) -> float:
        return self.bar_m_of_rf(self.r_f)

    def bar_m_of_rf(self, rf: float) -> float:
        return float(self.bar_m0 - self.psi_0 * rf)

    def psi_of_z(self, z: float) -> float:
        """Campbell-Shiller state-dependent equity duration increasing in valuation stretch."""
        return float(self.psi_0 * (1.0 + self.alpha_psi * max(0.0, z)))

    def psi_tilde_of_z(self, z: float) -> float:
        return 1.0 + self.psi_of_z(z)

    def r_trig_of_z(self, z: float) -> float:
        """Endogenous adverse shock threshold breaking the bull-market trend."""
        return self.delta_bull / self.psi_tilde_of_z(z)

    def cape_of_z(self, z: float, rf: float | None = None) -> float:
        rf_val = self.r_f if rf is None else rf
        return float(np.exp(self.bar_m_of_rf(rf_val) + z))

    def z_of_cape(self, cape: float, rf: float | None = None) -> float:
        rf_val = self.r_f if rf is None else rf
        return float(np.log(cape) - self.bar_m_of_rf(rf_val))


# =============================================================================
# 2. PROPOSITION 1 & COROLLARY 1.1: GALTONIAN BIAS, HETEROSKEDASTICITY & ATTRITION
# =============================================================================
def expected_normal_order_stat(n: int, r: int) -> float:
    """Exact E[Z_(r)] for r-th order statistic of n i.i.d. N(0,1) variables (1 <= r <= n)."""
    coef = n * comb(n - 1, r - 1)
    val, _ = integrate.quad(
        lambda z: z * (stats.norm.cdf(z) ** (r - 1)) * (stats.norm.sf(z) ** (n - r)) * stats.norm.pdf(z),
        -10.0,
        10.0,
        epsabs=1e-12,
        epsrel=1e-12,
    )
    return float(coef * val)


def verify_proposition_1_and_corollary(
    N: int = 16,
    sigma_mu: float = 0.04,
    sigma_eps: float = 0.03,
    n_trials: int = 50000,
    seed: int = 20261128,
) -> Dict[str, float]:
    """
    Verifies Proposition 1 (exact finite-sample & asymptotic Galtonian bias, IV/EB unbiasedness)
    and Corollary 1.1:
      (a) Heteroskedastic bear noise -> linear EB negative over-correction, IV remains unbiased;
      (b) Passive bear attrition/consensus replacement -> exact closed-form leakage formula +
          Lee (2009) trimming & LOCF conservative bounds.
    """
    rng = np.random.default_rng(seed)
    sigma_y = np.sqrt(sigma_mu**2 + sigma_eps**2)
    rho = sigma_mu**2 / (sigma_mu**2 + sigma_eps**2)
    k = N // 4
    q = k / N

    top_order_means = [expected_normal_order_stat(N, r) for r in range(N - k + 1, N + 1)]
    ez_max = top_order_means[-1]  # E[Z_(N)] = E[-Z_(1)]
    omega_N = (2.0 / k) * sum(top_order_means)
    omega_inf = 2.0 * stats.norm.pdf(stats.norm.ppf(1.0 - q)) / q

    bias_exact_finite = (1.0 - rho) * sigma_y * omega_N
    bias_exact_asymp = (1.0 - rho) * sigma_y * omega_inf

    # --- Homoskedastic baseline (Proposition 1) ---
    mu = rng.normal(0.0, sigma_mu, size=(n_trials, N))
    eps_tm2 = rng.normal(0.0, sigma_eps, size=(n_trials, N))
    eps_tm1 = rng.normal(0.0, sigma_eps, size=(n_trials, N))
    eps_t = rng.normal(0.0, sigma_eps, size=(n_trials, N))

    y_tm2 = mu + eps_tm2
    y_tm1 = mu + eps_tm1
    y_t_H0 = mu + eps_t
    dlnT_H0 = y_t_H0 - y_tm1

    idx_naive = np.argsort(y_tm1, axis=1)
    idx_iv = np.argsort(y_tm2, axis=1)
    q1_naive, q4_naive = idx_naive[:, :k], idx_naive[:, -k:]
    q1_iv, q4_iv = idx_iv[:, :k], idx_iv[:, -k:]
    rows = np.arange(n_trials)[:, None]

    bc_naive_H0 = dlnT_H0[rows, q1_naive].mean(axis=1) - dlnT_H0[rows, q4_naive].mean(axis=1)
    bc_iv_H0 = dlnT_H0[rows, q1_iv].mean(axis=1) - dlnT_H0[rows, q4_iv].mean(axis=1)

    y_tm1_dm = y_tm1 - y_tm1.mean(axis=1, keepdims=True)
    dlnT_eb_exact = dlnT_H0 + (1.0 - rho) * y_tm1_dm
    bc_eb_exact_H0 = dlnT_eb_exact[rows, q1_naive].mean(axis=1) - dlnT_eb_exact[rows, q4_naive].mean(axis=1)

    # Alternative H1: linear convergence kappa_conv = 0.35
    kappa_conv = 0.35
    y_t_H1 = (1.0 - kappa_conv) * mu + eps_t
    dlnT_H1 = y_t_H1 - y_tm1
    dlnT_eb_H1 = dlnT_H1 + (1.0 - rho) * y_tm1_dm
    bc_iv_H1 = dlnT_H1[rows, q1_iv].mean(axis=1) - dlnT_H1[rows, q4_iv].mean(axis=1)
    bc_eb_H1 = dlnT_eb_H1[rows, q1_naive].mean(axis=1) - dlnT_eb_H1[rows, q4_naive].mean(axis=1)
    expected_H1 = kappa_conv * rho * sigma_y * omega_N

    # --- Corollary 1.1(a): Heteroskedastic bear noise (sigma_eps(mu) = sigma_0 * exp(-gamma * mu / sigma_mu)) ---
    gamma_het = 0.60
    sig_het = sigma_eps * np.exp(-gamma_het * mu / sigma_mu)
    e_h_tm2 = rng.normal(0.0, sig_het)
    e_h_tm1 = rng.normal(0.0, sig_het)
    e_h_t = rng.normal(0.0, sig_het)
    yh_tm2 = mu + e_h_tm2
    yh_tm1 = mu + e_h_tm1
    yh_t = mu + e_h_t
    dyh = yh_t - yh_tm1

    yh_tm1_dm = yh_tm1 - yh_tm1.mean(axis=1, keepdims=True)
    yh_t_dm = yh_t - yh_t.mean(axis=1, keepdims=True)
    # Exact population pooled rho under lognormal variance E[exp(-2*gamma*Z)] = exp(2*gamma^2)
    rho_het_theory = (sigma_mu**2) / (sigma_mu**2 + (sigma_eps**2) * np.exp(2.0 * gamma_het**2))
    rho_het_pool = float(
        np.mean(np.sum(yh_tm1_dm * yh_t_dm, axis=1) / (N - 1))
        / np.mean(np.sum(yh_tm1_dm**2, axis=1) / (N - 1))
    )

    idx_h_naive = np.argsort(yh_tm1, axis=1)
    idx_h_iv = np.argsort(yh_tm2, axis=1)
    qh1, qh4 = idx_h_naive[:, :k], idx_h_naive[:, -k:]
    qh1_iv, qh4_iv = idx_h_iv[:, :k], idx_h_iv[:, -k:]

    dyh_eb = dyh + (1.0 - rho_het_pool) * yh_tm1_dm
    bc_eb_het = dyh_eb[rows, qh1].mean(axis=1) - dyh_eb[rows, qh4].mean(axis=1)
    bc_iv_het = dyh[rows, qh1_iv].mean(axis=1) - dyh[rows, qh4_iv].mean(axis=1)

    # Exact tail-conditional attenuation ratio decomposition
    delta_1 = float(-yh_tm1[rows, qh1].mean())
    delta_4 = float(yh_tm1[rows, qh4].mean())
    alpha_q1 = float(-e_h_tm1[rows, qh1].mean() / delta_1)
    alpha_q4 = float(e_h_tm1[rows, qh4].mean() / delta_4)
    het_decomp_bias = delta_1 * (alpha_q1 - (1.0 - rho_het_pool)) + delta_4 * (alpha_q4 - (1.0 - rho_het_pool))

    # --- Corollary 1.1(b): Passive bear replacement (m=1 consensus replacement) & Lee/LOCF bounds ---
    # Replace the single most bearish firm in t-1 (order stat r=1) with consensus (mu_new = 0) at wave t
    y_t_repl = y_t_H0.copy()
    r1_idx = idx_naive[:, 0]
    y_t_repl[np.arange(n_trials), r1_idx] = eps_t[np.arange(n_trials), r1_idx]  # mu_new = 0
    dlnT_repl = y_t_repl - y_tm1
    dlnT_eb_repl = dlnT_repl + (1.0 - rho) * y_tm1_dm
    bc_eb_repl_m1 = dlnT_eb_repl[rows, q1_naive].mean(axis=1) - dlnT_eb_repl[rows, q4_naive].mean(axis=1)
    repl_leakage_theory_m1 = rho * sigma_y * (ez_max / k)

    # Lee (2009) lower bound: trim the single largest positive EB revision in Q1 (m=1)
    q1_eb_sorted = np.sort(dlnT_eb_repl[rows, q1_naive], axis=1)
    bc_lee_lb_m1 = q1_eb_sorted[:, : k - 1].mean(axis=1) - dlnT_eb_repl[rows, q4_naive].mean(axis=1)

    # LOCF conservative bound: impute replaced bear's revision to 0 (relative to common shift)
    dlnT_locf = dlnT_repl.copy()
    dlnT_locf[np.arange(n_trials), r1_idx] = 0.0
    dlnT_eb_locf = dlnT_locf + (1.0 - rho) * y_tm1_dm
    bc_eb_locf_m1 = dlnT_eb_locf[rows, q1_naive].mean(axis=1) - dlnT_eb_locf[rows, q4_naive].mean(axis=1)

    # LTS mechanical compression under m=1 replacement vs intact H0
    lts_h0 = np.percentile(y_t_H0, 50, axis=1) - np.percentile(y_t_H0, 10, axis=1)
    lts_repl = np.percentile(y_t_repl, 50, axis=1) - np.percentile(y_t_repl, 10, axis=1)
    lts_repl_drop_pct = float(100.0 * (np.mean(lts_repl) / np.mean(lts_h0) - 1.0))

    return {
        "N": N,
        "rho": rho,
        "omega_N": omega_N,
        "omega_inf": omega_inf,
        "EZ_max_N": ez_max,
        "bias_exact_finite_pp": 100.0 * bias_exact_finite,
        "bias_exact_asymp_pp": 100.0 * bias_exact_asymp,
        "mc_naive_mean_pp": 100.0 * float(bc_naive_H0.mean()),
        "mc_naive_sd_pp": 100.0 * float(bc_naive_H0.std(ddof=1)),
        "mc_naive_pos_rate": float(np.mean(bc_naive_H0 > 0)),
        "mc_iv_mean_pp": 100.0 * float(bc_iv_H0.mean()),
        "mc_eb_exact_mean_pp": 100.0 * float(bc_eb_exact_H0.mean()),
        "H1_theory_pp": 100.0 * expected_H1,
        "H1_iv_mc_pp": 100.0 * float(bc_iv_H1.mean()),
        "H1_eb_mc_pp": 100.0 * float(bc_eb_H1.mean()),
        # Corollary 1.1(a): Heteroskedasticity
        "het_rho_theory": float(rho_het_theory),
        "het_rho_pool": rho_het_pool,
        "het_alpha_Q1": alpha_q1,
        "het_alpha_Q4": alpha_q4,
        "het_eb_mc_bias_pp": 100.0 * float(bc_eb_het.mean()),
        "het_eb_decomp_bias_pp": 100.0 * float(het_decomp_bias),
        "het_iv_mc_bias_pp": 100.0 * float(bc_iv_het.mean()),
        # Corollary 1.1(b): Passive Attrition & Bounds
        "repl_m1_theory_pp": 100.0 * repl_leakage_theory_m1,
        "repl_m1_mc_eb_pp": 100.0 * float(bc_eb_repl_m1.mean()),
        "repl_m1_lee_lb_pp": 100.0 * float(bc_lee_lb_m1.mean()),
        "repl_m1_locf_eb_pp": 100.0 * float(bc_eb_locf_m1.mean()),
        "repl_m1_lts_drop_pct": lts_repl_drop_pct,
    }


# =============================================================================
# 3. PROPOSITION 2: STRATEGIST CAREER-CONCERN CAPITULATION EQUILIBRIUM
# =============================================================================
def capitulation_thresholds(p: ModelParams, lam: float) -> Tuple[float, float, float, float]:
    """Returns (Delta_m_star, Delta_m_double_star, Delta_m_exit, z_star)."""
    if lam <= 0.0:
        return np.inf, np.inf, np.inf, np.inf
    dm_star = (p.kappa * p.sigma_m) / lam
    dm_dstar = p.kappa * p.sigma_m * (((1.0 + lam) / lam) * (p.sigma_m / p.sigma_g) - 1.0)
    u_at_dm_star = -(p.kappa**2) / (2.0 * lam)
    if -p.L_bar < u_at_dm_star:
        dm_exit = p.sigma_m * (np.sqrt((2.0 * p.L_bar + p.kappa**2) * (1.0 + lam) / lam) - p.kappa)
    else:
        dm_exit = p.sigma_m * np.sqrt(2.0 * p.L_bar / lam)
    z_star = dm_star / (1.0 - p.theta_lo)
    return float(dm_star), float(dm_dstar), float(dm_exit), float(z_star)


def strategist_optimal_revisions(
    theta: np.ndarray | float,
    z1: float,
    p: ModelParams,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact closed-form optimal discretionary revisions (Delta_e*, Delta_m*, mu_i)."""
    th = np.asarray(theta, dtype=float)
    D = np.maximum(0.0, (1.0 - th) * z1)

    if lam <= 0.0 or z1 <= 0.0:
        zeros = np.zeros_like(th)
        return zeros, zeros, zeros

    dm_star, dm_dstar, _, _ = capitulation_thresholds(p, lam)
    de = np.zeros_like(th)
    dm = np.zeros_like(th)
    mu = np.zeros_like(th)

    r1 = D <= dm_star
    mu[r1] = (lam / (p.sigma_m**2)) * D[r1]

    r2 = (D > dm_star) & (D <= dm_dstar)
    dm[r2] = (lam / (1.0 + lam)) * (D[r2] - dm_star)
    mu[r2] = (lam / ((1.0 + lam) * (p.sigma_m**2))) * (D[r2] + p.kappa * p.sigma_m)

    r3 = D > dm_dstar
    if np.any(r3):
        ratio_g = (p.sigma_g / p.sigma_m) ** 2
        denom = 1.0 + lam * (1.0 + ratio_g)
        mu[r3] = (lam / (denom * (p.sigma_m**2))) * (D[r3] + p.kappa * (p.sigma_m + p.sigma_g))
        dm[r3] = (p.sigma_m**2) * (mu[r3] - p.kappa / p.sigma_m)
        de[r3] = (p.sigma_g**2) * (mu[r3] - p.kappa / p.sigma_g)

    return de, dm, mu


def strategist_reported_target_rel(
    theta: np.ndarray | float,
    z1: float,
    p: ModelParams,
    lam: float,
) -> np.ndarray:
    """hat_p_rel(theta) = theta * z1 + Delta_e*(theta) + Delta_m*(theta)."""
    th = np.asarray(theta, dtype=float)
    de, dm, _ = strategist_optimal_revisions(th, z1, p, lam)
    return th * z1 + de + dm


def compute_cross_section_metrics(
    z1: float,
    p: ModelParams,
    lam: float,
    z0: float = 0.15,
) -> Dict[str, float]:
    def q_theta(q: float) -> float:
        return p.theta_lo + q * (p.theta_hi - p.theta_lo)

    th_10, th_25, th_50, th_75, th_90 = [q_theta(q) for q in (0.10, 0.25, 0.50, 0.75, 0.90)]
    p10, p25, p50, p75, p90 = [
        float(strategist_reported_target_rel(th, z1, p, lam))
        for th in (th_10, th_25, th_50, th_75, th_90)
    ]

    lts_log = p50 - p10
    rts_log = p90 - p50
    lts = 1.0 - np.exp(-lts_log)
    rts = np.exp(rts_log) - 1.0
    iqr_med = np.exp(p75 - p50) - np.exp(p25 - p50)

    dm1 = z1 - z0
    grid_b = np.linspace(p.theta_lo, th_25, 400)
    grid_o = np.linspace(th_75, p.theta_hi, 400)
    de_b, dm_b_cap, _ = strategist_optimal_revisions(grid_b, z1, p, lam)
    de_o, dm_o_cap, _ = strategist_optimal_revisions(grid_o, z1, p, lam)

    dln_pe_b = float(np.mean(grid_b * dm1 + dm_b_cap))
    dln_pe_o = float(np.mean(grid_o * dm1 + dm_o_cap))
    vci_did = float(np.mean(dm_b_cap) - np.mean(dm_o_cap))

    dm_star, dm_dstar, dm_exit, z_star = capitulation_thresholds(p, lam)
    theta_star = 1.0 - dm_star / z1 if (lam > 0 and z1 > 0) else -np.inf
    theta_exit = 1.0 - dm_exit / z1 if (lam > 0 and z1 > 0) else -np.inf

    mass_cap = float(np.clip((theta_star - p.theta_lo) / (p.theta_hi - p.theta_lo), 0.0, 1.0))
    mass_exit = float(np.clip((theta_exit - p.theta_lo) / (p.theta_hi - p.theta_lo), 0.0, 1.0))

    tot_cap_b = float(np.mean(dm_b_cap + de_b))
    pe_share_cap = float(np.mean(dm_b_cap) / tot_cap_b) if tot_cap_b > 1e-12 else 0.0

    return {
        "LTS": float(lts),
        "LTS_log": float(lts_log),
        "RTS": float(rts),
        "IQR_Med": float(iqr_med),
        "VCI_raw": float(dln_pe_b - dln_pe_o),
        "VCI_did": vci_did,
        "dln_PE_bears": dln_pe_b,
        "dln_PE_bulls": dln_pe_o,
        "PE_share_cap": pe_share_cap,
        "theta_star": float(theta_star),
        "theta_exit": float(theta_exit),
        "mass_cap": mass_cap,
        "mass_exit": mass_exit,
    }


# =============================================================================
# 4. PROPOSITION 3: TWO-CLIENTELE BUY-SIDE EQUILIBRIUM & LIMITS TO ARBITRAGE
# =============================================================================
def clientele_demand(
    p_rel: float,
    z1: float,
    p: ModelParams,
    lam_clientele: float,
    n_grid: int = 2001,
) -> float:
    """Single-clientele demand X(p_rel; lam_clientele) under x_i in [0, x_bar]."""
    th = np.linspace(p.theta_lo, p.theta_hi, n_grid)
    v_rel = strategist_reported_target_rel(th, z1, p, lam_clientele)
    x_i = np.clip((v_rel - p_rel) / p.A, 0.0, p.x_bar)
    return float(np.trapz(x_i, th) / (p.theta_hi - p.theta_lo))


def aggregate_buy_side_demand(
    p_rel: float,
    z1: float,
    p: ModelParams,
    lam: float,
    omega: float | None = None,
    n_grid: int = 2001,
) -> float:
    """
    Two-clientele aggregate buy-side demand:
      X_1(p; lam, omega) = omega * X_trk(p; lam) + (1 - omega) * X_ctr(p; 0),
    where fraction omega are benchmark-tracking allocators adopting sell-side capitulated
    targets and fraction (1 - omega) are countercyclical Dahlquist-Ibert managers (lam_buy = 0)
    subject to short-sales constraints x_i >= 0 (limits to arbitrage).
    """
    om = p.omega if omega is None else omega
    x_trk = clientele_demand(p_rel, z1, p, lam, n_grid=n_grid)
    if om >= 1.0 - 1e-12 or lam <= 0.0:
        return x_trk
    x_ctr = clientele_demand(p_rel, z1, p, 0.0, n_grid=n_grid)
    return float(om * x_trk + (1.0 - om) * x_ctr)


def _find_cutoff(target_val: float, z1: float, p: ModelParams, lam_c: float) -> float:
    v_min = float(strategist_reported_target_rel(p.theta_lo, z1, p, lam_c))
    v_max = float(strategist_reported_target_rel(p.theta_hi, z1, p, lam_c))
    if v_min >= target_val:
        return p.theta_lo
    if v_max <= target_val:
        return p.theta_hi
    return float(
        optimize.brentq(
            lambda th: float(strategist_reported_target_rel(th, z1, p, lam_c)) - target_val,
            p.theta_lo,
            p.theta_hi,
            xtol=1e-12,
        )
    )


def solve_t1_equilibrium(
    z1: float,
    p: ModelParams,
    lam: float,
    omega: float | None = None,
    Q: float | None = None,
) -> Dict[str, float]:
    """
    Solves X_1(p_1_rel; lam, omega) = Q for the unique two-clientele equilibrium price p_1_rel,
    cutoffs (theta_in_trk, theta_in_ctr), sidelined dry powder, countercyclical de-risking
    (explaining 2024 Table 2B schism), and unwinding capitulated share volume.
    """
    om = p.omega if omega is None else omega
    Q_val = p.Q_supply if Q is None else Q
    v_min = float(strategist_reported_target_rel(p.theta_lo, z1, p, 0.0))
    v_max = float(strategist_reported_target_rel(p.theta_hi, z1, p, lam))
    lo = v_min - p.A * p.x_bar - 0.8
    hi = v_max + 0.5

    p1_rel = optimize.brentq(
        lambda pr: aggregate_buy_side_demand(pr, z1, p, lam, omega=om) - Q_val,
        lo,
        hi,
        xtol=1e-12,
    )

    th_in_trk = _find_cutoff(p1_rel, z1, p, lam)
    th_cap_trk = _find_cutoff(p1_rel + p.A * p.x_bar, z1, p, lam)
    th_in_ctr = _find_cutoff(p1_rel, z1, p, 0.0)
    th_cap_ctr = _find_cutoff(p1_rel + p.A * p.x_bar, z1, p, 0.0)

    span = p.theta_hi - p.theta_lo
    f_in_trk = (th_in_trk - p.theta_lo) / span
    f_cap_trk = (th_cap_trk - p.theta_lo) / span
    f_in_ctr = (th_in_ctr - p.theta_lo) / span
    f_cap_ctr = (th_cap_ctr - p.theta_lo) / span

    s_bear_trk = om * p.x_bar * f_in_trk
    s_bear_ctr = (1.0 - om) * p.x_bar * f_in_ctr

    # Average holdings of countercyclical vs tracking clientele (demonstrating 2024 schism!)
    x_trk_avg = clientele_demand(p1_rel, z1, p, lam)
    x_ctr_avg = clientele_demand(p1_rel, z1, p, 0.0)

    # Unwinding excess supply at p1_rel once tracking capitulation snaps back to true beliefs
    dq_unwind = max(0.0, om * (x_trk_avg - x_ctr_avg))

    return {
        "p1_rel": float(p1_rel),
        "theta_in_trk": float(th_in_trk),
        "theta_cap_trk": float(th_cap_trk),
        "theta_in_ctr": float(th_in_ctr),
        "theta_cap_ctr": float(th_cap_ctr),
        "F_in_trk": float(f_in_trk),
        "F_in_ctr": float(f_in_ctr),
        "S_bear_trk": float(s_bear_trk),
        "S_bear_ctr": float(s_bear_ctr),
        "X_trk_avg": float(x_trk_avg),
        "X_ctr_avg": float(x_ctr_avg),
        "dQ_unwind": float(dq_unwind),
    }


def air_pocket_and_crash_components(
    z1: float,
    p: ModelParams,
    lam: float,
    omega: float | None = None,
) -> Dict[str, float]:
    """
    Computes:
      - Air-Pocket Overhang A(lam, z1; omega) = p1(lam, omega) - p1(0)
      - Micro-founded forced de-leveraging crash scale C_fire(z1, lam, omega)
      - Campbell-Shiller duration psi(z1)
      - Cash-Flow Buffer g*(CAPE, VCI, LTS, r_f, Delta_r; omega) and g_benign
    """
    om = p.omega if omega is None else omega
    eq_0 = solve_t1_equilibrium(z1, p, 0.0, omega=om)
    eq_lam = solve_t1_equilibrium(z1, p, lam, omega=om)

    A_gap = eq_lam["p1_rel"] - eq_0["p1_rel"]
    psi_z = p.psi_of_z(z1)
    psi_tilde_z = p.psi_tilde_of_z(z1)

    # Micro-founded forced de-leveraging liquidation supply Q_fire_bar(lam, omega)
    q_fire_bar = p.q_fire_base + p.xi_fire * eq_lam["dQ_unwind"]
    # Equilibrium deep-book price impact of full forced de-leveraging Q_fire_bar
    # (scales with baseline multiple persistence stretch + deep liquidity slope)
    C_fire = max(0.0, eq_0["p1_rel"]) + q_fire_bar / p.eta_deep

    # Sidelined tracking-bear gap-risk absorption cushion Z_bar(S_bear_trk)
    Z_buf_lam = p.Z_bar0 + p.beta_L * eq_lam["S_bear_trk"]
    Z_buf_0 = p.Z_bar0 + p.beta_L * eq_0["S_bear_trk"]

    dr_95 = stats.norm.ppf(0.95) * p.sigma_r
    g_star_0_lam = (z1 + A_gap - Z_buf_lam) / p.phi_g
    g_star_95_lam = g_star_0_lam + (psi_z * dr_95) / p.phi_g
    g_star_95_0 = (z1 + psi_z * dr_95 - Z_buf_0) / p.phi_g

    _, _, _, z_star = capitulation_thresholds(p, lam)
    g_benign = z1 - z_star if np.isfinite(z_star) else -np.inf

    # Downward shock-absorption elasticity eta_-(Delta_Q = 5%)
    dQ_test = 0.05
    eq_shock_0 = solve_t1_equilibrium(z1, p, 0.0, omega=om, Q=p.Q_supply + dQ_test)
    dp_0 = eq_0["p1_rel"] - eq_shock_0["p1_rel"]
    eta_minus_0 = dQ_test / dp_0
    eta_minus_lam = dQ_test / (A_gap + dp_0)

    return {
        "p1_0": eq_0["p1_rel"],
        "p1_lam": eq_lam["p1_rel"],
        "A_gap": float(A_gap),
        "q_fire_bar": float(q_fire_bar),
        "C_fire": float(C_fire),
        "psi_z": float(psi_z),
        "psi_tilde_z": float(psi_tilde_z),
        "F_in_trk_0": eq_0["F_in_trk"],
        "F_in_trk_lam": eq_lam["F_in_trk"],
        "F_in_ctr_0": eq_0["F_in_ctr"],
        "F_in_ctr_lam": eq_lam["F_in_ctr"],
        "S_bear_trk_0": eq_0["S_bear_trk"],
        "S_bear_trk_lam": eq_lam["S_bear_trk"],
        "X_ctr_avg_0": eq_0["X_ctr_avg"],
        "X_ctr_avg_lam": eq_lam["X_ctr_avg"],
        "X_trk_avg_lam": eq_lam["X_trk_avg"],
        "dQ_unwind": eq_lam["dQ_unwind"],
        "Z_buf_0": float(Z_buf_0),
        "Z_buf_lam": float(Z_buf_lam),
        "g_star_0_lam": float(g_star_0_lam),
        "g_star_95_lam": float(g_star_95_lam),
        "g_star_95_0": float(g_star_95_0),
        "g_benign": float(g_benign),
        "eta_minus_0": float(eta_minus_0),
        "eta_minus_lam": float(eta_minus_lam),
        "dr_95": float(dr_95),
    }


# =============================================================================
# 5. PROPOSITION 3 & 4: SMOOTH MICRO-FOUNDED REDEMPTION CASCADE & QUANTILES
# =============================================================================
def equilibrium_return_given_shocks(
    dr: np.ndarray | float,
    g2: np.ndarray | float,
    z1: float,
    p: ModelParams,
    lam: float,
    omega: float | None = None,
    comp: Dict[str, float] | None = None,
) -> np.ndarray:
    """
    Exact date-2 equilibrium log return R_2(dr, g2) under the micro-founded
    margin/redemption forced de-leveraging multiplier Phi((Z_2 - Z_bar) / sigma_Z).
    """
    c = air_pocket_and_crash_components(z1, p, lam, omega=omega) if comp is None else comp
    dr_arr = np.asarray(dr, dtype=float)
    g2_arr = np.asarray(g2, dtype=float)
    r_tr = p.r_trig_of_z(z1)
    is_adv = dr_arr > r_tr

    # Micro-founded fraction of funds breaching VaR/redemption triggers: Phi((Z_2 - Z_bar) / sigma_Z)
    # where Z_2 - Z_bar = phi_g * (g*(dr) - g2)
    g_star_dr = c["g_star_0_lam"] + (c["psi_z"] * dr_arr) / p.phi_g
    phi_breach = stats.norm.cdf(p.phi_g * (g_star_dr - g2_arr) / p.sigma_Z)

    R2 = (
        (g2_arr - p.g_bar1)
        - c["psi_tilde_z"] * dr_arr
        - np.where(is_adv, c["A_gap"] + c["C_fire"] * phi_breach, 0.0)
    )
    return R2


def conditional_return_cdf(
    r: float,
    g_trend: float,
    z1: float,
    p: ModelParams,
    lam: float,
    omega: float | None = None,
) -> float:
    """
    Exact conditional CDF H(r | g_trend, z1, lam, omega) via exact 1D outer quadrature
    over Delta_r ~ N(0, sigma_r^2) and exact monotonic root inversion over eps_g ~ N(0, sigma_g2^2).
    Because R_2(dr, g_trend + eps_g) is strictly increasing in eps_g for every fixed dr,
    Pr(R_2 <= r | dr) = Phi(eps_crit(r, dr) / sigma_g2) is exact!
    """
    comp = air_pocket_and_crash_components(z1, p, lam, omega=omega)
    r_tr = p.r_trig_of_z(z1)
    psi_z = comp["psi_z"]
    psi_t = comp["psi_tilde_z"]
    A_gap = comp["A_gap"]
    C_fire = comp["C_fire"]
    g_star_0 = comp["g_star_0_lam"]

    def cond_prob_given_dr(dr: float) -> float:
        if dr <= r_tr:
            eps_c = r - (g_trend - p.g_bar1) + psi_t * dr
            return float(stats.norm.cdf(eps_c / p.sigma_g2))
        g_star_dr = g_star_0 + (psi_z * dr) / p.phi_g
        const = (g_trend - p.g_bar1) - psi_t * dr - A_gap
        lo_e = r - const
        hi_e = r - const + C_fire
        if C_fire <= 1e-12:
            eps_c = lo_e
        else:
            eps_c = optimize.brentq(
                lambda e: const + e - C_fire * stats.norm.cdf(p.phi_g * (g_star_dr - g_trend - e) / p.sigma_Z) - r,
                lo_e - 1e-9,
                hi_e + 1e-9,
                xtol=1e-10,
            )
        return float(stats.norm.cdf(eps_c / p.sigma_g2))

    u_trig = r_tr / p.sigma_r
    v1, _ = integrate.quad(
        lambda u: cond_prob_given_dr(u * p.sigma_r) * stats.norm.pdf(u), -7.5, u_trig, epsabs=1e-9, epsrel=1e-9
    )
    v2, _ = integrate.quad(
        lambda u: cond_prob_given_dr(u * p.sigma_r) * stats.norm.pdf(u), u_trig, 7.5, epsabs=1e-9, epsrel=1e-9
    )
    return float(np.clip(v1 + v2, 0.0, 1.0))


def conditional_quantile(
    tau: float,
    g_trend: float,
    z1: float,
    p: ModelParams,
    lam: float,
    omega: float | None = None,
) -> float:
    center = g_trend - p.g_bar1
    return float(
        optimize.brentq(
            lambda r: conditional_return_cdf(r, g_trend, z1, p, lam, omega=omega) - tau,
            center - 2.5,
            center + 1.5,
            xtol=1e-8,
        )
    )


def conditional_return_moments(
    g_trend: float,
    z1: float,
    p: ModelParams,
    lam: float,
    omega: float | None = None,
    n_sim: int = 200000,
    seed: int = 42,
) -> Dict[str, float]:
    comp = air_pocket_and_crash_components(z1, p, lam, omega=omega)
    q05 = conditional_quantile(0.05, g_trend, z1, p, lam, omega=omega)
    q10 = conditional_quantile(0.10, g_trend, z1, p, lam, omega=omega)
    q50 = conditional_quantile(0.50, g_trend, z1, p, lam, omega=omega)
    q90 = conditional_quantile(0.90, g_trend, z1, p, lam, omega=omega)
    q95 = conditional_quantile(0.95, g_trend, z1, p, lam, omega=omega)

    kelley_05 = (q95 + q05 - 2.0 * q50) / (q95 - q05)
    kelley_10 = (q90 + q10 - 2.0 * q50) / (q90 - q10)

    rng = np.random.default_rng(seed)
    half = n_sim // 2
    dr_h = rng.normal(0.0, p.sigma_r, half)
    eg_h = rng.normal(0.0, p.sigma_g2, half)
    dr = np.concatenate([dr_h, -dr_h])
    eg = np.concatenate([eg_h, -eg_h])
    g2 = g_trend + eg
    R2 = equilibrium_return_given_shocks(dr, g2, z1, p, lam, omega=omega, comp=comp)

    r_tr = p.r_trig_of_z(z1)
    is_adv = dr > r_tr
    breach_mean = float(np.mean(np.where(is_adv, stats.norm.cdf(p.phi_g * (comp["g_star_0_lam"] + (comp["psi_z"] * dr) / p.phi_g - g2) / p.sigma_Z), 0.0)))

    return {
        "Q05": q05,
        "Q10": q10,
        "Q50": q50,
        "Q90": q90,
        "Q95": q95,
        "Kelley_Skew_05": float(kelley_05),
        "Kelley_Skew_10": float(kelley_10),
        "Mean_R2": float(np.mean(R2)),
        "SD_R2": float(np.std(R2)),
        "Skew_3rd": float(stats.skew(R2)),
        "SemiVol_Down": float(np.sqrt(np.mean((R2[is_adv] - q50) ** 2))),
        "SemiVol_Up": float(np.sqrt(np.mean((R2[~is_adv] - q50) ** 2))),
        "Mean_Redemption_Breach": breach_mean,
        "R2_samples": R2,
    }


# =============================================================================
# 6. LOAD EXACT UNIFIED EMPIRICAL HISTORICAL EPISODES FOR PANEL C
# =============================================================================
def load_unified_empirical_episodes(base_dir: str) -> Dict[str, Dict[str, float]]:
    """
    Loads ONE single unified, real-time-observable empirical earnings series from
    data/processed/shiller_monthly.csv: trailing_12m_nom_e_growth (exact 12M log nominal
    Shiller S&P 500 GAAP earnings growth), paired with exact Shiller CAPE and
    data/processed/nov2026_realtime_snapshot.json for Late Nov 2026 MTM CAPE.
    """
    shiller_path = os.path.join(base_dir, "data", "processed", "shiller_monthly.csv")
    snap_path = os.path.join(base_dir, "data", "processed", "nov2026_realtime_snapshot.json")
    df = pd.read_csv(shiller_path).set_index("date")
    with open(snap_path, "r") as f:
        snap = json.load(f)

    # Latest published Shiller earnings row is 2026-09-01 (real-time observable as of Oct & Nov 2026!)
    g_sep26_nom = float(df.loc["2026-09-01", "trailing_12m_nom_e_growth"])
    g_sep26_real = float(df.loc["2026-09-01", "trailing_12m_real_e_growth"])

    episodes = {
        "2000-08": {
            "cape": float(df.loc["2000-08-01", "CAPE"]),
            "g_nom_log": float(df.loc["2000-08-01", "trailing_12m_nom_e_growth"]),
            "g_real_log": float(df.loc["2000-08-01", "trailing_12m_real_e_growth"]),
            "gs10": float(df.loc["2000-08-01", "GS10"]),
        },
        "2001-03": {
            "cape": float(df.loc["2001-03-01", "CAPE"]),
            "g_nom_log": float(df.loc["2001-03-01", "trailing_12m_nom_e_growth"]),
            "g_real_log": float(df.loc["2001-03-01", "trailing_12m_real_e_growth"]),
            "gs10": float(df.loc["2001-03-01", "GS10"]),
        },
        "2007-12": {
            "cape": float(df.loc["2007-12-01", "CAPE"]),
            "g_nom_log": float(df.loc["2007-12-01", "trailing_12m_nom_e_growth"]),
            "g_real_log": float(df.loc["2007-12-01", "trailing_12m_real_e_growth"]),
            "gs10": float(df.loc["2007-12-01", "GS10"]),
        },
        "2021-06": {
            "cape": float(df.loc["2021-06-01", "CAPE"]),
            "g_nom_log": float(df.loc["2021-06-01", "trailing_12m_nom_e_growth"]),
            "g_real_log": float(df.loc["2021-06-01", "trailing_12m_real_e_growth"]),
            "gs10": float(df.loc["2021-06-01", "GS10"]),
        },
        "2025-02": {
            "cape": float(df.loc["2025-02-01", "CAPE"]),
            "g_nom_log": float(df.loc["2025-02-01", "trailing_12m_nom_e_growth"]),
            "g_real_log": float(df.loc["2025-02-01", "trailing_12m_real_e_growth"]),
            "gs10": float(df.loc["2025-02-01", "GS10"]),
        },
        "2026-10": {
            "cape": float(snap["valuation_shiller"]["cape_2026_10"]),
            "g_nom_log": g_sep26_nom,
            "g_real_log": g_sep26_real,
            "gs10": float(snap["rates_and_credit"]["tnx_10y_oct06"]),
        },
        "2026-11-27": {
            "cape": float(snap["valuation_shiller"]["cape_2026_11_27_mtm_implied"]),
            "g_nom_log": g_sep26_nom,
            "g_real_log": g_sep26_real,
            "gs10": float(snap["rates_and_credit"]["tnx_10y_nov27"]),
        },
    }
    return episodes


# =============================================================================
# 7. FULL NUMERICAL VERIFICATION OF PROPOSITIONS 1-4 & COROLLARY 1.1
# =============================================================================
def run_full_verification(p: ModelParams, base_dir: str) -> Dict[str, object]:
    print("=" * 84)
    print("ROUND-2 STRUCTURAL EQUILIBRIUM VERIFICATION SUITE (PROPS. 1-4 & COROLLARY 1.1)")
    print("=" * 84)

    # --- PROPOSITION 1 & COROLLARY 1.1 ---
    p1_res = verify_proposition_1_and_corollary()
    print("\n[PROPOSITION 1 & COROLLARY 1.1: Galtonian Bias, Heteroskedasticity, & Attrition]")
    print(f"  N = {p1_res['N']}, rho = {p1_res['rho']:.4f}, Omega_N = {p1_res['omega_N']:.5f}, E[Z_(N)] = {p1_res['EZ_max_N']:.4f}")
    print(f"  Homoskedastic H0: Exact Finite = +{p1_res['bias_exact_finite_pp']:.3f} pp | MC Naive = +{p1_res['mc_naive_mean_pp']:.3f} pp ({100*p1_res['mc_naive_pos_rate']:.1f}% pos)")
    print(f"  Homoskedastic H0: IV MC = +{p1_res['mc_iv_mean_pp']:.3f} pp | Exact EB MC = +{p1_res['mc_eb_exact_mean_pp']:.3f} pp")
    print(f"  Corollary 1.1(a) Heteroskedastic Noise (gamma=0.60): rho_pool = {p1_res['het_rho_pool']:.4f} (Theory: {p1_res['het_rho_theory']:.4f})")
    print(f"    alpha_Q1 = {p1_res['het_alpha_Q1']:.4f}, alpha_Q4 = {p1_res['het_alpha_Q4']:.4f} vs (1-rho_pool) = {1-p1_res['het_rho_pool']:.4f}")
    print(f"    EB Over-Correction: MC = {p1_res['het_eb_mc_bias_pp']:+.3f} pp (Exact Decomp: {p1_res['het_eb_decomp_bias_pp']:+.3f} pp) | IV Unbiased = {p1_res['het_iv_mc_bias_pp']:+.3f} pp")
    print(f"  Corollary 1.1(b) Passive Bear Replacement (m=1/16, e.g., JPM 2024):")
    print(f"    Exact Closed-Form Leakage = +{p1_res['repl_m1_theory_pp']:.3f} pp vs MC BC_EB = +{p1_res['repl_m1_mc_eb_pp']:.3f} pp (LTS drop: {p1_res['repl_m1_lts_drop_pct']:.1f}%)")
    print(f"    Lee (2009) Trimmed LB = {p1_res['repl_m1_lee_lb_pp']:+.3f} pp | LOCF Conservative Bound = {p1_res['repl_m1_locf_eb_pp']:+.3f} pp")
    assert abs(p1_res["mc_naive_mean_pp"] - p1_res["bias_exact_finite_pp"]) < 0.05
    assert p1_res["het_eb_mc_bias_pp"] < -0.50 and abs(p1_res["het_iv_mc_bias_pp"]) < 0.06
    assert abs(p1_res["repl_m1_mc_eb_pp"] - p1_res["repl_m1_theory_pp"]) < 0.05
    assert p1_res["repl_m1_lee_lb_pp"] < 0.0 and p1_res["repl_m1_locf_eb_pp"] < 0.0

    # --- PROPOSITION 2 (REALISTIC KAPPA CALIBRATION) ---
    max_opt_err = 0.0
    for th_test in [0.05, 0.20, 0.40, 0.65, 0.78]:
        for z_test in [p.z1_bench, 0.85]:  # z_test=0.85 tests Regime 3 dual capitulation directly!
            de_cf, dm_cf, _ = strategist_optimal_revisions(th_test, z_test, p, p.lambda_I)
            D_val = (1.0 - th_test) * z_test

            def neg_u(x):
                de_v, dm_v = x
                shortfall = max(0.0, D_val - de_v - dm_v)
                return (
                    0.5 * (de_v / p.sigma_g) ** 2
                    + 0.5 * (dm_v / p.sigma_m) ** 2
                    + p.kappa * (abs(de_v) / p.sigma_g + abs(dm_v) / p.sigma_m)
                    + 0.5 * (p.lambda_I / (p.sigma_m**2)) * (shortfall**2)
                )

            res = optimize.minimize(
                neg_u, x0=[0.01, 0.05], bounds=[(0, 2.0), (0, 2.0)], method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-12}
            )
            max_opt_err = max(max_opt_err, abs(res.x[0] - float(de_cf)), abs(res.x[1] - float(dm_cf)))

    dm_star, dm_dstar, dm_exit, z_star = capitulation_thresholds(p, p.lambda_I)
    cs_A = compute_cross_section_metrics(p.z1_bench, p, p.lambda_A)
    cs_I = compute_cross_section_metrics(p.z1_bench, p, p.lambda_I)
    # Check non-vacuous Regime 3 at extreme mania z = 0.80 (CAPE = 47.8)
    de_r3, dm_r3, _ = strategist_optimal_revisions(p.theta_lo, 0.80, p, p.lambda_I)
    pe_share_r3 = float(dm_r3 / (dm_r3 + de_r3))

    print("\n[PROPOSITION 2: Realistic Career-Concern Capitulation Calibration]")
    print(f"  Max 2D Numerical vs Closed-Form Opt Error (incl. Regime 3): {max_opt_err:.2e}")
    print(f"  kappa = {p.kappa:.2f}, sigma_g = {100*p.sigma_g:.1f}%, sigma_m = {100*p.sigma_m:.1f}%, lambda_I = {p.lambda_I:.2f} (w = {100*p.lambda_I/(1+p.lambda_I):.1f}%)")
    print(f"  Thresholds: Delta_m* = {100*dm_star:.1f}%, Delta_m** = {100*dm_dstar:.1f}%, Delta_m_exit = {100*dm_exit:.1f}%")
    print(f"  Aggregate Rally Onset: z* = {z_star:.4f} (CAPE* = {p.cape_of_z(z_star):.2f})")
    print(f"  At High-CAPE Rally z1={p.z1_bench:.2f} (CAPE={p.cape_of_z(p.z1_bench):.2f}):")
    print(f"    Academic (Cat A, lam=0):   LTS = {100*cs_A['LTS']:.2f}%, IQR/Med = {100*cs_A['IQR_Med']:.2f}%, VCI_did = +0.00 pp")
    print(f"    Sell-Side (Cat I, lam=1.5): LTS = {100*cs_I['LTS']:.2f}%, IQR/Med = {100*cs_I['IQR_Med']:.2f}%, VCI_did = {100*cs_I['VCI_did']:+.2f} pp")
    print(f"    P/E Share at CAPE 37.6: {100*cs_I['PE_share_cap']:.1f}% | At extreme mania (z=0.80, Regime 3 active): P/E Share = {100*pe_share_r3:.1f}%")
    assert max_opt_err < 1e-6
    assert 0.12 <= dm_star <= 0.20 and 0.45 <= dm_dstar <= 0.70
    assert de_r3 > 0 and pe_share_r3 > 0.85
    assert cs_I["LTS"] < cs_A["LTS"] and cs_I["VCI_did"] > 0

    # --- PROPOSITION 3 (TWO-CLIENTELE BUY-SIDE & LIMITS TO ARBITRAGE) ---
    comp_hi = air_pocket_and_crash_components(p.z1_bench, p, p.lambda_I, omega=p.omega)
    comp_lo = air_pocket_and_crash_components(0.10, p, p.lambda_I, omega=p.omega)  # CAPE = 23.8 < CAPE*

    eps_l = 1e-4
    eq_lam = solve_t1_equilibrium(p.z1_bench, p, p.lambda_I, omega=p.omega)
    eq_lam_hi = solve_t1_equilibrium(p.z1_bench, p, p.lambda_I + eps_l, omega=p.omega)
    dp1_dlam = (eq_lam_hi["p1_rel"] - eq_lam["p1_rel"]) / eps_l
    dth_trk_dlam = (eq_lam_hi["theta_in_trk"] - eq_lam["theta_in_trk"]) / eps_l
    dth_ctr_dlam = (eq_lam_hi["theta_in_ctr"] - eq_lam["theta_in_ctr"]) / eps_l

    # Verify monotonicity of A(lam, z1; omega) across omega in {0.0, 0.35, 0.65, 1.0}
    omega_sweep = {}
    for om_val in [0.0, 0.35, 0.65, 1.0]:
        c_om = air_pocket_and_crash_components(p.z1_bench, p, p.lambda_I, omega=om_val)
        omega_sweep[f"omega_{om_val:.2f}"] = {
            "A_gap_pct": 100.0 * c_om["A_gap"],
            "X_ctr_avg": c_om["X_ctr_avg_lam"],
            "X_trk_avg": c_om["X_trk_avg_lam"],
            "F_in_trk_pct": 100.0 * c_om["F_in_trk_lam"],
            "F_in_ctr_pct": 100.0 * c_om["F_in_ctr_lam"],
        }

    mom_0 = conditional_return_moments(0.22, p.z1_bench, p, 0.0, omega=p.omega)
    mom_I = conditional_return_moments(0.22, p.z1_bench, p, p.lambda_I, omega=p.omega)

    # Exact 3-term closed-form mu_3 check in pure air-pocket limit (g very high)
    c_trig = p.r_trig_of_z(p.z1_bench) / p.sigma_r
    p_adv = float(stats.norm.sf(c_trig))
    phi_c = float(stats.norm.pdf(c_trig))
    sig_r_eff = comp_hi["psi_tilde_z"] * p.sigma_r
    A_ap = comp_hi["A_gap"]
    mu3_exact = (
        -3.0 * (sig_r_eff**2) * A_ap * c_trig * phi_c
        - 3.0 * sig_r_eff * (A_ap**2) * (1.0 - 2.0 * p_adv) * phi_c
        - (A_ap**3) * p_adv * (1.0 - p_adv) * (1.0 - 2.0 * p_adv)
    )
    mom_ap_only = conditional_return_moments(1.50, p.z1_bench, p, p.lambda_I, omega=p.omega, n_sim=400000)
    mu3_sim = float(np.mean((mom_ap_only["R2_samples"] - np.mean(mom_ap_only["R2_samples"])) ** 3))

    print(f"\n[PROPOSITION 3: Two-Clientele Buy-Side (omega={p.omega:.2f} Tracking / {1-p.omega:.2f} Countercyclical)]")
    print(f"  High-CAPE (z1={p.z1_bench:.2f}, CAPE={p.cape_of_z(p.z1_bench):.2f}, psi(z1)={comp_hi['psi_z']:.2f}):")
    print(f"    Tracking-Clientele Sidelined Bears F_in^trk:  {100*comp_hi['F_in_trk_0']:.2f}% -> {100*comp_hi['F_in_trk_lam']:.2f}% | d(theta_in^trk)/dlam = {dth_trk_dlam:.4f} (<0)")
    print(f"    Countercyclical Managers (Table 2B Schism!):  F_in^ctr rises {100*comp_hi['F_in_ctr_0']:.2f}% -> {100*comp_hi['F_in_ctr_lam']:.2f}% (avg holding {comp_hi['X_ctr_avg_0']:.3f} -> {comp_hi['X_ctr_avg_lam']:.3f}, d/dlam > 0!)")
    print(f"    Air-Pocket Overhang A(lam, z1; omega):        +{100*comp_hi['A_gap']:.2f}% | d(p1)/dlam = +{dp1_dlam:.4f} (>0)")
    print(f"    Monotonicity in omega (0.00 / 0.35 / 0.65 / 1.00): "
          f"{omega_sweep['omega_0.00']['A_gap_pct']:.2f}% / {omega_sweep['omega_0.35']['A_gap_pct']:.2f}% / "
          f"{omega_sweep['omega_0.65']['A_gap_pct']:.2f}% / {omega_sweep['omega_1.00']['A_gap_pct']:.2f}%")
    print(f"    Downward Elasticity eta_-(5%):                {comp_hi['eta_minus_0']:.3f} -> {comp_hi['eta_minus_lam']:.3f} [{100*(comp_hi['eta_minus_lam']/comp_hi['eta_minus_0']-1):.1f}% collapse]")
    print(f"    Conditional Q_05(R2) (g=+22%):                {100*mom_0['Q05']:+.2f}% (lam=0) -> {100*mom_I['Q05']:+.2f}% (lam={p.lambda_I})")
    print(f"    Kelley Skew (5/95) / 3rd-Moment Skew:         {mom_0['Kelley_Skew_05']:+.3f} / {mom_0['Skew_3rd']:+.3f} -> {mom_I['Kelley_Skew_05']:+.3f} / {mom_I['Skew_3rd']:+.3f}")
    print(f"    Exact 3-Term mu_3 (Pure AP):                  {mu3_exact:.6e} vs Sim: {mu3_sim:.6e} (<0 verified!)")
    print(f"    Low-CAPE Placebo (CAPE={p.cape_of_z(0.10):.1f}): A_gap = {100*comp_lo['A_gap']:.4f}%")
    assert dth_trk_dlam < 0 and dth_ctr_dlam > 0 and dp1_dlam > 0
    assert omega_sweep["omega_0.00"]["A_gap_pct"] == 0.0
    assert omega_sweep["omega_0.35"]["A_gap_pct"] < omega_sweep["omega_0.65"]["A_gap_pct"] < omega_sweep["omega_1.00"]["A_gap_pct"]
    assert comp_hi["X_ctr_avg_lam"] < comp_hi["X_ctr_avg_0"] < comp_hi["X_trk_avg_lam"]
    assert comp_hi["eta_minus_lam"] < comp_hi["eta_minus_0"]
    assert mom_I["Q05"] < mom_0["Q05"] and mom_I["Kelley_Skew_05"] < -0.10
    assert mu3_exact < 0 and abs(mu3_exact - mu3_sim) / abs(mu3_exact) < 0.04
    assert abs(comp_lo["A_gap"]) < 1e-10

    # --- PROPOSITION 4 (MICRO-FOUNDED REDEMPTION CASCADE & UNIFIED SHILLER EPISODES) ---
    g_star_hi = comp_hi["g_star_95_lam"]
    g_star_lo = comp_hi["g_star_95_0"]

    p_rf_hi = ModelParams(**{**asdict(p), "r_f": p.r_f + 0.01})
    cape_bench = p.cape_of_z(p.z1_bench)
    z1_rf_hi = p_rf_hi.z_of_cape(cape_bench)
    comp_rf_hi = air_pocket_and_crash_components(z1_rf_hi, p_rf_hi, p.lambda_I, omega=p.omega)
    dgstar_drf = (comp_rf_hi["g_star_95_lam"] - g_star_hi) / 0.01

    # Mixed partial d^2 Q_05 / (dg dVCI) > 0 across upper cliff neighborhood g = g* + 3pp
    g_eval = g_star_hi + 0.03
    dg = 0.01
    dlam = 0.15
    q_pp = conditional_quantile(0.05, g_eval + dg, p.z1_bench, p, p.lambda_I + dlam, omega=p.omega)
    q_pm = conditional_quantile(0.05, g_eval + dg, p.z1_bench, p, p.lambda_I - dlam, omega=p.omega)
    q_mp = conditional_quantile(0.05, g_eval - dg, p.z1_bench, p, p.lambda_I + dlam, omega=p.omega)
    q_mm = conditional_quantile(0.05, g_eval - dg, p.z1_bench, p, p.lambda_I - dlam, omega=p.omega)
    d2Q_dg_dlam = (q_pp - q_pm - q_mp + q_mm) / (4.0 * dg * dlam)
    cs_p = compute_cross_section_metrics(p.z1_bench, p, p.lambda_I + dlam)
    cs_m = compute_cross_section_metrics(p.z1_bench, p, p.lambda_I - dlam)
    dvci_dlam = (cs_p["VCI_did"] - cs_m["VCI_did"]) / (2.0 * dlam)
    d2Q_dg_dVCI = d2Q_dg_dlam / dvci_dlam

    # Check exact unified empirical episodes against g* and g_benign!
    emp_eps = load_unified_empirical_episodes(base_dir)
    ep_eval = {}
    print("\n[PROPOSITION 4: Micro-Founded Redemption Cascade & Unified Shiller Episodes]")
    print(f"  At CAPE={cape_bench:.2f}: g*(lam=0) = {100*g_star_lo:+.2f}% vs g*(lam={p.lambda_I}) = {100*g_star_hi:+.2f}% (+{100*(g_star_hi-g_star_lo):.2f} pp capitulation penalty)")
    print(f"  Rate Sensitivity dg*/dr_f = +{dgstar_drf:.2f} (> psi_0/phi_g = {p.psi_0/p.phi_g:.2f}!)")
    print(f"  Fragility Cliff at g = g* + 3pp ({100*g_eval:.1f}%): d^2 Q_05/(dg dlam) = +{d2Q_dg_dlam:.4f}, d^2 Q_05/(dg dVCI) = +{d2Q_dg_dVCI:.3f} (>0)")
    print("  Unified Shiller Trailing 12M Nominal Log EPS Growth Mapping:")
    for label, row in emp_eps.items():
        zc = p.z_of_cape(row["cape"])
        cc = air_pocket_and_crash_components(zc, p, p.lambda_I, omega=p.omega)
        g_val = row["g_nom_log"]
        if g_val < cc["g_star_95_lam"]:
            regime = "Regime III (Structural Crash)"
        elif g_val < cc["g_benign"]:
            regime = "Regime II (Air-Pocket Tug-of-War)"
        else:
            regime = "Regime I (Benign Expansion)"
        ep_eval[label] = {
            **row,
            "g_star_pct": 100.0 * cc["g_star_95_lam"],
            "g_benign_pct": 100.0 * cc["g_benign"],
            "regime": regime,
        }
        print(f"    {label:10s}: CAPE={row['cape']:5.2f}, g_Shiller={100*g_val:+6.1f}%, g*={100*cc['g_star_95_lam']:+6.1f}%, g_benign={100*cc['g_benign']:+6.1f}% -> {regime}")

    # Verify Oct 2026 & Nov 27, 2026 stay consistently in Regime II under Shiller (+22.8%) AND NIPA (+16.8%)!
    z_oct26 = p.z_of_cape(emp_eps["2026-10"]["cape"])
    z_nov26 = p.z_of_cape(emp_eps["2026-11-27"]["cape"])
    c_oct26 = air_pocket_and_crash_components(z_oct26, p, p.lambda_I, omega=p.omega)
    c_nov26 = air_pocket_and_crash_components(z_nov26, p, p.lambda_I, omega=p.omega)
    mom_nov26_shiller = conditional_return_moments(emp_eps["2026-11-27"]["g_nom_log"], z_nov26, p, p.lambda_I, omega=p.omega)
    mom_nov26_nipa = conditional_return_moments(0.1684, z_nov26, p, p.lambda_I, omega=p.omega)
    mom_nov26_decel = conditional_return_moments(-0.05, z_nov26, p, p.lambda_I, omega=p.omega)
    print(f"  Nov 27, 2026 Consistency Check (CAPE={emp_eps['2026-11-27']['cape']:.2f}, g*={100*c_nov26['g_star_95_lam']:+.1f}%):")
    print(f"    Shiller +22.8% -> Q_05 = {100*mom_nov26_shiller['Q05']:+.2f}% | NIPA +16.8% -> Q_05 = {100*mom_nov26_nipa['Q05']:+.2f}% | Decel -5.0% -> Q_05 = {100*mom_nov26_decel['Q05']:+.2f}%")

    assert g_star_hi > g_star_lo
    assert dgstar_drf > p.psi_0 / p.phi_g
    assert d2Q_dg_dVCI > 0
    assert emp_eps["2007-12"]["g_nom_log"] < air_pocket_and_crash_components(p.z_of_cape(emp_eps["2007-12"]["cape"]), p, p.lambda_I)["g_star_95_lam"]
    assert emp_eps["2001-03"]["g_nom_log"] < air_pocket_and_crash_components(p.z_of_cape(emp_eps["2001-03"]["cape"]), p, p.lambda_I)["g_star_95_lam"]
    assert emp_eps["2021-06"]["g_nom_log"] > air_pocket_and_crash_components(p.z_of_cape(emp_eps["2021-06"]["cape"]), p, p.lambda_I)["g_benign"]
    assert c_oct26["g_star_95_lam"] < 0.1684 < emp_eps["2026-10"]["g_nom_log"] < c_oct26["g_benign"]
    assert c_nov26["g_star_95_lam"] < 0.1684 < emp_eps["2026-11-27"]["g_nom_log"] < c_nov26["g_benign"]

    # Beta(2,2) distribution robustness check under two-clientele model
    th_beta = np.linspace(p.theta_lo, p.theta_hi, 2001)
    u_beta = (th_beta - p.theta_lo) / (p.theta_hi - p.theta_lo)
    pdf_beta = 6.0 * u_beta * (1.0 - u_beta) / (p.theta_hi - p.theta_lo)

    def dem_beta(pr, lam):
        v_t = strategist_reported_target_rel(th_beta, p.z1_bench, p, lam)
        v_c = strategist_reported_target_rel(th_beta, p.z1_bench, p, 0.0)
        x_t = np.clip((v_t - pr) / p.A, 0.0, p.x_bar)
        x_c = np.clip((v_c - pr) / p.A, 0.0, p.x_bar)
        return float(np.trapz((p.omega * x_t + (1.0 - p.omega) * x_c) * pdf_beta, th_beta))

    p1_b0 = optimize.brentq(lambda pr: dem_beta(pr, 0.0) - 1.0, -2.0, 2.0)
    p1_bI = optimize.brentq(lambda pr: dem_beta(pr, p.lambda_I) - 1.0, -2.0, 2.0)
    print(f"\n[DISTRIBUTION ROBUSTNESS: Beta(2,2) Two-Clientele Overhang A = +{100*(p1_bI - p1_b0):.2f}% (>0 confirmed!)]")
    assert p1_bI > p1_b0

    print("\nALL PROPOSITIONS 1-4 & COROLLARY 1.1 VERIFIED WITH ZERO ERRORS.")
    print("=" * 84)

    return {
        "params": asdict(p),
        "prop1_and_cor11": p1_res,
        "prop2": {
            "max_opt_err": max_opt_err,
            "dm_star": dm_star,
            "dm_dstar": dm_dstar,
            "dm_exit": dm_exit,
            "z_star": z_star,
            "cape_star": p.cape_of_z(z_star),
            "academic": cs_A,
            "sell_side": cs_I,
            "pe_share_regime3_z080": pe_share_r3,
        },
        "prop3": {
            "high_cape": comp_hi,
            "low_cape": comp_lo,
            "dp1_dlam": dp1_dlam,
            "dth_trk_dlam": dth_trk_dlam,
            "dth_ctr_dlam": dth_ctr_dlam,
            "omega_sweep": omega_sweep,
            "moments_lam0": {k: v for k, v in mom_0.items() if k != "R2_samples"},
            "moments_lamI": {k: v for k, v in mom_I.items() if k != "R2_samples"},
            "mu3_exact": mu3_exact,
            "mu3_sim": mu3_sim,
            "beta22_A_gap": float(p1_bI - p1_b0),
        },
        "prop4": {
            "g_star_lam0_bench": g_star_lo,
            "g_star_lamI_bench": g_star_hi,
            "dgstar_drf": dgstar_drf,
            "d2Q05_dg_dlam": d2Q_dg_dlam,
            "d2Q05_dg_dVCI": d2Q_dg_dVCI,
            "unified_episodes": ep_eval,
            "nov26_Q05_shiller": mom_nov26_shiller["Q05"],
            "nov26_Q05_nipa": mom_nov26_nipa["Q05"],
            "nov26_Q05_decel": mom_nov26_decel["Q05"],
        },
    }


# =============================================================================
# 8. PUBLICATION-QUALITY 3-PANEL THEORY FIGURE (fig1_structural_model.pdf/.png)
# =============================================================================
def generate_theory_figure(p: ModelParams, base_dir: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    emp_eps = load_unified_empirical_episodes(base_dir)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.8,
    })

    C_NAVY = "#1B365D"
    C_CRIMSON = "#B22222"
    C_AMBER = "#D97706"
    C_TEAL = "#0F766E"
    C_SLATE = "#475569"
    C_LIGHT_RED = "#FEE2E2"
    C_LIGHT_AMB = "#FEF3C7"
    C_LIGHT_TEAL = "#CCFBF1"

    fig = plt.figure(figsize=(15.6, 5.25), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.05, 1.15], wspace=0.28, left=0.05, right=0.985, top=0.865, bottom=0.14)

    # -------------------------------------------------------------------------
    # PANEL A: Realistic Career-Concern Valuation Capitulation Kink & LTS Collapse
    # -------------------------------------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    z1 = p.z1_bench
    th_grid = np.linspace(p.theta_lo, p.theta_hi, 500)
    _, dm_I, _ = strategist_optimal_revisions(th_grid, z1, p, p.lambda_I)
    _, dm_A, _ = strategist_optimal_revisions(th_grid, z1, p, p.lambda_A)

    dm_star, dm_dstar, dm_exit, _ = capitulation_thresholds(p, p.lambda_I)
    th_star = 1.0 - dm_star / z1
    th_exit = 1.0 - dm_exit / z1

    axA.axvspan(p.theta_lo, th_exit, color="#E2E8F0", alpha=0.65, zorder=0)
    axA.axvspan(th_exit, th_star, color=C_LIGHT_RED, alpha=0.52, zorder=0)

    axA.plot(th_grid, 100.0 * dm_I, color=C_CRIMSON, lw=2.3, label=r"Sell-Side ($\lambda_I = 1.5$, Cat. I)", zorder=4)
    axA.plot(th_grid, 100.0 * dm_A, color=C_NAVY, lw=2.0, ls="--", label=r"Academic ($\lambda_A = 0$, Cat. A)", zorder=3)

    axA.axvline(th_star, color=C_CRIMSON, ls=":", lw=1.1, alpha=0.85)
    axA.axvline(th_exit, color=C_SLATE, ls="-.", lw=1.0, alpha=0.85)
    axA.scatter([th_star], [0.0], color=C_CRIMSON, s=36, zorder=6, edgecolor="white", lw=0.7)

    axA.annotate(
        r"Capitulation Kink $\theta^*$" + f" = {th_star:.2f}\n" + r"($\Delta m^*$ = " + f"{100*dm_star:.1f}%, " + r"$\Delta m^{**}$ = " + f"{100*dm_dstar:.0f}%)",
        xy=(th_star, 0.35),
        xytext=(0.66, 7.6),
        ha="center",
        fontsize=7.1,
        color=C_CRIMSON,
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.9, connectionstyle="arc3,rad=-0.16"),
    )

    axA.text(0.5 * (p.theta_lo + th_exit), 3.6, "Passive\nExit", ha="center", va="center", fontsize=7.4, color=C_SLATE, fontweight="bold")
    axA.text(0.5 * (th_exit + th_star), 24.4, "Active P/E\nCapitulation", ha="center", va="top", fontsize=7.5, color=C_CRIMSON, fontweight="bold")
    axA.text(0.772, 24.4, "Truthful\nBulls", ha="center", va="top", fontsize=7.0, color=C_NAVY, fontweight="bold")

    cs_A = compute_cross_section_metrics(z1, p, p.lambda_A)
    cs_I = compute_cross_section_metrics(z1, p, p.lambda_I)
    inset_txt = (
        f"High-CAPE Rally (CAPE = {p.cape_of_z(z1):.1f})\n"
        f"LTS (Cat. A):  {100*cs_A['LTS']:.1f}%\n"
        f"LTS (Cat. I):   {100*cs_I['LTS']:.1f}%  (−{100*(1 - cs_I['LTS']/cs_A['LTS']):.0f}%)\n"
        f"P/E Share of Cap.: {100*cs_I['PE_share_cap']:.0f}%"
    )
    axA.text(
        0.97, 0.56, inset_txt,
        transform=axA.transAxes, ha="right", va="center", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
    )

    axA.set_xlim(p.theta_lo, p.theta_hi)
    axA.set_ylim(-1.0, 25.5)
    axA.set_xlabel(r"Prior Valuation Persistence Belief $\theta_i$ (Bear $\to$ Bull)")
    axA.set_ylabel(r"Discretionary Multiple Revision $\Delta_m^*(\theta_i)$ (%)")
    axA.set_title("Panel A: Career-Concern Capitulation Threshold", fontweight="bold", pad=9)
    axA.legend(loc="upper right", bbox_to_anchor=(0.98, 0.85), frameon=True, facecolor="white", edgecolor="#CBD5E1")
    axA.grid(alpha=0.22, lw=0.5)

    # -------------------------------------------------------------------------
    # PANEL B: Two-Clientele Order-Book Demand & Air-Pocket Impact (+ Skew Inset)
    # -------------------------------------------------------------------------
    axB = fig.add_subplot(gs[0, 1])
    eq_0 = solve_t1_equilibrium(z1, p, 0.0, omega=p.omega)
    eq_I = solve_t1_equilibrium(z1, p, p.lambda_I, omega=p.omega)
    A_gap = eq_I["p1_rel"] - eq_0["p1_rel"]
    psi_t = p.psi_tilde_of_z(z1)

    p_abs_grid = np.linspace(eq_0["p1_rel"] - 0.16, eq_I["p1_rel"] + 0.06, 250)
    q_intact = np.array([aggregate_buy_side_demand(pr, z1, p, 0.0, omega=p.omega) for pr in p_abs_grid])
    q_cap_pre = np.array([aggregate_buy_side_demand(pr, z1, p, p.lambda_I, omega=p.omega) for pr in p_abs_grid])

    dr_mod = 0.006  # 1-SD adverse rate shock (60 bps)
    shift_fund = psi_t * dr_mod
    q_cap_shock = np.array([aggregate_buy_side_demand(pr + shift_fund, z1, p, 0.0, omega=p.omega) for pr in p_abs_grid])

    p_rel_intact = 100.0 * (p_abs_grid - eq_0["p1_rel"])
    p_rel_cap = 100.0 * (p_abs_grid - eq_I["p1_rel"])

    axB.plot(q_intact, p_rel_intact, color=C_NAVY, lw=2.0, label=r"Intact Support $X(p; \lambda_A=0)$")
    axB.plot(q_cap_pre, p_rel_cap, color=C_AMBER, lw=1.7, ls="--", label=rf"Two-Clientele Pre-Shock ($\omega={p.omega:.2f}$)")
    axB.plot(q_cap_shock, p_rel_cap, color=C_CRIMSON, lw=2.2, label=r"Post-Shock Unwind $X_2(p; \lambda_I, \Delta r)$")

    axB.axvline(1.0, color="#1E293B", lw=1.1, ls=":", zorder=2)
    axB.text(1.015, 4.7, r"Supply $Q=1$", fontsize=7.5, color="#1E293B", va="top")

    dp_intact = -100.0 * shift_fund
    dp_cap = -100.0 * (A_gap + shift_fund)
    axB.scatter([1.0], [0.0], color="#1E293B", s=34, zorder=6)
    axB.scatter([1.0], [dp_intact], color=C_NAVY, s=42, zorder=6, edgecolor="white", lw=0.7)
    axB.scatter([1.0], [dp_cap], color=C_CRIMSON, s=46, zorder=6, edgecolor="white", lw=0.7)

    axB.fill_betweenx([dp_cap, 0.0], 0.82, 1.0, color=C_LIGHT_RED, alpha=0.60, zorder=1)
    axB.annotate("", xy=(0.955, dp_cap + 0.3), xytext=(0.955, -0.3), arrowprops=dict(arrowstyle="<->", color=C_CRIMSON, lw=1.5))
    axB.text(0.935, 0.5 * dp_cap, f"Air-Pocket\nDrop\n{dp_cap:.1f}%", ha="right", va="center", fontsize=7.7, color=C_CRIMSON, fontweight="bold")

    axB.annotate(
        f"Intact Drop\n({dp_intact:.1f}%)",
        xy=(1.0, dp_intact), xytext=(1.17, 1.8),
        fontsize=7.4, color=C_NAVY, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.95, connectionstyle="arc3,rad=0.12"),
    )

    # Inset conditional return density
    ax_in = axB.inset_axes([0.06, 0.08, 0.43, 0.31])
    mom_0 = conditional_return_moments(0.22, z1, p, 0.0, omega=p.omega, n_sim=80000)
    mom_I = conditional_return_moments(0.22, z1, p, p.lambda_I, omega=p.omega, n_sim=80000)
    r_bins = np.linspace(-0.42, 0.35, 160)
    kde_0 = stats.gaussian_kde(mom_0["R2_samples"], bw_method=0.25)(r_bins)
    kde_I = stats.gaussian_kde(mom_I["R2_samples"], bw_method=0.25)(r_bins)
    ax_in.plot(100 * r_bins, kde_0, color=C_NAVY, lw=1.2, ls="--")
    ax_in.plot(100 * r_bins, kde_I, color=C_CRIMSON, lw=1.4)
    ax_in.fill_between(100 * r_bins, 0, kde_I, where=(r_bins < mom_I["Q10"]), color=C_CRIMSON, alpha=0.28)
    ax_in.set_xlim(-38, 30)
    ax_in.set_yticks([])
    ax_in.tick_params(axis="x", labelsize=6.5, pad=1)
    ax_in.set_title(f"Cond. $R_2$ (Skew: {mom_I['Skew_3rd']:.2f})", fontsize=6.8, pad=2, color=C_CRIMSON, fontweight="bold")
    ax_in.patch.set_facecolor("white")
    ax_in.patch.set_alpha(0.95)
    for sp in ["top", "right"]:
        ax_in.spines[sp].set_visible(False)

    axB.set_xlim(0.45, 1.38)
    axB.set_ylim(-24.0, 6.0)
    axB.set_xlabel(r"Aggregate Buy-Side Demand $X(p; \omega)$")
    axB.set_ylabel(r"Log Price Change $p - p_1$ (%)")
    axB.set_title("Panel B: Two-Clientele Air Pocket & Skew", fontweight="bold", pad=9)
    axB.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.0)
    axB.grid(alpha=0.22, lw=0.5)

    # -------------------------------------------------------------------------
    # PANEL C: Phase Diagram Synced to ONE Unified Empirical Shiller Series
    # -------------------------------------------------------------------------
    axC = fig.add_subplot(gs[0, 2])
    cape_grid = np.linspace(22.0, 46.5, 140)
    g_star_I = np.zeros_like(cape_grid)
    g_star_0 = np.zeros_like(cape_grid)
    g_benign = np.zeros_like(cape_grid)

    for idx, c_val in enumerate(cape_grid):
        z_c = p.z_of_cape(c_val)
        comp_c = air_pocket_and_crash_components(z_c, p, p.lambda_I, omega=p.omega)
        g_star_I[idx] = 100.0 * comp_c["g_star_95_lam"]
        g_star_0[idx] = 100.0 * comp_c["g_star_95_0"]
        g_benign[idx] = 100.0 * comp_c["g_benign"]

    _, _, _, z_star = capitulation_thresholds(p, p.lambda_I)
    cape_star = p.cape_of_z(z_star)

    y_min, y_max = -32.0, 56.0
    axC.fill_between(cape_grid, y_min, np.minimum(g_star_I, y_max), color=C_LIGHT_RED, alpha=0.72, zorder=0)
    mask_cap = cape_grid >= cape_star
    upper_r2 = np.maximum(g_star_I, np.minimum(g_benign, y_max))
    axC.fill_between(cape_grid, g_star_I, upper_r2, where=mask_cap, color=C_LIGHT_AMB, alpha=0.68, zorder=0)
    lower_r1 = np.where(mask_cap, np.maximum(g_star_I, g_benign), g_star_I)
    axC.fill_between(cape_grid, np.clip(lower_r1, y_min, y_max), y_max, color=C_LIGHT_TEAL, alpha=0.45, zorder=0)

    axC.plot(cape_grid, g_star_I, color=C_CRIMSON, lw=2.3, label=r"Crash Boundary $g^*(\mathrm{CAPE}; \lambda_I, \omega)$", zorder=4)
    axC.plot(cape_grid, g_star_0, color=C_SLATE, lw=1.3, ls="--", label=r"No-Capitulation $g^*(\mathrm{CAPE}; \lambda_A=0)$", zorder=3)
    axC.plot(cape_grid[mask_cap], g_benign[mask_cap], color=C_TEAL, lw=1.8, ls="-.", label=r"Discipline Frontier $g_{\mathrm{benign}}$", zorder=4)
    axC.axvline(cape_star, color=C_AMBER, lw=1.0, ls=":", alpha=0.9, zorder=2)

    # Exact unified empirical coordinates from shiller_monthly.csv (trailing_12m_nom_e_growth)
    e00 = emp_eps["2000-08"]
    e01 = emp_eps["2001-03"]
    e07 = emp_eps["2007-12"]
    e21 = emp_eps["2021-06"]
    e25 = emp_eps["2025-02"]
    e26o = emp_eps["2026-10"]
    e26n = emp_eps["2026-11-27"]

    plot_eps = [
        (e00["cape"], 100*e00["g_nom_log"], "2000-08\n(Peak)", C_CRIMSON, "X", (44.0, 29.0), "center"),
        (e01["cape"], 100*e01["g_nom_log"], "2001-03\n(EPS Bust)", C_CRIMSON, "x", (34.8, -17.5), "left"),
        (e07["cape"], 100*e07["g_nom_log"], "2007-12\n(Pre-GFC)", C_CRIMSON, "X", (28.5, -24.5), "left"),
        (e21["cape"], 100*e21["g_nom_log"], "2021-06\n(EPS Boom)", C_TEAL, "o", (36.8, 51.8), "center"),
        (e25["cape"], 100*e25["g_nom_log"], "2025-02\n(−18.9% AP)", "#B45309", "D", (28.2, 4.0), "center"),
        (e26o["cape"], 100*e26o["g_nom_log"], "Oct 2026\n(−11.6% AP)", "#9A3412", "s", (40.1, 35.0), "center"),
        (e26n["cape"], 100*e26n["g_nom_log"], "Nov 27, 2026\n(MTM 37.7)", C_NAVY, "^", (29.2, 27.5), "center"),
    ]

    for c_ep, g_ep, lbl, col, mk, (tx, ty), ha_al in plot_eps:
        s_mk = 54 if mk != "x" else 44
        if mk == "x":
            axC.scatter([c_ep], [g_ep], color=col, marker=mk, s=s_mk, lw=1.6, zorder=7)
        else:
            axC.scatter([c_ep], [g_ep], color=col, marker=mk, s=s_mk, edgecolor="white", lw=0.8, zorder=7)
        axC.annotate(
            lbl, xy=(c_ep, g_ep), xytext=(tx, ty), ha=ha_al,
            fontsize=6.9, fontweight="bold", color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.8),
            zorder=8,
        )

    # Trajectory arrows: 2000-08 -> 2001-03 (Dot-com cliff plunge) & Oct 2026 -> Nov 27, 2026
    axC.annotate(
        "", xy=(e01["cape"] + 0.5, 100*e01["g_nom_log"] + 1.4),
        xytext=(e00["cape"] - 0.4, 100*e00["g_nom_log"] - 1.2),
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=1.15, ls=":", alpha=0.85),
        zorder=5,
    )
    axC.annotate(
        "", xy=(e26n["cape"] + 0.45, 100*e26n["g_nom_log"]),
        xytext=(e26o["cape"] - 0.45, 100*e26o["g_nom_log"]),
        arrowprops=dict(arrowstyle="->", color="#1E293B", lw=1.3),
        zorder=6,
    )
    # Downward fragility-cliff risk arrow from Nov 27, 2026 toward g*(37.71)
    axC.annotate(
        "", xy=(e26n["cape"], 14.5), xytext=(e26n["cape"], 100*e26n["g_nom_log"] - 2.3),
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=1.1, ls="--"),
        zorder=5,
    )

    # Clean note specifying unified empirical earnings metric + NIPA/FactSet comparison
    axC.text(
        0.985, 0.03,
        "Unified y-axis: Shiller 12M log nom. EPS\n"
        "(Sep 26: +22.8% log / +25.6% simple;\n"
        "NIPA +16.8%, FactSet fwd +33.6%)",
        transform=axC.transAxes, ha="right", va="bottom", fontsize=6.2, color="#334155",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
    )

    axC.text(22.25, 22.0, "REGIME I\nBenign\nExpansion", fontsize=6.9, fontweight="bold", color=C_TEAL, va="top")
    axC.text(46.0, 48.0, "REGIME II\nAir-Pocket\nTug-of-War", fontsize=7.1, fontweight="bold", color="#B45309", ha="right", va="top")
    axC.text(46.0, -10.5, "REGIME III\nStructural\nCrash", fontsize=7.3, fontweight="bold", color=C_CRIMSON, ha="right", va="center")
    axC.text(cape_star - 0.3, -10.0, r"$\mathrm{CAPE}^*$" + f"={cape_star:.1f}", fontsize=6.9, color="#B45309", rotation=90, va="center", ha="right")

    axC.set_xlim(22.0, 46.5)
    axC.set_ylim(y_min, y_max)
    axC.set_xlabel("Initial Valuation Multiple (Shiller CAPE)")
    axC.set_ylabel("Shiller 12M Nominal Log EPS Growth (%)")
    axC.set_title(r"Panel C: Phase Diagram & Buffer $g^*$ (Unified Shiller)", fontweight="bold", pad=9)
    axC.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.4)
    axC.grid(alpha=0.22, lw=0.5)

    fig.suptitle(
        "Equilibrium Valuation Capitulation, Two-Clientele Air Pockets, and the Fundamental Cash-Flow Buffer",
        fontsize=11.8, fontweight="bold", y=0.965, color="#0F172A",
    )

    pdf_path = os.path.join(out_dir, "fig1_structural_model.pdf")
    png_path = os.path.join(out_dir, "fig1_structural_model.png")
    fig.savefig(pdf_path, format="pdf", dpi=300)
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved Round-2 publication figures:\n  {pdf_path}\n  {png_path}")


if __name__ == "__main__":
    base_dir = "/Users/JustinJu/Downloads/Market_behaviour_Essay"
    params = ModelParams()
    results = run_full_verification(params, base_dir)

    tables_dir = os.path.join(base_dir, "output", "tables")
    os.makedirs(tables_dir, exist_ok=True)
    json_path = os.path.join(tables_dir, "structural_model_verification.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved verification summary JSON: {json_path}")

    figs_dir = os.path.join(base_dir, "output", "figures")
    generate_theory_figure(params, base_dir, figs_dir)
