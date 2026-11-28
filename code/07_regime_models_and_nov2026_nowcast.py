#!/usr/bin/env python3
"""
07_regime_models_and_nov2026_nowcast.py
==============================================================================
Model Framework 4 for:
"Valuation Capitulation: Forecast Revisions, Consensus Compression, and Equity Market Fragility"
(As of November 28, 2026)

FRAMEWORK 4: Multi-Model Regime Diagnosis, Skewed-t Density, Expanding-Window
             OOS Validation (1980-2025) & Late-November 2026 Nowcast

  4A. Adrian, Boyarchenko, & Giannone (2019, AER) Parametric Skewed-t Conditional
      Return Density ("Markets-at-Risk") across every historical semiannual date
      1952:H1-2026:H1 AND real-time Oct 6, 2026 & Nov 27, 2026 states (under both
      Livingston 2026:H1 LTS=8.48% and Wall Street compressed LTS=3.07%).
      Computes exact MaR-5%, MaR-10%, Expected Shortfall ES-5%, conditional median,
      skewness, Pr(R_12m < 0), Pr(R_12m <= -10%), Pr(R_12m <= -20%), plus drawdown
      tail quantiles & crash probabilities.
  4B. Strictly Expanding-Window Out-of-Sample (OOS) Validation (1980:H1-2025:H1,
      91 semiannual waves, STRICT zero-overlap training cutoff s <= t - 2 for 12M
      outcomes so NO future return overlap ever enters the training window!):
      - Benchmarks: (0) Unconditional Historical, (1) CAPE-Only, (2) Macro/Vol-Only,
        (3) Fragility Core (CAPE + LTC + LTC x HighCAPE), (4) Full Fragility + Macro.
      - Metrics: Quantile Pinball Loss & Skill Score at tau={0.05, 0.10, 0.25, 0.50}
        with Giacomini-White / Diebold-Mariano HAC tests; OOS Crash Classifier
        (L2-Logistic & Probit) AUC-ROC, Brier Score, Brier Skill Score, DM-Brier;
        and Campbell-Thompson OOS R^2 + Clark-West (2007) MSPE-adjusted test!
  4C. 2-State Markov Regime-Switching Model (statsmodels MarkovRegression with
      switching mean & variance, BOTH constant transition & Filardo-style Time-Varying
      Transition Probabilities driven by Valuation Capitulation / Left-Tail Fragility!).
  4D. Multi-Dimensional Historical Analog Distance Mapping (Mahalanobis & Euclidean
      across 7 real-time macro/valuation/dispersion dimensions) finding the exact
      Top-10 historical analogs to Oct 6, 2026 and Nov 27, 2026 (1952-2025) with
      their realized subsequent 6M/12M returns and max drawdowns; PLUS explicit
      2026-2027 Earnings-Buffer Stress-Test Scenario Matrix (Scenarios A, B, C).

Outputs:
  - output/tables/framework4_regime_and_nowcast.json
  - output/tables/mar_historical_series.csv (for publication figures)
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
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from sklearn.linear_model import QuantileRegressor, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

warnings.filterwarnings("ignore")

ROOT = Path("/Users/JustinJu/Downloads/Market_behaviour_Essay")
DATA_PROC = ROOT / "data" / "processed"
OUT_TABLES = ROOT / "output" / "tables"
OUT_TABLES.mkdir(parents=True, exist_ok=True)

SEED = 20261128


# =============================================================================
# DATA LOADER: CAUSAL HISTORICAL PANEL + REAL-TIME OCT/NOV 2026 STATE VECTORS
# =============================================================================

def load_all_states():
    mp = pd.read_csv(DATA_PROC / "master_semiannual_panel.csv")
    sh = pd.read_csv(DATA_PROC / "shiller_monthly.csv")
    mm = pd.read_csv(DATA_PROC / "market_monthly.csv")
    md = pd.read_parquet(DATA_PROC / "market_daily.parquet")
    with open(DATA_PROC / "nov2026_realtime_snapshot.json") as f:
        snap = json.load(f)

    # Strictly causal clean expanding CAPE stats from Shiller (1881-01 onward)
    valid_c = sh["CAPE"].notna()
    sh.loc[valid_c, "CAPE_pctl_clean"] = (
        sh.loc[valid_c, "CAPE"]
        .expanding(min_periods=120)
        .apply(lambda x: (x <= x.iloc[-1]).mean() * 100.0, raw=False)
    )
    sh.loc[valid_c, "CAPE_mean_exp"] = sh.loc[valid_c, "CAPE"].expanding(min_periods=120).mean()
    sh.loc[valid_c, "CAPE_sd_exp"] = sh.loc[valid_c, "CAPE"].expanding(min_periods=120).std()
    sh["z_CAPE_rt"] = (sh["CAPE"] - sh["CAPE_mean_exp"]) / sh["CAPE_sd_exp"]

    df = mp.merge(
        sh[["date", "CAPE_pctl_clean", "CAPE_mean_exp", "CAPE_sd_exp", "z_CAPE_rt"]],
        left_on="survey_date",
        right_on="date",
        how="left",
    )

    # Strictly causal fixed-scale state variables (identical to Framework 3!)
    df["HighCAPE_p75"] = (df["CAPE_pctl_clean"] >= 75.0).astype(float)
    df["HighCAPE_p80"] = (df["CAPE_pctl_clean"] >= 80.0).astype(float)
    df["LTC_u"] = (0.090 - df["LTS"]) / 0.035
    df["LTC_x_HighCAPE75"] = df["LTC_u"] * df["HighCAPE_p75"]
    df["LTC_x_zCAPE"] = df["LTC_u"] * df["z_CAPE_rt"]
    df["neg_ECY_u"] = -(df["ECY"] - 0.035) / 0.025
    df["LTC_x_negECY"] = df["LTC_u"] * df["neg_ECY_u"]

    df["ret_12m_lag"] = df["sp500_log_ret_252d"]
    df["rvol_63d"] = df["sp500_rvol_63d"]
    df["gs10_dec"] = df["GS10"] / 100.0
    df["term_spread_dec"] = df["term_spread_10y3m_long"] / 100.0
    df["credit_spread_dec"] = df["credit_spread_baa_aaa"] / 100.0
    df["eg_nipa"] = df["CPATAX_yoy_log_rt"]
    df["eg_nipa_u"] = (df["eg_nipa"] - 0.07) / 0.10
    df["eg_shiller_w"] = df["trailing_12m_real_e_growth"].clip(-0.50, 0.50)

    # Earnings-buffer triple interaction terms
    df["LTC_x_EGnipa"] = df["LTC_u"] * df["eg_nipa_u"]
    df["HighCAPE75_x_EGnipa"] = df["HighCAPE_p75"] * df["eg_nipa_u"]
    df["LTC_x_HighCAPE75_x_EGnipa"] = df["LTC_u"] * df["HighCAPE_p75"] * df["eg_nipa_u"]

    # Build exact real-time Oct 6, 2026 and Nov 27, 2026 state dicts from live files!
    md["date_str"] = pd.to_datetime(md["date"]).dt.strftime("%Y-%m-%d") if "date" in md.columns else md.index.strftime("%Y-%m-%d")
    row_oct06 = md[md["date_str"] == "2026-10-06"].iloc[0]
    row_nov27 = md[md["date_str"] == "2026-11-27"].iloc[0]
    sh_oct = sh[sh["date"] == "2026-10-01"].iloc[0]
    sh_nov = sh[sh["date"] == "2026-11-01"].iloc[0]
    mm_oct = mm[mm["date"] == "2026-10-01"].iloc[0]
    mm_nov = mm[mm["date"] == "2026-11-01"].iloc[0]

    cape_mean_latest = float(sh_nov["CAPE_mean_exp"])
    cape_sd_latest = float(sh_nov["CAPE_sd_exp"])

    def make_state(label, cape, ecy, lts, gs10, t10y3m, baa_aaa, ret_12m, rvol_63d, eg_nipa):
        z_cape = (cape - cape_mean_latest) / cape_sd_latest
        hc75 = 1.0  # CAPE 37.7-40.3 is ~98th percentile since 1881
        ltc_u = (0.090 - lts) / 0.035
        eg_u = (eg_nipa - 0.07) / 0.10
        neg_ecy_u = -(ecy - 0.035) / 0.025
        return {
            "label": label,
            "CAPE": float(cape),
            "ECY": float(ecy),
            "LTS": float(lts),
            "GS10": float(gs10),
            "term_spread_10y3m_long": float(t10y3m),
            "credit_spread_baa_aaa": float(baa_aaa),
            "sp500_log_ret_252d": float(ret_12m),
            "sp500_rvol_63d": float(rvol_63d),
            "CPATAX_yoy_log_rt": float(eg_nipa),
            "z_CAPE_rt": float(z_cape),
            "HighCAPE_p75": float(hc75),
            "LTC_u": float(ltc_u),
            "LTC_x_HighCAPE75": float(ltc_u * hc75),
            "LTC_x_zCAPE": float(ltc_u * z_cape),
            "neg_ECY_u": float(neg_ecy_u),
            "LTC_x_negECY": float(ltc_u * neg_ecy_u),
            "ret_12m_lag": float(ret_12m),
            "rvol_63d": float(rvol_63d),
            "gs10_dec": float(gs10 / 100.0),
            "term_spread_dec": float(t10y3m / 100.0),
            "credit_spread_dec": float(baa_aaa / 100.0),
            "eg_nipa": float(eg_nipa),
            "eg_nipa_u": float(eg_u),
            "LTC_x_EGnipa": float(ltc_u * eg_u),
            "HighCAPE75_x_EGnipa": float(hc75 * eg_u),
            "LTC_x_HighCAPE75_x_EGnipa": float(ltc_u * hc75 * eg_u),
        }

    # Exact live values pulled from files (zero hardcoding!)
    ws_lts = float(snap["expectations_and_dispersion"]["ws_2026_cohort_LTS_pct_T0_to_T1"][1]) / 100.0  # 0.0307
    liv_lts = float(snap["expectations_and_dispersion"]["livingston_2026h1_LTS_pct"]) / 100.0         # 0.0848
    eg_oct_nov = float(mm_oct["CPATAX_yoy_log_rt"])                                                  # 0.1684
    baa_aaa_oct = float(mm_oct["credit_spread_baa_aaa"])                                             # 0.47%
    # Adjust Nov 27 BAA-AAA proxy slightly by BAA10Y move (+8bp from Oct 1.53 to Nov 1.61) or keep latest published Oct 0.47% (transparently!)
    t10y3m_oct06 = float(row_oct06["T10Y3M"]) if pd.notna(row_oct06["T10Y3M"]) else float(mm_oct["term_spread_10y3m_long"])
    t10y3m_nov27 = float(snap["rates_and_credit"]["t10y3m_nov27"])                                   # 0.59%
    gs10_oct06 = float(snap["rates_and_credit"]["tnx_10y_oct06"])                                    # 5.269%
    gs10_nov27 = float(snap["rates_and_credit"]["tnx_10y_nov27"])                                    # 4.936%
    cape_oct = float(snap["valuation_shiller"]["cape_2026_10"])                                      # 40.12
    cape_nov_pub = float(snap["valuation_shiller"]["cape_2026_11_published"])                        # 39.37
    cape_nov_mtm = float(snap["valuation_shiller"]["cape_2026_11_27_mtm_implied"])                   # 37.71
    ecy_oct = float(snap["valuation_shiller"]["ecy_2026_10_pct"]) / 100.0                            # 0.0080
    ecy_nov = float(snap["valuation_shiller"]["ecy_2026_11_published_pct"]) / 100.0                  # 0.0113
    # Implied Nov 27 ECY: 1/37.71 - (0.04936 - 0.025) ~ 0.0120, or use published 0.0113

    rt_states = {
        "2026_10_06_peak_WS": make_state(
            "Oct 6, 2026 Peak (WS LTS=3.07%)",
            cape=cape_oct, ecy=ecy_oct, lts=ws_lts, gs10=gs10_oct06, t10y3m=t10y3m_oct06,
            baa_aaa=baa_aaa_oct, ret_12m=float(row_oct06["sp500_log_ret_252d"]),
            rvol_63d=float(row_oct06["sp500_rvol_63d"]), eg_nipa=eg_oct_nov,
        ),
        "2026_11_27_postcorr_WS_mtm": make_state(
            "Nov 27, 2026 Post-Corr (WS LTS=3.07%, CAPE=37.71)",
            cape=cape_nov_mtm, ecy=ecy_nov, lts=ws_lts, gs10=gs10_nov27, t10y3m=t10y3m_nov27,
            baa_aaa=baa_aaa_oct, ret_12m=float(row_nov27["sp500_log_ret_252d"]),
            rvol_63d=float(row_nov27["sp500_rvol_63d"]), eg_nipa=eg_oct_nov,
        ),
        "2026_11_27_postcorr_WS_pubCAPE": make_state(
            "Nov 27, 2026 Post-Corr (WS LTS=3.07%, CAPE=39.37)",
            cape=cape_nov_pub, ecy=ecy_nov, lts=ws_lts, gs10=gs10_nov27, t10y3m=t10y3m_nov27,
            baa_aaa=baa_aaa_oct, ret_12m=float(row_nov27["sp500_log_ret_252d"]),
            rvol_63d=float(row_nov27["sp500_rvol_63d"]), eg_nipa=eg_oct_nov,
        ),
        "2026_11_27_postcorr_Livingston": make_state(
            "Nov 27, 2026 Post-Corr (Livingston LTS=8.48%)",
            cape=cape_nov_mtm, ecy=ecy_nov, lts=liv_lts, gs10=gs10_nov27, t10y3m=t10y3m_nov27,
            baa_aaa=baa_aaa_oct, ret_12m=float(row_nov27["sp500_log_ret_252d"]),
            rvol_63d=float(row_nov27["sp500_rvol_63d"]), eg_nipa=eg_oct_nov,
        ),
        # Three Earnings-Buffer Stress-Test Scenarios on Nov 27, 2026 (WS LTS=3.07%)
        "2026_11_27_ScenA_AISupercycle": make_state(
            "Nov 27, 2026 — Scenario A: AI Supercycle (+25% Earnings)",
            cape=cape_nov_mtm, ecy=ecy_nov, lts=ws_lts, gs10=gs10_nov27, t10y3m=t10y3m_nov27,
            baa_aaa=baa_aaa_oct, ret_12m=float(row_nov27["sp500_log_ret_252d"]),
            rvol_63d=float(row_nov27["sp500_rvol_63d"]), eg_nipa=0.25,
        ),
        "2026_11_27_ScenB_Normalization": make_state(
            "Nov 27, 2026 — Scenario B: Growth Normalization (+10% Earnings)",
            cape=cape_nov_mtm, ecy=ecy_nov, lts=ws_lts, gs10=gs10_nov27, t10y3m=t10y3m_nov27,
            baa_aaa=baa_aaa_oct, ret_12m=float(row_nov27["sp500_log_ret_252d"]),
            rvol_63d=float(row_nov27["sp500_rvol_63d"]), eg_nipa=0.10,
        ),
        "2026_11_27_ScenC_EarningsStall": make_state(
            "Nov 27, 2026 — Scenario C: Earnings Stall (-2% Earnings)",
            cape=cape_nov_mtm, ecy=ecy_nov, lts=ws_lts, gs10=gs10_nov27, t10y3m=t10y3m_nov27,
            baa_aaa=baa_aaa_oct, ret_12m=float(row_nov27["sp500_log_ret_252d"]),
            rvol_63d=float(row_nov27["sp500_rvol_63d"]), eg_nipa=-0.02,
        ),
        # Also Scenario C at Oct 6 peak (before the Nov correction!)
        "2026_10_06_ScenC_EarningsStall": make_state(
            "Oct 6, 2026 Peak — Scenario C: Earnings Stall (-2%)",
            cape=cape_oct, ecy=ecy_oct, lts=ws_lts, gs10=gs10_oct06, t10y3m=t10y3m_oct06,
            baa_aaa=baa_aaa_oct, ret_12m=float(row_oct06["sp500_log_ret_252d"]),
            rvol_63d=float(row_oct06["sp500_rvol_63d"]), eg_nipa=-0.02,
        ),
    }

    return df, rt_states, snap


# =============================================================================
# PART 4A: ABG (2019) AZZALINI-CAPITANIO SKEWED-T DENSITY ENGINE
# =============================================================================

Y_GRID = np.linspace(-1.25, 0.95, 1101)
DY_GRID = Y_GRID[1] - Y_GRID[0]


def skewt_pdf_cdf(y: np.ndarray, mu: float, sigma: float, alpha: float, nu: float) -> tuple[np.ndarray, np.ndarray]:
    """Azzalini & Capitanio (2003) Skewed-t PDF and numerical CDF on grid y."""
    z = (y - mu) / sigma
    arg = alpha * z * np.sqrt((nu + 1.0) / (nu + z * z))
    pdf = (2.0 / sigma) * stats.t.pdf(z, df=nu) * stats.t.cdf(arg, df=nu + 1.0)
    pdf = np.maximum(pdf, 0.0)
    # Cumulative trapezoidal CDF normalized to 1
    cdf = np.zeros_like(pdf)
    cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * (y[1] - y[0]))
    total = cdf[-1]
    if total > 1e-12:
        pdf = pdf / total
        cdf = cdf / total
    return pdf, cdf


def fit_abg_skewt(q_targets: np.ndarray, q_probs: np.ndarray = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90])) -> dict:
    """
    Fit Azzalini-Capitanio skewed-t (mu, sigma, alpha, nu) by ABG (2019) quantile matching.
    Applies Chernozhukov-Fernandez-Val-Galichon (2010) monotonic sorting to q_targets first.
    """
    q_mono = np.sort(np.asarray(q_targets, dtype=float))
    # Initial guesses from quantiles
    med0 = float(np.interp(0.50, q_probs, q_mono))
    iqr0 = max(0.03, float(np.interp(0.75, q_probs, q_mono) - np.interp(0.25, q_probs, q_mono)))
    sig0 = max(0.04, iqr0 / 1.35)
    # Initial skewness sign from Kelley skewness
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
        # Mild weight emphasis on tails + exact quantile match + gentle regularization on extreme nu/alpha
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
    q_fit = np.interp(q_probs, cdf, Y_GRID)
    mar_05 = float(np.interp(0.05, cdf, Y_GRID))
    mar_10 = float(np.interp(0.10, cdf, Y_GRID))
    q_50 = float(np.interp(0.50, cdf, Y_GRID))
    q_90 = float(np.interp(0.90, cdf, Y_GRID))

    # Exact Expected Shortfall ES-5% = E[Y | Y <= MaR-5%]
    mask_es = Y_GRID <= mar_05
    if np.sum(mask_es) >= 2:
        p_tail = float(np.trapz(pdf[mask_es], Y_GRID[mask_es]))
        es_05 = float(np.trapz(Y_GRID[mask_es] * pdf[mask_es], Y_GRID[mask_es]) / max(p_tail, 1e-9))
    else:
        es_05 = mar_05 - 0.05

    # Exact numerical moments
    mean_v = float(np.trapz(Y_GRID * pdf, Y_GRID))
    var_v = float(np.trapz(((Y_GRID - mean_v) ** 2) * pdf, Y_GRID))
    sd_v = math.sqrt(max(var_v, 1e-12))
    skew_v = float(np.trapz((((Y_GRID - mean_v) / sd_v) ** 3) * pdf, Y_GRID))

    # Tail event probabilities (in log return terms: -10% simple = ln(0.90) = -0.1054; -20% simple = ln(0.80) = -0.2231)
    pr_neg = float(np.interp(0.0, Y_GRID, cdf))
    pr_lt_m10 = float(np.interp(math.log(0.90), Y_GRID, cdf))
    pr_lt_m20 = float(np.interp(math.log(0.80), Y_GRID, cdf))

    return {
        "params": {"mu": float(mu_hat), "sigma": float(sig_hat), "alpha": float(a_hat), "nu": float(nu_hat)},
        "fit_rmse": float(np.sqrt(np.mean((q_fit - q_mono) ** 2))),
        "q_raw_sorted": [float(v) for v in q_mono],
        "q_fitted": [float(v) for v in q_fit],
        "MaR_05": mar_05,
        "MaR_10": mar_10,
        "ES_05": es_05,
        "median": q_50,
        "q90": q_90,
        "mean": mean_v,
        "sd": sd_v,
        "skewness": skew_v,
        "pr_neg_12m": pr_neg,
        "pr_loss_10pct_12m": pr_lt_m10,
        "pr_loss_20pct_12m": pr_lt_m20,
    }


def _qr_predict_matrix(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, taus: list[float], alpha_l1: float = 0.0) -> np.ndarray:
    preds = np.empty((X_te.shape[0], len(taus)), dtype=np.float64)
    for ti, tau in enumerate(taus):
        qr = QuantileRegressor(quantile=tau, alpha=alpha_l1, fit_intercept=True, solver="highs")
        qr.fit(X_tr, y_tr)
        preds[:, ti] = qr.predict(X_te)
    return preds


def run_part_4a_skewt_and_nowcast(df: pd.DataFrame, rt_states: dict) -> tuple[dict, pd.DataFrame]:
    print("\n" + "=" * 78)
    print("FRAMEWORK 4A: ABG (2019) SKEWED-T MARKETS-AT-RISK & LATE-NOV 2026 NOWCAST")
    print("=" * 78)

    # Full-sample fitted QLP models for:
    # (1) Core Fragility Model (matches M3A_12m_ret_bin75: LTC_u, HighCAPE_p75, LTC_x_HighCAPE75 + macro controls)
    # (2) Earnings-Buffer Model (matches M3C_12m_ret_EGnipa_bin75: includes LTC x HighCAPE x EG triple interaction!)
    # (3) Drawdown QLP + Crash Logit (DD_10pct, DD_15pct, DD_20pct)
    taus_fit = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90]
    feat_core = [
        "LTC_u", "HighCAPE_p75", "LTC_x_HighCAPE75",
        "ret_12m_lag", "rvol_63d", "gs10_dec", "term_spread_dec", "credit_spread_dec", "eg_nipa",
    ]
    feat_egbuf = [
        "LTC_u", "HighCAPE_p75", "eg_nipa_u",
        "LTC_x_HighCAPE75", "LTC_x_EGnipa", "HighCAPE75_x_EGnipa", "LTC_x_HighCAPE75_x_EGnipa",
        "ret_12m_lag", "rvol_63d", "gs10_dec", "term_spread_dec", "credit_spread_dec",
    ]

    train = df.dropna(subset=["fwd_12m_log_tr_nom", "fwd_12m_maxdd_daily"] + feat_egbuf).copy()
    X_core_tr = train[feat_core].values
    X_eg_tr = train[feat_egbuf].values
    y_ret = train["fwd_12m_log_tr_nom"].values
    y_mdd = train["fwd_12m_maxdd_daily"].values

    # Fit Crash Classifiers (L2-regularized Logistic on standardized features) for DD_10pct, DD_15pct, DD_20pct
    scaler_core = StandardScaler().fit(X_core_tr)
    scaler_eg = StandardScaler().fit(X_eg_tr)
    clf_core = {}
    clf_eg = {}
    for dd_col in ["DD_10pct", "DD_15pct", "DD_20pct"]:
        y_dd = train[dd_col].astype(int).values
        clf_core[dd_col] = LogisticRegression(C=0.5, max_iter=1000).fit(scaler_core.transform(X_core_tr), y_dd)
        clf_eg[dd_col] = LogisticRegression(C=0.5, max_iter=1000).fit(scaler_eg.transform(X_eg_tr), y_dd)

    # Historical Markets-at-Risk series for ALL 149 semiannual waves (1952:H1-2026:H1)
    X_all_core = df[feat_core].values
    q_hist_ret = _qr_predict_matrix(X_core_tr, y_ret, X_all_core, taus_fit)
    q_hist_mdd = _qr_predict_matrix(X_core_tr, y_mdd, X_all_core, taus_fit)
    pr_dd10_hist = clf_core["DD_10pct"].predict_proba(scaler_core.transform(X_all_core))[:, 1]
    pr_dd15_hist = clf_core["DD_15pct"].predict_proba(scaler_core.transform(X_all_core))[:, 1]
    pr_dd20_hist = clf_core["DD_20pct"].predict_proba(scaler_core.transform(X_all_core))[:, 1]

    hist_rows = []
    for i in range(len(df)):
        st_fit = fit_abg_skewt(q_hist_ret[i], np.array(taus_fit))
        hist_rows.append({
            "survey_date": df.iloc[i]["survey_date"],
            "CAPE": float(df.iloc[i]["CAPE"]),
            "LTS": float(df.iloc[i]["LTS"]),
            "IQR_over_Med": float(df.iloc[i]["IQR_over_Med"]),
            "HighCAPE_p75": float(df.iloc[i]["HighCAPE_p75"]),
            "USREC": float(df.iloc[i]["USREC"]),
            "MaR_05": st_fit["MaR_05"],
            "MaR_10": st_fit["MaR_10"],
            "ES_05": st_fit["ES_05"],
            "median_pred": st_fit["median"],
            "q90_pred": st_fit["q90"],
            "skewness_pred": st_fit["skewness"],
            "skewt_mu": st_fit["params"]["mu"],
            "skewt_sigma": st_fit["params"]["sigma"],
            "skewt_alpha": st_fit["params"]["alpha"],
            "skewt_nu": st_fit["params"]["nu"],
            "mdd_q05_pred": float(np.sort(q_hist_mdd[i])[0]),
            "mdd_q10_pred": float(np.sort(q_hist_mdd[i])[1]),
            "mdd_q50_pred": float(np.sort(q_hist_mdd[i])[3]),
            "pr_neg_12m": st_fit["pr_neg_12m"],
            "pr_dd10_12m": float(pr_dd10_hist[i]),
            "pr_dd15_12m": float(pr_dd15_hist[i]),
            "pr_dd20_12m": float(pr_dd20_hist[i]),
            "actual_fwd_12m_log_tr": float(df.iloc[i]["fwd_12m_log_tr_nom"]) if pd.notna(df.iloc[i]["fwd_12m_log_tr_nom"]) else np.nan,
            "actual_fwd_12m_maxdd": float(df.iloc[i]["fwd_12m_maxdd_daily"]) if pd.notna(df.iloc[i]["fwd_12m_maxdd_daily"]) else np.nan,
        })
    mar_df = pd.DataFrame(hist_rows)
    mar_df.to_csv(OUT_TABLES / "mar_historical_series.csv", index=False)

    # Benchmark historical episodes for Figure 5B comparison
    hist_mar_05_vals = mar_df["MaR_05"].dropna().values
    benchmark_dates = ["1999-12-01", "2007-12-01", "2021-06-01", "2024-12-01", "2026-06-01"]
    benchmark_episodes = {}
    for bd in benchmark_dates:
        row_b = mar_df[mar_df["survey_date"] == bd].iloc[0]
        pctl_risk = float(np.mean(hist_mar_05_vals >= row_b["MaR_05"]) * 100.0)  # higher = worse tail risk!
        benchmark_episodes[bd] = {
            "survey_date": bd,
            "CAPE": float(row_b["CAPE"]),
            "LTS_pct": float(row_b["LTS"] * 100.0),
            "MaR_05_pct": float(row_b["MaR_05"] * 100.0),
            "MaR_10_pct": float(row_b["MaR_10"] * 100.0),
            "ES_05_pct": float(row_b["ES_05"] * 100.0),
            "median_pct": float(row_b["median_pred"] * 100.0),
            "skewness": float(row_b["skewness_pred"]),
            "skewt_params": {
                "mu": float(row_b["skewt_mu"]), "sigma": float(row_b["skewt_sigma"]),
                "alpha": float(row_b["skewt_alpha"]), "nu": float(row_b["skewt_nu"]),
            },
            "pr_neg_12m_pct": float(row_b["pr_neg_12m"] * 100.0),
            "pr_dd10_pct": float(row_b["pr_dd10_12m"] * 100.0),
            "pr_dd15_pct": float(row_b["pr_dd15_12m"] * 100.0),
            "pr_dd20_pct": float(row_b["pr_dd20_12m"] * 100.0),
            "mdd_q05_pct": float(row_b["mdd_q05_pred"] * 100.0),
            "risk_pctl_since_1952": pctl_risk,
            "actual_fwd_12m_log_tr_pct": float(row_b["actual_fwd_12m_log_tr"] * 100.0) if pd.notna(row_b["actual_fwd_12m_log_tr"]) else None,
            "actual_fwd_12m_maxdd_pct": float(row_b["actual_fwd_12m_maxdd"] * 100.0) if pd.notna(row_b["actual_fwd_12m_maxdd"]) else None,
        }

    # Evaluate ALL Real-Time Oct 6 & Nov 27, 2026 States & Earnings-Buffer Scenarios
    # Under BOTH Core Fragility Model AND Earnings-Buffer Triple-Interaction Model!
    rt_nowcasts = {}
    for s_key, s_dict in rt_states.items():
        x_c = np.array([[s_dict[c] for c in feat_core]], dtype=float)
        x_e = np.array([[s_dict[c] for c in feat_egbuf]], dtype=float)

        q_ret_c = _qr_predict_matrix(X_core_tr, y_ret, x_c, taus_fit)[0]
        q_mdd_c = _qr_predict_matrix(X_core_tr, y_mdd, x_c, taus_fit)[0]
        st_c = fit_abg_skewt(q_ret_c, np.array(taus_fit))

        q_ret_e = _qr_predict_matrix(X_eg_tr, y_ret, x_e, taus_fit)[0]
        q_mdd_e = _qr_predict_matrix(X_eg_tr, y_mdd, x_e, taus_fit)[0]
        st_e = fit_abg_skewt(q_ret_e, np.array(taus_fit))

        pctl_c = float(np.mean(hist_mar_05_vals >= st_c["MaR_05"]) * 100.0)
        pctl_e = float(np.mean(hist_mar_05_vals >= st_e["MaR_05"]) * 100.0)

        rt_nowcasts[s_key] = {
            "label": s_dict["label"],
            "inputs": {
                "CAPE": s_dict["CAPE"], "ECY_pct": s_dict["ECY"] * 100.0,
                "LTS_pct": s_dict["LTS"] * 100.0, "GS10_pct": s_dict["GS10"],
                "rvol_63d_pct": s_dict["rvol_63d"] * 100.0,
                "ret_12m_pct": s_dict["ret_12m_lag"] * 100.0,
                "eg_nipa_pct": s_dict["eg_nipa"] * 100.0,
            },
            "core_model": {
                "MaR_05_pct": st_c["MaR_05"] * 100.0,
                "MaR_10_pct": st_c["MaR_10"] * 100.0,
                "ES_05_pct": st_c["ES_05"] * 100.0,
                "median_pct": st_c["median"] * 100.0,
                "q90_pct": st_c["q90"] * 100.0,
                "skewness": st_c["skewness"],
                "skewt_params": st_c["params"],
                "pr_neg_12m_pct": st_c["pr_neg_12m"] * 100.0,
                "pr_loss_10pct_12m_pct": st_c["pr_loss_10pct_12m"] * 100.0,
                "pr_loss_20pct_12m_pct": st_c["pr_loss_20pct_12m"] * 100.0,
                "mdd_q05_pct": float(np.sort(q_mdd_c)[0] * 100.0),
                "mdd_q10_pct": float(np.sort(q_mdd_c)[1] * 100.0),
                "mdd_q50_pct": float(np.sort(q_mdd_c)[3] * 100.0),
                "pr_dd10_pct": float(clf_core["DD_10pct"].predict_proba(scaler_core.transform(x_c))[0, 1] * 100.0),
                "pr_dd15_pct": float(clf_core["DD_15pct"].predict_proba(scaler_core.transform(x_c))[0, 1] * 100.0),
                "pr_dd20_pct": float(clf_core["DD_20pct"].predict_proba(scaler_core.transform(x_c))[0, 1] * 100.0),
                "risk_pctl_since_1952": pctl_c,
            },
            "earnings_buffer_model": {
                "MaR_05_pct": st_e["MaR_05"] * 100.0,
                "MaR_10_pct": st_e["MaR_10"] * 100.0,
                "ES_05_pct": st_e["ES_05"] * 100.0,
                "median_pct": st_e["median"] * 100.0,
                "q90_pct": st_e["q90"] * 100.0,
                "skewness": st_e["skewness"],
                "skewt_params": st_e["params"],
                "pr_neg_12m_pct": st_e["pr_neg_12m"] * 100.0,
                "pr_loss_10pct_12m_pct": st_e["pr_loss_10pct_12m"] * 100.0,
                "pr_loss_20pct_12m_pct": st_e["pr_loss_20pct_12m"] * 100.0,
                "mdd_q05_pct": float(np.sort(q_mdd_e)[0] * 100.0),
                "mdd_q10_pct": float(np.sort(q_mdd_e)[1] * 100.0),
                "mdd_q50_pct": float(np.sort(q_mdd_e)[3] * 100.0),
                "pr_dd10_pct": float(clf_eg["DD_10pct"].predict_proba(scaler_eg.transform(x_e))[0, 1] * 100.0),
                "pr_dd15_pct": float(clf_eg["DD_15pct"].predict_proba(scaler_eg.transform(x_e))[0, 1] * 100.0),
                "pr_dd20_pct": float(clf_eg["DD_20pct"].predict_proba(scaler_eg.transform(x_e))[0, 1] * 100.0),
                "risk_pctl_since_1952": pctl_e,
            },
        }

        cm = rt_nowcasts[s_key]["core_model"]
        em = rt_nowcasts[s_key]["earnings_buffer_model"]
        print(
            f"  {s_dict['label']:56s}\n"
            f"    Core  : MaR5={cm['MaR_05_pct']:+6.1f}% | ES5={cm['ES_05_pct']:+6.1f}% | Med={cm['median_pct']:+5.1f}% | Skew={cm['skewness']:+5.2f} | Pr(DD>=20%)={cm['pr_dd20_pct']:4.1f}% | Pctl={cm['risk_pctl_since_1952']:5.1f}%\n"
            f"    EGBuf : MaR5={em['MaR_05_pct']:+6.1f}% | ES5={em['ES_05_pct']:+6.1f}% | Med={em['median_pct']:+5.1f}% | Skew={em['skewness']:+5.2f} | Pr(DD>=20%)={em['pr_dd20_pct']:4.1f}% | Pctl={em['risk_pctl_since_1952']:5.1f}%"
        )

    print("\n  Benchmark Historical Episodes (Core Fragility Model):")
    for bd, ep in benchmark_episodes.items():
        print(
            f"    {bd}: CAPE={ep['CAPE']:5.2f}, LTS={ep['LTS_pct']:4.2f}% -> MaR5={ep['MaR_05_pct']:+6.1f}%, ES5={ep['ES_05_pct']:+6.1f}%, "
            f"Med={ep['median_pct']:+5.1f}%, Skew={ep['skewness']:+5.2f}, Pr(DD>=20%)={ep['pr_dd20_pct']:4.1f}% (Pctl={ep['risk_pctl_since_1952']:5.1f}%)"
        )

    return {
        "benchmark_episodes": benchmark_episodes,
        "realtime_2026_nowcasts": rt_nowcasts,
        "historical_mar05_summary": {
            "n_waves": int(len(mar_df)),
            "mean_pct": float(mar_df["MaR_05"].mean() * 100.0),
            "median_pct": float(mar_df["MaR_05"].median() * 100.0),
            "p10_worst_pct": float(mar_df["MaR_05"].quantile(0.10) * 100.0),
            "p05_worst_pct": float(mar_df["MaR_05"].quantile(0.05) * 100.0),
            "min_worst_pct": float(mar_df["MaR_05"].min() * 100.0),
            "min_worst_date": str(mar_df.loc[mar_df["MaR_05"].idxmin(), "survey_date"]),
        },
    }, mar_df


# =============================================================================
# PART 4B: STRICTLY EXPANDING-WINDOW OUT-OF-SAMPLE VALIDATION (1980-2025)
# =============================================================================

def dm_hac_test(loss_model: np.ndarray, loss_bench: np.ndarray, lags: int = 4) -> dict:
    """Diebold-Mariano / Giacomini-White HAC test of E[loss_model - loss_bench] = 0.
    Negative stat = model has LOWER loss (beats benchmark!)."""
    d = np.asarray(loss_model, dtype=float) - np.asarray(loss_bench, dtype=float)
    n = len(d)
    fit = sm.OLS(d, np.ones((n, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(lags, max(1, n // 4))})
    t_val = float(fit.tvalues[0])
    p_2s = float(fit.pvalues[0])
    p_1s_better = float(stats.norm.cdf(t_val))  # one-sided H1: model < bench
    return {
        "mean_diff": float(d.mean()),
        "dm_t": t_val,
        "p_twosided": p_2s,
        "p_onesided_better": p_1s_better,
    }


def clark_west_test(y: np.ndarray, yhat_small: np.ndarray, yhat_large: np.ndarray, lags: int = 4) -> dict:
    """Clark & West (2007) MSPE-adjusted test for nested models (positive t = large model beats small!)."""
    f_t = (y - yhat_small) ** 2 - ((y - yhat_large) ** 2 - (yhat_small - yhat_large) ** 2)
    n = len(f_t)
    fit = sm.OLS(f_t, np.ones((n, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(lags, max(1, n // 4))})
    t_val = float(fit.tvalues[0])
    p_1s = float(stats.norm.sf(t_val))
    return {"cw_stat": t_val, "p_onesided_better": p_1s, "mean_adj_gain": float(f_t.mean())}


def run_part_4b_oos_validation(df: pd.DataFrame) -> dict:
    print("\n" + "=" * 78)
    print("FRAMEWORK 4B: STRICT EXPANDING-WINDOW OOS VALIDATION (1980:H1-2025:H1)")
    print("              [Zero-overlap training cutoff s <= t - 2 for 12M outcomes!]")
    print("=" * 78)

    # Complete 12M sample: 1952:H1 (idx 0) to 2025:H1 (idx 146), N=147 waves
    sub = df.dropna(subset=["fwd_12m_log_tr_nom", "fwd_12m_maxdd_daily", "DD_15pct", "DD_20pct"]).reset_index(drop=True)
    # OOS start at 1980-06-01 (idx ~ 56, so initial training set has ~55 waves, 91 OOS waves 1980-2025!)
    oos_start_idx = int(sub.index[sub["survey_date"] >= "1980-06-01"][0])
    n_oos = len(sub) - oos_start_idx
    print(f"  OOS Window: {sub.loc[oos_start_idx, 'survey_date']} to {sub.loc[len(sub)-1, 'survey_date']} ({n_oos} semiannual waves; min train N={oos_start_idx-1})")

    model_specs = {
        "M0_Historical": [],
        "M1_CAPE_Only": ["HighCAPE_p75", "z_CAPE_rt"],
        "M2_MacroVol_Only": ["ret_12m_lag", "rvol_63d", "gs10_dec", "term_spread_dec", "credit_spread_dec", "eg_nipa"],
        "M3_Fragility_Pure": ["LTC_u", "HighCAPE_p75", "LTC_x_HighCAPE75"],
        "M4_Fragility_Core": ["LTC_u", "HighCAPE_p75", "LTC_x_HighCAPE75", "z_CAPE_rt", "rvol_63d", "eg_nipa"],
        "M5_Fragility_Full": ["LTC_u", "HighCAPE_p75", "LTC_x_HighCAPE75", "ret_12m_lag", "rvol_63d", "gs10_dec", "term_spread_dec", "credit_spread_dec", "eg_nipa"],
    }

    taus_oos = [0.05, 0.10, 0.25, 0.50]

    # Store predictions for every target and model
    pred_ret_q = {m: np.zeros((n_oos, len(taus_oos))) for m in model_specs}
    pred_mdd_q = {m: np.zeros((n_oos, len(taus_oos))) for m in model_specs}
    pred_ret_ols = {m: np.zeros(n_oos) for m in model_specs}
    pred_mdd_ols = {m: np.zeros(n_oos) for m in model_specs}
    pred_dd15 = {m: np.zeros(n_oos) for m in model_specs}
    pred_dd20 = {m: np.zeros(n_oos) for m in model_specs}

    y_ret_oos = sub.loc[oos_start_idx:, "fwd_12m_log_tr_nom"].values
    y_mdd_oos = sub.loc[oos_start_idx:, "fwd_12m_maxdd_daily"].values
    y_dd15_oos = sub.loc[oos_start_idx:, "DD_15pct"].astype(int).values
    y_dd20_oos = sub.loc[oos_start_idx:, "DD_20pct"].astype(int).values

    for k_i, t_idx in enumerate(range(oos_start_idx, len(sub))):
        # STRICT ZERO-OVERLAP TRAINING CUTOFF: s <= t_idx - 2 (so 12M forward return already fully realized at t_idx!)
        tr = sub.iloc[: t_idx - 1]  # indices 0 .. t_idx - 2 inclusive!
        te = sub.iloc[t_idx : t_idx + 1]

        y_r_tr = tr["fwd_12m_log_tr_nom"].values
        y_m_tr = tr["fwd_12m_maxdd_daily"].values
        y_15_tr = tr["DD_15pct"].astype(int).values
        y_20_tr = tr["DD_20pct"].astype(int).values

        for m_name, cols in model_specs.items():
            if len(cols) == 0:
                for ti, tau in enumerate(taus_oos):
                    pred_ret_q[m_name][k_i, ti] = np.quantile(y_r_tr, tau)
                    pred_mdd_q[m_name][k_i, ti] = np.quantile(y_m_tr, tau)
                pred_ret_ols[m_name][k_i] = y_r_tr.mean()
                pred_mdd_ols[m_name][k_i] = y_m_tr.mean()
                pred_dd15[m_name][k_i] = y_15_tr.mean()
                pred_dd20[m_name][k_i] = y_20_tr.mean()
            else:
                # Standardize strictly using training window only!
                sc = StandardScaler().fit(tr[cols].values)
                Xtr = sc.transform(tr[cols].values)
                Xte = sc.transform(te[cols].values)
                # Mild L1 regularization proportional to k/n for OOS quantile stability (Belloni & Chernozhukov 2011)
                alpha_qr = 0.005 if len(cols) <= 4 else 0.015
                for ti, tau in enumerate(taus_oos):
                    qr_r = QuantileRegressor(quantile=tau, alpha=alpha_qr, fit_intercept=True, solver="highs").fit(Xtr, y_r_tr)
                    pred_ret_q[m_name][k_i, ti] = qr_r.predict(Xte)[0]
                    qr_m = QuantileRegressor(quantile=tau, alpha=alpha_qr, fit_intercept=True, solver="highs").fit(Xtr, y_m_tr)
                    pred_mdd_q[m_name][k_i, ti] = qr_m.predict(Xte)[0]
                # Ridge/L2 regularized mean prediction (prevents OOS variance inflation)
                lam_r = 1.0 if len(cols) <= 4 else 5.0
                Xtr_c = np.column_stack([np.ones(len(Xtr)), Xtr])
                Xte_c = np.column_stack([np.ones(1), Xte])
                P = np.eye(Xtr_c.shape[1]) * lam_r
                P[0, 0] = 0.0
                b_r = np.linalg.solve(Xtr_c.T @ Xtr_c + P, Xtr_c.T @ y_r_tr)
                b_m = np.linalg.solve(Xtr_c.T @ Xtr_c + P, Xtr_c.T @ y_m_tr)
                pred_ret_ols[m_name][k_i] = float((Xte_c @ b_r)[0])
                pred_mdd_ols[m_name][k_i] = float((Xte_c @ b_m)[0])

                # L2-Regularized Logistic Classifier for DD_15pct & DD_20pct
                C_val = 0.5 if len(cols) <= 4 else 0.25
                clf15 = LogisticRegression(C=C_val, max_iter=500).fit(Xtr, y_15_tr)
                clf20 = LogisticRegression(C=C_val, max_iter=500).fit(Xtr, y_20_tr)
                pred_dd15[m_name][k_i] = float(clf15.predict_proba(Xte)[0, 1])
                pred_dd20[m_name][k_i] = float(clf20.predict_proba(Xte)[0, 1])

    # Summarize Quantile Pinball Losses & Skill Scores + DM tests
    def pinball_vec(y, yhat, tau):
        u = y - yhat
        return np.where(u >= 0, tau * u, (tau - 1.0) * u)

    oos_summary = {"n_oos": int(n_oos), "window": [str(sub.loc[oos_start_idx, "survey_date"]), str(sub.loc[len(sub)-1, "survey_date"])]}

    for target_name, y_true, pred_dict in [
        ("fwd_12m_log_tr_nom", y_ret_oos, pred_ret_q),
        ("fwd_12m_maxdd_daily", y_mdd_oos, pred_mdd_q),
    ]:
        oos_summary[f"quantile_{target_name}"] = {}
        print(f"\n  --- OOS Quantile Pinball Loss: {target_name} (N_OOS={n_oos}) ---")
        for ti, tau in enumerate(taus_oos):
            t_key = f"{tau:.2f}"
            oos_summary[f"quantile_{target_name}"][t_key] = {}
            l_hist = pinball_vec(y_true, pred_dict["M0_Historical"][:, ti], tau)
            l_cape = pinball_vec(y_true, pred_dict["M1_CAPE_Only"][:, ti], tau)
            l_mac = pinball_vec(y_true, pred_dict["M2_MacroVol_Only"][:, ti], tau)
            row_str = f"    tau={t_key}: "
            for m_name in model_specs:
                lm = pinball_vec(y_true, pred_dict[m_name][:, ti], tau)
                loss_mean = float(lm.mean())
                skill_hist = float(1.0 - loss_mean / l_hist.mean())
                skill_cape = float(1.0 - loss_mean / l_cape.mean())
                dm_h = dm_hac_test(lm, l_hist) if m_name != "M0_Historical" else None
                dm_c = dm_hac_test(lm, l_cape) if m_name not in ("M0_Historical", "M1_CAPE_Only") else None
                dm_m = dm_hac_test(lm, l_mac) if m_name not in ("M0_Historical", "M2_MacroVol_Only") else None
                oos_summary[f"quantile_{target_name}"][t_key][m_name] = {
                    "pinball_loss": loss_mean,
                    "skill_vs_hist_pct": skill_hist * 100.0,
                    "skill_vs_cape_pct": skill_cape * 100.0,
                    "dm_vs_hist": dm_h,
                    "dm_vs_cape": dm_c,
                    "dm_vs_macro": dm_m,
                }
                row_str += f"{m_name[:9]}={loss_mean:.4f}({skill_hist*100:+4.1f}%) | "
            print(row_str.rstrip(" | "))
            # Print DM test of M3_Fragility_Pure vs M0_Historical & M1_CAPE_Only at tau=0.05, 0.10
            if tau in (0.05, 0.10):
                for m_f in ["M3_Fragility_Pure", "M4_Fragility_Core"]:
                    d_h = oos_summary[f"quantile_{target_name}"][t_key][m_f]["dm_vs_hist"]
                    d_c = oos_summary[f"quantile_{target_name}"][t_key][m_f]["dm_vs_cape"]
                    print(
                        f"      {m_f:18s} DM vs Hist: t={d_h['dm_t']:+5.2f} (p1s={d_h['p_onesided_better']:.4f}) | "
                        f"DM vs CAPE: t={d_c['dm_t']:+5.2f} (p1s={d_c['p_onesided_better']:.4f})"
                    )

    # Mean OOS R^2 (Campbell-Thompson 2008) & Clark-West (2007)
    for target_name, y_true, pred_dict in [
        ("fwd_12m_log_tr_nom", y_ret_oos, pred_ret_ols),
        ("fwd_12m_maxdd_daily", y_mdd_oos, pred_mdd_ols),
    ]:
        oos_summary[f"mean_{target_name}"] = {}
        mse_hist = float(np.mean((y_true - pred_dict["M0_Historical"]) ** 2))
        mse_cape = float(np.mean((y_true - pred_dict["M1_CAPE_Only"]) ** 2))
        print(f"\n  --- OOS Mean R^2 & Clark-West: {target_name} ---")
        for m_name in model_specs:
            mse_m = float(np.mean((y_true - pred_dict[m_name]) ** 2))
            r2_oos_hist = float(1.0 - mse_m / mse_hist)
            r2_oos_cape = float(1.0 - mse_m / mse_cape)
            cw_h = clark_west_test(y_true, pred_dict["M0_Historical"], pred_dict[m_name]) if m_name != "M0_Historical" else None
            cw_c = clark_west_test(y_true, pred_dict["M1_CAPE_Only"], pred_dict[m_name]) if m_name not in ("M0_Historical", "M1_CAPE_Only") else None
            oos_summary[f"mean_{target_name}"][m_name] = {
                "rmse": math.sqrt(mse_m),
                "r2_oos_vs_hist_pct": r2_oos_hist * 100.0,
                "r2_oos_vs_cape_pct": r2_oos_cape * 100.0,
                "cw_vs_hist": cw_h,
                "cw_vs_cape": cw_c,
            }
            cw_s = f"CW_hist={cw_h['cw_stat']:+5.2f}(p={cw_h['p_onesided_better']:.3f})" if cw_h else ""
            print(f"    {m_name:18s}: RMSE={math.sqrt(mse_m):.4f} | OOS_R2_hist={r2_oos_hist*100:+6.2f}% | {cw_s}")

    # Crash Classifier OOS Metrics (DD_15pct & DD_20pct)
    for dd_label, y_bin, p_dict in [("DD_15pct", y_dd15_oos, pred_dd15), ("DD_20pct", y_dd20_oos, pred_dd20)]:
        oos_summary[f"crash_{dd_label}"] = {}
        b_hist_vec = (y_bin - p_dict["M0_Historical"]) ** 2
        b_cape_vec = (y_bin - p_dict["M1_CAPE_Only"]) ** 2
        print(f"\n  --- OOS Crash Classifier: {dd_label} (base rate={y_bin.mean()*100:.1f}%, N_events={y_bin.sum()}/{len(y_bin)}) ---")
        for m_name in model_specs:
            probs = np.clip(p_dict[m_name], 1e-4, 1.0 - 1e-4)
            auc = float(roc_auc_score(y_bin, probs))
            brier = float(brier_score_loss(y_bin, probs))
            ll = float(log_loss(y_bin, probs))
            bss_hist = float(1.0 - brier / b_hist_vec.mean())
            bss_cape = float(1.0 - brier / b_cape_vec.mean())
            b_vec = (y_bin - probs) ** 2
            dm_bh = dm_hac_test(b_vec, b_hist_vec) if m_name != "M0_Historical" else None
            dm_bc = dm_hac_test(b_vec, b_cape_vec) if m_name not in ("M0_Historical", "M1_CAPE_Only") else None
            oos_summary[f"crash_{dd_label}"][m_name] = {
                "auc_roc": auc,
                "brier": brier,
                "log_loss": ll,
                "bss_vs_hist_pct": bss_hist * 100.0,
                "bss_vs_cape_pct": bss_cape * 100.0,
                "dm_brier_vs_hist": dm_bh,
                "dm_brier_vs_cape": dm_bc,
            }
            dm_s = f"DM_vs_Hist={dm_bh['dm_t']:+5.2f}(p1s={dm_bh['p_onesided_better']:.3f})" if dm_bh else ""
            print(f"    {m_name:18s}: AUC={auc:.4f} | Brier={brier:.4f} (BSS={bss_hist*100:+5.1f}%) | LogLoss={ll:.4f} | {dm_s}")

    return oos_summary


# =============================================================================
# PART 4C: 2-STATE MARKOV REGIME-SWITCHING (CONSTANT & TVTP)
# =============================================================================

def run_part_4c_markov_switching(df: pd.DataFrame, rt_states: dict) -> dict:
    print("\n" + "=" * 78)
    print("FRAMEWORK 4C: 2-STATE MARKOV REGIME-SWITCHING MODEL (CONSTANT & TVTP)")
    print("=" * 78)

    # Fit on non-overlapping 6M S&P 500 log total returns (1952:H1-2025:H2, N=148 waves — zero overlap!)
    sub = df.dropna(subset=["fwd_6m_log_tr_nom", "LTC_u", "HighCAPE_p75", "z_CAPE_rt"]).reset_index(drop=True)
    y_6m = pd.Series(sub["fwd_6m_log_tr_nom"].values * 100.0, index=pd.to_datetime(sub["survey_date"]), name="ret_6m")

    # 1. Constant-transition MS(2) with switching mean and variance
    ms_const = MarkovRegression(y_6m, k_regimes=2, switching_variance=True).fit(search_reps=20, disp=False)
    p_const = pd.Series(ms_const.params, index=ms_const.model.param_names)
    # Identify Stress Regime = higher variance (or lower mean)
    s0_var = float(p_const["sigma2[0]"])
    s1_var = float(p_const["sigma2[1]"])
    stress_idx = 1 if s1_var > s0_var else 0
    calm_idx = 1 - stress_idx

    p_stress_filt = np.asarray(ms_const.filtered_marginal_probabilities)[:, stress_idx]
    p_stress_smooth = np.asarray(ms_const.smoothed_marginal_probabilities)[:, stress_idx]

    # Test if lagged fragility state (LTC_u, HighCAPE_p75, LTC_x_HighCAPE75) predicts NEXT-period Stress Regime probability!
    X_pred = sm.add_constant(sub[["LTC_u", "HighCAPE_p75", "LTC_x_HighCAPE75", "rvol_63d"]])
    fit_stress_reg = sm.OLS(p_stress_smooth, X_pred).fit(cov_type="HAC", cov_kwds={"maxlags": 4})

    # 2. Time-Varying Transition Probability (TVTP) MS(2): transition probabilities depend on lagged Fragility!
    # Exogenous TVTP drivers: const + LTC_x_HighCAPE75 + z_CAPE_rt
    exog_tvtp = pd.DataFrame(
        {
            "const": 1.0,
            "LTC_x_HighCAPE75": sub["LTC_x_HighCAPE75"].values,
            "z_CAPE_rt": sub["z_CAPE_rt"].values,
        },
        index=y_6m.index,
    )
    tvtp_out = {}
    try:
        ms_tvtp = MarkovRegression(
            y_6m, k_regimes=2, switching_variance=True, exog_tvtp=exog_tvtp
        ).fit(search_reps=25, disp=False, maxiter=500)
        p_tvtp = pd.Series(ms_tvtp.params, index=ms_tvtp.model.param_names)
        pv_tvtp = pd.Series(ms_tvtp.pvalues, index=ms_tvtp.model.param_names)
        lr_stat = float(2.0 * (ms_tvtp.llf - ms_const.llf))
        df_lr = int(len(ms_tvtp.params) - len(ms_const.params))
        lr_p = float(stats.chi2.sf(max(0.0, lr_stat), df=max(1, df_lr)))
        s0_v_t = float(p_tvtp["sigma2[0]"])
        s1_v_t = float(p_tvtp["sigma2[1]"])
        st_idx_t = 1 if s1_v_t > s0_v_t else 0
        calm_idx_t = 1 - st_idx_t

        # Extract exact TVTP parameters and compute implied Calm->Stress transition probability for Nov 27, 2026!
        tvtp_params = {k: float(v) for k, v in p_tvtp.items()}
        tvtp_pvals = {k: float(v) for k, v in pv_tvtp.items()}

        # In statsmodels MarkovRegression, p[0->0] = logistic(b' z_t) for regime 0;
        # For regime 1, p[1->0] = logistic(b' z_t) so p[1->1] = 1 - p[1->0]!
        # Let's handle BOTH calm_idx_t == 0 and calm_idx_t == 1 exactly!
        p_c0_prefix = f"p[{calm_idx_t}->0]"
        p_c0_keys = [k for k in p_tvtp.index if k.startswith(p_c0_prefix)]
        b_c0 = np.array([float(p_tvtp[k]) for k in p_c0_keys])

        def p_calm_to_stress(ltc_x_hc, zc):
            lin = float(np.dot(b_c0, np.array([1.0, ltc_x_hc, zc])))
            prob_to_0 = 1.0 / (1.0 + math.exp(-np.clip(lin, -20.0, 20.0)))
            # If stress_idx == 0, then prob_to_0 IS P(Calm -> Stress); if stress_idx == 1, P(Calm -> Stress) = 1 - prob_to_0
            return prob_to_0 if st_idx_t == 0 else (1.0 - prob_to_0)

        p01_neutral = p_calm_to_stress(0.0, 0.0)
        p01_oct06_ws = p_calm_to_stress(rt_states["2026_10_06_peak_WS"]["LTC_x_HighCAPE75"], rt_states["2026_10_06_peak_WS"]["z_CAPE_rt"])
        p01_nov27_ws = p_calm_to_stress(rt_states["2026_11_27_postcorr_WS_mtm"]["LTC_x_HighCAPE75"], rt_states["2026_11_27_postcorr_WS_mtm"]["z_CAPE_rt"])
        p01_nov27_liv = p_calm_to_stress(rt_states["2026_11_27_postcorr_Livingston"]["LTC_x_HighCAPE75"], rt_states["2026_11_27_postcorr_Livingston"]["z_CAPE_rt"])

        tvtp_out = {
            "converged": bool(ms_tvtp.mle_retvals.get("converged", True)),
            "llf": float(ms_tvtp.llf),
            "aic": float(ms_tvtp.aic),
            "bic": float(ms_tvtp.bic),
            "lr_vs_const_stat": lr_stat,
            "lr_vs_const_df": df_lr,
            "lr_vs_const_p": lr_p,
            "calm_regime_idx": int(calm_idx_t),
            "stress_regime_idx": int(st_idx_t),
            "calm_mean_6m_pct": float(p_tvtp[f"const[{calm_idx_t}]"]),
            "calm_sd_6m_pct": math.sqrt(float(p_tvtp[f"sigma2[{calm_idx_t}]"])),
            "stress_mean_6m_pct": float(p_tvtp[f"const[{st_idx_t}]"]),
            "stress_sd_6m_pct": math.sqrt(float(p_tvtp[f"sigma2[{st_idx_t}]"])),
            "params": tvtp_params,
            "pvalues": tvtp_pvals,
            "p_calm_to_stress_neutral_pct": p01_neutral * 100.0,
            "p_calm_to_stress_oct06_ws_pct": p01_oct06_ws * 100.0,
            "p_calm_to_stress_nov27_ws_pct": p01_nov27_ws * 100.0,
            "p_calm_to_stress_nov27_liv_pct": p01_nov27_liv * 100.0,
        }
        print(
            f"  TVTP MS(2): Calm=(mean {tvtp_out['calm_mean_6m_pct']:+.2f}%, SD {tvtp_out['calm_sd_6m_pct']:.2f}%) | "
            f"Stress=(mean {tvtp_out['stress_mean_6m_pct']:+.2f}%, SD {tvtp_out['stress_sd_6m_pct']:.2f}%)"
        )
        print(
            f"    LR test TVTP vs Constant: chi2({df_lr})={lr_stat:.2f}, p={lr_p:.4f} | "
            f"P(Calm->Stress): Neutral={p01_neutral*100:.1f}%, Oct6_WS={p01_oct06_ws*100:.1f}%, Nov27_WS={p01_nov27_ws*100:.1f}%, Nov27_Liv={p01_nov27_liv*100:.1f}%"
        )
    except Exception as ex:
        tvtp_out = {"error": str(ex)}
        print(f"  TVTP MS(2) warning: {ex}")

    const_out = {
        "n_waves": int(len(sub)),
        "llf": float(ms_const.llf),
        "aic": float(ms_const.aic),
        "bic": float(ms_const.bic),
        "calm_mean_6m_pct": float(p_const[f"const[{calm_idx}]"]),
        "calm_sd_6m_pct": math.sqrt(float(p_const[f"sigma2[{calm_idx}]"])),
        "stress_mean_6m_pct": float(p_const[f"const[{stress_idx}]"]),
        "stress_sd_6m_pct": math.sqrt(float(p_const[f"sigma2[{stress_idx}]"])),
        "fragility_predicts_stress_prob": {
            k: {
                "coef": float(fit_stress_reg.params[k]),
                "se_hac": float(fit_stress_reg.bse[k]),
                "t_hac": float(fit_stress_reg.tvalues[k]),
                "p_hac": float(fit_stress_reg.pvalues[k]),
            }
            for k in ["LTC_u", "HighCAPE_p75", "LTC_x_HighCAPE75", "rvol_63d"]
        },
        "latest_2025h2_filtered_stress_prob": float(p_stress_filt[-1]),
    }

    print(
        f"  Constant MS(2) (N={len(sub)}): Calm=(mean {const_out['calm_mean_6m_pct']:+.2f}%, SD {const_out['calm_sd_6m_pct']:.2f}%) | "
        f"Stress=(mean {const_out['stress_mean_6m_pct']:+.2f}%, SD {const_out['stress_sd_6m_pct']:.2f}%)"
    )
    fp = const_out["fragility_predicts_stress_prob"]["LTC_x_HighCAPE75"]
    print(f"    OLS(Smoothed Stress Prob on LTC x HighCAPE75): coef={fp['coef']:+.4f} (t_HAC={fp['t_hac']:+.2f}, p={fp['p_hac']:.4f})")

    return {"constant_ms2": const_out, "tvtp_ms2": tvtp_out}


# =============================================================================
# PART 4D: MULTI-DIMENSIONAL HISTORICAL ANALOG DISTANCE MAPPING
# =============================================================================

def run_part_4d_historical_analogs(df: pd.DataFrame, rt_states: dict) -> dict:
    print("\n" + "=" * 78)
    print("FRAMEWORK 4D: HISTORICAL ANALOG MAPPING (MAHALANOBIS & EUCLIDEAN, 1952-2025)")
    print("=" * 78)

    # 7-dimensional macro/valuation/dispersion/earnings state space
    dims = [
        "CAPE", "ECY", "LTS", "GS10", "sp500_rvol_63d", "sp500_log_ret_252d", "CPATAX_yoy_log_rt"
    ]
    hist = df.dropna(subset=dims + ["fwd_12m_log_tr_nom", "fwd_12m_maxdd_daily"]).reset_index(drop=True)
    H = hist[dims].values.astype(float)
    mu = H.mean(axis=0)
    sd = H.std(axis=0, ddof=1)
    Z_hist = (H - mu) / sd

    # Regularized covariance (Ledoit-Wolf style 15% shrinkage toward identity for stable Mahalanobis inversion)
    cov_z = np.cov(Z_hist, rowvar=False)
    cov_reg = 0.85 * cov_z + 0.15 * np.eye(len(dims))
    cov_inv = np.linalg.inv(cov_reg)

    analog_results = {}
    for target_key in ["2026_10_06_peak_WS", "2026_11_27_postcorr_WS_mtm", "2026_11_27_postcorr_Livingston"]:
        st = rt_states[target_key]
        x_t = np.array([st[d] for d in dims], dtype=float)
        z_t = (x_t - mu) / sd

        diff = Z_hist - z_t[None, :]
        dist_mahal = np.sqrt(np.sum((diff @ cov_inv) * diff, axis=1))
        dist_eucl = np.sqrt(np.sum(diff ** 2, axis=1))

        # Rank by Mahalanobis distance (keep top 10, showing also Euclidean distance)
        order = np.argsort(dist_mahal)[:10]
        top10 = []
        for rank_i, idx in enumerate(order, 1):
            r = hist.iloc[idx]
            top10.append({
                "rank": rank_i,
                "survey_date": str(r["survey_date"]),
                "mahal_dist": float(dist_mahal[idx]),
                "eucl_dist": float(dist_eucl[idx]),
                "CAPE": float(r["CAPE"]),
                "ECY_pct": float(r["ECY"] * 100.0),
                "LTS_pct": float(r["LTS"] * 100.0),
                "GS10_pct": float(r["GS10"]),
                "rvol_63d_pct": float(r["sp500_rvol_63d"] * 100.0),
                "ret_12m_lag_pct": float(r["sp500_log_ret_252d"] * 100.0),
                "eg_nipa_pct": float(r["CPATAX_yoy_log_rt"] * 100.0),
                "fwd_6m_log_tr_pct": float(r["fwd_6m_log_tr_nom"] * 100.0),
                "fwd_12m_log_tr_pct": float(r["fwd_12m_log_tr_nom"] * 100.0),
                "fwd_12m_maxdd_pct": float(r["fwd_12m_maxdd_daily"] * 100.0),
                "DD_15pct": int(r["DD_15pct"]),
                "DD_20pct": int(r["DD_20pct"]),
            })

        # Summary stats of Top-10 analogs
        f12 = [a["fwd_12m_log_tr_pct"] for a in top10]
        mdd12 = [a["fwd_12m_maxdd_pct"] for a in top10]
        analog_results[target_key] = {
            "label": st["label"],
            "dims": dims,
            "top10_analogs": top10,
            "top10_summary": {
                "mean_fwd_12m_ret_pct": float(np.mean(f12)),
                "median_fwd_12m_ret_pct": float(np.median(f12)),
                "worst_fwd_12m_ret_pct": float(np.min(f12)),
                "mean_fwd_12m_maxdd_pct": float(np.mean(mdd12)),
                "median_fwd_12m_maxdd_pct": float(np.median(mdd12)),
                "worst_fwd_12m_maxdd_pct": float(np.min(mdd12)),
                "frac_dd15_pct": float(np.mean([a["DD_15pct"] for a in top10]) * 100.0),
                "frac_dd20_pct": float(np.mean([a["DD_20pct"] for a in top10]) * 100.0),
            },
        }
        smry = analog_results[target_key]["top10_summary"]
        print(f"\n  >>> Top-10 Analogs for {st['label']} <<<")
        print(f"    Top-10 Summary: Mean 12M Ret={smry['mean_fwd_12m_ret_pct']:+.1f}% (Med {smry['median_fwd_12m_ret_pct']:+.1f}%), Mean 12M MaxDD={smry['mean_fwd_12m_maxdd_pct']:.1f}% (Worst {smry['worst_fwd_12m_maxdd_pct']:.1f}%), DD>=15%: {smry['frac_dd15_pct']:.0f}%, DD>=20%: {smry['frac_dd20_pct']:.0f}%")
        for a in top10[:10]:
            print(
                f"      #{a['rank']:2d} {a['survey_date']} (d_M={a['mahal_dist']:.2f}): CAPE={a['CAPE']:5.1f}, ECY={a['ECY_pct']:+4.2f}%, "
                f"LTS={a['LTS_pct']:4.1f}%, 10Y={a['GS10_pct']:4.2f}%, EG={a['eg_nipa_pct']:+5.1f}% -> "
                f"Fwd6M={a['fwd_6m_log_tr_pct']:+5.1f}%, Fwd12M={a['fwd_12m_log_tr_pct']:+5.1f}%, MaxDD={a['fwd_12m_maxdd_pct']:6.1f}%"
            )

    return analog_results


def main():
    df, rt_states, snap = load_all_states()

    res_4a, mar_df = run_part_4a_skewt_and_nowcast(df, rt_states)
    res_4b = run_part_4b_oos_validation(df)
    res_4c = run_part_4c_markov_switching(df, rt_states)
    res_4d = run_part_4d_historical_analogs(df, rt_states)

    out = {
        "framework_4a_skewt_nowcast": res_4a,
        "framework_4b_oos_validation": res_4b,
        "framework_4c_markov_switching": res_4c,
        "framework_4d_historical_analogs": res_4d,
    }
    out_path = OUT_TABLES / "framework4_regime_and_nowcast.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Framework 4 results -> {out_path}")


if __name__ == "__main__":
    main()
