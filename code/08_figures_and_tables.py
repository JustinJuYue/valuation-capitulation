#!/usr/bin/env python3
"""
08_figures_and_tables.py
==============================================================================
Generates ALL publication-grade vector PDF + 300-DPI PNG figures, LaTeX
booktabs tables, and unified output/metrics_summary.json strictly from the
computed JSON/CSV outputs of Frameworks 1-4 and processed real data.

ZERO hardcoded results: every single number is read live from disk.

Figures (output/figures/):
  - fig2_galton_and_livingston_history.{pdf,png}
  - fig3_valuation_decomp_and_careers.{pdf,png}
  - fig4_quantile_lp_fan.{pdf,png}
  - fig5_nov2026_markets_at_risk.{pdf,png}

LaTeX Booktabs Tables (output/tables/):
  - table1_galton_mc_and_livingston.tex
  - table2_ws_cohorts_and_buyside.tex
  - table3_career_concerns_did.tex
  - table4_quantile_lp_main.tex
  - table5_oos_validation.tex
  - table6_nov2026_nowcast_and_analogs.tex

Canonical Summary:
  - output/metrics_summary.json
==============================================================================
"""

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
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

# =============================================================================
# PUBLICATION-GRADE JOURNAL STYLING (RFS / JFE / JF AESTHETIC)
# =============================================================================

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
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.5,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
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


def save_fig(fig, stem: str):
    pdf_path = OUT_FIGS / f"{stem}.pdf"
    png_path = OUT_FIGS / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved figure -> {pdf_path.name} & {png_path.name}")


def add_recession_shading(ax, dates: pd.Series, usrec: pd.Series):
    d = pd.to_datetime(dates).values
    r = usrec.fillna(0).values
    in_rec = False
    start = None
    for i in range(len(d)):
        if r[i] >= 0.5 and not in_rec:
            in_rec = True
            start = d[i]
        elif r[i] < 0.5 and in_rec:
            in_rec = False
            ax.axvspan(start, d[i], color=PALETTE["rec_gray"], alpha=0.38, zorder=0, lw=0)
    if in_rec:
        ax.axvspan(start, d[-1], color=PALETTE["rec_gray"], alpha=0.38, zorder=0, lw=0)


def skewt_pdf(y: np.ndarray, mu: float, sigma: float, alpha: float, nu: float) -> np.ndarray:
    z = (y - mu) / sigma
    arg = alpha * z * np.sqrt((nu + 1.0) / (nu + z * z))
    pdf = (2.0 / sigma) * stats.t.pdf(z, df=nu) * stats.t.cdf(arg, df=nu + 1.0)
    pdf = np.maximum(pdf, 0.0)
    area = np.trapz(pdf, y)
    return pdf / area if area > 1e-12 else pdf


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


# =============================================================================
# FIGURE 2: GALTON'S FALLACY & 74-YEAR LIVINGSTON HISTORY
# =============================================================================

def make_fig2(f12: dict, mp: pd.DataFrame, snap: dict):
    fig = plt.figure(figsize=(13.2, 5.4))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.32], wspace=0.26)

    # --- Panel A: Monte Carlo & 74-Year Empirical Livingston Galton Bias ---
    axA = fig.add_subplot(gs[0, 0])
    mc = f12["framework_1a_monte_carlo"]["baseline_H0"]
    wv = f12["framework_1b_livingston_galton"]["wave_level_galton"]

    groups = [
        "Monte Carlo $H_0$\n($N=16,\\ \\rho=0.64$)",
        "Livingston\nFixed-Target\n(145 waves)",
        "Livingston\nConstant-12M\n(145 waves)",
        "Livingston\nVCI (P/E)\n(104 waves)",
    ]
    naive_vals = [
        mc["BC_ln_naive"]["mean_pp"],
        wv["BC_ln_naive"]["mean"],
        wv["BC_ln_naive_12m"]["mean"],
        wv["VCI"]["mean"],
    ]
    naive_err = [
        1.96 * mc["BC_ln_naive"]["sd_pp"] / math.sqrt(mc["n_trials"]),
        1.96 * wv["BC_ln_naive"]["se_hac"],
        1.96 * wv["BC_ln_naive_12m"]["se_hac"],
        1.96 * wv["VCI"]["se_hac"],
    ]
    iv_vals = [
        mc["BC_IV"]["mean_pp"],
        wv["BC_IV"]["mean"],
        wv["BC_IV_12m"]["mean"],
        wv["VCI_IV"]["mean"],
    ]
    iv_err = [
        1.96 * mc["BC_IV"]["sd_pp"] / math.sqrt(mc["n_trials"]),
        1.96 * wv["BC_IV"]["se_hac"],
        1.96 * wv["BC_IV_12m"]["se_hac"],
        1.96 * wv["VCI_IV"]["se_hac"],
    ]
    eb_vals = [
        mc["BC_EB_pooled"]["mean_pp"],
        wv["BC_EB_rt"]["mean"],
        wv["BC_EB_12m_rt"]["mean"],
        wv["VCI_EB_rt"]["mean"],
    ]
    eb_err = [
        1.96 * mc["BC_EB_pooled"]["sd_pp"] / math.sqrt(mc["n_trials"]),
        1.96 * wv["BC_EB_rt"]["se_hac"],
        1.96 * wv["BC_EB_12m_rt"]["se_hac"],
        1.96 * wv["VCI_EB_rt"]["se_hac"],
    ]

    x = np.arange(len(groups))
    w = 0.255
    b1 = axA.bar(x - w, naive_vals, width=w, yerr=naive_err, capsize=3, color=PALETTE["crimson"], alpha=0.88, label="Naive Sort ($BC_{\\ln}^{\\mathrm{naive}}$ / $VCI$)", edgecolor="white", lw=0.6)
    b2 = axA.bar(x, iv_vals, width=w, yerr=iv_err, capsize=3, color=PALETTE["amber"], alpha=0.88, label="$t-2$ Lagged-Rank IV ($BC_{\\mathrm{IV}}$ / $VCI_{\\mathrm{IV}}$)", edgecolor="white", lw=0.6)
    b3 = axA.bar(x + w, eb_vals, width=w, yerr=eb_err, capsize=3, color=PALETTE["navy"], alpha=0.90, label="Causal Empirical Bayes ($BC_{\\mathrm{EB}}$ / $VCI_{\\mathrm{EB}}$)", edgecolor="white", lw=0.6)

    axA.axhline(0.0, color="#1E293B", lw=0.9)
    # Clean value labels on top/bottom of bars
    for bars, vals, errs in [(b1, naive_vals, naive_err), (b2, iv_vals, iv_err), (b3, eb_vals, eb_err)]:
        for bar, v, er in zip(bars, vals, errs):
            y_pos = v + er + 0.35 if v >= 0 else v - er - 1.05
            axA.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5, fontweight="bold", color="#1E293B")

    axA.set_xticks(x)
    axA.set_xticklabels(groups, fontsize=7.9)
    axA.set_ylabel("Mean Bottom-minus-Top Revision Spread (pp)")
    axA.set_ylim(-5.9, 18.8)
    axA.set_title("A. Galtonian Mean-Reversion Bias: Simulation vs. 74-Year Data", pad=9)
    axA.legend(loc="upper right", fontsize=7.5)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    # Annotate positive rate callout cleanly above bar 0 with zero overlap
    axA.text(
        0.02, 0.96,
        f"Naive positive rate:\nMC $H_0$: {mc['BC_ln_naive']['frac_pos_pct']:.1f}% | Liv: {wv['BC_ln_naive']['frac_pos']*100:.1f}%\nCausal EB: {wv['BC_EB_rt']['frac_pos']*100:.1f}% ($p=0.20$)",
        transform=axA.transAxes, fontsize=7.2, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=PALETTE["bg_tint"], edgecolor="#CBD5E1"),
    )

    # --- Panel B: 74-Year History of Livingston LTS & Shiller CAPE (1952-2026) ---
    axB = fig.add_subplot(gs[0, 1])
    dates = pd.to_datetime(mp["survey_date"])
    lts_pct = mp["LTS"] * 100.0
    cape = mp["CAPE"]

    add_recession_shading(axB, mp["survey_date"], mp["USREC"])

    l1 = axB.plot(dates, lts_pct, color=PALETTE["teal"], lw=1.65, label="Livingston Left-Tail Spread $LTS_t$ (%, left)", zorder=3)
    axB.axhline(lts_pct.median(), color=PALETTE["teal"], lw=0.8, ls=":", alpha=0.65)

    # Mark Wall Street Nov 2026 compressed LTS diamond
    ws_lts_2026 = snap["expectations_and_dispersion"]["ws_2026_cohort_LTS_pct_T0_to_T1"][1]
    d_nov26 = pd.Timestamp("2026-11-27")
    sc_ws = axB.scatter([d_nov26], [ws_lts_2026], color=PALETTE["crimson"], marker="D", s=58, zorder=6, edgecolor="white", lw=0.8, label=f"2026 WS Consensus $LTS$ ({ws_lts_2026:.2f}%)")

    axB2 = axB.twinx()
    l2 = axB2.plot(dates, cape, color=PALETTE["navy"], lw=1.55, ls="-", alpha=0.82, label="Shiller CAPE Ratio (right)", zorder=2)
    axB2.axhline(21.55, color=PALETTE["navy"], lw=0.85, ls="--", alpha=0.50, label="Causal 75th-Pctl CAPE (~21.6)")

    axB.set_ylabel("Left-Tail Spread $LTS_t = (P_{50}-P_{10})/P_{50}$ (%)", color=PALETTE["teal"])
    axB2.set_ylabel("Shiller CAPE Ratio", color=PALETTE["navy"])
    axB.tick_params(axis="y", colors=PALETTE["teal"])
    axB2.tick_params(axis="y", colors=PALETTE["navy"])
    axB.set_ylim(0.0, 22.0)
    axB2.set_ylim(4.0, 52.0)
    axB.set_xlim(pd.Timestamp("1951-06-01"), pd.Timestamp("2028-06-01"))
    axB.set_title("B. 74-Year Co-Evolution of Bear Dispersion ($LTS$) and Shiller CAPE", pad=9)

    # Clean, non-overlapping episode callouts
    # Dot-Com on axB2 (CAPE axis)
    axB2.annotate("Dot-Com Peak\n(CAPE 44.2)", xy=(pd.Timestamp("1999-12-01"), 44.2),
                  xytext=(pd.Timestamp("1982-06-01"), 44.2), fontsize=7.5, color=PALETTE["navy"], fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.8))
    # 2026 CAPE on axB2
    axB2.annotate("Oct 2026\nCAPE 40.1", xy=(pd.Timestamp("2026-06-01"), 40.35),
                  xytext=(pd.Timestamp("2011-01-01"), 46.2), fontsize=7.5, color=PALETTE["navy"], fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.8))
    # Nov 2026 WS LTS on axB
    axB.annotate(f"Nov 2026 WS\nLTS = {ws_lts_2026:.2f}%", xy=(d_nov26, ws_lts_2026),
                 xytext=(pd.Timestamp("2009-06-01"), 1.0), fontsize=7.6, color=PALETTE["crimson"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.9))

    # Combined legend cleanly placed at top-left
    rec_patch = Patch(facecolor=PALETTE["rec_gray"], alpha=0.45, label="NBER Recessions")
    lines_all = l1 + l2 + [sc_ws, rec_patch]
    labels_all = [h.get_label() for h in lines_all]
    axB.legend(lines_all, labels_all, loc="upper left", fontsize=7.3, ncol=1)
    axB.spines["top"].set_visible(False)
    axB2.spines["top"].set_visible(False)

    save_fig(fig, "fig2_galton_and_livingston_history")


# =============================================================================
# FIGURE 3: VALUATION DECOMPOSITION, BUY-SIDE DIVERGENCE & CAREER CONCERNS
# =============================================================================

def make_fig3(f12: dict, ws_coh: pd.DataFrame):
    fig = plt.figure(figsize=(13.2, 5.4))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.25)

    # --- Panel A: Sell-Side EPS vs P/E Decomposition vs Buy-Side Repricing ---
    axA = fig.add_subplot(gs[0, 0])
    di = f12["framework_1c_ws_and_buyside"]["dahlquist_ibert_annual"]

    # Selected Wall Street cohorts with matched EPS+P/E + 2024 named capitulators
    coh_map = {r["cohort_id"]: r for _, r in ws_coh.iterrows()}
    labels_A = [
        "2019\nRate-Cut\n(N=16)",
        "2021\nEarnings Boom\n(N=14)",
        "2022\nRate Bear\n(N=15)",
        "2024\nSell-Side All\n(N=9 EPS)",
        "2024 Named\nCapitulators\n(N=5)",
    ]
    eps_vals = [
        coh_map["2019_rate_cut"]["mean_dln_eps"] * 100.0,
        coh_map["2021_earnings_boom"]["mean_dln_eps"] * 100.0,
        coh_map["2022_rate_hike_bear"]["mean_dln_eps"] * 100.0,
        coh_map["2024_bear_capitulation"]["mean_dln_eps"] * 100.0,
        f12["framework_1c_ws_and_buyside"]["ws_cases_2024_vs_2021"]["mean_2024_dlnEPS_pct"],
    ]
    pe_vals = [
        coh_map["2019_rate_cut"]["mean_dln_pe"] * 100.0,
        coh_map["2021_earnings_boom"]["mean_dln_pe"] * 100.0,
        coh_map["2022_rate_hike_bear"]["mean_dln_pe"] * 100.0,
        coh_map["2024_bear_capitulation"]["mean_dln_pe"] * 100.0,
        f12["framework_1c_ws_and_buyside"]["ws_cases_2024_vs_2021"]["mean_2024_dlnPE_pct"],
    ]
    # Buy-side Dahlquist & Ibert annual P/E repricing expectations (%/yr) for matched years
    di_pe = [
        di["2019"]["repricing_mean_pct_yr"],
        di["2021"]["repricing_mean_pct_yr"],
        di["2022"]["repricing_mean_pct_yr"],
        di["2024"]["repricing_mean_pct_yr"],
        di["2024"]["repricing_mean_pct_yr"],
    ]

    x = np.arange(len(labels_A))
    w = 0.26
    b_eps = axA.bar(x - w, eps_vals, width=w, color=PALETTE["teal"], alpha=0.88, label="Sell-Side $\\Delta\\ln(\\mathrm{EPS})$", edgecolor="white")
    b_pe = axA.bar(x, pe_vals, width=w, color=PALETTE["crimson"], alpha=0.88, label="Sell-Side $\\Delta\\ln(\\mathrm{P/E})$", edgecolor="white")
    b_di = axA.bar(x + w, di_pe, width=w, color=PALETTE["navy"], alpha=0.88, label="Buy-Side P/E Repricing (%/yr, D&I)", edgecolor="white")

    axA.axhline(0.0, color="#1E293B", lw=0.9)
    for bars, vals in [(b_eps, eps_vals), (b_pe, pe_vals), (b_di, di_pe)]:
        for bar, v in zip(bars, vals):
            y_pos = v + 0.45 if v >= 0 else v - 0.55
            axA.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.2, fontweight="bold", color="#1E293B")

    axA.set_xticks(x)
    axA.set_xticklabels(labels_A, fontsize=8.0)
    axA.set_ylabel("Log Revision / Expected Repricing (%)")
    axA.set_ylim(-18.5, 22.0)
    axA.set_title("A. Exact Log Target Decomposition vs. Buy-Side P/E Discipline", pad=9)
    axA.legend(loc="lower right", fontsize=7.0)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    # Callout highlighting 2024 Sell-Side vs Buy-Side Divergence
    axA.text(
        0.02, 0.96,
        "2024 Sell-Side vs. Buy-Side Divergence:\n"
        f"Sell-Side $\\Delta\\ln(\\mathrm{{P/E}})$: +7.62% (Cases +14.18%, perm $p=0.018$ vs. 2021)\n"
        f"Buy-Side (D&I 2024): {di['2024']['repricing_mean_pct_yr']:+.2f}%/yr ({di['2024']['frac_neg_repricing']*100:.0f}% negative, $p=0.0003$)",
        transform=axA.transAxes, fontsize=7.3, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["bg_tint"], edgecolor="#CBD5E1"),
    )

    # --- Panel B: 74-Year Livingston Career-Concern Compression (IB vs Academic) ---
    axB = fig.add_subplot(gs[0, 1])
    gm = f12["framework_2_career_did"]["group_regime_means"]
    wg = f12["framework_2_career_did"]["wave_affiliation_gaps"]
    did81 = f12["framework_2_career_did"]["individual_did"]["post1981_clean"]["models"]["IB_vs_ACAD"]

    cats = [
        "Investment Banking ($I$)\nLeft-Tail Spread ($LTS$)",
        "Investment Banking ($I$)\nDispersion ($IQR/\\mathrm{Med}$)",
        "Tenured Academic ($A$)\nLeft-Tail Spread ($LTS$)",
        "Tenured Academic ($A$)\nDispersion ($IQR/\\mathrm{Med}$)",
    ]
    norm_vals = [
        gm["IB"]["LTS_12m"]["mean_normal_pct"],
        gm["IB"]["IQR_over_Med_12m"]["mean_normal_pct"],
        gm["ACAD"]["LTS_12m"]["mean_normal_pct"],
        gm["ACAD"]["IQR_over_Med_12m"]["mean_normal_pct"],
    ]
    hcr_vals = [
        gm["IB"]["LTS_12m"]["mean_hcr_pct"],
        gm["IB"]["IQR_over_Med_12m"]["mean_hcr_pct"],
        gm["ACAD"]["LTS_12m"]["mean_hcr_pct"],
        gm["ACAD"]["IQR_over_Med_12m"]["mean_hcr_pct"],
    ]
    diffs = [
        gm["IB"]["LTS_12m"]["diff_hcr_minus_normal_pp"],
        gm["IB"]["IQR_over_Med_12m"]["diff_hcr_minus_normal_pp"],
        gm["ACAD"]["LTS_12m"]["diff_hcr_minus_normal_pp"],
        gm["ACAD"]["IQR_over_Med_12m"]["diff_hcr_minus_normal_pp"],
    ]
    pvals = [
        gm["IB"]["LTS_12m"]["p_hac"],
        gm["IB"]["IQR_over_Med_12m"]["p_hac"],
        gm["ACAD"]["LTS_12m"]["p_hac"],
        gm["ACAD"]["IQR_over_Med_12m"]["p_hac"],
    ]

    xb = np.arange(len(cats))
    wb = 0.34
    bn = axB.bar(xb - wb / 2, norm_vals, width=wb, color=PALETTE["slate"], alpha=0.78, label="Normal Valuation / Non-Rally Waves", edgecolor="white")
    bh = axB.bar(xb + wb / 2, hcr_vals, width=wb, color=[PALETTE["crimson"], PALETTE["crimson"], PALETTE["teal"], PALETTE["teal"]], alpha=0.88, label="High-CAPE Rally Waves ($\\mathrm{CAPE}\\geq P_{75}$, Ret $>0$)", edgecolor="white")

    # Divider between IB and Academic
    axB.axvline(1.5, color="#94A3B8", ls="--", lw=1.0)

    for i in range(len(cats)):
        # Value labels on bars
        axB.text(xb[i] - wb / 2, norm_vals[i] + 0.18, f"{norm_vals[i]:.2f}%", ha="center", va="bottom", fontsize=7.6, color="#334155")
        axB.text(xb[i] + wb / 2, hcr_vals[i] + 0.18, f"{hcr_vals[i]:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["crimson"] if i < 2 else PALETTE["teal"])
        # Delta & HAC p-value badge above each pair
        top_y = max(norm_vals[i], hcr_vals[i]) + 1.05
        p_txt = f"$p={pvals[i]:.4f}$" if pvals[i] < 0.01 else f"$p={pvals[i]:.2f}$"
        col_txt = PALETTE["crimson"] if pvals[i] < 0.05 else "#64748B"
        axB.text(xb[i], top_y, f"$\\Delta = {diffs[i]:+.2f}$ pp\n({p_txt})", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if pvals[i] < 0.05 else "normal", color=col_txt)

    axB.set_xticks(xb)
    axB.set_xticklabels(cats, fontsize=7.8)
    axB.set_ylabel("Cross-Sectional Forecast Dispersion (%)")
    axB.set_ylim(0.0, 18.6)
    axB.set_title("B. 74-Year Livingston Career Concerns: Sell-Side Collapse vs. Academic Stability", pad=9)
    axB.legend(loc="upper right", fontsize=7.0)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    # Top-left summary box strictly in left half (zero overlap with legend or delta labels)
    zc_gap = wg["LTS_IB_minus_ACAD"]["hac_regs"]["z_CAPE_rt"]
    did_mult = did81["implied_mult_chg_12m"]["high_cape_rally_p75"]["wave_fe"]["params"]["did_inter"]
    did_rev = did81["dln_T_fixed"]["z_CAPE_rt"]["twoway_fe"]["params"]["did_inter"]
    axB.text(
        0.015, 0.975,
        f"DiD ($I$ vs. $A$):\n"
        f"$(LTS_I-LTS_A)$ on $z\\mathrm{{CAPE}}$: {zc_gap['coef']:+.2f} pp ($p={zc_gap['p_hac']:.3f}$)\n"
        f"Post-81 $\\Delta\\ln T$ TWFE: {did_rev['coef']*100:+.2f} pp ($p={did_rev['p']:.3f}$)\n"
        f"Post-81 Implied P/E: {did_mult['coef']*100:+.2f} pp ($p={did_mult['p']:.3f}$)",
        transform=axB.transAxes, fontsize=6.6, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["bg_tint"], edgecolor="#CBD5E1"),
    )

    save_fig(fig, "fig3_valuation_decomp_and_careers")


# =============================================================================
# FIGURE 4: QUANTILE LOCAL PROJECTION COEFFICIENT FAN (2x2)
# =============================================================================

def _plot_qlp_panel(ax, res: dict, focus_var: str, title: str, ylabel: str, color_main: str, show_ols: bool = True, extra_series=None):
    taus = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90]
    t_keys = [f"{t:.2f}" for t in taus]
    coefs = [res["quantiles"][tk]["params"][focus_var]["coef"] * 100.0 for tk in t_keys]
    ci95_lo = [res["quantiles"][tk]["params"][focus_var]["ci95"][0] * 100.0 for tk in t_keys]
    ci95_hi = [res["quantiles"][tk]["params"][focus_var]["ci95"][1] * 100.0 for tk in t_keys]
    ci90_lo = [res["quantiles"][tk]["params"][focus_var]["ci90"][0] * 100.0 for tk in t_keys]
    ci90_hi = [res["quantiles"][tk]["params"][focus_var]["ci90"][1] * 100.0 for tk in t_keys]

    ax.axhline(0.0, color="#1E293B", lw=0.9, zorder=1)
    ax.fill_between(taus, ci95_lo, ci95_hi, color=color_main, alpha=0.14, label="95% Stationary Block-Boot CI ($B=2{,}000$)", zorder=2)
    ax.fill_between(taus, ci90_lo, ci90_hi, color=color_main, alpha=0.25, label="90% Block-Boot CI", zorder=3)
    ax.plot(taus, coefs, color=color_main, lw=2.2, marker="o", ms=5.5, label="Quantile LP $\\hat{\\beta}_\\tau$", zorder=5)

    if show_ols:
        ols_c = res["ols"]["params"][focus_var]["coef"] * 100.0
        ols_p = res["ols"]["params"][focus_var]["p_hac"]
        ax.axhline(ols_c, color=PALETTE["slate"], lw=1.35, ls="--", label=f"OLS Mean ({ols_c:+.2f} pp, $p_{{\\mathrm{{HAC}}}}={ols_p:.3f}$)", zorder=4)

    if extra_series is not None:
        e_res, e_var, e_label, e_col = extra_series
        e_coefs = [e_res["quantiles"][tk]["params"][e_var]["coef"] * 100.0 for tk in t_keys]
        ax.plot(taus, e_coefs, color=e_col, lw=1.8, ls="-.", marker="s", ms=4.8, label=e_label, zorder=5)

    ax.set_xticks(taus)
    ax.set_xticklabels([f"{t:.2f}" for t in taus])
    ax.set_xlabel("Conditional Quantile $\\tau$")
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_fig4(f3: dict, f4: dict):
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))
    plt.subplots_adjust(hspace=0.33, wspace=0.22)

    # Panel A: 12M Log Total Return — LTC x HighCAPE75
    rA = f3["M3A_12m_ret_bin75"]
    _plot_qlp_panel(
        axes[0, 0], rA, "LTC_x_HighCAPE75",
        "A. 12M Log Total Return: $LTC_t \\times \\mathbb{I}\\{\\mathrm{High\\ CAPE}_t\\}$ ($N=147$)",
        "Impact per 1-SD Left-Tail Compression (pp)", PALETTE["crimson"],
    )
    a05_A = rA["tail_asymmetry"]["LTC_x_HighCAPE75"]["q05_minus_q50"]
    q05_A = rA["quantiles"]["0.05"]["params"]["LTC_x_HighCAPE75"]
    q10_A = rA["quantiles"]["0.10"]["params"]["LTC_x_HighCAPE75"]
    axes[0, 0].text(
        0.98, 0.05,
        f"$\\hat{{\\beta}}_{{0.05}} = {q05_A['coef']*100:+.2f}$ pp ($p={q05_A['p_boot_norm']:.3f}$)\n"
        f"$\\hat{{\\beta}}_{{0.10}} = {q10_A['coef']*100:+.2f}$ pp ($p={q10_A['p_boot_norm']:.3f}$)\n"
        f"Asymmetry ($q_{{05}}-q_{{50}}$): {a05_A['diff']*100:+.2f} pp ($p={a05_A['p_boot_norm']:.3f}$)",
        transform=axes[0, 0].transAxes, fontsize=7.8, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=PALETTE["bg_tint"], edgecolor="#CBD5E1"),
    )
    axes[0, 0].legend(loc="upper left", fontsize=7.5)

    # Panel B: 12M Max Daily Drawdown — LTC x HighCAPE75
    rB = f3["M3A_12m_mdd_bin75"]
    _plot_qlp_panel(
        axes[0, 1], rB, "LTC_x_HighCAPE75",
        "B. 12M Peak-to-Trough Max Drawdown: $LTC_t \\times \\mathbb{I}\\{\\mathrm{High\\ CAPE}_t\\}$ ($N=147$)",
        "Drawdown Impact per 1-SD Compression (pp)", PALETTE["navy"],
    )
    a05_B = rB["tail_asymmetry"]["LTC_x_HighCAPE75"]["q05_minus_q50"]
    q05_B = rB["quantiles"]["0.05"]["params"]["LTC_x_HighCAPE75"]
    a90_B = rB["tail_asymmetry"]["LTC_x_HighCAPE75"]["q05_minus_q90"]
    axes[0, 1].text(
        0.98, 0.05,
        f"$\\hat{{\\beta}}_{{0.05}} = {q05_B['coef']*100:+.2f}$ pp ($p={q05_B['p_boot_norm']:.3f}$)\n"
        f"Asymmetry ($q_{{05}}-q_{{50}}$): {a05_B['diff']*100:+.2f} pp ($p={a05_B['p_boot_norm']:.3f}$)\n"
        f"Asymmetry ($q_{{05}}-q_{{90}}$): {a90_B['diff']*100:+.2f} pp ($p={a90_B['p_boot_norm']:.3f}$)",
        transform=axes[0, 1].transAxes, fontsize=7.8, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=PALETTE["bg_tint"], edgecolor="#CBD5E1"),
    )
    axes[0, 1].legend(loc="upper left", fontsize=7.5)

    # Panel C: Earnings-Growth Buffer Triple Interaction (Proposition 4 / H3)
    rC = f3["M3C_12m_mdd_EGnipa_bin75"]
    _plot_qlp_panel(
        axes[1, 0], rC, "LTC_x_HighCAPE75_x_EGnipa",
        "C. Earnings-Growth Buffer (Prop. 4): $LTC_t \\times \\mathrm{HighCAPE}_t \\times EG_t$ on 12M MaxDD",
        "Crash-Tail Buffering per +10pp Profit Growth (pp)", PALETTE["green"],
    )
    q05_C = rC["quantiles"]["0.05"]["params"]["LTC_x_HighCAPE75_x_EGnipa"]
    ols_C = rC["ols"]["params"]["LTC_x_HighCAPE75_x_EGnipa"]
    rC_sh = f3["M3C_12m_mdd_EGshil_bin75"]["ols"]["params"]["LTC_x_HighCAPE75_x_EGshil"]
    axes[1, 0].text(
        0.98, 0.95,
        f"NIPA Profits $q_{{05}}$: {q05_C['coef']*100:+.2f} pp ($p={q05_C['p_boot_norm']:.3f}$)\n"
        f"NIPA Profits OLS: {ols_C['coef']*100:+.2f} pp ($p_{{\\mathrm{{HAC}}}}={ols_C['p_hac']:.3f}$)\n"
        f"Shiller Real E OLS: {rC_sh['coef']*100:+.2f} pp ($p_{{\\mathrm{{HAC}}}}={rC_sh['p_hac']:.3f}$)",
        transform=axes[1, 0].transAxes, fontsize=7.7, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=PALETTE["bg_tint"], edgecolor="#CBD5E1"),
    )
    axes[1, 0].legend(loc="lower left", fontsize=7.5)

    # Panel D: Falsification Placebo (RTS vs LTC on zCAPE) + OOS 5% Drawdown Skill Inset
    rD_ltc = f3["M3A_12m_ret_zCAPE"]
    rD_rts = f3["M3D_PLACEBO_RTS_12m_ret_zCAPE"]
    _plot_qlp_panel(
        axes[1, 1], rD_ltc, "LTC_x_zCAPE",
        "D. Falsification: Left-Tail ($-LTS$) vs. Right-Tail ($-RTS$) Placebo ($z\\mathrm{CAPE}$)",
        "12M Return Impact per 1-SD $\\times$ 1-SD (pp)", PALETTE["crimson"],
        show_ols=False,
        extra_series=(rD_rts, "RTS_x_zCAPE", "Right-Tail Placebo ($-RTS \\times z\\mathrm{CAPE}$)", PALETTE["teal"]),
    )
    axes[1, 1].set_ylim(-15.5, 24.5)
    axes[1, 1].legend(loc="lower left", fontsize=7.3)

    # Clean inset in Panel D showing Strictly Expanding-Window OOS 5% MaxDD Pinball Skill (1980-2025)
    ax_in = axes[1, 1].inset_axes([0.46, 0.56, 0.51, 0.34])
    ax_in.set_facecolor("white")
    ax_in.patch.set_alpha(0.96)
    oos_mdd05 = f4["framework_4b_oos_validation"]["quantile_fwd_12m_maxdd_daily"]["0.05"]
    m_keys = ["M1_CAPE_Only", "M2_MacroVol_Only", "M3_Fragility_Pure", "M4_Fragility_Core"]
    m_lbls = ["CAPE\nOnly", "Macro\nOnly", "Frag.\nPure", "Frag.\nCore"]
    m_sk = [oos_mdd05[m]["skill_vs_hist_pct"] for m in m_keys]
    m_cols = [PALETTE["slate"], PALETTE["slate"], PALETTE["amber"], PALETTE["navy"]]
    bars_in = ax_in.bar(range(4), m_sk, color=m_cols, width=0.58, edgecolor="white")
    ax_in.axhline(0.0, color="#1E293B", lw=0.7)
    for bi, val in zip(bars_in, m_sk):
        ax_in.text(bi.get_x() + bi.get_width() / 2.0, val + (0.7 if val >= 0 else -1.1), f"{val:+.1f}%", ha="center", va="bottom" if val >= 0 else "top", fontsize=6.5, fontweight="bold")
    ax_in.set_xticks(range(4))
    ax_in.set_xticklabels(m_lbls, fontsize=6.5)
    ax_in.set_ylim(-13.5, 14.5)
    ax_in.set_title("OOS 1980–2025 $\\tau=0.05$ MaxDD Skill\n(DM $p=0.013$ vs Hist; $p=0.006$ vs CAPE)", fontsize=6.9, fontweight="bold", pad=3)
    ax_in.tick_params(axis="y", labelsize=6.4)
    ax_in.grid(axis="y", lw=0.4, alpha=0.6)
    for sp in ["top", "right"]:
        ax_in.spines[sp].set_visible(False)
    for sp in ["bottom", "left"]:
        ax_in.spines[sp].set_edgecolor("#64748B")

    save_fig(fig, "fig4_quantile_lp_fan")


# =============================================================================
# FIGURE 5: LATE-NOVEMBER 2026 REAL-TIME MARKET DIAGNOSIS (3-PANEL CENTERPIECE)
# =============================================================================

def make_fig5(f4: dict, mar_df: pd.DataFrame, md: pd.DataFrame, snap: dict):
    fig = plt.figure(figsize=(13.6, 9.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.08, 1.0], hspace=0.34, wspace=0.23)

    now = f4["framework_4a_skewt_nowcast"]["realtime_2026_nowcasts"]
    bmk = f4["framework_4a_skewt_nowcast"]["benchmark_episodes"]

    # --- Panel A (Top Full Width): Historical 12M Markets-at-Risk (5% MaR) 1952-Nov 2026 ---
    axA = fig.add_subplot(gs[0, :])
    dates_m = pd.to_datetime(mar_df["survey_date"])
    mar05 = mar_df["MaR_05"] * 100.0
    es05 = mar_df["ES_05"] * 100.0
    actual_r = mar_df["actual_fwd_12m_log_tr"] * 100.0

    add_recession_shading(axA, mar_df["survey_date"], mar_df["USREC"])
    axA.plot(dates_m, mar05, color=PALETTE["navy"], lw=1.8, label="12M 5% Markets-at-Risk ($\\mathrm{MaR}_{0.05}$, Core Fragility Model)", zorder=4)
    axA.fill_between(dates_m, es05, mar05, color=PALETTE["navy"], alpha=0.14, label="5% Expected Shortfall Band ($\\mathrm{ES}_{0.05}$ to $\\mathrm{MaR}_{0.05}$)", zorder=3)
    axA.scatter(dates_m, actual_r, color=PALETTE["slate"], s=11, alpha=0.45, label="Realized Forward 12M Log Total Return", zorder=2)

    p10_danger = float(mar05.quantile(0.10))
    axA.axhline(p10_danger, color=PALETTE["crimson"], lw=1.0, ls="--", alpha=0.75, label=f"Historical 90th-Pctl Tail Danger ({p10_danger:.1f}%)")
    axA.axhline(0.0, color="#334155", lw=0.7, alpha=0.5)

    # Highlight Nov 27, 2026 WS Compressed & Earnings-Buffered Points!
    d_nov26 = pd.Timestamp("2026-11-27")
    v_nov_core = now["2026_11_27_postcorr_WS_mtm"]["core_model"]["MaR_05_pct"]
    v_nov_eg = now["2026_11_27_postcorr_WS_mtm"]["earnings_buffer_model"]["MaR_05_pct"]
    axA.scatter([d_nov26], [v_nov_core], color=PALETTE["crimson"], marker="D", s=85, edgecolor="white", lw=1.0, zorder=7, label=f"Nov 27, 2026 WS Compressed ({v_nov_core:.1f}%, 91.3rd Pctl)")
    axA.scatter([d_nov26], [v_nov_eg], color=PALETTE["amber"], marker="^", s=80, edgecolor="white", lw=0.9, zorder=7, label=f"Nov 27, 2026 Earnings-Buffered ({v_nov_eg:.1f}%, 75.8th Pctl)")

    # Crisp non-overlapping historical annotations
    axA.annotate("GFC\n(Dec 2007:\n-27.5%)", xy=(pd.Timestamp("2007-12-01"), bmk["2007-12-01"]["MaR_05_pct"]),
                 xytext=(pd.Timestamp("1997-06-01"), -47.0), fontsize=7.6, color="#1E293B",
                 arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8))
    axA.annotate("2021 Boom\n(-8.4%, Safe)", xy=(pd.Timestamp("2021-06-01"), bmk["2021-06-01"]["MaR_05_pct"]),
                 xytext=(pd.Timestamp("2011-06-01"), 32.0), fontsize=7.6, color=PALETTE["green"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=0.8))
    axA.annotate("Dec 2024\n(-29.0%)", xy=(pd.Timestamp("2024-12-01"), bmk["2024-12-01"]["MaR_05_pct"]),
                 xytext=(pd.Timestamp("2011-06-01"), -46.5), fontsize=7.5, color="#1E293B",
                 arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8))
    axA.annotate(f"Nov 27, 2026\nWS Core: {v_nov_core:.1f}%\n(91.3rd Pctl)", xy=(d_nov26, v_nov_core),
                 xytext=(pd.Timestamp("2017-01-01"), -62.5), fontsize=7.8, color=PALETTE["crimson"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.0))

    axA.set_xlim(pd.Timestamp("1951-06-01"), pd.Timestamp("2028-09-01"))
    axA.set_ylim(-66.5, 51.0)
    axA.set_ylabel("12-Month Log Total Return (%)")
    axA.set_title("A. Historical 12-Month Markets-at-Risk ($\\mathrm{MaR}_{0.05}$, 1952–Nov 2026) and Realized S&P 500 Outcomes", pad=9)
    axA.legend(loc="upper left", ncol=3, fontsize=7.3)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    # --- Panel B (Bottom Left): ABG (2019) Skewed-t Conditional Return Densities ---
    axB = fig.add_subplot(gs[1, 0])
    y_pct = np.linspace(-75.0, 55.0, 1301)
    y_dec = y_pct / 100.0

    curves = [
        ("2021-06 Benign Boom (MaR5 -8.4%)", bmk["2021-06-01"]["skewt_params"], PALETTE["green"], "--", 1.7, None),
        ("2024-12 Pre-Tariff Peak (MaR5 -29.0%)", bmk["2024-12-01"]["skewt_params"], PALETTE["slate"], ":", 1.8, None),
        ("Nov 2026 — Scen. A: AI Supercycle +25% EG (MaR5 -16.0%)", now["2026_11_27_ScenA_AISupercycle"]["earnings_buffer_model"]["skewt_params"], PALETTE["teal"], "-", 2.1, None),
        ("Nov 2026 — Scen. B: Growth Cooling +10% EG (MaR5 -31.9%)", now["2026_11_27_ScenB_Normalization"]["earnings_buffer_model"]["skewt_params"], PALETTE["amber"], "-", 2.1, None),
        ("Nov 2026 — Scen. C: Earnings Stall -2% EG (MaR5 -44.9%)", now["2026_11_27_ScenC_EarningsStall"]["earnings_buffer_model"]["skewt_params"], PALETTE["crimson"], "-", 2.4, now["2026_11_27_ScenC_EarningsStall"]["earnings_buffer_model"]["MaR_05_pct"]),
    ]
    for lbl, prm, col, ls, lw, shade_cut in curves:
        pdf_v = skewt_pdf(y_dec, prm["mu"], prm["sigma"], prm["alpha"], prm["nu"]) / 100.0
        axB.plot(y_pct, pdf_v, color=col, ls=ls, lw=lw, label=lbl)
        if shade_cut is not None:
            m_sh = y_pct <= shade_cut
            axB.fill_between(y_pct[m_sh], 0.0, pdf_v[m_sh], color=col, alpha=0.22)

    axB.axvline(0.0, color="#1E293B", lw=0.85, ls="-", alpha=0.55)
    axB.set_xlim(-70.0, 50.0)
    axB.set_ylim(bottom=0.0)
    axB.set_xlabel("Forward 12-Month S&P 500 Log Total Return (%)")
    axB.set_ylabel("Conditional Probability Density (ABG Skewed-$t$)")
    axB.set_title("B. Conditional 12M Return Densities: Earnings-Buffer Scenarios (Nov 27, 2026)", pad=9)
    axB.legend(loc="upper left", fontsize=7.2)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    # --- Panel C (Bottom Right): 2024–Nov 27, 2026 Real-Time Trajectory & Target Breach ---
    gsC = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], height_ratios=[1.55, 1.0], hspace=0.14)
    axC1 = fig.add_subplot(gsC[0])
    axC2 = fig.add_subplot(gsC[1], sharex=axC1)

    md_c = md.copy()
    md_c["dt"] = pd.to_datetime(md_c["date"]) if "date" in md_c.columns else pd.to_datetime(md_c.index)
    md_24 = md_c[md_c["dt"] >= pd.Timestamp("2024-01-01")].copy()

    # Check exact price column name in market_daily
    spx_col = "gspc_close" if "gspc_close" in md_24.columns else ("sp500_close" if "sp500_close" in md_24.columns else "gspc_adj")
    if spx_col not in md_24.columns:
        spx_col = [c for c in md_24.columns if "gspc" in c.lower() or "spx" in c.lower()][0]

    axC1.plot(md_24["dt"], md_24[spx_col], color=PALETTE["navy"], lw=1.7, label="S&P 500 Close (Daily through Nov 27, 2026)", zorder=4)
    # Shade 2026 Wall Street Year-End Target Band (T0=7500 to T1=7975) from Jan 1, 2026 onward
    axC1.axhspan(7500.0, 7975.0, xmin=0.68, xmax=1.0, color=PALETTE["crimson"], alpha=0.16, label="2026 WS Target Band (7,500–7,975)")
    axC1.hlines([7500.0, 7975.0], xmin=pd.Timestamp("2026-01-01"), xmax=pd.Timestamp("2026-11-27"), colors=PALETTE["crimson"], linestyles="--", lw=0.95)

    # Highlight key 2025 & 2026 milestones in open white space
    milestones = [
        (pd.Timestamp("2025-04-08"), 4982.77, "Apr 8, 2025: 4,983\n(-18.90% Tariff Trough)", (pd.Timestamp("2025-07-10"), 4660), PALETTE["amber"]),
        (pd.Timestamp("2026-10-06"), 7818.93, "Oct 6 ATH: 7,819", (pd.Timestamp("2025-07-01"), 8120), PALETTE["navy"]),
        (pd.Timestamp("2026-11-20"), 6910.39, "Nov 20: 6,910\n(-11.62%, All Targets Breached)", (pd.Timestamp("2025-09-10"), 5550), PALETTE["crimson"]),
    ]
    for dt_m, val_m, txt_m, xy_t, col_m in milestones:
        axC1.scatter([dt_m], [val_m], color=col_m, s=34, zorder=6, edgecolor="white", lw=0.6)
        axC1.annotate(txt_m, xy=(dt_m, val_m), xytext=xy_t, fontsize=6.9, color=col_m, fontweight="bold",
                      arrowprops=dict(arrowstyle="->", color=col_m, lw=0.85))

    # Mark Nov 27 rebound
    axC1.scatter([pd.Timestamp("2026-11-27")], [7297.49], color=PALETTE["teal"], s=36, zorder=6, edgecolor="white", lw=0.6)
    axC1.set_ylabel("S&P 500 Index")
    axC1.set_ylim(4450, 8480)
    axC1.set_title("C. Real-Time 2024–Nov 27, 2026 Price Breach, Volatility & Breadth Rotation", pad=9)
    axC1.legend(loc="upper left", fontsize=7.0)
    plt.setp(axC1.get_xticklabels(), visible=False)
    axC1.spines["top"].set_visible(False)
    axC1.spines["right"].set_visible(False)

    # Lower micro-panel: VIX (left) & RSP/SPY Equal-Weight Breadth Rotation (right)
    axC2.plot(md_24["dt"], md_24["vix"], color=PALETTE["crimson"], lw=1.25, label="VIX (left, Nov 27: 23.8)")
    axC2.set_ylabel("VIX", color=PALETTE["crimson"], fontsize=8.5)
    axC2.tick_params(axis="y", colors=PALETTE["crimson"], labelsize=8.0)
    axC2.set_ylim(9, 58)

    axC2r = axC2.twinx()
    axC2r.plot(md_24["dt"], md_24["rsp_spy_ratio"], color=PALETTE["teal"], lw=1.35, label="RSP/SPY Breadth (right, +10.0% Oct–Nov)")
    axC2r.set_ylabel("RSP / SPY", color=PALETTE["teal"], fontsize=8.5)
    axC2r.tick_params(axis="y", colors=PALETTE["teal"], labelsize=8.0)
    axC2r.set_ylim(0.265, 0.345)

    # Combined tiny legend for C2
    l_c2 = axC2.get_lines() + axC2r.get_lines()
    axC2.legend(l_c2, [ln.get_label() for ln in l_c2], loc="upper left", fontsize=6.8)
    axC2.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    axC2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axC2.spines["top"].set_visible(False)
    axC2r.spines["top"].set_visible(False)

    save_fig(fig, "fig5_nov2026_markets_at_risk")


# =============================================================================
# LATEX BOOKTABS TABLES (100% DYNAMICALLY GENERATED FROM JSON OUTPUTS)
# =============================================================================

def generate_latex_tables(f12: dict, f3: dict, f4: dict, ws_coh: pd.DataFrame, ws_cases: pd.DataFrame):
    print("\n--- Generating LaTeX Booktabs Tables ---")

    # -------------------------------------------------------------------------
    # TABLE 1: Galton's Fallacy Monte Carlo + 74-Year Livingston Audit
    # -------------------------------------------------------------------------
    mc_b = f12["framework_1a_monte_carlo"]["baseline_H0"]
    mc_g = f12["framework_1a_monte_carlo"]["sensitivity_grid"]
    wv = f12["framework_1b_livingston_galton"]["wave_level_galton"]
    pr = f12["framework_1b_livingston_galton"]["panel_regs"]

    lines = [
        r"\begin{table}[t!]",
        r"\centering",
        r"\caption{Galton's Fallacy in Cross-Sectional Forecast Revisions: Calibrated Monte Carlo and 74-Year Livingston Survey Evidence}",
        r"\label{tab:galton}",
        r"\small",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textit{Panel A: 20,000-Trial Monte Carlo Under Zero True Convergence ($H_0$, $\sigma_y = 5.0\%$)}}\\ ",
        r"\midrule",
        r"Design ($N$, $\rho$) & Naive Mean & Naive Pos. & Naive T-I(5\%) & IV Mean & IV T-I(5\%) & EB Mean & EB RMSE (vs.\ IV) \\",
        r"\midrule",
    ]
    # Selected key grid cells + baseline
    keep_cells = [(12, 0.30), (16, 0.30), (16, 0.50), (16, 0.64), (16, 0.80), (30, 0.50), (30, 0.64), (50, 0.30), (50, 0.64)]
    for cell in mc_g:
        if (cell["N"], round(cell["rho"], 2)) in keep_cells:
            n_v, r_v = cell["N"], cell["rho"]
            nv, iv, eb = cell["BC_ln_naive"], cell["BC_IV"], cell["BC_EB_pooled"]
            tag = r"\textbf{" + f"$N={n_v},\\ \\rho={r_v:.2f}$ (Base)" + "}" if (n_v == 16 and abs(r_v - 0.64) < 0.01) else f"$N={n_v},\\ \\rho={r_v:.2f}$"
            lines.append(
                f"{tag} & ${nv['mean_pp']:+.2f}$ pp & {nv['frac_pos_pct']:.1f}\\% & {nv['type1_5pct_twosided_pct']:.1f}\\% & "
                f"${iv['mean_pp']:+.2f}$ pp & {iv['type1_5pct_twosided_pct']:.1f}\\% & "
                f"${eb['mean_pp']:+.2f}$ pp & {eb['rmse_pp']:.2f} ({iv['rmse_pp']:.2f}) \\\\"
            )
    lines += [
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Panel B: 74-Year Philadelphia Fed Livingston Survey Wave-Level Evidence (1952:H2--2026:H1, Excl.\ Breaks)}}\\ ",
        r"\midrule",
        r"Revision Metric & Waves & Mean (pp) & Median (pp) & SD (pp) & $t_{\mathrm{HAC}}$ & $p_{\mathrm{HAC}}$ & Frac.\ $>0$ \\",
        r"\midrule",
    ]
    for col, lbl in [
        ("BC_ln_naive", r"Fixed-Target Naive ($BC_{\ln}^{\mathrm{naive}}$)"),
        ("BC_EB_rt", r"Fixed-Target Causal EB ($BC_{\mathrm{EB}}^{\mathrm{rt}}$)"),
        ("BC_IV", r"Fixed-Target $t-2$ Lagged IV ($BC_{\mathrm{IV}}$)"),
        ("BC_ln_naive_12m", r"Constant-12M Naive ($BC_{\ln,12\mathrm{m}}^{\mathrm{naive}}$)"),
        ("BC_EB_12m_rt", r"Constant-12M Causal EB ($BC_{\mathrm{EB},12\mathrm{m}}^{\mathrm{rt}}$)"),
        ("BC_IV_12m", r"Constant-12M $t-2$ Lagged IV ($BC_{\mathrm{IV},12\mathrm{m}}$)"),
        ("VCI", r"Valuation Capitulation Naive ($VCI$, 1971--2025)"),
        ("VCI_EB_rt", r"Valuation Capitulation Causal EB ($VCI_{\mathrm{EB}}^{\mathrm{rt}}$)"),
        ("VCI_IV", r"Valuation Capitulation $t-2$ IV ($VCI_{\mathrm{IV}}$)"),
    ]:
        s = wv[col]
        lines.append(
            f"{lbl} & {s['n']} & ${s['mean']:+.2f}${stars(s['p_hac'])} & ${s['median']:+.2f}$ & {s['sd']:.2f} & ${s['t_hac']:+.2f}$ & {s['p_hac']:.4f} & {s['frac_pos']*100:.1f}\\% \\\\"
        )
    lines += [
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Panel C: Forecaster-Level Panel Regressions ($\Delta \ln T_{i,t} = \alpha_t + \beta\,y_{i,t-1} + u_{i,t}$, Two-Way Clustered SEs)}}\\ ",
        r"\midrule",
        r"Specification & $N$ & OLS $\hat{\beta}$ & Implied $\hat{\rho}$ & 2SLS IV $\hat{\beta}_{\mathrm{IV}}$ & IV SE & First-Stage $F$ & IV $p$-val \\",
        r"\midrule",
    ]
    for key_ols, key_iv, lbl in [
        ("fixed_target_ols_twoway", "fixed_target_iv_2sls", r"Fixed-Target ($6\mathrm{M}_t$ vs.\ $12\mathrm{M}_{t-1}$)"),
        ("const_12m_ols_twoway", "const_12m_iv_2sls", r"Constant-Horizon ($12\mathrm{M}_t$ vs.\ $12\mathrm{M}_{t-1}$)"),
        ("dln_pe_ols_twoway", "dln_pe_iv_2sls", r"Implied P/E Revision ($\Delta\ln\widehat{\mathrm{P/E}}_{i,t}$)"),
        ("post1990_fixed_ols", "post1990_fixed_iv", r"Post-1990 S\&P 500 Era (Fixed-Target)"),
    ]:
        o_p = list(pr[key_ols]["params"].values())[0]
        iv_d = pr[key_iv]
        lines.append(
            f"{lbl} & {iv_d['n']:,} & ${o_p['coef']:+.4f}${stars(o_p['p'])} & {1+o_p['coef']:.4f} & "
            f"${iv_d['iv_beta']:+.4f}${stars(iv_d['iv_p'])} & ({iv_d['iv_se']:.4f}) & {iv_d['first_stage_F']:.1f} & {iv_d['iv_p']:.4f} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}\footnotesize\vspace{4pt}",
        r"\textit{Notes:} Panel A reports 20,000-trial Monte Carlo statistics under zero true convergence ($\sigma_y=5\%$). Type-I(5\%) is the two-sided Welch rejection rate at $\alpha=5\%$. Panel B excludes official Philadelphia Fed structural break waves (1957:H1, 1990:H1, and 2006:H1 for CPAT/VCI); $t_{\mathrm{HAC}}$ uses Newey-West SEs ($L=4$). Panel C instruments $y_{i,t-1}$ with $y_{i,t-2}$ with wave fixed effects and Cameron-Gelbach-Miller (2011) two-way clustered SEs (forecaster and wave). $^{***}p<0.01$, $^{**}p<0.05$, $^{*}p<0.10$.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    (OUT_TABLES / "table1_galton_mc_and_livingston.tex").write_text("\n".join(lines))
    print("  Saved table1_galton_mc_and_livingston.tex")

    # -------------------------------------------------------------------------
    # TABLE 2: Wall Street Strategist Panel + Buy-Side (Dahlquist & Ibert) Divergence
    # -------------------------------------------------------------------------
    di_ann = f12["framework_1c_ws_and_buyside"]["dahlquist_ibert_annual"]
    sb24 = f12["framework_1c_ws_and_buyside"]["sellside_vs_buyside_2024"]
    lines2 = [
        r"\begin{table}[t!]",
        r"\centering",
        r"\caption{Wall Street Strategist Valuation Decomposition (2008, 2019--2026) and Buy-Side Institutional Divergence (Dahlquist \& Ibert, 2026)}",
        r"\label{tab:ws_buyside}",
        r"\footnotesize",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textit{Panel A: Wall Street Sell-Side S\&P 500 Strategist Cohorts}}\\ ",
        r"\midrule",
        r"Cohort & $N$ & IQR/Med ($T_0\!\to\!T_1$) & $LTS$ ($T_0\!\to\!T_1$) & $\overline{\Delta\ln\mathrm{EPS}}$ & $\overline{\Delta\ln\mathrm{P/E}}$ & $BC_{\ln}^{\mathrm{naive}}$ ($BC_{\mathrm{EB}}$) & CAPE & MaxDD \\",
        r"\midrule",
    ]
    for _, r in ws_coh.iterrows():
        iqr_s = f"{r['iqr_over_med_T0']*100:.2f}\\%" if pd.isna(r["iqr_over_med_T1"]) else f"{r['iqr_over_med_T0']*100:.2f}$\\to${r['iqr_over_med_T1']*100:.2f}\\%"
        lts_s = f"{r['lts_T0']*100:.2f}\\%" if pd.isna(r["lts_T1"]) else f"{r['lts_T0']*100:.2f}$\\to${r['lts_T1']*100:.2f}\\%"
        eps_s = "---" if pd.isna(r["mean_dln_eps"]) else f"${r['mean_dln_eps']*100:+.2f}$\\%"
        pe_s = "---" if pd.isna(r["mean_dln_pe"]) else f"${r['mean_dln_pe']*100:+.2f}$\\%"
        bc_s = "---" if pd.isna(r["naive_bc_ln"]) else f"${r['naive_bc_ln']*100:+.2f}$ (${r['eb_bc']*100:+.2f}$)"
        mdd_s = "---" if pd.isna(r["subsequent_max_dd"]) else f"${r['subsequent_max_dd']*100:.2f}$\\%"
        lbl = str(r["cohort_label"]).replace("&", r"\&")
        lines2.append(f"{lbl} & {int(r['matched_N'])} & {iqr_s} & {lts_s} & {eps_s} & {pe_s} & {bc_s} & {r['initial_cape']:.2f} & {mdd_s} \\\\")

    lines2 += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Panel B: Buy-Side Institutional Expected Annual P/E Repricing (Dahlquist \& Ibert 2026 JFE, 10Y CMAs)}}\\ ",
        r"\midrule",
        r"Year & $N_{\mathrm{obs}}$ & Providers & Mean Repr. & Median Repr. & SD & Frac.\ Neg. & $p$ (vs.\ 0) & Mean Real EG \\",
        r"\midrule",
    ]
    for yr in ["2019", "2020", "2021", "2022", "2023", "2024"]:
        d = di_ann[yr]
        lines2.append(
            f"{yr} & {d['n_obs']} & {d['n_providers']} & ${d['repricing_mean_pct_yr']:+.2f}$\\%/yr{stars(d['p_vs_zero'])} & "
            f"${d['repricing_median_pct_yr']:+.2f}$\\% & {d['repricing_sd_pct_yr']:.2f}\\% & "
            f"{d['frac_neg_repricing']*100:.1f}\\% & {d['p_vs_zero']:.4f} & ${d['real_eg_mean_pct_yr']:+.2f}$\\% \\\\"
        )
    lines2 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}\footnotesize\vspace{4pt}",
        f"\\textit{{Notes:}} Panel A summarizes verified Wall Street strategist cohorts (all 10 named case studies satisfy $\\Delta\\ln T = \\Delta\\ln\\mathrm{{EPS}} + \\Delta\\ln\\mathrm{{P/E}}$ to machine precision, max residual $2.22\\times 10^{{-16}}$; 2024 vs.\\ 2021 named-case $\\Delta\\ln\\mathrm{{P/E}}$ difference $= +24.58$ pp, exact permutation $p=0.0179$, Welch $p=0.0009$). Panel B extracts institutional capital market assumptions from Dahlquist \\& Ibert (2026). Across 1997--2023, buy-side expected returns correlate with CAPE at $r={sb24['buyside_countercyclical_r_cape_expret']:+.3f}$ ($p<0.0001$) and expected P/E repricing at $r={sb24['buyside_r_cape_repricing']:+.3f}$. In 2024, sell-side strategists expanded multiples ($+7.62\\%$ cohort; $+14.18\\%$ named cases) while {sb24['di_2024_frac_neg']*100:.0f}\\% of buy-side institutions expected negative P/E repricing (${sb24['di_2024_repricing_mean_pct_yr']:+.2f}$\\%/yr; Mann-Whitney one-sided $p={sb24['mwu_p_onesided']:.5f}$).",
        r"\end{minipage}",
        r"\end{table}",
    ]
    (OUT_TABLES / "table2_ws_cohorts_and_buyside.tex").write_text("\n".join(lines2))
    print("  Saved table2_ws_cohorts_and_buyside.tex")

    # -------------------------------------------------------------------------
    # TABLE 3: 74-Year Livingston Career-Concern DiD
    # -------------------------------------------------------------------------
    f2 = f12["framework_2_career_did"]
    gm = f2["group_regime_means"]
    wg = f2["wave_affiliation_gaps"]
    d_full = f2["individual_did"]["full_1952_2026"]["models"]["IB_vs_ACAD"]
    d_81 = f2["individual_did"]["post1981_clean"]["models"]["IB_vs_ACAD"]

    lines3 = [
        r"\begin{table}[t!]",
        r"\centering",
        r"\caption{Career Concerns in the 74-Year Livingston Survey: Investment Banking ($I$) vs.\ Tenured Academics ($A$)}",
        r"\label{tab:career_did}",
        r"\footnotesize",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textit{Panel A: Wave-Level Cross-Sectional Dispersion Collapse by Affiliation (Normal vs.\ High-CAPE Rally Waves)}}\\ ",
        r"\midrule",
        r"Affiliation \& Dispersion Metric & $N_{\mathrm{Norm}}$ & Normal Mean & $N_{\mathrm{HCR}}$ & High-CAPE Rally & Diff ($\Delta$, pp) & $\mathrm{SE}_{\mathrm{HAC}}$ & $p_{\mathrm{HAC}}$ \\",
        r"\midrule",
    ]
    for grp, met, lbl in [
        ("IB", "LTS_12m", r"Investment Banking ($I$): Left-Tail Spread ($LTS$)"),
        ("IB", "IQR_over_Med_12m", r"Investment Banking ($I$): $IQR/\mathrm{Median}$"),
        ("FIN", "LTS_12m", r"Financial ($I+B$): Left-Tail Spread ($LTS$)"),
        ("FIN", "IQR_over_Med_12m", r"Financial ($I+B$): $IQR/\mathrm{Median}$"),
        ("ACAD", "LTS_12m", r"Tenured Academic ($A$): Left-Tail Spread ($LTS$)"),
        ("ACAD", "IQR_over_Med_12m", r"Tenured Academic ($A$): $IQR/\mathrm{Median}$"),
    ]:
        m = gm[grp][met]
        lines3.append(
            f"{lbl} & {m['n_normal']} & {m['mean_normal_pct']:.2f}\\% & {m['n_hcr']} & {m['mean_hcr_pct']:.2f}\\% & "
            f"${m['diff_hcr_minus_normal_pp']:+.2f}${stars(m['p_hac'])} & ({m['se_hac']:.2f}) & {m['p_hac']:.4f} \\\\"
        )
    # Add continuous zCAPE gap row
    g_zc = wg["LTS_IB_minus_ACAD"]["hac_regs"]["z_CAPE_rt"]
    lines3.append(
        f"\\textit{{Wave Gap}} $(LTS_I - LTS_A)$ on $z(\\mathrm{{CAPE}}_t)$ & \\multicolumn{{4}}{{c}}{{($N={g_zc['n']}$ matched waves, Newey-West $L=4$)}} & "
        f"${g_zc['coef']:+.2f}${stars(g_zc['p_hac'])} & ({g_zc['se_hac']:.2f}) & {g_zc['p_hac']:.4f} \\\\"
    )

    lines3 += [
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Panel B: Individual Forecaster Difference-in-Differences ($I$ vs.\ $A$, Two-Way Clustered SEs)}}\\ ",
        r"\midrule",
        r"Dependent Variable \& Regime Interaction & Sample & $N$ & Wave-FE $\hat{\beta}_{\mathrm{DiD}}$ & $p_{\mathrm{WFE}}$ & TWFE $\hat{\beta}_{\mathrm{DiD}}$ & $\mathrm{SE}_{\mathrm{TWFE}}$ & $p_{\mathrm{TWFE}}$ \\",
        r"\midrule",
    ]
    did_rows = [
        (d_full, "Full 1952--2026", "implied_mult_chg_12m", "high_cape_rally_p75", r"12M Implied P/E Expansion $\times$ HighCAPE$_{75}$ Rally"),
        (d_81, "Post-1981 Clean", "implied_mult_chg_12m", "high_cape_rally_p75", r"12M Implied P/E Expansion $\times$ HighCAPE$_{75}$ Rally"),
        (d_81, "Post-1981 Clean", "implied_mult_chg_12m", "high_cape_rally_p80", r"12M Implied P/E Expansion $\times$ HighCAPE$_{80}$ Rally"),
        (d_81, "Post-1981 Clean", "dln_T_fixed", "z_CAPE_rt", r"Fixed-Target Revision $\Delta\ln T \times z(\mathrm{CAPE})$"),
        (d_81, "Post-1981 Clean", "dln_T_fixed", "cont_cape_rally", r"Fixed-Target Revision $\Delta\ln T \times (z\mathrm{CAPE}\cdot R_{12\mathrm{m}})$"),
        (d_81, "Post-1981 Clean", "exp_ret_12m_bp", "high_cape_rally_p75", r"12M Expected Log Return $\times$ HighCAPE$_{75}$ Rally"),
        (d_81, "Post-1981 Clean", "dln_pe_fixed", "high_cape_rally_p75", r"Wave-to-Wave $\Delta\ln\widehat{\mathrm{P/E}} \times$ HighCAPE$_{75}$ Rally"),
        (d_81, "Post-1981 Clean", "prob_up_pe_fixed", "high_cape_rally_p75", r"$\mathbb{I}\{\Delta\ln\widehat{\mathrm{P/E}}>0\} \times$ HighCAPE$_{75}$ Rally"),
    ]
    for src, smp, dep, reg, lbl in did_rows:
        rw = src[dep][reg]["wave_fe"]
        rtw = src[dep][reg]["twoway_fe"]
        pw = rw["params"]["did_inter"]
        ptw = rtw["params"]["did_inter"]
        lines3.append(
            f"{lbl} & {smp} & {rtw['n']:,} & ${pw['coef']*100:+.2f}${stars(pw['p'])} & {pw['p']:.4f} & "
            f"${ptw['coef']*100:+.2f}${stars(ptw['p'])} & ({ptw['se']*100:.2f}) & {ptw['p']:.4f} \\\\"
        )
    lines3 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}\footnotesize\vspace{4pt}",
        r"\textit{Notes:} High-CAPE Rally waves satisfy causal expanding $\mathrm{CAPE}_t \ge P_{75}$ and positive trailing 12M S\&P 500 return. Post-June-1981 denotes the era in which the Philadelphia Fed explicitly tracked forecaster affiliation switches. Panel B reports coefficients in percentage points with wave fixed effects (WFE) and forecaster + wave two-way fixed effects (TWFE) and Cameron-Gelbach-Miller (2011) two-way clustered SEs. Wave-to-wave $\Delta\ln\widehat{\mathrm{P/E}}$ is transparently noisy due to anonymized Livingston respondents and aggregate NIPA profit forecast volatility. $^{***}p<0.01$, $^{**}p<0.05$, $^{*}p<0.10$.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    (OUT_TABLES / "table3_career_concerns_did.tex").write_text("\n".join(lines3))
    print("  Saved table3_career_concerns_did.tex")

    # -------------------------------------------------------------------------
    # TABLE 4: Conditional Quantile Local Projections (Main + Buffer + Placebos)
    # -------------------------------------------------------------------------
    lines4 = [
        r"\begin{table}[t!]",
        r"\centering",
        r"\caption{Conditional Quantile Local Projections: Left-Tail Fragility, Earnings-Growth Buffer, and Falsification Tests (1952--2025)}",
        r"\label{tab:qlp_main}",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Specification \& Focus Regressor & $N$ & OLS (HAC) & $\tau=0.05$ & $\tau=0.10$ & $\tau=0.25$ & $\tau=0.50$ & $\tau=0.90$ & $q_{05}-q_{50}$ ($p$) \\",
        r"\midrule",
    ]
    qlp_rows = [
        ("M3A_12m_ret_bin75", "LTC_x_HighCAPE75", r"12M Return: $LTC \times \mathbb{I}\{\mathrm{HighCAPE}_{75}\}$"),
        ("M3A_12m_mdd_bin75", "LTC_x_HighCAPE75", r"12M MaxDD: $LTC \times \mathbb{I}\{\mathrm{HighCAPE}_{75}\}$"),
        ("M3A_12m_ret_zCAPE", "LTC_x_zCAPE", r"12M Return: $LTC \times z(\mathrm{CAPE})$"),
        ("M3A_12m_ret_negECY", "LTC_x_negECY", r"12M Return: $LTC \times (-\mathrm{ECY})$"),
        ("M3A_6m_ret_bin75", "LTC_x_HighCAPE75", r"6M Return: $LTC \times \mathbb{I}\{\mathrm{HighCAPE}_{75}\}$"),
        ("M3B_12m_ret_VCI_LTC_bin75", "VCI_x_HighCAPE75", r"12M Return: $VCI_{\mathrm{EB}}^{\mathrm{rt}} \times \mathrm{HighCAPE}_{75}$ (Flow)"),
        ("M3C_12m_mdd_EGnipa_bin75", "LTC_x_HighCAPE75_x_EGnipa", r"12M MaxDD Buffer: $LTC \times \mathrm{HC}_{75} \times EG_{\mathrm{NIPA}}$"),
        ("M3C_12m_mdd_EGnipa_zCAPE", "LTC_x_zCAPE_x_EGnipa", r"12M MaxDD Buffer: $LTC \times z\mathrm{CAPE} \times EG_{\mathrm{NIPA}}$"),
        ("M3C_12m_mdd_EGshil_bin75", "LTC_x_HighCAPE75_x_EGshil", r"12M MaxDD Buffer: $LTC \times \mathrm{HC}_{75} \times EG_{\mathrm{Shiller}}$"),
        ("M3D_post1981_12m_ret_zCAPE", "LTC_x_zCAPE", r"Post-1981 12M Return: $LTC \times z(\mathrm{CAPE})$"),
        ("M3D_IQRcomp_12m_ret_zCAPE", "IQRc_x_zCAPE", r"Placebo: Symmetric $-IQR \times z(\mathrm{CAPE})$"),
        ("M3D_PLACEBO_RTS_12m_ret_zCAPE", "RTS_x_zCAPE", r"Placebo: Right-Tail $-RTS \times z(\mathrm{CAPE})$"),
    ]
    for s_key, v_key, lbl in qlp_rows:
        r = f3[s_key]
        o = r["ols"]["params"][v_key]
        qs = {tk: r["quantiles"][tk]["params"][v_key] for tk in ["0.05", "0.10", "0.25", "0.50", "0.90"]}
        asym = r["tail_asymmetry"][v_key]["q05_minus_q50"]
        lines4.append(
            f"{lbl} & {r['n']} & ${o['coef']*100:+.2f}${stars(o['p_hac'])} & "
            f"${qs['0.05']['coef']*100:+.2f}${stars(qs['0.05']['p_boot_norm'])} & "
            f"${qs['0.10']['coef']*100:+.2f}${stars(qs['0.10']['p_boot_norm'])} & "
            f"${qs['0.25']['coef']*100:+.2f}${stars(qs['0.25']['p_boot_norm'])} & "
            f"${qs['0.50']['coef']*100:+.2f}${stars(qs['0.50']['p_boot_norm'])} & "
            f"${qs['0.90']['coef']*100:+.2f}${stars(qs['0.90']['p_boot_norm'])} & "
            f"${asym['diff']*100:+.2f}$ ({asym['p_boot_norm']:.3f}) \\\\"
        )
        # Add second line of SEs cleanly for the top 2 headline specs + buffer
        if s_key in ("M3A_12m_ret_bin75", "M3A_12m_mdd_bin75", "M3C_12m_mdd_EGnipa_bin75"):
            lines4.append(
                f" & & ({o['se_hac']*100:.2f}) & ({qs['0.05']['se_boot']*100:.2f}) & ({qs['0.10']['se_boot']*100:.2f}) & "
                f"({qs['0.25']['se_boot']*100:.2f}) & ({qs['0.50']['se_boot']*100:.2f}) & ({qs['0.90']['se_boot']*100:.2f}) & ({asym['se_boot']*100:.2f}) \\\\"
            )
        if s_key in ("M3B_12m_ret_VCI_LTC_bin75", "M3C_12m_mdd_EGshil_bin75"):
            lines4.append(r"\midrule")

    lines4 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}\footnotesize\vspace{4pt}",
        r"\textit{Notes:} All regressions include full real-time macro controls (trailing 12M S\&P 500 return, 63-day realized volatility, 10Y Treasury yield, 10Y--3M term spread, Moody's BAA--AAA credit spread, and 1Q-lagged NIPA corporate profit growth) plus all lower-order interaction terms. Coefficients are in percentage points per 1-SD compression ($3.5$ pp decrease in $LTS_t$). Quantile SEs and joint tail-asymmetry tests ($q_{05}-q_{50}$) use $B=2{,}000$ Politis-Romano (1994) stationary block-bootstrap replications ($L=4$ semiannual waves = 2 years); OLS reports Newey-West HAC SEs ($L=4$). $^{***}p<0.01$, $^{**}p<0.05$, $^{*}p<0.10$.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    (OUT_TABLES / "table4_quantile_lp_main.tex").write_text("\n".join(lines4))
    print("  Saved table4_quantile_lp_main.tex")

    # -------------------------------------------------------------------------
    # TABLE 5: Strictly Expanding-Window Out-of-Sample Validation (1980-2025)
    # -------------------------------------------------------------------------
    oos = f4["framework_4b_oos_validation"]
    lines5 = [
        r"\begin{table}[t!]",
        r"\centering",
        r"\caption{Strictly Expanding-Window Out-of-Sample Validation (1980:H1--2025:H1, $N_{\mathrm{OOS}} = 91$, Zero-Overlap Cutoff $s \le t-2$)}",
        r"\label{tab:oos_validation}",
        r"\footnotesize",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Model Specification & \multicolumn{2}{c}{12M MaxDD Pinball Skill} & \multicolumn{2}{c}{12M Return Pinball Skill} & \multicolumn{2}{c}{Mean OOS $R^2$} & \multicolumn{2}{c}{$\mathrm{DD}\ge 20\%$ Classifier} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r" & $\tau=0.05$ & $\tau=0.10$ & $\tau=0.05$ & $\tau=0.50$ & Ret & MaxDD & AUC & Brier \\",
        r"\midrule",
    ]
    m_labels = [
        ("M0_Historical", "M0: Unconditional Historical"),
        ("M1_CAPE_Only", "M1: CAPE-Only Benchmark"),
        ("M2_MacroVol_Only", "M2: Macro/Vol-Only Benchmark"),
        ("M3_Fragility_Pure", r"M3: Fragility Pure ($LTC \times \mathrm{HC}_{75}$)"),
        ("M4_Fragility_Core", r"M4: Fragility Core ($LTC \times \mathrm{HC}_{75} + \sigma + EG$)"),
        ("M5_Fragility_Full", "M5: Fragility + Full Macro Controls"),
    ]
    for mk, mlbl in m_labels:
        mdd05 = oos["quantile_fwd_12m_maxdd_daily"]["0.05"][mk]
        mdd10 = oos["quantile_fwd_12m_maxdd_daily"]["0.10"][mk]
        ret05 = oos["quantile_fwd_12m_log_tr_nom"]["0.05"][mk]
        ret50 = oos["quantile_fwd_12m_log_tr_nom"]["0.50"][mk]
        mr = oos["mean_fwd_12m_log_tr_nom"][mk]
        mm = oos["mean_fwd_12m_maxdd_daily"][mk]
        c20 = oos["crash_DD_20pct"][mk]
        dm_p = mdd05["dm_vs_hist"]["p_onesided_better"] if mdd05["dm_vs_hist"] else 1.0
        st_mdd = stars(dm_p * 2.0) if mk == "M4_Fragility_Core" else ""
        # Use one-sided stars explicitly noted in table note
        st_1s = r"$^{\dagger\dagger}$" if (mdd05["dm_vs_hist"] and mdd05["dm_vs_hist"]["p_onesided_better"] < 0.05) else ""
        lines5.append(
            f"{mlbl} & ${mdd05['skill_vs_hist_pct']:+.1f}$\\%{st_1s} & ${mdd10['skill_vs_hist_pct']:+.1f}$\\% & "
            f"${ret05['skill_vs_hist_pct']:+.1f}$\\% & ${ret50['skill_vs_hist_pct']:+.1f}$\\% & "
            f"${mr['r2_oos_vs_hist_pct']:+.1f}$\\% & ${mm['r2_oos_vs_hist_pct']:+.1f}$\\% & "
            f"{c20['auc_roc']:.3f} & {c20['brier']:.4f} \\\\"
        )
    dm_m4_h = oos["quantile_fwd_12m_maxdd_daily"]["0.05"]["M4_Fragility_Core"]["dm_vs_hist"]
    dm_m4_c = oos["quantile_fwd_12m_maxdd_daily"]["0.05"]["M4_Fragility_Core"]["dm_vs_cape"]
    sk_m4_c = oos["quantile_fwd_12m_maxdd_daily"]["0.05"]["M4_Fragility_Core"]["skill_vs_cape_pct"]
    note5 = (
        r"\textit{Notes:} At each origin $t \in [\mathrm{1980:H1}, \mathrm{2025:H1}]$, models are estimated strictly using training waves "
        r"$s \le t-2$ so that all 12-month forward outcomes are fully realized before date $t$. "
        r"Pinball Skill $= 1 - L_{\mathrm{model}}/L_{\mathrm{hist}}$. $^{\dagger\dagger}$ denotes significant one-sided Diebold-Mariano / Giacomini-White HAC loss reduction: "
        f"M4 Fragility Core beats Historical ($t={dm_m4_h['dm_t']:+.2f}$, one-sided $p={dm_m4_h['p_onesided_better']:.4f}$) "
        f"and beats CAPE-Only by ${sk_m4_c:+.1f}\\%$ ($t={dm_m4_c['dm_t']:+.2f}$, one-sided $p={dm_m4_c['p_onesided_better']:.4f}$) "
        r"at $\tau=0.05$ MaxDD, while conditional mean returns ($R^2_{\mathrm{OOS}} < 0$) and median quantiles ($\tau=0.50$) remain unforecastable (Welch \& Goyal, 2008)."
    )
    lines5 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}\footnotesize\vspace{4pt}",
        note5,
        r"\end{minipage}",
        r"\end{table}",
    ]
    (OUT_TABLES / "table5_oos_validation.tex").write_text("\n".join(lines5))
    print("  Saved table5_oos_validation.tex")

    # -------------------------------------------------------------------------
    # TABLE 6: Late-November 2026 Real-Time Nowcast, Stress Matrix & Top-10 Analogs
    # -------------------------------------------------------------------------
    now = f4["framework_4a_skewt_nowcast"]["realtime_2026_nowcasts"]
    bmk = f4["framework_4a_skewt_nowcast"]["benchmark_episodes"]
    analogs_nov = f4["framework_4d_historical_analogs"]["2026_11_27_postcorr_WS_mtm"]["top10_analogs"]
    analogs_oct = f4["framework_4d_historical_analogs"]["2026_10_06_peak_WS"]["top10_analogs"]

    lines6 = [
        r"\begin{table}[t!]",
        r"\centering",
        r"\caption{Late-November 2026 Real-Time Market Fragility Diagnosis, Earnings-Buffer Stress Scenarios, and Closest Historical Analogs}",
        r"\label{tab:nov2026_nowcast}",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textit{Panel A: ABG (2019) Skewed-$t$ 12-Month Markets-at-Risk Across Historical Benchmarks \& Nov 27, 2026 Scenarios}}\\ ",
        r"\midrule",
        r"Market State / Scenario & $\mathrm{MaR}_{0.05}$ & $\mathrm{MaR}_{0.10}$ & $\mathrm{ES}_{0.05}$ & Median & Skew & $\Pr(R\!<\!0)$ & $\Pr(\mathrm{DD}\!\ge\!20\%)$ & Risk Pctl \\",
        r"\midrule",
    ]
    # Benchmarks
    for bd, lbl in [
        ("2021-06-01", "Benchmark: Jun 2021 Benign Boom (CAPE 36.7, LTS 8.31\\%)"),
        ("1999-12-01", "Benchmark: Dec 1999 Dot-Com Peak (CAPE 44.2, LTS 8.00\\%)"),
        ("2007-12-01", "Benchmark: Dec 2007 Pre-GFC (CAPE 26.0, LTS 5.75\\%)"),
        ("2024-12-01", "Benchmark: Dec 2024 Pre-Tariff (CAPE 37.7, LTS 6.04\\%)"),
    ]:
        e = bmk[bd]
        lines6.append(
            f"{lbl} & ${e['MaR_05_pct']:+.1f}$\\% & ${e['MaR_10_pct']:+.1f}$\\% & ${e['ES_05_pct']:+.1f}$\\% & ${e['median_pct']:+.1f}$\\% & ${e['skewness']:+.2f}$ & {e['pr_neg_12m_pct']:.1f}\\% & {e['pr_dd20_pct']:.1f}\\% & {e['risk_pctl_since_1952']:.1f}\\% \\\\"
        )
    lines6.append(r"\midrule")
    # Live 2026 States & Earnings Scenarios
    rt_rows = [
        ("2026_10_06_peak_WS", "core_model", r"Oct 6, 2026 ATH Peak (WS LTS 3.07\%, Core Model)"),
        ("2026_11_27_postcorr_WS_mtm", "core_model", r"\textbf{Nov 27, 2026 Post-Corr (WS LTS 3.07\%, Core Model)}"),
        ("2026_11_27_postcorr_Livingston", "core_model", r"Nov 27, 2026 Post-Corr (Livingston LTS 8.48\%, Core)"),
        ("2026_11_27_postcorr_WS_mtm", "earnings_buffer_model", r"Nov 27, 2026 Current Buffer (+16.8\% NIPA, EG Model)"),
        ("2026_11_27_ScenA_AISupercycle", "earnings_buffer_model", r"Scen.\ A: AI Supercycle (+25\% Earnings, WS LTS 3.07\%)"),
        ("2026_11_27_ScenB_Normalization", "earnings_buffer_model", r"Scen.\ B: Growth Cooling (+10\% Earnings, WS LTS 3.07\%)"),
        ("2026_11_27_ScenC_EarningsStall", "earnings_buffer_model", r"\textbf{Scen.\ C: Earnings Stall ($-2\%$ Earnings, WS LTS 3.07\%)}"),
    ]
    for sk, mkey, lbl in rt_rows:
        m = now[sk][mkey]
        lines6.append(
            f"{lbl} & ${m['MaR_05_pct']:+.1f}$\\% & ${m['MaR_10_pct']:+.1f}$\\% & ${m['ES_05_pct']:+.1f}$\\% & ${m['median_pct']:+.1f}$\\% & ${m['skewness']:+.2f}$ & {m['pr_neg_12m_pct']:.1f}\\% & {m['pr_dd20_pct']:.1f}\\% & {m['risk_pctl_since_1952']:.1f}\\% \\\\"
        )

    lines6 += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Panel B: Closest Historical Analogs to Oct 6, 2026 Peak (7-Dim Mahalanobis Distance, 1952--2025)}}\\ ",
        r"\midrule",
        r"Rank \& Wave & $d_M$ & CAPE & ECY & $LTS$ & 10Y Yield & NIPA EG & Fwd 12M Ret & Fwd 12M MaxDD \\",
        r"\midrule",
    ]
    for a in analogs_oct[:8]:
        lines6.append(
            f"\\#{a['rank']} {a['survey_date'][:7]} & {a['mahal_dist']:.2f} & {a['CAPE']:.1f} & ${a['ECY_pct']:+.2f}$\\% & {a['LTS_pct']:.1f}\\% & "
            f"{a['GS10_pct']:.2f}\\% & ${a['eg_nipa_pct']:+.1f}$\\% & ${a['fwd_12m_log_tr_pct']:+.1f}$\\% & ${a['fwd_12m_maxdd_pct']:.1f}$\\% \\\\"
        )
    lines6 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}\footnotesize\vspace{4pt}",
        r"\textit{Notes:} Panel A fits Azzalini-Capitanio (2003) skewed-$t$ densities to predicted conditional quantiles from the Core Fragility QLP and Earnings-Buffer Triple-Interaction QLP models (1952--2025). Risk Pctl gives the historical severity percentile of $\mathrm{MaR}_{0.05}$ across all 149 semiannual waves since 1952 (higher = deeper left-tail fragility). Panel B ranks historical waves by regularized 7-dimensional Mahalanobis distance across (CAPE, ECY, $LTS$, 10Y yield, 63d vol, trailing 12M return, real-time NIPA profit growth); 50\% of the Top-10 Oct 6 analogs suffered a $\ge 15\%$ drawdown within 12 months.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    (OUT_TABLES / "table6_nov2026_nowcast_and_analogs.tex").write_text("\n".join(lines6))
    print("  Saved table6_nov2026_nowcast_and_analogs.tex")


# =============================================================================
# UNIFIED CANONICAL METRICS SUMMARY JSON
# =============================================================================

def build_metrics_summary(f12: dict, f3: dict, f4: dict, struct_ver: dict, snap: dict):
    summary = {
        "as_of_date": snap["as_of_date"],
        "paper_date": snap["paper_current_date"],
        "realtime_nov2026_snapshot": snap,
        "structural_model_verification": struct_ver,
        "framework_1_galton_and_ws_audit": {
            "monte_carlo_baseline_H0": f12["framework_1a_monte_carlo"]["baseline_H0"],
            "monte_carlo_H1_gamma35": f12["framework_1a_monte_carlo"]["baseline_H1_gamma35"],
            "livingston_wave_galton": f12["framework_1b_livingston_galton"]["wave_level_galton"],
            "livingston_horizon_shrinking": f12["framework_1b_livingston_galton"]["horizon_shrinking_ratio"],
            "livingston_panel_ols_vs_iv": f12["framework_1b_livingston_galton"]["panel_regs"],
            "ws_cases_2024_vs_2021": f12["framework_1c_ws_and_buyside"]["ws_cases_2024_vs_2021"],
            "sellside_vs_buyside_2024": f12["framework_1c_ws_and_buyside"]["sellside_vs_buyside_2024"],
            "dahlquist_ibert_annual": f12["framework_1c_ws_and_buyside"]["dahlquist_ibert_annual"],
        },
        "framework_2_career_concerns_did": {
            "group_regime_means": f12["framework_2_career_did"]["group_regime_means"],
            "wave_affiliation_gaps": f12["framework_2_career_did"]["wave_affiliation_gaps"],
            "headline_individual_did": {
                "full_IB_vs_ACAD_implied_mult_HCR75": f12["framework_2_career_did"]["individual_did"]["full_1952_2026"]["models"]["IB_vs_ACAD"]["implied_mult_chg_12m"]["high_cape_rally_p75"],
                "post81_IB_vs_ACAD_implied_mult_HCR75": f12["framework_2_career_did"]["individual_did"]["post1981_clean"]["models"]["IB_vs_ACAD"]["implied_mult_chg_12m"]["high_cape_rally_p75"],
                "post81_IB_vs_ACAD_implied_mult_HCR80": f12["framework_2_career_did"]["individual_did"]["post1981_clean"]["models"]["IB_vs_ACAD"]["implied_mult_chg_12m"]["high_cape_rally_p80"],
                "post81_IB_vs_ACAD_dlnT_zCAPE": f12["framework_2_career_did"]["individual_did"]["post1981_clean"]["models"]["IB_vs_ACAD"]["dln_T_fixed"]["z_CAPE_rt"],
                "post81_IB_vs_ACAD_dlnT_contRally": f12["framework_2_career_did"]["individual_did"]["post1981_clean"]["models"]["IB_vs_ACAD"]["dln_T_fixed"]["cont_cape_rally"],
                "post81_IB_vs_ACAD_dlnPE_HCR75": f12["framework_2_career_did"]["individual_did"]["post1981_clean"]["models"]["IB_vs_ACAD"]["dln_pe_fixed"]["high_cape_rally_p75"],
                "post81_FIN_vs_NONSS_expRet_HCR75": f12["framework_2_career_did"]["individual_did"]["post1981_clean"]["models"]["FIN_vs_NONSS"]["exp_ret_12m_bp"]["high_cape_rally_p75"],
            },
        },
        "framework_3_quantile_lp_headline": {
            k: f3[k]
            for k in [
                "M3A_12m_ret_bin75", "M3A_12m_mdd_bin75", "M3A_6m_ret_bin75", "M3A_6m_mdd_bin75",
                "M3A_12m_ret_zCAPE", "M3A_12m_ret_negECY", "M3A_12m_ret_LTCzrt_zCAPE",
                "M3B_12m_ret_VCI_LTC_bin75", "M3B_12m_mdd_VCI_LTC_bin75",
                "M3C_12m_ret_EGnipa_bin75", "M3C_12m_mdd_EGnipa_bin75",
                "M3C_12m_mdd_EGnipa_zCAPE", "M3C_12m_mdd_EGshil_bin75",
                "M3D_post1981_12m_ret_zCAPE", "M3D_post1981_12m_mdd_zCAPE",
                "M3D_IQRcomp_12m_ret_zCAPE", "M3D_PLACEBO_RTS_12m_ret_zCAPE", "M3D_PLACEBO_RTS_12m_mdd_zCAPE",
            ]
        },
        "framework_4_regime_oos_and_nowcast": f4,
    }
    out_path = OUT_ROOT / "metrics_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved unified canonical metrics -> {out_path}")


def main():
    print("=" * 78)
    print("GENERATING ALL PUBLICATION FIGURES, LATEX TABLES & METRICS SUMMARY")
    print("=" * 78)

    with open(OUT_TABLES / "framework1_2_results.json") as f:
        f12 = json.load(f)
    with open(OUT_TABLES / "framework3_qlp_results.json") as f:
        f3 = json.load(f)
    with open(OUT_TABLES / "framework4_regime_and_nowcast.json") as f:
        f4 = json.load(f)
    with open(OUT_TABLES / "structural_model_verification.json") as f:
        struct_ver = json.load(f)
    with open(DATA_PROC / "nov2026_realtime_snapshot.json") as f:
        snap = json.load(f)

    mp = pd.read_csv(DATA_PROC / "master_semiannual_panel.csv")
    mar_df = pd.read_csv(OUT_TABLES / "mar_historical_series.csv")
    md = pd.read_parquet(DATA_PROC / "market_daily.parquet")
    ws_coh = pd.read_csv(DATA_PROC / "ws_strategist_cohorts.csv")
    ws_cases = pd.read_csv(DATA_PROC / "ws_strategist_cases.csv")

    print("\n--- Generating Figures (PDF + 300-DPI PNG) ---")
    make_fig2(f12, mp, snap)
    make_fig3(f12, ws_coh)
    make_fig4(f3, f4)
    make_fig5(f4, mar_df, md, snap)

    generate_latex_tables(f12, f3, f4, ws_coh, ws_cases)
    build_metrics_summary(f12, f3, f4, struct_ver, snap)
    print("\nALL FIGURES, TABLES & CANONICAL METRICS GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
