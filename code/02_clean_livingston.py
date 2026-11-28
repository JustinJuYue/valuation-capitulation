#!/usr/bin/env python3
"""
02_clean_livingston.py
======================
Cleans, splices, audits, and structures the Philadelphia Fed Livingston Survey
individual microdata (1952:H1 - 2026:H1, 149 semiannual waves).

Inputs (data/raw/livingston/):
  - individualdata.xlsx (sheets: SPIF, CPAT, RGDPX, GDPX, CPI, TBOND, TBILL)
  - SPI_Raw.xls (discontinued pre-1990:H2 stock price index microdata, 1952:H1-1990:H1)
  - Dispersion3.xlsx (for independent official PhilFed verification)

Outputs (data/processed/):
  - livingston_individual_sp500.parquet
  - livingston_individual_sp500.csv
  - livingston_wave_panel.csv

Strict Governance:
  - Zero fabrication, zero silent imputation.
  - Pre-1990:H2 SPI_Raw.xls (-999 sentinel -> NaN) spliced cleanly with post-1990:H1 SPIF.
  - 8 historical waves missing SPIF_BP in individualdata.xlsx are populated ONLY from
    the official Philadelphia Fed PDF table (livingston-stock-price-forecasts.pdf) and
    tagged explicitly via `bp_source`.
  - Gross keypunch errors (>1.8x or <0.5x same-wave median: exactly 2 observations in 74 yrs)
    are preserved in raw columns, flagged (`keypunch_outlier_flag`), and nulled in cleaned columns.
  - Index/definition breaks (1957:H1 base-year rebase, 1990:H1 S&P Industrials->S&P 500 switch,
    2006:H1 CPAT IVA/CCAdj switch) are explicitly flagged and excluded from cross-wave level
    revisions.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

ROOT = Path(__file__).resolve().parent.parent
RAW_LIV = ROOT / "data" / "raw" / "livingston"
PROC_DIR = ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

# Official Philadelphia Fed category codes (livingston-documentation.pdf, p. 9)
INDUSTRY_MAP = {
    "A": "Academic Institution",
    "B": "Commercial Banking",
    "C": "Consulting",
    "F": "Federal Reserve",
    "G": "Government",
    "T": "Industry Trade Group",
    "R": "Insurance Company",
    "I": "Investment Banking",
    "L": "Labor",
    "S": "Nonfinancial Business",
    "U": "Other / Unknown",
    "O": "Other (Legacy)",
    "M": "Legacy Code M",
    "_": "Missing / Unknown",
}

# Exact Livingston questionnaire base values from official Philadelphia Fed PDF
# "Documentation for the Discontinued Stock Price Forecasts in the Livingston Survey" (Dec 21, 2004)
# Used ONLY for the 8 waves where individualdata.xlsx SPIF_BP is blank.
PDF_BASE_VALUES = {
    "1966-06-01": 92.0,
    "1983-06-01": 183.0,
    "1983-12-01": 186.0,
    "1984-06-01": 178.0,
    "1984-12-01": 183.0,
    "1985-06-01": 211.0,
    "1985-12-01": 221.0,
    "1987-12-01": 274.0,
}

# Cross-wave definition/rebasing break dates where level revisions t-1 -> t are invalid:
# 1957-06-01: 1935-39=100 rebased to 1941-43=10 (394.2 -> 50.17)
# 1990-06-01: S&P 425/400 Industrials switched to S&P 500 Composite
SP_LEVEL_BREAK_DATES = {pd.Timestamp("1957-06-01"), pd.Timestamp("1990-06-01")}
# 2006-06-01: CPAT switched from without IVA/CCAdj to with IVA and CCAdj
CPAT_LEVEL_BREAK_DATES = {pd.Timestamp("2006-06-01")}


def load_individual_sheet(sheet_name: str, cols_suffix: list[str]) -> pd.DataFrame:
    df = pd.read_excel(RAW_LIV / "individualdata.xlsx", sheet_name=sheet_name)
    df["Date"] = pd.to_datetime(df["Date"])
    df["ID"] = pd.to_numeric(df["ID"], errors="coerce")
    df = df.dropna(subset=["Date", "ID"]).copy()
    df["ID"] = df["ID"].astype(int)
    keep = ["Date", "ID", "Category"] + [
        f"{sheet_name}_{s}" for s in cols_suffix if f"{sheet_name}_{s}" in df.columns
    ]
    df = df[keep].copy()
    for c in keep[3:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def build_individual_panel() -> pd.DataFrame:
    print("Loading Livingston individual sheets...")
    spif = load_individual_sheet("SPIF", ["BP", "ZM", "6M", "12M", "BY", "ZY", "1Y", "2Y"])
    cpat = load_individual_sheet("CPAT", ["BP", "ZM", "6M", "12M"])
    rgdp = load_individual_sheet("RGDPX", ["BP", "ZM", "6M", "12M"])
    ngdp = load_individual_sheet("GDPX", ["BP", "ZM", "6M", "12M"])
    cpi = load_individual_sheet("CPI", ["BP", "ZM", "6M", "12M"])
    tbond = load_individual_sheet("TBOND", ["BP", "ZM", "6M", "12M"])
    tbill = load_individual_sheet("TBILL", ["BP", "ZM", "6M", "12M"])

    # Base-period table from SPIF sheet (covers 1946-2026, with 8 gaps pre-1990)
    bp_by_date = spif.groupby("Date")["SPIF_BP"].first().to_dict()
    bp_source_map = {}
    for dt in pd.date_range("1952-06-01", "2026-06-01", freq="6MS"):
        val = bp_by_date.get(dt, np.nan)
        dt_str = dt.strftime("%Y-%m-%d")
        if pd.notna(val):
            bp_source_map[dt] = (float(val), "individualdata_SPIF_BP")
        elif dt_str in PDF_BASE_VALUES:
            bp_source_map[dt] = (PDF_BASE_VALUES[dt_str], "philfed_pdf_2004_table")
        else:
            bp_source_map[dt] = (np.nan, "missing")

    # 1. Pre-1990:H2 microdata from SPI_Raw.xls (1952-06-01 to 1990-06-01, 77 waves)
    spi_raw = pd.read_excel(RAW_LIV / "SPI_Raw.xls")
    spi_raw["Date"] = pd.to_datetime(spi_raw["sasdate"])
    spi_raw["ID"] = pd.to_numeric(spi_raw["econ"], errors="coerce").astype(int)
    spi_raw["Category"] = spi_raw["cat"].astype(str).str.strip()
    spi_raw["sp_6m_raw"] = pd.to_numeric(spi_raw["spi6"], errors="coerce").replace(-999.0, np.nan)
    spi_raw["sp_12m_raw"] = pd.to_numeric(spi_raw["spi12"], errors="coerce").replace(-999.0, np.nan)
    spi_raw["sp_0m_raw"] = np.nan

    def classify_pre90_index(dt: pd.Timestamp) -> str:
        if dt <= pd.Timestamp("1956-12-01"):
            return "SPI_365_420_IND_1935_39"
        elif dt <= pd.Timestamp("1989-12-01"):
            return "SPI_425_IND_1941_43"
        else:
            return "SPI_SP500_1990H1"

    spi_pre = pd.DataFrame({
        "survey_date": spi_raw["Date"],
        "forecaster_id": spi_raw["ID"],
        "industry_code": spi_raw["Category"],
        "source_series": spi_raw["Date"].map(classify_pre90_index),
        "sp_0m_raw": spi_raw["sp_0m_raw"],
        "sp_6m_raw": spi_raw["sp_6m_raw"],
        "sp_12m_raw": spi_raw["sp_12m_raw"],
    })

    # 2. Post-1990:H1 microdata from individualdata.xlsx SPIF (1990-12-01 to 2026-06-01, 72 waves)
    spif_post = spif[spif["Date"] >= pd.Timestamp("1990-12-01")].copy()
    spi_post = pd.DataFrame({
        "survey_date": spif_post["Date"],
        "forecaster_id": spif_post["ID"],
        "industry_code": spif_post["Category"].astype(str).str.strip(),
        "source_series": "SPIF_SP500",
        "sp_0m_raw": spif_post["SPIF_ZM"],
        "sp_6m_raw": spif_post["SPIF_6M"],
        "sp_12m_raw": spif_post["SPIF_12M"],
    })

    panel = pd.concat([spi_pre, spi_post], ignore_index=True)
    panel = panel.sort_values(["survey_date", "forecaster_id"]).reset_index(drop=True)

    # Check for duplicate (survey_date, forecaster_id)
    n_dups = panel.duplicated(subset=["survey_date", "forecaster_id"]).sum()
    if n_dups > 0:
        print(f"  [WARN] Found {n_dups} duplicate (survey_date, forecaster_id) rows; keeping last.")
        panel = panel.drop_duplicates(subset=["survey_date", "forecaster_id"], keep="last").reset_index(drop=True)

    panel["year"] = panel["survey_date"].dt.year
    panel["half"] = np.where(panel["survey_date"].dt.month == 6, 1, 2)
    panel["wave_id"] = panel["year"] * 2 + (panel["half"] - 1)  # strictly consecutive integer wave counter

    # Attach official base period value and source tag
    panel["sp_bp"] = panel["survey_date"].map(lambda d: bp_source_map.get(d, (np.nan, "missing"))[0])
    panel["bp_source"] = panel["survey_date"].map(lambda d: bp_source_map.get(d, (np.nan, "missing"))[1])

    # Industry labels & affiliation indicators
    panel["industry_label"] = panel["industry_code"].map(INDUSTRY_MAP).fillna("Other / Unknown")
    panel["is_sellside_ib"] = (panel["industry_code"] == "I").astype(int)
    panel["is_financial_ib_cb"] = panel["industry_code"].isin(["I", "B"]).astype(int)
    panel["is_academic"] = (panel["industry_code"] == "A").astype(int)
    panel["is_non_sellside"] = (panel["industry_code"] != "I").astype(int)

    # Transparent keypunch outlier detection (>1.8x or <0.5x same-wave median, or <= 0)
    panel["sp_0m"] = panel["sp_0m_raw"].where(panel["sp_0m_raw"] > 0, np.nan)
    panel["sp_6m"] = panel["sp_6m_raw"].where(panel["sp_6m_raw"] > 0, np.nan)
    panel["sp_12m"] = panel["sp_12m_raw"].where(panel["sp_12m_raw"] > 0, np.nan)
    panel["keypunch_outlier_flag"] = 0

    for col in ["sp_0m", "sp_6m", "sp_12m"]:
        med = panel.groupby("survey_date")[col].transform("median")
        ratio = panel[col] / med
        bad = panel[col].notna() & ((ratio > 1.8) | (ratio < 0.5))
        if bad.any():
            for _, row in panel[bad].iterrows():
                print(
                    f"  [AUDIT OUTLIER FLAGGED] {row['survey_date'].date()} ID={row['forecaster_id']} "
                    f"cat={row['industry_code']} {col}_raw={row[col+'_raw']} vs wave_med={med.loc[row.name]:.2f} "
                    f"(ratio={ratio.loc[row.name]:.2f}x) -> set cleaned {col}=NaN"
                )
            panel.loc[bad, "keypunch_outlier_flag"] = 1
            panel.loc[bad, col] = np.nan

    # Merge matched same-forecaster, same-wave macro & profit forecasts
    macro_specs = [
        (cpat, "CPAT", "cpat"),
        (rgdp, "RGDPX", "rgdp"),
        (ngdp, "GDPX", "ngdp"),
        (cpi, "CPI", "cpi"),
        (tbond, "TBOND", "tbond"),
        (tbill, "TBILL", "tbill"),
    ]
    for mdf, raw_prefix, clean_prefix in macro_specs:
        sub = mdf.drop(columns=["Category"]).rename(columns={"Date": "survey_date", "ID": "forecaster_id"})
        rename_map = {
            f"{raw_prefix}_BP": f"{clean_prefix}_bp",
            f"{raw_prefix}_ZM": f"{clean_prefix}_0m",
            f"{raw_prefix}_6M": f"{clean_prefix}_6m",
            f"{raw_prefix}_12M": f"{clean_prefix}_12m",
        }
        sub = sub.rename(columns=rename_map)
        sub = sub.drop_duplicates(subset=["survey_date", "forecaster_id"], keep="last")
        panel = panel.merge(sub, on=["survey_date", "forecaster_id"], how="left")

    # Clean non-positive levels for log-differenced series (CPAT can theoretically be <=0? check & guard)
    for col in ["cpat_bp", "cpat_0m", "cpat_6m", "cpat_12m", "rgdp_bp", "rgdp_12m", "ngdp_bp", "ngdp_12m", "cpi_bp", "cpi_12m"]:
        if col in panel.columns:
            panel[col] = panel[col].where(panel[col] > 0, np.nan)

    # Individual implied expected log returns & macro/profit growth forecasts
    panel["exp_ret_6m_bp"] = np.log(panel["sp_6m"] / panel["sp_bp"])
    panel["exp_ret_12m_bp"] = np.log(panel["sp_12m"] / panel["sp_bp"])
    panel["exp_ret_6m_zm"] = np.log(panel["sp_6m"] / panel["sp_0m"])
    panel["exp_ret_12m_zm"] = np.log(panel["sp_12m"] / panel["sp_0m"])
    panel["exp_ret_6m_to_12m"] = np.log(panel["sp_12m"] / panel["sp_6m"])

    panel["prof_growth_6m"] = np.log(panel["cpat_6m"] / panel["cpat_bp"])
    panel["prof_growth_12m"] = np.log(panel["cpat_12m"] / panel["cpat_bp"])
    panel["prof_growth_6m_zm"] = np.log(panel["cpat_6m"] / panel["cpat_0m"])
    panel["prof_growth_12m_zm"] = np.log(panel["cpat_12m"] / panel["cpat_0m"])
    panel["prof_growth_6m_to_12m"] = np.log(panel["cpat_12m"] / panel["cpat_6m"])

    panel["rgdp_growth_12m"] = np.log(panel["rgdp_12m"] / panel["rgdp_bp"])
    panel["ngdp_growth_12m"] = np.log(panel["ngdp_12m"] / panel["ngdp_bp"])
    panel["cpi_infl_12m"] = np.log(panel["cpi_12m"] / panel["cpi_bp"])
    panel["tbond_chg_12m"] = panel["tbond_12m"] - panel["tbond_bp"]
    panel["tbill_chg_12m"] = panel["tbill_12m"] - panel["tbill_bp"]

    # Implied valuation-multiple change proxy per forecaster:
    # ln(T_{i,t} / S_t) - ln(CPAT_{i,t} / CPAT_base)
    panel["implied_mult_chg_12m"] = panel["exp_ret_12m_bp"] - panel["prof_growth_12m"]
    panel["implied_mult_chg_6m"] = panel["exp_ret_6m_bp"] - panel["prof_growth_6m"]
    panel["implied_mult_chg_6m_to_12m"] = panel["exp_ret_6m_to_12m"] - panel["prof_growth_6m_to_12m"]
    panel["implied_mult_chg_12m_zm"] = panel["exp_ret_12m_zm"] - panel["prof_growth_12m_zm"]

    # Within-wave demeaned log targets (for Galtonian EB & IV persistence tracking)
    panel["ln_sp_6m"] = np.log(panel["sp_6m"])
    panel["ln_sp_12m"] = np.log(panel["sp_12m"])
    panel["y_6m"] = panel["ln_sp_6m"] - panel.groupby("survey_date")["ln_sp_6m"].transform("mean")
    panel["y_12m"] = panel["ln_sp_12m"] - panel.groupby("survey_date")["ln_sp_12m"].transform("mean")
    panel["y_mult_12m"] = (
        panel["implied_mult_chg_12m"]
        - panel.groupby("survey_date")["implied_mult_chg_12m"].transform("mean")
    )

    # Wave-to-wave matched forecaster revisions (strictly consecutive waves: wave_id(t) - wave_id(t-1) == 1)
    panel = panel.sort_values(["forecaster_id", "wave_id"]).reset_index(drop=True)
    grp = panel.groupby("forecaster_id")

    prev_wave = grp["wave_id"].shift(1)
    prev2_wave = grp["wave_id"].shift(2)
    is_consec = (panel["wave_id"] - prev_wave) == 1
    is_consec2 = (panel["wave_id"] - prev2_wave) == 2

    panel["sp_level_break"] = panel["survey_date"].isin(SP_LEVEL_BREAK_DATES).astype(int)
    panel["cpat_level_break"] = panel["survey_date"].isin(CPAT_LEVEL_BREAK_DATES).astype(int)

    lag_sp_12m = grp["sp_12m"].shift(1).where(is_consec)
    lag_sp_6m = grp["sp_6m"].shift(1).where(is_consec)
    lag_cpat_12m = grp["cpat_12m"].shift(1).where(is_consec)
    lag_exp_ret_12m = grp["exp_ret_12m_bp"].shift(1).where(is_consec)
    lag_y_12m = grp["y_12m"].shift(1).where(is_consec)
    lag2_y_12m = grp["y_12m"].shift(2).where(is_consec2)
    lag_y_mult_12m = grp["y_mult_12m"].shift(1).where(is_consec)
    lag2_y_mult_12m = grp["y_mult_12m"].shift(2).where(is_consec2)

    panel["lag_sp_12m"] = lag_sp_12m
    panel["lag_y_12m"] = lag_y_12m
    panel["lag2_y_12m"] = lag2_y_12m
    panel["lag_y_mult_12m"] = lag_y_mult_12m
    panel["lag2_y_mult_12m"] = lag2_y_mult_12m

    # PRIMARY: Fixed-target-date revision: ln(T_6M(t) / T_12M(t-1)) — exact same terminal calendar date!
    valid_sp_rev = is_consec & (panel["sp_level_break"] == 0)
    valid_cpat_rev = is_consec & (panel["cpat_level_break"] == 0)

    panel["dln_T_fixed"] = np.where(valid_sp_rev, np.log(panel["sp_6m"] / lag_sp_12m), np.nan)
    panel["dln_T_12m"] = np.where(valid_sp_rev, np.log(panel["sp_12m"] / lag_sp_12m), np.nan)
    panel["d_exp_ret_12m"] = np.where(is_consec, panel["exp_ret_12m_bp"] - lag_exp_ret_12m, np.nan)

    panel["dln_cpat_fixed"] = np.where(valid_cpat_rev, np.log(panel["cpat_6m"] / lag_cpat_12m), np.nan)
    panel["dln_cpat_12m"] = np.where(valid_cpat_rev, np.log(panel["cpat_12m"] / lag_cpat_12m), np.nan)

    # Exact logarithmic implied P/E revision for matched forecasters:
    # dln(P/E)_fixed = dln(T_fixed) - dln(CPAT_fixed)
    panel["dln_pe_fixed"] = panel["dln_T_fixed"] - panel["dln_cpat_fixed"]
    panel["dln_pe_12m"] = panel["dln_T_12m"] - panel["dln_cpat_12m"]

    panel = panel.sort_values(["survey_date", "forecaster_id"]).reset_index(drop=True)
    return panel


def _cs_moments(x: pd.Series, prefix: str) -> dict:
    v = x.dropna().values
    n = len(v)
    out = {f"N_{prefix}": n}
    if n == 0:
        for k in ["med", "mean", "p10", "p25", "p75", "p90", "IQR_over_Med", "LTS", "RTS", "SD_ln", "skew_ln", "D3_logIQR"]:
            out[f"{k}_{prefix}"] = np.nan
        return out
    p10, p25, p50, p75, p90 = np.percentile(v, [10, 25, 50, 75, 90])
    lnv = np.log(v)
    out[f"med_{prefix}"] = p50
    out[f"mean_{prefix}"] = np.mean(v)
    out[f"p10_{prefix}"] = p10
    out[f"p25_{prefix}"] = p25
    out[f"p75_{prefix}"] = p75
    out[f"p90_{prefix}"] = p90
    if n >= 4 and p50 > 0:
        out[f"IQR_over_Med_{prefix}"] = (p75 - p25) / p50
        out[f"LTS_{prefix}"] = (p50 - p10) / p50
        out[f"RTS_{prefix}"] = (p90 - p50) / p50
        out[f"SD_ln_{prefix}"] = np.std(lnv, ddof=1)
        out[f"skew_ln_{prefix}"] = float(stats.skew(lnv, bias=False)) if n >= 5 else np.nan
        out[f"D3_logIQR_{prefix}"] = (np.log(p75) - np.log(p25)) * 100.0
    else:
        for k in ["IQR_over_Med", "LTS", "RTS", "SD_ln", "skew_ln", "D3_logIQR"]:
            out[f"{k}_{prefix}"] = np.nan
    return out


def _quartile_spread(df: pd.DataFrame, sort_col: str, val_col: str, min_n: int = 8) -> float:
    sub = df[[sort_col, val_col]].dropna()
    n = len(sub)
    if n < min_n:
        return np.nan
    q25 = sub[sort_col].quantile(0.25)
    q75 = sub[sort_col].quantile(0.75)
    q1 = sub.loc[sub[sort_col] <= q25, val_col]
    q4 = sub.loc[sub[sort_col] >= q75, val_col]
    if len(q1) == 0 or len(q4) == 0:
        return np.nan
    return float(q1.mean() - q4.mean())


def build_wave_panel(panel: pd.DataFrame) -> pd.DataFrame:
    print("Building Livingston wave-level cross-sectional & revision panel...")

    # Pre-compute full-sample pooled persistence rho_hat for:
    # (a) Fixed-target-date relative stance: y_6m(t) on lag_y_12m(t-1)
    # (b) Implied P/E stance: y_mult_12m(t) on lag_y_mult_12m(t-1)
    valid_rho_all = panel[(panel["sp_level_break"] == 0)][["survey_date", "y_6m", "lag_y_12m"]].dropna()
    rho_pool_full = float(
        np.cov(valid_rho_all["y_6m"], valid_rho_all["lag_y_12m"], ddof=1)[0, 1]
        / np.var(valid_rho_all["lag_y_12m"], ddof=1)
    )
    print(f"  Full-sample pooled persistence rho_hat (y_6m on lag_y_12m, N={len(valid_rho_all)}): {rho_pool_full:.4f}")

    valid_rho_12m_all = panel[(panel["sp_level_break"] == 0)][["survey_date", "y_12m", "lag_y_12m"]].dropna()
    rho_12m_pool_full = float(
        np.cov(valid_rho_12m_all["y_12m"], valid_rho_12m_all["lag_y_12m"], ddof=1)[0, 1]
        / np.var(valid_rho_12m_all["lag_y_12m"], ddof=1)
    )
    print(f"  Full-sample pooled constant-horizon persistence rho_12m_hat (y_12m on lag_y_12m, N={len(valid_rho_12m_all)}): {rho_12m_pool_full:.4f}")

    valid_rho_pe_all = panel[
        (panel["sp_level_break"] == 0) & (panel["cpat_level_break"] == 0)
    ][["survey_date", "y_mult_12m", "lag_y_mult_12m"]].dropna()
    rho_pe_pool_full = float(
        np.cov(valid_rho_pe_all["y_mult_12m"], valid_rho_pe_all["lag_y_mult_12m"], ddof=1)[0, 1]
        / np.var(valid_rho_pe_all["lag_y_mult_12m"], ddof=1)
    )
    print(f"  Full-sample pooled P/E persistence rho_pe_hat (N={len(valid_rho_pe_all)}): {rho_pe_pool_full:.4f}")

    # Also compute cross-wave persistence of implied P/E revision on lag_y_12m (for VCI EB adjustment):
    # Under H0 (no true capitulation), E[dln_pe_fixed | lag_y_12m] = beta_pe_galton * lag_y_12m
    valid_pe_on_y = panel[
        (panel["sp_level_break"] == 0) & (panel["cpat_level_break"] == 0)
    ][["survey_date", "dln_pe_fixed", "lag_y_12m"]].dropna()

    rows = []
    dates = sorted(panel["survey_date"].unique())

    for dt in dates:
        w = panel[panel["survey_date"] == dt].copy()
        rec = {
            "survey_date": dt,
            "year": int(dt.year),
            "half": 1 if dt.month == 6 else 2,
            "source_series": w["source_series"].iloc[0],
            "sp_bp": w["sp_bp"].iloc[0],
            "bp_source": w["bp_source"].iloc[0],
            "sp_level_break": int(w["sp_level_break"].iloc[0]),
            "cpat_level_break": int(w["cpat_level_break"].iloc[0]),
            "N_total_respondents": int(len(w)),
        }

        # 1. Cross-sectional target moments (12M and 6M)
        rec.update(_cs_moments(w["sp_12m"], "12m"))
        rec.update(_cs_moments(w["sp_6m"], "6m"))
        # Alias standard names to 12M primary horizon (and keep explicit _12m / _6m)
        rec["N_forecasters"] = rec["N_12m"]
        rec["IQR_over_Med"] = rec["IQR_over_Med_12m"]
        rec["Dispersion3"] = rec["IQR_over_Med_12m"]  # (P75-P25)/P50
        rec["LTS"] = rec["LTS_12m"]
        rec["RTS"] = rec["RTS_12m"]
        rec["SD_lnT"] = rec["SD_ln_12m"]
        rec["skew_lnT"] = rec["skew_ln_12m"]

        # Expected returns & macro/profit consensus
        rec["med_exp_ret_6m"] = w["exp_ret_6m_bp"].median()
        rec["mean_exp_ret_6m"] = w["exp_ret_6m_bp"].mean()
        rec["med_exp_ret_12m"] = w["exp_ret_12m_bp"].median()
        rec["mean_exp_ret_12m"] = w["exp_ret_12m_bp"].mean()
        rec["med_exp_ret_6m_to_12m"] = w["exp_ret_6m_to_12m"].median()

        rec["N_cpat_12m"] = int(w["cpat_12m"].notna().sum())
        rec["N_matched_sp_cpat_12m"] = int((w["sp_12m"].notna() & w["cpat_12m"].notna()).sum())
        rec["med_prof_growth_12m"] = w["prof_growth_12m"].median()
        rec["mean_prof_growth_12m"] = w["prof_growth_12m"].mean()
        rec["med_implied_mult_chg_12m"] = w["implied_mult_chg_12m"].median()
        rec["mean_implied_mult_chg_12m"] = w["implied_mult_chg_12m"].mean()
        rec["SD_implied_mult_chg_12m"] = (
            float(w["implied_mult_chg_12m"].std(ddof=1)) if w["implied_mult_chg_12m"].notna().sum() >= 4 else np.nan
        )
        rec["med_rgdp_growth_12m"] = w["rgdp_growth_12m"].median()
        rec["med_cpi_infl_12m"] = w["cpi_infl_12m"].median()
        rec["med_tbond_12m"] = w["tbond_12m"].median()

        # 2. Wave-to-wave matched forecaster revisions (Fixed-target-date: 6M(t) vs 12M(t-1))
        m_sp = w[["y_6m", "lag_y_12m", "lag2_y_12m", "dln_T_fixed", "dln_T_12m"]].dropna(
            subset=["dln_T_fixed", "lag_y_12m"]
        )
        rec["N_matched_rev"] = int(len(m_sp))
        rec["mean_dlnT_fixed"] = float(m_sp["dln_T_fixed"].mean()) if len(m_sp) else np.nan
        rec["med_dlnT_fixed"] = float(m_sp["dln_T_fixed"].median()) if len(m_sp) else np.nan
        rec["mean_dlnT_12m"] = float(w["dln_T_12m"].mean()) if w["dln_T_12m"].notna().any() else np.nan
        rec["mean_d_exp_ret_12m"] = float(w["d_exp_ret_12m"].mean()) if w["d_exp_ret_12m"].notna().any() else np.nan

        # Wave-specific persistence rho_hat
        if len(m_sp) >= 6 and m_sp["lag_y_12m"].var(ddof=1) > 1e-12:
            rec["rho_hat_wave"] = float(
                np.cov(m_sp["y_6m"], m_sp["lag_y_12m"], ddof=1)[0, 1] / m_sp["lag_y_12m"].var(ddof=1)
            )
        else:
            rec["rho_hat_wave"] = np.nan

        # Expanding-window real-time pooled persistence rho_hat_rt (ZERO look-ahead!)
        hist_rho = valid_rho_all[valid_rho_all["survey_date"] <= dt]
        if len(hist_rho) >= 30 and hist_rho["lag_y_12m"].var(ddof=1) > 1e-12:
            rho_rt = float(
                np.cov(hist_rho["y_6m"], hist_rho["lag_y_12m"], ddof=1)[0, 1]
                / hist_rho["lag_y_12m"].var(ddof=1)
            )
        else:
            rho_rt = np.nan
        rec["rho_hat_rt"] = rho_rt
        rec["rho_hat_full"] = rho_pool_full

        # Galtonian Bear Capitulation metrics:
        # Naive Q1 - Q4 log revision
        rec["BC_ln_naive"] = _quartile_spread(m_sp, "lag_y_12m", "dln_T_fixed", min_n=8)
        # Empirical Bayes shrunk convergence: dln_T_EB = dln_T + (1 - rho_hat) * lag_y_12m
        if pd.notna(rho_rt) and len(m_sp) >= 8:
            m_sp_eb = m_sp.copy()
            m_sp_eb["dln_T_eb_rt"] = m_sp_eb["dln_T_fixed"] + (1.0 - rho_rt) * m_sp_eb["lag_y_12m"]
            rec["BC_EB_rt"] = _quartile_spread(m_sp_eb, "lag_y_12m", "dln_T_eb_rt", min_n=8)
        else:
            rec["BC_EB_rt"] = np.nan

        if len(m_sp) >= 8:
            m_sp_eb_f = m_sp.copy()
            m_sp_eb_f["dln_T_eb_full"] = m_sp_eb_f["dln_T_fixed"] + (1.0 - rho_pool_full) * m_sp_eb_f["lag_y_12m"]
            rec["BC_EB"] = _quartile_spread(m_sp_eb_f, "lag_y_12m", "dln_T_eb_full", min_n=8)
        else:
            rec["BC_EB"] = np.nan

        # Lagged-rank IV (t-2): sort on lag2_y_12m
        m_iv = m_sp.dropna(subset=["lag2_y_12m", "dln_T_fixed"])
        rec["N_matched_iv"] = int(len(m_iv))
        rec["BC_IV"] = _quartile_spread(m_iv, "lag2_y_12m", "dln_T_fixed", min_n=8)

        # Constant-horizon 12M-to-12M revision metrics (zero horizon-compression variance shift!)
        m_sp12 = w[["y_12m", "lag_y_12m", "lag2_y_12m", "dln_T_12m"]].dropna(
            subset=["dln_T_12m", "lag_y_12m"]
        )
        rec["N_matched_rev_12m"] = int(len(m_sp12))
        if len(m_sp12) >= 6 and m_sp12["lag_y_12m"].var(ddof=1) > 1e-12:
            rec["rho_hat_12m_wave"] = float(
                np.cov(m_sp12["y_12m"], m_sp12["lag_y_12m"], ddof=1)[0, 1] / m_sp12["lag_y_12m"].var(ddof=1)
            )
        else:
            rec["rho_hat_12m_wave"] = np.nan
        hist_rho12 = valid_rho_12m_all[valid_rho_12m_all["survey_date"] <= dt]
        rho12_rt = (
            float(
                np.cov(hist_rho12["y_12m"], hist_rho12["lag_y_12m"], ddof=1)[0, 1]
                / hist_rho12["lag_y_12m"].var(ddof=1)
            )
            if len(hist_rho12) >= 30 and hist_rho12["lag_y_12m"].var(ddof=1) > 1e-12
            else np.nan
        )
        rec["rho_hat_12m_rt"] = rho12_rt
        rec["BC_ln_naive_12m"] = _quartile_spread(m_sp12, "lag_y_12m", "dln_T_12m", min_n=8)
        if len(m_sp12) >= 8:
            tmp12 = m_sp12.copy()
            tmp12["eb12"] = tmp12["dln_T_12m"] + (1.0 - rho_12m_pool_full) * tmp12["lag_y_12m"]
            rec["BC_EB_12m"] = _quartile_spread(tmp12, "lag_y_12m", "eb12", min_n=8)
            if pd.notna(rho12_rt):
                tmp12["eb12_rt"] = tmp12["dln_T_12m"] + (1.0 - rho12_rt) * tmp12["lag_y_12m"]
                rec["BC_EB_12m_rt"] = _quartile_spread(tmp12, "lag_y_12m", "eb12_rt", min_n=8)
            else:
                rec["BC_EB_12m_rt"] = np.nan
        else:
            rec["BC_EB_12m"] = np.nan
            rec["BC_EB_12m_rt"] = np.nan
        m_iv12 = m_sp12.dropna(subset=["lag2_y_12m", "dln_T_12m"])
        rec["BC_IV_12m"] = _quartile_spread(m_iv12, "lag2_y_12m", "dln_T_12m", min_n=8)

        # 3. Valuation Capitulation Index (VCI & VCI_EB & VCI_IV) using matched CPAT revisions
        m_vci = w[
            ["lag_y_12m", "lag2_y_12m", "lag_y_mult_12m", "lag2_y_mult_12m", "dln_T_fixed", "dln_cpat_fixed", "dln_pe_fixed"]
        ].dropna(subset=["dln_pe_fixed", "lag_y_12m"])
        rec["N_matched_vci"] = int(len(m_vci))
        rec["mean_dlnCPAT_fixed"] = float(m_vci["dln_cpat_fixed"].mean()) if len(m_vci) else np.nan
        rec["mean_dlnPE_fixed"] = float(m_vci["dln_pe_fixed"].mean()) if len(m_vci) else np.nan
        rec["med_dlnPE_fixed"] = float(m_vci["dln_pe_fixed"].median()) if len(m_vci) else np.nan
        if len(m_vci) >= 4 and abs(m_vci["dln_T_fixed"].mean()) > 0.01:
            rec["PE_share_wave"] = float(m_vci["dln_pe_fixed"].mean() / m_vci["dln_T_fixed"].mean())
        else:
            rec["PE_share_wave"] = np.nan

        # VCI sorted on initial target rank (bears vs bulls on T_{t-1}, matching paper Section 2.2)
        rec["VCI"] = _quartile_spread(m_vci, "lag_y_12m", "dln_pe_fixed", min_n=8)
        # VCI_EB: subtract Galtonian mean reversion of target stance (1 - rho)*lag_y_12m?
        # More precisely, sort on initial P/E stance or apply EB shrinkage using rho_pe_hat!
        # Let's compute BOTH:
        #   (1) VCI_EB: sorted on initial target lag_y_12m, adjusting dln_pe_fixed by
        #       target-level Galtonian noise share: dln_pe_eb = dln_pe_fixed + (1 - rho_hat)*lag_y_12m
        #       (Wait: under independent noise in T and CPAT, E[dln_T - dln_CPAT | y_T] = -(1-rho_T)*y_T + cov_term;
        #        better still, estimate the exact Galtonian slope of dln_pe_fixed on lag_y_mult_12m!)
        #   Let's compute:
        #   - VCI_EB_targetsort: EB-shrunk P/E revision spread using expanding-window rho_pe_rt on initial target bears vs bulls
        #   - VCI_multsort & VCI_EB_multsort: sorted directly on initial implied valuation multiple stance `lag_y_mult_12m`
        #     with exact EB adjustment `dln_pe_fixed + (1 - rho_pe)*lag_y_mult_12m`!
        hist_rho_pe = valid_rho_pe_all[valid_rho_pe_all["survey_date"] <= dt]
        if len(hist_rho_pe) >= 30 and hist_rho_pe["lag_y_mult_12m"].var(ddof=1) > 1e-12:
            rho_pe_rt = float(
                np.cov(hist_rho_pe["y_mult_12m"], hist_rho_pe["lag_y_mult_12m"], ddof=1)[0, 1]
                / hist_rho_pe["lag_y_mult_12m"].var(ddof=1)
            )
        else:
            rho_pe_rt = np.nan
        rec["rho_pe_hat_rt"] = rho_pe_rt

        if len(m_vci) >= 8:
            # Target-sorted EB VCI: project dln_pe_fixed onto lag_y_12m using full/rt Galtonian adjustment
            # Specifically, dln_T_EB - dln_CPAT_raw removes target-side Galtonian noise from initial-target sorting!
            tmp = m_vci.copy()
            tmp["dln_pe_eb_full"] = (tmp["dln_T_fixed"] + (1.0 - rho_pool_full) * tmp["lag_y_12m"]) - tmp["dln_cpat_fixed"]
            rec["VCI_EB"] = _quartile_spread(tmp, "lag_y_12m", "dln_pe_eb_full", min_n=8)
            if pd.notna(rho_rt):
                tmp["dln_pe_eb_rt"] = (tmp["dln_T_fixed"] + (1.0 - rho_rt) * tmp["lag_y_12m"]) - tmp["dln_cpat_fixed"]
                rec["VCI_EB_rt"] = _quartile_spread(tmp, "lag_y_12m", "dln_pe_eb_rt", min_n=8)
            else:
                rec["VCI_EB_rt"] = np.nan
        else:
            rec["VCI_EB"] = np.nan
            rec["VCI_EB_rt"] = np.nan

        # Lagged-rank (t-2) IV VCI (completely immune to wave t-1 measurement noise!)
        m_vci_iv = m_vci.dropna(subset=["lag2_y_12m", "dln_pe_fixed"])
        rec["N_matched_vci_iv"] = int(len(m_vci_iv))
        rec["VCI_IV"] = _quartile_spread(m_vci_iv, "lag2_y_12m", "dln_pe_fixed", min_n=8)

        # Constant-horizon 12M-to-12M VCI
        m_vci12 = w[["lag_y_12m", "lag2_y_12m", "dln_T_12m", "dln_cpat_12m", "dln_pe_12m"]].dropna(
            subset=["dln_pe_12m", "lag_y_12m"]
        )
        rec["mean_dlnCPAT_12m"] = float(m_vci12["dln_cpat_12m"].mean()) if len(m_vci12) else np.nan
        rec["mean_dlnPE_12m"] = float(m_vci12["dln_pe_12m"].mean()) if len(m_vci12) else np.nan
        rec["VCI_12m"] = _quartile_spread(m_vci12, "lag_y_12m", "dln_pe_12m", min_n=8)
        if len(m_vci12) >= 8:
            t12 = m_vci12.copy()
            t12["vci_eb12"] = (t12["dln_T_12m"] + (1.0 - rho_12m_pool_full) * t12["lag_y_12m"]) - t12["dln_cpat_12m"]
            rec["VCI_EB_12m"] = _quartile_spread(t12, "lag_y_12m", "vci_eb12", min_n=8)
        else:
            rec["VCI_EB_12m"] = np.nan
        rec["VCI_IV_12m"] = _quartile_spread(
            m_vci12.dropna(subset=["lag2_y_12m", "dln_pe_12m"]), "lag2_y_12m", "dln_pe_12m", min_n=8
        )

        # Multiple-sorted VCI (bears vs bulls on initial implied multiple change)
        m_vci_m = m_vci.dropna(subset=["lag_y_mult_12m", "dln_pe_fixed"])
        rec["VCI_multsort"] = _quartile_spread(m_vci_m, "lag_y_mult_12m", "dln_pe_fixed", min_n=8)
        if len(m_vci_m) >= 8:
            tmp_m = m_vci_m.copy()
            tmp_m["dln_pe_eb_m"] = tmp_m["dln_pe_fixed"] + (1.0 - rho_pe_pool_full) * tmp_m["lag_y_mult_12m"]
            rec["VCI_EB_multsort"] = _quartile_spread(tmp_m, "lag_y_mult_12m", "dln_pe_eb_m", min_n=8)
        else:
            rec["VCI_EB_multsort"] = np.nan

        # 4. Separate Affiliation Sub-Panels:
        #    - IB (Investment Banking / strict Sell-Side: Category == 'I')
        #    - FIN (Investment + Commercial Banking: Category in {'I', 'B'})
        #    - ACAD (Academic Institution: Category == 'A')
        #    - NON_IB (All Non-Investment-Banking: Category != 'I')
        subgroups = [
            ("IB", w[w["industry_code"] == "I"]),
            ("FIN", w[w["industry_code"].isin(["I", "B"])]),
            ("ACAD", w[w["industry_code"] == "A"]),
            ("NON_IB", w[w["industry_code"] != "I"]),
        ]
        for tag, sw in subgroups:
            cs = _cs_moments(sw["sp_12m"], f"12m_{tag}")
            rec[f"N_12m_{tag}"] = cs[f"N_12m_{tag}"]
            rec[f"med_12m_{tag}"] = cs[f"med_12m_{tag}"]
            rec[f"IQR_over_Med_12m_{tag}"] = cs[f"IQR_over_Med_12m_{tag}"]
            rec[f"LTS_12m_{tag}"] = cs[f"LTS_12m_{tag}"]
            rec[f"SD_lnT_12m_{tag}"] = cs[f"SD_ln_12m_{tag}"]
            rec[f"med_exp_ret_12m_{tag}"] = float(sw["exp_ret_12m_bp"].median()) if sw["exp_ret_12m_bp"].notna().any() else np.nan
            rec[f"mean_exp_ret_12m_{tag}"] = float(sw["exp_ret_12m_bp"].mean()) if sw["exp_ret_12m_bp"].notna().any() else np.nan
            rec[f"mean_dlnT_fixed_{tag}"] = float(sw["dln_T_fixed"].mean()) if sw["dln_T_fixed"].notna().any() else np.nan
            rec[f"mean_dlnCPAT_fixed_{tag}"] = float(sw["dln_cpat_fixed"].mean()) if sw["dln_cpat_fixed"].notna().any() else np.nan
            rec[f"mean_dlnPE_fixed_{tag}"] = float(sw["dln_pe_fixed"].mean()) if sw["dln_pe_fixed"].notna().any() else np.nan
            # Subgroup BC_ln_naive and BC_EB where subgroup matched N >= 6
            sm = sw[["lag_y_12m", "dln_T_fixed"]].dropna()
            rec[f"N_matched_rev_{tag}"] = int(len(sm))
            rec[f"BC_ln_naive_{tag}"] = _quartile_spread(sm, "lag_y_12m", "dln_T_fixed", min_n=6)
            if len(sm) >= 6:
                sm_eb = sm.copy()
                sm_eb["eb"] = sm_eb["dln_T_fixed"] + (1.0 - rho_pool_full) * sm_eb["lag_y_12m"]
                rec[f"BC_EB_{tag}"] = _quartile_spread(sm_eb, "lag_y_12m", "eb", min_n=6)
            else:
                rec[f"BC_EB_{tag}"] = np.nan

        rec["IB_minus_ACAD_exp_ret_12m"] = rec["med_exp_ret_12m_IB"] - rec["med_exp_ret_12m_ACAD"]
        rec["FIN_minus_ACAD_exp_ret_12m"] = rec["med_exp_ret_12m_FIN"] - rec["med_exp_ret_12m_ACAD"]
        rows.append(rec)

    wave_df = pd.DataFrame(rows).sort_values("survey_date").reset_index(drop=True)

    # Add wave-to-wave dispersion compression measures (100% scale-free!)
    wave_df["d_IQR_over_Med"] = wave_df["IQR_over_Med"].diff()
    wave_df["d_LTS"] = wave_df["LTS"].diff()
    wave_df["d_SD_lnT"] = wave_df["SD_lnT"].diff()
    # Fixed-target-date dispersion compression: IQR/Med(6M at t) - IQR/Med(12M at t-1)
    wave_df["d_IQR_fixed_horizon"] = wave_df["IQR_over_Med_6m"] - wave_df["IQR_over_Med_12m"].shift(1)
    wave_df["d_LTS_fixed_horizon"] = wave_df["LTS_6m"] - wave_df["LTS_12m"].shift(1)

    return wave_df


def verify_against_philfed_dispersion3(wave_df: pd.DataFrame):
    print("\n=== CROSS-CHECK: Computed D3_logIQR_12m vs Official PhilFed Dispersion3.xlsx ===")
    d3 = pd.read_excel(RAW_LIV / "Dispersion3.xlsx", sheet_name="SPIF", skiprows=4)
    d3["Date"] = pd.to_datetime(d3["Date"], errors="coerce")
    d3 = d3.dropna(subset=["Date"])
    d3["SPIF_12M_D3"] = pd.to_numeric(d3["SPIF_12M_D3"], errors="coerce")
    d3["SPIF_6M_D3"] = pd.to_numeric(d3["SPIF_6M_D3"], errors="coerce")
    chk = wave_df[["survey_date", "D3_logIQR_12m", "D3_logIQR_6m"]].merge(
        d3[["Date", "SPIF_12M_D3", "SPIF_6M_D3"]], left_on="survey_date", right_on="Date", how="inner"
    ).dropna(subset=["D3_logIQR_12m", "SPIF_12M_D3"])
    corr12 = chk["D3_logIQR_12m"].corr(chk["SPIF_12M_D3"])
    mad12 = (chk["D3_logIQR_12m"] - chk["SPIF_12M_D3"]).abs().mean()
    print(f"  Post-1990 overlap waves: {len(chk)} | corr(computed, PhilFed D3_12M) = {corr12:.6f} | mean abs diff = {mad12:.3f} pp")
    print(chk.tail(6).to_string(index=False))


def main():
    indiv = build_individual_panel()
    wave = build_wave_panel(indiv)

    indiv_pq = PROC_DIR / "livingston_individual_sp500.parquet"
    indiv_csv = PROC_DIR / "livingston_individual_sp500.csv"
    wave_csv = PROC_DIR / "livingston_wave_panel.csv"

    indiv.to_parquet(indiv_pq, index=False)
    indiv.to_csv(indiv_csv, index=False)
    wave.to_csv(wave_csv, index=False)

    print(f"\nSaved {indiv_pq.relative_to(ROOT)}: {indiv.shape}")
    print(f"Saved {indiv_csv.relative_to(ROOT)}: {indiv.shape}")
    print(f"Saved {wave_csv.relative_to(ROOT)}: {wave.shape}")

    print("\n=== LIVINGSTON SUMMARY DIAGNOSTICS ===")
    print(f"  Wave span: {wave['survey_date'].min().date()} to {wave['survey_date'].max().date()} ({len(wave)} waves)")
    print(f"  Valid 12M forecaster-wave obs: {indiv['sp_12m'].notna().sum():,}")
    print(f"  Valid 6M  forecaster-wave obs: {indiv['sp_6m'].notna().sum():,}")
    print(f"  Matched SP12 + CPAT12 obs: {(indiv['sp_12m'].notna() & indiv['cpat_12m'].notna()).sum():,}")
    print(f"  Waves with BC_ln_naive: {wave['BC_ln_naive'].notna().sum()} | BC_EB: {wave['BC_EB'].notna().sum()} | BC_IV: {wave['BC_IV'].notna().sum()}")
    print(f"  Waves with VCI: {wave['VCI'].notna().sum()} | VCI_EB: {wave['VCI_EB'].notna().sum()} | VCI_IV: {wave['VCI_IV'].notna().sum()}")
    print("\n  Key wave metrics summary (1952-2026):")
    cols_show = ["N_12m", "IQR_over_Med", "LTS", "RTS", "SD_lnT", "BC_ln_naive", "BC_EB", "BC_IV", "VCI", "VCI_EB", "VCI_IV", "rho_hat_wave"]
    print(wave[cols_show].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(4).to_string())

    print("\n  Recent 8 waves (2022:H2 - 2026:H1):")
    recent_cols = ["survey_date", "sp_bp", "N_12m", "med_12m", "IQR_over_Med", "LTS", "BC_ln_naive", "BC_EB", "mean_dlnPE_fixed", "VCI"]
    print(wave[recent_cols].tail(8).round(4).to_string(index=False))

    verify_against_philfed_dispersion3(wave)


if __name__ == "__main__":
    main()
