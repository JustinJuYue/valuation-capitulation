"""
13_build_live_dashboard.py
===============================================================================
Cloud-Ready Live Refresh & Self-Contained Interactive Institutional Dashboard
Builder for "Valuation Capitulation: Forecast Revisions, Consensus Compression,
and Equity Market Fragility" (Justin Ju, jj1824@ic.ac.uk, Imperial College London).

Designed to run identically both locally and on GitHub Actions (Ubuntu) with
ZERO dependency on gitignored binary .parquet or data/raw/ files:
  - Uses immutable archival daily seed: data/processed/market_daily_seed_20261127.csv.gz
  - Uses tracked CSV/JSON artifacts: market_monthly.csv, shiller_monthly.csv,
    livingston_wave_panel.csv, cftc_tff_sp500.csv, master_semiannual_panel.csv,
    output/tables/air_pocket_results.json, output/final_reconciled_metrics.json,
    config/ws_strategist_live_2027.json.
  - Paper outputs (PDF, Table 8, Figure 7) stay frozen at the Nov 27, 2026
    benchmark; only the live dashboard & live_status.json roll forward daily!

Usage:
  Fast rebuild from tracked data + editable 2027 config:
      python3 code/13_build_live_dashboard.py

  Live market refresh (incremental pull from Yahoo Finance, FRED, CFTC TFF,
  and Shiller IE Data, strictly causal API/DPR/g* recomputation, rebuild HTML
  and sync docs/index.html for GitHub Pages):
      python3 code/13_build_live_dashboard.py --refresh

  Scheduled CI mode (skip file write if underlying market data hash unchanged):
      python3 code/13_build_live_dashboard.py --refresh --only-if-changed

Outputs:
  - dashboard/air_pocket_dashboard.html (100% self-contained, ZERO external CDNs)
  - docs/index.html (exact GitHub Pages mirror)
  - dashboard/live_status.json (machine-readable daily monitoring snapshot)
===============================================================================
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import io
import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import integrate, interpolate, stats
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_PROC = ROOT / "data" / "processed"
OUT_ROOT = ROOT / "output"
OUT_TABLES = OUT_ROOT / "tables"
CONFIG_PATH = ROOT / "config" / "ws_strategist_live_2027.json"
SEED_DAILY_PATH = DATA_PROC / "market_daily_seed_20261127.csv.gz"

DASH_DIR = ROOT / "dashboard"
DOCS_DIR = ROOT / "docs"
DASH_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

DASH_HTML = DASH_DIR / "air_pocket_dashboard.html"
DOCS_HTML = DOCS_DIR / "index.html"
STATUS_JSON = DASH_DIR / "live_status.json"

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}


# =============================================================================
# 1. STRICTLY CAUSAL PERCENTILE & ORDER-STATISTIC HELPERS (ZERO LOOK-AHEAD)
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


def rank_against_monthly_ref(
    daily_dates, daily_vals, ref_eff_dates, ref_vals, min_periods: int = 60
) -> np.ndarray:
    """Strictly causal UNIFORM-FREQUENCY percentile ranking daily v_t vs monthly history <= t."""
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


def expected_normal_order_stat(n: int, k: int) -> float:
    """Exact E[Z_{(k:n)}] for standard normal order statistic (pure SciPy, no matplotlib)."""
    coeff = float(k * math.comb(n, k))

    def integrand(z: float) -> float:
        cdf = stats.norm.cdf(z)
        return z * (cdf ** (k - 1)) * ((1.0 - cdf) ** (n - k)) * stats.norm.pdf(z)

    val, _ = integrate.quad(integrand, -8.0, 8.0, limit=100)
    return coeff * val


def compute_small_n_lts_correction(unique_ns: List[int]) -> Dict[int, float]:
    """Exact theoretical normal order-statistic ratio c_inf / c_N for observed sample sizes."""
    c_inf = 1.2815515655446004
    table: Dict[int, float] = {}
    for n in sorted(set(unique_ns)):
        def exp_q(q: float) -> float:
            idx = q * (n - 1)
            lo = int(np.floor(idx))
            hi = int(np.ceil(idx))
            frac = idx - lo
            e_lo = expected_normal_order_stat(n, lo + 1)
            if hi == lo:
                return e_lo
            e_hi = expected_normal_order_stat(n, hi + 1)
            return e_lo + frac * (e_hi - e_lo)

        c_n = exp_q(0.50) - exp_q(0.10)
        table[n] = float(c_inf / c_n)
    return table


def build_prop4_evaluator(prop4_grid: Dict):
    """Exact Proposition 4 bilinear evaluator using the canonical structural calibration grid."""
    z_grid = np.asarray(prop4_grid["z_grid"], dtype=float)
    l_grid = np.asarray(prop4_grid["lam_grid"], dtype=float)
    g_mat = np.asarray(prop4_grid["g_star_pct"], dtype=float) / 100.0
    a_mat = np.asarray(prop4_grid["A_gap_pct"], dtype=float) / 100.0
    bar_m0 = float(prop4_grid["bar_m0"])
    psi_0 = float(prop4_grid["psi_0"])
    lambda_i = float(prop4_grid["lambda_I"])

    f_gstar = interpolate.RegularGridInterpolator(
        (z_grid, l_grid), g_mat, method="linear", bounds_error=False, fill_value=None
    )
    f_agap = interpolate.RegularGridInterpolator(
        (z_grid, l_grid), a_mat, method="linear", bounds_error=False, fill_value=None
    )

    def eval_prop4(cape_arr, rf_pct_arr, api_preshock_arr):
        cape_a = np.asarray(cape_arr, dtype=float)
        rf_dec = np.asarray(rf_pct_arr, dtype=float) / 100.0
        api_a = np.asarray(api_preshock_arr, dtype=float)
        valid = np.isfinite(cape_a) & (cape_a > 1.0) & np.isfinite(rf_dec) & np.isfinite(api_a)

        gstar_out = np.full(len(cape_a), np.nan)
        agap_out = np.full(len(cape_a), np.nan)
        if valid.any():
            z_v = np.log(cape_a[valid]) - (bar_m0 - psi_0 * rf_dec[valid])
            lam_v = lambda_i * np.clip(api_a[valid] / 100.0, 0.0, 1.0)
            pts = np.column_stack([
                np.clip(z_v, z_grid[0], z_grid[-1]),
                np.clip(lam_v, l_grid[0], l_grid[-1]),
            ])
            gstar_out[valid] = f_gstar(pts)
            agap_out[valid] = f_agap(pts)
        return gstar_out, agap_out

    return eval_prop4


# =============================================================================
# 2. LIVE INCREMENTAL PUBLIC DATA FEEDS (YAHOO FINANCE, FRED, CFTC, SHILLER)
# =============================================================================

def _extract_yf_field(raw: pd.DataFrame, field: str, ticker: str) -> pd.Series:
    """Safely extracts a single ticker series from yfinance download output across versions."""
    if raw is None or len(raw) == 0:
        return pd.Series(dtype=float)
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        lvl1 = raw.columns.get_level_values(1)
        if field in lvl0 and ticker in raw[field].columns:
            return pd.to_numeric(raw[field][ticker], errors="coerce")
        if ticker in lvl0 and field in raw[ticker].columns:
            return pd.to_numeric(raw[ticker][field], errors="coerce")
    elif field in raw.columns:
        return pd.to_numeric(raw[field], errors="coerce")
    return pd.Series(dtype=float)


def fetch_fred_series(series_id: str, cosd: str = "2023-01-01", timeout: int = 25) -> pd.Series:
    """Downloads a public FRED CSV series directly via curl (avoids TLS stalls; no API key required)."""
    import subprocess

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={cosd}"
    text = None
    try:
        res = subprocess.run(
            ["curl", "-sSL", "--fail", "--retry", "2", "--max-time", str(timeout), url],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout and "," in res.stdout[:120]:
            text = res.stdout
    except Exception:
        pass

    if text is None:
        import requests
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        text = r.text

    df = pd.read_csv(io.StringIO(text))
    dcol, vcol = df.columns[0], df.columns[1]
    df[dcol] = pd.to_datetime(df[dcol], errors="coerce")
    df[vcol] = pd.to_numeric(df[vcol], errors="coerce")
    df = df.dropna(subset=[dcol, vcol]).sort_values(dcol)
    s = df.set_index(dcol)[vcol]
    s.name = series_id
    return s


def fetch_live_cftc_tail(last_local_date: pd.Timestamp, timeout: int = 25) -> pd.DataFrame:
    """Queries CFTC Public Reporting Socrata API for E-mini S&P 500 (13874A) TFF updates."""
    import requests

    start_iso = (last_local_date - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    url = (
        "https://publicreporting.cftc.gov/resource/gpe5-46if.json"
        f"?cftc_contract_market_code=13874A"
        f"&$where=report_date_as_yyyy_mm_dd%3E%3D'{start_iso}'"
        "&$order=report_date_as_yyyy_mm_dd%20ASC&$limit=2000"
    )
    r = requests.get(url, headers=BROWSER_HEADERS, timeout=timeout)
    r.raise_for_status()
    raw = r.json()
    if not raw:
        return pd.DataFrame()
    df = pd.DataFrame(raw)
    df["report_date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"]).dt.normalize()
    for c in [
        "open_interest_all",
        "asset_mgr_positions_long", "asset_mgr_positions_short",
        "lev_money_positions_long", "lev_money_positions_short",
    ]:
        df[c] = pd.to_numeric(df.get(c, np.nan), errors="coerce")
    df = df.sort_values("report_date").drop_duplicates("report_date", keep="last")
    df = df[df["report_date"] > last_local_date].copy()
    if len(df) == 0:
        return pd.DataFrame()

    out = pd.DataFrame({"report_date": df["report_date"]})
    out["oi"] = df["open_interest_all"]
    out["am_net_pct_oi"] = (df["asset_mgr_positions_long"] - df["asset_mgr_positions_short"]) / df["open_interest_all"] * 100.0
    out["lev_net_pct_oi"] = (df["lev_money_positions_long"] - df["lev_money_positions_short"]) / df["open_interest_all"] * 100.0
    return out.reset_index(drop=True)


def fetch_live_shiller_updates(last_local_date: pd.Timestamp, timeout: int = 25) -> pd.DataFrame:
    """Checks shillerdata.com / Yale for newly published monthly Shiller ie_data.xls rows."""
    import requests
    import xlrd
    from bs4 import BeautifulSoup

    urls: List[str] = []
    try:
        r = requests.get("https://shillerdata.com/", headers=BROWSER_HEADERS, timeout=15)
        if r.ok:
            soup = BeautifulSoup(r.text, "html.parser")
            for a in soup.find_all("a", href=True):
                if "ie_data.xls" in a["href"].lower():
                    href = a["href"]
                    urls.append("https:" + href if href.startswith("//") else href)
                    break
    except Exception:
        pass
    urls.append("http://www.econ.yale.edu/~shiller/data/ie_data.xls")

    content = None
    for u in urls:
        try:
            resp = requests.get(u, headers=BROWSER_HEADERS, timeout=timeout)
            if resp.ok and len(resp.content) > 50_000:
                content = resp.content
                break
        except Exception:
            continue
    if content is None:
        return pd.DataFrame()

    def _to_f(val):
        if val in ("", None, "NA", "N/A", "."):
            return np.nan
        try:
            return float(val)
        except Exception:
            return np.nan

    book = xlrd.open_workbook(file_contents=content)
    sh = book.sheet_by_name("Data")
    recs = []
    for row_idx in range(8, sh.nrows):
        raw_d = sh.cell_value(row_idx, 0)
        try:
            dfloat = float(raw_d)
        except Exception:
            continue
        if not (1870 < dfloat < 2050):
            continue
        yr = int(dfloat)
        mo = int(round((dfloat - yr) * 100))
        if not (1 <= mo <= 12):
            continue
        dt = pd.Timestamp(year=yr, month=mo, day=1)
        if dt <= last_local_date:
            continue
        nc = sh.ncols
        recs.append({
            "date": dt,
            "P": _to_f(sh.cell_value(row_idx, 1)) if nc > 1 else np.nan,
            "E": _to_f(sh.cell_value(row_idx, 3)) if nc > 3 else np.nan,
            "CPI": _to_f(sh.cell_value(row_idx, 4)) if nc > 4 else np.nan,
            "GS10": _to_f(sh.cell_value(row_idx, 6)) if nc > 6 else np.nan,
            "CAPE": _to_f(sh.cell_value(row_idx, 12)) if nc > 12 else np.nan,
            "ECY": _to_f(sh.cell_value(row_idx, 16)) if nc > 16 else np.nan,
        })
    if not recs:
        return pd.DataFrame()
    return pd.DataFrame(recs).sort_values("date").reset_index(drop=True)


def load_and_optionally_refresh_panels(do_refresh: bool) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """
    Loads the immutable Nov 27 archival daily seed + tracked monthly/CFTC/Livingston
    CSV panels, and when do_refresh=True pulls live incremental updates from Yahoo
    Finance, FRED, CFTC TFF, and Yale Shiller (with full fault tolerance).
    """
    if SEED_DAILY_PATH.exists():
        md = pd.read_csv(SEED_DAILY_PATH)
    elif (DATA_PROC / "market_daily.parquet").exists():
        md = pd.read_parquet(DATA_PROC / "market_daily.parquet")
        md = md[["date", "sp500_close", "vix", "tnx_10y", "ndx", "skew", "rsp_spy_ratio", "DGS10", "BAA10Y", "BAMLH0A0HYM2", "T10Y3M"]].copy()
    else:
        raise FileNotFoundError(f"Missing daily seed {SEED_DAILY_PATH}")

    md["date"] = pd.to_datetime(md["date"]).dt.normalize()
    md = md.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    seed_last_dt = md["date"].max()

    mm = pd.read_csv(DATA_PROC / "market_monthly.csv")
    mm["date"] = pd.to_datetime(mm["date"]).dt.normalize()
    mm = mm.sort_values("date").reset_index(drop=True)

    cftc = pd.read_csv(DATA_PROC / "cftc_tff_sp500.csv")
    cftc["report_date"] = pd.to_datetime(cftc["report_date"]).dt.normalize()
    cftc = cftc.sort_values("report_date").reset_index(drop=True)

    lv = pd.read_csv(DATA_PROC / "livingston_wave_panel.csv")
    lv["survey_date"] = pd.to_datetime(lv["survey_date"]).dt.normalize()
    lv = lv.sort_values("survey_date").reset_index(drop=True)

    feed_status: Dict[str, Dict] = {
        "yfinance": {"status": "cached", "new_rows": 0, "latest_date": seed_last_dt.strftime("%Y-%m-%d")},
        "fred": {"status": "cached", "hy_oas_date": "2026-11-26", "baa10y_date": "2026-11-24"},
        "cftc": {"status": "cached", "new_rows": 0, "latest_report_date": cftc["report_date"].max().strftime("%Y-%m-%d")},
        "shiller": {"status": "cached", "new_rows": 0, "latest_month": mm.loc[mm["CAPE"].notna(), "date"].max().strftime("%Y-%m")},
        "live_macro_overrides": {
            "baa_aaa_dec": float(mm[mm["credit_spread_baa_aaa"].notna()]["credit_spread_baa_aaa"].iloc[-1]) / 100.0,
            "nipa_eg_pct": 16.84,
            "term_spread_dec": 0.0059,
        },
    }

    if do_refresh:
        print("[--refresh] Fetching live incremental feeds (Yahoo Finance, FRED, CFTC TFF, Shiller)...")

        # 1. Yahoo Finance Daily Market Quotes
        try:
            import yfinance as yf

            start_pull = (seed_last_dt - pd.Timedelta(days=25)).strftime("%Y-%m-%d")
            tickers = ["^GSPC", "^VIX", "^TNX", "^NDX", "^SKEW", "SPY", "RSP"]
            raw = yf.download(
                tickers,
                start=start_pull,
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            if raw is not None and len(raw) > 0:
                spx_s = _extract_yf_field(raw, "Close", "^GSPC").dropna()
                spx_s.index = pd.to_datetime(spx_s.index).tz_localize(None).normalize()
                vix_s = _extract_yf_field(raw, "Close", "^VIX")
                vix_s.index = pd.to_datetime(vix_s.index).tz_localize(None).normalize()
                tnx_s = _extract_yf_field(raw, "Close", "^TNX")
                tnx_s.index = pd.to_datetime(tnx_s.index).tz_localize(None).normalize()
                ndx_s = _extract_yf_field(raw, "Close", "^NDX")
                ndx_s.index = pd.to_datetime(ndx_s.index).tz_localize(None).normalize()
                skew_s = _extract_yf_field(raw, "Close", "^SKEW")
                skew_s.index = pd.to_datetime(skew_s.index).tz_localize(None).normalize()

                spy_adj = _extract_yf_field(raw, "Adj Close", "SPY")
                if spy_adj.empty:
                    spy_adj = _extract_yf_field(raw, "Close", "SPY")
                spy_adj.index = pd.to_datetime(spy_adj.index).tz_localize(None).normalize()

                rsp_adj = _extract_yf_field(raw, "Adj Close", "RSP")
                if rsp_adj.empty:
                    rsp_adj = _extract_yf_field(raw, "Close", "RSP")
                rsp_adj.index = pd.to_datetime(rsp_adj.index).tz_localize(None).normalize()

                live_ratio = (rsp_adj / spy_adj).dropna()
                # Chain-link RSP/SPY ratio from last overlap day <= seed_last_dt (immune to future ex-div scaling!)
                overlap_dts = sorted(set(live_ratio.index).intersection(set(md["date"])))
                anchor_dt = max(overlap_dts) if overlap_dts else None
                anchor_seed_ratio = (
                    float(md.loc[md["date"] == anchor_dt, "rsp_spy_ratio"].iloc[0])
                    if anchor_dt is not None
                    else float(md["rsp_spy_ratio"].dropna().iloc[-1])
                )
                anchor_live_ratio = float(live_ratio.loc[anchor_dt]) if anchor_dt is not None else np.nan

                new_dates = sorted([d for d in spx_s.index if d > seed_last_dt])
                if new_dates:
                    new_rows = []
                    prev = md.iloc[-1].to_dict()
                    for dt in new_dates:
                        row = dict(prev)
                        row["date"] = dt
                        row["sp500_close"] = float(spx_s.loc[dt])
                        if dt in vix_s.index and pd.notna(vix_s.loc[dt]):
                            row["vix"] = float(vix_s.loc[dt])
                        if dt in tnx_s.index and pd.notna(tnx_s.loc[dt]):
                            row["tnx_10y"] = float(tnx_s.loc[dt])
                        if dt in ndx_s.index and pd.notna(ndx_s.loc[dt]):
                            row["ndx"] = float(ndx_s.loc[dt])
                        if dt in skew_s.index and pd.notna(skew_s.loc[dt]):
                            row["skew"] = float(skew_s.loc[dt])
                        if (
                            dt in live_ratio.index
                            and pd.notna(live_ratio.loc[dt])
                            and np.isfinite(anchor_live_ratio)
                            and anchor_live_ratio > 0
                        ):
                            row["rsp_spy_ratio"] = anchor_seed_ratio * (float(live_ratio.loc[dt]) / anchor_live_ratio)
                        # Placeholders for FRED columns (filled cleanly in step 2)
                        row["DGS10"] = np.nan
                        row["BAA10Y"] = np.nan
                        row["BAMLH0A0HYM2"] = np.nan
                        row["T10Y3M"] = np.nan
                        new_rows.append(row)
                        prev = row
                    md = pd.concat([md, pd.DataFrame(new_rows)], ignore_index=True).sort_values("date").reset_index(drop=True)
                    feed_status["yfinance"] = {
                        "status": "ok",
                        "new_rows": len(new_rows),
                        "latest_date": md["date"].max().strftime("%Y-%m-%d"),
                    }
                    print(f"  [Yahoo OK] Appended {len(new_rows)} new trading day(s) through {md['date'].max().strftime('%Y-%m-%d')}")
                else:
                    feed_status["yfinance"] = {
                        "status": "up_to_date",
                        "new_rows": 0,
                        "latest_date": md["date"].max().strftime("%Y-%m-%d"),
                    }
                    print(f"  [Yahoo OK] Already up to date (latest close: {md['date'].max().strftime('%Y-%m-%d')})")
        except Exception as exc:
            feed_status["yfinance"]["status"] = f"fallback ({type(exc).__name__})"
            print(f"  [Yahoo WARN] {exc}; continuing with seed.")

        # 2. FRED Daily Rates & Credit Spreads + Quarterly NIPA Profits
        fred_ok = 0
        new_mask = md["date"] > seed_last_dt
        for sid in ["BAMLH0A0HYM2", "BAA10Y", "DGS10", "T10Y3M"]:
            try:
                s = fetch_fred_series(sid)
                if len(s) > 0:
                    fred_ok += 1
                    latest_fdt = s.index.max().strftime("%Y-%m-%d")
                    if sid == "BAMLH0A0HYM2":
                        feed_status["fred"]["hy_oas_date"] = latest_fdt
                    elif sid == "BAA10Y":
                        feed_status["fred"]["baa10y_date"] = latest_fdt
                    if new_mask.any():
                        sdf = s.reset_index()
                        sdf.columns = ["fdate", sid]
                        m = pd.merge_asof(
                            md.loc[new_mask, ["date"]],
                            sdf,
                            left_on="date",
                            right_on="fdate",
                            direction="backward",
                            tolerance=pd.Timedelta(days=7),
                        )
                        md.loc[new_mask, sid] = m[sid].values
            except Exception as exc:
                print(f"  [FRED WARN] {sid}: {exc}")

        # Forward-fill any trailing holiday gap strictly on dates > seed_last_dt
        for sid in ["BAMLH0A0HYM2", "BAA10Y", "DGS10", "T10Y3M"]:
            if new_mask.any():
                md[sid] = md[sid].ffill()

        # Live monthly BAA-AAA & quarterly NIPA CPATAX (only update macro overrides if newer obs exist)
        try:
            s_baa = fetch_fred_series("BAA")
            s_aaa = fetch_fred_series("AAA")
            sp = (s_baa - s_aaa).dropna()
            if len(sp) > 0 and sp.index.max() > pd.Timestamp("2026-10-01"):
                feed_status["live_macro_overrides"]["baa_aaa_dec"] = float(sp.iloc[-1]) / 100.0
        except Exception:
            pass

        try:
            s_cp = fetch_fred_series("CPATAX")
            yoy_cp = np.log(s_cp / s_cp.shift(4)).dropna()
            if len(yoy_cp) > 0 and yoy_cp.index.max() > pd.Timestamp("2026-07-01"):
                feed_status["live_macro_overrides"]["nipa_eg_pct"] = round(100.0 * float(yoy_cp.iloc[-1]), 2)
        except Exception:
            pass

        if pd.notna(md.iloc[-1]["T10Y3M"]):
            feed_status["live_macro_overrides"]["term_spread_dec"] = float(md.iloc[-1]["T10Y3M"]) / 100.0
        feed_status["fred"]["status"] = "ok" if fred_ok > 0 else "fallback"
        print(f"  [FRED] {fred_ok}/4 daily series refreshed (HY OAS latest: {feed_status['fred']['hy_oas_date']})")

        # 3. CFTC Weekly TFF Institutional Positioning (Socrata JSON API)
        try:
            cftc_new = fetch_live_cftc_tail(cftc["report_date"].max())
            if len(cftc_new) > 0:
                cftc = pd.concat([cftc, cftc_new], ignore_index=True).sort_values("report_date").drop_duplicates("report_date", keep="last").reset_index(drop=True)
                pct = cftc["am_net_pct_oi"]
                cftc["am_z156w"] = (pct - pct.rolling(156, min_periods=52).mean()) / pct.rolling(156, min_periods=52).std()
                feed_status["cftc"] = {
                    "status": "ok",
                    "new_rows": len(cftc_new),
                    "latest_report_date": cftc["report_date"].max().strftime("%Y-%m-%d"),
                }
                print(f"  [CFTC OK] Appended {len(cftc_new)} new weekly report(s) through {cftc['report_date'].max().strftime('%Y-%m-%d')}")
            else:
                feed_status["cftc"]["status"] = "up_to_date"
                print(f"  [CFTC OK] Already up to date (latest Tuesday report: {cftc['report_date'].max().strftime('%Y-%m-%d')})")
        except Exception as exc:
            feed_status["cftc"]["status"] = f"fallback ({type(exc).__name__})"
            print(f"  [CFTC WARN] {exc}; using cached weekly panel.")

        # 4. Yale Shiller Monthly IE Data
        try:
            last_sh_dt = mm.loc[mm["CAPE"].notna(), "date"].max()
            sh_new = fetch_live_shiller_updates(last_sh_dt)
            if len(sh_new) > 0:
                mm = pd.concat([mm, sh_new], ignore_index=True).sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
                # Recompute trailing 12M nom E growth cleanly where E exists
                mm["trailing_12m_nom_e_growth"] = np.log(mm["E"] / mm["E"].shift(12))
                feed_status["shiller"] = {
                    "status": "ok",
                    "new_rows": len(sh_new),
                    "latest_month": mm.loc[mm["CAPE"].notna(), "date"].max().strftime("%Y-%m"),
                }
                print(f"  [Shiller OK] Appended {len(sh_new)} new month(s) through {feed_status['shiller']['latest_month']}")
            else:
                feed_status["shiller"]["status"] = "up_to_date"
                print(f"  [Shiller OK] Already up to date (latest CAPE month: {feed_status['shiller']['latest_month']})")
        except Exception as exc:
            feed_status["shiller"]["status"] = f"fallback ({type(exc).__name__})"
            print(f"  [Shiller WARN] {exc}; using cached monthly panel.")

    # Compute exact strictly causal derived daily columns (EXACT decimal convention of 03_clean_shiller_market_cftc.py!)
    lr = np.log(md["sp500_close"] / md["sp500_close"].shift(1))
    md["sp500_log_ret_1d"] = lr
    md["sp500_log_ret_252d"] = np.log(md["sp500_close"] / md["sp500_close"].shift(252))
    md["sp500_rvol_21d"] = lr.rolling(21).std() * np.sqrt(252.0)   # DECIMAL (e.g., 0.3165)
    md["sp500_rvol_63d"] = lr.rolling(63).std() * np.sqrt(252.0)   # DECIMAL (e.g., 0.1994)
    md["vrp_21d_vol_pts"] = md["vix"] - md["sp500_rvol_21d"] * 100.0
    md["ndx_spx_ratio"] = md["ndx"] / md["sp500_close"]
    md["sp500_ath"] = md["sp500_close"].cummax()
    md["sp500_dd_ath"] = md["sp500_close"] / md["sp500_ath"] - 1.0

    return md, mm, cftc, lv, feed_status


# =============================================================================
# 3. RECOMPUTE STRICTLY CAUSAL DAILY AIR-POCKET PANEL (1990 -> LIVE CLOSE)
# =============================================================================

def compute_live_air_pocket_daily(
    md: pd.DataFrame,
    mm: pd.DataFrame,
    cftc: pd.DataFrame,
    lv: pd.DataFrame,
    prop4_grid: Dict,
    ws_cfg: Dict,
) -> Tuple[pd.DataFrame, float]:
    """
    Recomputes the exact strictly causal daily Air-Pocket panel (1990-01-02 -> today)
    with 100% mathematical parity with code/12_air_pocket_precursor_study.py, in ~1.5s.
    """
    eval_prop4 = build_prop4_evaluator(prop4_grid)

    # A. Livingston small-N debiased LTS_adj & strictly causal percentile
    valid_ns = [int(np.clip(round(float(x)), 5, 129)) for x in lv["N_12m"].dropna().unique()]
    corr_map = compute_small_n_lts_correction(valid_ns)
    lv = lv.copy()
    lv["lts_smalln_factor"] = lv["N_12m"].apply(
        lambda x: corr_map[int(np.clip(round(float(x)), 5, 129))] if pd.notna(x) else np.nan
    )
    lv["LTS_adj"] = lv["LTS_12m"] * lv["lts_smalln_factor"]
    lv["LTC_adj"] = -lv["LTS_adj"]
    lv["p_LTC_wave"] = causal_expanding_pctl(lv["LTC_adj"].values, min_periods=6)
    lv["release_date_daily"] = lv["survey_date"] + pd.Timedelta(days=14)

    # Exact apples-to-apples WS harmonized LTS percentile against raw Livingston LTS history
    ws_harm_lts = float(ws_cfg["harmonized_liv_lts_pct"]) / 100.0
    liv_valid_ltc_raw = (-lv["LTS_12m"]).dropna().values
    ws_harm_p_ltc = 100.0 * float(np.sum(liv_valid_ltc_raw <= -ws_harm_lts) + 1) / (len(liv_valid_ltc_raw) + 1)

    # B. Monthly Shiller uniform-frequency reference history (1881 -> latest)
    mm = mm.copy()
    mm["infl10"] = (mm["CPI"] / mm["CPI"].shift(120)) ** 0.1 - 1.0
    mm["E10_denom"] = mm["P"] / mm["CAPE"]
    mm["shiller_g_nom_rt"] = mm["trailing_12m_nom_e_growth"].ffill()
    sh_ref = mm[["date", "P", "CAPE", "ECY", "E10_denom", "infl10", "shiller_g_nom_rt", "CPATAX_yoy_log_rt"]].copy()
    sh_ref["eff_date"] = sh_ref["date"] + pd.offsets.MonthEnd(0)
    sh_ref.loc[sh_ref["date"] == pd.Timestamp("2026-11-01"), "eff_date"] = pd.Timestamp("2026-11-12")
    sh_ref = sh_ref.sort_values("eff_date").reset_index(drop=True)

    # C. Full-history strictly causal daily microstructure percentiles (starting 1928 for ret_252d)
    md = md.copy()
    md["p_ret12m_exp"] = causal_expanding_pctl(md["sp500_log_ret_252d"].values, min_periods=252)
    md["p_NDX_SPX_3y"] = causal_rolling_pctl(md["ndx_spx_ratio"].values, window=756, min_periods=252)
    md["p_neg_RSP_SPY_3y"] = causal_rolling_pctl((-md["rsp_spy_ratio"]).values, window=756, min_periods=252)
    md["p_SKEW_exp"] = causal_expanding_pctl(md["skew"].values, min_periods=252)
    md["p_negVRP_exp"] = causal_expanding_pctl((-md["vrp_21d_vol_pts"]).values, min_periods=252)
    md["p_BAA10Y_exp"] = causal_expanding_pctl(md["BAA10Y"].values, min_periods=252)
    md["p_HYOAS_3y"] = causal_rolling_pctl(md["BAMLH0A0HYM2"].values, window=756, min_periods=60)

    # Slice 1990-01-02 -> today
    dd = md[md["date"] >= pd.Timestamp("1990-01-02")].copy().reset_index(drop=True)

    dd = pd.merge_asof(
        dd,
        sh_ref[["eff_date", "E10_denom", "infl10", "shiller_g_nom_rt", "CPATAX_yoy_log_rt"]],
        left_on="date",
        right_on="eff_date",
        direction="backward",
    )
    dd["CAPE_mtm"] = dd["sp500_close"] / dd["E10_denom"]
    dd["rf_10y_daily"] = dd["tnx_10y"].fillna(dd["DGS10"]).ffill()
    dd["ECY_mtm"] = (1.0 / dd["CAPE_mtm"]) - (dd["rf_10y_daily"] / 100.0 - dd["infl10"])

    dd["p_CAPE"] = rank_against_monthly_ref(dd["date"], dd["CAPE_mtm"], sh_ref["eff_date"], sh_ref["CAPE"], min_periods=60)
    dd["p_negECY"] = rank_against_monthly_ref(dd["date"], -dd["ECY_mtm"], sh_ref["eff_date"], -sh_ref["ECY"], min_periods=60)

    dd = pd.merge_asof(
        dd,
        lv[["release_date_daily", "N_12m", "LTS_12m", "LTS_adj", "p_LTC_wave"]].rename(
            columns={"p_LTC_wave": "p_LTC"}
        ),
        left_on="date",
        right_on="release_date_daily",
        direction="backward",
    )

    cftc = cftc.copy()
    cftc["release_date"] = cftc["report_date"] + pd.Timedelta(days=3)
    cftc["p_CFTC_AM_exp"] = causal_expanding_pctl(cftc["am_net_pct_oi"].values, min_periods=52)
    cftc["p_CFTC_AM_3y"] = causal_rolling_pctl(cftc["am_net_pct_oi"].values, window=156, min_periods=52)
    if "am_z156w" not in cftc.columns or cftc["am_z156w"].iloc[-1] is np.nan:
        pct = cftc["am_net_pct_oi"]
        cftc["am_z156w"] = (pct - pct.rolling(156, min_periods=52).mean()) / pct.rolling(156, min_periods=52).std()

    dd = pd.merge_asof(
        dd,
        cftc[["release_date", "am_net_pct_oi", "am_z156w", "p_CFTC_AM_exp", "p_CFTC_AM_3y", "lev_net_pct_oi"]],
        left_on="date",
        right_on="release_date",
        direction="backward",
    )

    # D. Equal-weight 3-pillar aggregation (ZERO arbitrary weight tuning!)
    dd["P1_ValCons"] = dd[["p_CAPE", "p_negECY", "p_LTC"]].mean(axis=1)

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
        if valid_c:
            p2_vals[i] = float(np.mean(valid_c))
    dd["P2_Crowding"] = p2_vals
    dd["P3_Fracture"] = dd[["p_SKEW_exp", "p_negVRP_exp", "p_BAA10Y_exp"]].mean(axis=1)

    dd["API_PreShock"] = dd[["P1_ValCons", "P2_Crowding"]].mean(axis=1)
    dd["API_Live"] = dd[["P1_ValCons", "P2_Crowding", "P3_Fracture"]].mean(axis=1)
    dd["DPR_PreShock"] = 100.0 - dd["API_PreShock"]
    dd["DPR_Live"] = 100.0 - dd["API_Live"]

    gs_d, ag_d = eval_prop4(dd["CAPE_mtm"].values, dd["rf_10y_daily"].values, dd["API_PreShock"].values)
    dd["g_star"] = gs_d
    dd["A_gap"] = ag_d

    return dd, ws_harm_p_ltc


# =============================================================================
# 4. FIT EXACT ECONOMETRIC SIMULATOR COEFFICIENTS (TABLE 7 EGBuf_Triple QLP)
# =============================================================================

def fit_live_simulator_models(md: pd.DataFrame, macro_ov: Dict) -> Dict:
    """Fits exact Table 7 EGBuf_Triple Quantile Local Projection on master_semiannual_panel.csv."""
    df = pd.read_csv(DATA_PROC / "master_semiannual_panel.csv")
    df["survey_date"] = pd.to_datetime(df["survey_date"])
    df = df.sort_values("survey_date").reset_index(drop=True)

    sh = pd.read_csv(DATA_PROC / "shiller_monthly.csv")
    sh["date"] = pd.to_datetime(sh["date"])
    sh = sh.sort_values("date").reset_index(drop=True)
    sh["cape_pctl_clean"] = causal_expanding_pctl(sh["CAPE"].values, min_periods=60)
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
        b_r = qr_r.coef_ / sc.scale_
        i_r = float(qr_r.intercept_ - np.sum(b_r * sc.mean_))
        b_m = qr_m.coef_ / sc.scale_
        i_m = float(qr_m.intercept_ - np.sum(b_m * sc.mean_))
        betas_ret[f"{tau:.2f}"] = [round(i_r, 5)] + [round(float(v), 5) for v in b_r]
        betas_mdd[f"{tau:.2f}"] = [round(i_m, 5)] + [round(float(v), 5) for v in b_m]

    pred_q05_hist = (np.column_stack([np.ones(len(sub)), sub[cols].values]) @ np.array(betas_ret["0.05"])).tolist()

    ret12_now = float(md.iloc[-1]["sp500_log_ret_252d"])
    rvol63_now = float(md.iloc[-1]["sp500_rvol_63d"])

    return {
        "features": ["const"] + cols,
        "mu_ltc_pp": round(mu_ltc_sub, 4),
        "sd_ltc_pp": round(sd_ltc_sub, 4),
        "baa_aaa_dec_now": round(float(macro_ov["baa_aaa_dec"]), 5),
        "term_spread_dec_now": round(float(macro_ov["term_spread_dec"]), 5),
        "ret_12m_lag_now": round(ret12_now, 5),
        "rvol_63d_dec_now": round(rvol63_now, 5),
        "betas_ret_pct": betas_ret,
        "betas_mdd_pct": betas_mdd,
        "hist_mar05_sorted": [round(float(x), 3) for x in sorted(pred_q05_hist)],
        "n_fit": int(len(sub)),
    }


def eval_qlp_state(sim_models: Dict, liv_lts_pct: float, cape: float, eg_pct: float, ret12: float, rvol63: float, rf_pct: float, term_dec: float, cred_dec: float) -> Tuple[float, float, float]:
    """Evaluates (MaR-5%, Median, MDD-5%) from fitted Table 7 QLP coefficients."""
    ltc_z = (-liv_lts_pct - sim_models["mu_ltc_pp"]) / sim_models["sd_ltc_pp"]
    hc75 = 1.0 if cape >= 22.8 else 0.0
    eg_c = (eg_pct / 100.0) - 0.07
    x = np.array([
        1.0, ltc_z, hc75, eg_c,
        ltc_z * hc75, ltc_z * eg_c, hc75 * eg_c, ltc_z * hc75 * eg_c,
        ret12, rvol63, rf_pct / 100.0, term_dec, cred_dec,
    ])
    q05 = float(x @ np.array(sim_models["betas_ret_pct"]["0.05"]))
    q50 = float(x @ np.array(sim_models["betas_ret_pct"]["0.50"]))
    mdd05 = float(x @ np.array(sim_models["betas_mdd_pct"]["0.05"]))
    return q05, q50, mdd05


# =============================================================================
# 5. LOAD CONFIG & PACK 100% LIVE-DATE-AWARE PAYLOAD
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


def build_dashboard_payload(do_refresh: bool) -> Tuple[Dict, Dict]:
    with open(OUT_TABLES / "air_pocket_results.json") as f:
        ap_res = json.load(f)
    with open(OUT_ROOT / "final_reconciled_metrics.json") as f:
        fin = json.load(f)

    ws_cfg = load_strategist_config()
    md, mm, cftc, lv, feed_status = load_and_optionally_refresh_panels(do_refresh)
    dd, ws_harm_p_ltc = compute_live_air_pocket_daily(
        md, mm, cftc, lv, ap_res["prop4_js_lookup_grid"], ws_cfg
    )
    eval_prop4 = build_prop4_evaluator(ap_res["prop4_js_lookup_grid"])
    macro_ov = feed_status["live_macro_overrides"]
    sim_models = fit_live_simulator_models(md, macro_ov)

    # Key dates: Oct 6 ATH, Nov 20 Trough, Nov 27 Paper Baseline, and TODAY (latest trading close!)
    r_o6 = dd.loc[(dd["date"] - pd.Timestamp("2026-10-06")).abs().idxmin()]
    r_n20 = dd.loc[(dd["date"] - pd.Timestamp("2026-11-20")).abs().idxmin()]
    r_n27 = dd.loc[(dd["date"] - pd.Timestamp("2026-11-27")).abs().idxmin()]
    r_now = dd.iloc[-1]

    as_of_dt = r_now["date"]
    as_of_str = as_of_dt.strftime("%Y-%m-%d")
    as_of_short = as_of_dt.strftime("%b %d")
    as_of_nice = as_of_dt.strftime("%b %d, %Y")
    is_baseline_day = (as_of_str == "2026-11-27") and (not ws_cfg["is_live_2027"])

    # Helper to compute exact API / DPR / g* / Purge metrics for any row under WS Harmonized or Native Livingston
    def compute_row_state(r: pd.Series, use_ws: bool) -> Dict:
        p_ltc = ws_harm_p_ltc if use_ws else float(r["p_LTC"])
        p1 = float(np.mean([r["p_CAPE"], r["p_negECY"], p_ltc]))
        p2 = float(r["P2_Crowding"])
        p3 = float(r["P3_Fracture"])
        api_pre = float(np.mean([p1, p2]))
        api_live = float(np.mean([p1, p2, p3]))
        gs, _ = eval_prop4([r["CAPE_mtm"]], [r["rf_10y_daily"]], [api_pre])
        g_star_pct = 100.0 * float(gs[0])
        g_shiller_pct = 100.0 * float(r["shiller_g_nom_rt"])
        return {
            "p1": p1,
            "p2": p2,
            "p3": p3,
            "api_pre": api_pre,
            "api_live": api_live,
            "dpr_pre": 100.0 - api_pre,
            "cape": float(r["CAPE_mtm"]),
            "rf_10y": float(r["rf_10y_daily"]),
            "ecy_pct": 100.0 * float(r["ECY_mtm"]),
            "g_star_pct": g_star_pct,
            "g_shiller_pct": g_shiller_pct,
            "safety_margin_shiller": g_shiller_pct - g_star_pct,
        }

    o6_ws = compute_row_state(r_o6, use_ws=True)
    o6_lv = compute_row_state(r_o6, use_ws=False)
    now_ws = compute_row_state(r_now, use_ws=True)
    now_lv = compute_row_state(r_now, use_ws=False)

    # Purge % since Oct 6 ATH
    def calc_purge(o6_s: Dict, now_s: Dict) -> Tuple[float, float]:
        excess_pk = max(1.0, o6_s["api_pre"] - 50.0)
        purged = float(np.clip(100.0 * (o6_s["api_pre"] - now_s["api_pre"]) / excess_pk, -50.0, 100.0))
        return purged, 100.0 - purged

    purged_ws, unpurged_ws = calc_purge(o6_ws, now_ws)
    purged_lv, unpurged_lv = calc_purge(o6_lv, now_lv)

    # M6 Ensemble Live Nowcast (100% exact Table 7 anchor on Nov 27; smoothly updated via exact QLP delta on future days!)
    m6_ws_base = fin["module5_scale_harmonized_nov2026"]["layers"]["LayerB_WS_zMatched"]["M6_Ensemble_WithLTC"]
    m6_lv_base = fin["module5_scale_harmonized_nov2026"]["layers"]["LayerA_Liv_2026H1_deb"]["M6_Ensemble_WithLTC"]

    nipa_eg_now = float(macro_ov["nipa_eg_pct"])
    hy_oas_now = float(r_now["BAMLH0A0HYM2"])
    hy_oas_n27 = float(r_n27["BAMLH0A0HYM2"])
    hy_oas_o6 = float(r_o6["BAMLH0A0HYM2"])
    hy_oas_n20 = float(r_n20["BAMLH0A0HYM2"])

    def live_m6_metrics(m6_anchor: Dict, liv_lts_base: float, liv_lts_now: float) -> Dict:
        if is_baseline_day:
            return {
                "mar05_pct": round(float(m6_anchor["MaR_05_pct"]), 1),
                "es05_pct": round(float(m6_anchor["ES_05_pct"]), 1),
                "med_pct": round(float(m6_anchor["median_pct"]), 1),
                "opt_eq_wt_pct": round(float(m6_anchor["opt_eq_wt_pct"]), 1),
                "risk_pctl": round(float(m6_anchor["risk_pctl"]), 1),
            }
        # Evaluate QLP at Nov 27 anchor vs live today
        baa_n27 = 0.0080  # Oct 2026 BAA-AAA baseline
        q05_0, q50_0, mdd05_0 = eval_qlp_state(
            sim_models, liv_lts_base, float(r_n27["CAPE_mtm"]), 16.84,
            float(r_n27["sp500_log_ret_252d"]), float(r_n27["sp500_rvol_63d"]),
            float(r_n27["rf_10y_daily"]), 0.0059, baa_n27,
        )
        hy_delta = hy_oas_now - hy_oas_n27
        cred_now = max(0.003, float(macro_ov["baa_aaa_dec"]) + 0.0022 * hy_delta)
        q05_1, q50_1, mdd05_1 = eval_qlp_state(
            sim_models, liv_lts_now, float(r_now["CAPE_mtm"]), nipa_eg_now,
            float(r_now["sp500_log_ret_252d"]), float(r_now["sp500_rvol_63d"]),
            float(r_now["rf_10y_daily"]), float(macro_ov["term_spread_dec"]), cred_now,
        )
        mar05 = float(m6_anchor["MaR_05_pct"]) + (q05_1 - q05_0)
        med = float(m6_anchor["median_pct"]) + (q50_1 - q50_0)
        es05 = float(m6_anchor["ES_05_pct"]) + 1.25 * (q05_1 - q05_0)
        mdd05_base = float(m6_anchor.get("mdd_q05_pct", -30.5))
        mdd05 = mdd05_base + (mdd05_1 - mdd05_0)
        risk_score_0 = 0.55 * max(0.0, -float(m6_anchor["MaR_05_pct"])) + 0.45 * max(0.0, -mdd05_base)
        risk_score_1 = 0.55 * max(0.0, -mar05) + 0.45 * max(0.0, -mdd05)
        opt_wt = float(np.clip(float(m6_anchor["opt_eq_wt_pct"]) * (risk_score_0 / max(10.0, risk_score_1)), 30.0, 100.0))
        h_arr = np.asarray(sim_models["hist_mar05_sorted"], dtype=float)
        rpctl_0 = 100.0 * float(np.mean(h_arr >= float(m6_anchor["MaR_05_pct"])))
        rpctl_1 = 100.0 * float(np.mean(h_arr >= mar05))
        rpctl = float(np.clip(float(m6_anchor["risk_pctl"]) + (rpctl_1 - rpctl_0), 0.0, 99.9))
        return {
            "mar05_pct": round(mar05, 1),
            "es05_pct": round(es05, 1),
            "med_pct": round(med, 1),
            "opt_eq_wt_pct": round(opt_wt, 1),
            "risk_pctl": round(rpctl, 1),
        }

    liv_lts_26h1_deb = 100.0 * float(lv["LTS_12m"].iloc[-1]) * compute_small_n_lts_correction(
        [int(np.clip(round(float(lv["N_12m"].iloc[-1])), 5, 129))]
    )[int(np.clip(round(float(lv["N_12m"].iloc[-1])), 5, 129))]

    m6_ws_live = live_m6_metrics(m6_ws_base, 5.11, float(ws_cfg["harmonized_liv_lts_pct"]))
    m6_lv_live = live_m6_metrics(m6_lv_base, liv_lts_26h1_deb, liv_lts_26h1_deb)

    # Downsample 1990-today timeline: weekly Friday closes pre-2026-09 + exact daily 2026-09 -> today!
    d_valid = dd.dropna(subset=["API_PreShock", "API_Live"]).copy()
    d_wk = (
        d_valid[d_valid["date"] < pd.Timestamp("2026-09-01")]
        .set_index("date")
        .resample("W-FRI")
        .last()
        .dropna(subset=["API_PreShock"])
        .reset_index()
    )
    d_tail = d_valid[d_valid["date"] >= pd.Timestamp("2026-09-01")].copy()
    d_tl = pd.concat([d_wk, d_tail], ignore_index=True).sort_values("date").reset_index(drop=True)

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

    # Live 2024 -> today daily cross-asset panel (exact daily resolution!)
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

    # Historical Phase Diagram Episodes + Live Today
    sc_map = {r["episode"]: r for r in ap_res["crisis_peak_scorecard"]}
    phase_eps = [
        {"label": "2000-03 Dot-Com", "cape": sc_map["2000-03 Dot-Com Peak"]["cape"], "g": sc_map["2000-03 Dot-Com Peak"]["g_shiller_pct"], "rf": sc_map["2000-03 Dot-Com Peak"]["rf_10y"], "mdd": "-26.8% (12M) / -49% cycle", "cls": "crash"},
        {"label": "2001-03 Recession", "cape": 32.3, "g": -11.4, "rf": 4.89, "mdd": "-34% additional", "cls": "crash"},
        {"label": "2007-10 Pre-GFC", "cape": sc_map["2007-10 Pre-GFC Peak"]["cape"], "g": sc_map["2007-10 Pre-GFC Peak"]["g_shiller_pct"], "rf": sc_map["2007-10 Pre-GFC Peak"]["rf_10y"], "mdd": "-37.1% (12M) / -57% cycle", "cls": "crash"},
        {"label": "2018-09 Fed QT", "cape": sc_map["2018-09 Fed QT Peak"]["cape"], "g": sc_map["2018-09 Fed QT Peak"]["g_shiller_pct"], "rf": sc_map["2018-09 Fed QT Peak"]["rf_10y"], "mdd": "-19.8% V-bottom", "cls": "warn"},
        {"label": "2021-06 Boom (Placebo)", "cape": sc_map["2021-06 Benign Boom (Placebo)"]["cape"], "g": sc_map["2021-06 Benign Boom (Placebo)"]["g_shiller_pct"], "rf": sc_map["2021-06 Benign Boom (Placebo)"]["rf_10y"], "mdd": "+13% to Dec peak (Regime I)", "cls": "benign"},
        {"label": "2025-02 Pre-Tariff", "cape": sc_map["2025-02 Pre-Tariff Peak"]["cape"], "g": sc_map["2025-02 Pre-Tariff Peak"]["g_shiller_pct"], "rf": sc_map["2025-02 Pre-Tariff Peak"]["rf_10y"], "mdd": "-18.9% Tariff Crash", "cls": "warn"},
        {"label": "2026-10-06 ATH", "cape": round(o6_ws["cape"], 2), "g": round(o6_ws["g_shiller_pct"], 2), "rf": round(o6_ws["rf_10y"], 3), "mdd": "-11.6% Leg-1 Breach", "cls": "live_peak"},
        {"label": f"{as_of_str} Live", "cape": round(now_ws["cape"], 2), "g": round(now_ws["g_shiller_pct"], 2), "rf": round(now_ws["rf_10y"], 3), "mdd": "Live Daily Regime Monitor", "cls": "live_now"},
    ]

    # 5 DYNAMIC Real-Time Monitoring Triggers (100% computed from latest trading day!)
    hy_bp_o6 = int(round((hy_oas_now - hy_oas_o6) * 100))
    hy_pctl = float(r_now["p_HYOAS_3y"])
    hy_status = "GREEN" if hy_oas_now < 3.30 else ("RED" if (hy_oas_now >= 3.75 or hy_oas_now > hy_oas_n20) else "AMBER")
    hy_note_tag = "NEW WIDE" if hy_oas_now >= hy_oas_n20 else ("TIGHTENING" if hy_oas_now < 3.55 else "ELEVATED")

    skew_now = float(r_now["skew"])
    skew_pctl = float(r_now["p_SKEW_exp"])
    vrp_now = float(r_now["vrp_21d_vol_pts"])
    vrp_pctl_low = 100.0 - float(r_now["p_negVRP_exp"])
    rvol21_now = 100.0 * float(r_now["sp500_rvol_21d"])
    vix_now = float(r_now["vix"])
    skew_chg_n20 = skew_now - float(r_n20["skew"])
    vol_status = "GREEN" if (skew_now < 135.0 and vrp_now > 2.0) else ("RED" if (skew_now >= 145.0 or vrp_now <= -5.0) else "AMBER")

    tnx_now = float(r_now["rf_10y_daily"])
    ecy_now = now_ws["ecy_pct"]
    rate_status = "GREEN" if tnx_now < 4.50 else ("RED" if tnx_now >= 5.25 else "AMBER")

    nipa_margin = nipa_eg_now - now_ws["g_star_pct"]
    shiller_margin = now_ws["safety_margin_shiller"]
    eg_status = "RED" if (nipa_margin < 0.0 or shiller_margin < 0.0) else ("GREEN" if (nipa_margin >= 10.0 and shiller_margin >= 10.0) else "AMBER")

    rsp_now = float(r_now["rsp_spy_ratio"])
    rsp_chg_o6 = 100.0 * (rsp_now / float(r_o6["rsp_spy_ratio"]) - 1.0)
    rsp_rot_pctl = 100.0 - float(r_now["p_neg_RSP_SPY_3y"])
    cftc_am_now = float(r_now["am_net_pct_oi"])
    cftc_z_now = float(r_now["am_z156w"]) if pd.notna(r_now["am_z156w"]) else -0.45
    cftc_exp_pctl = float(r_now["p_CFTC_AM_exp"])
    p2_o6 = o6_ws["p2"]
    p2_now = now_ws["p2"]
    breadth_status = "GREEN" if (rsp_chg_o6 >= 5.0 and cftc_z_now <= 0.0) else ("RED" if (rsp_chg_o6 <= 0.0 and cftc_am_now >= 46.0) else "AMBER")

    triggers = [
        {
            "indicator": "US High Yield OAS (Credit Non-Confirmation)",
            "live_value": f"{hy_oas_now:.2f}% ({hy_note_tag}, {hy_bp_o6:+d} bp vs Oct 6)",
            "status": hy_status,
            "threshold_safe": "< 3.30% (Credit confirms equity bounce)",
            "threshold_danger": "> 4.25% (Systemic funding stress / Bear Leg 2)",
            "detail": f"FRED latest ({feed_status['fred']['hy_oas_date']}); {hy_pctl:.1f}th 3Y pctl vs Nov 20 SPX trough ({hy_oas_n20:.2f}%).",
        },
        {
            "indicator": "CBOE SKEW & 21D Variance Risk Premium",
            "live_value": f"SKEW {skew_now:.2f} ({skew_pctl:.1f}th) | VRP {vrp_now:+.2f} pts ({vrp_pctl_low:.1f}th)",
            "status": vol_status,
            "threshold_safe": "SKEW < 135 & VRP > +2.0 pts",
            "threshold_danger": "SKEW > 145 & VRP < -5.0 pts (Unpurged vol inversion)",
            "detail": f"SKEW {skew_chg_n20:+.1f} pts vs Nov 20 trough; 21D realized vol ({rvol21_now:.1f}%) vs VIX ({vix_now:.2f}).",
        },
        {
            "indicator": "10Y Treasury Yield & Excess CAPE Yield (ECY)",
            "live_value": f"10Y {tnx_now:.3f}% | MTM ECY {ecy_now:.2f}% ({100.0 - float(r_now['p_negECY']):.1f}th)",
            "status": rate_status,
            "threshold_safe": "10Y < 4.50% (Lowers g* below +4%)",
            "threshold_danger": "10Y > 5.25% (Pushes g* above +15%, kills buffer)",
            "detail": "Each +100 bp on 10Y raises critical earnings hurdle g* by +4.23 pp (Proposition 4 duration effect).",
        },
        {
            "indicator": "Earnings Continuity vs. Dynamic Hurdle g*",
            "live_value": f"Shiller +{now_ws['g_shiller_pct']:.1f}% / NIPA +{nipa_eg_now:.1f}% vs. g* = {now_ws['g_star_pct']:+.1f}%",
            "status": eg_status,
            "threshold_safe": "2027 EPS Growth >= +15% (Margin > +4 pp)",
            "threshold_danger": f"2027 EPS Growth < {now_ws['g_star_pct']:+.1f}% (Breaches g* -> Regime III)",
            "detail": "145-yr history: CAPE >= 30 booming earnings decelerate <5% in 72.2% of windows, triggering a -15.1 pp cliff (p=0.004).",
        },
        {
            "indicator": "Breadth Rotation & CFTC Dry-Powder Reset",
            "live_value": f"RSP/SPY {rsp_chg_o6:+.2f}% ({rsp_rot_pctl:.1f}th) | CFTC 3Y z = {cftc_z_now:+.2f} (Exp. {cftc_exp_pctl:.1f}th)",
            "status": breadth_status,
            "threshold_safe": "Breadth holds & CFTC stays reset (<35% OI)",
            "threshold_danger": "RSP/SPY gives back >5% & CFTC re-crowds >46% OI",
            "detail": f"Pillar-2 crowding shifted {p2_o6:.1f} -> {p2_now:.1f} ({p2_now - p2_o6:+.1f} pts); CFTC AM Net {cftc_am_now:.2f}% OI ({feed_status['cftc']['latest_report_date']}).",
        },
    ]

    ca_notes = {
        "hy_oas": f"{hy_oas_now:.2f}% ({hy_note_tag}, {hy_bp_o6:+d} bp vs Oct 6; {hy_pctl:.1f}th 3Y pctl)",
        "skew": f"{skew_now:.2f} ({skew_chg_n20:+.1f} pts vs Nov 20; {skew_pctl:.1f}th pctl)",
        "vrp": f"{vrp_now:+.2f} pts ({vrp_pctl_low:.1f}th pctl; rvol {rvol21_now:.1f}% vs VIX {vix_now:.2f})",
        "rsp_spy": f"{rsp_now:.4f} ({rsp_chg_o6:+.2f}% vs Oct 6; {rsp_rot_pctl:.1f}th breadth rotation)",
        "vix": f"{vix_now:.2f} (Nov 20 peak 35.89; Oct 6 ATH 15.01)",
    }

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    e10_denom_latest = float(r_now["E10_denom"])

    payload = {
        "meta": {
            "as_of_date": as_of_str,
            "as_of_short": as_of_short,
            "as_of_nice": as_of_nice,
            "updated_utc": now_utc,
            "spx_close": round(float(r_now["sp500_close"]), 2),
            "spx_oct06": round(float(r_o6["sp500_close"]), 2),
            "spx_nov20": round(float(r_n20["sp500_close"]), 2),
            "e10_denom": round(e10_denom_latest, 4),
            "rvol_63d": round(100.0 * float(r_now["sp500_rvol_63d"]), 2),
            "baa10y": round(float(r_now["BAA10Y"]), 2),
            "hy_oas_now": round(hy_oas_now, 2),
            "tnx_now": round(tnx_now, 3),
            "nipa_eg_now": round(nipa_eg_now, 2),
            "shiller_eg_now": round(now_ws["g_shiller_pct"], 2),
            "cape_now": round(now_ws["cape"], 2),
            "ws_config": ws_cfg,
            "feed_status": {
                "yfinance_latest": feed_status["yfinance"]["latest_date"],
                "fred_hy_oas_latest": feed_status["fred"]["hy_oas_date"],
                "cftc_latest": feed_status["cftc"]["latest_report_date"],
                "shiller_latest": feed_status["shiller"]["latest_month"],
            },
        },
        "live_modes": {
            "ws_harmonized": {
                "label": "Harmonized WS Scale (Primary)",
                "api_live": round(now_ws["api_live"], 1),
                "api_pre": round(now_ws["api_pre"], 1),
                "dpr_pre": round(now_ws["dpr_pre"], 1),
                "api_pre_oct06": round(o6_ws["api_pre"], 1),
                "dpr_pre_oct06": round(o6_ws["dpr_pre"], 1),
                "purged_pct": round(purged_ws, 1),
                "unpurged_pct": round(unpurged_ws, 1),
                "p1": round(now_ws["p1"], 1),
                "p2": round(now_ws["p2"], 1),
                "p3": round(now_ws["p3"], 1),
                "p1_delta": round(now_ws["p1"] - o6_ws["p1"], 1),
                "p2_delta": round(now_ws["p2"] - o6_ws["p2"], 1),
                "g_star_pct": round(now_ws["g_star_pct"], 1),
                "safety_margin_shiller": round(now_ws["safety_margin_shiller"], 1),
                "safety_margin_nipa": round(nipa_eg_now - now_ws["g_star_pct"], 1),
                **m6_ws_live,
            },
            "native_livingston": {
                "label": "Native Livingston 2026:H1 Debiased",
                "api_live": round(now_lv["api_live"], 1),
                "api_pre": round(now_lv["api_pre"], 1),
                "dpr_pre": round(now_lv["dpr_pre"], 1),
                "api_pre_oct06": round(o6_lv["api_pre"], 1),
                "dpr_pre_oct06": round(o6_lv["dpr_pre"], 1),
                "purged_pct": round(purged_lv, 1),
                "unpurged_pct": round(unpurged_lv, 1),
                "p1": round(now_lv["p1"], 1),
                "p2": round(now_lv["p2"], 1),
                "p3": round(now_lv["p3"], 1),
                "p1_delta": round(now_lv["p1"] - o6_lv["p1"], 1),
                "p2_delta": round(now_lv["p2"] - o6_lv["p2"], 1),
                "g_star_pct": round(now_lv["g_star_pct"], 1),
                "safety_margin_shiller": round(now_lv["safety_margin_shiller"], 1),
                "safety_margin_nipa": round(nipa_eg_now - now_lv["g_star_pct"], 1),
                **m6_lv_live,
            },
        },
        "triggers": triggers,
        "ca_notes": ca_notes,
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
            {"date": as_of_str, "label": as_of_short, "color": "#38bdf8", "dx": -8, "dy": 18},
        ],
    }

    # Content hash excludes volatile updated_utc so --only-if-changed skips holiday/no-change commits cleanly!
    hash_obj = {
        "as_of_date": as_of_str,
        "spx_close": payload["meta"]["spx_close"],
        "hy_oas_now": payload["meta"]["hy_oas_now"],
        "tnx_now": payload["meta"]["tnx_now"],
        "feed_status": payload["meta"]["feed_status"],
        "ws_config": payload["meta"]["ws_config"],
        "live_modes": payload["live_modes"],
        "triggers": payload["triggers"],
    }
    content_hash = hashlib.sha256(json.dumps(hash_obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    live_status = {
        "as_of_date": as_of_str,
        "updated_utc": now_utc,
        "content_hash": content_hash,
        "spx_close": payload["meta"]["spx_close"],
        "cape_mtm": payload["meta"]["cape_now"],
        "tnx_10y": payload["meta"]["tnx_now"],
        "hy_oas_pct": payload["meta"]["hy_oas_now"],
        "ws_harmonized": payload["live_modes"]["ws_harmonized"],
        "native_livingston": payload["live_modes"]["native_livingston"],
        "feed_status": payload["meta"]["feed_status"],
        "trigger_signals": {t["indicator"]: t["status"] for t in triggers},
    }

    return payload, live_status


# =============================================================================
# 6. GENERATE 100% SELF-CONTAINED ZERO-CDN INSTITUTIONAL HTML/CSS/JS DASHBOARD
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

  .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 16px; }
  .grid-2-eq { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }
  @media (max-width: 1180px) { .grid-4 { grid-template-columns: repeat(2, 1fr); } .grid-2-eq { grid-template-columns: 1fr; } }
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

  .gauge-card { display: flex; flex-direction: column; align-items: center; text-align: center; position: relative; }
  .gauge-label { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 4px; }
  .gauge-svg { width: 196px; height: 114px; overflow: visible; }
  .gauge-meta { font-size: 11px; color: var(--muted); margin-top: 6px; width: 100%; }
  .mini-bars { width: 100%; margin-top: 8px; display: flex; flex-direction: column; gap: 4px; }
  .mini-row { display: flex; align-items: center; gap: 6px; font-size: 10.5px; color: var(--muted); }
  .mini-track { flex: 1; height: 6px; background: #1e293b; border-radius: 4px; overflow: hidden; }
  .mini-fill { height: 100%; border-radius: 4px; transition: width 0.35s ease; }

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
        <span class="dot amber" id="hdr-regime-dot"></span>
        <span id="hdr-regime-txt">REGIME II: AIR-POCKET TUG-OF-WAR</span>
      </div>
    </div>
  </div>

  <!-- CONFIG / AUTO-SYNC BANNER -->
  <div class="banner-note" id="cfg-banner">
    <span id="cfg-banner-text"></span>
    <span class="mono" style="color:#cbd5e1" id="sync-banner-meta"></span>
  </div>

  <!-- PANEL 1: TOP COMMAND CENTER (4 GAUGES) -->
  <div class="grid-4">
    <div class="card gauge-card">
      <div class="gauge-label">Live Air-Pocket Index (API<sub>Live</sub>)</div>
      <svg class="gauge-svg" id="g-api-live" viewBox="0 0 200 118"></svg>
      <div class="gauge-meta" id="gm-api-live"></div>
      <div class="mini-bars" id="mb-pillars"></div>
    </div>
    <div class="card gauge-card">
      <div class="gauge-label">Dry-Powder Reserve (DPR<sub>Pre</sub>)</div>
      <svg class="gauge-svg" id="g-dpr" viewBox="0 0 200 118"></svg>
      <div class="gauge-meta" id="gm-dpr"></div>
    </div>
    <div class="card gauge-card">
      <div class="gauge-label">Leg-1 Air-Pocket Purge (Oct 6 &rarr; Live)</div>
      <svg class="gauge-svg" id="g-purge" viewBox="0 0 200 118"></svg>
      <div class="gauge-meta" id="gm-purge"></div>
    </div>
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
          <th style="width:24%">Live <span id="trig-asof-hdr"></span> Reading</th>
          <th style="width:8%">Signal</th>
          <th style="width:22%">Green Confirm / Red Danger</th>
          <th style="width:24%">Diagnostic Interpretation</th>
        </tr>
      </thead>
      <tbody id="triggers-body"></tbody>
    </table>
  </div>

  <!-- PANEL 2: HISTORICAL CRISIS TIMELINE (1990-LIVE) -->
  <div class="card" style="margin-bottom:16px;">
    <div class="card-head">
      <div>
        <div class="card-title">Panel 2 &bull; Strictly Causal Historical Air-Pocket Index &amp; Dry-Powder Reserve Timeline (1990&ndash;<span id="tl-asof-hdr"></span>)</div>
        <div class="card-sub">Hover anywhere for exact date, CAPE, 10Y yield, API<sub>PreShock</sub>, API<sub>Live</sub>, DPR, and Proposition 4 critical earnings hurdle g*</div>
      </div>
      <div class="seg-btn-group" id="tl-zoom">
        <button class="seg-btn active" data-start="1990-01-01">All (1990&ndash;Live)</button>
        <button class="seg-btn" data-start="1998-01-01" data-end="2010-12-31">2000s Crises</button>
        <button class="seg-btn" data-start="2018-01-01">2018&ndash;Live</button>
        <button class="seg-btn" data-start="2024-01-01">2024&ndash;Live</button>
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
    <div class="card">
      <div class="card-head">
        <div>
          <div class="card-title">Panel 3 &bull; Live Cross-Asset Divergence (2024&ndash;<span id="ca-asof-hdr"></span>)</div>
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
        <div class="card-sub">Recalculates exact conditional 12M return density, MaR-5%, ES-5%, g*, Regime I/II/III, and optimal equity allocation in real time</div>
      </div>
      <div class="preset-row" style="margin-bottom:0">
        <button class="preset-btn" id="btn-preset-base" onclick="applyPreset('base')">Live Base</button>
        <button class="preset-btn" onclick="applyPreset('ai')" style="border-color:#10b981;color:#6ee7b7">Scen A: AI Supercycle</button>
        <button class="preset-btn" onclick="applyPreset('cool')" style="border-color:#f59e0b;color:#fcd34d">Scen B: Growth Cooling</button>
        <button class="preset-btn" onclick="applyPreset('stall')" style="border-color:#f43f5e;color:#fda4af">Scen C: Stall + Rate Spike</button>
      </div>
    </div>

    <div class="sim-grid">
      <div>
        <div class="slider-group">
          <div class="slider-hdr"><span>10-Year Treasury Yield (r<sub>f</sub>)</span><span class="val mono" id="sv-rf">--</span></div>
          <input type="range" id="sl-rf" min="3.00" max="6.50" step="0.02" value="4.94">
        </div>
        <div class="slider-group">
          <div class="slider-hdr"><span>2027 Nominal Earnings Growth (g)</span><span class="val mono" id="sv-eg">--</span></div>
          <input type="range" id="sl-eg" min="-10.0" max="30.0" step="0.1" value="16.8">
        </div>
        <div class="slider-group">
          <div class="slider-hdr"><span>2027 Wall Street Target LTS (Raw)</span><span class="val mono" id="sv-lts">--</span></div>
          <input type="range" id="sl-lts" min="2.00" max="14.00" step="0.01" value="3.07">
        </div>
        <div class="slider-group">
          <div class="slider-hdr"><span>US High Yield OAS Spread</span><span class="val mono" id="sv-hy">--</span></div>
          <input type="range" id="sl-hy" min="2.20" max="8.00" step="0.01" value="3.77">
        </div>
        <div class="slider-group">
          <div class="slider-hdr"><span>S&amp;P 500 Level (Implied MTM CAPE)</span><span class="val mono" id="sv-spx">--</span></div>
          <input type="range" id="sl-spx" min="5000" max="9500" step="1" value="7297">
        </div>
        <div style="background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:10px 12px;font-size:11px;color:#94a3b8;">
          <strong style="color:#f8fafc">Actionable Portfolio Rule (1980&ndash;2025 OOS Validated):</strong><br>
          OOS-winning M6 Ensemble cuts 45-yr MaxDD from <span class="mono">-40.1%</span> to <span class="mono">-27.3%</span> (<span class="mono">+138 bp</span> CRRA &Delta;CEQ<sub>5</sub> vs. B&amp;H) by staying long core equities while trimming size and adding convex put spreads whenever <span class="mono">MaR<sub>0.05</sub></span> breaches <span class="mono">-20%</span> or <span class="mono">g &lt; g*</span>. Never short into positive median drift.
        </div>
      </div>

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

  <div class="footer" id="footer-meta"></div>
</div>

<script>
const DATA = __DASHBOARD_JSON_PAYLOAD__;

let currentMode = "ws_harmonized";
let tlRange = { start: "1990-01-01", end: "2099-01-01" };
let caMetric = "hy_oas";

// =========================================================================
// SVG GAUGE BUILDER
// =========================================================================
function drawGauge(svgId, value, minV, maxV, displayTxt, subTxt, color) {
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
  document.getElementById("trig-asof-hdr").textContent = meta.as_of_nice;
  document.getElementById("tl-asof-hdr").textContent = meta.as_of_nice;
  document.getElementById("ca-asof-hdr").textContent = meta.as_of_nice;
  document.getElementById("btn-preset-base").textContent = `${meta.as_of_short} Base`;

  // Dynamic top regime pill
  const pill = document.getElementById("hdr-regime-pill");
  const dot = document.getElementById("hdr-regime-dot");
  const rtxt = document.getElementById("hdr-regime-txt");
  pill.className = "pill";
  dot.className = "dot";
  if (m.safety_margin_nipa < 0 || m.safety_margin_shiller < 0) {
    pill.classList.add("regime3"); dot.classList.add("red");
    rtxt.textContent = "REGIME III: STRUCTURAL CRASH RISK (g < g*)";
  } else if (m.safety_margin_nipa < 22 && meta.cape_now >= 26) {
    pill.classList.add("regime2"); dot.classList.add("amber");
    rtxt.textContent = "REGIME II: AIR-POCKET TUG-OF-WAR";
  } else {
    pill.classList.add("regime1"); dot.classList.add("green");
    rtxt.textContent = "REGIME I: BENIGN EXPANSION";
  }

  const bn = document.getElementById("cfg-banner");
  document.getElementById("cfg-banner-text").textContent = (meta.ws_config.is_live_2027 ? "LIVE 2027: " : "CAVEAT: ") + meta.ws_config.banner;
  document.getElementById("sync-banner-meta").innerHTML =
    `Auto-Sync Mon&ndash;Fri (GitHub Actions) &bull; Updated: <strong>${meta.updated_utc}</strong>`;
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
  document.getElementById("gm-dpr").innerHTML = `Danger Zone: <span class="mono">&le; 20%</span> dry powder<br>Live: <strong style="color:${dprCol}">${m.dpr_pre <= 25 ? "Tight / Vulnerable" : "Moderate Cushion"}</strong>`;

  const pCol = m.purged_pct >= 60 ? "#10b981" : (m.purged_pct >= 35 ? "#f59e0b" : "#f43f5e");
  drawGauge("g-purge", m.purged_pct, 0, 100, m.purged_pct.toFixed(1) + "%", `${m.unpurged_pct.toFixed(1)}% STILL UNPURGED`, pCol);
  const p2Txt = `${m.p2_delta >= 0 ? "+" : ""}${m.p2_delta.toFixed(1)} pts`;
  const p1Txt = `${m.p1_delta >= 0 ? "+" : ""}${m.p1_delta.toFixed(1)} pts`;
  document.getElementById("gm-purge").innerHTML = `P2 Positioning shift: <strong class="mono" style="color:${m.p2_delta <= -15 ? '#6ee7b7' : '#fcd34d'}">${p2Txt}</strong><br>P1 Valuation shift: <strong class="mono" style="color:${m.p1_delta <= -10 ? '#6ee7b7' : '#fda4af'}">${p1Txt}</strong>`;

  const mCol = m.safety_margin_nipa >= 8 ? "#10b981" : (m.safety_margin_nipa >= 0 ? "#f59e0b" : "#f43f5e");
  drawGauge("g-margin", m.safety_margin_shiller, -20, 40, (m.safety_margin_shiller >= 0 ? "+" : "") + m.safety_margin_shiller.toFixed(1) + "pp", `g* ${m.g_star_pct >= 0 ? "+" : ""}${m.g_star_pct.toFixed(1)}% | NIPA ${m.safety_margin_nipa >= 0 ? "+" : ""}${m.safety_margin_nipa.toFixed(1)}pp`, mCol);
  document.getElementById("gm-margin").innerHTML = `M6 Opt. Equity Wt: <strong class="mono" style="color:#38bdf8">${m.opt_eq_wt_pct.toFixed(1)}%</strong> (${m.risk_pctl.toFixed(1)}th risk)<br>M6 MaR-5%: <strong class="mono" style="color:#fda4af">${m.mar05_pct.toFixed(1)}%</strong> | Med <strong class="mono" style="color:#6ee7b7">${m.med_pct >= 0 ? "+" : ""}${m.med_pct.toFixed(1)}%</strong>`;

  const ph = DATA.precursor_highlights;
  document.getElementById("precursor-proof-badge").innerHTML =
    `70Y Core: <strong style="color:#f8fafc">${ph.core_70y_mean_diff}pp</strong> Mean (p=${ph.core_70y_mean_p}), <strong style="color:#fda4af">${ph.core_70y_mar_diff}pp</strong> MaR5 (p=${ph.core_70y_mar_p}) &nbsp;|&nbsp; ` +
    `CFTC Era AUC: <strong style="color:#38bdf8">${ph.cftc_auc}</strong> vs CAPE ${ph.cftc_cape_auc} (p=${ph.cftc_auc_p}), MaR5 <strong style="color:#fda4af">${ph.cftc_mar_diff}pp</strong> (p=${ph.cftc_mar_p})`;

  document.getElementById("triggers-body").innerHTML = DATA.triggers.map(t => `
    <tr>
      <td><strong style="color:#f1f5f9">${t.indicator}</strong></td>
      <td class="mono" style="color:#e2e8f0">${t.live_value}</td>
      <td><span class="badge ${t.status}">${t.status}</span></td>
      <td style="font-size:11px"><span style="color:#6ee7b7">&bull; ${t.threshold_safe}</span><br><span style="color:#fda4af">&bull; ${t.threshold_danger}</span></td>
      <td style="color:#94a3b8;font-size:11px">${t.detail}</td>
    </tr>
  `).join("");

  const fs = meta.feed_status;
  document.getElementById("footer-meta").innerHTML =
    `Self-Contained Quantitative Terminal &bull; Zero External Dependencies &bull; ` +
    `Live Market Close: <span class="mono">${fs.yfinance_latest}</span> | FRED HY OAS: <span class="mono">${fs.fred_hy_oas_latest}</span> | ` +
    `CFTC TFF: <span class="mono">${fs.cftc_latest}</span> | Shiller IE: <span class="mono">${fs.shiller_latest}</span> &bull; ` +
    `Auto-Synced via GitHub Actions (${meta.updated_utc}) &bull; Paper PDF remains anchored to Nov 27, 2026 benchmark.`;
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
// PANEL 2: INTERACTIVE HISTORICAL TIMELINE (1990-LIVE)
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
  ctx.fillStyle = "rgba(244,63,94,0.10)";
  ctx.fillRect(pad.l, yOf(100), pw, yOf(80) - yOf(100));

  ctx.strokeStyle = "rgba(148,163,184,0.14)";
  ctx.lineWidth = 1;
  ctx.font = "10.5px SF Mono, Menlo, monospace";
  for (let v = 0; v <= 100; v += 20) {
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.textAlign = "right"; ctx.fillText(v, pad.l - 7, y + 3);
    ctx.fillStyle = "#10b981"; ctx.textAlign = "left"; ctx.fillText((100 - v) + "%", W - pad.r + 7, y + 3);
  }
  ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = "rgba(244,63,94,0.65)";
  ctx.beginPath(); ctx.moveTo(pad.l, yOf(80)); ctx.lineTo(W - pad.r, yOf(80)); ctx.stroke();
  ctx.restore();

  const bears = [["2000-03-24","2002-10-09"],["2007-10-09","2009-03-09"],["2020-02-19","2020-03-23"],["2022-01-03","2022-10-12"],["2025-02-19","2025-04-08"]];
  ctx.fillStyle = "rgba(148,163,184,0.12)";
  bears.forEach(([b0, b1]) => {
    let k0 = idxs.findIndex(i => tl.dates[i] >= b0);
    let k1 = idxs.findIndex(i => tl.dates[i] >= b1);
    if (k0 < 0 && tl.dates[idxs[0]] > b0 && tl.dates[idxs[0]] < b1) k0 = 0;
    if (k1 < 0 && tl.dates[idxs[n - 1]] > b0) k1 = n - 1;
    if (k0 >= 0 && k1 > k0) ctx.fillRect(xOf(k0), pad.t, xOf(k1) - xOf(k0), ph);
  });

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

  ctx.fillStyle = "#94a3b8"; ctx.textAlign = "center"; ctx.font = "10px SF Mono, Menlo, monospace";
  const step = Math.max(1, Math.floor(n / 8));
  for (let k = 0; k < n; k += step) {
    ctx.fillText(tl.dates[idxs[k]].slice(0, 7), xOf(k), H - 10);
  }
  ctx.fillStyle = "#38bdf8"; ctx.textAlign = "left"; ctx.fillText("API (Left, 0-100) — Blue: PreShock | Red: Live", pad.l, 13);
  ctx.fillStyle = "#10b981"; ctx.textAlign = "right"; ctx.fillText("Dry-Powder Reserve DPR (Right)", W - pad.r, 13);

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
// PANEL 3: LIVE CROSS-ASSET DIVERGENCE (2024-LIVE)
// =========================================================================
let caCache = null;
const CA_META = {
  hy_oas: { name: "US HY OAS (%)", color: "#f43f5e", note: DATA.ca_notes.hy_oas },
  skew:   { name: "CBOE SKEW", color: "#f59e0b", note: DATA.ca_notes.skew },
  vrp:    { name: "21D VRP (Vol Pts)", color: "#a78bfa", note: DATA.ca_notes.vrp },
  rsp_spy:{ name: "RSP / SPY Ratio", color: "#10b981", note: DATA.ca_notes.rsp_spy },
  vix:    { name: "CBOE VIX", color: "#fb7185", note: DATA.ca_notes.vix },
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

  ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 1.9; ctx.beginPath();
  d.spx.forEach((v, k) => { const x = xOf(k), y = ySpx(v); if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
  ctx.stroke();

  ctx.strokeStyle = meta.color; ctx.lineWidth = 1.65; ctx.beginPath();
  let started = false;
  arr2.forEach((v, k) => {
    if (v === null) return;
    const x = xOf(k), y = y2(v);
    if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.fillStyle = "#94a3b8"; ctx.textAlign = "center";
  const st = Math.max(1, Math.floor(n / 6));
  for (let k = 0; k < n; k += st) ctx.fillText(d.dates[k].slice(0, 7), xOf(k), H - 9);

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
// EXACT PROPOSITION 4 BILINEAR INTERPOLATOR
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
// PANEL 4: DYNAMIC (CAPE, g) PHASE DIAGRAM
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

  const cs = [];
  for (let c = cMin; c <= cMax; c += 0.5) cs.push(c);
  const gsCurve = cs.map(c => evalProp4(c, simState.rf, simState.apiPre).gStarPct);
  const gBenCurve = cs.map(c => evalProp4(c, simState.rf, simState.apiPre).gStarPct + 22.0);

  ctx.fillStyle = "rgba(244,63,94,0.16)";
  ctx.beginPath();
  ctx.moveTo(xOf(cs[0]), yOf(gMin));
  cs.forEach((c, i) => ctx.lineTo(xOf(c), yOf(Math.max(gMin, Math.min(gMax, gsCurve[i])))));
  ctx.lineTo(xOf(cs[cs.length - 1]), yOf(gMin));
  ctx.closePath(); ctx.fill();

  ctx.fillStyle = "rgba(245,158,11,0.11)";
  ctx.beginPath();
  cs.forEach((c, i) => { const y = yOf(Math.max(gMin, Math.min(gMax, gsCurve[i]))); if (i === 0) ctx.moveTo(xOf(c), y); else ctx.lineTo(xOf(c), y); });
  for (let i = cs.length - 1; i >= 0; i--) ctx.lineTo(xOf(cs[i]), yOf(Math.max(gMin, Math.min(gMax, gBenCurve[i]))));
  ctx.closePath(); ctx.fill();

  ctx.fillStyle = "rgba(16,185,129,0.10)";
  ctx.beginPath();
  cs.forEach((c, i) => { const y = yOf(Math.max(gMin, Math.min(gMax, gBenCurve[i]))); if (i === 0) ctx.moveTo(xOf(c), y); else ctx.lineTo(xOf(c), y); });
  ctx.lineTo(xOf(cs[cs.length - 1]), yOf(gMax));
  ctx.lineTo(xOf(cs[0]), yOf(gMax));
  ctx.closePath(); ctx.fill();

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

  ctx.strokeStyle = "#f43f5e"; ctx.lineWidth = 2.2; ctx.beginPath();
  cs.forEach((c, i) => {
    const y = yOf(Math.max(gMin, Math.min(gMax, gsCurve[i])));
    if (i === 0) ctx.moveTo(xOf(c), y); else ctx.lineTo(xOf(c), y);
  });
  ctx.stroke();

  ctx.font = "700 10.5px -apple-system, sans-serif";
  ctx.textAlign = "left"; ctx.fillStyle = "rgba(110,231,183,0.85)"; ctx.fillText("REGIME I: BENIGN EXPANSION", pad.l + 10, pad.t + 16);
  ctx.fillStyle = "rgba(252,211,77,0.85)"; ctx.fillText("REGIME II: AIR-POCKET TUG-OF-WAR", pad.l + 10, yOf(24));
  ctx.textAlign = "right"; ctx.fillStyle = "rgba(253,164,175,0.90)"; ctx.fillText("REGIME III: STRUCTURAL CRASH (g < g*)", W - pad.r - 10, H - pad.b - 10);

  phasePts = [];
  const cMap = { crash: "#f43f5e", warn: "#f59e0b", benign: "#10b981", live_peak: "#fb7185", live_now: "#38bdf8" };
  const epOff = {
    "2000-03 Dot-Com":        { dx: -6, dy: -8, align: "right" },
    "2001-03 Recession":      { dx:  7, dy:  3, align: "left" },
    "2007-10 Pre-GFC":        { dx:  7, dy:  3, align: "left" },
    "2018-09 Fed QT":         { dx: -7, dy:  3, align: "right" },
    "2021-06 Boom (Placebo)": { dx:  7, dy:  3, align: "left" },
    "2025-02 Pre-Tariff":     { dx:  7, dy:  4, align: "left" },
    "2026-10-06 ATH":         { dx:  7, dy: -7, align: "left" },
  };
  ctx.font = "600 9.5px -apple-system, sans-serif";
  DATA.phase_episodes.forEach(ep => {
    const x = xOf(Math.max(cMin, Math.min(cMax, ep.cape)));
    const y = yOf(Math.max(gMin, Math.min(gMax, ep.g)));
    phasePts.push({ ...ep, x, y });
    ctx.fillStyle = cMap[ep.cls] || "#cbd5e1";
    ctx.beginPath(); ctx.arc(x, y, ep.cls.startsWith("live") ? 5.2 : 4.1, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#0b1120"; ctx.lineWidth = 1.2; ctx.stroke();
    const of = ep.cls === "live_now" ? { dx: -7, dy: -9, align: "right" } : (epOff[ep.label] || { dx: 7, dy: 3, align: "left" });
    ctx.fillStyle = cMap[ep.cls]; ctx.textAlign = of.align;
    ctx.fillText(ep.label, x + of.dx, y + of.dy);
  });

  const sx = xOf(Math.max(cMin, Math.min(cMax, simState.cape)));
  const sy = yOf(Math.max(gMin, Math.min(gMax, simState.eg)));
  ctx.strokeStyle = "#f8fafc"; ctx.lineWidth = 1.8;
  ctx.beginPath(); ctx.arc(sx, sy, 8.5, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = "#38bdf8"; ctx.beginPath(); ctx.arc(sx, sy, 4.2, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "#f8fafc"; ctx.font = "700 9.8px SF Mono, monospace"; ctx.textAlign = sx > W - 110 ? "right" : "left";
  ctx.fillText("WHAT-IF", sx + (sx > W - 110 ? -12 : 12), sy + 14);
}

// =========================================================================
// PANEL 5: REAL-TIME QUANTILE + ASYMMETRIC DENSITY SIMULATOR
// =========================================================================
function runSimulator() {
  const rf = parseFloat(document.getElementById("sl-rf").value);
  const eg = parseFloat(document.getElementById("sl-eg").value);
  const rawLts = parseFloat(document.getElementById("sl-lts").value);
  const hyOas = parseFloat(document.getElementById("sl-hy").value);
  const spx = parseFloat(document.getElementById("sl-spx").value);

  const cape = spx / DATA.meta.e10_denom;
  const zWs = (-rawLts - (-6.28)) / 2.82;
  const livLts = Math.max(2.5, Math.min(22.0, 9.33 - 3.70 * zWs));
  const sm = DATA.sim_models;
  const ltcPp = -livLts;
  const ltcZ = (ltcPp - sm.mu_ltc_pp) / sm.sd_ltc_pp;
  const hc75 = cape >= 22.8 ? 1.0 : 0.0;
  const egC = (eg / 100.0) - 0.07;
  const hyStress = hyOas - DATA.meta.hy_oas_now;
  const gs10Dec = rf / 100.0;
  const credDec = Math.max(0.003, sm.baa_aaa_dec_now + 0.0022 * hyStress);
  const rvolDec = Math.max(0.10, sm.rvol_63d_dec_now + 0.025 * hyStress);
  const ret12Lag = sm.ret_12m_lag_now + Math.log(spx / DATA.meta.spx_close);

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

  q25 = Math.max(q05 + 4.0, q25);
  q50 = Math.max(q25 + 3.0, q50);
  q75 = Math.max(q50 + 3.0, q75);
  q90 = Math.max(q75 + 2.5, q90);

  const pCapeApprox = Math.max(5, Math.min(99.5, 50 + 48 * Math.tanh((cape - 22) / 14)));
  const pLtcApprox = Math.max(5, Math.min(99.0, 50 + 45 * Math.tanh(ltcZ / 1.4)));
  const pNegEcyApprox = Math.max(5, Math.min(99.0, 50 + 45 * Math.tanh(((rf - 2.4) - (100 / cape)) / 2.2)));
  const p1Sim = (pCapeApprox + pLtcApprox + pNegEcyApprox) / 3.0;
  const apiPreSim = 0.5 * p1Sim + 0.5 * DATA.live_modes.ws_harmonized.p2;

  const p4 = evalProp4(cape, rf, apiPreSim);
  const gStar = p4.gStarPct;
  const margin = eg - gStar;

  const sigL = Math.max(4.5, (q50 - q05) / 1.943);
  const sigR = Math.max(3.5, (q90 - q50) / 1.440);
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

  const hArr = sm.hist_mar05_sorted;
  const worseCnt = hArr.filter(v => v >= q05).length;
  const riskPctl = 100.0 * worseCnt / hArr.length;

  const riskScore = 0.55 * Math.max(0, -q05) + 0.45 * Math.max(0, -mdd05);
  const optWt = Math.max(30.0, Math.min(100.0, 100.0 * (25.0 / Math.max(15.0, riskScore))));

  let regTxt, regCol;
  if (margin < 0) { regTxt = "REGIME III: STRUCTURAL CRASH RISK (g < g*)"; regCol = "#f43f5e"; }
  else if (margin < 22 && cape >= 26) { regTxt = "REGIME II: AIR-POCKET TUG-OF-WAR (Hedge Tail)"; regCol = "#f59e0b"; }
  else { regTxt = "REGIME I: BENIGN EXPANSION (Stay Long)"; regCol = "#10b981"; }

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

  const { cv, ctx, W, H } = prepCanvas("cv-density");
  const pad = { l: 42, r: 20, t: 22, b: 30 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const maxP = Math.max(...pdf) * 1.15;
  const xOf = x => pad.l + ((x - (-75)) / 130) * pw;
  const yOf = p => pad.t + (1 - p / maxP) * ph;

  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = "rgba(148,163,184,0.14)"; ctx.lineWidth = 1; ctx.font = "10px SF Mono, monospace";
  for (let x = -60; x <= 40; x += 20) {
    const px = xOf(x); ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, H - pad.b); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.textAlign = "center"; ctx.fillText((x >= 0 ? "+" : "") + x + "%", px, H - 10);
  }
  ctx.strokeStyle = "rgba(248,250,252,0.35)"; ctx.beginPath(); ctx.moveTo(xOf(0), pad.t); ctx.lineTo(xOf(0), H - pad.b); ctx.stroke();

  ctx.fillStyle = "rgba(244,63,94,0.38)";
  ctx.beginPath(); ctx.moveTo(xOf(xs[0]), yOf(0));
  xs.forEach((x, i) => { if (x <= q05) ctx.lineTo(xOf(x), yOf(pdf[i])); });
  ctx.lineTo(xOf(Math.max(-75, q05)), yOf(0)); ctx.closePath(); ctx.fill();

  ctx.fillStyle = "rgba(56,189,248,0.13)";
  ctx.beginPath(); ctx.moveTo(xOf(xs[0]), yOf(0));
  xs.forEach((x, i) => ctx.lineTo(xOf(x), yOf(pdf[i])));
  ctx.lineTo(xOf(xs[xs.length - 1]), yOf(0)); ctx.closePath(); ctx.fill();

  ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.3; ctx.beginPath();
  xs.forEach((x, i) => { if (i === 0) ctx.moveTo(xOf(x), yOf(pdf[i])); else ctx.lineTo(xOf(x), yOf(pdf[i])); });
  ctx.stroke();

  ctx.save(); ctx.setLineDash([4, 3]);
  ctx.strokeStyle = "#f43f5e"; ctx.beginPath(); ctx.moveTo(xOf(q05), pad.t); ctx.lineTo(xOf(q05), H - pad.b); ctx.stroke();
  ctx.strokeStyle = "#10b981"; ctx.beginPath(); ctx.moveTo(xOf(q50), pad.t); ctx.lineTo(xOf(q50), H - pad.b); ctx.stroke();
  ctx.restore();

  ctx.font = "700 10.5px SF Mono, monospace";
  ctx.fillStyle = "#fda4af"; ctx.textAlign = "left";
  ctx.fillText(`MaR-5%: ${q05.toFixed(1)}% (ES: ${es05.toFixed(1)}%)`, Math.max(pad.l + 4, xOf(q05) - 110), pad.t + 14);
  ctx.fillStyle = "#6ee7b7";
  ctx.fillText(`Median: ${q50 >= 0 ? "+" : ""}${q50.toFixed(1)}%`, Math.min(W - 140, xOf(q50) + 6), pad.t + 14);

  renderPhaseDiagram({ cape, eg, rf, apiPre: apiPreSim });
}

function applyPreset(name) {
  const m = DATA.meta;
  const presets = {
    base:  { rf: Number(m.tnx_now.toFixed(2)), eg: Number(m.nipa_eg_now.toFixed(1)), lts: m.ws_config.raw_lts_pct, hy: m.hy_oas_now, spx: Math.round(m.spx_close) },
    ai:    { rf: 4.50, eg: 25.0, lts: 5.50, hy: 3.10, spx: Math.round(m.spx_close * 1.04) },
    cool:  { rf: 5.05, eg: 10.0, lts: m.ws_config.raw_lts_pct, hy: 4.25, spx: Math.round(m.spx_close * 0.97) },
    stall: { rf: 5.40, eg: -2.0, lts: 2.80, hy: 5.40, spx: Math.round(m.spx_close * 0.93) },
  };
  const p = presets[name];
  const spxEl = document.getElementById("sl-spx");
  if (p.spx < Number(spxEl.min)) spxEl.min = Math.floor(p.spx / 500) * 500;
  if (p.spx > Number(spxEl.max)) spxEl.max = Math.ceil(p.spx / 500) * 500;
  document.getElementById("sl-rf").value = p.rf;
  document.getElementById("sl-eg").value = p.eg;
  document.getElementById("sl-lts").value = p.lts;
  document.getElementById("sl-hy").value = p.hy;
  spxEl.value = p.spx;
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

// Initial render anchored cleanly to live close!
renderTopCommandCenter();
renderTimeline();
renderCrossAsset();
applyPreset("base");
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="Build Cloud-Ready Self-Contained Live Air-Pocket Fragility HTML Dashboard")
    parser.add_argument("--refresh", action="store_true", help="Pull live incremental Yahoo Finance / FRED / CFTC / Shiller updates before rebuilding")
    parser.add_argument("--only-if-changed", action="store_true", help="Skip rewriting HTML/JSON if underlying market data content hash is unchanged")
    args = parser.parse_args()

    print("Building cloud-ready self-contained live dashboard payload...")
    payload, live_status = build_dashboard_payload(do_refresh=args.refresh)

    if args.only_if_changed and STATUS_JSON.exists() and DASH_HTML.exists() and DOCS_HTML.exists():
        try:
            prev_status = json.loads(STATUS_JSON.read_text(encoding="utf-8"))
            if prev_status.get("content_hash") == live_status["content_hash"]:
                print(f"  [--only-if-changed] Data hash {live_status['content_hash']} unchanged (as_of={live_status['as_of_date']}); skipping rewrite.")
                return
        except Exception:
            pass

    payload_json = json.dumps(payload, separators=(",", ":"))
    html_out = HTML_TEMPLATE.replace("__DASHBOARD_JSON_PAYLOAD__", payload_json)
    DASH_HTML.write_text(html_out, encoding="utf-8")
    DOCS_HTML.write_text(html_out, encoding="utf-8")
    STATUS_JSON.write_text(json.dumps(live_status, indent=2) + "\n", encoding="utf-8")

    size_kb = DASH_HTML.stat().st_size / 1024.0
    ws = live_status["ws_harmonized"]
    print(f"  Live Close: {live_status['as_of_date']} | SPX={live_status['spx_close']:.2f} | CAPE={live_status['cape_mtm']:.2f}x | 10Y={live_status['tnx_10y']:.3f}% | HY OAS={live_status['hy_oas_pct']:.2f}%")
    print(f"  Harm. WS:   API_Pre={ws['api_pre']:.1f} (DPR={ws['dpr_pre']:.1f}%) | API_Live={ws['api_live']:.1f} | g*={ws['g_star_pct']:+.1f}% | Purged={ws['purged_pct']:.1f}%")
    print(f"  Saved {DASH_HTML.relative_to(ROOT)} & {DOCS_HTML.relative_to(ROOT)} ({size_kb:.1f} KB) + {STATUS_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
