#!/usr/bin/env python3
"""
03_clean_shiller_market_cftc.py
===============================
Cleans and verifies:
  1. Robert Shiller Long-Term US Stock Market & CAPE Dataset (1871-2026) -> data/processed/shiller_monthly.csv
  2. Daily Market, Volatility, Rates, Breadth, and Credit Data (1927-2026-11-27) -> data/processed/market_daily.parquet
  3. Merged Monthly Market + Macro + Shiller Panel -> data/processed/market_monthly.csv
  4. CFTC TFF Weekly Institutional S&P 500 Positioning (2006-2026-11-17) -> data/processed/cftc_tff_sp500.csv
  5. Dahlquist & Ibert (2026, JFE) Institutional Expectations & P/E Repricing Summary -> data/processed/dahlquist_ibert_summary.csv

Zero fabrication. Zero silent imputation. Strictly causal forward windows.
"""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xlrd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)


def _to_float(val):
    if val in ("", None, "NA", "N/A", "."):
        return np.nan
    try:
        return float(val)
    except Exception:
        return np.nan


def parse_shiller_xls(path: Path) -> pd.DataFrame:
    book = xlrd.open_workbook(path)
    sh = book.sheet_by_name("Data")
    records = []
    for r in range(8, sh.nrows):
        raw_date = sh.cell_value(r, 0)
        if raw_date in ("", None):
            continue
        try:
            dfloat = float(raw_date)
        except Exception:
            continue
        if dfloat < 1870 or dfloat > 2050:
            continue
        year = int(dfloat)
        # Shiller encodes October as .10 (float .1) -> round((dfloat - year) * 100)
        month = int(round((dfloat - year) * 100))
        if not (1 <= month <= 12):
            continue
        ncols = sh.ncols
        rec = {
            "date": pd.Timestamp(year=year, month=month, day=1),
            "year": year,
            "month": month,
            "shiller_date_code": dfloat,
            "P": _to_float(sh.cell_value(r, 1)) if ncols > 1 else np.nan,
            "D": _to_float(sh.cell_value(r, 2)) if ncols > 2 else np.nan,
            "E": _to_float(sh.cell_value(r, 3)) if ncols > 3 else np.nan,
            "CPI": _to_float(sh.cell_value(r, 4)) if ncols > 4 else np.nan,
            "date_frac": _to_float(sh.cell_value(r, 5)) if ncols > 5 else np.nan,
            "GS10": _to_float(sh.cell_value(r, 6)) if ncols > 6 else np.nan,
            "real_price": _to_float(sh.cell_value(r, 7)) if ncols > 7 else np.nan,
            "real_dividend": _to_float(sh.cell_value(r, 8)) if ncols > 8 else np.nan,
            "real_tr_price": _to_float(sh.cell_value(r, 9)) if ncols > 9 else np.nan,
            "real_earnings": _to_float(sh.cell_value(r, 10)) if ncols > 10 else np.nan,
            "real_tr_scaled_earnings": _to_float(sh.cell_value(r, 11)) if ncols > 11 else np.nan,
            "CAPE": _to_float(sh.cell_value(r, 12)) if ncols > 12 else np.nan,
            "TR_CAPE": _to_float(sh.cell_value(r, 14)) if ncols > 14 else np.nan,
            "ECY": _to_float(sh.cell_value(r, 16)) if ncols > 16 else np.nan,
            "real_bond_tr_idx": _to_float(sh.cell_value(r, 18)) if ncols > 18 else np.nan,
        }
        records.append(rec)
    df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    return df


def compute_daily_forward_drawdowns(gspc_close: pd.Series, month_dates: pd.Series) -> pd.DataFrame:
    """
    For each month-end (last ^GSPC trading day in month t), compute strictly forward
    6M and 12M peak-to-trough maximum drawdowns and trough-vs-start drawdowns using
    exact daily ^GSPC closing prices (1928-2026).

    Window completeness: Only populated if the entire forward calendar horizon
    [t_end, t_end + h months] has elapsed on or before the last available trading date.
    """
    gspc = gspc_close.dropna().sort_index()
    last_avail = gspc.index.max()
    # Map each (year, month) to last trading day in that month
    ym_last_day = gspc.groupby([gspc.index.year, gspc.index.month]).apply(lambda s: s.index.max())

    out_rows = []
    for dt in month_dates:
        key = (dt.year, dt.month)
        row = {
            "date": dt,
            "gspc_month_end_date": pd.NaT,
            "gspc_month_end_close": np.nan,
            "fwd_6m_maxdd_daily": np.nan,
            "fwd_12m_maxdd_daily": np.nan,
            "fwd_6m_dd_from_start_daily": np.nan,
            "fwd_12m_dd_from_start_daily": np.nan,
            "fwd_6m_log_price_ret_daily": np.nan,
            "fwd_12m_log_price_ret_daily": np.nan,
            "fwd_6m_rvol_daily": np.nan,
            "fwd_12m_rvol_daily": np.nan,
        }
        if key not in ym_last_day.index:
            out_rows.append(row)
            continue
        t0 = ym_last_day.loc[key]
        row["gspc_month_end_date"] = t0
        row["gspc_month_end_close"] = float(gspc.loc[t0])

        for h_months, tag in [(6, "6m"), (12, "12m")]:
            target_end = (dt + pd.DateOffset(months=h_months) + pd.offsets.MonthEnd(0))
            if target_end > last_avail:
                # Horizon not yet completed -> leave strictly NaN (zero look-ahead / partial-window bias)
                continue
            win = gspc.loc[t0:target_end]
            if len(win) < 20:
                continue
            vals = win.values
            running_max = np.maximum.accumulate(vals)
            dd_series = vals / running_max - 1.0
            row[f"fwd_{tag}_maxdd_daily"] = float(np.min(dd_series))
            row[f"fwd_{tag}_dd_from_start_daily"] = float(np.min(vals[1:] / vals[0] - 1.0))
            row[f"fwd_{tag}_log_price_ret_daily"] = float(np.log(vals[-1] / vals[0]))
            daily_lret = np.diff(np.log(vals))
            row[f"fwd_{tag}_rvol_daily"] = float(np.std(daily_lret, ddof=1) * np.sqrt(252))
        out_rows.append(row)
    return pd.DataFrame(out_rows)


def build_shiller(gspc_close: pd.Series) -> pd.DataFrame:
    print("\n=== 1. Auditing & Cleaning Robert Shiller Dataset ===")
    candidates = [
        ("shillerdata_live", RAW / "shiller" / "ie_data_shillerdata_live.xls"),
        ("yale", RAW / "shiller" / "ie_data_yale.xls"),
        ("wsimg_old", RAW / "shiller" / "ie_data_wsimg_old.xls"),
    ]
    parsed = {}
    for label, p in candidates:
        if p.exists():
            df_c = parse_shiller_xls(p)
            last_dt = df_c["date"].max()
            last_cape = df_c.loc[df_c["CAPE"].notna(), "date"].max()
            print(f"  Candidate {label:18s}: {len(df_c):4d} months | {df_c['date'].min().strftime('%Y-%m')} to {last_dt.strftime('%Y-%m')} (last CAPE={last_cape.strftime('%Y-%m')})")
            parsed[label] = df_c

    best_label = max(parsed.keys(), key=lambda k: parsed[k]["date"].max())
    print(f"  -> Selected MOST RECENT Shiller source: {best_label}")
    df = parsed[best_label].copy()

    # Nominal total return price index constructed strictly from Shiller's Real TR Price * CPI
    # Note: real_tr_price(t) = real_price_reinvested(t) scaled to latest CPI, so real_tr_price(t) * CPI(t)
    # is proportional to exact nominal total return index!
    df["nom_tr_price"] = df["real_tr_price"] * df["CPI"]

    # Trailing 12M metrics (strictly backward-looking)
    df["trailing_12m_nom_e_growth"] = np.log(df["E"] / df["E"].shift(12))
    df["trailing_12m_real_e_growth"] = np.log(df["real_earnings"] / df["real_earnings"].shift(12))
    df["trailing_12m_price_ret"] = np.log(df["P"] / df["P"].shift(12))
    df["trailing_12m_nom_tr"] = np.log(df["nom_tr_price"] / df["nom_tr_price"].shift(12))
    df["trailing_12m_real_tr"] = np.log(df["real_tr_price"] / df["real_tr_price"].shift(12))
    df["trailing_12m_infl"] = np.log(df["CPI"] / df["CPI"].shift(12))
    df["dividend_yield"] = df["D"] / df["P"]
    df["earnings_yield_12m"] = df["E"] / df["P"]

    # Strictly Forward Log Total Returns (6M, 12M, 24M, 36M)
    for h in [6, 12, 24, 36]:
        df[f"fwd_{h}m_log_tr_nom"] = np.log(df["nom_tr_price"].shift(-h) / df["nom_tr_price"])
        df[f"fwd_{h}m_log_tr_real"] = np.log(df["real_tr_price"].shift(-h) / df["real_tr_price"])
        df[f"fwd_{h}m_log_price_ret"] = np.log(df["P"].shift(-h) / df["P"])

    # Strictly Forward 6M and 12M Monthly Peak-to-Trough Max Drawdowns (1871-2026)
    p_arr = df["P"].values
    n = len(df)
    for h in [6, 12]:
        mdd = np.full(n, np.nan)
        dd_start = np.full(n, np.nan)
        for i in range(n - h):
            seg = p_arr[i : i + h + 1]
            if np.any(np.isnan(seg)):
                continue
            rmax = np.maximum.accumulate(seg)
            mdd[i] = np.min(seg / rmax - 1.0)
            dd_start[i] = np.min(seg[1:] / seg[0] - 1.0)
        df[f"fwd_{h}m_maxdd_monthly"] = mdd
        df[f"fwd_{h}m_dd_from_start_monthly"] = dd_start

    # Exact daily ^GSPC forward drawdowns & returns (post-1928)
    daily_dd = compute_daily_forward_drawdowns(gspc_close, df["date"])
    df = df.merge(daily_dd, on="date", how="left")

    out_path = PROC / "shiller_monthly.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved {out_path.relative_to(ROOT)}: {df.shape}")
    print("  Recent 6 Shiller months:")
    print(
        df[["date", "P", "D", "E", "GS10", "CAPE", "TR_CAPE", "ECY"]]
        .tail(6)
        .round(4)
        .to_string(index=False)
    )
    return df


def load_fred_csv(series_id: str) -> pd.Series:
    p = RAW / "fred" / f"{series_id}.csv"
    df = pd.read_csv(p)
    dcol, vcol = df.columns[0], df.columns[1]
    df[dcol] = pd.to_datetime(df[dcol])
    df[vcol] = pd.to_numeric(df[vcol], errors="coerce")
    s = df.set_index(dcol)[vcol].sort_index()
    s.name = series_id
    return s


def build_market_daily_and_monthly(shiller_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== 2. Building Daily Market Panel (1927-12-30 to 2026-11-27) ===")
    gspc = pd.read_csv(RAW / "market" / "IDX_GSPC.csv", parse_dates=["Date"]).set_index("Date").sort_index()
    daily = pd.DataFrame(index=gspc.index)
    daily.index.name = "date"
    daily["sp500_open"] = gspc["Open"]
    daily["sp500_high"] = gspc["High"]
    daily["sp500_low"] = gspc["Low"]
    daily["sp500_close"] = gspc["Close"]
    daily["sp500_volume"] = gspc["Volume"]

    # Join all other Yahoo Finance tickers on exact trading date
    yf_specs = [
        ("IDX_VIX.csv", "Close", "vix"),
        ("IDX_TNX.csv", "Close", "tnx_10y"),
        ("IDX_IRX.csv", "Close", "irx_13w"),
        ("IDX_FVX.csv", "Close", "fvx_5y"),
        ("IDX_NDX.csv", "Close", "ndx"),
        ("IDX_RUT.csv", "Close", "rut"),
        ("IDX_SKEW.csv", "Close", "skew"),
        ("IDX_VVIX.csv", "Close", "vvix"),
        ("IDX_DSPX.csv", "Close", "dspx"),
        ("SPY.csv", "Adj Close", "spy_adj"),
        ("SPY.csv", "Close", "spy_close"),
        ("RSP.csv", "Adj Close", "rsp_adj"),
        ("RSP.csv", "Close", "rsp_close"),
        ("HYG.csv", "Adj Close", "hyg_adj"),
        ("LQD.csv", "Adj Close", "lqd_adj"),
        ("QQQ.csv", "Adj Close", "qqq_adj"),
    ]
    for fname, col, out_col in yf_specs:
        df_t = pd.read_csv(RAW / "market" / fname, parse_dates=["Date"]).set_index("Date").sort_index()
        daily[out_col] = df_t[col].reindex(daily.index)

    # Join daily & weekly FRED series
    # Store exact-date match AND for bond-holiday/weekly series use strictly backward merge_asof (max 7 days)
    fred_daily_ids = [
        "BAMLH0A0HYM2", "BAMLC0A0CM", "T10Y2Y", "T10Y3M",
        "DGS10", "DGS2", "BAA10Y", "VIXCLS",
    ]
    daily_reset = daily.reset_index()
    for sid in fred_daily_ids:
        s = load_fred_csv(sid).dropna()
        # exact date
        daily_reset[f"{sid}_exact"] = daily_reset["date"].map(s)
        # strictly backward asof (tolerance <= 5 calendar days to bridge bond/Thanksgiving holidays without future leakage)
        sdf = s.reset_index()
        sdf.columns = ["fdate", sid]
        m = pd.merge_asof(
            daily_reset[["date"]], sdf, left_on="date", right_on="fdate",
            direction="backward", tolerance=pd.Timedelta(days=5)
        )
        daily_reset[sid] = m[sid].values

    # Weekly NFCI (Fridays -> backward asof tolerance <= 7 days)
    nfci = load_fred_csv("NFCI").dropna().reset_index()
    nfci.columns = ["fdate", "NFCI"]
    m_nfci = pd.merge_asof(
        daily_reset[["date"]], nfci, left_on="date", right_on="fdate",
        direction="backward", tolerance=pd.Timedelta(days=7)
    )
    daily_reset["NFCI"] = m_nfci["NFCI"].values
    daily = daily_reset.set_index("date")

    # Derived return, volatility, drawdown, concentration, and credit-breadth features (strictly causal!)
    daily["sp500_log_ret_1d"] = np.log(daily["sp500_close"] / daily["sp500_close"].shift(1))
    daily["sp500_log_ret_21d"] = np.log(daily["sp500_close"] / daily["sp500_close"].shift(21))
    daily["sp500_log_ret_63d"] = np.log(daily["sp500_close"] / daily["sp500_close"].shift(63))
    daily["sp500_log_ret_126d"] = np.log(daily["sp500_close"] / daily["sp500_close"].shift(126))
    daily["sp500_log_ret_252d"] = np.log(daily["sp500_close"] / daily["sp500_close"].shift(252))

    daily["sp500_rvol_21d"] = daily["sp500_log_ret_1d"].rolling(21).std() * np.sqrt(252)
    daily["sp500_rvol_63d"] = daily["sp500_log_ret_1d"].rolling(63).std() * np.sqrt(252)
    daily["sp500_rvol_126d"] = daily["sp500_log_ret_1d"].rolling(126).std() * np.sqrt(252)

    daily["sp500_ath"] = daily["sp500_close"].cummax()
    daily["sp500_dd_ath"] = daily["sp500_close"] / daily["sp500_ath"] - 1.0
    daily["sp500_high_252d"] = daily["sp500_close"].rolling(252, min_periods=1).max()
    daily["sp500_dd_252d"] = daily["sp500_close"] / daily["sp500_high_252d"] - 1.0

    # Breadth & Concentration ratios
    daily["rsp_spy_ratio"] = daily["rsp_adj"] / daily["spy_adj"]
    daily["rsp_spy_12m_log_chg"] = np.log(daily["rsp_spy_ratio"] / daily["rsp_spy_ratio"].shift(252))
    daily["ndx_spx_ratio"] = daily["ndx"] / daily["sp500_close"]
    daily["ndx_spx_12m_log_chg"] = np.log(daily["ndx_spx_ratio"] / daily["ndx_spx_ratio"].shift(252))
    daily["rut_spx_ratio"] = daily["rut"] / daily["sp500_close"]
    daily["hyg_lqd_ratio"] = daily["hyg_adj"] / daily["lqd_adj"]
    daily["vrp_21d_vol_pts"] = daily["vix"] - daily["sp500_rvol_21d"] * 100.0

    pq_path = PROC / "market_daily.parquet"
    daily.reset_index().to_parquet(pq_path, index=False)
    print(f"  Saved {pq_path.relative_to(ROOT)}: {daily.shape} ({daily.index.min().date()} to {daily.index.max().date()})")

    # Verify exact milestones required by audit
    print("\n  === MILESTONE VERIFICATION (EXACT ^GSPC CLOSES) ===")
    for d in ["2025-02-19", "2025-04-08", "2025-12-31", "2026-10-06", "2026-11-20", "2026-11-27"]:
        ts = pd.Timestamp(d)
        r = daily.loc[ts]
        print(
            f"    {d}: SPX={r['sp500_close']:8.2f} | VIX={r['vix']:5.2f} | "
            f"TNX={r['tnx_10y']:5.3f} | DGS10={r['DGS10']:5.2f} | HY_OAS={r['BAMLH0A0HYM2']:5.2f} | "
            f"RSP/SPY={r['rsp_spy_ratio']:.4f} | NDX/SPX={r['ndx_spx_ratio']:.4f} | DSPX={r['dspx']:.2f}"
        )

    # 3. Build Merged Monthly Market + Macro + Shiller Dataset
    print("\n=== 3. Building Monthly Merged Market Dataset ===")
    d_m = daily.copy()
    d_m["ym_date"] = d_m.index.to_period("M").to_timestamp()
    # Month-end values (last trading day of each month)
    m_end = d_m.groupby("ym_date").last()
    m_end.index.name = "date"
    # Also compute monthly mean VIX and within-month realized vol
    m_end["vix_month_mean"] = d_m.groupby("ym_date")["vix"].mean()
    m_end["sp500_rvol_month"] = d_m.groupby("ym_date")["sp500_log_ret_1d"].std() * np.sqrt(252)

    monthly = shiller_df.merge(m_end.reset_index(), on="date", how="outer").sort_values("date").reset_index(drop=True)

    # Add monthly/quarterly FRED series (USREC, TB3MS, GS10, BAA, AAA, CPIAUCSL, CP, CPATAX, GDPC1, GDP)
    for sid in ["USREC", "TB3MS", "GS10", "BAA", "AAA", "CPIAUCSL"]:
        s = load_fred_csv(sid).dropna()
        col_name = f"FRED_{sid}" if sid == "GS10" else sid
        monthly[col_name] = monthly["date"].map(s)

    # Quarterly NIPA corporate profits & GDP: strictly merge on quarter-start (no forward-look;
    # keep exact quarter-start values and add a lagged 1-quarter real-time column for causal regressions!)
    for sid in ["CP", "CPATAX", "GDPC1", "GDP"]:
        s = load_fred_csv(sid).dropna()
        # YoY log growth of quarterly series
        yoy = np.log(s / s.shift(4))
        qdf = pd.DataFrame({"qdate": s.index, f"{sid}_level": s.values, f"{sid}_yoy_log": yoy.values})
        # Map to monthly strictly backward (latest released quarter <= month; note NIPA has ~1Q publication lag,
        # so we record BOTH contemporaneous quarter-mapped and 1-quarter-lagged real-time!)
        m_q = pd.merge_asof(
            monthly[["date"]], qdf, left_on="date", right_on="qdate", direction="backward", tolerance=pd.Timedelta(days=95)
        )
        monthly[f"{sid}_level"] = m_q[f"{sid}_level"].values
        monthly[f"{sid}_yoy_log"] = m_q[f"{sid}_yoy_log"].values
        # Strictly publication-lagged real-time (shift by 3 months so Q1 profits known in June, Q3 in Dec)
        qdf_rt = qdf.copy()
        qdf_rt["qdate_rt"] = qdf_rt["qdate"] + pd.DateOffset(months=3)
        m_qrt = pd.merge_asof(
            monthly[["date"]], qdf_rt, left_on="date", right_on="qdate_rt", direction="backward", tolerance=pd.Timedelta(days=95)
        )
        monthly[f"{sid}_yoy_log_rt"] = m_qrt[f"{sid}_yoy_log"].values

    # Long-history (1934-2026 & 1919-2026) macro controls:
    monthly["term_spread_10y3m_long"] = monthly["GS10"] - monthly["TB3MS"]
    monthly["credit_spread_baa_aaa"] = monthly["BAA"] - monthly["AAA"]
    monthly["credit_spread_baa_gs10"] = monthly["BAA"] - monthly["GS10"]

    m_path = PROC / "market_monthly.csv"
    monthly.to_csv(m_path, index=False)
    print(f"  Saved {m_path.relative_to(ROOT)}: {monthly.shape} ({monthly['date'].min().date()} to {monthly['date'].max().date()})")
    return daily, monthly


def _process_cftc_contract(json_path: Path, prefix: str = "") -> pd.DataFrame:
    raw = json.loads(json_path.read_text())
    df = pd.DataFrame(raw)
    df["report_date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"]).dt.normalize()
    num_cols = [
        "open_interest_all",
        "asset_mgr_positions_long", "asset_mgr_positions_short", "asset_mgr_positions_spread",
        "lev_money_positions_long", "lev_money_positions_short", "lev_money_positions_spread",
        "dealer_positions_long_all", "dealer_positions_short_all", "dealer_positions_spread_all",
        "other_rept_positions_long", "other_rept_positions_short",
        "nonrept_positions_long_all", "nonrept_positions_short_all",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df.get(c, np.nan), errors="coerce")

    df = df.sort_values("report_date").drop_duplicates("report_date", keep="last").reset_index(drop=True)
    p = f"{prefix}_" if prefix else ""
    out = pd.DataFrame({"report_date": df["report_date"]})
    out[f"{p}contract_name"] = df["contract_market_name"]
    out[f"{p}oi"] = df["open_interest_all"]

    for short_tag, lcol, scol in [
        ("am", "asset_mgr_positions_long", "asset_mgr_positions_short"),
        ("lev", "lev_money_positions_long", "lev_money_positions_short"),
        ("dealer", "dealer_positions_long_all", "dealer_positions_short_all"),
    ]:
        out[f"{p}{short_tag}_long"] = df[lcol]
        out[f"{p}{short_tag}_short"] = df[scol]
        out[f"{p}{short_tag}_net"] = df[lcol] - df[scol]
        pct = (df[lcol] - df[scol]) / df["open_interest_all"] * 100.0
        out[f"{p}{short_tag}_net_pct_oi"] = pct
        # Strictly causal rolling Z-scores (3Y=156w, 5Y=260w) and percentiles
        out[f"{p}{short_tag}_z156w"] = (pct - pct.rolling(156, min_periods=52).mean()) / pct.rolling(156, min_periods=52).std()
        out[f"{p}{short_tag}_z260w"] = (pct - pct.rolling(260, min_periods=52).mean()) / pct.rolling(260, min_periods=52).std()
        out[f"{p}{short_tag}_pctl_156w"] = pct.rolling(156, min_periods=52).apply(
            lambda x: float(np.mean(x <= x.iloc[-1]) * 100.0), raw=False
        )
        out[f"{p}{short_tag}_pctl_exp"] = pct.expanding(min_periods=26).apply(
            lambda x: float(np.mean(x <= x.iloc[-1]) * 100.0), raw=False
        )
    return out


def build_cftc_tff() -> pd.DataFrame:
    print("\n=== 4. Cleaning CFTC TFF Weekly Institutional Positioning (2006-2026) ===")
    emini = _process_cftc_contract(RAW / "cftc" / "tff_emini_sp500_13874A.json", prefix="")
    cons = _process_cftc_contract(RAW / "cftc" / "tff_consolidated_sp500_13874plus.json", prefix="cons")
    merged = emini.merge(cons, on="report_date", how="outer").sort_values("report_date").reset_index(drop=True)

    # Check correlation between E-mini and Consolidated Asset Manager Net % OI over 2010-2026 overlap
    ov = merged[["am_net_pct_oi", "cons_am_net_pct_oi"]].dropna()
    corr_ov = ov["am_net_pct_oi"].corr(ov["cons_am_net_pct_oi"])
    print(f"  E-mini (2006-2026) rows: {emini['oi'].notna().sum()} | Consolidated (2010-2026) rows: {cons['cons_oi'].notna().sum()}")
    print(f"  Overlap corr(E-mini AM Net %OI, Consolidated AM Net %OI, N={len(ov)}): {corr_ov:.4f}")

    out_path = PROC / "cftc_tff_sp500.csv"
    merged.to_csv(out_path, index=False)
    print(f"  Saved {out_path.relative_to(ROOT)}: {merged.shape} ({merged['report_date'].min().date()} to {merged['report_date'].max().date()})")
    print("  Latest 5 weeks (E-mini & Consolidated):")
    cols = ["report_date", "oi", "am_net_pct_oi", "am_z156w", "am_pctl_156w", "lev_net_pct_oi", "dealer_net_pct_oi", "cons_am_net_pct_oi"]
    print(merged[cols].tail(5).round(2).to_string(index=False))
    return merged


def build_dahlquist_ibert() -> pd.DataFrame:
    print("\n=== 5. Extracting Dahlquist & Ibert (2026, JFE) Institutional Expectations Archive ===")
    zpath = RAW / "dahlquist_ibert" / "Dahlquist_Ibert_replication_JFE-lkATwi.zip"
    with zipfile.ZipFile(zpath, "r") as zf:
        cma = pd.read_stata(io.BytesIO(zf.open("data/intermediate/CMAs_final.dta").read()))
        rd = pd.read_stata(io.BytesIO(zf.open("data/raw/return_decomposition.dta").read()))

    cma["Date"] = pd.to_datetime(cma["Date"])
    cma["year"] = cma["Date"].dt.year
    rd["Date"] = pd.to_datetime(rd["Date"])
    rd["year"] = rd["Date"].dt.year

    # Annual summary of Institutional CMAs (US Equity Expected Returns, 1997-2024)
    cma_rows = []
    for yr, g in cma.groupby("year"):
        eq = g["US_Equity"].dropna()
        prem = g["ln_US_Equity_premium"].dropna() if "ln_US_Equity_premium" in g.columns else pd.Series(dtype=float)
        rec = {
            "year": int(yr),
            "cma_n_obs": int(len(eq)),
            "cma_n_providers": int(g.loc[eq.index, "Provider"].nunique()) if "Provider" in g.columns else np.nan,
            "cma_eq_mean": float(eq.mean()) if len(eq) else np.nan,
            "cma_eq_median": float(eq.median()) if len(eq) else np.nan,
            "cma_eq_sd": float(eq.std(ddof=1)) if len(eq) >= 2 else np.nan,
            "cma_eq_iqr": float(np.percentile(eq, 75) - np.percentile(eq, 25)) if len(eq) >= 4 else np.nan,
            "cma_eq_p10": float(np.percentile(eq, 10)) if len(eq) >= 4 else np.nan,
            "cma_eq_p90": float(np.percentile(eq, 90)) if len(eq) >= 4 else np.nan,
            "cma_eq_lts": float(np.percentile(eq, 50) - np.percentile(eq, 10)) if len(eq) >= 4 else np.nan,
            "cma_eq_rts": float(np.percentile(eq, 90) - np.percentile(eq, 50)) if len(eq) >= 4 else np.nan,
            "cma_prem_mean": float(prem.mean()) if len(prem) else np.nan,
            "cma_prem_sd": float(prem.std(ddof=1)) if len(prem) >= 2 else np.nan,
            "cma_cape_mean": float(g["cape"].mean()) if "cape" in g.columns and g["cape"].notna().any() else np.nan,
        }
        cma_rows.append(rec)
    cma_yr = pd.DataFrame(cma_rows)

    # Annual summary of Institutional Return Decomposition (P/E Repricing vs Real Earnings Growth, 2011-2024)
    rd_rows = []
    for yr, g in rd.groupby("year"):
        rep = g["Repricing"].dropna()
        eg = g["RealEarningsGrowth"].dropna()
        inc = g["Income"].dropna()
        inf = g["Inflation"].dropna()
        eq = g["US_Equity"].dropna()
        rec = {
            "year": int(yr),
            "decomp_n_obs": int(len(g)),
            "decomp_n_providers": int(g["Provider"].nunique()),
            "decomp_eq_mean": float(eq.mean()) if len(eq) else np.nan,
            "decomp_eq_sd": float(eq.std(ddof=1)) if len(eq) >= 2 else np.nan,
            "repricing_mean": float(rep.mean()) if len(rep) else np.nan,
            "repricing_median": float(rep.median()) if len(rep) else np.nan,
            "repricing_sd": float(rep.std(ddof=1)) if len(rep) >= 2 else np.nan,
            "repricing_iqr": float(np.percentile(rep, 75) - np.percentile(rep, 25)) if len(rep) >= 4 else np.nan,
            "repricing_p10": float(np.percentile(rep, 10)) if len(rep) >= 4 else np.nan,
            "repricing_p90": float(np.percentile(rep, 90)) if len(rep) >= 4 else np.nan,
            "frac_neg_repricing": float((rep < 0).mean()) if len(rep) else np.nan,
            "frac_zero_or_pos_repricing": float((rep >= 0).mean()) if len(rep) else np.nan,
            "real_eg_mean": float(eg.mean()) if len(eg) else np.nan,
            "real_eg_sd": float(eg.std(ddof=1)) if len(eg) >= 2 else np.nan,
            "income_mean": float(inc.mean()) if len(inc) else np.nan,
            "inflation_mean": float(inf.mean()) if len(inf) else np.nan,
            # Variance share of P/E repricing in cross-sectional return disagreement (SD_repricing / SD_US_Equity)
            "repricing_sd_ratio": (
                float(rep.std(ddof=1) / eq.std(ddof=1))
                if len(rep) >= 3 and len(eq) >= 3 and eq.std(ddof=1) > 1e-9
                else np.nan
            ),
        }
        rd_rows.append(rec)
    rd_yr = pd.DataFrame(rd_rows)

    summary = cma_yr.merge(rd_yr, on="year", how="outer").sort_values("year").reset_index(drop=True)
    out_sum = PROC / "dahlquist_ibert_summary.csv"
    summary.to_csv(out_sum, index=False)

    # Also save the exact clean provider-level decomposition table for regression / figure use
    out_rd = PROC / "dahlquist_ibert_decomp_panel.csv"
    rd.sort_values(["Date", "Provider"]).to_csv(out_rd, index=False)

    print(f"  Saved {out_sum.relative_to(ROOT)}: {summary.shape} ({summary['year'].min()}-{summary['year'].max()})")
    print(f"  Saved {out_rd.relative_to(ROOT)}: {rd.shape} ({rd['Provider'].nunique()} unique institutions)")
    print("  Decomposition summary (2017-2024):")
    cols = ["year", "cma_n_obs", "cma_eq_mean", "cma_eq_sd", "decomp_n_obs", "repricing_mean", "repricing_sd", "real_eg_sd", "frac_neg_repricing"]
    print(summary[summary["year"] >= 2017][cols].round(3).to_string(index=False))
    return summary


def main():
    gspc_raw = pd.read_csv(RAW / "market" / "IDX_GSPC.csv", parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    shiller_df = build_shiller(gspc_raw)
    build_market_daily_and_monthly(shiller_df)
    build_cftc_tff()
    build_dahlquist_ibert()


if __name__ == "__main__":
    main()
