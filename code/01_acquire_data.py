#!/usr/bin/env python3
"""
01_acquire_data.py
==================
Deterministic data acquisition script for:
"Valuation Capitulation: Forecast Revisions, Consensus Compression, and Equity Market Fragility"

Downloads all primary public raw datasets into data/raw/ and writes an auditable
acquisition manifest (data/raw/acquisition_manifest.json) with exact URLs, timestamps,
file sizes, SHA-256 checksums, and status codes.

Zero fabrication. Zero silent imputation.
"""

import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.parse
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

HEADERS = {
    "User-Agent": "EmpiricalFinanceResearch/1.0 (Academic Archival Audit; Python requests)"
}
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: Path, use_curl: bool = False, timeout: int = 120) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "url": url,
        "dest": str(dest.relative_to(ROOT)),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "failed",
    }
    try:
        if use_curl:
            cmd = [
                "curl", "-sSL", "--fail", "--retry", "3", "--max-time", str(timeout),
                "-o", str(dest), url
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                record["error"] = res.stderr.strip() or f"curl exit {res.returncode}"
                return record
            record["http_status"] = 200
        else:
            r = requests.get(url, headers=BROWSER_HEADERS, timeout=timeout, stream=True)
            record["http_status"] = r.status_code
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)

        size = dest.stat().st_size
        record["size_bytes"] = size
        record["sha256"] = sha256_file(dest)
        record["status"] = "ok"
        print(f"  [OK] {dest.name} ({size:,} bytes)")
    except Exception as exc:
        record["error"] = str(exc)
        print(f"  [ERR] {dest.name}: {exc}")
    return record


def acquire_livingston() -> list[dict]:
    print("\n=== 1. Philadelphia Fed Livingston Survey ===")
    page_url = "https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/livingston-historical-data"
    out_dir = RAW_DIR / "livingston"
    out_dir.mkdir(parents=True, exist_ok=True)

    r = requests.get(page_url, headers=BROWSER_HEADERS, timeout=30)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    target_files = [
        "individualdata.xlsx",
        "medians.xlsx",
        "means.xlsx",
        "Dispersion1.xlsx",
        "Dispersion2.xlsx",
        "Dispersion3.xlsx",
        "SPI_Raw.xls",
        "SPI_Medians.xls",
        "SPI_Means.xls",
        "livingston-documentation.pdf",
        "livingston-stock-price-forecasts.pdf",
    ]
    found_links = {}
    for a in soup.find_all("a", href=True):
        href = a["href"]
        for fname in target_files:
            if fname.lower() in href.lower():
                full_url = urllib.parse.urljoin("https://www.philadelphiafed.org", href)
                found_links[fname] = full_url

    records = []
    for fname in target_files:
        if fname in found_links:
            rec = download_url(found_links[fname], out_dir / fname, use_curl=False)
        else:
            rec = {
                "url": None,
                "dest": str((out_dir / fname).relative_to(ROOT)),
                "status": "not_found_on_page",
            }
            print(f"  [WARN] Not found on page: {fname}")
        records.append(rec)
    return records


def acquire_shiller() -> list[dict]:
    print("\n=== 2. Robert Shiller Long-Term US Stock Market Data ===")
    out_dir = RAW_DIR / "shiller"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []

    # 2a. Dynamically scrape shillerdata.com for most recent ie_data.xls
    live_url = None
    try:
        r = requests.get("https://shillerdata.com/", headers=BROWSER_HEADERS, timeout=30)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for a in soup.find_all("a", href=True):
            if "ie_data.xls" in a["href"].lower():
                href = a["href"]
                live_url = "https:" + href if href.startswith("//") else href
                break
    except Exception as exc:
        print(f"  [WARN] Could not scrape shillerdata.com: {exc}")

    sources = []
    if live_url:
        sources.append(("ie_data_shillerdata_live.xls", live_url))
    sources.extend([
        ("ie_data_yale.xls", "http://www.econ.yale.edu/~shiller/data/ie_data.xls"),
        (
            "ie_data_wsimg_old.xls",
            "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/ie_data.xls",
        ),
    ])

    for fname, url in sources:
        rec = download_url(url, out_dir / fname, use_curl=False)
        records.append(rec)
    return records


def acquire_yfinance() -> list[dict]:
    print("\n=== 3. Yahoo Finance Daily Market Data (through 2026-11-27) ===")
    out_dir = RAW_DIR / "market"
    out_dir.mkdir(parents=True, exist_ok=True)
    tickers = [
        "^GSPC", "^VIX", "^TNX", "^IRX", "^FVX",
        "^NDX", "^RUT", "^SKEW", "^VVIX", "^DSPX",
        "SPY", "RSP", "HYG", "LQD", "QQQ",
    ]
    records = []
    for tkr in tickers:
        safe_name = tkr.replace("^", "IDX_") + ".csv"
        dest = out_dir / safe_name
        rec = {
            "source": "yfinance",
            "ticker": tkr,
            "dest": str(dest.relative_to(ROOT)),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "failed",
        }
        try:
            df = yf.download(
                tkr,
                start="1927-12-01",
                end="2026-11-29",
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            if df is None or df.empty:
                rec["status"] = "empty"
                print(f"  [WARN] {tkr}: empty DataFrame returned")
            else:
                # Flatten MultiIndex columns if present
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [c[0] for c in df.columns]
                df.index.name = "Date"
                df.to_csv(dest)
                rec["status"] = "ok"
                rec["n_rows"] = int(len(df))
                rec["start_date"] = str(df.index.min().date())
                rec["end_date"] = str(df.index.max().date())
                rec["size_bytes"] = dest.stat().st_size
                rec["sha256"] = sha256_file(dest)
                print(
                    f"  [OK] {tkr:6s} -> {safe_name:14s} | {len(df):6d} rows | "
                    f"{rec['start_date']} to {rec['end_date']}"
                )
        except Exception as exc:
            rec["error"] = str(exc)
            print(f"  [ERR] {tkr}: {exc}")
        records.append(rec)
    return records


def acquire_fred() -> list[dict]:
    print("\n=== 4. FRED Macro, Rates, Volatility & Credit Series ===")
    out_dir = RAW_DIR / "fred"
    out_dir.mkdir(parents=True, exist_ok=True)
    series_list = [
        "BAMLH0A0HYM2",
        "BAMLC0A0CM",
        "T10Y2Y",
        "T10Y3M",
        "DGS10",
        "DGS2",
        "NFCI",
        "BAA10Y",
        "VIXCLS",
        "USREC",
        "CP",
        "CPATAX",
        "CPIAUCSL",
        "GDPC1",
        "GDP",
        "TB3MS",
        "GS10",
        "BAA",
        "AAA",
    ]
    records = []
    for sid in series_list:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        dest = out_dir / f"{sid}.csv"
        rec = download_url(url, dest, use_curl=True, timeout=60)
        if rec["status"] == "ok":
            try:
                df = pd.read_csv(dest)
                date_col = df.columns[0]
                val_col = df.columns[1]
                valid = df[df[val_col].notna() & (df[val_col].astype(str) != ".")]
                rec["n_rows"] = int(len(df))
                rec["n_valid"] = int(len(valid))
                rec["start_date"] = str(valid[date_col].iloc[0]) if len(valid) else None
                rec["end_date"] = str(valid[date_col].iloc[-1]) if len(valid) else None
                print(
                    f"       {sid:14s}: {rec['n_valid']:6d} valid obs | "
                    f"{rec['start_date']} to {rec['end_date']}"
                )
            except Exception as exc:
                rec["parse_warning"] = str(exc)
        records.append(rec)
        time.sleep(0.15)
    return records


def acquire_cftc_tff() -> list[dict]:
    print("\n=== 5. CFTC Traders in Financial Futures (TFF) S&P 500 Positioning ===")
    out_dir = RAW_DIR / "cftc"
    out_dir.mkdir(parents=True, exist_ok=True)
    contracts = [
        ("13874A", "tff_emini_sp500_13874A.json"),
        ("13874+", "tff_consolidated_sp500_13874plus.json"),
        ("138741", "tff_sp500_stock_index_138741.json"),
    ]
    records = []
    for code, fname in contracts:
        encoded_code = urllib.parse.quote(code, safe="")
        url = (
            "https://publicreporting.cftc.gov/resource/gpe5-46if.json"
            f"?cftc_contract_market_code={encoded_code}&$order=report_date_as_yyyy_mm_dd%20ASC&$limit=50000"
        )
        dest = out_dir / fname
        rec = download_url(url, dest, use_curl=False, timeout=90)
        if rec["status"] == "ok":
            data = json.loads(dest.read_text())
            rec["n_rows"] = len(data)
            if data:
                rec["start_date"] = data[0].get("report_date_as_yyyy_mm_dd", "")[:10]
                rec["end_date"] = data[-1].get("report_date_as_yyyy_mm_dd", "")[:10]
                rec["contract_name"] = data[-1].get("contract_market_name")
                print(
                    f"       code={code:7s} | {len(data):4d} weeks | "
                    f"{rec['start_date']} to {rec['end_date']} | {rec['contract_name']}"
                )
        records.append(rec)
    return records


def acquire_dahlquist_ibert() -> list[dict]:
    print("\n=== 6. Dahlquist & Ibert (2026, JFE) Mendeley Replication Archive ===")
    out_dir = RAW_DIR / "dahlquist_ibert"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    meta_url = "https://data.mendeley.com/public-api/datasets/xtx7tg6jpx/files?folder_id=root&version=2"
    try:
        r = requests.get(meta_url, headers=BROWSER_HEADERS, timeout=30)
        r.raise_for_status()
        files = r.json()
        for fobj in files:
            fname = fobj["filename"]
            dl_url = fobj["content_details"]["download_url"]
            expected_sha256 = fobj["content_details"].get("sha256_hash")
            dest = out_dir / fname
            rec = download_url(dl_url, dest, use_curl=True, timeout=300)
            rec["expected_sha256"] = expected_sha256
            if rec["status"] == "ok" and expected_sha256:
                rec["sha256_match"] = (rec["sha256"] == expected_sha256)
                print(f"       SHA-256 verified match: {rec['sha256_match']}")
            if rec["status"] == "ok" and dest.suffix.lower() == ".zip":
                with zipfile.ZipFile(dest, "r") as zf:
                    rec["zip_member_count"] = len(zf.namelist())
                    rec["zip_sample_members"] = zf.namelist()[:30]
                    print(f"       ZIP contains {len(zf.namelist())} entries")
            records.append(rec)
    except Exception as exc:
        print(f"  [ERR] Mendeley API error: {exc}")
        records.append({"url": meta_url, "status": "failed", "error": str(exc)})
    return records


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "livingston": acquire_livingston(),
        "shiller": acquire_shiller(),
        "yfinance": acquire_yfinance(),
        "fred": acquire_fred(),
        "cftc_tff": acquire_cftc_tff(),
        "dahlquist_ibert": acquire_dahlquist_ibert(),
    }
    manifest_path = RAW_DIR / "acquisition_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
