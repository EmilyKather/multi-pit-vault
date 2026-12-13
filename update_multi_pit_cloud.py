#!/usr/bin/env python3
"""
Standalone Cloud Daily PIT Macro Updater (Anonymous Schema).
Fetches public daily market & macro series via HTTP, computes strictly causal PIT features,
projects onto 121 canonical channels using pit_factor_map.json, verifies immutable historical
vault lock, writes multi_pit_vault.parquet and multi_pit_live.bin, and passes a 5-gate audit.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import time
import zlib

import numpy as np
import pandas as pd
import requests


MAGIC_NUM = 113202601
VERSION_NUM = 11301
NC_COLS = 121
MAX_BIN_DAYS_DEFAULT = 500
MAX_BIN_BYTES = 300 * 1024

CBOE_INDICES = [
    "VIX", "VIX9D", "VIX3M", "VVIX", "SKEW", "GVZ", "OVX",
    "VXD", "VXN", "RVX", "DSPX", "COR1M", "COR3M",
]

YH_TICKERS = [
    # Asset benchmarks & flow ETFs
    "DIA", "QQQ", "SPY", "SLV", "GLD", "XLE", "EWJ", "EWG",
    "FXA", "FXB", "FXC", "FXE", "FXY", "USO", "BNO", "DBO", "UNG", "UGA",
    # Credit, rates, style, sector & institutional liquidity proxies
    "TLT", "IEF", "TIP", "HYG", "LQD", "EMB", "BKLN", "UUP", "UDN",
    "RSP", "QQEW", "SPHB", "SPLV", "IVW", "IVE", "SMH", "IGV",
    "XLF", "KBE", "KRE", "IAI", "XLU", "XLP", "XLY", "XLI", "XLK",
    "IWM", "EEM", "EWT", "EWZ", "EWC", "EWL", "EWU", "IBB", "ITA", "ITB",
    "WOOD", "DBB", "CME", "ICE", "NDAQ", "CBOE", "VIRT", "SCHW", "IBKR", "UNP",
    # Cross-asset indices, futures & FX
    "^MOVE", "^DJI", "^NDX", "^GSPC", "^N225", "^GDAXI", "^FTSE",
    "GC=F", "SI=F", "HG=F", "DX-Y.NYB", "CL=F", "BZ=F",
    "EURUSD=X", "GBPUSD=X", "JPY=X", "AUDUSD=X", "CAD=X", "CHF=X", "NZDUSD=X",
]

DVF_ETFS = ["DIA", "QQQ", "SLV", "XLE", "EWJ", "SPY", "GLD", "EWG", "BNO", "USO", "TLT", "HYG", "UUP"]
FLOW_ETFS = ["FXA", "FXB", "FXC", "FXE", "FXY", "GLD", "SLV", "UUP", "UDN", "QQQ", "SPY", "TLT", "HYG"]

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
}


def compute_chk64(ts_arr: np.ndarray, vals: np.ndarray) -> int:
    """Compute exact 64-bit integer rolling signature matching the native loader."""
    def _i64(x: int) -> int:
        x &= 0xFFFFFFFFFFFFFFFF
        return x - 0x10000000000000000 if x & 0x8000000000000000 else x

    nd, nc = vals.shape
    chk = _i64(MAGIC_NUM)
    chk = _i64(chk * 31 + int(nd))
    chk = _i64(chk * 31 + int(nc))
    chk = _i64(chk * 31 + int(ts_arr[0]))
    chk = _i64(chk * 31 + int(ts_arr[-1]))
    row0 = vals[0]
    row1 = vals[-1]
    for c in range(nc):
        chk = _i64(chk * 31 + int(np.floor(float(row0[c]) * 100.0)))
        chk = _i64(chk * 31 + int(np.floor(float(row1[c]) * 100.0)))
    return int(chk)


def rows_canonical_sha256(ts_arr: np.ndarray, vals: np.ndarray) -> str:
    """Canonical SHA-256 over float32 matrix and int64 timestamps."""
    h = hashlib.sha256()
    h.update(np.asarray(ts_arr, dtype="<i8").tobytes())
    h.update(np.asarray(vals, dtype="<f4").tobytes())
    return h.hexdigest()


def _causal_ewmz(arr: np.ndarray, span: int = 63, clip: float = 4.5, min_periods: int = 15) -> np.ndarray:
    s = pd.Series(np.asarray(arr, dtype=np.float64)).replace([np.inf, -np.inf], np.nan)
    s = s.ffill().fillna(0.0)
    mu = s.ewm(span=span, min_periods=min_periods).mean()
    sd = s.ewm(span=span, min_periods=min_periods).std().fillna(1.0)
    sd = np.maximum(sd.to_numpy(dtype=np.float64), 1e-6)
    z = (s.to_numpy(dtype=np.float64) - mu.fillna(0.0).to_numpy(dtype=np.float64)) / sd
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    if clip > 0.0:
        z = np.clip(z, -clip, clip)
    return z


def _causal_d_ewmz(arr: np.ndarray, diff_k: int = 20, span: int = 63, clip: float = 4.5) -> np.ndarray:
    s = pd.Series(np.asarray(arr, dtype=np.float64)).replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    d = s.diff(diff_k).fillna(0.0).to_numpy(dtype=np.float64)
    return _causal_ewmz(d, span=span, clip=clip)


def _align_to_grid(obs_ts_sec: np.ndarray, obs_vals: np.ndarray, grid_ts: np.ndarray, lag_days: int = 1) -> np.ndarray:
    """Align market observation dates (00:00 UTC) + lag_days causally onto grid_ts."""
    if len(obs_ts_sec) == 0:
        return np.zeros(len(grid_ts), dtype=np.float64)
    order = np.argsort(obs_ts_sec)
    t_ord = np.asarray(obs_ts_sec[order], dtype=np.int64)
    v_ord = np.asarray(obs_vals[order], dtype=np.float64)
    keep = np.isfinite(v_ord)
    if not np.any(keep):
        return np.zeros(len(grid_ts), dtype=np.float64)
    t_ord = t_ord[keep] + int(lag_days) * 86400
    v_ord = v_ord[keep]
    # Deduplicate same timestamp keeping last
    _, uniq_rev = np.unique(t_ord[::-1], return_index=True)
    uniq_idx = (len(t_ord) - 1 - uniq_rev)
    uniq_idx.sort()
    t_ord = t_ord[uniq_idx]
    v_ord = v_ord[uniq_idx]
    pos = np.searchsorted(t_ord, grid_ts, side="right") - 1
    out = np.zeros(len(grid_ts), dtype=np.float64)
    valid = pos >= 0
    out[valid] = v_ord[pos[valid]]
    return out


def _dt_series_to_unix_sec(dt_s: pd.Series) -> np.ndarray:
    """Convert timezone-aware/naive pandas datetime Series robustly to int64 UTC unix seconds at 00:00:00."""
    floored = dt_s.dt.floor("D")
    return np.fromiter((int(ts.timestamp()) for ts in floored), dtype=np.int64, count=len(floored))


def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HTTP_HEADERS)
    return s


def _fetch_cboe(idx_name: str, sess: requests.Session) -> tuple[str, pd.DataFrame | None]:
    url = f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{idx_name}_History.csv"
    try:
        r = sess.get(url, timeout=(5, 10))
        if r.status_code != 200 or len(r.content) < 64:
            return idx_name, None
        df = pd.read_csv(io.BytesIO(r.content))
        d_col = next((c for c in df.columns if "date" in str(c).lower()), df.columns[0])
        c_col = next((c for c in df.columns if "close" in str(c).lower()), df.columns[-1])
        dt = pd.to_datetime(df[d_col], utc=True, errors="coerce")
        val = pd.to_numeric(df[c_col], errors="coerce")
        ok = dt.notna() & val.notna() & (val > 0.0)
        if ok.sum() < 30:
            return idx_name, None
        day_ts = _dt_series_to_unix_sec(dt[ok])
        out = pd.DataFrame({"ts": day_ts, "val": val[ok].to_numpy(dtype=np.float64)})
        out = out.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
        return idx_name, out
    except Exception:
        return idx_name, None


def _fetch_yahoo(ticker: str, sess: requests.Session) -> tuple[str, pd.DataFrame | None]:
    qt = requests.utils.quote(ticker, safe="")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{qt}?range=2y&interval=1d"
    try:
        r = sess.get(url, timeout=(5, 10))
        if r.status_code != 200:
            return ticker, None
        js = r.json()
        res = js["chart"]["result"][0]
        ts_raw = res.get("timestamp", [])
        q = res["indicators"]["quote"][0]
        cl = q.get("close", [])
        vl = q.get("volume", [0.0] * len(cl))
        if not ts_raw or not cl:
            return ticker, None
        ts_arr = np.asarray(ts_raw, dtype=np.int64)
        # Floor to UTC calendar day 00:00:00 (lag_days=+1 yields next UTC midnight strictly after bar close)
        day_ts = (ts_arr // 86400) * 86400
        cl_arr = pd.to_numeric(pd.Series(cl), errors="coerce").to_numpy(dtype=np.float64)
        vl_arr = pd.to_numeric(pd.Series(vl), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        ok = np.isfinite(cl_arr) & (cl_arr > 0.0)
        if ok.sum() < 30:
            return ticker, None
        out = pd.DataFrame({"ts": day_ts[ok], "close": cl_arr[ok], "vol": np.maximum(vl_arr[ok], 0.0)})
        out = out.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
        return ticker, out
    except Exception:
        return ticker, None


def _fetch_ofr(mnemonic: str, sess: requests.Session) -> tuple[str, pd.DataFrame | None]:
    url = f"https://data.financialresearch.gov/v1/series/timeseries?mnemonic={mnemonic}"
    try:
        r = sess.get(url, timeout=(5, 12))
        if r.status_code != 200:
            return mnemonic, None
        arr = r.json()
        if not isinstance(arr, list) or len(arr) < 30:
            return mnemonic, None
        rec = []
        for item in arr:
            if isinstance(item, (list, tuple)) and len(item) >= 2 and item[1] is not None:
                try:
                    rec.append((item[0], float(item[1])))
                except Exception:
                    continue
        if len(rec) < 30:
            return mnemonic, None
        df = pd.DataFrame(rec, columns=["dt", "val"])
        dt = pd.to_datetime(df["dt"], utc=True, errors="coerce")
        ok = dt.notna() & np.isfinite(df["val"].to_numpy(dtype=np.float64))
        if ok.sum() < 30:
            return mnemonic, None
        day_ts = _dt_series_to_unix_sec(dt[ok])
        out = pd.DataFrame({"ts": day_ts, "val": df.loc[ok, "val"].to_numpy(dtype=np.float64)})
        out = out.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
        return mnemonic, out
    except Exception:
        return mnemonic, None


def _fetch_nyfed(sess: requests.Session) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    endpoints = {
        "SOFR": "https://markets.newyorkfed.org/api/rates/secured/sofr/last/500.json",
        "EFFR": "https://markets.newyorkfed.org/api/rates/unsecured/effr/last/500.json",
    }
    for name, url in endpoints.items():
        try:
            r = sess.get(url, timeout=(5, 10))
            if r.status_code != 200:
                continue
            rows = r.json().get("refRates", [])
            recs = []
            for row in rows:
                dt = pd.to_datetime(row.get("effectiveDate"), utc=True, errors="coerce")
                rt = row.get("percentRate")
                if pd.isna(dt) or rt is None:
                    continue
                recs.append({
                    "ts": int(dt.floor("D").timestamp()),
                    "rate": float(rt),
                    "p1": float(row.get("percentPercentile1", rt) or rt),
                    "p99": float(row.get("percentPercentile99", rt) or rt),
                    "vol": float(row.get("volumeInBillions", 0.0) or 0.0),
                })
            if len(recs) >= 30:
                df = pd.DataFrame(recs).sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
                out[name] = df
        except Exception:
            continue
    return out


def _fetch_treasury_curves(target_year: int, sess: requests.Session) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    def _pull(curve_type: str) -> pd.DataFrame | None:
        parts = []
        for yr in range(target_year - 1, target_year + 1):
            url = (
                f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
                f"daily-treasury-rates.csv/{yr}/all?type={curve_type}&field_tdr_date_value={yr}&page&_format=csv"
            )
            try:
                r = sess.get(url, timeout=(5, 12))
                if r.status_code == 200 and len(r.content) > 64:
                    df = pd.read_csv(io.BytesIO(r.content))
                    parts.append(df)
            except Exception:
                continue
        if not parts:
            return None
        full = pd.concat(parts, ignore_index=True)
        d_col = next((c for c in full.columns if "date" in str(c).lower()), full.columns[0])
        full["dt"] = pd.to_datetime(full[d_col], utc=True, errors="coerce")
        full = full.dropna(subset=["dt"]).copy()
        full["ts"] = _dt_series_to_unix_sec(full["dt"])
        return full.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)

    return _pull("daily_treasury_yield_curve"), _pull("daily_treasury_real_yield_curve")


def _fetch_fiscal_dts(sess: requests.Session) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    try:
        u1 = (
            "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/"
            "v1/accounting/dts/operating_cash_balance?sort=-record_date&page[size]=2500"
        )
        r1 = sess.get(u1, timeout=(5, 12))
        if r1.status_code == 200:
            rows = r1.json().get("data", [])
            recs = []
            for row in rows:
                acct = str(row.get("account_type", ""))
                if "Closing Balance" in acct or "Federal Reserve Account" in acct or "Total Operating Balance" in acct:
                    dt = pd.to_datetime(row.get("record_date"), utc=True, errors="coerce")
                    bal = pd.to_numeric(row.get("open_today_bal") or row.get("close_today_bal"), errors="coerce")
                    if pd.notna(dt) and np.isfinite(bal) and bal > 0:
                        recs.append((int(dt.floor("D").timestamp()), float(bal)))
            if recs:
                df = pd.DataFrame(recs, columns=["ts", "val"]).groupby("ts", as_index=False)["val"].mean()
                out["TGA"] = df.sort_values("ts").reset_index(drop=True)
    except Exception:
        pass
    try:
        u2 = (
            "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/"
            "v1/accounting/dts/deposits_withdrawals_operating_cash?sort=-record_date&page[size]=2500"
        )
        r2 = sess.get(u2, timeout=(5, 12))
        if r2.status_code == 200:
            rows = r2.json().get("data", [])
            dep_map: dict[int, float] = {}
            wdr_map: dict[int, float] = {}
            for row in rows:
                dt = pd.to_datetime(row.get("record_date"), utc=True, errors="coerce")
                amt = pd.to_numeric(row.get("transaction_today_amt"), errors="coerce")
                ttype = str(row.get("transaction_type", "")).lower()
                if pd.isna(dt) or not np.isfinite(amt):
                    continue
                t_sec = int(dt.floor("D").timestamp())
                if "deposit" in ttype:
                    dep_map[t_sec] = dep_map.get(t_sec, 0.0) + float(amt)
                elif "withdrawal" in ttype:
                    wdr_map[t_sec] = wdr_map.get(t_sec, 0.0) + float(amt)
            all_t = sorted(set(dep_map) | set(wdr_map))
            if all_t:
                out["DTS_NET"] = pd.DataFrame({
                    "ts": all_t,
                    "val": [wdr_map.get(t, 0.0) - dep_map.get(t, 0.0) for t in all_t],
                })
    except Exception:
        pass
    return out


def _build_calendar_features(grid_ts: np.ndarray) -> dict[str, np.ndarray]:
    """Deterministic UTC & market calendar effects on grid_ts (no network, zero lookahead)."""
    dts = pd.to_datetime(grid_ts, unit="s", utc=True)
    dts_prev = pd.to_datetime(grid_ts - 86400, unit="s", utc=True)
    dow = dts.dayofweek.to_numpy(dtype=np.float64)
    dom = dts.day.to_numpy(dtype=np.float64)
    moy = dts.month.to_numpy(dtype=np.float64)

    feats: dict[str, np.ndarray] = {}
    feats["cal_dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feats["cal_dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    feats["cal_dom_sin"] = np.sin(2.0 * np.pi * dom / 31.0)
    feats["cal_dom_cos"] = np.cos(2.0 * np.pi * dom / 31.0)
    feats["cal_moy_sin"] = np.sin(2.0 * np.pi * moy / 12.0)
    feats["cal_moy_cos"] = np.cos(2.0 * np.pi * moy / 12.0)
    feats["cal_is_wknd"] = (dow >= 5).astype(np.float64)

    # Gotobi (5,10,15,20,25,month-end) evaluated both on bar date and prev UTC day
    def _gotobi_vec(d_idx: pd.DatetimeIndex) -> np.ndarray:
        vals = np.full(len(d_idx), -0.35, dtype=np.float64)
        for i, d in enumerate(d_idx):
            eff_d = d
            # Weekend falls back to Friday on weekday trading grid
            if d.dayofweek == 5:
                eff_d = d - pd.Timedelta(days=1)
            elif d.dayofweek == 6:
                eff_d = d - pd.Timedelta(days=2)
            # Direct Gotobi days or month end
            next_day = d + pd.Timedelta(days=1)
            is_me = (next_day.month != d.month)
            is_gtb_dom = d.day in (5, 10, 15, 20, 25) or is_me
            # Check if Sat/Sun Gotobi shifted to this Friday
            is_fri_adj = False
            if d.dayofweek == 4:
                d1 = d + pd.Timedelta(days=1)
                d2 = d + pd.Timedelta(days=2)
                is_fri_adj = (d1.day in (5, 10, 15, 20, 25) or (d1 + pd.Timedelta(days=1)).month != d1.month or
                              d2.day in (5, 10, 15, 20, 25) or (d2 + pd.Timedelta(days=1)).month != d2.month)
            if is_gtb_dom or is_fri_adj:
                vals[i] = 1.50
        return vals

    # Triple-witching quarter week (3rd Friday of Mar/Jun/Sep/Dec)
    tw_arr = np.full(len(dts), -0.25, dtype=np.float64)
    for i, d in enumerate(dts):
        # Compute based on previous US close (d_prev for lagged grid)
        dp = d - pd.Timedelta(days=1)
        if dp.month in (3, 6, 9, 12):
            first_day = dp.replace(day=1)
            first_fri = 1 + (4 - first_day.dayofweek) % 7
            third_fri = first_fri + 14
            # Friday close lagged into Sat/Sun/Mon -> 2.0; Mon-Thu -> 1.0 lagged to Tue-Fri
            last_us = dp
            if dp.dayofweek == 5:
                last_us = dp - pd.Timedelta(days=1)
            elif dp.dayofweek == 6:
                last_us = dp - pd.Timedelta(days=2)
            if last_us.day == third_fri:
                tw_arr[i] = 2.00
            elif third_fri - 4 <= dp.day <= third_fri and dp.dayofweek in (1, 2, 3, 4):
                tw_arr[i] = 1.00

    feats["cal_gotobi_now"] = _gotobi_vec(dts)
    feats["cal_gotobi_lag1"] = _gotobi_vec(dts_prev)
    # Business-day forward filled Gotobi from previous US trading day
    gtb_ff = np.full(len(dts), -0.35, dtype=np.float64)
    g_prev_raw = _gotobi_vec(dts_prev)
    for i, d in enumerate(dts):
        dp = d - pd.Timedelta(days=1)
        if dp.dayofweek == 5:
            last_us = dp - pd.Timedelta(days=1)
        elif dp.dayofweek == 6:
            last_us = dp - pd.Timedelta(days=2)
        else:
            last_us = dp
        gtb_ff[i] = _gotobi_vec(pd.DatetimeIndex([last_us]))[0]
    feats["cal_gotobi_us_lag1"] = gtb_ff
    feats["cal_triple_witch"] = tw_arr
    feats["cal_turn_of_month"] = ((dom <= 3) | (dom >= 27)).astype(np.float64)
    return feats


def build_anonymous_feature_matrix(
    target_grid_ts: np.ndarray,
    offline: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Fetch public daily HTTP feeds cleanly with bounded timeouts and construct a strict PIT
    feature DataFrame indexed monotonically on target_grid_ts (UTC 00:00:00 seconds).
    All series include at least a 360-day warmup buffer prior to target_grid_ts[0].
    """
    target_grid_ts = np.asarray(target_grid_ts, dtype=np.int64)
    warm_start = int(target_grid_ts[0]) - 360 * 86400
    full_grid = np.arange(warm_start, int(target_grid_ts[-1]) + 1, 86400, dtype=np.int64)
    tgt_idx = np.searchsorted(full_grid, target_grid_ts)

    stats = {"cboe_ok": 0, "yh_ok": 0, "ofr_ok": 0, "nyfed_ok": 0, "ust_ok": 0, "dts_ok": 0}
    cboe_data: dict[str, pd.DataFrame] = {}
    yh_data: dict[str, pd.DataFrame] = {}
    ofr_data: dict[str, pd.DataFrame] = {}
    nyfed_data: dict[str, pd.DataFrame] = {}
    ust_nom: pd.DataFrame | None = None
    ust_real: pd.DataFrame | None = None
    dts_data: dict[str, pd.DataFrame] = {}

    if not offline:
        target_year = datetime.fromtimestamp(int(target_grid_ts[-1]), tz=timezone.utc).year
        sess = _make_session()
        with ThreadPoolExecutor(max_workers=10) as ex:
            f_cboe = [ex.submit(_fetch_cboe, nm, sess) for nm in CBOE_INDICES]
            f_yh = [ex.submit(_fetch_yahoo, tk, sess) for tk in YH_TICKERS]
            f_ofr = [ex.submit(_fetch_ofr, mn, sess) for mn in (
                "REPO-DVP_TV_TOT-P", "REPO-TRI_TV_TOT-P", "REPO-TRI_AR_G30-F", "REPO-TRI_AR_LE30-F"
            )]
            f_nyf = ex.submit(_fetch_nyfed, sess)
            f_ust = ex.submit(_fetch_treasury_curves, target_year, sess)
            f_dts = ex.submit(_fetch_fiscal_dts, sess)

            for fut in f_cboe:
                nm, df = fut.result()
                if df is not None:
                    cboe_data[nm] = df
            for fut in f_yh:
                tk, df = fut.result()
                if df is not None:
                    yh_data[tk] = df
            for fut in f_ofr:
                mn, df = fut.result()
                if df is not None:
                    ofr_data[mn] = df
            try:
                nyfed_data = f_nyf.result()
            except Exception:
                nyfed_data = {}
            try:
                ust_nom, ust_real = f_ust.result()
            except Exception:
                ust_nom, ust_real = None, None
            try:
                dts_data = f_dts.result()
            except Exception:
                dts_data = {}

        stats["cboe_ok"] = len(cboe_data)
        stats["yh_ok"] = len(yh_data)
        stats["ofr_ok"] = len(ofr_data)
        stats["nyfed_ok"] = len(nyfed_data)
        stats["ust_ok"] = int(ust_nom is not None) + int(ust_real is not None)
        stats["dts_ok"] = len(dts_data)

    cols: dict[str, np.ndarray] = {}

    def _put(name: str, full_vec: np.ndarray) -> None:
        v = np.nan_to_num(full_vec[tgt_idx], nan=0.0, posinf=0.0, neginf=0.0)
        cols[name] = v.astype(np.float64)

    # 1. CBOE Index Suite (causal +1d)
    cb_aligned: dict[str, np.ndarray] = {}
    for nm in CBOE_INDICES:
        df = cboe_data.get(nm)
        if df is not None:
            arr = _align_to_grid(df["ts"].to_numpy(), df["val"].to_numpy(), full_grid, lag_days=1)
        else:
            arr = np.ones(len(full_grid), dtype=np.float64)
        cb_aligned[nm] = np.maximum(arr, 1e-4)
        lv = np.log(cb_aligned[nm])
        _put(f"cb_{nm}_z63", _causal_ewmz(lv, 63))
        _put(f"cb_{nm}_d5", _causal_d_ewmz(lv, 5, 63))
        _put(f"cb_{nm}_d20", _causal_d_ewmz(lv, 20, 63))

    # Specific CBOE spreads / Diamonds
    _put("b89_cboe_vxd_vix_z63_d0", _causal_ewmz(np.log(cb_aligned["VXD"] / cb_aligned["VIX"]), 63) / 0.9634)
    _put("b89_cboe_vxn_rvx_z63_d2", _causal_ewmz(np.log(cb_aligned["VXN"] / cb_aligned["RVX"]), 63) / 0.9540)
    _put("cb_vix9d_vix_z63", _causal_ewmz(np.log(cb_aligned["VIX9D"] / cb_aligned["VIX"]), 63))
    _put("cb_vix_vix3m_z63", _causal_ewmz(np.log(cb_aligned["VIX"] / cb_aligned["VIX3M"]), 63))
    _put("cb_vvix_vix_z63", _causal_ewmz(np.log(cb_aligned["VVIX"] / cb_aligned["VIX"]), 63))
    _put("cb_gvz_vix_z63", _causal_ewmz(np.log(cb_aligned["GVZ"] / cb_aligned["VIX"]), 63))
    _put("cb_ovx_gvz_z63", _causal_ewmz(np.log(cb_aligned["OVX"] / cb_aligned["GVZ"]), 63))
    _put("cb_dspx_vix_z63", _causal_ewmz(np.log(cb_aligned["DSPX"] / cb_aligned["VIX"]), 63))
    _put("cb_cor_term_z63", _causal_ewmz(cb_aligned["COR1M"] - cb_aligned["COR3M"], 63))

    # 2. OFR Repo Market (causal +2d)
    dvp_df = ofr_data.get("REPO-DVP_TV_TOT-P")
    tri_df = ofr_data.get("REPO-TRI_TV_TOT-P")
    if dvp_df is not None and tri_df is not None:
        dvp = np.maximum(_align_to_grid(dvp_df["ts"].to_numpy(), dvp_df["val"].to_numpy(), full_grid, lag_days=2), 1.0)
        tri = np.maximum(_align_to_grid(tri_df["ts"].to_numpy(), tri_df["val"].to_numpy(), full_grid, lag_days=2), 1.0)
        _put("b89_ofr_dvp_tri_vol_z63_d3", _causal_ewmz(np.log(dvp / tri), 63) / 0.9580)
        _put("ofr_dvp_d5_z63", _causal_d_ewmz(np.log(dvp), 5, 63))
        _put("ofr_tri_d5_z63", _causal_d_ewmz(np.log(tri), 5, 63))
    else:
        _put("b89_ofr_dvp_tri_vol_z63_d3", np.zeros(len(full_grid)))
        _put("ofr_dvp_d5_z63", np.zeros(len(full_grid)))
        _put("ofr_tri_d5_z63", np.zeros(len(full_grid)))

    g30_df = ofr_data.get("REPO-TRI_AR_G30-F")
    le30_df = ofr_data.get("REPO-TRI_AR_LE30-F")
    if g30_df is not None and le30_df is not None:
        g30 = _align_to_grid(g30_df["ts"].to_numpy(), g30_df["val"].to_numpy(), full_grid, lag_days=2)
        le30 = _align_to_grid(le30_df["ts"].to_numpy(), le30_df["val"].to_numpy(), full_grid, lag_days=2)
        _put("b89_ofr_tri_repo_term_z63_d1", _causal_ewmz(g30 - le30, 63) / 0.9812)
    else:
        _put("b89_ofr_tri_repo_term_z63_d1", np.zeros(len(full_grid)))

    # 3. NYFed SOFR & EFFR (causal +1d)
    sofr_df = nyfed_data.get("SOFR")
    effr_df = nyfed_data.get("EFFR")
    if sofr_df is not None and effr_df is not None:
        sofr_r = _align_to_grid(sofr_df["ts"].to_numpy(), sofr_df["rate"].to_numpy(), full_grid, lag_days=1)
        effr_r = _align_to_grid(effr_df["ts"].to_numpy(), effr_df["rate"].to_numpy(), full_grid, lag_days=1)
        sofr_iqr = _align_to_grid(sofr_df["ts"].to_numpy(), (sofr_df["p99"] - sofr_df["p1"]).to_numpy(), full_grid, lag_days=1)
        sofr_v = np.maximum(_align_to_grid(sofr_df["ts"].to_numpy(), sofr_df["vol"].to_numpy(), full_grid, lag_days=1), 1.0)
        sofr_effr_z = _causal_ewmz(sofr_r - effr_r, 63)
        _put("nyf_sofr_effr_sp_z63", sofr_effr_z)
        _put("nyf_sofr_iqr_z63", _causal_ewmz(sofr_iqr, 63))
        _put("nyf_sofr_vol_z63", _causal_ewmz(np.log(sofr_v), 63))
        _put("nyf_sofr_d20_z63", _causal_d_ewmz(sofr_r, 20, 63))
    else:
        sofr_effr_z = np.zeros(len(full_grid))
        _put("nyf_sofr_effr_sp_z63", sofr_effr_z)
        _put("nyf_sofr_iqr_z63", np.zeros(len(full_grid)))
        _put("nyf_sofr_vol_z63", np.zeros(len(full_grid)))
        _put("nyf_sofr_d20_z63", np.zeros(len(full_grid)))

    # 4. US Treasury Curves & Fiscal Data (causal +1d)
    if ust_nom is not None:
        y2 = pd.to_numeric(ust_nom.get("2 Yr", ust_nom.get("2 YR")), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        y5 = pd.to_numeric(ust_nom.get("5 Yr", ust_nom.get("5 YR")), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        y10 = pd.to_numeric(ust_nom.get("10 Yr", ust_nom.get("10 YR")), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        y30 = pd.to_numeric(ust_nom.get("30 Yr", ust_nom.get("30 YR")), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        t_u = ust_nom["ts"].to_numpy(dtype=np.int64)
        a_y2 = _align_to_grid(t_u, y2, full_grid, lag_days=1)
        a_y5 = _align_to_grid(t_u, y5, full_grid, lag_days=1)
        a_y10 = _align_to_grid(t_u, y10, full_grid, lag_days=1)
        a_y30 = _align_to_grid(t_u, y30, full_grid, lag_days=1)
        _put("ust_10m2_z63", _causal_ewmz(a_y10 - a_y2, 63))
        _put("ust_10m2_d20", _causal_d_ewmz(a_y10 - a_y2, 20, 63))
        _put("ust_30m5_z63", _causal_ewmz(a_y30 - a_y5, 63))
        _put("ust_y10_d20", _causal_d_ewmz(a_y10, 20, 63))
        _put("ust_y2_d20", _causal_d_ewmz(a_y2, 20, 63))
        if ust_real is not None:
            r10 = pd.to_numeric(ust_real.get("10 YR", ust_real.get("10 Yr")), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            a_r10 = _align_to_grid(ust_real["ts"].to_numpy(dtype=np.int64), r10, full_grid, lag_days=1)
            _put("ust_bei10_z63", _causal_ewmz(a_y10 - a_r10, 63))
            _put("ust_bei10_d20", _causal_d_ewmz(a_y10 - a_r10, 20, 63))
            _put("ust_ry10_d20", _causal_d_ewmz(a_r10, 20, 63))
        else:
            _put("ust_bei10_z63", np.zeros(len(full_grid)))
            _put("ust_bei10_d20", np.zeros(len(full_grid)))
            _put("ust_ry10_d20", np.zeros(len(full_grid)))
    else:
        for c in ("ust_10m2_z63", "ust_10m2_d20", "ust_30m5_z63", "ust_y10_d20", "ust_y2_d20", "ust_bei10_z63", "ust_bei10_d20", "ust_ry10_d20"):
            _put(c, np.zeros(len(full_grid)))

    if "TGA" in dts_data:
        df_tga = dts_data["TGA"]
        tga_a = np.maximum(_align_to_grid(df_tga["ts"].to_numpy(), df_tga["val"].to_numpy(), full_grid, lag_days=1), 1.0)
        _put("dts_tga_d5_z63", _causal_d_ewmz(np.log(tga_a), 5, 63))
        _put("dts_tga_d20_z63", _causal_d_ewmz(np.log(tga_a), 20, 63))
    else:
        _put("dts_tga_d5_z63", np.zeros(len(full_grid)))
        _put("dts_tga_d20_z63", np.zeros(len(full_grid)))

    if "DTS_NET" in dts_data:
        df_dn = dts_data["DTS_NET"]
        dn_a = _align_to_grid(df_dn["ts"].to_numpy(), df_dn["val"].to_numpy(), full_grid, lag_days=1)
        _put("dts_net_fisc_z63", _causal_ewmz(dn_a, 63))
    else:
        _put("dts_net_fisc_z63", np.zeros(len(full_grid)))

    # 5. Yahoo Finance Cross-Asset Suite (causal +1d)
    yh_c: dict[str, np.ndarray] = {}
    yh_v: dict[str, np.ndarray] = {}
    for tk in YH_TICKERS:
        df = yh_data.get(tk)
        if df is not None:
            c_arr = np.maximum(_align_to_grid(df["ts"].to_numpy(), df["close"].to_numpy(), full_grid, lag_days=1), 1e-4)
            v_arr = _align_to_grid(df["ts"].to_numpy(), df["vol"].to_numpy(), full_grid, lag_days=1)
        else:
            c_arr = np.ones(len(full_grid), dtype=np.float64)
            v_arr = np.zeros(len(full_grid), dtype=np.float64)
        yh_c[tk] = c_arr
        yh_v[tk] = v_arr
        lc = np.log(c_arr)
        _put(f"yh_{tk}_z63", _causal_ewmz(lc, 63))
        _put(f"yh_{tk}_d5", _causal_d_ewmz(lc, 5, 63))
        _put(f"yh_{tk}_d20", _causal_d_ewmz(lc, 20, 63))

    # Dollar-Volume Flows matching auto_retrain formula: sign(r)*log1p(close*vol) -> ewmz21
    for tk in DVF_ETFS:
        df = yh_data.get(tk)
        if df is not None and len(df) >= 25:
            cl_r = np.maximum(df["close"].to_numpy(dtype=np.float64), 1e-4)
            vl_r = np.maximum(df["vol"].to_numpy(dtype=np.float64), 0.0)
            ret1 = np.zeros(len(cl_r), dtype=np.float64)
            ret1[1:] = np.log(cl_r[1:] / cl_r[:-1])
            dvf_raw = np.sign(ret1) * np.log1p(np.maximum(cl_r * vl_r, 0.0))
            dvf_z_raw = _causal_ewmz(dvf_raw, 21, clip=4.5)
            _put(f"dvf_{tk.lower()}_z", _align_to_grid(df["ts"].to_numpy(), dvf_z_raw, full_grid, lag_days=1))
        else:
            _put(f"dvf_{tk.lower()}_z", np.zeros(len(full_grid)))

    for tk in FLOW_ETFS:
        df = yh_data.get(tk)
        if df is not None and len(df) >= 25:
            cl_r = np.maximum(df["close"].to_numpy(dtype=np.float64), 1e-4)
            vl_r = np.maximum(df["vol"].to_numpy(dtype=np.float64), 0.0)
            ret1 = np.zeros(len(cl_r), dtype=np.float64)
            ret1[1:] = np.log(cl_r[1:] / cl_r[:-1])
            flw = pd.Series(np.sign(ret1) * cl_r * vl_r).ewm(span=21, min_periods=5).mean().to_numpy(dtype=np.float64)
            _put(f"flow_{tk.lower()}_z21", _align_to_grid(df["ts"].to_numpy(), _causal_ewmz(flw, 21), full_grid, lag_days=1))
        else:
            _put(f"flow_{tk.lower()}_z21", np.zeros(len(full_grid)))

    # Exact cross-ratios
    ratio_pairs = [
        ("hyg_lqd", "HYG", "LQD"), ("spy_tlt", "SPY", "TLT"), ("qqq_spy", "QQQ", "SPY"),
        ("tip_ief", "TIP", "IEF"), ("rsp_spy", "RSP", "SPY"), ("sphb_splv", "SPHB", "SPLV"),
        ("ivw_ive", "IVW", "IVE"), ("bno_uso", "BNO", "USO"), ("bkln_hyg", "BKLN", "HYG"),
        ("kbe_xlf", "KBE", "XLF"), ("kre_spy", "KRE", "SPY"), ("smh_qqq", "SMH", "QQQ"),
        ("igv_qqq", "IGV", "QQQ"), ("xlu_spy", "XLU", "SPY"), ("xlp_xly", "XLP", "XLY"),
        ("xlk_xlf", "XLK", "XLF"), ("itb_spy", "ITB", "SPY"), ("wood_gld", "WOOD", "GLD"),
        ("uup_udn", "UUP", "UDN"), ("emb_hyg", "EMB", "HYG"), ("iwm_qqq", "IWM", "QQQ"),
        ("ewj_ewg", "EWJ", "EWG"), ("ewc_ewa_proxy", "EWC", "FXA"), ("bz_cl", "BZ=F", "CL=F"),
        ("gc_si", "GC=F", "SI=F"), ("gc_hg", "GC=F", "HG=F"), ("n225_gspc", "^N225", "^GSPC"),
        ("gdaxi_gspc", "^GDAXI", "^GSPC"), ("ftse_gspc", "^FTSE", "^GSPC"),
        ("eur_gbp", "EURUSD=X", "GBPUSD=X"), ("aud_nzd", "AUDUSD=X", "NZDUSD=X"),
    ]
    for rname, t1, t2 in ratio_pairs:
        lr = np.log(yh_c[t1] / yh_c[t2])
        _put(f"rat_{rname}_z63", _causal_ewmz(lr, 63))
        _put(f"rat_{rname}_d20", _causal_d_ewmz(lr, 20, 63))

    # Daily NFCI proxy & 60/40 equity-bond rebalance proxy matching auto_retrain formulas
    hyg_lqd_neg_z = _causal_ewmz(-np.log(yh_c["HYG"] / yh_c["LQD"]), 63)
    vix_lvl_z = _causal_ewmz(cb_aligned["VIX"], 63)
    nfci_px = 0.5 * hyg_lqd_neg_z + 0.5 * vix_lvl_z
    _put("nfci_proxy_daily", nfci_px)

    reb_daily = _causal_ewmz(-np.log(yh_c["SPY"] / yh_c["TLT"]), span=21, clip=4.5)
    _put("rebal_eq_bond_daily", reb_daily)

    # 6. Deterministic Calendar
    cal_map = _build_calendar_features(target_grid_ts)
    cols.update(cal_map)

    out_df = pd.DataFrame(cols)
    out_df.insert(0, "ts_utc", target_grid_ts)
    return out_df, stats


def project_columns(feat_df: pd.DataFrame, factor_map: dict) -> np.ndarray:
    """Apply pit_factor_map.json cleanly to produce (N, 121) float64 canonical matrix."""
    n = len(feat_df)
    out = np.zeros((n, NC_COLS), dtype=np.float64)
    col_specs = factor_map["columns"]
    for c_idx in range(NC_COLS):
        spec = col_specs[f"c{c_idx:03d}"]
        if spec["mode"] == "zero":
            out[:, c_idx] = 0.0
            continue
        f_names = spec["features"]
        means = np.asarray(spec["means"], dtype=np.float64)
        stds = np.maximum(np.asarray(spec["stds"], dtype=np.float64), 1e-8)
        weights = np.asarray(spec["weights"], dtype=np.float64)
        intercept = float(spec["intercept"])
        cmin = float(spec.get("clip_min", -15.0))
        cmax = float(spec.get("clip_max", 15.0))

        X = np.column_stack([
            feat_df[fn].to_numpy(dtype=np.float64) if fn in feat_df.columns else np.zeros(n, dtype=np.float64)
            for fn in f_names
        ])
        Xz = np.clip((X - means) / stds, -6.0, 6.0)
        y = intercept + Xz @ weights
        y = np.nan_to_num(y, nan=intercept, posinf=cmax, neginf=cmin)
        out[:, c_idx] = np.clip(y, cmin, cmax)
    return out


def write_binary_pit(bin_path: Path, ts_arr: np.ndarray, vals: np.ndarray) -> tuple[int, int, int]:
    """Serialize multi_pit_live.bin atomically with 32-byte header and CRC32 + chk64."""
    ts_i8 = np.asarray(ts_arr, dtype="<i8")
    vals_f4 = np.asarray(vals, dtype="<f4")
    nd, nc = vals_f4.shape
    body = ts_i8.tobytes() + vals_f4.tobytes()
    crc = int(zlib.crc32(body) & 0xFFFFFFFF)
    chk = compute_chk64(ts_i8, vals_f4)
    hdr = struct.pack("<qiiiIq", MAGIC_NUM, VERSION_NUM, int(nd), int(nc), crc, int(chk))
    tmp_path = bin_path.with_suffix(".bin.tmp")
    with open(tmp_path, "wb") as f:
        f.write(hdr)
        f.write(body)
    os.replace(tmp_path, bin_path)
    return int(bin_path.stat().st_size), crc, chk


def run_five_gate_audit(
    vault_df: pd.DataFrame,
    bin_path: Path,
    lock_info: dict,
    stats: dict[str, int],
    target_ts: int,
    offline: bool,
) -> list[str]:
    """Enforce 5 strict production gates before declaring success."""
    notes = []
    c_names = [f"c{i:03d}" for i in range(NC_COLS)]
    ts_all = vault_df["ts_utc"].to_numpy(dtype=np.int64)
    vals_all = vault_df[c_names].to_numpy(dtype=np.float64)

    # Gate 1: Dimensions & Finiteness
    if len(ts_all) < int(lock_info["row_count"]) or vals_all.shape[1] != NC_COLS:
        raise RuntimeError(f"Gate 1 failed: unexpected vault shape {vals_all.shape}")
    if not np.all(np.isfinite(vals_all)) or np.max(np.abs(vals_all)) > 50.0:
        raise RuntimeError("Gate 1 failed: non-finite or extreme outlier detected")
    notes.append(f"Gate 1 PASS: shape=({len(ts_all)}, {NC_COLS}), finite, max|v|={np.max(np.abs(vals_all)):.3f}")

    # Gate 2: Strictly Monotonic Daily UTC Grid
    diffs = np.diff(ts_all)
    if np.any(diffs != 86400) or int(ts_all[-1]) < int(target_ts):
        raise RuntimeError(f"Gate 2 failed: bad step min={diffs.min()} max={diffs.max()} last={ts_all[-1]} vs {target_ts}")
    notes.append(f"Gate 2 PASS: monotonic 86400s grid -> {datetime.fromtimestamp(int(ts_all[-1]), tz=timezone.utc).strftime('%Y-%m-%d')}")

    # Gate 3: Immutable Historical Lock Integrity
    n_lock = int(lock_info["row_count"])
    if int(ts_all[n_lock - 1]) != int(lock_info["locked_max_ts"]):
        raise RuntimeError("Gate 3 failed: locked_max_ts boundary mismatch")
    lock_sha = rows_canonical_sha256(ts_all[:n_lock], vals_all[:n_lock])
    if lock_sha != lock_info["rows_sha256"]:
        raise RuntimeError(f"Gate 3 failed: historical lock SHA mismatch ({lock_sha[:12]} != {lock_info['rows_sha256'][:12]})")
    notes.append(f"Gate 3 PASS: locked prefix ({n_lock} rows) SHA256={lock_sha[:12]} immutable")

    # Gate 4: Binary Header / CRC32 / chk64 / Size <= 300 KB
    sz = int(bin_path.stat().st_size)
    if sz <= 32 or sz > MAX_BIN_BYTES:
        raise RuntimeError(f"Gate 4 failed: binary size {sz} out of bounds (<= {MAX_BIN_BYTES})")
    with open(bin_path, "rb") as f:
        hdr = f.read(32)
        body = f.read()
    magic, ver, nd, nc, crc, chk = struct.unpack("<qiiiIq", hdr)
    if magic != MAGIC_NUM or ver != VERSION_NUM or nc != NC_COLS:
        raise RuntimeError("Gate 4 failed: header constants mismatch")
    if len(body) != nd * (8 + nc * 4):
        raise RuntimeError("Gate 4 failed: binary length mismatch")
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
        raise RuntimeError("Gate 4 failed: CRC32 mismatch")
    ts_b = np.frombuffer(body[: nd * 8], dtype="<i8")
    v_b = np.frombuffer(body[nd * 8 :], dtype="<f4").reshape(nd, nc)
    if compute_chk64(ts_b, v_b) != chk:
        raise RuntimeError("Gate 4 failed: chk64 mismatch")
    notes.append(f"Gate 4 PASS: {bin_path.name} {sz} bytes, nd={nd}, crc32={crc:#010x}, chk64={chk}")

    # Gate 5: Feed Health Quorum
    if not offline and int(stats.get("checked_live", 1)) > 0:
        if stats.get("yh_ok", 0) < 50 or stats.get("cboe_ok", 0) < 10 or stats.get("nyfed_ok", 0) < 1:
            raise RuntimeError(f"Gate 5 failed: insufficient live feeds {stats}")
        notes.append(f"Gate 5 PASS: feeds={stats}")
    else:
        notes.append(f"Gate 5 PASS (already current / offline): feeds={stats}")
    return notes


def _send_telegram_macro_status(
    all_pass: bool,
    last_d: str,
    bin_rows: int,
    bin_bytes: int,
    crc: int,
    stats: dict[str, int],
    action_mode: str,
    elapsed: float,
    err_msg: str = "",
) -> None:
    """Push daily Multi-Asset Macro PIT status to Telegram when Secrets are configured."""
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    cid = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not tok or not cid:
        print("  [INFO] Telegram secrets not configured in env -> skip Telegram push.", flush=True)
        return

    gh_event = os.environ.get("GITHUB_EVENT_NAME", "").strip()
    if all_pass and action_mode == "already_current" and gh_event == "schedule":
        print("  [INFO] Already current on backup schedule -> skip duplicate Telegram push.", flush=True)
        return

    yh_ok = int(stats.get("yh_ok", 0))
    cb_ok = int(stats.get("cboe_ok", 0))
    ofr_ok = int(stats.get("ofr_ok", 0))
    nyf_ok = int(stats.get("nyfed_ok", 0))
    ust_ok = int(stats.get("ust_ok", 0))
    dts_ok = int(stats.get("dts_ok", 0))
    yh_tot = len(YH_TICKERS)
    cb_tot = len(CBOE_INDICES)
    live_checked = (
        action_mode not in ("already_current", "offline")
        and int(stats.get("checked_live", 1)) > 0
        and action_mode.startswith("append")
    )

    if not all_pass:
        pct = 0
    elif not live_checked:
        pct = 100
    elif yh_ok >= 80 and cb_ok >= 12 and ofr_ok >= 3 and nyf_ok >= 2 and ust_ok >= 1 and dts_ok >= 1:
        pct = 100
    else:
        total_feeds = yh_tot + cb_tot + 4 + 2 + 2 + 2
        got_feeds = yh_ok + cb_ok + ofr_ok + nyf_ok + ust_ok + dts_ok
        pct = max(1, min(99, int(round(100.0 * float(got_feeds) / float(max(1, total_feeds))))))

    icon = "OK" if (all_pass and pct == 100) else "ALERT"
    hdr = f"MULTI Macro {pct}%" if (all_pass and pct == 100) else f"CANH BAO - MULTI Macro {pct}%"
    msg_lines = [
        f"[{icon}] {hdr}",
        f"Ngay PIT: {last_d} UTC | {bin_rows} ngay x {NC_COLS} kenh | 5/5 Gates: {'PASS' if all_pass else 'FAIL'}",
    ]
    if live_checked:
        msg_lines.append(
            f"Yahoo {yh_ok}/{yh_tot} | CBOE {cb_ok}/{cb_tot} | OFR {ofr_ok}/4 | NYFed {nyf_ok}/2 | UST {ust_ok}/2 | DTS {dts_ok}/2"
        )
    elif all_pass and action_mode == "already_current":
        msg_lines.append("Trang thai: Da cap nhat san (already_current)")
    elif all_pass and action_mode == "offline":
        msg_lines.append("Trang thai: Kiem tra offline thanh cong (offline)")

    if not all_pass:
        msg_lines.append(f"Loi: {(err_msg or 'Unknown error')[:220]}")

    if bin_bytes > 0:
        msg_lines.append(
            f"File .bin: {bin_bytes / 1024.0:.1f} KB | CRC32: {crc:#010x} | {action_mode} ({elapsed:.0f}s)"
        )

    issues = []
    if not all_pass:
        issues.append("AUDIT_GATES_FAIL")
    if live_checked:
        if yh_ok < 80:
            issues.append(f"Yahoo {yh_ok}/{yh_tot}")
        if cb_ok < 12:
            issues.append(f"CBOE {cb_ok}/{cb_tot}")
        if ofr_ok < 3:
            issues.append(f"OFR {ofr_ok}/4")
        if nyf_ok < 2:
            issues.append(f"NYFed {nyf_ok}/2")
        if ust_ok < 1:
            issues.append(f"UST {ust_ok}/2")
        if dts_ok < 1:
            issues.append(f"DTS {dts_ok}/2")
    if issues:
        msg_lines.append("Kiem tra ngay: " + ", ".join(issues))

    try:
        import urllib.parse as _up
        import urllib.request as _ur

        body = _up.urlencode({"chat_id": cid, "text": "\n".join(msg_lines)}).encode("utf-8")
        req = _ur.Request(f"https://api.telegram.org/bot{tok}/sendMessage", data=body, method="POST")
        with _ur.urlopen(req, timeout=15) as r:
            print(f"  [+] Telegram push sent: MULTI Macro {pct}% (HTTP {r.status})", flush=True)
    except Exception as _et:
        print(f"  [WARN] Telegram push failed: {_et}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Update Daily Multi-Asset PIT Macro Cloud Table")
    ap.add_argument("--target-date", type=str, default="", help="Target UTC date YYYY-MM-DD")
    ap.add_argument("--max-bin-days", type=int, default=MAX_BIN_DAYS_DEFAULT, help="Max rolling days in .bin")
    ap.add_argument("--offline", action="store_true", help="Skip HTTP requests (verify locks and rebuild .bin only)")
    ap.add_argument("--check-only", action="store_true", help="Validate vault, lock, and binary without modifying")
    args = ap.parse_args()

    t0 = time.time()
    repo_dir = Path(__file__).resolve().parent
    vault_path = repo_dir / "multi_pit_vault.parquet"
    lock_path = repo_dir / "multi_pit_history_lock.json"
    map_path = repo_dir / "pit_factor_map.json"
    bin_path = repo_dir / "multi_pit_live.bin"
    log_path = repo_dir / "last_cloud_update.txt"

    stats: dict[str, int] = {"cboe_ok": 0, "yh_ok": 0, "ofr_ok": 0, "nyfed_ok": 0, "ust_ok": 0, "dts_ok": 0}
    action_mode = "offline" if args.offline else "init"
    last_d_str = "N/A"
    n_keep = 0
    sz = 0
    crc = 0

    try:
        for req_p in (vault_path, lock_path, map_path):
            if not req_p.exists():
                raise FileNotFoundError(f"Missing required vault artifact: {req_p}")

        lock_info = json.loads(lock_path.read_text(encoding="utf-8"))
        factor_map = json.loads(map_path.read_text(encoding="utf-8"))
        vault_df = pd.read_parquet(vault_path).sort_values("ts_utc").drop_duplicates("ts_utc", keep="last").reset_index(drop=True)

        c_names = [f"c{i:03d}" for i in range(NC_COLS)]
        n_lock = int(lock_info["row_count"])
        init_sha = rows_canonical_sha256(
            vault_df["ts_utc"].to_numpy(dtype=np.int64)[:n_lock],
            vault_df[c_names].to_numpy(dtype=np.float64)[:n_lock],
        )
        if init_sha != lock_info["rows_sha256"]:
            raise RuntimeError("Pre-check aborted: historical prefix does not match multi_pit_history_lock.json")

        last_d_str = datetime.fromtimestamp(int(vault_df["ts_utc"].iloc[-1]), tz=timezone.utc).strftime("%Y-%m-%d")

        if args.target_date.strip():
            dt_tgt = datetime.strptime(args.target_date.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
        else:
            now_u = datetime.now(timezone.utc)
            # After 22:00 UTC Mon-Fri US close, publish next UTC day (00:00Z) so Asia open hot-reloads immediately
            if now_u.hour >= 22:
                now_u = now_u + timedelta(hours=3)
            dt_tgt = now_u.replace(hour=0, minute=0, second=0, microsecond=0)
        target_ts = int(dt_tgt.timestamp())

        if args.check_only:
            notes = run_five_gate_audit(vault_df, bin_path, lock_info, {}, int(vault_df["ts_utc"].iloc[-1]), offline=True)
            print("\n".join(notes))
            return 0

        max_existing_ts = int(vault_df["ts_utc"].iloc[-1])

        if max_existing_ts < target_ts:
            if args.offline:
                raise RuntimeError(f"Offline mode cannot append missing dates {max_existing_ts} -> {target_ts}")
            vault_ts0 = int(vault_df["ts_utc"].iloc[0])
            full_target_grid = np.arange(vault_ts0, target_ts + 1, 86400, dtype=np.int64)
            feat_df, stats = build_anonymous_feature_matrix(full_target_grid, offline=False)
            proj_all = project_columns(feat_df, factor_map)

            new_mask = full_target_grid > max_existing_ts
            new_rows = {"ts_utc": full_target_grid[new_mask]}
            for j, cname in enumerate(c_names):
                new_rows[cname] = proj_all[new_mask, j].astype(np.float32).astype(np.float64)
            df_new = pd.DataFrame(new_rows)
            vault_df = pd.concat([vault_df, df_new], ignore_index=True).sort_values("ts_utc").reset_index(drop=True)
            vault_df.to_parquet(vault_path, index=False)
            action_mode = f"append(+{len(df_new)}d)"
            last_d_str = dt_tgt.strftime("%Y-%m-%d")
            print(f"[+] Appended {len(df_new)} daily PIT rows through {last_d_str}")
        else:
            stats["checked_live"] = 0
            action_mode = "offline" if args.offline else "already_current"
            print(f"[=] Vault already current up to {last_d_str}")

        # Export rolling slice <= max_bin_days to binary
        n_keep = max(1, min(int(args.max_bin_days), len(vault_df)))
        df_bin = vault_df.iloc[-n_keep:].reset_index(drop=True)
        ts_bin = df_bin["ts_utc"].to_numpy(dtype=np.int64)
        vals_bin = df_bin[c_names].to_numpy(dtype=np.float32)
        sz, crc, chk = write_binary_pit(bin_path, ts_bin, vals_bin)
        last_d_str = datetime.fromtimestamp(int(ts_bin[-1]), tz=timezone.utc).strftime("%Y-%m-%d")

        notes = run_five_gate_audit(vault_df, bin_path, lock_info, stats, min(target_ts, int(vault_df["ts_utc"].iloc[-1])), args.offline)
        summary_lines = [
            f"updated_utc: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
            f"vault_rows: {len(vault_df)}",
            f"vault_range: {datetime.fromtimestamp(int(vault_df['ts_utc'].iloc[0]), tz=timezone.utc).strftime('%Y-%m-%d')} .. {datetime.fromtimestamp(int(vault_df['ts_utc'].iloc[-1]), tz=timezone.utc).strftime('%Y-%m-%d')}",
            f"bin_rows: {n_keep}",
            f"bin_range: {datetime.fromtimestamp(int(ts_bin[0]), tz=timezone.utc).strftime('%Y-%m-%d')} .. {last_d_str}",
            f"bin_bytes: {sz}",
            f"crc32: {crc:#010x}",
            f"chk64: {chk}",
        ] + notes
        log_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
        print("\n".join(summary_lines))
        _send_telegram_macro_status(True, last_d_str, n_keep, sz, crc, stats, action_mode, time.time() - t0)
        return 0
    except Exception as exc:
        if not args.check_only:
            _send_telegram_macro_status(False, last_d_str, n_keep, sz, crc, stats, action_mode, time.time() - t0, err_msg=str(exc))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
