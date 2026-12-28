#!/usr/bin/env python3
"""
Cloud-hardened weekly CFTC Institutional Duo (ICE DXY + CME Nasdaq-100) binary sidecar builder.
Fetches public CFTC TFF Futures-Only annual ZIPs (zero auth), computes strictly causal
Dealer - Leveraged Money 52-week rolling z-scores (shifted +4 days: Tuesday -> Saturday 00:00 UTC),
and writes compact little-endian binary `cftc_duo_live.bin` with IEEE CRC32 payload validation.

Binary layout (exact parity with FTMO_Super_Engine.mq5 HotReloadCftcDuoBin):
  Header (24 bytes, <6I):
    magic = 0x43465437 ("CFT7"), version = 11701, n_rows, n_cols = 2, crc32_payload, reserved = 0
  Payload (n_rows * 16 bytes):
    ts_avail[n_rows] (<q, UTC epoch seconds, Saturday 00:00:00)
    z52_dxy[n_rows]  (<f, clipped [-3.0, +3.0])
    z52_nq[n_rows]   (<f, clipped [-3.0, +3.0])
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import zipfile
import zlib

import numpy as np
import pandas as pd
import requests

MAGIC = 0x43465437
VERSION = 11701
N_COLS = 2
MIN_DATE_STR = "2024-06-01"
DEFAULT_CACHE_DIR = Path(tempfile.gettempdir()) / "cftc_cache"
CFTC_URL_FMT = "https://www.cftc.gov/files/dea/history/fut_fin_txt_{yr}.zip"

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "application/zip,application/octet-stream,*/*;q=0.8",
}

SPECS = {
    "DXY": (["U.S. DOLLAR INDEX", "USD INDEX - ICE"], ""),
    "NQ":  (["NASDAQ MINI", "NASDAQ-100"], "MICRO|VOLATILITY"),
}


def fetch_year_zip(yr: int, cache_dir: Path, cur_yr: int, refresh_current: bool = True) -> Path | None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = cache_dir / f"cftc_fin_{yr}.zip"
    # Refresh both cur_yr and cur_yr - 1 so early-January updates to late-December CFTC reports are captured.
    need_dl = (not fp.exists() or fp.stat().st_size < 10000) or (refresh_current and yr >= cur_yr - 1)
    if not need_dl:
        return fp

    url = CFTC_URL_FMT.format(yr=yr)
    retry_delays = (3, 6)
    max_attempts = 1 + len(retry_delays)
    last_err: str = ""

    for attempt in range(1, max_attempts + 1):
        try:
            r = requests.get(url, headers=HTTP_HEADERS, timeout=45)
            if r.status_code == 200 and len(r.content) > 10000:
                tmp = fp.with_suffix(".zip.tmp")
                tmp.write_bytes(r.content)
                os.replace(tmp, fp)
                print(f"[DL] {fp.name}: {len(r.content):,} B (attempt {attempt})")
                return fp
            if r.status_code == 404 and yr == cur_yr:
                print(f"[INFO] CFTC {yr} ZIP not yet published (HTTP 404) -> skipping {yr}")
                return None
            last_err = f"HTTP {r.status_code} ({len(r.content)} B)"
        except Exception as exc:
            last_err = str(exc)

        if attempt < max_attempts:
            delay = retry_delays[attempt - 1]
            print(f"[WARN] Download attempt {attempt}/{max_attempts} failed for {yr} ({last_err}); retrying in {delay}s...")
            time.sleep(delay)

    if fp.exists() and fp.stat().st_size >= 10000:
        print(f"[WARN] Download failed for {yr} ({last_err}); using cached {fp.name}")
        return fp
    raise RuntimeError(f"Failed downloading {url} after {max_attempts} attempts: {last_err}")


def build_table(cache_dir: Path, start_yr: int, end_yr: int, refresh_current: bool) -> pd.DataFrame:
    raw = {k: [] for k in SPECS}
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    for yr in range(start_yr, end_yr + 1):
        fp = fetch_year_zip(yr, cache_dir, cur_yr=end_yr, refresh_current=refresh_current)
        if fp is None:
            continue
        with zipfile.ZipFile(fp) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith((".txt", ".csv"))]
            if not names:
                continue
            with zf.open(names[0]) as fh:
                df = pd.read_csv(fh, low_memory=False)
        cl = {c.strip().lower(): c for c in df.columns}
        mn = df[cl["market_and_exchange_names"]].astype(str).str.upper()
        dcol = (
            cl.get("report_date_as_yyyy-mm-dd")
            or cl.get("report_date_as_mm_dd_yyyy")
            or cl.get("as_of_date_in_form_yymmdd")
        )
        if not dcol:
            raise ValueError(f"Missing report date column in {fp.name}")
        if "yymmdd" in dcol.lower():
            dts = pd.to_datetime(df[dcol].astype(str).str.zfill(6), format="%y%m%d", utc=True, errors="coerce")
        else:
            dts = pd.to_datetime(df[dcol], utc=True, errors="coerce")
        oi = pd.to_numeric(df[cl["open_interest_all"]], errors="coerce")
        dlr = (
            pd.to_numeric(df[cl["dealer_positions_long_all"]], errors="coerce").fillna(0.0)
            - pd.to_numeric(df[cl["dealer_positions_short_all"]], errors="coerce").fillna(0.0)
        ) / oi
        lev = (
            pd.to_numeric(df[cl["lev_money_positions_long_all"]], errors="coerce").fillna(0.0)
            - pd.to_numeric(df[cl["lev_money_positions_short_all"]], errors="coerce").fillna(0.0)
        ) / oi
        dm = dlr - lev
        ts_sec = ((dts - epoch) // pd.Timedelta(seconds=1)).astype("int64").values
        for sym, (pats, excl) in SPECS.items():
            m = np.zeros(len(df), dtype=bool)
            for p in pats:
                m |= mn.str.contains(p, regex=False, na=False).values
            if excl:
                m &= ~mn.str.contains(excl, regex=True, na=False).values
            ok = m & dts.notna().values & (oi > 0).values & np.isfinite(dm.values)
            for t, v in zip(ts_sec[ok], dm.values[ok]):
                raw[sym].append((int(t), float(v)))

    ser_map = {}
    for sym, recs in raw.items():
        if len(recs) < 52:
            raise RuntimeError(f"Too few rows for {sym}: {len(recs)}")
        ser_map[sym] = pd.Series([v for _, v in recs], index=[t for t, _ in recs]).groupby(level=0).mean().sort_index()

    tbl = pd.DataFrame(ser_map).sort_index().ffill()
    for sym in ("DXY", "NQ"):
        mu = tbl[sym].rolling(52, min_periods=12).mean()
        sd = tbl[sym].rolling(52, min_periods=12).std().clip(lower=1e-6)
        tbl[f"{sym}_z52"] = ((tbl[sym] - mu) / sd).clip(-3.0, 3.0)
    # Strictly causal publish timestamp: Tuesday report + 4 days = Saturday 00:00:00 UTC
    tbl["ts_avail"] = tbl.index.values.astype(np.int64) + 4 * 86400
    tbl["dt_tue"] = pd.to_datetime(tbl.index.values, unit="s", utc=True).strftime("%Y-%m-%d")
    tbl = tbl.dropna(subset=["DXY_z52", "NQ_z52"]).reset_index(drop=True)
    sub = tbl[tbl["dt_tue"] >= MIN_DATE_STR].reset_index(drop=True)
    if len(sub) < 50:
        raise RuntimeError(f"Filtered table too small: {len(sub)}")
    return sub


def pack_binary(sub: pd.DataFrame) -> tuple[bytes, int]:
    ts = np.asarray(sub["ts_avail"].values, dtype="<i8")
    dxy = np.asarray(sub["DXY_z52"].values, dtype="<f4")
    nq = np.asarray(sub["NQ_z52"].values, dtype="<f4")
    n_rows = len(ts)
    payload = ts.tobytes() + dxy.tobytes() + nq.tobytes()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack("<6I", MAGIC, VERSION, n_rows, N_COLS, crc, 0)
    return header + payload, crc


def verify_binary(blob: bytes) -> dict:
    # Exact parity with FTMO_Super_Engine.mq5 HotReloadCftcDuoBin (L5800-L5836)
    if len(blob) < 40 or len(blob) > 65536:
        raise ValueError(f"Binary length out of MQL5 bounds [40, 65536]: {len(blob)}")
    magic, ver, n_rows, n_cols, crc_hdr, reserved = struct.unpack_from("<6I", blob, 0)
    if magic != MAGIC:
        raise ValueError(f"Bad magic: {hex(magic)}")
    if ver != VERSION:
        raise ValueError(f"Bad version: {ver}")
    if n_cols != N_COLS:
        raise ValueError(f"Bad n_cols: {n_cols}")
    if not (1 <= n_rows <= 2048):
        raise ValueError(f"Bad n_rows: {n_rows}")
    if reserved != 0:
        raise ValueError(f"Unexpected reserved: {reserved}")
    expected_len = 24 + n_rows * 16
    if len(blob) != expected_len:
        raise ValueError(f"Bad length: {len(blob)} != {expected_len}")
    payload = blob[24:]
    crc_calc = zlib.crc32(payload) & 0xFFFFFFFF
    if crc_calc != crc_hdr:
        raise ValueError(f"CRC mismatch: {hex(crc_calc)} != {hex(crc_hdr)}")
    ts = np.frombuffer(payload, dtype="<i8", count=n_rows, offset=0)
    dxy = np.frombuffer(payload, dtype="<f4", count=n_rows, offset=n_rows * 8)
    nq = np.frombuffer(payload, dtype="<f4", count=n_rows, offset=n_rows * 12)
    if not np.all(np.diff(ts) > 0):
        raise ValueError("Timestamps not strictly increasing")
    if not (np.all(np.isfinite(dxy)) and np.all(np.abs(dxy) <= 3.01)):
        raise ValueError("DXY z52 out of bounds [-3.01, +3.01]")
    if not (np.all(np.isfinite(nq)) and np.all(np.abs(nq) <= 3.01)):
        raise ValueError("NQ z52 out of bounds [-3.01, +3.01]")
    dt0 = datetime.fromtimestamp(int(ts[0]), tz=timezone.utc).strftime("%Y-%m-%d")
    dt1 = datetime.fromtimestamp(int(ts[-1]), tz=timezone.utc).strftime("%Y-%m-%d")
    return {
        "bytes": len(blob),
        "n_rows": int(n_rows),
        "crc32": f"0x{crc_calc:08X}",
        "sha256": hashlib.sha256(blob).hexdigest(),
        "min_avail_utc": dt0,
        "max_avail_utc": dt1,
        "max_avail_ts": int(ts[-1]),
        "last_dxy_z52": round(float(dxy[-1]), 5),
        "last_nq_z52": round(float(nq[-1]), 5),
    }


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_meta(meta_path: Path, info: dict) -> None:
    updated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        f"updated_utc={updated}",
        f"bytes={info['bytes']}",
        f"n_rows={info['n_rows']}",
        f"crc32={info['crc32']}",
        f"sha256={info['sha256']}",
        f"min_avail_utc={info['min_avail_utc']}",
        f"max_avail_utc={info['max_avail_utc']}",
        f"last_dxy_z52={info['last_dxy_z52']:.5f}",
        f"last_nq_z52={info['last_nq_z52']:.5f}",
        "status=PASS",
    ]
    atomic_write_bytes(meta_path, ("\n".join(lines) + "\n").encode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--out", type=Path, default=Path("cftc_duo_live.bin"))
    ap.add_argument("--meta-out", type=Path, default=None)
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--anti-downgrade", action="store_true")
    ap.add_argument("--soft-fail-if-fresh", type=float, default=0.0,
                    help="If >0, keep existing valid --out and exit 0 when fetch fails and age <= DAYS")
    ap.add_argument("--verify-only", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.verify_only is not None:
        info = verify_binary(args.verify_only.read_bytes())
        print(f"[VERIFY-ONLY PASS] {args.verify_only}: {info}")
        return

    old_bytes: bytes | None = None
    old_info: dict | None = None
    if args.out.exists():
        try:
            old_bytes = args.out.read_bytes()
            old_info = verify_binary(old_bytes)
        except Exception as exc:
            print(f"[WARN] Existing {args.out} failed validation ({exc})")
            old_bytes = None
            old_info = None

    cur_yr = datetime.now(timezone.utc).year
    start_yr = min(2023, cur_yr - 3)

    try:
        sub = build_table(
            args.cache_dir,
            start_yr=start_yr,
            end_yr=cur_yr,
            refresh_current=not args.no_refresh,
        )
        blob, _ = pack_binary(sub)
        info = verify_binary(blob)
    except Exception as exc:
        if args.soft_fail_if_fresh > 0.0 and old_info is not None:
            age_days = (time.time() - old_info["max_avail_ts"]) / 86400.0
            if age_days <= args.soft_fail_if_fresh:
                print(
                    f"[WARN] Transient CFTC fetch error ({exc}); existing {args.out} is fresh "
                    f"(age {age_days:.1f}d <= {args.soft_fail_if_fresh:.1f}d) -> keeping existing binary"
                )
                return
            print(
                f"[FATAL] CFTC fetch failed ({exc}) AND existing {args.out} is stale "
                f"(age {age_days:.1f}d > {args.soft_fail_if_fresh:.1f}d)!",
                file=sys.stderr,
            )
            raise
        raise

    if args.anti_downgrade and old_info is not None:
        if info["max_avail_ts"] < old_info["max_avail_ts"] or info["n_rows"] < old_info["n_rows"]:
            raise RuntimeError(
                f"Anti-downgrade triggered! new=(rows={info['n_rows']}, max={info['max_avail_utc']}) "
                f"< old=(rows={old_info['n_rows']}, max={old_info['max_avail_utc']})"
            )

    if old_bytes is not None and blob == old_bytes:
        print(
            f"[UNCHANGED] {args.out} identical "
            f"(bytes={info['bytes']}, n_rows={info['n_rows']}, crc32={info['crc32']}, "
            f"max_avail_utc={info['max_avail_utc']})"
        )
        if args.self_test:
            chk = verify_binary(args.out.read_bytes())
            assert chk == info
            print("[SELF-TEST PASS] Existing binary verified 100%.")
        return

    atomic_write_bytes(args.out, blob)
    print(f"[OK] Wrote {args.out}: {info}")
    if args.meta_out is not None:
        write_meta(args.meta_out, info)
        print(f"[OK] Wrote {args.meta_out}")

    if args.self_test:
        chk = verify_binary(args.out.read_bytes())
        assert chk == info
        print("[SELF-TEST PASS] CRC32, layout, monotonicity, bounds [-3.01,+3.01] verified 100%.")


if __name__ == "__main__":
    main()
