# Multi-Asset Macro PIT Vault

Automated daily point-in-time (PIT) macroeconomic & cross-asset microstructure table generator hosted on GitHub Actions.

## Output Schema (`multi_pit_live.bin`)
- Little-endian binary compact table (`<= 500` rolling UTC daily rows, `< 250 KB`)
- 32-byte header: `<qiiiIq` (`magic=113202601`, `version=11301`, `nd`, `nc=121`, `crc32`, `chk64`)
- Payload: `ts_utc[nd]` (`int64`, unix seconds at `00:00:00 UTC`) + `vals[nd][121]` (`float32`, columns `c000..c120`)

## Public Data Feeds
- CBOE Index CDN (`VIX`, `VIX9D`, `VIX3M`, `VVIX`, `SKEW`, `GVZ`, `OVX`, `VXD`, `VXN`, `RVX`, `DSPX`, `COR1M`, `COR3M`)
- Office of Financial Research (OFR) Repo Market Series (`DVP`, `TRI`)
- NY Fed Reference Rates (`SOFR`, `EFFR`)
- US Treasury Daily Yield & Real Yield Curves and Fiscal Data (`Operating Cash Balance`, `Deposits/Withdrawals`)
- Yahoo Finance Daily ETFs, Cross-Asset Futures, and Reference Indices
- Deterministic Calendar Effects

## Causality & Integrity
- Strict PIT causal lagging (+1d / +2d before `00:00:00 UTC` snapshot cutoff).
- Immutable historical vault prefix protected by SHA-256 verification (`multi_pit_history_lock.json`).
- Automated 5-Gate integrity audit before every publish (`multi_pit_live.bin`, `last_cloud_update.txt`).
