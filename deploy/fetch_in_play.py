"""
Resumable Raspberry Pi downloader for "stocks in play" data (2016-2023).

Fetches historical market data from Alpaca's SIP data API only (never imports
or calls trading/order endpoints, and never requests data after 2024-01-01T00:00Z).

Stages:
  sweep   - Monthly RAW bars for 1-4 letter A-Z tickers plus 5-letter tickers
            in <out>/listed.json; writes <out>/symbols.json.
  daily   - Daily RAW and SPLIT bars for kept symbols (zero-volume rows dropped);
            writes <out>/daily/<nnn>.csv.gz.
  open    - 5-minute SPLIT bars at 09:30 NY for eligible stocks and their 14-day
            lookback; writes <out>/open/<YYYY-MM>.csv.gz.
  minutes - Computes <out>/top.csv.gz (top 50 by opening relative volume) and
            downloads 1-minute SPLIT bars (09:30-15:59 NY); writes
            <out>/minute/<YYYY-MM>.csv.gz.
  quotes  - SIP quotes in [entry-10s, entry) for picks in --picks CSV; writes
            <out>/quotes.csv.

How to run on the Pi (from repo root):
    .venv/bin/python -m deploy.fetch_in_play --out ~/in_play --stage all
    .venv/bin/python -m deploy.fetch_in_play --out ~/in_play --stage quotes --picks picks.csv

What to copy back to the laptop:
    symbols.json, daily/, open/, top.csv.gz, minute/, quotes.csv
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, time as dt_time, timedelta, timezone
import itertools
import json
from pathlib import Path
import string
import time
from typing import Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from deploy.fetch_minute_bars import (
    PACE_SECONDS,
    RETRY_DELAYS,
    _write_json_atomic,
    check_disk_space,
    make_client,
)
from live.engine.calendar import is_trading_day

DATA_START = date(2016, 1, 1)
DATA_END = date(2023, 12, 31)
MAX_END_UTC = datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc)

SWEEP_BATCH = 200
DAILY_BATCH = 50
OPEN_BATCH = 200

LOOKBACK = 14
MIN_AVG_VOLUME = 1_000_000
MIN_ATR = 0.50
MIN_OPEN = 5.0
MIN_RVOL = 1.0
TOP_N = 50
GAP_DAYS = 30
MIN_MONTH_VOLUME = 7_000_000

DEFAULT_OUT = Path.home() / "in_play"
NY_TZ = ZoneInfo("America/New_York")
# NA, NAN and NULL can be tickers: only an empty field is missing.
CSV_NA = {"keep_default_na": False, "na_values": [""]}

TEST_TICKERS = {
    "ZVZZT", "ZWZZT", "ZXZZT", "ZJZZT", "ZBZX", "ZTEST", "ZTST", "ZVV",
    "ZEXIT", "ZIEXT", "ZXIET", "CBO", "CBX", "NTEST", "ATEST", "MTEST",
    "PTEST", "ZAZZT", "ZBZZT", "ZCZZT",
}

DAILY_COLUMNS = [
    "symbol", "date", "open", "high", "low", "close", "volume",
    "trade_count", "vwap", "adj_open", "adj_high", "adj_low",
    "adj_close", "adj_volume",
]
OPEN_COLUMNS = [
    "symbol", "date", "open", "high", "low", "close", "volume", "trade_count", "vwap",
]
MINUTE_COLUMNS = [
    "symbol", "timestamp", "open", "high", "low", "close", "volume", "trade_count", "vwap",
]
ELIG_COLUMNS = ["symbol", "date", "seg", "factor", "avg_volume", "atr", "eligible"]
TOP_COLUMNS = ["date", "symbol", "seg", "rvol", "rank", "raw_open", "factor", "avg_volume", "atr"]
QUOTE_COLUMNS = ["date", "symbol", "entry_time", "n_quotes", "median_half_spread_bps"]


def build_request(
    kind: str,
    symbols: list[str] | str,
    start: datetime,
    end: datetime,
    *,
    timeframe: str | None = None,
    adjustment: str | None = None,
):
    """Build an Alpaca SIP bar or quote request with asof='-' and end <= 2024-01-01T00:00Z."""
    end_utc = end.astimezone(timezone.utc) if end.tzinfo else end.replace(tzinfo=timezone.utc)
    if end_utc > MAX_END_UTC:
        raise ValueError(
            f"Request end {end_utc.isoformat()} is after {MAX_END_UTC.isoformat()}"
        )

    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest, StockQuotesRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    if kind == "quotes":
        return StockQuotesRequest(
            symbol_or_symbols=symbols,
            start=start,
            end=end,
            feed=DataFeed.SIP,
            asof="-",
        )

    if kind == "bars":
        tf_map = {
            "Month": TimeFrame.Month,
            "Day": TimeFrame.Day,
            "5Min": TimeFrame(5, TimeFrameUnit.Minute),
            "1Min": TimeFrame.Minute,
        }
        adj_map = {
            "RAW": Adjustment.RAW,
            "SPLIT": Adjustment.SPLIT,
        }
        if timeframe not in tf_map:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        if adjustment not in adj_map:
            raise ValueError(f"Explicit adjustment RAW or SPLIT required, got: {adjustment}")
        return StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=tf_map[timeframe],
            start=start,
            end=end,
            adjustment=adj_map[adjustment],
            feed=DataFeed.SIP,
            asof="-",
        )

    raise ValueError(f"Unknown request kind: {kind}")


def in_quiet_window(now: datetime) -> bool:
    """Return True when local time is in [08:35, 09:15) (Pi daily job shares rate limit)."""
    t = now.time()
    return dt_time(8, 35) <= t < dt_time(9, 15)


def _call(
    fn: Callable,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = datetime.now,
):
    """Wait outside quiet window, call fn with RETRY_DELAYS, then sleep PACE_SECONDS."""
    while in_quiet_window(now()):
        sleep(60)
    result = None
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            result = fn()
            break
        except Exception:
            if attempt >= len(RETRY_DELAYS):
                raise
            sleep(RETRY_DELAYS[attempt])
    sleep(PACE_SECONDS)
    return result


def _split_df_by_symbol(df: pd.DataFrame, requested_symbols: list[str] | str) -> dict[str, pd.DataFrame]:
    """Split an Alpaca .df response into {symbol: DataFrame} handling empty and MultiIndex."""
    if df is None or df.empty:
        return {}
    if isinstance(df.index, pd.MultiIndex):
        return {
            str(sym): df.xs(sym, level=0)
            for sym in df.index.get_level_values(0).unique()
        }
    if isinstance(requested_symbols, str):
        return {requested_symbols: df}
    if len(requested_symbols) == 1:
        return {requested_symbols[0]: df}
    return {}


def _flat_bars(df: pd.DataFrame | None) -> pd.DataFrame:
    """An Alpaca .df response as plain columns (symbol, timestamp UTC, prices); test tickers dropped."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["symbol", "timestamp"] + OPEN_COLUMNS[2:])
    out = df.rename_axis(index=["symbol", "timestamp"]).reset_index()
    out["symbol"] = out["symbol"].astype(str)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    return out[~out["symbol"].isin(TEST_TICKERS)].reindex(columns=["symbol", "timestamp"] + OPEN_COLUMNS[2:])


def _extract_utc_timestamps(df: pd.DataFrame) -> pd.DatetimeIndex:
    if "timestamp" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        return pd.DatetimeIndex(pd.to_datetime(df["timestamp"], utc=True))
    return pd.DatetimeIndex(pd.to_datetime(df.index, utc=True))


def _write_csv_gz_atomic(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    df.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(path)


def _write_csv_atomic(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def _sweep_candidates(out_dir: Path) -> list[str]:
    """All 1-4 letter A-Z tickers plus 5-letter alphabetic tickers from <out>/listed.json."""
    listed_path = Path(out_dir) / "listed.json"
    if not listed_path.exists():
        raise SystemExit(
            f"Missing {listed_path}. Place a JSON list of listed symbols there before running sweep."
        )
    listed_raw = json.loads(listed_path.read_text(encoding="utf-8"))
    five_letter = sorted(
        {
            s.strip().upper()
            for s in listed_raw
            if isinstance(s, str)
            and len(s.strip()) == 5
            and s.strip().isalpha()
            and s.strip().isascii()
        }
        - TEST_TICKERS
    )

    one_to_four: list[str] = []
    letters = string.ascii_uppercase
    for length in range(1, 5):
        for tup in itertools.product(letters, repeat=length):
            sym = "".join(tup)
            if sym not in TEST_TICKERS:
                one_to_four.append(sym)

    seen = set(one_to_four)
    candidates = list(one_to_four)
    for sym in five_letter:
        if sym not in seen:
            seen.add(sym)
            candidates.append(sym)
    return candidates


def stage_sweep(
    client,
    out_dir: Path,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = datetime.now,
) -> dict:
    """Sweep monthly RAW bars to find symbols with max monthly volume >= MIN_MONTH_VOLUME."""
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    symbols_path = out_dir / "symbols.json"
    print("[sweep] starting...", flush=True)

    if symbols_path.exists():
        summary = json.loads(symbols_path.read_text(encoding="utf-8"))
        print(
            f"[sweep] skipped (symbols.json exists): swept={summary.get('swept', 0)} "
            f"with_data={summary.get('with_data', 0)} kept={len(summary.get('kept', []))} "
            f"({time.monotonic() - t0:.1f}s)",
            flush=True,
        )
        return summary

    candidates = [s for s in _sweep_candidates(out_dir) if s not in TEST_TICKERS]
    sweep_dir = out_dir / "sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    # Group by first letter, chunking ~100 requests (100 * SWEEP_BATCH symbols) per file.
    by_letter: dict[str, list[str]] = {}
    for sym in candidates:
        by_letter.setdefault(sym[0], []).append(sym)

    chunk_size = 100 * SWEEP_BATCH
    start_dt = datetime(DATA_START.year, DATA_START.month, DATA_START.day, tzinfo=timezone.utc)
    end_dt = MAX_END_UTC

    all_stats: dict[str, dict] = {}
    files_written = 0

    for letter in sorted(by_letter):
        group = by_letter[letter]
        for idx, offset in enumerate(range(0, len(group), chunk_size), 1):
            key = f"{letter}{idx}"
            chunk_path = sweep_dir / f"{key}.json"
            if chunk_path.exists():
                chunk_data = json.loads(chunk_path.read_text(encoding="utf-8"))
                all_stats.update(chunk_data)
                continue

            chunk_syms = group[offset : offset + chunk_size]
            chunk_data: dict[str, dict] = {}
            for b in range(0, len(chunk_syms), SWEEP_BATCH):
                batch = chunk_syms[b : b + SWEEP_BATCH]
                req = build_request("bars", batch, start_dt, end_dt, timeframe="Month", adjustment="RAW")
                df = _call(lambda r=req: client.get_stock_bars(r).df, sleep=sleep, now=now)
                for sym, sdf in _split_df_by_symbol(df, batch).items():
                    if sym in TEST_TICKERS:
                        continue
                    cols = {str(c).lower(): c for c in sdf.columns}
                    vol_col = cols.get("volume")
                    if vol_col is None:
                        continue
                    vols = pd.to_numeric(sdf[vol_col], errors="coerce").dropna()
                    pos = vols[vols > 0]
                    if not pos.empty:
                        chunk_data[sym] = {
                            "months": int(len(pos)),
                            "max_volume": float(pos.max()),
                        }
            _write_json_atomic(chunk_path, chunk_data)
            files_written += 1
            print(f"[sweep] {key}: {len(chunk_data)} with data ({time.monotonic() - t0:.0f}s)", flush=True)
            all_stats.update(chunk_data)

    kept = sorted(
        sym
        for sym, info in all_stats.items()
        if sym not in TEST_TICKERS and info.get("max_volume", 0) >= MIN_MONTH_VOLUME
    )
    summary = {
        "swept": len(candidates),
        "with_data": len(all_stats),
        "kept": kept,
    }
    _write_json_atomic(symbols_path, summary)
    print(
        f"[sweep] done: files={files_written} swept={summary['swept']} "
        f"with_data={summary['with_data']} kept={len(kept)} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    return summary


def _normalize_daily_side(df_by_sym: dict[str, pd.DataFrame], cols: list[str]) -> pd.DataFrame:
    frames = []
    for sym, sdf in df_by_sym.items():
        if sym in TEST_TICKERS or sdf.empty:
            continue
        work = sdf.copy()
        work.columns = [str(c).lower() for c in work.columns]
        ts = _extract_utc_timestamps(work)
        dates = ts.tz_convert(NY_TZ).strftime("%Y-%m-%d")
        part = pd.DataFrame({"symbol": sym, "date": dates}, index=range(len(work)))
        for col in cols:
            part[col] = work[col].to_numpy() if col in work.columns else np.nan
        frames.append(part)
    if not frames:
        return pd.DataFrame(columns=["symbol", "date"] + cols)
    return pd.concat(frames, ignore_index=True)


def stage_daily(
    client,
    out_dir: Path,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = datetime.now,
) -> dict:
    """Download daily RAW and SPLIT bars for kept symbols in batches of DAILY_BATCH."""
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    symbols_path = out_dir / "symbols.json"
    if not symbols_path.exists():
        raise SystemExit(f"Missing {symbols_path}. Run sweep first.")

    kept = [
        s for s in json.loads(symbols_path.read_text(encoding="utf-8")).get("kept", [])
        if s not in TEST_TICKERS
    ]
    daily_dir = out_dir / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)

    start_dt = datetime(DATA_START.year, DATA_START.month, DATA_START.day, tzinfo=timezone.utc)
    end_dt = MAX_END_UTC

    raw_cols = ["open", "high", "low", "close", "volume", "trade_count", "vwap"]
    split_cols = ["open", "high", "low", "close", "volume"]

    files_written = 0
    files_skipped = 0
    total_rows = 0

    print(f"[daily] starting ({len(kept)} symbols)...", flush=True)
    for batch_idx, offset in enumerate(range(0, len(kept), DAILY_BATCH)):
        dest = daily_dir / f"{batch_idx:03d}.csv.gz"
        if dest.exists():
            files_skipped += 1
            continue

        batch = kept[offset : offset + DAILY_BATCH]
        raw_req = build_request("bars", batch, start_dt, end_dt, timeframe="Day", adjustment="RAW")
        split_req = build_request("bars", batch, start_dt, end_dt, timeframe="Day", adjustment="SPLIT")

        raw_df = _call(lambda r=raw_req: client.get_stock_bars(r).df, sleep=sleep, now=now)
        split_df = _call(lambda r=split_req: client.get_stock_bars(r).df, sleep=sleep, now=now)

        raw_norm = _normalize_daily_side(_split_df_by_symbol(raw_df, batch), raw_cols)
        split_norm = _normalize_daily_side(_split_df_by_symbol(split_df, batch), split_cols)

        if not raw_norm.empty:
            raw_norm = raw_norm[pd.to_numeric(raw_norm["volume"], errors="coerce").fillna(0) > 0]

        if raw_norm.empty or split_norm.empty:
            merged = pd.DataFrame(columns=DAILY_COLUMNS)
        else:
            split_norm = split_norm.rename(columns={c: f"adj_{c}" for c in split_cols})
            raw_norm = raw_norm.drop_duplicates(subset=["symbol", "date"], keep="last")
            split_norm = split_norm.drop_duplicates(subset=["symbol", "date"], keep="last")
            merged = pd.merge(raw_norm, split_norm, on=["symbol", "date"], how="inner")
            merged = merged.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
            merged = merged[DAILY_COLUMNS]

        _write_csv_gz_atomic(dest, merged)
        files_written += 1
        total_rows += len(merged)
        if files_written % 10 == 0:
            print(f"[daily] {batch_idx + 1} batches, {total_rows:,} rows ({time.monotonic() - t0:.0f}s)", flush=True)

    print(
        f"[daily] done: written={files_written} skipped={files_skipped} "
        f"rows={total_rows:,} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    return {"written": files_written, "skipped": files_skipped, "rows": total_rows}


def load_daily(out_dir: Path) -> pd.DataFrame:
    """Load all daily/<nnn>.csv.gz files with sensible dtypes."""
    daily_dir = Path(out_dir) / "daily"
    files = sorted(daily_dir.glob("*.csv.gz")) if daily_dir.exists() else []
    dtypes = {
        "symbol": str,
        "open": np.float64,
        "high": np.float64,
        "low": np.float64,
        "close": np.float64,
        "volume": np.float64,
        "trade_count": np.float64,
        "vwap": np.float64,
        "adj_open": np.float64,
        "adj_high": np.float64,
        "adj_low": np.float64,
        "adj_close": np.float64,
        "adj_volume": np.float64,
    }
    frames = []
    for f in files:
        df = pd.read_csv(f, compression="gzip", dtype=dtypes, parse_dates=["date"], **CSV_NA)
        if not df.empty:
            df = df[~df["symbol"].isin(TEST_TICKERS)]
            if not df.empty:
                frames.append(df)
    if not frames:
        empty = pd.DataFrame(columns=DAILY_COLUMNS)
        empty["date"] = pd.to_datetime(empty["date"])
        return empty
    out = pd.concat(frames, ignore_index=True)
    out["symbol"] = out["symbol"].astype(str)
    out["date"] = pd.to_datetime(out["date"])
    return out


def compute_eligible(daily: pd.DataFrame) -> pd.DataFrame:
    """Compute segments, 14-day pre-open avg_volume/atr (in day D raw units), and eligibility."""
    if daily is None or daily.empty:
        empty = pd.DataFrame(columns=ELIG_COLUMNS)
        empty["date"] = pd.to_datetime(empty["date"])
        return empty

    work = daily[["symbol", "date", "close", "adj_high", "adj_low", "adj_close", "adj_volume"]].copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)

    gap = work.groupby("symbol", sort=False)["date"].diff().dt.days
    work["seg"] = (gap > GAP_DAYS).fillna(False).groupby(work["symbol"], sort=False).cumsum().astype(int)

    adj_close = work["adj_close"].to_numpy(dtype=np.float64)
    close = work["close"].to_numpy(dtype=np.float64)
    factor = np.where(adj_close != 0, close / adj_close, np.nan)
    work["factor"] = factor

    prev_adj_close = work.groupby(["symbol", "seg"], sort=False)["adj_close"].shift(1)
    hl = work["adj_high"] - work["adj_low"]
    hc = (work["adj_high"] - prev_adj_close).abs()
    lc = (work["adj_low"] - prev_adj_close).abs()
    work["_tr"] = np.maximum(hl.to_numpy(dtype=np.float64), np.maximum(hc.to_numpy(dtype=np.float64), lc.to_numpy(dtype=np.float64)))

    prev_vol = work.groupby(["symbol", "seg"], sort=False)["adj_volume"].shift(1)
    mean_adj_vol = (
        prev_vol.groupby([work["symbol"], work["seg"]], sort=False)
        .rolling(LOOKBACK, min_periods=LOOKBACK)
        .mean()
        .reset_index(level=[0, 1], drop=True)
        .sort_index()
        .to_numpy(dtype=np.float64)
    )

    prev_tr = work.groupby(["symbol", "seg"], sort=False)["_tr"].shift(1)
    mean_tr = (
        prev_tr.groupby([work["symbol"], work["seg"]], sort=False)
        .rolling(LOOKBACK, min_periods=LOOKBACK)
        .mean()
        .reset_index(level=[0, 1], drop=True)
        .sort_index()
        .to_numpy(dtype=np.float64)
    )

    work["avg_volume"] = mean_adj_vol / factor
    work["atr"] = mean_tr * factor
    work["eligible"] = (work["avg_volume"] >= MIN_AVG_VOLUME) & (work["atr"] > MIN_ATR)
    work["eligible"] = work["eligible"].fillna(False).astype(bool)

    return work[ELIG_COLUMNS]


def open_fetch_list(elig: pd.DataFrame) -> dict[date, list[str]]:
    """Return {date: sorted symbols} needing 09:30 bars (day D and 14 prior rows in seg)."""
    if elig is None or elig.empty:
        return {}

    work = elig[["symbol", "date", "seg", "eligible"]].copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values(["symbol", "seg", "date"], kind="mergesort").reset_index(drop=True)

    rev = work.iloc[::-1]
    rev_needed = (
        rev["eligible"]
        .astype(int)
        .groupby([rev["symbol"], rev["seg"]], sort=False)
        .rolling(LOOKBACK + 1, min_periods=1)
        .max()
        .reset_index(level=[0, 1], drop=True)
    )
    needed = rev_needed.sort_index().to_numpy(dtype=bool)   # by row label: group order is not guaranteed

    needed_rows = work.loc[needed, ["date", "symbol"]]
    out: dict[date, list[str]] = {}
    for d, grp in needed_rows.groupby("date", sort=True):
        syms = sorted(grp["symbol"].unique().tolist())
        if syms:
            out[pd.Timestamp(d).date()] = syms
    return out


def stage_open(
    client,
    out_dir: Path,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = datetime.now,
) -> dict:
    """Download 09:30-09:34 NY 5-minute SPLIT bars for open_fetch_list, one file per month."""
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    open_dir = out_dir / "open"
    open_dir.mkdir(parents=True, exist_ok=True)

    print("[open] loading daily bars and computing eligible fetch list...", flush=True)
    daily = load_daily(out_dir)
    elig = compute_eligible(daily)
    del daily
    fetch_map = open_fetch_list(elig)
    del elig

    by_month: dict[str, list[tuple[date, list[str]]]] = {}
    for d in sorted(fetch_map):
        if not is_trading_day(d):
            continue
        syms = [s for s in fetch_map[d] if s not in TEST_TICKERS]
        if not syms:
            continue
        by_month.setdefault(d.strftime("%Y-%m"), []).append((d, syms))

    files_written = 0
    files_skipped = 0
    total_rows = 0

    for ym in sorted(by_month):
        dest = open_dir / f"{ym}.csv.gz"
        if dest.exists():
            files_skipped += 1
            continue

        m_t0 = time.monotonic()
        month_frames = []
        for d, syms in by_month[ym]:
            start_ny = datetime(d.year, d.month, d.day, 9, 30, 0, tzinfo=NY_TZ)
            end_ny = datetime(d.year, d.month, d.day, 9, 34, 59, tzinfo=NY_TZ)
            start_utc = start_ny.astimezone(timezone.utc)
            end_utc = end_ny.astimezone(timezone.utc)
            d_str = d.strftime("%Y-%m-%d")

            for i in range(0, len(syms), OPEN_BATCH):
                batch = syms[i : i + OPEN_BATCH]
                req = build_request("bars", batch, start_utc, end_utc, timeframe="5Min", adjustment="SPLIT")
                df = _call(lambda r=req: client.get_stock_bars(r).df, sleep=sleep, now=now)
                bars = _flat_bars(df)
                bars = bars[bars["timestamp"] == pd.Timestamp(start_utc)]
                if not bars.empty:
                    month_frames.append(bars.assign(date=d_str)[OPEN_COLUMNS])

        month_df = pd.concat(month_frames, ignore_index=True) if month_frames else pd.DataFrame(columns=OPEN_COLUMNS)
        _write_csv_gz_atomic(dest, month_df)
        files_written += 1
        total_rows += len(month_df)
        print(
            f"[open] {ym}: {len(month_df):,} rows ({time.monotonic() - m_t0:.1f}s)",
            flush=True,
        )

    print(
        f"[open] done: written={files_written} skipped={files_skipped} "
        f"rows={total_rows:,} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    return {"written": files_written, "skipped": files_skipped, "rows": total_rows}


def _load_opens(out_dir: Path) -> pd.DataFrame:
    open_dir = Path(out_dir) / "open"
    files = sorted(open_dir.glob("*.csv.gz")) if open_dir.exists() else []
    frames = []
    for f in files:
        df = pd.read_csv(
            f,
            compression="gzip",
            dtype={"symbol": str, "open": np.float64, "volume": np.float64},
            parse_dates=["date"],
            **CSV_NA,
        )
        if not df.empty:
            frames.append(df)
    if not frames:
        empty = pd.DataFrame(columns=OPEN_COLUMNS)
        empty["date"] = pd.to_datetime(empty["date"])
        return empty
    return pd.concat(frames, ignore_index=True)


def compute_top(elig: pd.DataFrame, opens: pd.DataFrame, top_n: int = TOP_N) -> pd.DataFrame:
    """Compute causal opening rvol and select top_n stocks per day."""
    if elig is None or elig.empty or opens is None or opens.empty:
        empty = pd.DataFrame(columns=TOP_COLUMNS)
        empty["date"] = pd.to_datetime(empty["date"])
        return empty

    work = elig[["symbol", "date", "seg", "factor", "avg_volume", "atr", "eligible"]].copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values(["symbol", "seg", "date"], kind="mergesort").reset_index(drop=True)

    op = opens[["symbol", "date", "open", "volume"]].copy()
    op["date"] = pd.to_datetime(op["date"])
    op = op.drop_duplicates(subset=["symbol", "date"], keep="last")
    op = op.rename(columns={"open": "_open_price", "volume": "_open_vol"})

    work = pd.merge(work, op, on=["symbol", "date"], how="left")
    work["_has_open"] = work["_open_price"].notna()
    work["_open_vol_filled"] = work["_open_vol"].fillna(0.0).astype(np.float64)

    prev_open_vol = work.groupby(["symbol", "seg"], sort=False)["_open_vol_filled"].shift(1)
    mean_open_vol = (
        prev_open_vol.groupby([work["symbol"], work["seg"]], sort=False)
        .rolling(LOOKBACK, min_periods=LOOKBACK)
        .mean()
        .reset_index(level=[0, 1], drop=True)
        .sort_index()
        .to_numpy(dtype=np.float64)
    )

    open_vol_arr = work["_open_vol_filled"].to_numpy(dtype=np.float64)
    work["rvol"] = np.where(mean_open_vol > 0, open_vol_arr / mean_open_vol, np.nan)
    work["raw_open"] = work["_open_price"].to_numpy(dtype=np.float64) * work["factor"].to_numpy(dtype=np.float64)

    keep = (
        work["eligible"].astype(bool)
        & work["_has_open"]
        & (work["raw_open"] > MIN_OPEN)
        & (work["rvol"] >= MIN_RVOL)
    )
    filtered = work.loc[keep].copy()
    if filtered.empty:
        empty = pd.DataFrame(columns=TOP_COLUMNS)
        empty["date"] = pd.to_datetime(empty["date"])
        return empty

    filtered = filtered.sort_values(["date", "rvol", "symbol"], ascending=[True, False, True], kind="mergesort")
    filtered["rank"] = filtered.groupby("date", sort=False).cumcount() + 1
    filtered = filtered.loc[filtered["rank"] <= top_n].reset_index(drop=True)
    return filtered[TOP_COLUMNS]


def stage_minutes(
    client,
    out_dir: Path,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = datetime.now,
) -> dict:
    """Write top.csv.gz and download 1-minute SPLIT bars (09:30-15:59 NY) per month."""
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    minute_dir = out_dir / "minute"
    minute_dir.mkdir(parents=True, exist_ok=True)
    top_path = out_dir / "top.csv.gz"

    print("[minutes] starting...", flush=True)
    if top_path.exists():
        top_df = pd.read_csv(top_path, compression="gzip", dtype={"symbol": str}, parse_dates=["date"], **CSV_NA)
    else:
        daily = load_daily(out_dir)
        elig = compute_eligible(daily)
        del daily
        opens = _load_opens(out_dir)
        top_df = compute_top(elig, opens, top_n=TOP_N)
        del elig, opens
        to_save = top_df.copy()
        if not to_save.empty:
            to_save["date"] = pd.to_datetime(to_save["date"]).dt.strftime("%Y-%m-%d")
        _write_csv_gz_atomic(top_path, to_save)

    if top_df.empty:
        print(f"[minutes] done: no top rows ({time.monotonic() - t0:.1f}s)", flush=True)
        return {"written": 0, "skipped": 0, "rows": 0}

    top_df["date"] = pd.to_datetime(top_df["date"])
    by_month: dict[str, list[tuple[date, list[str]]]] = {}
    for d_ts, grp in top_df.groupby("date", sort=True):
        d = pd.Timestamp(d_ts).date()
        syms = [s for s in grp["symbol"].astype(str).tolist() if s not in TEST_TICKERS]
        if syms:
            by_month.setdefault(d.strftime("%Y-%m"), []).append((d, syms))

    files_written = 0
    files_skipped = 0
    total_rows = 0

    for ym in sorted(by_month):
        dest = minute_dir / f"{ym}.csv.gz"
        if dest.exists():
            files_skipped += 1
            continue

        m_t0 = time.monotonic()
        month_frames = []
        for d, syms in by_month[ym]:
            start_ny = datetime(d.year, d.month, d.day, 9, 30, 0, tzinfo=NY_TZ)
            end_ny = datetime(d.year, d.month, d.day, 15, 59, 59, tzinfo=NY_TZ)
            start_utc = start_ny.astimezone(timezone.utc)
            end_utc = end_ny.astimezone(timezone.utc)

            for i in range(0, len(syms), OPEN_BATCH):
                batch = syms[i : i + OPEN_BATCH]
                req = build_request("bars", batch, start_utc, end_utc, timeframe="1Min", adjustment="SPLIT")
                df = _call(lambda r=req: client.get_stock_bars(r).df, sleep=sleep, now=now)
                bars = _flat_bars(df)
                if not bars.empty:
                    bars["timestamp"] = bars["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                    month_frames.append(bars[MINUTE_COLUMNS])

        month_df = pd.concat(month_frames, ignore_index=True) if month_frames else pd.DataFrame(columns=MINUTE_COLUMNS)
        _write_csv_gz_atomic(dest, month_df)
        files_written += 1
        total_rows += len(month_df)
        print(
            f"[minutes] {ym}: {len(month_df):,} rows ({time.monotonic() - m_t0:.1f}s)",
            flush=True,
        )

    print(
        f"[minutes] done: written={files_written} skipped={files_skipped} "
        f"rows={total_rows:,} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    return {"written": files_written, "skipped": files_skipped, "rows": total_rows}


def stage_quotes(
    client,
    out_dir: Path,
    picks_csv: Path,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = datetime.now,
) -> dict:
    """Fetch SIP quotes in [entry-10s, entry) for distinct (date, symbol, entry_time) picks."""
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    quotes_path = out_dir / "quotes.csv"

    picks = pd.read_csv(picks_csv, dtype={"date": str, "symbol": str, "entry_time": str}, **CSV_NA)
    distinct_keys: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for _, row in picks.iterrows():
        key = (str(row["date"]).strip(), str(row["symbol"]).strip(), str(row["entry_time"]).strip())
        if key[1] in TEST_TICKERS or key in seen:
            continue
        seen.add(key)
        distinct_keys.append(key)

    if quotes_path.exists():
        existing_df = pd.read_csv(quotes_path, dtype={"date": str, "symbol": str, "entry_time": str}, **CSV_NA)
        rows = existing_df.to_dict("records")
        done_keys = {
            (str(r["date"]).strip(), str(r["symbol"]).strip(), str(r["entry_time"]).strip())
            for r in rows
        }
    else:
        rows = []
        done_keys = set()

    pending = [k for k in distinct_keys if k not in done_keys]
    print(f"[quotes] starting ({len(pending)} pending, {len(done_keys)} skipped)...", flush=True)

    fetched = 0
    for idx, (d_str, sym, entry_str) in enumerate(pending, 1):
        d = date.fromisoformat(d_str)
        hh, mm = map(int, entry_str.split(":"))
        entry_ny = datetime(d.year, d.month, d.day, hh, mm, 0, tzinfo=NY_TZ)
        entry_utc = entry_ny.astimezone(timezone.utc)
        start_utc = entry_utc - timedelta(seconds=10)

        req = build_request("quotes", sym, start_utc, entry_utc)
        df = _call(lambda r=req: client.get_stock_quotes(r).df, sleep=sleep, now=now)
        sym_df = _split_df_by_symbol(df, sym).get(sym, pd.DataFrame())

        n_quotes = 0
        med_half_bps = np.nan
        if not sym_df.empty:
            work = sym_df.copy()
            work.columns = [str(c).lower() for c in work.columns]
            ts_utc = _extract_utc_timestamps(work)
            in_win = (ts_utc >= start_utc) & (ts_utc < entry_utc)
            work = work.loc[in_win]
            if not work.empty and "bid_price" in work.columns and "ask_price" in work.columns:
                bid = pd.to_numeric(work["bid_price"], errors="coerce")
                ask = pd.to_numeric(work["ask_price"], errors="coerce")
                valid = (bid > 0) & (ask > bid)
                if valid.any():
                    bid_v = bid[valid]
                    ask_v = ask[valid]
                    mid = (ask_v + bid_v) / 2.0
                    half_bps = 0.5 * ((ask_v - bid_v) / mid * 1e4)
                    n_quotes = int(valid.sum())
                    med_half_bps = float(half_bps.median())

        rows.append(
            {
                "date": d_str,
                "symbol": sym,
                "entry_time": entry_str,
                "n_quotes": n_quotes,
                "median_half_spread_bps": med_half_bps,
            }
        )
        fetched += 1
        if idx % 200 == 0:
            _write_csv_atomic(quotes_path, pd.DataFrame(rows, columns=QUOTE_COLUMNS))

    _write_csv_atomic(quotes_path, pd.DataFrame(rows, columns=QUOTE_COLUMNS))
    print(
        f"[quotes] done: fetched={fetched} skipped={len(done_keys)} "
        f"total={len(rows)} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    return {"fetched": fetched, "skipped": len(done_keys), "total": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch stocks-in-play data from Alpaca on the Pi.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory (default: ~/in_play)")
    parser.add_argument(
        "--stage",
        choices=["all", "sweep", "daily", "open", "minutes", "quotes"],
        default="all",
        help="Stage to run (all = sweep, daily, open, minutes)",
    )
    parser.add_argument("--picks", type=Path, default=None, help="Picks CSV for --stage quotes")
    args = parser.parse_args()

    if args.stage == "quotes" and args.picks is None:
        raise SystemExit("--picks FILE is required when --stage quotes")

    check_disk_space(args.out)
    client = make_client()
    args.out.mkdir(parents=True, exist_ok=True)

    stages = ["sweep", "daily", "open", "minutes"] if args.stage == "all" else [args.stage]
    for st in stages:
        if st == "sweep":
            stage_sweep(client, args.out)
        elif st == "daily":
            stage_daily(client, args.out)
        elif st == "open":
            stage_open(client, args.out)
        elif st == "minutes":
            stage_minutes(client, args.out)
        elif st == "quotes":
            stage_quotes(client, args.out, args.picks)


if __name__ == "__main__":
    main()
