"""
Load "stocks in play" data (2016-2023) with the project's holdout lock.

Every loader drops rows on or after splits.HOLDOUT_START and uses CSV_NA
so tickers like NA, NAN, and NULL are preserved as strings.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from deploy.fetch_in_play import (
    CSV_NA,
    DAILY_COLUMNS,
    NY_TZ,
    OPEN_COLUMNS,
    QUOTE_COLUMNS,
    TEST_TICKERS,
    TOP_COLUMNS,
)
from research.data import splits
from research.data.loader import RAW_DIR
from research.intraday.settings import FLAT_MINUTE

IN_PLAY_DIR = RAW_DIR / "in_play"
TRADE_PRICE_COLUMNS = ["date", "symbol", "open_0936", "open_0952", "exit_open", "exit_minute"]
_MIN_0936 = 9 * 60 + 36
_MIN_0952 = 9 * 60 + 52


def _drop_holdout(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.loc[df["date"] < splits.HOLDOUT_START].reset_index(drop=True)


def load_daily(root: Path = IN_PLAY_DIR, columns: list[str] | None = None) -> pd.DataFrame:
    """Load daily/<nnn>.csv.gz files, dropping test tickers and holdout dates."""
    daily_dir = Path(root) / "daily"
    files = sorted(daily_dir.glob("*.csv.gz")) if daily_dir.exists() else []
    usecols = list(columns) if columns is not None else list(DAILY_COLUMNS)
    dtypes = {c: np.float64 for c in usecols if c not in ("symbol", "date")}
    dtypes["symbol"] = str

    frames: list[pd.DataFrame] = []
    for f in files:
        df = pd.read_csv(
            f,
            compression="gzip",
            usecols=usecols,
            dtype=dtypes,
            parse_dates=["date"],
            **CSV_NA,
        )
        if df.empty:
            continue
        df = df.loc[~df["symbol"].isin(TEST_TICKERS)]
        df = _drop_holdout(df)
        if not df.empty:
            frames.append(df)

    if not frames:
        empty = pd.DataFrame(columns=usecols)
        empty["date"] = pd.to_datetime(empty["date"])
        return empty
    out = pd.concat(frames, ignore_index=True)
    out["symbol"] = out["symbol"].astype(str)
    out["date"] = pd.to_datetime(out["date"])
    return out


def load_opens(root: Path = IN_PLAY_DIR) -> pd.DataFrame:
    """Load open/<YYYY-MM>.csv.gz (all columns), dropping test tickers and holdout dates."""
    open_dir = Path(root) / "open"
    holdout_ym = splits.HOLDOUT_START.strftime("%Y-%m")
    files = (
        sorted(
            f
            for f in open_dir.glob("*.csv.gz")
            if not (len(f.name) >= 7 and f.name[:4].isdigit() and f.name[:7] >= holdout_ym)
        )
        if open_dir.exists()
        else []
    )
    dtypes = {c: np.float64 for c in OPEN_COLUMNS if c not in ("symbol", "date")}
    dtypes["symbol"] = str

    frames: list[pd.DataFrame] = []
    for f in files:
        df = pd.read_csv(
            f,
            compression="gzip",
            usecols=OPEN_COLUMNS,
            dtype=dtypes,
            parse_dates=["date"],
            **CSV_NA,
        )
        if df.empty:
            continue
        df = df.loc[~df["symbol"].isin(TEST_TICKERS)]
        df = _drop_holdout(df)
        if not df.empty:
            frames.append(df)

    if not frames:
        empty = pd.DataFrame(columns=OPEN_COLUMNS)
        empty["date"] = pd.to_datetime(empty["date"])
        return empty
    out = pd.concat(frames, ignore_index=True)
    out["symbol"] = out["symbol"].astype(str)
    out["date"] = pd.to_datetime(out["date"])
    return out


def load_top(root: Path = IN_PLAY_DIR) -> pd.DataFrame:
    """Load top.csv.gz, dropping test tickers and holdout dates."""
    path = Path(root) / "top.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    dtypes = {c: np.float64 for c in TOP_COLUMNS if c not in ("date", "symbol", "seg", "rank")}
    dtypes.update({"symbol": str, "seg": np.int64, "rank": np.int64})
    df = pd.read_csv(path, compression="gzip", dtype=dtypes, parse_dates=["date"], **CSV_NA)
    if df.empty:
        return df
    df = df.loc[~df["symbol"].isin(TEST_TICKERS)]
    df = _drop_holdout(df)
    df["symbol"] = df["symbol"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_quotes(root: Path = IN_PLAY_DIR) -> pd.DataFrame:
    """Load quotes.csv, dropping test tickers and holdout dates."""
    path = Path(root) / "quotes.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    dtypes = {
        "symbol": str,
        "entry_time": str,
        "n_quotes": np.int64,
        "median_half_spread_bps": np.float64,
    }
    df = pd.read_csv(path, dtype=dtypes, parse_dates=["date"], **CSV_NA)
    if df.empty:
        return df
    df = df.loc[~df["symbol"].isin(TEST_TICKERS)]
    df = _drop_holdout(df)
    df["symbol"] = df["symbol"].astype(str)
    df["entry_time"] = df["entry_time"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    return df


def trade_prices(root: Path = IN_PLAY_DIR) -> pd.DataFrame:
    """Extract 09:36, 09:52, and >=15:55 exit opens one monthly minute file at a time."""
    minute_dir = Path(root) / "minute"
    holdout_ym = splits.HOLDOUT_START.strftime("%Y-%m")
    files = (
        sorted(
            f
            for f in minute_dir.glob("*.csv.gz")
            if not (len(f.name) >= 7 and f.name[:4].isdigit() and f.name[:7] >= holdout_ym)
        )
        if minute_dir.exists()
        else []
    )

    frames: list[pd.DataFrame] = []
    for f in files:
        df = pd.read_csv(
            f,
            compression="gzip",
            usecols=["symbol", "timestamp", "open"],
            dtype={"symbol": str, "open": np.float64},
            **CSV_NA,
        )
        if df.empty:
            continue
        df = df.loc[~df["symbol"].isin(TEST_TICKERS)].copy()
        if df.empty:
            continue

        ts_ny = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(NY_TZ)
        df["date"] = ts_ny.dt.tz_localize(None).dt.normalize()
        df["minute"] = (ts_ny.dt.hour * 60 + ts_ny.dt.minute).astype(np.int64)
        df = df.loc[df["date"] < splits.HOLDOUT_START]
        if df.empty:
            continue

        b0936 = (
            df.loc[df["minute"] == _MIN_0936]
            .drop_duplicates(subset=["date", "symbol"], keep="last")
            .set_index(["date", "symbol"])["open"]
        )
        b0952 = (
            df.loc[df["minute"] == _MIN_0952]
            .drop_duplicates(subset=["date", "symbol"], keep="last")
            .set_index(["date", "symbol"])["open"]
        )
        exits = (
            df.loc[df["minute"] >= FLAT_MINUTE]
            .sort_values(["date", "symbol", "minute"], kind="mergesort")
            .drop_duplicates(subset=["date", "symbol"], keep="first")
            .set_index(["date", "symbol"])[["open", "minute"]]
        )

        month_summary = pd.DataFrame(
            {
                "open_0936": b0936,
                "open_0952": b0952,
                "exit_open": exits["open"],
                "exit_minute": exits["minute"],
            }
        ).reset_index()
        if not month_summary.empty:
            frames.append(month_summary[TRADE_PRICE_COLUMNS])

        del df, ts_ny, b0936, b0952, exits, month_summary
        gc.collect()

    if not frames:
        empty = pd.DataFrame(columns=TRADE_PRICE_COLUMNS)
        empty["date"] = pd.to_datetime(empty["date"])
        return empty

    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    out["symbol"] = out["symbol"].astype(str)
    for col in ("open_0936", "open_0952", "exit_open", "exit_minute"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float64)
    return out[TRADE_PRICE_COLUMNS]


ETF_DIRECTORY = IN_PLAY_DIR / "nasdaqtraded_2026-12-13.txt"


def load_etf_symbols(path: Path = ETF_DIRECTORY) -> set[str]:
    """Symbols flagged ETF in Nasdaq Trader's symbol directory (nasdaqtraded.txt, downloaded 2026-12-13).

    Current listings only: delisted ETFs/ETNs (e.g. TVIX) are not flagged, so a share computed
    from this set is a lower bound. Report use only (round 3 post-mortem)."""
    nd = pd.read_csv(path, sep="|", dtype=str).dropna(subset=["Symbol"])
    return set(nd.loc[nd["ETF"] == "Y", "Symbol"])
