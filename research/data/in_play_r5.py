"""
Load round 5 "stocks in play" quote and minute-bar data with the project's holdout lock.

Every loader drops rows on or after splits.HOLDOUT_START, drops TEST_TICKERS,
and uses CSV_NA so tickers like NA, NAN, and NULL stay strings.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from deploy.fetch_in_play import CSV_NA, NY_TZ, TEST_TICKERS
from research.data import splits
from research.data.in_play import IN_PLAY_DIR, load_quotes

SCAN_COLUMNS = ["n_early", "low_early", "low_late", "stop_minute", "stop_fill"]
_EARLY_FIRST_MIN = 570   # 09:30
_EARLY_LAST_MIN = 575    # 09:35
_LATE_FIRST_MIN = 576    # 09:36
_LATE_LAST_MIN = 591     # 09:51
_STOP_FIRST_MIN = 593    # 09:53
_STOP_LAST_MIN = 954     # 15:54
_STOP_MULT = 1.10


def load_quotes_r5(
    r4_root: Path = IN_PLAY_DIR / "r4",
    r3_root: Path = IN_PLAY_DIR,
) -> pd.DataFrame:
    """Concatenate round 4 and round 3 quotes, keeping the r4 row on duplicates."""
    q4 = load_quotes(r4_root)
    q3 = load_quotes(r3_root)
    if q4.empty and q3.empty:
        return q4.copy()
    if q3.empty:
        out = q4.copy()
    elif q4.empty:
        out = q3.copy()
    else:
        out = pd.concat([q4, q3], ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    out["symbol"] = out["symbol"].astype(str)
    out["entry_time"] = out["entry_time"].astype(str)
    out = out.drop_duplicates(subset=["date", "symbol", "entry_time"], keep="first")
    return out.reset_index(drop=True)


def scan_minutes(
    keys: pd.DataFrame,
    root: Path = IN_PLAY_DIR,
    stop_mult: float = _STOP_MULT,
    early_first_min: int = _EARLY_FIRST_MIN,
    early_last_min: int = _EARLY_LAST_MIN,
    late_first_min: int = _LATE_FIRST_MIN,
    late_last_min: int = _LATE_LAST_MIN,
    stop_first_min: int = _STOP_FIRST_MIN,
    stop_last_min: int = _STOP_LAST_MIN,
) -> pd.DataFrame:
    """
    Scan monthly minute files one at a time for early/late lows and short stop hits.

    Returns a copy of `keys` (preserving its index) with added columns:
    - n_early (int64): number of bars in [09:30, 09:35]
    - low_early (float64): min low in [09:30, 09:35]
    - low_late (float64): min low in [09:36, 09:51]
    - stop_minute (float64): first minute in [09:53, 15:54] with high >= stop_mult * entry_0952
    - stop_fill (float64): max(stop_level, open) at stop_minute, or NaN if no stop hit
    """
    out = keys.copy()
    if out.empty:
        out["n_early"] = pd.Series(dtype=np.int64, index=out.index)
        for col in ("low_early", "low_late", "stop_minute", "stop_fill"):
            out[col] = pd.Series(dtype=np.float64, index=out.index)
        return out

    norm_dates = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    norm_syms = out["symbol"].astype(str)
    entry_vals = pd.to_numeric(out["entry_0952"], errors="coerce").to_numpy(dtype=np.float64)

    work = pd.DataFrame(
        {
            "date": norm_dates.to_numpy(),
            "symbol": norm_syms.to_numpy(),
            "entry_0952": entry_vals,
        },
        index=out.index,
    )
    work = work.loc[work["date"] < splits.HOLDOUT_START]
    if work.empty:
        out["n_early"] = np.zeros(len(out), dtype=np.int64)
        for col in ("low_early", "low_late", "stop_minute", "stop_fill"):
            out[col] = np.full(len(out), np.nan, dtype=np.float64)
        return out

    holdout_ym = splits.HOLDOUT_START.strftime("%Y-%m")
    minute_dir = Path(root) / "minute"
    work_ym = work["date"].dt.strftime("%Y-%m")
    months = sorted(m for m in work_ym.unique() if m < holdout_ym)

    summary_frames: list[pd.DataFrame] = []
    for ym in months:
        m_file = minute_dir / f"{ym}.csv.gz"
        if not m_file.exists():
            continue

        m_keys = (
            work.loc[work_ym == ym, ["date", "symbol", "entry_0952"]]
            .drop_duplicates(subset=["date", "symbol"], keep="first")
        )
        need_syms = set(m_keys["symbol"].unique()) - TEST_TICKERS
        if not need_syms:
            continue

        df = pd.read_csv(
            m_file,
            compression="gzip",
            usecols=["symbol", "timestamp", "open", "high", "low"],
            dtype={
                "symbol": str,
                "open": np.float64,
                "high": np.float64,
                "low": np.float64,
            },
            **CSV_NA,
        )
        if df.empty:
            continue

        df = df.loc[df["symbol"].isin(need_syms)].copy()
        if df.empty:
            continue

        ts_ny = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(NY_TZ)
        df["date"] = ts_ny.dt.tz_localize(None).dt.normalize()
        df["minute"] = (ts_ny.dt.hour * 60 + ts_ny.dt.minute).astype(np.int64)
        df = df.loc[df["date"] < splits.HOLDOUT_START]
        if df.empty:
            continue

        df = df.merge(m_keys, on=["date", "symbol"], how="inner")
        if df.empty:
            continue

        early = df.loc[
            (df["minute"] >= early_first_min) & (df["minute"] <= early_last_min)
        ]
        if early.empty:
            early_agg = pd.DataFrame(columns=["n_early", "low_early"])
        else:
            early_agg = early.groupby(["date", "symbol"], sort=False)["low"].agg(
                n_early="count",
                low_early="min",
            )

        late = df.loc[
            (df["minute"] >= late_first_min) & (df["minute"] <= late_last_min)
        ]
        if late.empty:
            late_low = pd.Series(dtype=np.float64, name="low_late")
        else:
            late_low = late.groupby(["date", "symbol"], sort=False)["low"].min()
            late_low.name = "low_late"

        stop_bars = df.loc[
            (df["minute"] >= stop_first_min)
            & (df["minute"] <= stop_last_min)
            & np.isfinite(df["entry_0952"])
            & (df["entry_0952"] > 0)
        ]
        if stop_bars.empty:
            stop_df = pd.DataFrame(columns=["stop_minute", "stop_fill"])
        else:
            stop_level = stop_mult * stop_bars["entry_0952"].to_numpy(dtype=np.float64)
            hit_mask = stop_bars["high"].to_numpy(dtype=np.float64) >= stop_level
            if np.any(hit_mask):
                hits = stop_bars.loc[hit_mask, ["date", "symbol", "minute", "open"]].copy()
                hits["stop_level"] = stop_level[hit_mask]
                hits = hits.sort_values(
                    ["date", "symbol", "minute"], kind="mergesort"
                ).drop_duplicates(subset=["date", "symbol"], keep="first")
                hits["stop_minute"] = hits["minute"].astype(np.float64)
                hits["stop_fill"] = np.maximum(
                    hits["stop_level"].to_numpy(dtype=np.float64),
                    hits["open"].to_numpy(dtype=np.float64),
                )
                stop_df = hits.set_index(["date", "symbol"])[["stop_minute", "stop_fill"]]
            else:
                stop_df = pd.DataFrame(columns=["stop_minute", "stop_fill"])

        m_idx = pd.MultiIndex.from_frame(m_keys[["date", "symbol"]])
        m_summary = pd.DataFrame(index=m_idx)
        m_summary = m_summary.join(early_agg, how="left")
        m_summary = m_summary.join(late_low, how="left")
        m_summary = m_summary.join(stop_df, how="left")
        m_summary = m_summary.reset_index()
        summary_frames.append(m_summary)

        del df, ts_ny, early, early_agg, late, late_low, stop_bars, stop_df, m_summary
        gc.collect()

    lookup_cols = ["date", "symbol"] + SCAN_COLUMNS
    if summary_frames:
        all_sum = pd.concat(summary_frames, ignore_index=True)
        all_sum = all_sum.drop_duplicates(subset=["date", "symbol"], keep="last")
    else:
        all_sum = pd.DataFrame(columns=lookup_cols)
        all_sum["date"] = pd.to_datetime(all_sum["date"])

    join_keys = pd.DataFrame({"date": norm_dates, "symbol": norm_syms}, index=out.index)
    merged = join_keys.merge(all_sum[lookup_cols], on=["date", "symbol"], how="left")
    merged.index = out.index

    out["n_early"] = merged["n_early"].fillna(0).astype(np.int64)
    for col in ("low_early", "low_late", "stop_minute", "stop_fill"):
        out[col] = pd.to_numeric(merged[col], errors="coerce").astype(np.float64)
    return out
