"""
Load 1-minute bar data for the intraday experiment with the project's holdout lock.

HOLDOUT LOCK
------------
By default every row on or after splits.HOLDOUT_START (compared in New York
dates) is removed before the data leaves this module. Asking for holdout rows
(include_holdout=True) raises HoldoutAccessError unless the *direct caller* is
a module inside research.gates.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pandas as pd

from research.data import splits
from research.data.loader import HoldoutAccessError, RAW_DIR

MINUTE_DIR = RAW_DIR / "minute"
COLUMNS = ["open", "high", "low", "close", "volume", "vwap", "trade_count"]
_NY_TZ = "America/New_York"
_GATE_PREFIX = "research.gates"
_OPEN_MINUTE = 9 * 60 + 30
_CLOSE_MINUTE = 16 * 60


def _direct_caller_module() -> str:
    # stack()[0] = this function, [1] = load_minute, [2] = whoever called load_minute
    frame = inspect.stack()[2].frame
    return frame.f_globals.get("__name__", "")


def _resolve_symbol_dir(symbol: str, minute_dir: Path) -> Path:
    sym = symbol.strip().upper()
    for candidate in (sym, sym.replace("-", ".")):
        p = minute_dir / candidate
        if p.is_dir():
            return p
    raise FileNotFoundError(
        f"Minute data folder not found for {symbol!r} in {minute_dir}. "
        f"Fetch on the Pi with deploy/fetch_minute_bars.py and copy to {minute_dir}."
    )


def _first_gap_year(symbol_dir: Path, minute_dir: Path) -> int | None:
    """
    The first year the downloader found empty AFTER a year with data (missing.json), or None.

    Files for later years are ignored: a ticker can be reissued to a different company years after
    the original was acquired or delisted (EMC: bought by Dell in 2016, symbol reused in 2023).
    """
    path = minute_dir / "missing.json"
    if not path.exists():
        return None
    missing = json.loads(path.read_text(encoding="utf-8")).get(symbol_dir.name, [])
    have = sorted(int(f.name.split(".")[0]) for f in symbol_dir.glob("*.csv.gz") if f.name.split(".")[0].isdigit())
    if not have:
        return None
    gaps = sorted(int(y) for y in missing if int(y) > have[0])
    return gaps[0] if gaps else None


def _to_ny_timestamp(val) -> tuple[pd.Timestamp, bool]:
    ts = pd.Timestamp(val)
    is_date_only = (
        ts.hour == 0 and ts.minute == 0 and ts.second == 0 and ts.microsecond == 0 and ts.nanosecond == 0
    )
    if ts.tzinfo is None:
        ts = ts.tz_localize(_NY_TZ)
    else:
        ts = ts.tz_convert(_NY_TZ)
    return ts, is_date_only


def available_symbols(minute_dir: Path = MINUTE_DIR) -> list[str]:
    """Return sorted symbol folder names present in `minute_dir`."""
    minute_dir = Path(minute_dir)
    if not minute_dir.is_dir():
        return []
    return sorted(p.name for p in minute_dir.iterdir() if p.is_dir() and any(p.glob("*.csv.gz")))


def load_minute(
    symbol: str,
    start,
    end,
    include_holdout: bool = False,
    minute_dir: Path = MINUTE_DIR,
) -> pd.DataFrame:
    """
    Load regular-session (09:30 <= t < 16:00 NY, weekdays) 1-minute bars.

    Rows on/after HOLDOUT_START (NY date) are dropped unless the direct caller
    is inside research.gates and passes include_holdout=True.
    """
    if include_holdout:
        caller = _direct_caller_module()
        if not caller.startswith(_GATE_PREFIX):
            raise HoldoutAccessError(
                f"holdout data is locked; only {_GATE_PREFIX}.* may read it (caller: {caller!r})"
            )

    sym_dir = _resolve_symbol_dir(symbol, Path(minute_dir))
    start_ts, _ = _to_ny_timestamp(start)
    end_ts, end_is_date = _to_ny_timestamp(end)
    end_exclusive = end_ts + pd.Timedelta(days=1) if end_is_date else end_ts + pd.Timedelta(nanoseconds=1)

    holdout_ny = splits.HOLDOUT_START.tz_localize(_NY_TZ)
    if not include_holdout and end_exclusive > holdout_ny:
        end_exclusive = holdout_ny

    if end_exclusive <= start_ts:
        empty_idx = pd.DatetimeIndex([], tz=_NY_TZ, name="timestamp")
        return pd.DataFrame(columns=COLUMNS, index=empty_idx)

    last_inclusive = end_exclusive - pd.Timedelta(seconds=1)
    years = range(start_ts.year, last_inclusive.year + 1)

    gap_year = _first_gap_year(sym_dir, Path(minute_dir))
    frames: list[pd.DataFrame] = []
    for year in years:
        if gap_year is not None and year > gap_year:
            continue
        path = sym_dir / f"{year}.csv.gz"
        if not path.exists():
            continue
        df = pd.read_csv(path, compression="gzip")
        if df.empty:
            continue
        df.columns = [str(c).lower() for c in df.columns]
        ts = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(_NY_TZ)
        df = df.set_index(ts)
        df.index.name = "timestamp"
        for col in COLUMNS:
            if col not in df.columns:
                df[col] = pd.NA
        frames.append(df[COLUMNS])

    if not frames:
        empty_idx = pd.DatetimeIndex([], tz=_NY_TZ, name="timestamp")
        return pd.DataFrame(columns=COLUMNS, index=empty_idx)

    combined = pd.concat(frames).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    combined = combined[(combined.index >= start_ts) & (combined.index < end_exclusive)]
    if not include_holdout:
        combined = combined[combined.index < holdout_ny]

    mins = combined.index.hour * 60 + combined.index.minute
    regular = (combined.index.dayofweek < 5) & (mins >= _OPEN_MINUTE) & (mins < _CLOSE_MINUTE)
    return combined.loc[regular, COLUMNS]
