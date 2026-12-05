"""
Download and load cash dividend yields for research (used by the payout study).

Stores unadjusted ex-date dividend amounts and prior-day raw closes so the
payout study can undo automatic dividend reinvestment on adjusted price series
and model dividends arriving as cash.

Holdout lock: `load()` drops all rows after `splits.LAST_VISIBLE_DATE`.

Usage (from the repo root):
    python -m research.data.dividends
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from research.data.loader import RAW_DIR
from research.data.splits import LAST_VISIBLE_DATE

DIV_DIR = RAW_DIR / "dividends"
COLUMNS = ["dividend", "prev_close", "yield"]


def fetch(symbol: str = "SPY", force: bool = False, div_dir: Path = DIV_DIR) -> pd.DataFrame:
    """Download dividend history for `symbol` if missing or `force=True`."""
    path = div_dir / f"{symbol}.csv"
    if path.exists() and not force:
        df = pd.read_csv(path, index_col="ex_date", parse_dates=True)
        df.index = pd.to_datetime(df.index).normalize()
        return df

    hist = yf.Ticker(symbol).history(start="2005-01-01", auto_adjust=False, actions=True)
    if hist.empty:
        out = pd.DataFrame(columns=COLUMNS)
        out.index.name = "ex_date"
    else:
        hist.index = pd.to_datetime(hist.index).tz_localize(None).normalize()
        prev_close = hist["Close"].shift(1)
        mask = (hist["Dividends"] > 0) & prev_close.notna() & (prev_close > 0)
        out = pd.DataFrame({
            "dividend": hist.loc[mask, "Dividends"].astype(float),
            "prev_close": prev_close.loc[mask].astype(float),
        })
        out["yield"] = out["dividend"] / out["prev_close"]
        out.index.name = "ex_date"

    div_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(path)
    return out


def load(symbol: str = "SPY", div_dir: Path = DIV_DIR) -> pd.DataFrame:
    """Load cached dividends for `symbol`, cut at LAST_VISIBLE_DATE."""
    path = div_dir / f"{symbol}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run: python -m research.data.dividends")
    df = pd.read_csv(path, index_col="ex_date", parse_dates=True)
    df.index = pd.to_datetime(df.index).normalize()
    df = df.loc[df.index <= LAST_VISIBLE_DATE, COLUMNS].sort_index()
    return df


def main() -> None:
    fetch("SPY")
    df = load("SPY")
    if df.empty:
        print("[dividends] SPY: 0 visible rows")
    else:
        print(f"[dividends] SPY: {len(df)} visible rows ({df.index.min().date()} to {df.index.max().date()})")


if __name__ == "__main__":
    main()
