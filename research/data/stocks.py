"""
File readers of the stock-selection work (research/stocks): the total-return bars from the Pi, with the
project's holdout lock, and the small hand-made tables.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from deploy.fetch_in_play import CSV_NA
from research.data import splits
from research.data.loader import RAW_DIR

TR_DIR = RAW_DIR / "stocks_tr"


def read_table(path: Path, **kwargs) -> pd.DataFrame:
    """A table of research/stocks (not market data)."""
    return pd.read_csv(path, **kwargs)


def tr_manifest(root: Path | None = None) -> dict:
    """file name -> sha256 of every total-return file (the data the band and the trials were run on)."""
    import hashlib
    root = TR_DIR if root is None else Path(root)
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(root.glob("*.csv.gz"))}


def has_tr(root: Path | None = None) -> bool:
    root = TR_DIR if root is None else Path(root)
    return root.exists() and any(root.glob("*.csv.gz"))


def load_tr(root: Path | None = None, symbols: set[str] | None = None) -> pd.DataFrame:
    """Total-return bars (symbol, date, tr_open, tr_close)."""
    root = TR_DIR if root is None else Path(root)
    if not has_tr(root):
        raise FileNotFoundError(f"no total-return bars in {root}: they come from the Pi (PLAN.md stage 2); "
                                "use --source split for the price-only fallback")
    frames = []
    for f in sorted(root.glob("*.csv.gz")):
        df = pd.read_csv(f, compression="gzip", usecols=["symbol", "date", "open", "close"],
                         dtype={"symbol": str}, parse_dates=["date"], **CSV_NA)
        if symbols is not None:
            df = df.loc[df["symbol"].isin(symbols)]
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    assert (out["date"] < splits.HOLDOUT_START).all(), "total-return files contain holdout dates"
    return out.rename(columns={"open": "tr_open", "close": "tr_close"}).drop_duplicates(["symbol", "date"])
