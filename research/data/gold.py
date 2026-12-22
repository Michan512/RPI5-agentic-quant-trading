"""
Monthly USD gold prices (World Bank Pink Sheet via datasets/gold-prices), trimmed to <= 2005-12.

Only rows with month <= DESIGN_END are ever kept: the CSV is parsed in memory, rows after 2005-12
are dropped before writing, and only the trimmed file is saved under research/data/raw/gold/.
"""

from __future__ import annotations

import csv
import io
import re
import urllib.request
from pathlib import Path

import pandas as pd

from research.data.loader import RAW_DIR

GOLD_URL = "https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv"
GOLD_DIR = RAW_DIR / "gold"
GOLD_FILE = GOLD_DIR / "gold_monthly.csv"
DESIGN_END = "2005-12"
_MONTH_RE = re.compile(r"^(\d{4}-\d{2})")


def _fetch(url: str = GOLD_URL) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "research-client"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def parse_gold_csv(raw: bytes, design_end: str = DESIGN_END) -> pd.Series:
    """Parse monthly gold CSV bytes into a monthly PeriodIndex Series, keeping only month <= design_end."""
    text = raw.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("gold CSV has no header")
    fields = {name.strip().lower(): name for name in reader.fieldnames}
    date_col = fields.get("date") or fields.get("month")
    price_col = fields.get("price") or fields.get("value")
    if date_col is None or price_col is None:
        raise ValueError(f"unexpected gold CSV columns: {reader.fieldnames}")

    rows: dict[str, float] = {}
    for row in reader:
        raw_date = (row.get(date_col) or "").strip()
        m = _MONTH_RE.match(raw_date)
        if not m:
            continue
        month = m.group(1)
        if month > design_end:
            continue
        raw_price = (row.get(price_col) or "").strip()
        if not raw_price:
            continue
        price = float(raw_price)
        if pd.notna(price):
            rows[month] = price

    if not rows:
        raise ValueError(f"no gold price rows found at or before {design_end}")

    months = sorted(rows)
    assert months[-1] <= design_end, f"gold month exceeds {design_end}: {months[-1]}"
    idx = pd.PeriodIndex(months, freq="M", name="month")
    return pd.Series([rows[m] for m in months], index=idx, dtype=float, name="gold")


def download(dest: Path = GOLD_DIR, fetch=_fetch, force: bool = False) -> Path:
    """Download gold monthly CSV into memory and save only rows <= 2005-12."""
    dest = Path(dest)
    out_path = dest / "gold_monthly.csv"
    if out_path.exists() and not force:
        return out_path
    s = parse_gold_csv(fetch(GOLD_URL), design_end=DESIGN_END)
    assert str(s.index.max()) <= DESIGN_END
    dest.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"month": s.index.astype(str), "price": s.to_numpy(dtype=float)})
    out.to_csv(out_path, index=False)
    return out_path


def gold_monthly(dest: Path = GOLD_DIR) -> pd.Series:
    """Load trimmed monthly gold prices (USD/oz, PeriodIndex freq='M', <= 2005-12)."""
    path = Path(dest) / "gold_monthly.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run: python -m research.design_round.stacking")
    df = pd.read_csv(path, dtype={"month": str})
    df.columns = [c.strip().lower() for c in df.columns]
    s = pd.Series(
        df["price"].astype(float).to_numpy(),
        index=pd.PeriodIndex(df["month"], freq="M", name="month"),
        dtype=float,
        name="gold",
    )
    s = s[~s.index.duplicated(keep="last")].sort_index()
    end = pd.Period(DESIGN_END, "M")
    s = s[s.index <= end]
    if len(s) > 0:
        assert s.index.max() <= end, f"gold data exceeds {DESIGN_END}: {s.index.max()}"
    return s
