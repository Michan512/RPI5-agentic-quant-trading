"""
Stage 1, step 1 (research/stocks/PLAN.md): the monthly dollar-volume ranking. No returns are computed here.

For every month-end, symbol-segments with a raw close >= $5 are ranked by their 63-day median dollar
volume (raw close x raw volume). A segment is a symbol's run of bars with no gap over 30 calendar days
(the same rule as deploy/fetch_in_play.py). Output: research/stocks/state/ranking.csv.gz with columns
month_end, symbol, seg, seg_start, seg_end, dv63, rank.

Usage: python -m research.stocks.candidates
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from research.data.in_play import load_daily

STATE = Path(__file__).resolve().parent / "state"
GAP_DAYS = 30
MIN_PRICE = 5.0
DV_DAYS = 63
KEEP_RANK = 1500          # rows kept per month-end; classification goes down this list as far as needed


def segments(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    gap = d.groupby("symbol", sort=False)["date"].diff().dt.days
    d["seg"] = (gap > GAP_DAYS).fillna(False).groupby(d["symbol"], sort=False).cumsum().astype(int)
    span = d.groupby(["symbol", "seg"])["date"].agg(seg_start="min", seg_end="max")
    return d.merge(span, left_on=["symbol", "seg"], right_index=True)


def month_ends(dates: pd.Series) -> pd.DatetimeIndex:
    days = pd.DatetimeIndex(sorted(dates.unique()))
    s = pd.Series(days, index=days)
    return pd.DatetimeIndex(s.groupby(days.to_period("M")).max().to_numpy())


def ranking(daily: pd.DataFrame) -> pd.DataFrame:
    d = segments(daily)
    d["dv"] = d["close"] * d["volume"]
    d["dv63"] = (d.groupby(["symbol", "seg"], sort=False)["dv"]
                  .transform(lambda x: x.rolling(DV_DAYS, min_periods=DV_DAYS).median()))
    ends = month_ends(d["date"])
    m = d.loc[d["date"].isin(ends) & (d["close"] >= MIN_PRICE) & d["dv63"].notna(),
              ["date", "symbol", "seg", "seg_start", "seg_end", "dv63"]].rename(columns={"date": "month_end"})
    m["rank"] = m.groupby("month_end")["dv63"].rank(ascending=False, method="first").astype(int)
    return m.loc[m["rank"] <= KEEP_RANK].sort_values(["month_end", "rank"]).reset_index(drop=True)


def main() -> None:
    daily = load_daily(columns=["symbol", "date", "close", "volume"])
    r = ranking(daily)
    STATE.mkdir(parents=True, exist_ok=True)
    r.to_csv(STATE / "ranking.csv.gz", index=False)
    print(f"[candidates] {r['month_end'].nunique()} month-ends, {len(r)} rows, "
          f"{r[['symbol', 'seg']].drop_duplicates().shape[0]} symbol-segments within rank {KEEP_RANK}")


if __name__ == "__main__":
    main()
