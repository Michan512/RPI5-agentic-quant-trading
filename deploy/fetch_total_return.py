"""
Pi downloader for research/stocks (stage 2 of research/stocks/PLAN.md): daily bars adjusted for
splits AND dividends (Alpaca adjustment=ALL) for a fixed symbol list, 2016-01-01 .. 2023-12-31.

Data API only (Alpaca SIP historical bars); it never imports or calls trading endpoints and never
requests data after 2024-01-01T00:00Z. Resumable: one csv.gz per batch, skipped if present.

Run on the Pi (from the code folder that holds deploy/ and live/):
    .venv/bin/python -m deploy.fetch_total_return --symbols symbols.txt --out ~/stocks_tr
Copy back: <out>/tr/*.csv.gz
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from deploy.fetch_minute_bars import PACE_SECONDS, RETRY_DELAYS, make_client

START = datetime(2016, 1, 1, tzinfo=timezone.utc)
END = datetime(2023, 12, 31, 23, 59, tzinfo=timezone.utc)
MAX_END_UTC = datetime(2024, 1, 1, tzinfo=timezone.utc)
BATCH = 50


def request(symbols: list[str]):
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    if END > MAX_END_UTC:
        raise ValueError("request end after 2024-01-01")
    return StockBarsRequest(symbol_or_symbols=symbols, timeframe=TimeFrame.Day, start=START, end=END,
                            adjustment=Adjustment.ALL, feed=DataFeed.SIP, asof="-")


def fetch_batch(client, symbols: list[str]) -> pd.DataFrame:
    for attempt, delay in enumerate([0, *RETRY_DELAYS]):
        if delay:
            time.sleep(delay)
        try:
            df = client.get_stock_bars(request(symbols)).df
            break
        except Exception as e:  # noqa: BLE001 - retry any API/network error, then give up
            print(f"[tr] retry {attempt + 1}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    else:
        raise RuntimeError(f"batch failed: {symbols[:3]}...")
    if df is None or df.empty:
        return pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    df = df.reset_index()
    df["date"] = pd.to_datetime(df["timestamp"]).dt.tz_convert("America/New_York").dt.date
    df = df[pd.to_datetime(df["date"]) <= pd.Timestamp("2023-12-31")]
    return df[["symbol", "date", "open", "high", "low", "close", "volume"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    symbols = sorted({s.strip() for s in a.symbols.read_text().split() if s.strip()})
    out = a.out.expanduser() / "tr"
    out.mkdir(parents=True, exist_ok=True)
    client = make_client()
    batches = [symbols[i:i + BATCH] for i in range(0, len(symbols), BATCH)]
    for n, batch in enumerate(batches):
        dest = out / f"{n:03d}.csv.gz"
        if dest.exists():
            continue
        df = fetch_batch(client, batch)
        tmp = dest.with_suffix(".tmp")
        df.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(dest)
        print(f"[tr] {n + 1}/{len(batches)}: {len(df)} rows", flush=True)
        time.sleep(PACE_SECONDS)
    print("[tr] done", flush=True)


if __name__ == "__main__":
    main()
