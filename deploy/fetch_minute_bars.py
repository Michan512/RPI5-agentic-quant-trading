"""
One-off Raspberry Pi downloader for 1-minute bars from Alpaca (2016-2025).

Fetches split-adjusted SIP 1-minute bars (regular + extended hours) for the
frozen January-2016 universe using Alpaca's historical market-data API only
(never imports or calls trading/order endpoints).

Step 1 (automatic, first run only): rank every January-2016 S&P 500 member (the "candidates" in
universe_2016.json) by average daily dollar volume using Alpaca's own daily bars, which may still
include companies delisted since (Yahoo has dropped them). The window is 2015 if Alpaca has it,
else the first 20 trading days of January 2016, the same window for every name. The top 100 plus the
ETFs are written to <out>/universe_2016_alpaca.json and used for the download. Copy that file back
with the bars. --skip-rank uses the laptop's Yahoo-ranked list instead.

How to run on the Pi (in tmux or with nohup), as a module so the repo root is importable:
    cd ~/trading && .venv/bin/python -m deploy.fetch_minute_bars --symbols SPY --years 2016
    cd ~/trading && .venv/bin/python -m deploy.fetch_minute_bars

Output:
    ~/minute_bars/<SYMBOL>/<YEAR>.csv.gz  (override with --out)

Expect roughly 80 million rows and a few GB on disk, taking a few hours at
Alpaca's free 200 requests/minute rate limit. Re-running resumes safely by
skipping existing files.

When finished: copy the folder to the laptop's research/data/raw/minute/,
then delete it here.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from typing import Callable

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DEFAULT_UNIVERSE = REPO / "research" / "intraday" / "universe_2016.json"
DEFAULT_OUT = Path.home() / "minute_bars"
DEFAULT_YEARS = list(range(2016, 2026))
COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "trade_count", "vwap"]
MIN_FREE_BYTES = 8 * 1024**3
PACE_SECONDS = 0.35
RETRY_DELAYS = (10, 30, 90)


def load_symbols(universe_path: Path = DEFAULT_UNIVERSE, data: dict | None = None) -> list[str]:
    """Load ETFs + stocks (with '-' -> '.' for Alpaca) from a universe file or dict."""
    if data is None:
        data = json.loads(Path(universe_path).read_text(encoding="utf-8"))
    raw = list(data.get("etfs", [])) + [s["ticker_now"] for s in data.get("stocks", [])]
    seen: set[str] = set()
    symbols: list[str] = []
    for sym in raw:
        alpaca_sym = str(sym).strip().upper().replace("-", ".")
        if alpaca_sym and alpaca_sym not in seen:
            seen.add(alpaca_sym)
            symbols.append(alpaca_sym)
    return symbols


RANK_FILE = "universe_2016_alpaca.json"
N_STOCKS = 100
RANK_BATCH = 50


def _daily_request(symbols: list[str], start: datetime, end: datetime):
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    return StockBarsRequest(symbol_or_symbols=symbols, timeframe=TimeFrame.Day, start=start, end=end,
                            adjustment=Adjustment.RAW, feed=DataFeed.SIP)


def _daily_frames(client, symbols: list[str], start: datetime, end: datetime,
                  sleep: Callable[[float], None]) -> dict[str, pd.DataFrame]:
    """symbol -> daily bars (close, volume) in [start, end); symbols with no bars are absent."""
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(symbols), RANK_BATCH):
        batch = symbols[i:i + RANK_BATCH]
        df = None
        for attempt in range(len(RETRY_DELAYS) + 1):
            try:
                df = client.get_stock_bars(_daily_request(batch, start, end)).df
                break
            except Exception:
                if attempt >= len(RETRY_DELAYS):
                    raise
                sleep(RETRY_DELAYS[attempt])
        if df is not None and not df.empty and isinstance(df.index, pd.MultiIndex):
            for sym in set(df.index.get_level_values(0)):
                out[sym] = df.xs(sym, level=0)
        sleep(PACE_SECONDS)
    return out


def rank_with_alpaca(client, universe: dict, sleep: Callable[[float], None] = time.sleep) -> dict:
    """Rank all candidates by average daily dollar volume on Alpaca's data; return the universe dict."""
    cands = [str(c).upper().replace("-", ".") for c in universe["candidates"]]
    utc = timezone.utc
    probe = _daily_frames(client, ["SPY"], datetime(2015, 1, 1, tzinfo=utc), datetime(2016, 1, 1, tzinfo=utc), sleep)
    has_2015 = len(probe.get("SPY", pd.DataFrame())) >= 200
    if has_2015:
        start, end, label, min_rows = datetime(2015, 1, 1, tzinfo=utc), datetime(2016, 1, 1, tzinfo=utc), "2015", 200
    else:
        start, end, label, min_rows = datetime(2016, 1, 1, tzinfo=utc), datetime(2016, 2, 2, tzinfo=utc), \
            "first 20 trading days of January 2016 (Alpaca has no 2015 bars)", 15
    frames = _daily_frames(client, cands, start, end, sleep)
    # A multi-symbol request can return no rows for a symbol that a single-symbol request does return
    # (DOW, January 2016), so every symbol absent from the batch results is asked for on its own.
    for sym in [c for c in cands if c not in frames]:
        frames.update(_daily_frames(client, [sym], start, end, sleep))
    ranked, missing = [], []
    for sym in cands:
        df = frames.get(sym)
        if df is not None and not label.startswith("2015"):
            df = df.iloc[:20]
        dv = (df["close"] * df["volume"]).dropna() if df is not None and len(df) else pd.Series(dtype=float)
        if len(dv) < min_rows:
            missing.append(sym)
        else:
            ranked.append({"ticker_now": sym.replace(".", "-"), "alpaca_symbol": sym,
                           "avg_dollar_volume": round(float(dv.mean()), 2)})
    ranked.sort(key=lambda r: (-r["avg_dollar_volume"], r["ticker_now"]))
    out = {k: v for k, v in universe.items() if k not in ("stocks", "missing")}
    out.update({
        "ranked_by": "alpaca", "rank_window": label, "ranked_utc": datetime.now(utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "missing": {"note": "Candidates with no or too few Alpaca daily bars in the window.",
                    "count": len(missing), "tickers": sorted(missing)},
        "yahoo_top": [x["ticker_now"] for x in universe.get("stocks", [])],
        "stocks": ranked[:N_STOCKS],
    })
    return out


def make_client():
    """Build an Alpaca StockHistoricalDataClient from the Pi's .env."""
    import os
    from alpaca.data.historical import StockHistoricalDataClient
    from live.check_broker import load_pi_env

    load_pi_env()
    api_key = os.environ.get("ALPACA_API_KEY", "").strip()
    secret_key = os.environ.get("ALPACA_SECRET_KEY", "").strip()
    if not api_key or not secret_key:
        raise SystemExit(
            "Missing ALPACA_API_KEY or ALPACA_SECRET_KEY. "
            "Set them in the Pi's .env before running this downloader."
        )
    return StockHistoricalDataClient(api_key, secret_key)


def _build_request(symbol: str, year: int):
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    return StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Minute,
        start=datetime(year, 1, 1, tzinfo=timezone.utc),
        end=datetime(year + 1, 1, 1, tzinfo=timezone.utc),
        adjustment=Adjustment.SPLIT,
        feed=DataFeed.SIP,
    )


def _normalise_bars_df(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Normalise an Alpaca bars DataFrame to the output CSV column layout."""
    if df is None or df.empty:
        return pd.DataFrame(columns=COLUMNS)

    work = df.copy()
    if isinstance(work.index, pd.MultiIndex):
        if symbol in work.index.get_level_values(0):
            work = work.xs(symbol, level=0)
        else:
            work = work.droplevel(0)

    if "timestamp" in work.columns and not isinstance(work.index, pd.DatetimeIndex):
        ts = pd.to_datetime(work["timestamp"], utc=True)
    else:
        ts = pd.to_datetime(work.index, utc=True)

    work.columns = [str(c).lower() for c in work.columns]
    out = pd.DataFrame({"timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ")}, index=range(len(work)))
    for col in COLUMNS[1:]:
        out[col] = work[col].to_numpy() if col in work.columns else pd.NA
    return out[COLUMNS]


def check_disk_space(out_dir: Path, min_free_bytes: int = MIN_FREE_BYTES) -> None:
    """Ensure `out_dir` (or its nearest existing ancestor) has at least 8 GB free."""
    probe = Path(out_dir).resolve()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free < min_free_bytes:
        free_gb = free / (1024**3)
        req_gb = min_free_bytes / (1024**3)
        raise SystemExit(
            f"Not enough free disk space at {probe} ({free_gb:.2f} GB free, "
            f"need at least {req_gb:.0f} GB)."
        )


def _load_json_dict(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _fetch_with_retries(
    client,
    symbol: str,
    year: int,
    sleep: Callable[[float], None],
) -> pd.DataFrame:
    req = _build_request(symbol, year)
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            bars = client.get_stock_bars(req)
            return bars.df
        except Exception:
            if attempt >= len(RETRY_DELAYS):
                raise
            sleep(RETRY_DELAYS[attempt])
    return pd.DataFrame()  # unreachable


def fetch_all(
    client,
    symbols: list[str],
    years: list[int],
    out_dir: Path,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Download 1-minute bars for `symbols` x `years` into `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    missing_path = out_dir / "missing.json"
    errors_path = out_dir / "errors.json"
    missing: dict[str, list[int]] = _load_json_dict(missing_path)
    errors: dict[str, dict[str, str]] = _load_json_dict(errors_path)

    files_written = 0
    files_skipped = 0
    total_rows = 0
    total_bytes = 0

    for idx, sym in enumerate(symbols, 1):
        sym_dir = out_dir / sym
        sym_dir.mkdir(parents=True, exist_ok=True)
        sym_written = 0
        sym_rows = 0
        # Reused-ticker guard: once a symbol has had data and then a whole year comes back empty
        # (acquired or delisted), later years are never fetched. A ticker can be reissued to a
        # different company years later (EMC: Dell bought it in 2016; the symbol was reused in 2023).
        seen_data = False
        gap_after_data = False

        for year in sorted(years):
            dest = sym_dir / f"{year}.csv.gz"
            if gap_after_data:
                continue
            if dest.exists():
                seen_data = True
                files_skipped += 1
                total_bytes += dest.stat().st_size
                continue

            try:
                raw_df = _fetch_with_retries(client, sym, year, sleep)
            except Exception as exc:
                sym_errs = errors.setdefault(sym, {})
                sym_errs[str(year)] = f"{type(exc).__name__}: {exc}"
                _write_json_atomic(errors_path, errors)
                sleep(PACE_SECONDS)
                continue

            if sym in errors and str(year) in errors[sym]:
                del errors[sym][str(year)]
                if not errors[sym]:
                    del errors[sym]
                _write_json_atomic(errors_path, errors)

            norm_df = _normalise_bars_df(raw_df, sym)
            if norm_df.empty:
                if seen_data:
                    gap_after_data = True
                yr_list = missing.setdefault(sym, [])
                if year not in yr_list:
                    yr_list.append(year)
                    yr_list.sort()
                _write_json_atomic(missing_path, missing)
            else:
                tmp = sym_dir / f".{dest.name}.tmp"
                norm_df.to_csv(tmp, index=False, compression="gzip")
                tmp.replace(dest)
                seen_data = True
                files_written += 1
                sym_written += 1
                rows = len(norm_df)
                sym_rows += rows
                total_rows += rows
                total_bytes += dest.stat().st_size

            sleep(PACE_SECONDS)

        print(f"[{idx}/{len(symbols)}] {sym}: {sym_written} file(s) written, {sym_rows:,} rows")

    _write_json_atomic(missing_path, missing)
    _write_json_atomic(errors_path, errors)

    summary = {
        "written": files_written,
        "skipped": files_skipped,
        "missing_symbols": len(missing),
        "error_symbols": len(errors),
        "rows": total_rows,
        "bytes": total_bytes,
    }
    print(
        f"[done] written={files_written} skipped={files_skipped} "
        f"missing_symbols={len(missing)} error_symbols={len(errors)} "
        f"rows={total_rows:,} size={total_bytes / (1024**2):.1f} MB"
    )
    return summary


def _parse_years(spec: str) -> list[int]:
    spec = spec.strip()
    if "-" in spec:
        start_s, end_s = spec.split("-", 1)
        return list(range(int(start_s), int(end_s) + 1))
    return [int(y.strip()) for y in spec.split(",") if y.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch 1-minute bars from Alpaca on the Pi.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory (default: ~/minute_bars)")
    parser.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE, help="Path to universe_2016.json")
    parser.add_argument("--symbols", type=str, default="", help="Comma-separated symbols (default: all from universe)")
    parser.add_argument("--years", type=str, default="", help="Year or range, e.g. 2016 or 2016-2017 (default: 2016-2025)")
    parser.add_argument("--skip-rank", action="store_true", help="use the laptop's Yahoo-ranked list as is")
    parser.add_argument("--rank-only", action="store_true", help="rank with Alpaca data, then stop")
    args = parser.parse_args()

    years = _parse_years(args.years) if args.years else DEFAULT_YEARS
    check_disk_space(args.out)
    client = make_client()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.symbols:
        symbols = [s.strip().upper().replace("-", ".") for s in args.symbols.split(",") if s.strip()]
    elif args.skip_rank:
        symbols = load_symbols(args.universe)
    else:
        rank_path = args.out / RANK_FILE
        if rank_path.exists():
            ranked = json.loads(rank_path.read_text(encoding="utf-8"))
        else:
            ranked = rank_with_alpaca(client, json.loads(Path(args.universe).read_text(encoding="utf-8")))
            _write_json_atomic(rank_path, ranked)
        print(f"[rank] window: {ranked['rank_window']}; {ranked['missing']['count']} candidates without Alpaca "
              f"data; top 5: {', '.join(s['ticker_now'] for s in ranked['stocks'][:5])}")
        if args.rank_only:
            return
        symbols = load_symbols(data=ranked)
    fetch_all(client, symbols, years, args.out)


if __name__ == "__main__":
    main()
