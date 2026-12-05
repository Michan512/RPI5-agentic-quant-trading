"""
Build and freeze the January-2016 stock universe for the intraday experiment.

Reconstructs S&P 500 membership on 2016-01-04 from Wikipedia's published
constituent list and change history, then ranks candidates by 2015 average
daily dollar volume (Close * Volume) from Yahoo Finance and takes the top 100
stocks plus the 4 broad ETFs (SPY, QQQ, IWM, DIA).

Usage (from the repo root):
    python -m research.intraday.universe [--force]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

AS_OF = "2016-01-04"
RANK_START, RANK_END = "2015-01-01", "2015-12-31"
N_STOCKS = 100
ETFS = ["SPY", "QQQ", "IWM", "DIA"]

WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
# The change history moved to its own article (found 2026-12-05).
CHANGES_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"
DEFAULT_OUT = Path(__file__).resolve().parent / "universe_2016.json"
BATCH_SIZE = 50
MIN_ROWS_2015 = 200

# Known ticker renames from the 2016 symbol to today's Yahoo Finance symbol.
# Unresolved names (including acquired/delisted companies) are reported in
# `missing`, not guessed.
RENAMES: dict[str, str] = {
    "FB": "META",
    "ANTM": "ELV",
    "PCLN": "BKNG",
}


def _normalise_ticker(ticker: str) -> str:
    """Normalise a ticker for Yahoo Finance (uppercase, '.' -> '-')."""
    return str(ticker).strip().upper().replace(".", "-")


def _flatten_col(col) -> str:
    if not isinstance(col, tuple):
        return str(col).strip().lower()
    parts: list[str] = []
    for part in col:
        s = str(part).strip()
        if not s or s.lower().startswith("unnamed:"):
            continue
        if not parts or parts[-1].lower() != s.lower():
            parts.append(s)
    return " ".join(parts).lower()


def _find_col(columns: list[str], *keywords: str) -> str | None:
    for col in columns:
        if all(kw in col for kw in keywords):
            return col
    return None


def _clean_cell(val) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if not s or s.lower() == "nan" or s in {"-", "—", "–"}:
        return ""
    return _normalise_ticker(s)


def _fetch_and_parse_sp500() -> tuple[list[str], list[dict], int]:
    """Fetch Wikipedia S&P 500 tables and return (current, changes, unparsed_rows)."""
    def tables_at(url: str) -> list[pd.DataFrame]:
        resp = requests.get(url, headers={"User-Agent": "research-script/1.0"}, timeout=30)
        resp.raise_for_status()
        return pd.read_html(io.StringIO(resp.text), flavor="lxml")

    def has_cols(t: pd.DataFrame, *words: str) -> bool:
        flat = [_flatten_col(c) for c in t.columns]
        return all(any(w in c for c in flat) for w in words)

    current_tables = [t for t in tables_at(WIKIPEDIA_URL) if has_cols(t, "symbol")]
    change_tables = [t for t in tables_at(CHANGES_URL) if has_cols(t, "added", "removed", "date")]
    if not current_tables or not change_tables:
        raise ValueError("could not find the constituents or the change-history table on Wikipedia")

    curr_df = current_tables[0].copy()
    curr_df.columns = [_flatten_col(c) for c in curr_df.columns]
    sym_col = _find_col(list(curr_df.columns), "symbol")
    if sym_col is None:
        raise ValueError(f"Could not find Symbol column in table 0: {list(curr_df.columns)}")
    current = sorted({_clean_cell(v) for v in curr_df[sym_col] if _clean_cell(v)})

    chg_df = change_tables[0].copy()
    chg_df.columns = [_flatten_col(c) for c in chg_df.columns]
    cols = list(chg_df.columns)
    date_col = _find_col(cols, "date")
    added_col = _find_col(cols, "added", "ticker") or _find_col(cols, "added")
    removed_col = _find_col(cols, "removed", "ticker") or _find_col(cols, "removed")
    if not (date_col and added_col and removed_col):
        raise ValueError(f"Could not locate change columns in table 1: {cols}")

    changes: list[dict] = []
    unparsed = 0
    for _, row in chg_df.iterrows():
        dt = pd.to_datetime(row[date_col], errors="coerce")
        if pd.isna(dt):
            unparsed += 1
            continue
        added = _clean_cell(row[added_col])
        removed = _clean_cell(row[removed_col])
        if not added and not removed:
            unparsed += 1
            continue
        changes.append({
            "date": dt.strftime("%Y-%m-%d"),
            "added": added,
            "removed": removed,
        })

    return current, changes, unparsed


def fetch_sp500_tables() -> tuple[list[str], list[dict]]:
    """Fetch current S&P 500 constituents and historical changes from Wikipedia."""
    current, changes, _ = _fetch_and_parse_sp500()
    return current, changes


def members_as_of(
    current: list[str],
    changes: list[dict],
    as_of: str = AS_OF,
) -> list[str]:
    """Reconstruct S&P 500 membership on `as_of` by undoing later changes newest-first."""
    members = {_normalise_ticker(t) for t in current if str(t).strip()}
    later = [c for c in changes if str(c.get("date", "")) > str(as_of)]
    later.sort(key=lambda c: str(c["date"]), reverse=True)
    for row in later:
        added = _normalise_ticker(row.get("added") or "")
        removed = _normalise_ticker(row.get("removed") or "")
        if added:
            members.discard(added)
        if removed:
            members.add(removed)
    return sorted(members)


def _avg_dollar_volume(df: pd.DataFrame | None, min_rows: int = MIN_ROWS_2015) -> float | None:
    """Return mean(Close * Volume) if at least `min_rows` valid rows exist, else None."""
    if df is None or df.empty:
        return None
    col_map = {str(c).strip().lower(): c for c in df.columns}
    if "close" not in col_map or "volume" not in col_map:
        return None
    close = pd.to_numeric(df[col_map["close"]], errors="coerce")
    volume = pd.to_numeric(df[col_map["volume"]], errors="coerce")
    dv = (close * volume).dropna()
    if len(dv) < min_rows:
        return None
    return float(dv.mean())


def rank_by_dollar_volume(tickers: list[str]) -> tuple[list[dict], list[str]]:
    """Download 2015 daily bars with yfinance and rank tickers by avg dollar volume."""
    pairs = [(t, RENAMES.get(t, t)) for t in tickers]
    ranked: list[dict] = []
    missing: list[str] = []

    for i in range(0, len(pairs), BATCH_SIZE):
        batch = pairs[i : i + BATCH_SIZE]
        yahoo_syms = [now for _, now in batch]
        raw = yf.download(
            yahoo_syms,
            start=RANK_START,
            end="2016-01-01",
            auto_adjust=False,
            progress=False,
            group_by="ticker",
        )
        for t_2016, t_now in batch:
            if raw is None or raw.empty:
                sub = pd.DataFrame()
            elif isinstance(raw.columns, pd.MultiIndex):
                top_level = raw.columns.get_level_values(0)
                sub = raw[t_now] if t_now in top_level else pd.DataFrame()
            elif len(batch) == 1:
                sub = raw
            else:
                sub = pd.DataFrame()

            adv = _avg_dollar_volume(sub)
            if adv is None:
                missing.append(t_2016)
            else:
                ranked.append({
                    "ticker_2016": t_2016,
                    "ticker_now": t_now,
                    "avg_dollar_volume_2015": round(adv, 2),
                })

    # Batch downloads sometimes drop names that do trade (Yahoo rate limits), so retry each
    # missing one on its own before calling it missing.
    still_missing: list[str] = []
    for t_2016 in missing:
        t_now = RENAMES.get(t_2016, t_2016)
        adv = None
        for attempt in range(3):
            try:
                one = yf.download(t_now, start=RANK_START, end="2016-01-01", auto_adjust=False,
                                  progress=False)
            except Exception:
                one = None
            if one is not None and not one.empty:
                if isinstance(one.columns, pd.MultiIndex):
                    one.columns = one.columns.get_level_values(0)
                adv = _avg_dollar_volume(one)
            if adv is not None:
                break
            time.sleep(1.0 + attempt)
        if adv is None:
            still_missing.append(t_2016)
        else:
            ranked.append({"ticker_2016": t_2016, "ticker_now": t_now,
                           "avg_dollar_volume_2015": round(adv, 2)})

    ranked.sort(key=lambda r: (-r["avg_dollar_volume_2015"], r["ticker_2016"]))
    still_missing.sort()
    return ranked, still_missing


def build(out_path: Path = DEFAULT_OUT, force: bool = False) -> Path:
    """Build and write the frozen January-2016 universe JSON."""
    out_path = Path(out_path)
    if out_path.exists() and not force:
        raise FileExistsError(
            f"{out_path} already exists (the universe is frozen). Pass force=True to overwrite."
        )

    current, changes, unparsed = _fetch_and_parse_sp500()
    members = members_as_of(current, changes, AS_OF)
    candidates = [m for m in members if m not in ETFS]
    ranked, missing = rank_by_dollar_volume(candidates)
    top_stocks = ranked[:N_STOCKS]
    renames_applied = {t: RENAMES[t] for t in candidates if t in RENAMES}

    payload = {
        "as_of": AS_OF,
        "method": (
            "Reconstructed S&P 500 membership on 2016-01-04 by starting from current "
            "Wikipedia constituents and undoing all published constituent changes dated "
            "after 2016-01-04 (newest first), then ranking candidates by 2015 average "
            "daily dollar volume (Close * Volume) from Yahoo Finance and taking the top 100."
        ),
        "sources": [
            WIKIPEDIA_URL,
            CHANGES_URL,
            "https://finance.yahoo.com/",
        ],
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_candidates": len(candidates),
        "unparsed_change_rows": unparsed,
        "missing": {
            "note": (
                "Candidates with fewer than 200 daily bars in 2015 on Yahoo Finance. "
                "Likely acquired, merged, or delisted since 2016; this is a known "
                "survivorship bias in free historical data."
            ),
            "count": len(missing),
            "tickers": missing,
        },
        "renames_applied": renames_applied,
        "etfs": list(ETFS),
        # Every 2016 member (today's Yahoo symbol where renamed). The Pi re-ranks these with Alpaca's
        # own daily bars, which may still hold companies delisted since (Yahoo has dropped them).
        "candidates": sorted({RENAMES.get(t, t) for t in candidates}),
        "stocks": top_stocks,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen Jan-2016 intraday universe.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing universe_2016.json.")
    args = parser.parse_args()

    out = build(force=args.force)
    data = json.loads(out.read_text(encoding="utf-8"))
    stocks = data["stocks"]
    print(f"Wrote {out}")
    print(f"Candidates: {data['n_candidates']} | Missing 2015 data: {data['missing']['count']} "
          f"| Unparsed change rows: {data['unparsed_change_rows']}")
    print("Top 10:")
    for i, s in enumerate(stocks[:10], 1):
        print(f"  {i:3d}. {s['ticker_2016']:6s} ({s['ticker_now']:6s})  "
              f"${s['avg_dollar_volume_2015']:,.0f}/day")
    print("Last 5:")
    start_idx = max(1, len(stocks) - 4)
    for i, s in enumerate(stocks[-5:], start_idx):
        print(f"  {i:3d}. {s['ticker_2016']:6s} ({s['ticker_now']:6s})  "
              f"${s['avg_dollar_volume_2015']:,.0f}/day")


if __name__ == "__main__":
    main()
