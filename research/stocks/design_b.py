"""
Trial B's design check (research/stocks/PLAN.md), on Ken French data trimmed to 2005-12 while parsing.

(i) "BIG HiPRIOR" from "6 Portfolios Formed on Size and Momentum (2 x 3)", value-weighted, and
(ii) "Lo 20" from "Portfolios Formed on Variance", value-weighted, each against the market (Mkt-RF + RF)
by CAGR over 1963-07..2005-12 and both halves (1963-07..1984-12, 1985-01..2005-12). Both must beat the
market in all three, or trial B is dropped. Writes research/stocks/design_b.md; --log adds one design row.

Usage: python -m research.stocks.design_b [--log]
"""

from __future__ import annotations

import hashlib
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import french
from research.trials.log import log_trial_record, read_trials

OUT = Path(__file__).resolve().parent / "design_b.md"
FILES = {
    "momentum": ("6_Portfolios_ME_Prior_12_2_CSV.zip", "BIG HiPRIOR"),
    "low_variance": ("Portfolios_Formed_on_VAR_CSV.zip", "Lo 20"),
}
PERIODS = {"whole": ("1963-07", "2005-12"), "first half": ("1963-07", "1984-12"), "second half": ("1985-01", "2005-12")}


def value_weighted(blob: bytes, column: str) -> pd.Series:
    """The column from the first monthly value-weighted block (rows after 2005-12 are never kept)."""
    for title, frame in french.parse_blocks(french._zip_text(blob)):
        t = french._norm(title)
        if "value weight" in t and "monthly" in t and column in frame.columns:
            s = frame[column] / 100.0
            s.index = pd.PeriodIndex(s.index, freq="M")
            return s
    raise ValueError(f"no monthly value-weighted block with {column!r}")


def cagr(r: pd.Series) -> float:
    r = r.dropna()
    return float(np.prod(1 + r.to_numpy()) ** (12 / len(r)) - 1)


def evaluate(series: dict[str, pd.Series], market: pd.Series) -> dict:
    out = {}
    for label, (s, e) in PERIODS.items():
        sl = lambda x: x[(x.index >= pd.Period(s, "M")) & (x.index <= pd.Period(e, "M"))]
        out[label] = {"market": cagr(sl(market)), **{k: cagr(sl(v)) for k, v in series.items()}}
    ok = all(out[p][k] > out[p]["market"] for p in PERIODS for k in series)
    return {"cagr": out, "keep_trial_b": ok}


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    series = {k: value_weighted(french._fetch(f), col) for k, (f, col) in FILES.items()}
    french.download()
    market = french.market_returns()
    res = evaluate(series, market)
    lines = ["# Trial B design check (Ken French data to 2005-12)", "",
             "Plan: [PLAN.md](PLAN.md). Value-weighted monthly returns, CAGR, no costs (portfolio data).", "",
             "| Period | Market | Big-cap high momentum | Low variance (Lo 20) |", "|---|---:|---:|---:|"]
    for p in PERIODS:
        c = res["cagr"][p]
        lines.append(f"| {p} {PERIODS[p][0]}..{PERIODS[p][1]} | {c['market']:+.2%} | {c['momentum']:+.2%} | "
                     f"{c['low_variance']:+.2%} |")
    lines += ["", f"**Trial B: {'KEPT' if res['keep_trial_b'] else 'DROPPED'}** (both must beat the market in all three).", "",
              "Ken French data includes delisted firms (no survivorship bias of its own)."]
    if "--log" in argv:
        sha = hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()
        name = "stocks_design_b"
        if any(t["strategy"] == name and t["code_version"]["strategy_source_sha256"] == sha for t in read_trials()):
            tid = "already logged"
        else:
            tid = log_trial_record(name=name, class_path="research.stocks.design_b", idea=
                                   "Design check for stock trial B: big-cap momentum and low variance vs market, 1963-2005.",
                                   params={k: v[1] for k, v in FILES.items()}, source_sha=sha, results={},
                                   extra={"kind": "design", "arm": "stocks_xs", "design": res})
        lines.append(f"\nLogged: {tid}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report -> {OUT}")


if __name__ == "__main__":
    main()
