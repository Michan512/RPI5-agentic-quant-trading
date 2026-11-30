"""
Range-of-outcomes analysis for a backtest's equity curve.

One period gives one number, and which year you happen to pick matters a lot.
These functions turn an equity curve into a distribution instead:

- rolling_windows: the return of every 12-month holding period that starts on a
  trading day (heavily overlapping, so ~17 years is still only ~17 independent years).
- block_bootstrap: resample real daily returns in month-long blocks (keeping
  short-term streaks and volatility clusters) to build many synthetic years.
  The strategy and its benchmark draw the SAME blocks, so their correlation is
  kept and "beat the benchmark" is a fair comparison.
- calendar_years: plain calendar-year returns.

Pure numpy/pandas, no data access: callers pass equity curves that the loader
already cut at the last visible date.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.engine import settings as S

HORIZON = S.TRADING_DAYS_PER_YEAR      # one year of trading days
BLOCK = 21                             # about one month


def rolling_windows(equity: pd.Series, bench: pd.Series | None = None,
                    horizon: int = HORIZON) -> pd.DataFrame:
    """Return of every `horizon`-day holding period, indexed by its start date."""
    if len(equity) <= horizon:
        raise ValueError(f"need more than {horizon} days of equity, got {len(equity)}")
    out = pd.DataFrame({"ret": equity.shift(-horizon) / equity - 1})
    if bench is not None:
        b = bench.reindex(equity.index)
        out["bench"] = b.shift(-horizon) / b - 1
        out["excess"] = out["ret"] - out["bench"]
    return out.dropna()


def summarize_windows(w: pd.DataFrame, hurdle: float = 0.05) -> dict:
    r = w["ret"]
    out = {
        "n_windows": int(len(r)),
        "median": float(r.median()),
        "p5": float(r.quantile(0.05)),
        "p95": float(r.quantile(0.95)),
        "worst": float(r.min()),
        "worst_start": str(r.idxmin().date()),
        "best": float(r.max()),
        "share_loss": float((r < 0).mean()),
        "share_above_hurdle": float((r > hurdle).mean()),
    }
    if "excess" in w:
        out["share_beat_bench"] = float((w["excess"] > 0).mean())
        out["median_excess"] = float(w["excess"].median())
    return out


def block_bootstrap(equity: pd.Series, bench: pd.Series | None = None, n: int = 5000,
                    horizon: int = HORIZON, block: int = BLOCK, seed: int = 0) -> dict:
    """Synthetic one-year returns from circular moving blocks of real daily returns."""
    r = np.log(equity).diff().dropna()
    if len(r) < 2 * block:
        raise ValueError("too little history to bootstrap")
    series = [r.to_numpy()]
    if bench is not None:
        rb = np.log(bench.reindex(equity.index)).diff().reindex(r.index)
        if rb.isna().any():
            raise ValueError("benchmark has gaps on the strategy's dates")
        series.append(rb.to_numpy())

    rng = np.random.default_rng(seed)
    n_blocks = -(-horizon // block)                              # ceiling division
    starts = rng.integers(0, len(r), size=(n, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)) % len(r)        # wrap around the end
    idx = idx.reshape(n, -1)[:, :horizon]
    sims = [np.expm1(s[idx].sum(axis=1)) for s in series]
    return {"strategy": sims[0], "bench": sims[1] if bench is not None else None}


def summarize_bootstrap(sim: dict, hurdle: float = 0.05) -> dict:
    s = sim["strategy"]
    out = {
        "n_sims": int(len(s)),
        "median": float(np.median(s)),
        "p5": float(np.quantile(s, 0.05)),
        "p95": float(np.quantile(s, 0.95)),
        "prob_loss": float((s < 0).mean()),
        "prob_above_hurdle": float((s > hurdle).mean()),
    }
    if sim.get("bench") is not None:
        out["prob_beat_bench"] = float((s > sim["bench"]).mean())
    return out


def calendar_years(equity: pd.Series) -> pd.Series:
    """Return per calendar year; a partial first or last year is measured from its first close."""
    last = equity.groupby(equity.index.year).last()
    first = equity.groupby(equity.index.year).first()
    prev = last.shift(1).fillna(first)
    return last / prev - 1
