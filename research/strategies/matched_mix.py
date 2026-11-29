"""
Yardstick for strategies that hold stocks (owner rule, 2026-11-29: "scale the bar by
stock share").

Given a strategy's average weights over a period, the matched passive mix holds the
same total stock share spread equally over the stocks, plus the strategy's own average
weight in each non-stock ETF, rebalanced monthly; the rest is cash. A pure stock picker
(about 100% stocks) gets the same bar as the equal-weight universe. A 75/25 stocks/gold
rule must beat a passive 75% equal-weight stocks + 25% gold.

Trusted code: it only ever sees average weights, never the strategy itself.
"""

from __future__ import annotations

import pandas as pd

from shared import limits
from shared.strategy import PriceView, Strategy
from shared.universe import STOCKS


def average_weights(weights: pd.DataFrame) -> dict[str, float]:
    """Average end-of-day weight per ticker over a backtest (missing = 0), positive only."""
    if weights is None or weights.empty:
        return {}
    avg = weights.fillna(0.0).mean()
    return {t: float(w) for t, w in avg.items() if w > 1e-6}


def stock_share(avg: dict[str, float]) -> float:
    return float(sum(w for t, w in avg.items() if t in STOCKS))


class MatchedMix(Strategy):
    name = "matched_passive_mix"
    rebalance = "monthly"

    def __init__(self, avg: dict[str, float]):
        self.share = min(stock_share(avg), 1.0)
        self.others = {t: float(w) for t, w in avg.items() if t not in STOCKS}
        total = self.share + sum(self.others.values())
        if total > 1.0:                                   # averages can't exceed 1, but be safe
            self.share /= total
            self.others = {t: w / total for t, w in self.others.items()}

    def params(self) -> dict:
        return {"stock_share": round(self.share, 4), "others": {t: round(w, 4) for t, w in self.others.items()}}

    def target_weights(self, data: PriceView) -> pd.Series:
        last = data.close.iloc[-1]
        out = {}
        trading = [s for s in STOCKS if s in last.index and pd.notna(last[s])]
        if trading and self.share > 0:
            each = min(self.share / len(trading), limits.MAX_WEIGHT_STOCK)
            out.update({s: each for s in trading})
        for t, w in self.others.items():
            if t in last.index and pd.notna(last[t]):
                out[t] = out.get(t, 0.0) + w
        return pd.Series(out, dtype=float)
