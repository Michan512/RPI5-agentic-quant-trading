"""
Probability of backtest overfitting (PBO) by combinatorially symmetric cross-validation
(CSCV; Bailey, Borwein, Lopez de Prado & Zhu, "The Probability of Backtest Overfitting", 2015).

Question it answers: if we keep picking the strategy with the best past Sharpe out of
everything we tried, how often does that pick turn out below the median of the same
set on data it wasn't picked on?

Method: cut the common history into S equal blocks (S even). For every way of choosing
S/2 blocks as "in-sample" (the rest are "out-of-sample"), pick the strategy with the best
in-sample Sharpe and find its rank among all strategies out of sample. With relative rank
w = rank / (N + 1), the logit is log(w / (1 - w)); PBO is the share of splits where the
logit is <= 0 (the pick did no better than the median out of sample).

Roughly: PBO near 0 means the ranking carries over; 0.5 means picking the best is no
better than picking at random; above 0.5 means past winners tend to become losers.

Nothing is fitted inside the folds: each strategy is a fixed rule backtested once, and
CSCV only re-slices those returns. Pure numpy/pandas, no data access.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from research.engine import settings as S


def _block_sums(returns: np.ndarray, n_blocks: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per block: count, sum and sum of squares of each column. Leftover rows go to the last block."""
    edges = np.linspace(0, len(returns), n_blocks + 1).astype(int)
    cnt = np.diff(edges).astype(float)
    s1 = np.add.reduceat(returns, edges[:-1], axis=0)
    s2 = np.add.reduceat(returns ** 2, edges[:-1], axis=0)
    return cnt, s1, s2


def _sharpe(cnt, s1, s2) -> np.ndarray:
    """Annualised Sharpe (rf = 0) from pooled sums; cnt is (k,), s1/s2 are (k, N)."""
    n = cnt[:, None]
    mean = s1 / n
    var = (s2 - n * mean ** 2) / (n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = mean / np.sqrt(var) * np.sqrt(S.TRADING_DAYS_PER_YEAR)
    return np.where(np.isfinite(sr), sr, -np.inf)          # a flat series never wins


def cscv(returns: pd.DataFrame, n_blocks: int = 16, bench: pd.Series | None = None) -> dict:
    """returns: daily returns, one column per strategy, no gaps. bench: optional daily
    returns on the same dates (never selected; used to ask whether the pick beats it)."""
    if n_blocks % 2 or n_blocks < 4:
        raise ValueError("n_blocks must be even and at least 4")
    if returns.shape[1] < 2:
        raise ValueError("need at least 2 strategies")
    if returns.isna().any().any():
        raise ValueError("returns have gaps; align them first")
    if len(returns) < 20 * n_blocks:
        raise ValueError("too little history for that many blocks")

    names = list(returns.columns)
    X = returns.to_numpy(float)
    has_bench = bench is not None
    if has_bench:
        b = bench.reindex(returns.index)
        if b.isna().any():
            raise ValueError("benchmark has gaps on the strategies' dates")
        X = np.column_stack([X, b.to_numpy(float)])
    cnt, s1, s2 = _block_sums(X, n_blocks)

    combos = np.array(list(combinations(range(n_blocks), n_blocks // 2)))
    is_mask = np.zeros((len(combos), n_blocks), bool)
    is_mask[np.arange(len(combos))[:, None], combos] = True
    oos_mask = ~is_mask
    m_is, m_oos = is_mask.astype(float), oos_mask.astype(float)

    def pooled(m):
        return m @ cnt, m @ s1, m @ s2

    sr_is, sr_oos = _sharpe(*pooled(m_is)), _sharpe(*pooled(m_oos))
    n = len(names)
    strat_is, strat_oos = sr_is[:, :n], sr_oos[:, :n]
    best = strat_is.argmax(axis=1)
    rows = np.arange(len(combos))
    # Out-of-sample rank of the in-sample pick: 1 = worst, N = best (ties averaged).
    oos_pick = strat_oos[rows, best]
    rank = (strat_oos < oos_pick[:, None]).sum(1) + ((strat_oos == oos_pick[:, None]).sum(1) + 1) / 2
    w = rank / (n + 1)
    logit = np.log(w / (1 - w))

    # Annualised mean return of the pick out of sample, for the money view.
    c_oos, s_oos, _ = pooled(m_oos)
    ann_oos = s_oos / c_oos[:, None] * S.TRADING_DAYS_PER_YEAR

    picks = pd.Series(best).map(dict(enumerate(names))).value_counts()
    out = {
        "n_strategies": n,
        "n_blocks": n_blocks,
        "n_splits": int(len(combos)),
        "days": int(len(returns)),
        "start": str(returns.index[0].date()),
        "end": str(returns.index[-1].date()),
        "pbo": float((logit <= 0).mean()),
        "median_logit": float(np.median(logit)),
        "median_sharpe_is_pick": float(np.median(strat_is[rows, best])),
        "median_sharpe_oos_pick": float(np.median(oos_pick)),
        "median_sharpe_oos_all": float(np.median(strat_oos)),
        "prob_oos_sharpe_below_zero": float((oos_pick < 0).mean()),
        "degradation_slope": float(np.polyfit(strat_is[rows, best], oos_pick, 1)[0]),
        "picked": {k: float(v / len(combos)) for k, v in picks.items()},
    }
    if has_bench:
        out["prob_pick_beats_bench_sharpe"] = float((oos_pick > sr_oos[:, n]).mean())
        out["prob_pick_beats_bench_return"] = float((ann_oos[rows, best] > ann_oos[:, n]).mean())
        out["median_excess_return_oos_pick"] = float(np.median(ann_oos[rows, best] - ann_oos[:, n]))
    return out
