"""
Universe, features, score and labels of the stock-selection trials (research/stocks/PLAN.md).

Offsets are counted in a chain's own observed days. Everything at formation date t uses data up to t only.
A name with any missing feature is left out of the universe that month (so trials and the equal-weight
benchmark see the same names).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.stocks.panel import Panel

MIN_CLOSES = 253          # 12-1 momentum needs the close 252 observed days back
MIN_PRICE = 5.0
DV_DAYS = 63
TOP = 500
MIN_BETA_OBS = 200
UNKNOWN = -0.30
FEATURES = ["mom12_1", "mom6_1", "mom3_1", "vol63", "beta252", "high252", "dvrank"]
RANKS = [f"{f}_rank" for f in FEATURES]


def month_ends(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(calendar, index=calendar)
    return pd.DatetimeIndex(s.groupby(calendar.to_period("M")).max().to_numpy())


def _values(panel: Panel, j: int, i: int) -> dict:
    """Raw features of chain j on day i (NaN where there is not enough history)."""
    idx = panel.obs_idx[j]
    k = int(np.searchsorted(idx, i, side="right"))
    out = dict.fromkeys(["mom12_1", "mom6_1", "mom3_1", "vol63", "beta252", "high252", "dv63"], np.nan)
    if k >= DV_DAYS:
        dv = panel.dollar_volume[idx[k - DV_DAYS:k], j]
        if np.isfinite(dv).all():
            out["dv63"] = float(np.median(dv))
        last = idx[k - DV_DAYS:k]
        if panel.is_ret[last, j].all():
            out["vol63"] = float(np.std(panel.r_cc[last, j], ddof=1) * np.sqrt(252))
    if k >= MIN_CLOSES:
        tr = panel.tr[:, j]
        skip = tr[idx[k - 22]]
        for name, days in (("mom12_1", 252), ("mom6_1", 126), ("mom3_1", 63)):
            out[name] = float(skip / tr[idx[k - 1 - days]] - 1)
        year = idx[k - 252:k]
        out["high252"] = float(tr[idx[k - 1]] / tr[year].max())
        m = panel.column[panel.spy]
        paired = panel.is_ret[year, j] & panel.is_ret[year, m]
        if paired.sum() >= MIN_BETA_OBS:
            y, x = panel.r_cc[year, j][paired], panel.r_cc[year, m][paired]
            x = x - x.mean()
            var = float(x @ x)
            if var > 0:
                out["beta252"] = float(x @ (y - y.mean()) / var)
    return out


def _ranked(raw: pd.DataFrame) -> pd.DataFrame:
    f = raw.copy()
    f["dvrank"] = f["dv63"].rank()
    for name in FEATURES:
        f[f"{name}_rank"] = f[name].rank(pct=True)
    return f


def features(panel: Panel, t, names: list[str]) -> pd.DataFrame:
    """Raw features, dv63 and cross-sectional percentile ranks of `names` at the close of t."""
    i = panel.day(t)
    raw = pd.DataFrame([_values(panel, panel.column[n], i) for n in names], index=list(names))
    return _ranked(raw)


def snapshot(panel: Panel, t) -> pd.DataFrame:
    """features() of the universe at t, largest dollar volume first."""
    i = panel.day(t)
    rows = {}
    for j in np.flatnonzero(panel.obs[i] & panel.alive[i] & panel.eligible[i]):
        if np.searchsorted(panel.obs_idx[j], i, side="right") < MIN_CLOSES or not panel.raw_close[i, j] >= MIN_PRICE:
            continue
        v = _values(panel, j, i)
        if all(np.isfinite(x) for x in v.values()):
            rows[panel.chains[j]] = {**v, "company_id": panel.company_id(j, i)}
    if not rows:
        return _ranked(pd.DataFrame(columns=["mom12_1", "mom6_1", "mom3_1", "vol63", "beta252", "high252", "dv63"],
                                    dtype=float))
    f = pd.DataFrame.from_dict(rows, orient="index")
    f = f.sort_index().sort_values("dv63", ascending=False, kind="mergesort")
    f = f.drop_duplicates("company_id").head(TOP).drop(columns="company_id")
    return _ranked(f)


def universe(panel: Panel, t) -> list[str]:
    return list(snapshot(panel, t).index)


def score_b(f: pd.DataFrame) -> pd.Series:
    """Trial B's score (higher = better): momentum, closeness to the 252-day high, low volatility."""
    return (f["mom12_1"].rank(pct=True) + f["high252"].rank(pct=True) + (-f["vol63"]).rank(pct=True)) / 3


def labels(panel: Panel, t, t_next, names: list[str], unknown: float = UNKNOWN) -> pd.Series:
    """Total return from the close of t to the close of t_next, with an exit inside (t, t_next] applied."""
    i, k = panel.day(t), panel.day(t_next)
    cols = [panel.column[n] for n in names]
    value = np.prod(1 + panel.r_cc[i + 1:k + 1][:, cols], axis=0)
    for n, j in enumerate(cols):
        if i < panel.exit_idx[j] <= k:
            value[n] = np.prod(1 + panel.r_cc[i + 1:panel.exit_idx[j], j]) * panel.exit_factor(j, unknown)
    return pd.Series(value - 1, index=list(names))
