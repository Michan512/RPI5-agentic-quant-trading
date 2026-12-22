"""
D3 "leverage only in recoveries" design stage (research/design_round2/PLAN.md).

Rule (fixed before looking at data):
- H(t) = max total-return index over the last 504 trading days incl. t (expanding while fewer rows).
- d*(t) = latest date achieving H(t).
- Armed(t) = min index over [d*(t), t] <= 0.80 * H(t).
- Levered(t) = Armed(t) and index(t) > 200-trading-day SMA(t).
Weekly decision at the close of the last trading day of each ISO week, applied from the next
trading day: Levered -> 1.5x (50% market + 50% 2x sleeve), else 1.0x (100% market).

All data is trimmed to <= 2005-12-31 and asserted on load. Nothing from this design stage enters
the screen, gates, or 2007-2023 results.

Usage: python -m research.design_round2.recovery [--log]
"""

from __future__ import annotations

import hashlib
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import deep_history, french
from research.design_round.stacking import bey_from_discount
from research.trials.log import log_trial_record, read_trials
from shared.universe import etf, ref

OUT = Path(__file__).resolve().parent / "recovery_design.md"

DESIGN_END_TS = pd.Timestamp("2005-12-31")
EVAL_START = pd.Timestamp("1927-07-01")
EVAL_END = pd.Timestamp("2005-12-31")
SP_CROSS_START = pd.Timestamp("1962-01-01")
SP_CROSS_END = pd.Timestamp("2005-12-31")

WINDOW = 504
THRESHOLD = 0.80
SMA_WINDOW = 200

SSO_COST_PER_YEAR = 0.0163          # 0.90% fee + 0.73% measured gap to real SSO
STRESS_ADD_PRE_1990 = 0.0150        # +1.50%/yr before 1990-01-01
STRESS_ADD_FROM_1990 = 0.0050       # +0.50%/yr from 1990-01-01
STRESS_SWITCH_DATE = pd.Timestamp("1990-01-01")
COST_PER_SIDE = 0.0006              # 6 bp per side on |target - drifted|
MAX_TURNOVER = 3.00                 # 300%/yr one-way

NULL_DRAWS = 1000
NULL_SEED = 20261222
DD_TOL = 1e-12

FRENCH_PERIODS: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {
    "1927-07..2005-12": (pd.Timestamp("1927-07-01"), pd.Timestamp("2005-12-31")),
    "1927-07..1949-12": (pd.Timestamp("1927-07-01"), pd.Timestamp("1949-12-31")),
    "1950-1979": (pd.Timestamp("1950-01-01"), pd.Timestamp("1979-12-31")),
    "1980-2005": (pd.Timestamp("1980-01-01"), pd.Timestamp("2005-12-31")),
}
SP_PERIOD_NAME = "S&P 1962-2005"
FULL_PERIOD_NAME = "1927-07..2005-12"
RECENT_PERIOD_NAME = "1980-2005"


# --- core signal -------------------------------------------------------------------------------

def armed_levered(
    index: pd.Series,
    window: int = WINDOW,
    threshold: float = THRESHOLD,
    sma: int = SMA_WINDOW,
) -> tuple[pd.Series, pd.Series]:
    """Stateless recovery signal: (armed, levered) boolean Series.

    At each row t:
      H = max(index[max(0, t-window+1)..t])  (expanding while fewer than `window` rows)
      d* = latest row in that window achieving H
      armed(t) = min(index[d*..t]) <= threshold * H
      levered(t) = armed(t) and index(t) > SMA(sma)(t)  (False while SMA is NaN)
    """
    vals = index.to_numpy(dtype=float)
    n = len(vals)
    armed = np.zeros(n, dtype=bool)
    has_nan = bool(np.isnan(vals).any())

    for t in range(n):
        vt = vals[t]
        if has_nan and np.isnan(vt):
            continue
        lo = 0 if t < window else t - window + 1
        w = vals[lo : t + 1]
        if has_nan and np.isnan(w).any():
            h = float(np.nanmax(w))
            w_rev = np.where(np.isnan(w[::-1]), -np.inf, w[::-1])
            d_star = t - int(np.argmax(w_rev))
            low_since = float(np.nanmin(vals[d_star : t + 1]))
        else:
            h = float(w.max())
            d_star = t - int(np.argmax(w[::-1]))
            low_since = float(vals[d_star : t + 1].min())
        armed[t] = low_since <= threshold * h

    sma_s = index.rolling(sma, min_periods=sma).mean()
    armed_s = pd.Series(armed, index=index.index, dtype=bool, name="armed")
    levered_s = (armed_s & (index > sma_s)).fillna(False).astype(bool)
    levered_s.name = "levered"
    return armed_s, levered_s


# --- weekly decision schedule ------------------------------------------------------------------

def is_week_end(dates: pd.DatetimeIndex) -> np.ndarray:
    """True on the last trading day of each ISO week (or the final row)."""
    n = len(dates)
    if n == 0:
        return np.zeros(0, dtype=bool)
    iso = dates.isocalendar()
    week_key = iso["year"].to_numpy(dtype=np.int64) * 100 + iso["week"].to_numpy(dtype=np.int64)
    out = np.empty(n, dtype=bool)
    out[:-1] = week_key[:-1] != week_key[1:]
    out[-1] = True
    return out


def applied_decision_mask(dates: pd.DatetimeIndex) -> np.ndarray:
    """True on days where a previous week-end decision applies (next trading day)."""
    n = len(dates)
    out = np.zeros(n, dtype=bool)
    if n > 1:
        out[1:] = is_week_end(dates)[:-1]
    return out


def weekly_target_leverage(
    signal: pd.Series,
    lev: float = 1.5,
    base: float = 1.0,
) -> pd.Series:
    """Decide at each week-end close; apply from the next trading day until next decision."""
    dates = pd.DatetimeIndex(signal.index)
    we = is_week_end(dates)
    sig_arr = signal.fillna(False).to_numpy(dtype=bool)
    decided = np.where(we, np.where(sig_arr, lev, base), np.nan)
    target = pd.Series(decided, index=signal.index, dtype=float).ffill().shift(1).fillna(base)
    target.name = "target_lev"
    return target


# --- two-sleeve drifted-weight simulator -------------------------------------------------------

def simulate(
    m: pd.Series,
    rf: pd.Series,
    target_lev: pd.Series | float,
    cost_c: float | pd.Series = SSO_COST_PER_YEAR,
    dates: pd.DatetimeIndex | None = None,
    cost_per_side: float = COST_PER_SIDE,
    rebalance_mask: np.ndarray | pd.Series | None = None,
) -> dict[str, pd.Series]:
    """Two-sleeve daily-drifting simulator with weekly rebalancing.

    Sleeve 0 (market): earns m.
    Sleeve 1 (2x): earns 2*m - rf - c * (calendar days since previous row) / 365.25.
    Target 1.5x -> (0.5, 0.5); target 1.0x -> (1.0, 0.0).
    Rebalance cost on applied decision days: cost_per_side * sum(|target - drifted|).
    """
    idx = pd.DatetimeIndex(m.index if dates is None else dates)
    n = len(idx)
    m_arr = m.to_numpy(dtype=float)
    rf_arr = rf.reindex(idx).to_numpy(dtype=float)

    if isinstance(target_lev, pd.Series):
        tl_arr = target_lev.reindex(idx).to_numpy(dtype=float)
    else:
        tl_arr = np.full(n, float(target_lev), dtype=float)

    if isinstance(cost_c, pd.Series):
        c_arr = cost_c.reindex(idx).to_numpy(dtype=float)
    else:
        c_arr = np.full(n, float(cost_c), dtype=float)

    if rebalance_mask is None:
        reb = applied_decision_mask(idx)
    elif isinstance(rebalance_mask, pd.Series):
        reb = rebalance_mask.reindex(idx).fillna(False).to_numpy(dtype=bool)
    else:
        reb = np.asarray(rebalance_mask, dtype=bool)

    dt_days = np.zeros(n, dtype=float)
    if n > 1:
        dt_days[1:] = (idx[1:] - idx[:-1]).days.astype(float)

    ret_out = np.zeros(n, dtype=float)
    turn_out = np.zeros(n, dtype=float)

    w1 = float(tl_arr[0]) - 1.0 if n > 0 else 0.0
    w0 = 1.0 - w1

    for i in range(n):
        if i > 0 and reb[i]:
            tw1 = float(tl_arr[i]) - 1.0
            tw0 = 1.0 - tw1
            gross_turn = abs(tw0 - w0) + abs(tw1 - w1)
            cost = cost_per_side * gross_turn
            turn_out[i] = gross_turn * 0.5
            w0, w1 = tw0, tw1
        else:
            cost = 0.0

        r0 = m_arr[i]
        r1 = 2.0 * r0 - rf_arr[i] - c_arr[i] * dt_days[i] / 365.25
        gross = w0 * r0 + w1 * r1
        ret_out[i] = gross - cost

        v0 = w0 * (1.0 + r0)
        v1 = w1 * (1.0 + r1)
        tot = v0 + v1
        if tot > 0.0:
            w0 = v0 / tot
            w1 = v1 / tot

    return {
        "returns": pd.Series(ret_out, index=idx, dtype=float, name="returns"),
        "turnover": pd.Series(turn_out, index=idx, dtype=float, name="turnover"),
    }


def stress_cost_series(dates: pd.DatetimeIndex) -> pd.Series:
    """c + 1.50%/yr before 1990-01-01, c + 0.50%/yr from 1990-01-01."""
    vals = np.where(
        dates < STRESS_SWITCH_DATE,
        SSO_COST_PER_YEAR + STRESS_ADD_PRE_1990,
        SSO_COST_PER_YEAR + STRESS_ADD_FROM_1990,
    )
    return pd.Series(vals, index=dates, dtype=float, name="cost_stress")


# --- metrics & episodes ------------------------------------------------------------------------

def compute_metrics(
    returns: pd.Series,
    rf: pd.Series,
    turnover: pd.Series | None = None,
) -> dict[str, float]:
    """Calendar-year CAGR, excess-of-rf Sharpe, worst close-to-close drawdown, one-way turnover/yr."""
    r = returns.dropna()
    if len(r) < 2:
        return {
            "cagr": float("nan"),
            "sharpe": float("nan"),
            "max_drawdown": float("nan"),
            "turnover_per_year": float("nan"),
        }
    years = (r.index[-1] - r.index[0]).days / 365.25
    arr = r.to_numpy(dtype=float)
    cagr = float(np.prod(1.0 + arr) ** (1.0 / years) - 1.0) if years > 0 else float("nan")

    rf_arr = rf.reindex(r.index).fillna(0.0).to_numpy(dtype=float)
    exc = arr - rf_arr
    obs_per_year = len(arr) / years if years > 0 else 0.0
    std = float(np.std(exc, ddof=1))
    sharpe = float(np.mean(exc) / std * np.sqrt(obs_per_year)) if std > 0.0 else 0.0

    eq = np.concatenate(([1.0], np.cumprod(1.0 + arr)))
    peaks = np.maximum.accumulate(eq)
    max_dd = float(np.min(eq / peaks - 1.0))

    turn_py = float(turnover.reindex(r.index).fillna(0.0).sum() / years) if (turnover is not None and years > 0) else 0.0
    return {
        "cagr": cagr,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "turnover_per_year": turn_py,
    }


def extract_episodes(
    levered_applied: pd.Series,
    rule_ret: pd.Series,
    mkt_ret: pd.Series,
) -> list[dict]:
    """Maximal contiguous runs of levered applied days with market return and rule - market."""
    idx = pd.DatetimeIndex(levered_applied.index)
    lev = levered_applied.fillna(False).to_numpy(dtype=bool)
    r_arr = rule_ret.reindex(idx).to_numpy(dtype=float)
    m_arr = mkt_ret.reindex(idx).to_numpy(dtype=float)
    n = len(idx)
    episodes: list[dict] = []
    i = 0
    while i < n:
        if not lev[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and lev[j + 1]:
            j += 1
        mkt_r = float(np.prod(1.0 + m_arr[i : j + 1]) - 1.0)
        rule_r = float(np.prod(1.0 + r_arr[i : j + 1]) - 1.0)
        episodes.append({
            "start": idx[i],
            "end": idx[j],
            "days": int(j - i + 1),
            "mkt_return": mkt_r,
            "rule_return": rule_r,
            "excess": rule_r - mkt_r,
        })
        i = j + 1
    return episodes


def mean_excess_per_levered_day(
    rule_ret: pd.Series,
    mkt_ret: pd.Series,
    target_lev: pd.Series,
) -> float:
    """Mean daily (rule - market) over days where target_lev > 1.0."""
    idx = rule_ret.index
    mask = target_lev.reindex(idx).to_numpy(dtype=float) > 1.0
    if not mask.any():
        return float("nan")
    exc = rule_ret.to_numpy(dtype=float) - mkt_ret.reindex(idx).to_numpy(dtype=float)
    return float(np.mean(exc[mask]))


# --- weekly-collapsed null ---------------------------------------------------------------------

def _week_segments(dates: pd.DatetimeIndex, applied: np.ndarray) -> list[tuple[int, int]]:
    """Partition 0..len(dates)-1 into segments starting at each applied decision day."""
    n = len(dates)
    if n == 0:
        return []
    starts = [0] + [i for i in range(1, n) if applied[i]]
    segs = []
    for k, s in enumerate(starts):
        e = starts[k + 1] - 1 if k + 1 < len(starts) else n - 1
        segs.append((s, e))
    return segs


def _episode_lengths_bool(arr: np.ndarray) -> list[int]:
    lengths = []
    i = 0
    n = len(arr)
    while i < n:
        if not arr[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and arr[j + 1]:
            j += 1
        lengths.append(j - i + 1)
        i = j + 1
    return lengths


def place_runs(lengths: list[int], n_weeks: int, rng: np.random.Generator) -> np.ndarray:
    """Uniformly place non-overlapping runs of `lengths` in `n_weeks` with >=1 unlevered week gap."""
    mask = np.zeros(n_weeks, dtype=bool)
    k = len(lengths)
    if k == 0:
        return mask
    total_len = sum(lengths)
    slack = n_weeks - total_len - (k - 1)
    if slack < 0:
        raise ValueError(f"cannot fit {k} runs (total {total_len}) with gaps into {n_weeks} weeks")
    order = rng.permutation(k)
    picks = np.sort(rng.choice(slack + k, size=k, replace=False))
    pos = 0
    for j in range(k):
        gap = int(picks[j]) if j == 0 else int(picks[j] - picks[j - 1] - 1)
        pos += gap
        ln = int(lengths[int(order[j])])
        mask[pos : pos + ln] = True
        pos += ln
        if j < k - 1:
            pos += 1  # mandatory unlevered week between runs
    return mask


def _weekly_cagr(
    r0_week: np.ndarray,
    r1_week: np.ndarray,
    lev_week: np.ndarray,
    years: float,
    cost_per_side: float,
) -> float:
    """Exact net CAGR of the two-sleeve drifted-weight model collapsed to weekly segments."""
    n = len(r0_week)
    if n == 0 or years <= 0:
        return float("nan")
    w1 = 0.5 if lev_week[0] else 0.0
    w0 = 1.0 - w1
    eq = 1.0
    for i in range(n):
        if i > 0:
            tw1 = 0.5 if lev_week[i] else 0.0
            tw0 = 1.0 - tw1
            cost = cost_per_side * (abs(tw0 - w0) + abs(tw1 - w1))
            w0, w1 = tw0, tw1
        else:
            cost = 0.0
        g0 = 1.0 + r0_week[i]
        g1 = 1.0 + r1_week[i]
        v0 = w0 * g0
        v1 = w1 * g1
        tot = v0 + v1
        eq *= tot - cost
        if tot > 0.0:
            w0 = v0 / tot
            w1 = v1 / tot
    return float(eq ** (1.0 / years) - 1.0)


def random_placement_null(
    m: pd.Series,
    rf: pd.Series,
    target_lev: pd.Series,
    cost_c: float | pd.Series = SSO_COST_PER_YEAR,
    cost_per_side: float = COST_PER_SIDE,
    n_draws: int = NULL_DRAWS,
    seed: int = NULL_SEED,
    rebalance_mask: np.ndarray | pd.Series | None = None,
) -> dict:
    """Random-placement null on the weekly grid with >= 1 unlevered week between runs."""
    idx = pd.DatetimeIndex(m.index)
    n = len(idx)
    if rebalance_mask is None:
        applied = applied_decision_mask(idx)
    elif isinstance(rebalance_mask, pd.Series):
        applied = rebalance_mask.reindex(idx).fillna(False).to_numpy(dtype=bool)
    else:
        applied = np.asarray(rebalance_mask, dtype=bool)

    m_arr = m.to_numpy(dtype=float)
    rf_arr = rf.reindex(idx).to_numpy(dtype=float)
    tl_arr = target_lev.reindex(idx).to_numpy(dtype=float)
    if isinstance(cost_c, pd.Series):
        c_arr = cost_c.reindex(idx).to_numpy(dtype=float)
    else:
        c_arr = np.full(n, float(cost_c), dtype=float)

    dt_days = np.zeros(n, dtype=float)
    if n > 1:
        dt_days[1:] = (idx[1:] - idx[:-1]).days.astype(float)
    r2x = 2.0 * m_arr - rf_arr - c_arr * dt_days / 365.25

    segs = _week_segments(idx, applied)
    n_weeks = len(segs)
    r0_w = np.empty(n_weeks, dtype=float)
    r1_w = np.empty(n_weeks, dtype=float)
    lev_w = np.empty(n_weeks, dtype=bool)
    for k, (s, e) in enumerate(segs):
        r0_w[k] = float(np.prod(1.0 + m_arr[s : e + 1]) - 1.0)
        r1_w[k] = float(np.prod(1.0 + r2x[s : e + 1]) - 1.0)
        lev_w[k] = bool(tl_arr[s] > 1.0)

    years = (idx[-1] - idx[0]).days / 365.25
    mkt_cagr = float(np.prod(1.0 + m_arr) ** (1.0 / years) - 1.0)
    lengths = _episode_lengths_bool(lev_w)

    rng = np.random.default_rng(seed)
    draws = np.empty(n_draws, dtype=float)
    if not lengths:
        draws.fill(0.0)
    else:
        for d in range(n_draws):
            mask = place_runs(lengths, n_weeks, rng)
            draws[d] = _weekly_cagr(r0_w, r1_w, mask, years, cost_per_side) - mkt_cagr

    return {
        "draws": draws,
        "p50": float(np.percentile(draws, 50)),
        "p90": float(np.percentile(draws, 90)),
        "p95": float(np.percentile(draws, 95)),
        "episode_lengths": lengths,
        "n_weeks": n_weeks,
        "n_draws": n_draws,
        "seed": seed,
    }


# --- leave-best-episode-out & kill tests -------------------------------------------------------

def leave_best_episode_out(
    m: pd.Series,
    rf: pd.Series,
    target_lev: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cost_c: float | pd.Series = SSO_COST_PER_YEAR,
    cost_per_side: float = COST_PER_SIDE,
    rebalance_mask: np.ndarray | pd.Series | None = None,
) -> dict:
    """Drop the largest-excess episode inside [start, end] and re-simulate."""
    idx = pd.DatetimeIndex(m.index)
    mask_p = (idx >= start) & (idx <= end)
    m_p = m.loc[mask_p]
    rf_p = rf.loc[mask_p]
    tl_p = target_lev.loc[mask_p]
    c_p = cost_c.loc[mask_p] if isinstance(cost_c, pd.Series) else cost_c
    if rebalance_mask is None:
        reb_p = applied_decision_mask(idx)[mask_p]
    elif isinstance(rebalance_mask, pd.Series):
        reb_p = rebalance_mask.reindex(idx).fillna(False).to_numpy(dtype=bool)[mask_p]
    else:
        reb_p = np.asarray(rebalance_mask, dtype=bool)[mask_p]

    base_sim = simulate(m_p, rf_p, tl_p, c_p, cost_per_side=cost_per_side, rebalance_mask=reb_p)
    eps = extract_episodes(tl_p > 1.0, base_sim["returns"], m_p)
    mkt_cagr = compute_metrics(m_p, rf_p)["cagr"]
    if not eps:
        base_cagr = compute_metrics(base_sim["returns"], rf_p, base_sim["turnover"])["cagr"]
        return {
            "dropped_episode": None,
            "cagr_without_best": base_cagr,
            "market_cagr": mkt_cagr,
            "passed": bool(base_cagr > mkt_cagr),
        }

    best = max(eps, key=lambda ep: ep["excess"])
    mod_tl = tl_p.copy()
    mod_tl.loc[(mod_tl.index >= best["start"]) & (mod_tl.index <= best["end"])] = 1.0
    mod_sim = simulate(m_p, rf_p, mod_tl, c_p, cost_per_side=cost_per_side, rebalance_mask=reb_p)
    new_cagr = compute_metrics(mod_sim["returns"], rf_p, mod_sim["turnover"])["cagr"]
    return {
        "dropped_episode": best,
        "cagr_without_best": new_cagr,
        "market_cagr": mkt_cagr,
        "passed": bool(new_cagr > mkt_cagr),
    }


def evaluate_kill_tests(
    metrics: dict[str, dict[str, dict[str, float]]],
    mean_exc_lev_rule: float,
    mean_exc_lev_c2: float,
    null_p90: float,
    leave_out: dict[str, dict],
    stress_cagr: dict[str, float],
) -> dict:
    """Evaluate PLAN kill tests 1-7; candidate = 'D3' iff all pass."""
    all_five = list(FRENCH_PERIODS) + [SP_PERIOD_NAME]
    t1 = all(metrics["rule"][p]["cagr"] > metrics["market"][p]["cagr"] for p in all_five)
    t2 = all(metrics["rule"][p]["max_drawdown"] >= metrics["market"][p]["max_drawdown"] - DD_TOL for p in all_five)

    r_full = metrics["rule"][FULL_PERIOD_NAME]
    m_full = metrics["market"][FULL_PERIOD_NAME]
    c2_full = metrics["C2"][FULL_PERIOD_NAME]
    t3 = (
        r_full["cagr"] > metrics["C3"][FULL_PERIOD_NAME]["cagr"]
        and r_full["sharpe"] > m_full["sharpe"]
        and r_full["sharpe"] > c2_full["sharpe"]
        and mean_exc_lev_rule > mean_exc_lev_c2
    )

    obs_excess_cagr = r_full["cagr"] - m_full["cagr"]
    t4 = obs_excess_cagr > null_p90

    t5 = bool(leave_out["1927-2005"]["passed"] and leave_out["1950-2005"]["passed"])

    t6 = (
        stress_cagr[FULL_PERIOD_NAME] > metrics["market"][FULL_PERIOD_NAME]["cagr"]
        and stress_cagr[RECENT_PERIOD_NAME] > metrics["market"][RECENT_PERIOD_NAME]["cagr"]
    )

    t7 = r_full["turnover_per_year"] <= MAX_TURNOVER

    tests = {
        "test_1_cagr_beats_market": bool(t1),
        "test_2_drawdown": bool(t2),
        "test_3_pieces_add": bool(t3),
        "test_4_null_p90": bool(t4),
        "test_5_leave_best_out": bool(t5),
        "test_6_cost_stress": bool(t6),
        "test_7_turnover": bool(t7),
    }
    passed = all(tests.values())
    tests["passed"] = bool(passed)
    return {
        "tests": tests,
        "candidate": "D3" if passed else None,
        "details": {
            "obs_excess_cagr": float(obs_excess_cagr),
            "null_p90": float(null_p90),
            "mean_exc_lev_rule": float(mean_exc_lev_rule),
            "mean_exc_lev_c2": float(mean_exc_lev_c2),
            "turnover_per_year": float(r_full["turnover_per_year"]),
        },
    }


# --- data runners ------------------------------------------------------------------------------

def _run_variants(
    index: pd.Series,
    m: pd.Series,
    rf: pd.Series,
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
) -> dict:
    armed, levered = armed_levered(index)
    sma_s = index.rolling(SMA_WINDOW, min_periods=SMA_WINDOW).mean()
    above_sma = (index > sma_s).fillna(False).astype(bool)

    t_rule = weekly_target_leverage(levered)
    t_c1 = pd.Series(1.5, index=index.index, dtype=float)
    t_c2 = weekly_target_leverage(above_sma)
    t_c3 = weekly_target_leverage(armed)

    full_applied = pd.Series(applied_decision_mask(pd.DatetimeIndex(index.index)), index=index.index, dtype=bool)
    ev = (index.index >= eval_start) & (index.index <= eval_end)
    m_ev, rf_ev = m.loc[ev], rf.loc[ev]
    reb_ev = full_applied.loc[ev].to_numpy(dtype=bool)

    sims = {
        "rule": simulate(m_ev, rf_ev, t_rule.loc[ev], SSO_COST_PER_YEAR, rebalance_mask=reb_ev),
        "C1": simulate(m_ev, rf_ev, t_c1.loc[ev], SSO_COST_PER_YEAR, rebalance_mask=reb_ev),
        "C2": simulate(m_ev, rf_ev, t_c2.loc[ev], SSO_COST_PER_YEAR, rebalance_mask=reb_ev),
        "C3": simulate(m_ev, rf_ev, t_c3.loc[ev], SSO_COST_PER_YEAR, rebalance_mask=reb_ev),
    }
    return {
        "m": m_ev,
        "rf": rf_ev,
        "reb": reb_ev,
        "targets": {"rule": t_rule.loc[ev], "C1": t_c1.loc[ev], "C2": t_c2.loc[ev], "C3": t_c3.loc[ev]},
        "sims": sims,
        "armed": armed.loc[ev],
        "levered": levered.loc[ev],
    }


def _slice_sim(sim: dict[str, pd.Series], start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.Series, pd.Series]:
    r = sim["returns"]
    t = sim["turnover"]
    mask = (r.index >= start) & (r.index <= end)
    return r.loc[mask], t.loc[mask]


def run_design(
    ff_daily: pd.DataFrame,
    sp_close: pd.DataFrame,
) -> dict:
    if ff_daily.index.max() > DESIGN_END_TS:
        raise ValueError(f"French daily data exceeds {DESIGN_END_TS.date()}: {ff_daily.index.max().date()}")
    if sp_close.index.max() > DESIGN_END_TS:
        raise ValueError(f"S&P panel exceeds {DESIGN_END_TS.date()}: {sp_close.index.max().date()}")

    # Ken French daily: m = Mkt-RF + RF
    ff = ff_daily.sort_index()
    ff_m = (ff["Mkt-RF"] + ff["RF"]).astype(float)
    ff_rf = ff["RF"].astype(float)
    ff_idx = (1.0 + ff_m).cumprod()
    fr = _run_variants(ff_idx, ff_m, ff_rf, EVAL_START, EVAL_END)

    # S&P 500 1962-2005 cross-check using deep_history close[broad_index] and lagged ^IRX
    sp_idx = sp_close[etf("broad_index")].dropna().sort_index()
    irx = sp_close[ref("yield_3m")].reindex(sp_idx.index).ffill()
    sp_m = sp_idx.pct_change()
    bey = bey_from_discount(irx / 100.0)
    sp_rf = (1.0 + bey.shift(1)) ** (1.0 / 252.0) - 1.0
    valid = sp_m.notna() & sp_rf.notna()
    sp_idx_v = sp_idx.loc[valid]
    sp_m_v = sp_m.loc[valid]
    sp_rf_v = sp_rf.loc[valid]
    sp = _run_variants(sp_idx_v, sp_m_v, sp_rf_v, SP_CROSS_START, SP_CROSS_END)

    variants = ("rule", "market", "C1", "C2", "C3")
    metrics: dict[str, dict[str, dict[str, float]]] = {v: {} for v in variants}

    for pname, (s, e) in FRENCH_PERIODS.items():
        m_p = fr["m"].loc[(fr["m"].index >= s) & (fr["m"].index <= e)]
        rf_p = fr["rf"].loc[(fr["rf"].index >= s) & (fr["rf"].index <= e)]
        metrics["market"][pname] = compute_metrics(m_p, rf_p)
        for v in ("rule", "C1", "C2", "C3"):
            r_p, t_p = _slice_sim(fr["sims"][v], s, e)
            metrics[v][pname] = compute_metrics(r_p, rf_p, t_p)

    metrics["market"][SP_PERIOD_NAME] = compute_metrics(sp["m"], sp["rf"])
    for v in ("rule", "C1", "C2", "C3"):
        metrics[v][SP_PERIOD_NAME] = compute_metrics(sp["sims"][v]["returns"], sp["rf"], sp["sims"][v]["turnover"])

    # Episodes & time levered
    fr_episodes = extract_episodes(fr["targets"]["rule"] > 1.0, fr["sims"]["rule"]["returns"], fr["m"])
    sp_episodes = extract_episodes(sp["targets"]["rule"] > 1.0, sp["sims"]["rule"]["returns"], sp["m"])
    fr_time_lev = float((fr["targets"]["rule"] > 1.0).mean())
    sp_time_lev = float((sp["targets"]["rule"] > 1.0).mean())

    # Mean excess per levered day (rule vs C2, 1927-2005)
    exc_lev_rule = mean_excess_per_levered_day(fr["sims"]["rule"]["returns"], fr["m"], fr["targets"]["rule"])
    exc_lev_c2 = mean_excess_per_levered_day(fr["sims"]["C2"]["returns"], fr["m"], fr["targets"]["C2"])

    # Random-placement null (1927-07..2005-12)
    null = random_placement_null(
        fr["m"], fr["rf"], fr["targets"]["rule"],
        cost_c=SSO_COST_PER_YEAR, cost_per_side=COST_PER_SIDE,
        n_draws=NULL_DRAWS, seed=NULL_SEED, rebalance_mask=fr["reb"],
    )
    obs_excess = metrics["rule"][FULL_PERIOD_NAME]["cagr"] - metrics["market"][FULL_PERIOD_NAME]["cagr"]
    null_pct = float(np.mean(null["draws"] < obs_excess) * 100.0)

    # Leave-best-episode-out (1927-2005 and 1950-2005)
    leave_out = {
        "1927-2005": leave_best_episode_out(
            fr["m"], fr["rf"], fr["targets"]["rule"],
            EVAL_START, EVAL_END, SSO_COST_PER_YEAR, COST_PER_SIDE, fr["reb"],
        ),
        "1950-2005": leave_best_episode_out(
            fr["m"], fr["rf"], fr["targets"]["rule"],
            pd.Timestamp("1950-01-01"), EVAL_END, SSO_COST_PER_YEAR, COST_PER_SIDE, fr["reb"],
        ),
    }

    # Cost stress (1927-2005 and 1980-2005)
    sc = stress_cost_series(pd.DatetimeIndex(fr["m"].index))
    stress_sim = simulate(fr["m"], fr["rf"], fr["targets"]["rule"], sc, cost_per_side=COST_PER_SIDE, rebalance_mask=fr["reb"])
    stress_cagr = {}
    for pname in (FULL_PERIOD_NAME, RECENT_PERIOD_NAME):
        s, e = FRENCH_PERIODS[pname]
        r_p, t_p = _slice_sim(stress_sim, s, e)
        rf_p = fr["rf"].loc[(fr["rf"].index >= s) & (fr["rf"].index <= e)]
        stress_cagr[pname] = compute_metrics(r_p, rf_p, t_p)["cagr"]

    kt = evaluate_kill_tests(metrics, exc_lev_rule, exc_lev_c2, null["p90"], leave_out, stress_cagr)

    return {
        "metrics": metrics,
        "fr_episodes": fr_episodes,
        "sp_episodes": sp_episodes,
        "fr_time_lev": fr_time_lev,
        "sp_time_lev": sp_time_lev,
        "null": {k: v for k, v in null.items() if k != "draws"},
        "null_percentile": null_pct,
        "leave_out": leave_out,
        "stress_cagr": stress_cagr,
        "tests": kt["tests"],
        "details": kt["details"],
        "candidate": kt["candidate"],
    }


# --- report & logging --------------------------------------------------------------------------

def _fmt_cell(m: dict[str, float]) -> str:
    return f"{m['cagr']:+.2%} / {m['sharpe']:.2f} / {m['max_drawdown']:.1%} / {m['turnover_per_year']:.0%}"


def _episode_table(episodes: list[dict]) -> list[str]:
    lines = [
        "| Start | End | Days | Market | Rule | Rule - Market |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for ep in episodes:
        lines.append(
            f"| {ep['start'].date()} | {ep['end'].date()} | {ep['days']} | "
            f"{ep['mkt_return']:+.1%} | {ep['rule_return']:+.1%} | {ep['excess']:+.1%} |"
        )
    if not episodes:
        lines.append("| (none) | - | 0 | - | - | - |")
    return lines


def format_report(res: dict) -> str:
    all_periods = list(FRENCH_PERIODS) + [SP_PERIOD_NAME]
    lines = [
        "# D3 recovery-leverage design stage (data <= 2005-12-31)",
        "",
        "Plan: [PLAN.md](PLAN.md). Two-sleeve daily-drifting simulator with weekly rebalancing "
        "(last trading day of ISO week, applied next trading day), 6 bp per side on |target - drifted|, "
        "SSO cost c = 1.63%/yr accrued by calendar days (stress: +1.50%/yr pre-1990, +0.50%/yr from 1990). "
        "Cells show `CAGR / Sharpe (excess of rf) / worst fall / one-way turnover/yr`.",
        "",
        f"Time levered: French 1927-2005 **{res['fr_time_lev']:.1%}**, S&P 1962-2005 **{res['sp_time_lev']:.1%}**.",
        "",
        "## Performance by period",
        "",
        "| Period | Rule (D3) | Market | C1 (always 1.5x) | C2 (I > SMA200) | C3 (armed only) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for p in all_periods:
        row = [p] + [_fmt_cell(res["metrics"][v][p]) for v in ("rule", "market", "C1", "C2", "C3")]
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        f"## Levered episodes (French 1927-2005: {len(res['fr_episodes'])} episodes)",
        "",
        *_episode_table(res["fr_episodes"]),
        "",
        f"## Levered episodes (S&P 1962-2005 cross-check: {len(res['sp_episodes'])} episodes)",
        "",
        *_episode_table(res["sp_episodes"]),
        "",
        "## Random-placement null (1927-07..2005-12, weekly grid)",
        "",
        f"- Draws: {res['null']['n_draws']} (seed {res['null']['seed']}), "
        f"{len(res['null']['episode_lengths'])} episode runs placed in {res['null']['n_weeks']} weeks "
        "(>= 1 unlevered week between runs).",
        f"- Null excess CAGR (rule - market): p50 {res['null']['p50']:+.2%}, "
        f"p90 {res['null']['p90']:+.2%}, p95 {res['null']['p95']:+.2%}.",
        f"- Observed excess CAGR: **{res['details']['obs_excess_cagr']:+.2%}** "
        f"(**{res['null_percentile']:.1f}th percentile**).",
        "",
        "## Leave-best-episode-out",
        "",
        "| Period | Dropped episode | Excess | CAGR w/o best | Market CAGR | Pass |",
        "|---|---|---:|---:|---:|---|",
    ]
    for pname in ("1927-2005", "1950-2005"):
        lo = res["leave_out"][pname]
        ep = lo["dropped_episode"]
        ep_str = f"{ep['start'].date()}..{ep['end'].date()}" if ep else "(none)"
        exc_str = f"{ep['excess']:+.1%}" if ep else "-"
        lines.append(
            f"| {pname} | {ep_str} | {exc_str} | {lo['cagr_without_best']:+.2%} | "
            f"{lo['market_cagr']:+.2%} | {'PASS' if lo['passed'] else 'FAIL'} |"
        )

    lines += [
        "",
        "## Cost stress (c + 1.50%/yr pre-1990, c + 0.50%/yr from 1990)",
        "",
        "| Period | Stress Rule CAGR | Market CAGR | Pass |",
        "|---|---:|---:|---|",
    ]
    for pname in (FULL_PERIOD_NAME, RECENT_PERIOD_NAME):
        sc_cagr = res["stress_cagr"][pname]
        mc = res["metrics"]["market"][pname]["cagr"]
        lines.append(f"| {pname} | {sc_cagr:+.2%} | {mc:+.2%} | {'PASS' if sc_cagr > mc else 'FAIL'} |")

    d = res["details"]
    lines += [
        "",
        "## Kill tests (PLAN 1-7)",
        "",
        "| Test | Detail | Result |",
        "|---|---|---|",
        f"| 1. CAGR > market (4 French + S&P) | all 5 periods | {'PASS' if res['tests']['test_1_cagr_beats_market'] else 'FAIL'} |",
        f"| 2. Drawdown <= market (4 French + S&P, tol 1e-12) | all 5 periods | {'PASS' if res['tests']['test_2_drawdown'] else 'FAIL'} |",
        f"| 3. Pieces add (1927-2005) | mean exc/lev day rule {d['mean_exc_lev_rule']*1e4:+.2f} bp vs C2 {d['mean_exc_lev_c2']*1e4:+.2f} bp | {'PASS' if res['tests']['test_3_pieces_add'] else 'FAIL'} |",
        f"| 4. Null p90 (1927-2005) | {d['obs_excess_cagr']:+.2%} vs p90 {d['null_p90']:+.2%} | {'PASS' if res['tests']['test_4_null_p90'] else 'FAIL'} |",
        f"| 5. Leave-best-episode-out | 1927-2005 & 1950-2005 | {'PASS' if res['tests']['test_5_leave_best_out'] else 'FAIL'} |",
        f"| 6. Cost stress | 1927-2005 & 1980-2005 | {'PASS' if res['tests']['test_6_cost_stress'] else 'FAIL'} |",
        f"| 7. Turnover <= 300%/yr | {d['turnover_per_year']:.1%} | {'PASS' if res['tests']['test_7_turnover'] else 'FAIL'} |",
        f"| **ALL PASS** | | **{'PASS' if res['tests']['passed'] else 'FAIL'}** |",
        "",
        f"**Candidate: {res['candidate'] or 'none'}**.",
    ]
    return "\n".join(lines) + "\n"


def _log_design_row(res: dict) -> str:
    sha = hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()
    name = "design_d3_recovery_lev"
    existing = read_trials()
    if any(
        t["strategy"] == name and t["code_version"]["strategy_source_sha256"] == sha
        for t in existing
    ):
        return f"{name}: already logged"
    tid = log_trial_record(
        name=name,
        class_path="research.design_round2.recovery",
        idea="Design stage D3: leverage only in recoveries (1.5x when armed after >=20% drop from 504d high and > SMA200, weekly, <= 2005-12).",
        params={
            "window": WINDOW,
            "threshold": THRESHOLD,
            "sma": SMA_WINDOW,
            "sso_cost_per_year": SSO_COST_PER_YEAR,
            "cost_per_side": COST_PER_SIDE,
            "null_draws": NULL_DRAWS,
            "null_seed": NULL_SEED,
        },
        source_sha=sha,
        results={},
        extra={
            "kind": "design",
            "round": "design_round2",
            "tests": res["tests"],
            "candidate": res["candidate"],
        },
    )
    return f"{name}: trial {tid}"


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    french.download_daily()
    ff_daily = french.daily_factors()
    assert ff_daily.index.max() <= DESIGN_END_TS, f"French daily exceeds {DESIGN_END_TS.date()}"

    panel = deep_history.build_panel()
    sp_close = panel["close"]
    assert sp_close.index.max() <= DESIGN_END_TS, f"deep history exceeds {DESIGN_END_TS.date()}"

    res = run_design(ff_daily, sp_close)
    text = format_report(res)

    if "--log" in argv:
        logged = _log_design_row(res)
        text += "\nLogged: " + logged + "\n"

    OUT.write_text(text, encoding="utf-8")
    print(f"Report -> {OUT}")


if __name__ == "__main__":
    main()
