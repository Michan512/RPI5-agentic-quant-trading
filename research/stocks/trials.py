"""
Trials A (XGBoost) and B (fixed score) of research/stocks/PLAN.md, their benchmarks, variants, the pass
rule, the report and the trial-log rows. Run through research/run_stocks.py.
"""

from __future__ import annotations

import hashlib
import inspect
import sys

import numpy as np
import pandas as pd

from research.data import splits
from research.stocks import features as F
from research.stocks import panel as P
from research.stocks import portfolio as PF
from research.trials.log import log_trial_record, read_trials

FIRST_FORMATION = {"B": "2017-01", "A": "2018-01"}
LAST_FORMATION = "2023-11"
MODEL = dict(max_depth=3, n_estimators=200, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
             min_child_weight=50, random_state=0, tree_method="hist")
STRESS = -1.0
MIN_CAGR = 0.05
MAX_TURNOVER = 3.0
BOOT_BLOCK, BOOT_DRAWS, BOOT_SEED = 6, 5000, 0
NAMES = {"A": "stocks_trial_a", "B": "stocks_trial_b"}
IDEAS = {"A": "Monthly top-25 US stocks by a walk-forward XGBoost rank model, survivorship-free universe.",
         "B": "Monthly top-25 US stocks by momentum, closeness to the 252-day high and low volatility."}
WINDOWS = ("research", "validation")


# ---------------------------------------------------------------- formation, scores, targets

def formation_dates(calendar: pd.DatetimeIndex, first: str, last: str = LAST_FORMATION) -> list:
    return [t for t in F.month_ends(calendar) if pd.Period(first, "M") <= t.to_period("M") <= pd.Period(last, "M")]


def next_month_ends(calendar: pd.DatetimeIndex) -> dict:
    ends = F.month_ends(calendar)
    return dict(zip(ends[:-1], ends[1:]))


def build_snapshots(panel: P.Panel) -> dict:
    """The universe and its features at every formation date from trial B's first (A's training uses them)."""
    return {t: F.snapshot(panel, t) for t in formation_dates(panel.calendar, FIRST_FORMATION["B"])}


def b_scores(snaps: dict, dates: list) -> dict:
    return {t: F.score_b(snaps[t]) for t in dates}


def training_set(snaps: dict, label_by_date: dict, next_of: dict, t) -> tuple[np.ndarray, np.ndarray, list]:
    """Rows of every earlier formation date whose label had ended by the close of t."""
    dates = [u for u in sorted(snaps) if u in next_of and next_of[u] <= t and len(snaps[u])]
    if not dates:
        raise ValueError(f"no training labels by {t.date()}")
    X = np.vstack([snaps[u][F.RANKS].to_numpy(float) for u in dates])
    y = np.concatenate([label_by_date[u].reindex(snaps[u].index).rank(pct=True).to_numpy() for u in dates])
    return X, y, dates


def month_labels(panel: P.Panel, snaps: dict, unknown: float = F.UNKNOWN) -> dict:
    next_of = next_month_ends(panel.calendar)
    return {t: F.labels(panel, t, next_of[t], list(f.index), unknown) for t, f in snaps.items() if t in next_of}


def model_scores(panel: P.Panel, snaps: dict, dates: list, unknown: float = F.UNKNOWN) -> dict:
    """Trial A: retrain at every formation date on the labels that had ended, predict that date's universe."""
    import xgboost

    next_of = next_month_ends(panel.calendar)
    y_by_date = month_labels(panel, snaps, unknown)
    out = {}
    for t in dates:
        X, y, _ = training_set(snaps, y_by_date, next_of, t)
        model = xgboost.XGBRegressor(**MODEL)
        model.fit(X, y)
        f = snaps[t]
        out[t] = pd.Series(model.predict(f[F.RANKS].to_numpy(float)).astype(float), index=f.index)
    return out


def exec_day(panel: P.Panel, t) -> pd.Timestamp:
    return panel.calendar[panel.day(t) + 1]


def selection_targets(panel: P.Panel, snaps: dict, scores: dict, band: int) -> dict:
    held, out = set(), {}
    for t in sorted(scores):
        names = PF.select(scores[t], held, band=band, dv63=snaps[t]["dv63"])
        out[exec_day(panel, t)] = {n: 1.0 / PF.N_NAMES for n in names}
        held = set(names)
    return out


def ew_targets(panel: P.Panel, snaps: dict, dates: list) -> dict:
    return {exec_day(panel, t): {n: 1.0 / len(snaps[t]) for n in snaps[t].index} for t in dates}


def spy_targets(panel: P.Panel, dates: list) -> dict:
    return {exec_day(panel, t): {panel.spy: 1.0} for t in dates}


# ---------------------------------------------------------------- metrics and the pass rule

def window_bounds(calendar: pd.DatetimeIndex, first_formation) -> dict:
    """(base close, last day) per window; a window's equity is rebased on the last close before it."""
    before = calendar[calendar < splits.VALIDATION_START][-1]
    return {"research": (first_formation, before),
            "validation": (before, calendar[calendar <= splits.VALIDATION_END][-1])}


def window_metrics(result: PF.Result, base, end) -> dict:
    eq = result.equity.loc[base:end]
    days = eq.index[1:]
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    total = eq.iloc[-1] / eq.iloc[0] - 1
    daily = eq.pct_change().dropna()
    vol = daily.std() * np.sqrt(252)
    opened = result.equity_open.loc[days]
    ratio = (result.traded.loc[days] / opened.where(opened > 0)).fillna(0.0)
    return {
        "start": str(days[0].date()), "end": str(eq.index[-1].date()), "base_date": str(eq.index[0].date()),
        "years": round(years, 2),
        "cagr": float((1 + total) ** (1 / years) - 1),
        "total_return": float(total),
        "ann_vol": float(vol),
        "sharpe_rf0": float(daily.mean() * 252 / vol) if vol > 0 else float("nan"),
        "max_drawdown": float((eq / eq.cummax() - 1).min()),
        "turnover_one_way_per_year": float(ratio.sum() / 2 / years),
        "cost_drag_per_year": float(result.costs.loc[days].sum() / eq.mean() / years),
    }


def conditions(trial: dict, double: dict, spy: dict, ew: dict) -> dict:
    """The pass conditions of one window. `double` is the doubled-cost run; SPY is at base cost."""
    return {
        "cagr_above_spy": trial["cagr"] > spy["cagr"],
        "cagr_above_equal_weight": trial["cagr"] > ew["cagr"],
        "cagr_above_5pct": trial["cagr"] > MIN_CAGR,
        "worst_fall_no_deeper_than_spy": trial["max_drawdown"] >= spy["max_drawdown"],
        "turnover_within_300pct": trial["turnover_one_way_per_year"] <= MAX_TURNOVER,
        "double_cost_cagr_above_spy": double["cagr"] > spy["cagr"],
    }


def bootstrap_excess(trial: pd.Series, spy: pd.Series) -> dict:
    """Annualised mean monthly excess over SPY with a circular block bootstrap 90% interval."""
    monthly = lambda eq: eq.groupby(eq.index.to_period("M")).last().pct_change().dropna()
    x = (monthly(trial) - monthly(spy)).to_numpy()
    n = len(x)
    rng = np.random.default_rng(BOOT_SEED)
    starts = rng.integers(0, n, size=(BOOT_DRAWS, -(-n // BOOT_BLOCK)))
    idx = ((starts[:, :, None] + np.arange(BOOT_BLOCK)) % n).reshape(BOOT_DRAWS, -1)[:, :n]
    low, high = np.percentile(x[idx].mean(axis=1) * 12, [5, 95])
    return {"mean_per_year": float(x.mean() * 12), "low": float(low), "high": float(high), "months": n}


def information_coefficient(scores: dict, label_by_date: dict) -> dict:
    """Mean monthly Spearman correlation (Pearson of ranks) of score and label, with its t-statistic."""
    ic = []
    for t, s in scores.items():
        y = label_by_date[t].reindex(s.index)
        c = s.rank().corr(y.rank())
        if np.isfinite(c):
            ic.append(float(c))
    x = np.array(ic)
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    return {"mean": float(x.mean()) if len(x) else float("nan"),
            "t": float(x.mean() / sd * np.sqrt(len(x))) if sd > 0 else float("nan"), "months": len(x)}


def calendar_years(equity: pd.Series) -> dict:
    last = equity.groupby(equity.index.year).last()
    prev = last.shift(1)
    prev.iloc[0] = equity.iloc[0]
    return {str(y): float(v) for y, v in (last / prev - 1).items()}


def evaluate(panel: P.Panel, snaps: dict, trial: str, band: int) -> dict:
    """One trial with its benchmarks and variants."""
    dates = formation_dates(panel.calendar, FIRST_FORMATION[trial])
    bounds = window_bounds(panel.calendar, dates[0])
    scores = b_scores(snaps, dates) if trial == "B" else model_scores(panel, snaps, dates)
    targets = selection_targets(panel, snaps, scores, band)
    stressed = targets if trial == "B" else selection_targets(
        panel, snaps, model_scores(panel, snaps, dates, STRESS), band)
    ew = ew_targets(panel, snaps, dates)
    double = 2 * PF.COST_BPS
    runs = {
        "base": PF.backtest(panel, targets),
        "double_cost": PF.backtest(panel, targets, cost_bps=double),
        "stress": PF.backtest(panel, stressed, unknown=STRESS),
        "stress_double_cost": PF.backtest(panel, stressed, cost_bps=double, unknown=STRESS),
        "spy": PF.backtest(panel, spy_targets(panel, dates)),
        "ew": PF.backtest(panel, ew),
        "ew_stress": PF.backtest(panel, ew, unknown=STRESS),
    }
    m = {k: {w: window_metrics(r, *bounds[w]) for w in WINDOWS} for k, r in runs.items()}
    checks = {w: {"base": conditions(m["base"][w], m["double_cost"][w], m["spy"][w], m["ew"][w]),
                  "stress": conditions(m["stress"][w], m["stress_double_cost"][w], m["spy"][w], m["ew_stress"][w])}
              for w in WINDOWS}
    window_pass = {w: all(all(c.values()) for c in checks[w].values()) for w in WINDOWS}
    return {
        "results": m["base"],
        "benchmarks": {"spy": m["spy"], "equal_weight": m["ew"], "equal_weight_stress": m["ew_stress"]},
        "variants": {k: m[k] for k in ("double_cost", "stress", "stress_double_cost")},
        "windows": {w: [str(a.date()), str(b.date())] for w, (a, b) in bounds.items()},
        "conditions": checks,
        "pass": {**window_pass, "overall": all(window_pass.values())},
        "bootstrap": bootstrap_excess(runs["base"].equity, runs["spy"].equity),
        "ic": information_coefficient(scores, month_labels(panel, snaps)),
        "years": {k: calendar_years(runs[r].equity) for k, r in (("trial", "base"), ("spy", "spy"), ("ew", "ew"))},
    }


def design_keeps_b() -> bool:
    """The logged design check of trial B; stops if it was never run."""
    rows = [t for t in read_trials() if t["strategy"] == "stocks_design_b"]
    if not rows:
        raise SystemExit("the design row stocks_design_b is missing: run python -m research.stocks.design_b --log")
    return bool(rows[-1]["extra"]["design"]["keep_trial_b"])


def run(panel: P.Panel, band: int, keep_b: bool) -> dict:
    snaps = build_snapshots(panel)
    out = {t: evaluate(panel, snaps, t, band) for t in (("B", "A") if keep_b else ("A",))}
    return out


# ---------------------------------------------------------------- report and log

def minus30_count(panel: P.Panel) -> int:
    return sum(1 for j, k in enumerate(panel.exit_kind) if k == "minus30" and panel.exit_idx[j] < len(panel.calendar))


def report(res: dict, band: int, source: str, keep_b: bool, n_minus30: int) -> str:
    data = ("total-return bars (splits and dividends)" if source == "all"
            else "PRICE-ONLY split-adjusted stock bars against SPY total return (the fallback case)")
    stress = f"Endings with an unknown outcome (-30% base): {n_minus30}."
    if not n_minus30:
        stress += " The -100% stress is therefore vacuous."
    L = ["# Stock selection, 2017-2023 (research/stocks/PLAN.md)", "",
         f"Data: {data}. Hold band: top {band}. {stress}",
         "Turnover is one-way (traded value / equity at the open / 2, per year); the first buy from cash is "
         "counted only in the window where it happens (research).", ""]
    if not keep_b:
        L += ["Trial B was dropped by its design check and was not run.", ""]
    for name, r in res.items():
        L += [f"## Trial {name}: {'PASS' if r['pass']['overall'] else 'FAIL'}", "",
              "| Window | Run | CAGR | Worst fall | Sharpe | Turnover | Cost/yr |", "|---|---|---:|---:|---:|---:|---:|"]
        rows = [("trial", r["results"]), ("trial, double cost", r["variants"]["double_cost"]),
                ("trial, unknown -100%", r["variants"]["stress"]),
                ("trial, -100% and double cost", r["variants"]["stress_double_cost"]),
                ("SPY", r["benchmarks"]["spy"]), ("equal weight", r["benchmarks"]["equal_weight"]),
                ("equal weight, -100%", r["benchmarks"]["equal_weight_stress"])]
        for w in WINDOWS:
            for label, m in rows:
                x = m[w]
                L.append(f"| {w} {x['start']}..{x['end']} | {label} | {x['cagr']:+.2%} | {x['max_drawdown']:.1%} | "
                         f"{x['sharpe_rf0']:.2f} | {x['turnover_one_way_per_year']:.0%} | "
                         f"{x['cost_drag_per_year']:.2%} |")
        L.append("")
        for w in WINDOWS:
            for case, c in r["conditions"][w].items():
                failed = [k for k, ok in c.items() if not ok]
                L.append(f"- {w}, {case}: {'pass' if not failed else 'FAIL (' + ', '.join(failed) + ')'}")
        b, ic = r["bootstrap"], r["ic"]
        L += ["", f"Excess over SPY (monthly, annualised): {b['mean_per_year']:+.2%}, 90% block-bootstrap interval "
                  f"{b['low']:+.2%} to {b['high']:+.2%} ({b['months']} months).",
              f"Rank correlation of score and next month's return (IC): {ic['mean']:+.3f}, t = {ic['t']:.2f} "
              f"({ic['months']} months).", "",
              "| Year | Trial | SPY | Equal weight |", "|---|---:|---:|---:|"]
        L += [f"| {y} | {v:+.1%} | {r['years']['spy'][y]:+.1%} | {r['years']['ew'][y]:+.1%} |"
              for y, v in r["years"]["trial"].items()]
        L.append("")
    L += ["## Caveats", "",
          "- Short windows: a real edge would often fail and a pass could be luck.",
          "- The planner knows market history after 2016.",
          "- Survivorship-free universe, but the endings and security types are hand-labelled.",
          "- BRK.B and NVR are missing (fetch filters).",
          "- Cash earns 0.",
          "- A pass means only: worth forward paper testing or buying longer data."]
    return "\n".join(L) + "\n"


def source_sha() -> str:
    mods = (P, F, PF, sys.modules[__name__])
    return hashlib.sha256("".join(inspect.getsource(m) for m in mods).encode()).hexdigest()


def log(res: dict, band: int, source: str) -> list:
    sha = source_sha()
    out = []
    for name, r in res.items():
        dup = any(t["strategy"] == NAMES[name] and t["code_version"]["strategy_source_sha256"] == sha
                  and t.get("extra", {}).get("data_source") == source for t in read_trials())
        if dup:
            out.append("already logged")
            continue
        out.append(log_trial_record(
            name=NAMES[name], class_path="research.stocks.trials", idea=IDEAS[name],
            params={"band": band, "names": PF.N_NAMES, **(MODEL if name == "A" else {})}, source_sha=sha,
            results=r["results"],
            extra={"kind": "stocks_xs", "windows": r["windows"], "benchmarks": r["benchmarks"],
                   "variants": r["variants"], "pass": r["pass"], "band": band, "ic": r["ic"],
                   "bootstrap": r["bootstrap"], "data_source": source}))
    return out
