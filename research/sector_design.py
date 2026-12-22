"""
Design stage of the sector rotation arm (plan: research/trials/sector_rotation_plan.md).

Simulates the two candidates (R1: top 4 by 12-1 momentum; R2: the same with a top-6 buffer)
monthly on Ken French industry data grouped into the 9 sectors, 1927-07 .. 2005-12, and picks
one by the rule fixed in the plan. A design set only: nothing here enters `results`, the screen
or the gates.

Usage (from the repo root):
    python -m research.sector_design [--log]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import french
from research.strategies.sector_rotation import (KEEP_RANK, REPLAY_MONTHS, TOP_N, WEIGHT,
                                                 held_sectors, ranked_sectors)
from research.trials.log import _source_hash, log_trial_record, read_trials

OUT = Path(__file__).resolve().parent / "trials" / "sector_design.md"

RULES = {"R1": False, "R2": True}            # name -> buffer
PERIODS = {
    "whole": ("1927-07", "2005-12"),
    "first": ("1927-07", "1965-12"),
    "second": ("1966-01", "2005-12"),
}
COST_BP = 6.0                                # per side: 1 bp fee + 5 bp slippage, like the engine
STRESS_BP = 12.0
MAX_TURNOVER = 2.5                           # one-way per year

IDEAS = {
    "R1": "Design candidate: hold the 4 US sectors with the best 12-1 month momentum, 25% each, monthly.",
    "R2": "Design candidate: R1 with a buffer (keep a held sector while it ranks in the top 6).",
}


def simulate(rule: str, sector_ret: pd.DataFrame, cost_bp: float = COST_BP) -> pd.DataFrame:
    """Monthly net returns ("ret") and one-way turnover ("turnover") of rule "R1" or "R2"."""
    buffer = RULES[rule]
    started = sector_ret.notna().any(axis=1).to_numpy()
    ret = sector_ret.iloc[int(np.argmax(started)):] if started.any() else sector_ret.iloc[:0]
    # Row i, decided at its end: compounded return of rows i-11 .. i-1 (needs all 11).
    score = ((1 + ret).rolling(11, min_periods=11).apply(np.prod, raw=True) - 1).shift(1)
    rankings = [ranked_sectors(score.iloc[i]) for i in range(len(ret))]

    values = ret.fillna(0.0).to_numpy()
    columns = list(ret.columns)
    equal = np.full(len(columns), 1.0 / len(columns))
    drifted = np.zeros(len(columns))
    out = []
    for i in range(len(ret)):
        # Weights for month i are set at the end of month i-1.
        held = held_sectors(rankings[max(0, i - 1 - REPLAY_MONTHS):i], buffer)
        if held is None:
            target = equal
        else:
            target = np.array([WEIGHT if c in held else 0.0 for c in columns])
        traded = float(np.abs(target - drifted).sum())
        cost = traded * cost_bp / 1e4            # = 2 x one-way turnover x cost per side
        gross = float(target @ values[i])
        out.append(((1 - cost) * (1 + gross) - 1, 0.5 * traded))
        drifted = target * (1 + values[i]) / (1 + gross)
    return pd.DataFrame(out, index=ret.index, columns=["ret", "turnover"])


def metrics(monthly) -> dict:
    """CAGR, worst fall, Sharpe (rf = 0) and one-way turnover/yr of a simulate() frame or a return series."""
    if isinstance(monthly, pd.DataFrame):
        r, turnover = monthly["ret"], monthly["turnover"]
    else:
        r, turnover = monthly, None
    n = len(r)
    years = n / 12
    equity = np.concatenate([[1.0], np.cumprod(1 + r.to_numpy(dtype=float))])
    std = r.std()
    return {
        "months": n,
        "cagr": float(equity[-1] ** (1 / years) - 1),
        "max_drawdown": float((equity / np.maximum.accumulate(equity) - 1).min()),
        "sharpe_rf0": float(r.mean() / std * np.sqrt(12)) if std > 0 else float("nan"),
        "turnover_one_way_per_year": float(turnover.sum() / years) if turnover is not None else 0.0,
    }


def _slice(obj, period: str):
    s, e = PERIODS[period]
    return obj[(obj.index >= pd.Period(s, "M")) & (obj.index <= pd.Period(e, "M"))]


def evaluate(sector_ret: pd.DataFrame, market: pd.Series) -> dict:
    """{"market": {period: m}, "R1": {"base": {period: m}, "double": {period: m}}, "R2": ...}"""
    res = {"market": {p: metrics(_slice(market, p)) for p in PERIODS}}
    for rule in RULES:
        res[rule] = {}
        for label, bp in (("base", COST_BP), ("double", STRESS_BP)):
            sim = simulate(rule, sector_ret, bp)
            res[rule][label] = {p: metrics(_slice(sim, p)) for p in PERIODS}
    return res


def fail_reasons(results: dict, rule: str) -> list[str]:
    """Why a candidate doesn't qualify (empty = it does)."""
    m, mkt = results[rule]["base"], results["market"]
    reasons = [f"{p}: CAGR {m[p]['cagr']:.2%} not above the market {mkt[p]['cagr']:.2%}"
               for p in PERIODS if not m[p]["cagr"] > mkt[p]["cagr"]]
    if m["whole"]["max_drawdown"] < mkt["whole"]["max_drawdown"]:
        reasons.append(f"worst fall {m['whole']['max_drawdown']:.1%} deeper than the market's "
                       f"{mkt['whole']['max_drawdown']:.1%}")
    if m["whole"]["turnover_one_way_per_year"] > MAX_TURNOVER:
        reasons.append(f"turnover {m['whole']['turnover_one_way_per_year']:.0%}/yr above {MAX_TURNOVER:.0%}")
    double = results[rule]["double"]["whole"]["cagr"]
    if not double > mkt["whole"]["cagr"]:
        reasons.append(f"double cost: CAGR {double:.2%} not above the market {mkt['whole']['cagr']:.2%}")
    return reasons


def select(results: dict) -> str | None:
    """The qualifier with the higher whole-period Sharpe (tie -> R2); None if none qualifies."""
    ok = [r for r in ("R2", "R1") if not fail_reasons(results, r)]     # max() keeps the first on a tie
    if not ok:
        return None
    return max(ok, key=lambda r: results[r]["base"]["whole"]["sharpe_rf0"])


def design() -> tuple[dict, dict, dict]:
    """Download if needed, check the sector mapping, simulate. Returns (check, timing, results)."""
    french.download()
    check = french.check_sectors()
    if not check["ok"]:
        raise SystemExit(f"sector check failed (corr {check['corr']:.4f}, mean gap {check['mean_gap']:+.2%}/yr); "
                         f"the plan stops the arm here")
    return check, french.timing_test(), evaluate(french.sector_returns(), french.market_returns())


def to_markdown(check: dict, timing: dict, results: dict) -> str:
    selected = select(results)
    lines = [
        "# Sector rotation: design stage (Ken French data, 1927-2005)",
        "",
        "Plan: [sector_rotation_plan.md](sector_rotation_plan.md) (fixed before results).",
        "",
        "**This is a design set**: it chooses a candidate and does not judge it. Nothing here enters "
        "`results`, the screen or the gates.",
        "",
        "Survivorship: the Ken French industry data includes delisted firms, so it has no survivorship bias "
        "of its own. It is industry portfolios grouped into sectors, not the sector ETFs.",
        "",
        "## Data checks",
        "",
        f"- Cap-weighted 9-sector mix vs FF market, 1927-01 to 2005-12: correlation {check['corr']:.4f} "
        f"(min {french.MIN_CORR}), annualised mean gap {check['mean_gap']:+.2%} "
        f"(limit {french.MAX_MEAN_GAP:.1%}): {'PASS' if check['ok'] else 'FAIL'}",
        f"- Timing test (information only): log change of total cap vs previous month's market return "
        f"{timing['corr_prev_month']:.3f}, vs the same month's {timing['corr_same_month']:.3f}",
        "",
    ]
    for p, (s, e) in PERIODS.items():
        lines += [f"## {p.capitalize()} ({s} to {e})", "",
                  "| Candidate | CAGR | Worst fall | Sharpe | Turnover/yr | CAGR at double cost |",
                  "|---|---:|---:|---:|---:|---:|"]
        m = results["market"][p]
        lines.append(f"| *market* | {m['cagr']:+.2%} | {m['max_drawdown']:.1%} | {m['sharpe_rf0']:.2f} | | |")
        for rule in RULES:
            m, d = results[rule]["base"][p], results[rule]["double"][p]
            lines.append(f"| {rule} | {m['cagr']:+.2%} | {m['max_drawdown']:.1%} | {m['sharpe_rf0']:.2f} | "
                         f"{m['turnover_one_way_per_year']:.0%} | {d['cagr']:+.2%} |")
        lines.append("")
    lines += [f"Costs: {COST_BP:.0f} bp on every buy and sell; double cost = {STRESS_BP:.0f} bp a side.",
              "", "## Selection (rule fixed before results)", ""]
    for rule in RULES:
        reasons = fail_reasons(results, rule)
        lines.append(f"- {rule}: " + ("qualifies" if not reasons else "does not qualify: " + "; ".join(reasons)))
    lines += ["", f"**Selected: {selected}**" if selected else
              "**None qualifies: the arm stops, no 2007-2023 run.**"]
    return "\n".join(lines) + "\n"


def log_candidates(check: dict, timing: dict, results: dict) -> list[str]:
    """One trial row per candidate with empty `results`; rows already logged are skipped."""
    selected = select(results)
    sha = _source_hash(simulate)
    logged = {(t["strategy"], t["code_version"]["strategy_source_sha256"]) for t in read_trials()}
    out = []
    for rule, buffer in RULES.items():
        name = f"sector_design_{rule}"
        if (name, sha) in logged:
            out.append(f"{rule}: already logged")
            continue
        params = {"rule": rule, "lookback_months": 12, "skip_months": 1, "top_n": TOP_N,
                  "keep_rank": KEEP_RANK if buffer else None,
                  "replay_months": REPLAY_MONTHS if buffer else None, "cost_bp": COST_BP}
        tid = log_trial_record(
            name=name, class_path="research.sector_design." + rule, idea=IDEAS[rule], params=params,
            source_sha=sha, results={}, author="human",
            notes="Design-set candidate (Ken French 1927-2005); plan research/trials/sector_rotation_plan.md.",
            extra={"kind": "design", "arm": "sector_rotation", "selected": rule == selected,
                   "design": {**results[rule], "market": results["market"], "check": check, "timing": timing}})
        out.append(f"{rule}: trial {tid}")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Sector rotation design stage")
    ap.add_argument("--log", action="store_true", help="log both candidates in research/trials/trials.jsonl")
    args = ap.parse_args(argv)
    check, timing, results = design()
    report = to_markdown(check, timing, results)
    if args.log:
        report += "\nTrials: " + ", ".join(log_candidates(check, timing, results)) + "\n"
    OUT.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
