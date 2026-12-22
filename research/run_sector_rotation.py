"""
The one 2007-2023 trial of the sector rotation arm (plan: research/trials/sector_rotation_plan.md).

Runs the rule chosen on the 1927-2005 design set, plus two report-only controls (equal-weight
sectors, buy-and-hold), on research and validation (never holdout).

Usage (from the repo root):
    python -m research.run_sector_rotation [--log]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from research import sector_design
from research.agent.rules import screen
from research.data.loader import load_panel
from research.data.splits import PERIODS
from research.engine.backtest import run_backtest
from research.strategies.buy_hold import BuyHold
from research.strategies.sector_rotation import SectorRotation, SectorRotationBuffer
from research.trials.log import _source_hash, log_trial, read_trials, trial_count
from shared.strategy import PriceView, Strategy
from shared.universe import SECTOR_ETFS, SURVIVORSHIP_NOTE

OUT = Path(__file__).resolve().parent / "trials" / "sector_rotation.md"

IDEA = ("Always-invested sector momentum: the 4 US sector ETFs with the best 12-1 month momentum at 25% each, "
        "monthly. Rule chosen on Ken French industry data 1927-2005, then run once on 2007-2023.")

NOTES = (
    f"- {SURVIVORSHIP_NOTE}",
    "- The planner (an LLM) knows general market history after 2023, so a later holdout result is weaker evidence.",
    "- **2007-2023 is not a clean test for this arm:** trials 4 and 9 used the same 12-1 signal on the same nine "
    "ETFs (validation +6.2% and +5.3% vs SPY +12.1%), and dropping their SHY slice and market filter was partly "
    "motivated by those results.",
    "- In 2007 the 12-1 rank needs a December 2005 close that the data lacks, so the rule holds the 9 sectors "
    "equally until a rank exists.",
    "- Pre-2006 data was used only to choose the rule; it is not part of the results below.",
    "- No gate 1 without the owner. No variants of this rule are tested on 2007-2023 afterwards.",
)


class EqualSectors(Strategy):
    """Control, report only: the sector ETFs at equal weight."""

    name = "equal_weight_sectors"
    rebalance = "monthly"

    def target_weights(self, data: PriceView) -> pd.Series:
        today = data.close[list(SECTOR_ETFS)].iloc[-1]
        return pd.Series(1.0 / len(SECTOR_ETFS), index=today.dropna().index)


def selected_rule() -> str | None:
    """From the latest logged design rows; without any, the design stage is run again."""
    rows = {}
    for t in read_trials():
        extra = t.get("extra") or {}
        if extra.get("kind") == "design" and extra.get("arm") == "sector_rotation":
            rows[t["strategy"].removeprefix("sector_design_")] = bool(extra.get("selected"))
    if rows:
        return next((rule for rule, chosen in rows.items() if chosen), None)
    return sector_design.select(sector_design.design()[2])


def calendar_years(equity: pd.Series) -> dict[int, float]:
    ends = equity.groupby(equity.index.year).last()
    base = ends.shift(1).fillna(equity.iloc[0])
    return {int(y): float(v) for y, v in (ends / base - 1).items()}


def _row(label: str, m: dict) -> str:
    return (f"| {label} | {m['cagr']:+.1%} | {m['max_drawdown']:.1%} | {m['sharpe_rf0']:.2f} | "
            f"{m['turnover_one_way_per_year']:.0%} |")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Run the sector rotation trial")
    ap.add_argument("--log", action="store_true", help="log the trial in research/trials/trials.jsonl")
    args = ap.parse_args(argv)

    rule = selected_rule()
    if rule is None:
        raise SystemExit("no design candidate qualified: the plan allows no 2007-2023 run")
    buffer = sector_design.RULES[rule]
    cls = SectorRotationBuffer if buffer else SectorRotation   # R2 has its own class for clean rebuilds

    panel = load_panel()
    makers = {
        cls.name: lambda: cls(),
        EqualSectors.name: EqualSectors,
        BuyHold.name: BuyHold,
    }
    runs = {name: {p: run_backtest(make(), panel, s, e) for p, (s, e) in PERIODS.items()}
            for name, make in makers.items()}
    results = {p: dict(runs[cls.name][p].metrics) for p in PERIODS}
    bench = {p: {"buy_hold_index": runs[BuyHold.name][p].metrics} for p in PERIODS}
    controls = {name: {p: runs[name][p].metrics for p in PERIODS} for name in (EqualSectors.name, BuyHold.name)}
    for p in PERIODS:
        results[p]["excess_cagr_vs_buy_hold"] = results[p]["cagr"] - bench[p]["buy_hold_index"]["cagr"]
    ok, reasons = screen(results, bench, holds_stocks=False)

    lines = [
        "# Sector rotation: the 2007-2023 trial",
        "",
        "Plan: [sector_rotation_plan.md](sector_rotation_plan.md) (fixed before results). "
        "Design stage: [sector_design.md](sector_design.md).",
        "",
        f"Rule run: **{rule}** ({'with' if buffer else 'without'} the holding buffer), chosen on 1927-2005.",
        "",
        "## Screen (research and validation, visible data only)",
        "",
        f"Result: **{'PASS' if ok else 'FAIL'}**" + ("" if ok else ": " + "; ".join(reasons)),
        "",
    ]
    for p, (s, e) in PERIODS.items():
        lines += [f"## {p.capitalize()} ({s.date()} to {e.date()})", "",
                  "| Strategy | CAGR | Worst fall | Sharpe | Turnover/yr |",
                  "|---|---:|---:|---:|---:|",
                  _row(cls.name, results[p]),
                  _row(f"*control: {EqualSectors.name}*", controls[EqualSectors.name][p]),
                  _row(f"*control: {BuyHold.name}*", controls[BuyHold.name][p]),
                  ""]
    lines += ["## Calendar-year returns", ""]
    for p in PERIODS:
        years = {name: calendar_years(runs[name][p].equity) for name in makers}
        lines += [f"### {p.capitalize()}", "",
                  "| Year | Rule | Equal sectors | SPY |",
                  "|---|---:|---:|---:|"]
        for y in sorted(years[cls.name]):
            lines.append(f"| {y} | " + " | ".join(f"{years[name][y]:+.1%}" for name in makers) + " |")
        lines.append("")
    lines += ["## Notes", "", *NOTES, ""]

    if args.log:
        logged = {(t["strategy"], t["code_version"]["strategy_source_sha256"]) for t in read_trials()}
        if (cls.name, _source_hash(cls)) in logged:
            tid = "already logged"
        else:
            tid = log_trial(cls(), IDEA, results,
                            notes="Pre-registered daily trial (research/trials/sector_rotation_plan.md).",
                            extra={"screen_reasons": reasons, "controls": controls, "design_selection": rule})
        lines += [f"Trial logged: {tid} (total trials so far: {trial_count()})", ""]

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report -> {OUT}")


if __name__ == "__main__":
    main()
