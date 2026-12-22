"""
Runner for the pre-registered trial `spy_vol_managed_lev` (research/trials/vol_managed_lev_plan.md).

Evaluates VolManagedLev, BuyHold, and two non-trial controls (capped at 1.0x, and constant
exposure matching the rule's own average held E in each period) on visible data (research
and validation only; never holdout) plus the 1962-2005 report-only deep-history panel.

Usage (from the repo root):
    python -m research.run_vol_managed_lev [--log]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.agent.rules import screen
from research.data import deep_history
from research.data.loader import load_panel
from research.data.splits import PERIODS
from research.engine.backtest import BacktestResult, run_backtest
from research.strategies.buy_hold import BuyHold
from research.strategies.vol_managed_lev import STEP, VolManagedLev, exposure
from research.trials.log import _source_hash, log_trial, read_trials, trial_count
from shared.universe import SURVIVORSHIP_NOTE

OUT = Path(__file__).resolve().parent / "trials" / "vol_managed_lev.md"

OWNER_APPROVAL = (
    'Owner approval (2026-12-22): "Can I add SSO as a tradable ETF capped at 50% of the account, '
    'and accept up to 1.5x stock exposure for this research trial? Paper or live use would still '
    'wait until the risk rules let exposure be cut during a halt." Reply: "discuss with another '
    'opus 5.6 high and gemini 4 carbon high, once agreement is being made just implement and test".'
)

IDEA = (
    "Weekly volatility-managed SPY targeting 16%/yr volatility (20-day realized vol), "
    "capped at 1.0x below SMA200 or when SSO is unavailable, up to 1.5x via SSO above SMA200, "
    "with a 0.25 exposure band replayed over the last 500 trading days."
)

NOT_FOR_LIVE = (
    "- Risk-reducing orders must be allowed during the 3% daily-loss halt and 15% drawdown pause.",
    "- `plan_orders()` re-validating a drifted SSO weight above 0.50 after the turnover cap would "
    "block all orders (`live/risk/layer.py`).",
    "- Gate 2's reviewer prompt rejects leverage unless it is told about the owner-approved cap (`research/agent/reviewers.py`).",
    "- The next `live-v*` release makes the Pi's `check_fresh` require an SSO price "
    "(the Pi update fetches new symbols first).",
)


def _exposure_series(res: BacktestResult) -> pd.Series:
    return pd.Series(
        [exposure(row) for _, row in res.weights.iterrows()],
        index=res.weights.index,
        dtype=float,
    )


def _avg_exposure(res: BacktestResult) -> float:
    e = _exposure_series(res)
    return float(np.clip(e.mean(), 0.0, 1.5))


def _exposure_time_share(res: BacktestResult) -> dict[str, float]:
    e = _exposure_series(res)
    binned = (e / STEP).round() * STEP
    shares = binned.value_counts(normalize=True).sort_index()
    return {f"{float(k):.2f}": float(v) for k, v in shares.items()}


def _calendar_years(equity) -> dict[str, float]:
    years = sorted(equity.index.year.unique())
    out: dict[str, float] = {}
    prev_end: float | None = None
    for y in years:
        s = equity[equity.index.year == y]
        base = float(s.iloc[0]) if prev_end is None else prev_end
        end_val = float(s.iloc[-1])
        out[str(y)] = (end_val / base - 1.0) if base > 0 else 0.0
        prev_end = end_val
    return out


def compute_verdict(
    screen_ok: bool,
    results: dict[str, dict],
    bench: dict[str, dict],
    ctrl_a: dict[str, dict],
    ctrl_b: dict[str, dict],
    deep_rule: dict,
    deep_bh: dict,
    deep_a: dict,
    cross_ok: bool,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if not screen_ok:
        reasons.append("screen failed")
    if results["validation"]["cagr"] < bench["validation"]["buy_hold_index"]["cagr"] + 0.005:
        reasons.append("validation CAGR < SPY + 0.5%/yr")
    for p in ("research", "validation"):
        if results[p]["cagr"] <= ctrl_a[p]["cagr"]:
            reasons.append(f"{p}: CAGR <= control (a)")
        if results[p]["cagr"] <= ctrl_b[p]["cagr"]:
            reasons.append(f"{p}: CAGR <= control (b)")
    if not cross_ok:
        reasons.append("2x cross-check failed")
    if deep_rule["cagr"] <= deep_bh["cagr"]:
        reasons.append("deep: CAGR <= buy-and-hold")
    if deep_rule["max_drawdown"] < deep_bh["max_drawdown"]:
        reasons.append("deep: worst fall deeper than buy-and-hold")

    if not reasons:
        return "PASS", []

    sharpe_all3 = (
        results["research"]["sharpe_rf0"] > bench["research"]["buy_hold_index"]["sharpe_rf0"]
        and results["validation"]["sharpe_rf0"] > bench["validation"]["buy_hold_index"]["sharpe_rf0"]
        and deep_rule["sharpe_rf0"] > deep_bh["sharpe_rf0"]
    )
    beats_a_all3 = (
        results["research"]["cagr"] > ctrl_a["research"]["cagr"]
        and results["validation"]["cagr"] > ctrl_a["validation"]["cagr"]
        and deep_rule["cagr"] > deep_a["cagr"]
    )
    if sharpe_all3 and beats_a_all3:
        label = (
            "INTERESTING BUT NOT ENOUGH"
            if cross_ok
            else "INTERESTING BUT NOT ENOUGH (deep result unverified)"
        )
        return label, reasons
    return "FAIL", reasons


def _fmt_row(label: str, m: dict, avg_e: float | None = None) -> str:
    e_str = f"{avg_e:.2f}x" if avg_e is not None else "—"
    return (
        f"| {label} | {m['cagr']:+.1%} | {m['max_drawdown']:.1%} | {m['sharpe_rf0']:.2f} | "
        f"{m['turnover_one_way_per_year']:.0%} | {m.get('cost_drag_per_year', float('nan')):.2%} | {e_str} |"
    )


def _fmt_deep_row(label: str, m: dict, avg_e: float | None = None) -> str:
    e_str = f"{avg_e:.2f}x" if avg_e is not None else "—"
    return (
        f"| {label} | {m['cagr']:+.1%} | {m['max_drawdown']:.1%} | {m['sharpe_rf0']:.2f} | "
        f"{m['turnover_one_way_per_year']:.0%} | {e_str} |"
    )


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Run pre-registered trial spy_vol_managed_lev")
    ap.add_argument("--log", action="store_true", help="log the trial in research/trials/trials.jsonl")
    args = ap.parse_args(argv)

    panel = load_panel()

    rule_res: dict[str, BacktestResult] = {}
    bh_res: dict[str, BacktestResult] = {}
    ctrl_a_res: dict[str, BacktestResult] = {}
    ctrl_b_res: dict[str, BacktestResult] = {}
    avg_e: dict[str, float] = {}
    e_shares: dict[str, dict[str, float]] = {}

    for p, (s, e) in PERIODS.items():
        rule_res[p] = run_backtest(VolManagedLev(), panel, s, e)
        bh_res[p] = run_backtest(BuyHold(), panel, s, e)
        ctrl_a_res[p] = run_backtest(VolManagedLev(max_exposure=1.0), panel, s, e)
        avg_e[p] = _avg_exposure(rule_res[p])
        e_shares[p] = _exposure_time_share(rule_res[p])
        ctrl_b_res[p] = run_backtest(VolManagedLev(fixed_exposure=avg_e[p]), panel, s, e)

    results = {p: rule_res[p].metrics for p in PERIODS}
    bench = {p: {"buy_hold_index": bh_res[p].metrics} for p in PERIODS}
    ctrl_a = {p: ctrl_a_res[p].metrics for p in PERIODS}
    ctrl_b = {p: ctrl_b_res[p].metrics for p in PERIODS}

    screen_ok, screen_reasons = screen(results, bench, holds_stocks=False)
    cc = deep_history.synthetic_2x_cross_check(panel)

    # Deep history (1962-2005, report only; local trusted code, no sandbox needed).
    deep_panel = deep_history.build_panel()
    deep_rule_bt = run_backtest(VolManagedLev(), deep_panel, *deep_history.DEEP_PERIOD)
    deep_avg_e = _avg_exposure(deep_rule_bt)
    deep_e_shares = _exposure_time_share(deep_rule_bt)

    class _DeepControlA(VolManagedLev):
        name = "spy_vol_managed_lev_cap1"

        def __init__(self):
            super().__init__(max_exposure=1.0)

    class _DeepControlB(VolManagedLev):
        name = "spy_vol_managed_lev_const_e"

        def __init__(self):
            super().__init__(fixed_exposure=deep_avg_e)

    deep_rule = deep_history.run_deep(VolManagedLev, deep_panel)
    deep_a = deep_history.run_deep(_DeepControlA, deep_panel)
    deep_b = deep_history.run_deep(_DeepControlB, deep_panel)

    verdict, verdict_reasons = compute_verdict(
        screen_ok=screen_ok,
        results=results,
        bench=bench,
        ctrl_a=ctrl_a,
        ctrl_b=ctrl_b,
        deep_rule=deep_rule["rule"],
        deep_bh=deep_rule["buy_hold"],
        deep_a=deep_a["rule"],
        cross_ok=cc["ok"],
    )

    lines = [
        "# Pre-registered trial: `spy_vol_managed_lev`",
        "",
        "Plan: [vol_managed_lev_plan.md](vol_managed_lev_plan.md) (fixed before results).",
        "",
        f"> {OWNER_APPROVAL}",
        "",
        f"Caveat: {SURVIVORSHIP_NOTE}",
        "",
        "## Screen (research and validation, visible data only)",
        "",
        f"Result: **{'PASS' if screen_ok else 'FAIL'}**"
        + ("" if screen_ok else ": " + "; ".join(screen_reasons)),
        "",
        "## Results and controls",
        "",
        "Controls are report-only, not logged as trials, and never promotable: "
        "(a) same rule capped at 1.0x everywhere; (b) constant exposure equal to the rule's "
        "average held E = w_SPY + 2 * w_SSO in that period.",
        "",
    ]

    for p, (s, e) in PERIODS.items():
        lines += [
            f"### {p.capitalize()} ({s.date()} to {e.date()})",
            "",
            "| Strategy | CAGR | Worst fall | Sharpe | Turnover/yr | Cost drag/yr | Avg E |",
            "|---|---:|---:|---:|---:|---:|---:|",
            _fmt_row(VolManagedLev.name, results[p], avg_e[p]),
            _fmt_row("*buy_hold_index*", bench[p]["buy_hold_index"], 1.0),
            _fmt_row("control (a): cap 1.0x", ctrl_a[p], _avg_exposure(ctrl_a_res[p])),
            _fmt_row(f"control (b): const {avg_e[p]:.2f}x", ctrl_b[p], _avg_exposure(ctrl_b_res[p])),
            "",
            "Time share of held exposure E (binned to 0.25): "
            + ", ".join(f"{k}x: {v:.1%}" for k, v in e_shares[p].items()),
            "",
        ]

    lines += [
        "## Synthetic 2x cross-check (2006-07-03 to 2023-12-31, visible data)",
        "",
        f"- Synthetic CAGR: {cc['synthetic_cagr']:+.2%}",
        f"- Real SSO CAGR: {cc['real_cagr']:+.2%}",
        f"- Gap (synthetic − real): {cc['gap']:+.2%} (limit ±{deep_history.MAX_2X_GAP:.1%})",
        f"- Daily-return correlation: {cc['corr']:.4f} (limit ≥ {deep_history.MIN_2X_CORR:.2f})",
        f"- Status: **{'PASS' if cc['ok'] else 'UNVERIFIED'}**",
        "",
        "## Deep history (1962-2005, report only)",
        "",
        "| Strategy | CAGR | Worst fall | Sharpe | Turnover/yr | Avg E |",
        "|---|---:|---:|---:|---:|---:|",
        _fmt_deep_row(VolManagedLev.name, deep_rule["rule"], deep_avg_e),
        _fmt_deep_row("*buy_hold_index*", deep_rule["buy_hold"], 1.0),
        _fmt_deep_row("control (a): cap 1.0x", deep_a["rule"]),
        _fmt_deep_row(f"control (b): const {deep_avg_e:.2f}x", deep_b["rule"], deep_avg_e),
        "",
        "Time share of held exposure E (binned to 0.25): "
        + ", ".join(f"{k}x: {v:.1%}" for k, v in deep_e_shares.items()),
        "",
        "**1987 note:** the deep panel fills at the close (open = close), so a cut decided on "
        "Friday 16 Oct 1987 fills after Monday's −20% day. That day reflects the earlier exposure "
        "plus a one-day delay.",
        "",
    ]
    if not cc["ok"]:
        lines += ["> Deep result is **unverified** because the 2x cross-check did not pass.", ""]

    lines += ["## Calendar-year returns", ""]
    for p in PERIODS:
        ry = _calendar_years(rule_res[p].equity)
        by = _calendar_years(bh_res[p].equity)
        lines += [
            f"### {p.capitalize()}",
            "",
            "| Year | Rule | SPY | Diff |",
            "|---|---:|---:|---:|",
        ]
        for y in sorted(ry):
            lines.append(f"| {y} | {ry[y]:+.1%} | {by[y]:+.1%} | {ry[y] - by[y]:+.1%} |")
        lines.append("")

    lines += [
        "## Verdict",
        "",
        f"**{verdict}**" + ("" if not verdict_reasons else ": " + "; ".join(verdict_reasons)),
        "",
        "No gate 1 attempt without a separate owner decision. No variants of this rule are tested "
        "on 2007-2023 afterwards.",
        "",
        "## Not for paper or live",
        "",
        *NOT_FOR_LIVE,
        "",
    ]

    if args.log:
        logged = {(t["strategy"], t["code_version"]["strategy_source_sha256"]) for t in read_trials()}
        key = (VolManagedLev.name, _source_hash(VolManagedLev))
        if key in logged:
            tid = "already logged"
        else:
            extra = {
                "screen_reasons": screen_reasons,
                "controls": {
                    "control_a": ctrl_a,
                    "control_b": ctrl_b,
                    "avg_exposure": avg_e,
                    "exposure_time_share": e_shares,
                    "deep_avg_exposure": deep_avg_e,
                    "deep_exposure_time_share": deep_e_shares,
                },
                "deep": {
                    "rule": deep_rule,
                    "control_a": deep_a,
                    "control_b": deep_b,
                },
                "deep_history": deep_rule,
                "cross_check": cc,
                "verdict": verdict,
                "verdict_reasons": verdict_reasons,
                "owner_approval": OWNER_APPROVAL,
            }
            tid = log_trial(
                VolManagedLev(),
                IDEA,
                results,
                notes="Pre-registered daily trial (research/trials/vol_managed_lev_plan.md). "
                      "Research-only exception to no-leverage rule.",
                extra=extra,
            )
        lines += [f"Trial logged: {tid} (total trials so far: {trial_count()})", ""]

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report -> {OUT}")


if __name__ == "__main__":
    main()
