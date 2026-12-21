"""
Runner for the SPY intraday step-out overlay.

    python -m research.run_spy_stepout [--log]

Loads SPY 1-minute bars (2016-01-01..2023-12-31), daily adjusted SPY returns
and VIX closes (holdout lock on), computes step-outs once over the full span,
evaluates research and validation periods, writes research/trials/spy_stepout.md,
and optionally logs the trial with --log.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from research.data.loader import load_panel
from research.data.minute import load_minute
from research.intraday import spy_stepout as S
from research.intraday.engine import session_days
from research.intraday.settings import FEE_BPS, SLIPPAGE_BPS
from research.trials.log import log_trial_record, read_trials
from shared.universe import SURVIVORSHIP_NOTE, etf, ref

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "trials" / "spy_stepout.md"

PERIODS: dict[str, tuple[str, str]] = {
    "research": ("2016-01-04", "2019-12-31"),
    "validation": ("2020-01-01", "2023-12-31"),
}
MIN_CAGR = 0.05


def _source_sha() -> str:
    h = hashlib.sha256()
    h.update(Path(S.__file__).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def _pct(val: float, decimals: int = 1) -> str:
    if val is None or not np.isfinite(val):
        return "n/a"
    return f"{val:+.{decimals}%}"


def _with_net(
    trades: pd.DataFrame,
    fee_bps: float,
    slippage_bps: float,
    cost_multiplier: float = 1.0,
) -> pd.DataFrame:
    df = trades.copy()
    if df.empty:
        df["net"] = pd.Series(dtype=float)
        return df
    c = (fee_bps + slippage_bps) * cost_multiplier / 1e4
    df["net"] = (1.0 + df["gross"]) * (1.0 - c) / (1.0 + c) - 1.0
    return df


def _evaluate_period(
    spy_ret: pd.Series,
    trades: pd.DataFrame,
    start_str: str,
    end_str: str,
) -> dict[str, Any]:
    start = pd.Timestamp(start_str)
    end = pd.Timestamp(end_str)
    p_ret = spy_ret.loc[(spy_ret.index >= start) & (spy_ret.index <= end)]
    p_trades = trades.loc[(trades["date"] >= start) & (trades["date"] <= end)].copy()

    def _run(
        t_df: pd.DataFrame,
        fee: float = FEE_BPS,
        slip: float = SLIPPAGE_BPS,
        mult: float = 1.0,
    ) -> dict[str, Any]:
        r = S.overlay_returns(p_ret, t_df, fee, slip, cost_multiplier=mult)
        return S.period_metrics(r, start, end, _with_net(t_df, fee, slip, mult))

    base = _run(p_trades, FEE_BPS, SLIPPAGE_BPS, 1.0)
    c_1p1 = _run(p_trades, 1.0, 1.0, 1.0)
    no_cost = _run(p_trades, FEE_BPS, SLIPPAGE_BPS, 0.0)
    double = _run(p_trades, FEE_BPS, SLIPPAGE_BPS, 2.0)
    no_best5 = _run(S.without_best(p_trades, n=5), FEE_BPS, SLIPPAGE_BPS, 1.0)
    spy = _run(p_trades.iloc[0:0], FEE_BPS, SLIPPAGE_BPS, 1.0)

    checks = {
        "beats_spy_and_5pct": bool(base["cagr"] > spy["cagr"] and base["cagr"] > MIN_CAGR),
        "drawdown_no_deeper": bool(base["max_drawdown"] >= spy["max_drawdown"]),
        "beats_spy_without_best5": bool(no_best5["cagr"] > spy["cagr"]),
        "beats_spy_at_double_cost": bool(double["cagr"] > spy["cagr"]),
    }

    year_counts = (
        {int(k): int(v) for k, v in p_trades["date"].dt.year.value_counts().sort_index().items()}
        if not p_trades.empty
        else {}
    )
    reasons = (
        {str(k): int(v) for k, v in p_trades["reason"].value_counts().items()}
        if not p_trades.empty
        else {}
    )

    return {
        "base": base,
        "c_1p1bp": c_1p1,
        "no_cost": no_cost,
        "double": double,
        "no_best5": no_best5,
        "spy": spy,
        "screen": {**checks, "passed": all(checks.values())},
        "gain_stats": S.gain_stats(p_trades, FEE_BPS, SLIPPAGE_BPS),
        "year_counts": year_counts,
        "reasons": reasons,
    }


def write_report(
    res: dict[str, dict[str, Any]],
    info: dict[str, int],
    trial_id: int | None,
    report_path: Path = REPORT,
) -> None:
    """Write the markdown report to `report_path`."""
    passed = all(res[p]["screen"]["passed"] for p in PERIODS)
    verdict = "**passes the screen**" if passed else "does not pass the screen"
    tid_note = f" (trial {trial_id})" if trial_id is not None else " (not logged)"

    lines: list[str] = [
        "# SPY intraday step-out overlay",
        "",
        "Plan (fixed before any result): `research/intraday/SPY_STEPOUT_PLAN.md`. "
        "Runner: `python -m research.run_spy_stepout`.",
        "",
        f"## {S.VERSION}: {verdict}{tid_note}",
        "",
        "| | Research 2016-2019 | Validation 2020-2023 |",
        "|---|---|---|",
    ]

    def row(label: str, fn) -> None:
        lines.append(f"| {label} | {fn('research')} | {fn('validation')} |")

    row("CAGR after costs (1+5 bp)", lambda p: _pct(res[p]["base"]["cagr"]))
    row("Buy-and-hold SPY", lambda p: _pct(res[p]["spy"]["cagr"]))
    row("CAGR at 1+1 bp", lambda p: _pct(res[p]["c_1p1bp"]["cagr"]))
    row("CAGR before costs", lambda p: _pct(res[p]["no_cost"]["cagr"]))
    row("CAGR at double cost", lambda p: _pct(res[p]["double"]["cagr"]))
    row("Without 5 best step-outs", lambda p: _pct(res[p]["no_best5"]["cagr"]))
    row("Worst fall (overlay)", lambda p: f"{res[p]['base']['max_drawdown']:.1%}")
    row("Worst fall (SPY)", lambda p: f"{res[p]['spy']['max_drawdown']:.1%}")
    row("Annual volatility", lambda p: f"{res[p]['base']['ann_vol']:.1%}")
    row(
        "Sharpe (rf=0)",
        lambda p: f"{res[p]['base']['sharpe_rf0']:.2f}"
        if np.isfinite(res[p]["base"]["sharpe_rf0"])
        else "n/a",
    )
    row("Step-outs", lambda p: str(res[p]["base"]["n_trades"]))
    row("Avg trade net", lambda p: _pct(res[p]["base"]["avg_trade_ret"], 3))
    row(
        "Checks failed",
        lambda p: ", ".join(k for k, v in res[p]["screen"].items() if k != "passed" and not v)
        or "-",
    )
    lines.append("")

    for p in PERIODS:
        years = sorted(res[p]["spy"]["yearly"])
        excess = [
            _pct(res[p]["base"]["yearly"].get(y, 0.0) - res[p]["spy"]["yearly"][y])
            for y in years
        ]
        counts = [str(res[p]["year_counts"].get(y, 0)) for y in years]
        lines += [
            f"### {p.capitalize()}: calendar years",
            "",
            "| | " + " | ".join(str(y) for y in years) + " |",
            "|---|" + "---|" * len(years),
            "| Excess over SPY | " + " | ".join(excess) + " |",
            "| Step-outs | " + " | ".join(counts) + " |",
            "",
        ]

    lines += [
        "## Gain statistics (step-outs)",
        "",
        "| Period | n | Mean gross | Mean net (1+5 bp) | t-stat (gross) | Exit reasons |",
        "|---|---|---|---|---|---|",
    ]
    for p in PERIODS:
        gs = res[p]["gain_stats"]
        t_str = f"{gs['t_gross']:+.2f}" if np.isfinite(gs["t_gross"]) else "n/a"
        lines.append(
            f"| {p.capitalize()} | {gs['n']} | {_pct(gs['mean_gross'], 3)} | "
            f"{_pct(gs['mean_net'], 3)} | {t_str} | {res[p]['reasons']} |"
        )
    lines.append("")

    lines += [
        "## Session counts (2016-2023)",
        "",
        "| Count | Days |",
        "|---|---|",
    ]
    for k, v in info.items():
        lines.append(f"| {k} | {v} |")
    lines.append("")

    lines += [
        "## Known limits",
        "",
        "- Few step-outs in calm years (2017 may have none), so little statistical power.",
        "- 2016-2023 has been used by many trials, and it is generally known when the volatile periods were.",
        "- In a cash account the buy-back uses unsettled money, so settlement rules must be checked before any paper run.",
        "",
        f"_{SURVIVORSHIP_NOTE}_",
        "",
    ]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run SPY intraday step-out overlay backtest.")
    parser.add_argument("--log", action="store_true", help="Log trial to trials.jsonl")
    args = parser.parse_args(argv)

    spy_sym = etf("broad_index")
    vix_sym = ref("vix")

    bars = load_minute(spy_sym, "2016-01-01", "2023-12-31")
    calendar = session_days(bars)

    panel = load_panel([spy_sym, vix_sym])
    daily = panel["close"][spy_sym].pct_change()
    in_span = daily.index[(daily.index >= calendar.index[0]) & (daily.index <= pd.Timestamp("2023-12-31"))]
    absent = in_span.difference(calendar.index)
    if len(absent):  # a session without minute bars would silently drop that day's SPY return
        raise ValueError(f"Sessions without minute bars: {list(absent[:5])}")
    spy_ret = daily.reindex(calendar.index)
    if spy_ret.isna().any():
        missing = list(spy_ret.index[spy_ret.isna()][:5])
        raise ValueError(f"Missing daily SPY return(s) for calendar dates: {missing}")
    vix_close = panel["close"][vix_sym]

    trades, info = S.step_outs(bars, calendar, vix_close)
    res = {p: _evaluate_period(spy_ret, trades, *PERIODS[p]) for p in PERIODS}

    for p in PERIODS:
        r = res[p]
        print(
            f"[{S.VERSION} {p}] CAGR {_pct(r['base']['cagr'])}  "
            f"SPY {_pct(r['spy']['cagr'])}  "
            f"1+1bp {_pct(r['c_1p1bp']['cagr'])}  "
            f"no-cost {_pct(r['no_cost']['cagr'])}  "
            f"x2 {_pct(r['double']['cagr'])}  "
            f"no-best5 {_pct(r['no_best5']['cagr'])}  "
            f"n={r['base']['n_trades']}  "
            f"screen {'PASS' if r['screen']['passed'] else 'fail'}"
        )

    sha = _source_sha()
    logged = {
        (t["strategy"], t["code_version"]["strategy_source_sha256"]): t["trial_id"]
        for t in read_trials()
    }
    trial_id: int | None
    if (S.VERSION, sha) in logged:
        trial_id = logged[(S.VERSION, sha)]
        print(f"{S.VERSION}: already logged as trial {trial_id}")
    elif args.log:
        results = {
            p: {"start": PERIODS[p][0], "end": PERIODS[p][1], **res[p]["base"]}
            for p in PERIODS
        }
        passed = all(res[p]["screen"]["passed"] for p in PERIODS)
        lesson = "; ".join(
            f"{p}: {res[p]['base']['cagr']:+.1%}/yr vs SPY {res[p]['spy']['cagr']:+.1%}/yr, "
            f"{res[p]['base']['n_trades']} step-outs"
            for p in PERIODS
        )
        trial_id = log_trial_record(
            name=S.VERSION,
            class_path="research.intraday.spy_stepout.step_outs",
            idea=(
                "Hold SPY by default (including overnight) and step out to cash intraday "
                "on full trading days when prior VIX close >= 20 and price breaks below "
                "min(09:30 open, prev close) * (1 - sigma(m)) at half-hour checks 10:00-15:00; "
                "buy back above min(band, VWAP) through 15:30 or at 15:55."
            ),
            params={
                "vix_min": S.VIX_MIN,
                "sigma_days": S.SIGMA_DAYS,
                "checks": list(S.CHECKS),
                "last_rebuy_check": S.LAST_REBUY_CHECK,
                "max_stale_min": S.MAX_STALE_MIN,
                "vix_max_age_days": S.VIX_MAX_AGE_DAYS,
                "early_close_minute": S.EARLY_CLOSE_MINUTE,
                "fee_bps": FEE_BPS,
                "slippage_bps": SLIPPAGE_BPS,
            },
            source_sha=sha,
            results=results,
            notes=(
                f"SPY intraday step-out overlay ({S.VERSION}); research 2016-2019, "
                f"validation 2020-2023. Screen " + ("PASSED" if passed else "failed") + "."
            ),
            extra={
                "kind": "intraday",
                "round": "spy_stepout",
                "screen": {p: res[p]["screen"] for p in PERIODS},
                "spy_cagr": {p: res[p]["spy"]["cagr"] for p in PERIODS},
                "double_cost_cagr": {p: res[p]["double"]["cagr"] for p in PERIODS},
                "no_cost_cagr": {p: res[p]["no_cost"]["cagr"] for p in PERIODS},
                "cagr_1p1bp": {p: res[p]["c_1p1bp"]["cagr"] for p in PERIODS},
                "without_best5_cagr": {p: res[p]["no_best5"]["cagr"] for p in PERIODS},
                "gain_stats": {p: res[p]["gain_stats"] for p in PERIODS},
            },
            hypothesis=(
                "Holding SPY overnight captures the bulk of returns while stepping out "
                "only on high-VIX intraday breakdowns avoids large daytime drops."
            ),
            lesson=lesson,
        )
        print(f"{S.VERSION}: logged as trial {trial_id}")
    else:
        trial_id = None

    write_report(res, info, trial_id)
    print(f"report -> {REPORT}")


if __name__ == "__main__":
    main()
