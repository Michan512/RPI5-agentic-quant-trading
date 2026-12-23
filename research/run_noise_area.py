"""
Runner for the QQQ noise-area rule `noise_area_qqq_v1`.

    python -m research.run_noise_area [--log]

Loads QQQ and SPY 1-minute bars (2016-01-01..2023-12-31) with the holdout lock on,
simulates once over the full span, splits into research (2016-2019), validation
(2020-2023), and full (2016-2023), writes research/trials/noise_area.md, and
optionally logs one trial record with --log.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from research.data import splits
from research.data.minute import load_minute
from research.intraday import noise_area as N
from research.intraday.spy_stepout import period_metrics
from research.trials.log import log_trial_record, read_trials
from shared import noise_area as rule
from shared.universe import SURVIVORSHIP_NOTE, etf

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "trials" / "noise_area.md"
RESEARCH_START = pd.Timestamp("2016-01-04")

PERIODS: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {
    "research": (RESEARCH_START, splits.RESEARCH_END),
    "validation": (splits.VALIDATION_START, splits.VALIDATION_END),
    "full": (RESEARCH_START, splits.VALIDATION_END),
}


def _source_sha() -> str:
    h = hashlib.sha256()
    for mod in (rule, N):
        h.update(Path(mod.__file__).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def _pct(val: float, decimals: int = 1) -> str:
    if val is None or not np.isfinite(val):
        return "n/a"
    return f"{val:+.{decimals}%}"


def _bps(val: float, decimals: int = 2) -> str:
    if val is None or not np.isfinite(val):
        return "n/a"
    return f"{val * 1e4:+.{decimals}f}"


def _num(val: float, decimals: int = 2) -> str:
    if val is None or not np.isfinite(val):
        return "n/a"
    return f"{val:.{decimals}f}"


def _buy_hold_returns(sessions: list[N.DaySession]) -> pd.Series:
    """Close-to-close price-only returns from minute-bar session closes (dividends excluded)."""
    dates = [ds.date for ds in sessions]
    closes = [ds.session_close if ds.session_close is not None else np.nan for ds in sessions]
    s = pd.Series(closes, index=pd.DatetimeIndex(dates, name="date"), dtype=float)
    return s.pct_change(fill_method=None).fillna(0.0)


def _slice_period(
    daily_returns: pd.Series,
    trades: pd.DataFrame | None,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[pd.Series, pd.DataFrame]:
    r = daily_returns.loc[(daily_returns.index >= start) & (daily_returns.index <= end)]
    if trades is None or trades.empty:
        return r, pd.DataFrame(columns=N.TRADE_COLUMNS)
    t = trades.loc[(trades["date"] >= start) & (trades["date"] <= end)].copy()
    return r, t


def _metrics_for_period(
    daily_returns: pd.Series,
    trades: pd.DataFrame | None,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, Any]:
    r, t = _slice_period(daily_returns, trades, start, end)
    m = period_metrics(r, start, end, t)
    n_trades = int(len(t))
    if n_trades > 0:
        gross = t["gross"].to_numpy(dtype=float)
        net = t["net"].to_numpy(dtype=float)
        mean_gross = float(np.mean(gross))
        mean_net = float(np.mean(net))
        win_rate = float(np.mean(net > 0.0))
        days_traded = int(t["date"].nunique())
        if n_trades >= 2:
            sd = float(np.std(gross, ddof=1))
            t_gross = float(mean_gross / (sd / np.sqrt(n_trades))) if sd > 0.0 else float("nan")
        else:
            t_gross = float("nan")
    else:
        mean_gross = float("nan")
        mean_net = float("nan")
        win_rate = float("nan")
        days_traded = 0
        t_gross = float("nan")

    share_days = float(days_traded / len(r)) if len(r) > 0 else float("nan")
    return {
        **m,
        "avg_gross": mean_gross,
        "avg_net": mean_net,
        "win_rate": win_rate,
        "days_traded_share": share_days,
        "t_gross": t_gross,
    }


def _evaluate_variant(
    daily_returns: pd.Series,
    trades: pd.DataFrame | None,
) -> dict[str, dict[str, Any]]:
    return {p: _metrics_for_period(daily_returns, trades, *PERIODS[p]) for p in PERIODS}


def _format_table_row(label: str, m: dict[str, Any], is_bh: bool = False) -> str:
    cagr = _pct(m["cagr"])
    sharpe = _num(m["sharpe_rf0"])
    dd = f"{m['max_drawdown']:.1%}" if np.isfinite(m["max_drawdown"]) else "n/a"
    if is_bh:
        return f"| {label} | {cagr} | {sharpe} | {dd} | - | - | - | - | - |"
    tpy = _num(m["trades_per_year"], 1)
    gross = _bps(m["avg_gross"])
    net = _bps(m["avg_net"])
    win = f"{m['win_rate']:.1%}" if np.isfinite(m["win_rate"]) else "n/a"
    days = f"{m['days_traded_share']:.1%}" if np.isfinite(m["days_traded_share"]) else "n/a"
    return f"| {label} | {cagr} | {sharpe} | {dd} | {tpy} | {gross} | {net} | {win} | {days} |"


def write_report(
    variants: dict[str, tuple[dict[str, dict[str, Any]], bool]],
    yearly_src: dict[str, dict[int, float]],
    info: dict[str, int],
    v: dict[str, Any],
    trial_id: int | None,
    report_path: Path | None = None,
) -> None:
    """Write the markdown report (REPORT is looked up at call time, so tests can redirect it)."""
    report_path = report_path or REPORT
    tid_note = f"trial {trial_id}" if trial_id is not None else "not logged"
    status = "PASS" if v["passed"] else "FAIL"
    lines: list[str] = [
        f"# QQQ noise-area intraday backtest (`{rule.NAME}`)",
        "",
        "Plan (frozen before any result): `research/intraday/NOISE_AREA_PLAN.md`. "
        f"Runner: `python -m research.run_noise_area`. Status: **{status}** ({tid_note}).",
        "",
        "> **Paper only:** Passing these checks permits paper trading only; "
        "real money still requires the normal promotion gates.",
        "",
        "Buy-and-hold source: minute-bar session closes (price only, dividends excluded).",
        "",
        "## Verdict against plan conditions",
        "",
        f"- **Condition 1 (mean gross per trade > 0 in research AND validation):** "
        f"{'PASS' if v['positive_gross_both'] else 'FAIL'} "
        f"(research {_bps(v['research_mean_gross'])} bp, validation {_bps(v['validation_mean_gross'])} bp)",
        f"- **Condition 2 (full-period 2016-2023 CAGR at 1 bp/side > 0):** "
        f"{'PASS' if v['positive_full_cagr'] else 'FAIL'} ({_pct(v['full_cagr_net'])})",
        f"- **Overall:** **{status}**",
        "",
    ]

    period_titles = {
        "research": "Research (2016-2019)",
        "validation": "Validation (2020-2023)",
        "full": "Full period (2016-2023)",
    }
    for p in ("research", "validation", "full"):
        lines += [
            f"## {period_titles[p]}",
            "",
            "| Variant | CAGR | Sharpe | Worst fall | Trades/yr | Avg gross (bp) | Avg net (bp) | Win rate | Days traded |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for label, (metrics_by_p, is_bh) in variants.items():
            lines.append(_format_table_row(label, metrics_by_p[p], is_bh=is_bh))
        lines.append("")

    # t-statistic of mean gross per trade
    lines += [
        "## t-statistic of mean gross per trade",
        "",
        "| Variant | Research | Validation | Full |",
        "|---|---|---|---|",
    ]
    for label in ("v1 (1 bp)", "long+short (1 bp)", "control (1 bp)"):
        m_p, _ = variants[label]
        vals = [f"{m_p[p]['t_gross']:+.2f}" if np.isfinite(m_p[p]["t_gross"]) else "n/a" for p in PERIODS]
        lines.append(f"| {label} | {vals[0]} | {vals[1]} | {vals[2]} |")
    lines.append("")

    # Yearly returns table
    years = sorted(yearly_src["v1 (1 bp)"])
    lines += [
        "## Calendar-year returns",
        "",
        "| Year | v1 (1 bp) | control (1 bp) | SPY buy-and-hold (price only) |",
        "|---|---|---|---|",
    ]
    for y in years:
        lines.append(
            f"| {y} | {_pct(yearly_src['v1 (1 bp)'].get(y, float('nan')))} "
            f"| {_pct(yearly_src['control (1 bp)'].get(y, float('nan')))} "
            f"| {_pct(yearly_src['SPY buy-and-hold'].get(y, float('nan')))} |"
        )
    lines.append("")

    lines += [
        "## Session info counts (v1, 2016-2023)",
        "",
        "| Count | Days |",
        "|---|---|",
    ]
    for k, val in info.items():
        lines.append(f"| {k} | {val} |")
    lines.append("")

    lines += [
        f"_{SURVIVORSHIP_NOTE}_",
        "",
    ]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def _already_logged_trial_id(name: str) -> int | None:
    for t in read_trials():
        if t.get("strategy") == name:
            return int(t["trial_id"])
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=f"Run {rule.NAME} intraday backtest.")
    parser.add_argument("--log", action="store_true", help="Append trial to research/trials/trials.jsonl")
    args = parser.parse_args(argv)

    qqq_sym = etf("nasdaq_100")
    spy_sym = etf("broad_index")

    qqq_bars = load_minute(qqq_sym, "2016-01-01", "2023-12-31")
    spy_bars = load_minute(spy_sym, "2016-01-01", "2023-12-31")

    qqq_sessions = N.build_sessions(qqq_bars)
    spy_sessions = N.build_sessions(spy_bars)

    v1_runs: dict[float, tuple[pd.Series, pd.DataFrame, dict[str, int]]] = {
        bps: N.simulate(qqq_sessions, side="long", cost_bps=bps, loss_stop=True, control=False)
        for bps in (0.0, 1.0, 2.0, 6.0)
    }
    ls_ret, ls_trades, _ = N.simulate(qqq_sessions, side="long_short", cost_bps=1.0, loss_stop=True)
    ctl_ret, ctl_trades, _ = N.simulate(qqq_sessions, side="long", cost_bps=1.0, loss_stop=True, control=True)

    spy_bh = _buy_hold_returns(spy_sessions)
    qqq_bh = _buy_hold_returns(qqq_sessions)

    variants: dict[str, tuple[dict[str, dict[str, Any]], bool]] = {
        "v1 (0 bp)": (_evaluate_variant(v1_runs[0.0][0], v1_runs[0.0][1]), False),
        "v1 (1 bp)": (_evaluate_variant(v1_runs[1.0][0], v1_runs[1.0][1]), False),
        "v1 (2 bp)": (_evaluate_variant(v1_runs[2.0][0], v1_runs[2.0][1]), False),
        "v1 (6 bp)": (_evaluate_variant(v1_runs[6.0][0], v1_runs[6.0][1]), False),
        "long+short (1 bp)": (_evaluate_variant(ls_ret, ls_trades), False),
        "control (1 bp)": (_evaluate_variant(ctl_ret, ctl_trades), False),
        "SPY buy-and-hold": (_evaluate_variant(spy_bh, None), True),
        "QQQ buy-and-hold": (_evaluate_variant(qqq_bh, None), True),
    }

    _, v1_trades, v1_info = v1_runs[1.0]
    _, res_trades = _slice_period(v1_runs[1.0][0], v1_trades, *PERIODS["research"])
    _, val_trades = _slice_period(v1_runs[1.0][0], v1_trades, *PERIODS["validation"])
    v = N.verdict(res_trades, val_trades, variants["v1 (1 bp)"][0]["full"]["cagr"])

    yearly_src = {
        "v1 (1 bp)": variants["v1 (1 bp)"][0]["full"]["yearly"],
        "control (1 bp)": variants["control (1 bp)"][0]["full"]["yearly"],
        "SPY buy-and-hold": variants["SPY buy-and-hold"][0]["full"]["yearly"],
    }

    for p in ("research", "validation", "full"):
        m = variants["v1 (1 bp)"][0][p]
        print(
            f"[{rule.NAME} {p}] CAGR {_pct(m['cagr'])}  "
            f"Sharpe {_num(m['sharpe_rf0'])}  "
            f"gross {_bps(m['avg_gross'])}bp  "
            f"net {_bps(m['avg_net'])}bp  "
            f"n={m['n_trades']}"
        )
    print(f"verdict: {'PASS' if v['passed'] else 'FAIL'}  (paper only)")

    trial_id: int | None = _already_logged_trial_id(rule.NAME)
    if trial_id is not None:
        print(f"{rule.NAME}: already logged as trial {trial_id}")
    elif args.log:
        v1_1bp = variants["v1 (1 bp)"][0]
        results = {
            p: {"start": str(PERIODS[p][0].date()), "end": str(PERIODS[p][1].date()), **v1_1bp[p]}
            for p in ("research", "validation")
        }
        headline = {
            label: {p: m_by_p[p]["cagr"] for p in PERIODS}
            for label, (m_by_p, _) in variants.items()
        }
        lesson = "; ".join(
            f"{p}: {v1_1bp[p]['cagr']:+.1%}/yr, gross {_bps(v1_1bp[p]['avg_gross'])}bp, "
            f"net {_bps(v1_1bp[p]['avg_net'])}bp, {v1_1bp[p]['n_trades']} trades"
            for p in ("research", "validation", "full")
        )
        trial_id = log_trial_record(
            name=rule.NAME,
            class_path="shared.noise_area",
            author="human",
            idea=(
                "QQQ intraday noise-area breakout rule: half-hour checks 10:00-15:30, "
                "long when price > max(upper band, VWAP), 14-session volatility band and "
                "vol-target size (max 1.0), 15:55 flat, -2% daily loss stop."
            ),
            params={
                "symbol": rule.SYMBOL,
                "checks": list(rule.CHECKS),
                "flat_minute": rule.FLAT_MINUTE,
                "lookback": rule.LOOKBACK,
                "daily_vol_target": rule.DAILY_VOL_TARGET,
                "max_size": rule.MAX_SIZE,
                "max_price_age": rule.MAX_PRICE_AGE,
                "daily_loss_stop": rule.DAILY_LOSS_STOP,
                "stop_step": rule.STOP_STEP,
                "cost_bps": 1.0,
            },
            source_sha=_source_sha(),
            results=results,
            notes=(
                f"{rule.NAME} backtest (cost 1 bp/side); research 2016-2019, validation 2020-2023. "
                f"Verdict: {'PASS' if v['passed'] else 'FAIL'} (permits paper only)."
            ),
            extra={
                "kind": "intraday",
                "round": "noise_area",
                "cost_bps": 1.0,
                "verdict": v,
                "full_cagr_net_1bp": v1_1bp["full"]["cagr"],
                "variants_cagr": headline,
                "info": v1_info,
            },
            hypothesis=(
                "On low-spread QQQ, intraday trend breakouts above the 14-session noise area "
                "and VWAP can earn positive gross and net returns after 1 bp/side costs."
            ),
            lesson=lesson,
        )
        print(f"{rule.NAME}: logged as trial {trial_id}")

    write_report(variants, yearly_src, v1_info, v, trial_id)
    print(f"report -> {REPORT}")


if __name__ == "__main__":
    main()
