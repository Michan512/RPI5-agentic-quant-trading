"""
Day-trading model on stocks in play (round 4, cost-aware): two-step runner.

    python -m research.run_in_play_r4 picks
    python -m research.run_in_play_r4 score [--log]

Step 1 (`picks`) loads the cached round 3 rows, attaches 09:36 spread features
and net 09:52 targets from round 4 quotes, trains the walk-forward XGBoost
model on 2017-01..2023-12 with per-month checkpoints, caches the result, and
writes picks.csv. It never computes or prints any return, P&L, correlation, or
target statistic.

Step 2 (`score`) loads the cached predictions and quotes, runs the screen and
diagnostics, writes research/trials/in_play_r4.md, and with --log records the
trial.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from research.data.in_play import IN_PLAY_DIR, load_quotes
from research.data.loader import load_panel
from research.intraday import engine as E
from research.intraday import in_play as IP
from research.intraday import in_play_r4 as R4
from research.intraday.model import rank_ic_by_month
from research.intraday.settings import FEE_BPS, SLIPPAGE_BPS
from research.run_in_play_model import _pct, _save, _write_csv_atomic
from research.run_intraday_model import (
    MIN_CAGR,
    MIN_POSITIVE_YEARS,
    PERIODS,
    spy_buy_hold,
)
from research.trials.log import log_trial_record, read_trials
from shared.universe import SURVIVORSHIP_NOTE

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "trials" / "in_play_r4.md"
POSTMORTEM = ROOT / "intraday" / "IN_PLAY_R4_POSTMORTEM.md"
CACHE = ROOT / "trials" / "runs" / "in_play_r4"
R3_ROWS = ROOT / "trials" / "runs" / "in_play_model" / "0f85cb5198d7_rows.pkl"
DATA = IN_PLAY_DIR / "r4"
FIRST_MONTH = "2017-01"
LAST_MONTH = "2023-12"

_SPREAD_BUCKETS = ["<=5", "5-10", "10-20", ">20"]


def _source_sha() -> str:
    h = hashlib.sha256()
    h.update(Path(R4.__file__).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def run_picks(
    data_root: Path = DATA,
    cache_dir: Path = CACHE,
    rows_file: Path = R3_ROWS,
) -> Path:
    """Attach 09:36 spreads, train walk-forward net model, cache pickle, and write picks.csv."""
    t0 = time.time()
    if not rows_file.exists():
        raise SystemExit(
            f"Missing {rows_file}; run `python -m research.run_in_play_model picks` first."
        )

    rows, cal = pd.read_pickle(rows_file)
    quotes = load_quotes(data_root)
    rows = R4.add_net_target(R4.add_spread_features(rows, quotes))
    del quotes
    gc.collect()

    cache_dir.mkdir(parents=True, exist_ok=True)
    sha = _source_sha()
    cache_file = cache_dir / f"{sha}.pkl"
    ckpt_path = cache_dir / f"{sha}_months.pkl"
    done: dict[str, pd.Series] = pd.read_pickle(ckpt_path) if ckpt_path.exists() else {}

    preds = R4.walk_forward(
        rows,
        first_month=FIRST_MONTH,
        last_month=LAST_MONTH,
        done=done,
        on_month=lambda d, p=ckpt_path: _save(d, p),
    )
    _save((rows, preds, cal), cache_file)

    picks = R4.pick(rows, preds)
    if not picks.empty:
        yr_counts = picks["date"].dt.year.value_counts().sort_index().to_dict()
        picks_by_year = {int(k): int(v) for k, v in yr_counts.items()}
        merged = picks.merge(rows[["date", "symbol", R4.ENTRY_COL]], on=["date", "symbol"], how="left")
        missing_entry_picks = int(merged[R4.ENTRY_COL].isna().sum())
        picks_out = pd.DataFrame(
            {
                "trial": R4.VERSION,
                "date": pd.to_datetime(picks["date"]).dt.strftime("%Y-%m-%d"),
                "symbol": picks["symbol"].astype(str),
                "entry_time": R4.ENTRY_TIME,
            }
        )
    else:
        picks_by_year = {}
        missing_entry_picks = 0
        picks_out = pd.DataFrame(columns=["trial", "date", "symbol", "entry_time"])

    picks_path = cache_dir / "picks.csv"
    _write_csv_atomic(picks_out, picks_path)

    n_days = int(rows["date"].nunique()) if not rows.empty else 0
    n_syms = int(rows["symbol"].nunique()) if not rows.empty else 0
    missing_spread_0936 = int(rows["half_spread_0936"].isna().sum()) if not rows.empty else 0

    print(
        f"rows={len(rows)} days={n_days} symbols={n_syms} "
        f"missing_spread_0936={missing_spread_0936} elapsed={time.time() - t0:.0f}s"
    )
    print(
        f"picks_total={len(picks)} picks_per_year={picks_by_year} "
        f"missing_entry_picks={missing_entry_picks}"
    )
    print(f"saved picks -> {picks_path}")
    return picks_path


def evaluate_period(
    period: str,
    rows: pd.DataFrame,
    preds: pd.Series,
    quotes: pd.DataFrame,
    cal: pd.DataFrame,
    spy: dict,
) -> dict:
    """Evaluate the round 4 model on one period."""
    s, e = (pd.Timestamp(x) for x in PERIODS[period])
    sessions = cal.index[(cal.index >= s) & (cal.index <= e)]

    picks = R4.pick(rows, preds)
    if not picks.empty:
        picks = picks.loc[(picks["date"] >= s) & (picks["date"] <= e)].copy()

    trades_in = picks.merge(
        rows[["date", "symbol", R4.ENTRY_COL, "exit_price", "exit_kind"]].rename(
            columns={R4.ENTRY_COL: "entry_price"}
        ),
        on=["date", "symbol"],
        how="left",
    )
    trades_costed = IP.attach_costs(trades_in, quotes, R4.ENTRY_TIME)

    base = IP.simulate(trades_costed, sessions, cost_multiplier=1.0, name=R4.VERSION)
    base.metrics = E.summarize(base, s, e)
    double = IP.simulate(trades_costed, sessions, cost_multiplier=2.0)
    double.metrics = E.summarize(double, s, e)
    gross = IP.simulate(trades_costed, sessions, cost_multiplier=0.0)
    gross.metrics = E.summarize(gross, s, e)

    avg_entry_bps = (
        float(base.trades["entry_cost_bps"].mean())
        if len(base.trades)
        else float(FEE_BPS + SLIPPAGE_BPS)
    )
    avg_exit_bps = (
        float(base.trades["exit_cost_bps"].mean())
        if len(base.trades)
        else float(FEE_BPS + SLIPPAGE_BPS)
    )

    in_p = (rows["date"] >= s) & (rows["date"] <= e)
    basket = IP.candidate_basket(
        rows.loc[in_p],
        R4.ENTRY_COL,
        sessions,
        base.metrics["avg_invested"],
        avg_entry_bps,
        avg_exit_bps,
    )
    basket.metrics = E.summarize(basket, s, e)

    no_best10 = IP.without_best(trades_costed, sessions, n=10)
    no_best10.metrics = E.summarize(no_best10, s, e)

    m = base.metrics
    checks = {
        "beats_spy_and_5pct": m["cagr"] > spy["cagr"] and m["cagr"] > MIN_CAGR,
        f"profit_{MIN_POSITIVE_YEARS[period]}_of_{m['years_total']}_years": (
            m["years_positive"] >= MIN_POSITIVE_YEARS[period]
        ),
        "beats_candidate_basket": m["cagr"] > basket.metrics["cagr"],
        "above_5pct_at_double_cost": double.metrics["cagr"] > MIN_CAGR,
    }

    r20_mask = in_p & (rows["rank"] <= IP.TRADE_TOP)
    r20 = pd.DataFrame(
        {"date": rows.loc[r20_mask, "date"], "target": rows.loc[r20_mask, R4.TARGET_COL]}
    )
    ic = rank_ic_by_month(r20, preds.loc[r20.index])

    avg_half_spread = (
        float(base.trades["half_spread_bps"].mean()) if len(base.trades) else float("nan")
    )
    fallback_share = (
        float((base.trades["half_spread_bps"] == IP.FALLBACK_HALF_SPREAD_BPS).mean())
        if len(base.trades)
        else float("nan")
    )
    missing_spread_share = (
        float(rows.loc[in_p, "half_spread_0936"].isna().mean())
        if bool(in_p.any())
        else float("nan")
    )

    spread_groups: dict[str, dict[str, float | int]] = {}
    if len(base.trades):
        bins = pd.cut(
            base.trades["half_spread_bps"],
            bins=[-np.inf, 5.0, 10.0, 20.0, np.inf],
            labels=_SPREAD_BUCKETS,
            right=True,
        )
        n_tr = len(base.trades)
        for b in _SPREAD_BUCKETS:
            sub = base.trades.loc[bins == b, "ret"]
            cnt = int(len(sub))
            spread_groups[b] = {
                "count": cnt,
                "share": float(cnt / n_tr),
                "mean_ret": float(sub.mean()) if cnt else float("nan"),
            }
    else:
        for b in _SPREAD_BUCKETS:
            spread_groups[b] = {"count": 0, "share": 0.0, "mean_ret": float("nan")}

    return {
        "base": base,
        "double": double,
        "gross": gross,
        "basket": basket,
        "no_best10": no_best10,
        "screen": {**checks, "passed": all(checks.values())},
        "ic_mean": float(ic.mean()) if len(ic) else float("nan"),
        "ic_pos_share": float((ic > 0).mean()) if len(ic) else float("nan"),
        "ic_months": int(ic.notna().sum()),
        "avg_half_spread_bps": avg_half_spread,
        "fallback_spread_share": fallback_share,
        "missing_spread_share": missing_spread_share,
        "spread_groups": spread_groups,
        "exit_kinds": (
            base.trades["exit_kind"].value_counts().to_dict() if len(base.trades) else {}
        ),
        "pred_groups": IP.prediction_groups(
            rows.loc[in_p], preds.loc[in_p], R4.TARGET_COL
        ),
        "top_symbols": (
            base.trades["symbol"].astype(str).value_counts().head(8).to_dict()
            if len(base.trades)
            else {}
        ),
    }


def write_report(
    res: dict[str, dict],
    spy: dict[str, dict],
    n_rows: int,
    trial_id: int | None,
    report_path: Path = REPORT,
) -> None:
    """Write the round 4 markdown report."""
    passed = all(res[p]["screen"]["passed"] for p in PERIODS)
    verdict = "**passes the screen**" if passed else "does not pass the screen"
    tid_note = f" (trial {trial_id})" if trial_id else " (not logged)"

    lines: list[str] = [
        "# Day trading round 4: cost-aware model on stocks in play",
        "",
        "Plan (fixed before any result): `research/intraday/IN_PLAY_R4_PLAN.md`. "
        "Runner: `python -m research.run_in_play_r4`.",
        "",
        f"{n_rows:,} rows (rank <= {IP.TRADE_TOP} on full trading days), {len(R4.FEATURE_COLUMNS)} features. "
        f"Walk-forward XGBoost retrained monthly (2017-2023) on after-cost target; trades top {IP.TRADE_TOP} "
        f"with prediction > {R4.NET_THRESHOLD:.2%}, 25% slots, max 4/day.",
        "",
        f"## {R4.VERSION} (entry 09:52): {verdict}{tid_note}",
        "",
        "| | Research 2017-2019 | Validation 2020-2023 |",
        "|---|---|---|",
    ]

    def row(label: str, fn) -> None:
        lines.append(f"| {label} | {fn('research')} | {fn('validation')} |")

    row("CAGR after costs", lambda p: _pct(res[p]["base"].metrics["cagr"]))
    row("Buy-and-hold SPY", lambda p: _pct(spy[p]["cagr"]))
    row("Candidate basket", lambda p: _pct(res[p]["basket"].metrics["cagr"]))
    row("Double cost", lambda p: _pct(res[p]["double"].metrics["cagr"]))
    row("Before costs", lambda p: _pct(res[p]["gross"].metrics["cagr"]))
    row("Without 10 best trades", lambda p: _pct(res[p]["no_best10"].metrics["cagr"]))
    row("Worst fall", lambda p: f"{res[p]['base'].metrics['max_drawdown']:.1%}")
    row("Trades per year", lambda p: f"{res[p]['base'].metrics['trades_per_year']:.0f}")
    row(
        "Win rate",
        lambda p: f"{res[p]['base'].metrics['win_rate']:.0%}"
        if np.isfinite(res[p]["base"].metrics["win_rate"])
        else "n/a",
    )
    row("Avg trade before costs", lambda p: _pct(res[p]["gross"].metrics["avg_trade_ret"], 3))
    row("Avg trade after costs", lambda p: _pct(res[p]["base"].metrics["avg_trade_ret"], 3))
    row(
        "Avg measured half-spread (bp)",
        lambda p: f"{res[p]['avg_half_spread_bps']:.1f}"
        if np.isfinite(res[p]["avg_half_spread_bps"])
        else "n/a",
    )
    row(
        "Fallback spread share",
        lambda p: f"{res[p]['fallback_spread_share']:.0%}"
        if np.isfinite(res[p]["fallback_spread_share"])
        else "n/a",
    )
    row(
        "Missing 09:36 spread (rows)",
        lambda p: f"{res[p]['missing_spread_share']:.1%}"
        if np.isfinite(res[p]["missing_spread_share"])
        else "n/a",
    )
    row(
        "Monthly rank correlation (rank<=20)",
        lambda p: f"{res[p]['ic_mean']:+.3f}" if np.isfinite(res[p]["ic_mean"]) else "n/a",
    )
    row(
        "Profitable years",
        lambda p: f"{res[p]['base'].metrics['years_positive']} of {res[p]['base'].metrics['years_total']}",
    )
    row("Exit kinds", lambda p: str(res[p]["exit_kinds"]))
    row(
        "Checks failed",
        lambda p: ", ".join(k for k, v in res[p]["screen"].items() if k != "passed" and not v)
        or "-",
    )
    lines.append("")

    for p in PERIODS:
        sg = res[p]["spread_groups"]
        lines += [
            f"### {p.capitalize()}: trades by 09:52 half-spread",
            "",
            "| Half-spread (bp) | Trades | Share | Mean net return |",
            "|---|---|---|---|",
        ]
        for b in _SPREAD_BUCKETS:
            g = sg[b]
            lines.append(
                f"| {b} | {g['count']} | {g['share']:.0%} | {_pct(g['mean_ret'], 3)} |"
            )
        lines.append("")

    for p in PERIODS:
        years = sorted(spy[p]["yearly"])
        ymap = res[p]["base"].metrics["yearly"]
        lines += [
            f"### {p.capitalize()}: calendar years",
            "",
            "| | " + " | ".join(str(y) for y in years) + " |",
            "|---|" + "---|" * len(years),
            "| Model | " + " | ".join(_pct(ymap.get(y, 0.0)) for y in years) + " |",
            "| SPY buy-and-hold | " + " | ".join(_pct(spy[p]["yearly"][y]) for y in years) + " |",
            "",
        ]

    r_res = res["research"]
    pg = r_res["pred_groups"]
    lines += [
        "## Diagnostics (research period only)",
        "",
        f"### {R4.VERSION}",
        f"- Prediction groups (rank <= 20): top 1% {_pct(pg['top_1pct_mean'], 3)}, "
        f"top 10% {_pct(pg['top_10pct_mean'], 3)}, bottom 10% {_pct(pg['bottom_10pct_mean'], 3)}, "
        f"all {_pct(pg['all_mean'], 3)}; top-10% share on 10 busiest days: "
        f"{pg['top_10pct_busiest10_share']:.0%}"
        if np.isfinite(pg["top_10pct_busiest10_share"])
        else f"- Prediction groups (rank <= 20): all {_pct(pg['all_mean'], 3)}",
        f"- Most traded symbols: {r_res['top_symbols']}",
        "",
    ]

    if POSTMORTEM.exists():
        lines += [POSTMORTEM.read_text(encoding="utf-8").rstrip(), ""]

    lines += [
        "## Known limits",
        "",
        "- 09:36 spread stands in for the 09:52 one in training; scoring uses the measured 09:52 spread.",
        "- Minute bars do not model order-book queueing or halts exactly; double-cost runs provide the margin of safety.",
        "- 2016-2023 has already been used by trials 32-38; gate 1's trial count goes up each time.",
        "",
        f"_{SURVIVORSHIP_NOTE}_",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_score(
    log: bool = False,
    data_root: Path = DATA,
    cache_dir: Path = CACHE,
    report_path: Path = REPORT,
) -> None:
    """Score cached predictions against quotes, write report, and optionally log the trial."""
    sha = _source_sha()
    cache_file = cache_dir / f"{sha}.pkl"
    if not cache_file.exists():
        raise SystemExit(
            f"Missing {cache_file}; run `python -m research.run_in_play_r4 picks` first."
        )

    rows, preds, cal = pd.read_pickle(cache_file)
    quotes = load_quotes(data_root)
    panel = load_panel()
    spy = {p: spy_buy_hold(panel, *PERIODS[p]) for p in PERIODS}

    res = {p: evaluate_period(p, rows, preds, quotes, cal, spy[p]) for p in PERIODS}
    for p in PERIODS:
        r = res[p]
        print(
            f"[{R4.VERSION} {p}] CAGR {_pct(r['base'].metrics['cagr'])}  "
            f"basket {_pct(r['basket'].metrics['cagr'])}  "
            f"x2 {_pct(r['double'].metrics['cagr'])}  no-cost {_pct(r['gross'].metrics['cagr'])}  "
            f"SPY {_pct(spy[p]['cagr'])}  IC {r['ic_mean']:+.3f}  "
            f"trades/yr {r['base'].metrics['trades_per_year']:.0f}  "
            f"screen {'PASS' if r['screen']['passed'] else 'fail'}"
        )

    logged = {
        (t["strategy"], t["code_version"]["strategy_source_sha256"]): t["trial_id"]
        for t in read_trials()
    }
    trial_id: int | None
    if (R4.VERSION, sha) in logged:
        trial_id = logged[(R4.VERSION, sha)]
        print(f"{R4.VERSION}: already logged as trial {trial_id}")
    elif log:
        results = {
            p: {"start": PERIODS[p][0], "end": PERIODS[p][1], **res[p]["base"].metrics}
            for p in PERIODS
        }
        passed = all(res[p]["screen"]["passed"] for p in PERIODS)
        lesson = "; ".join(
            f"{p}: {res[p]['base'].metrics['cagr']:+.1%}/yr after costs, "
            f"{res[p]['gross'].metrics['cagr']:+.1%} before, rank IC {res[p]['ic_mean']:+.3f}"
            for p in PERIODS
        )
        trial_id = log_trial_record(
            name=R4.VERSION,
            class_path="research.intraday.in_play_r4.walk_forward",
            idea=(
                f"Cost-aware walk-forward XGBoost on stocks-in-play (top {IP.TRADE_TOP} by opening rvol, "
                f"entry 09:52) with 09:36 spread features predicts after-cost return to 15:55 flat; "
                f"trade above {R4.NET_THRESHOLD:.2%} with measured quote half-spreads."
            ),
            params={
                "xgb": {k: v for k, v in IP.XGB_PARAMS.items() if k != "n_jobs"},
                "entry_time": R4.ENTRY_TIME,
                "net_threshold": R4.NET_THRESHOLD,
                "spread_time": R4.SPREAD_TIME,
                "min_train_months": IP.MIN_TRAIN_MONTHS,
                "target_clip": IP.TARGET_CLIP,
                "trade_top": IP.TRADE_TOP,
                "features": R4.FEATURE_COLUMNS,
            },
            source_sha=sha,
            results=results,
            notes=(
                f"In-play intraday model trial (round 4, {R4.VERSION}); research 2017-2019, "
                f"validation 2020-2023. Screen " + ("PASSED" if passed else "failed") + "."
            ),
            extra={
                "kind": "intraday",
                "round": "in_play_r4",
                "screen": {p: res[p]["screen"] for p in PERIODS},
                "basket_cagr": {p: res[p]["basket"].metrics["cagr"] for p in PERIODS},
                "double_cost_cagr": {p: res[p]["double"].metrics["cagr"] for p in PERIODS},
                "no_cost_cagr": {p: res[p]["gross"].metrics["cagr"] for p in PERIODS},
                "spy_cagr": {p: spy[p]["cagr"] for p in PERIODS},
                "rank_ic_mean": {p: res[p]["ic_mean"] for p in PERIODS},
                "avg_half_spread_bps": {p: res[p]["avg_half_spread_bps"] for p in PERIODS},
                "fallback_spread_share": {p: res[p]["fallback_spread_share"] for p in PERIODS},
                "missing_spread_share": {p: res[p]["missing_spread_share"] for p in PERIODS},
            },
            hypothesis=(
                "Seeing each stock's entry spread and training on the after-cost return lets "
                "the in-play model avoid trades that costs would lose."
            ),
            lesson=lesson,
        )
        print(f"{R4.VERSION}: logged as trial {trial_id}")
    else:
        trial_id = None

    write_report(res, spy, len(rows), trial_id, report_path=report_path)
    print(f"report -> {report_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Two-step runner for round 4 cost-aware stocks-in-play model."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser(
        "picks",
        help="Attach spreads, train model, save pickle and picks.csv (no scoring)",
    )
    score_p = sub.add_parser(
        "score", help="Score cached picks against quotes and write report"
    )
    score_p.add_argument("--log", action="store_true", help="Log trial to trials.jsonl")
    args = parser.parse_args(argv)

    if args.cmd == "picks":
        run_picks()
    elif args.cmd == "score":
        run_score(log=args.log)


if __name__ == "__main__":
    main()
