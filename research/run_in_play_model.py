"""
Day-trading model on stocks in play (round 3): two-step runner.

    python -m research.run_in_play_model picks
    python -m research.run_in_play_model score [--log]

Step 1 (`picks`) builds features, trains both walk-forward XGBoost versions
(09:36 and 09:52) on 2017-01..2023-12 with per-month checkpoints, caches the
result, and writes picks.csv for quote fetching. It never computes or prints
any return, P&L, correlation, or target statistic.

Step 2 (`score`) loads the cached predictions and quotes.csv, runs the
screen and diagnostics, writes research/trials/in_play_model.md, and with
--log records both versions as trials.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from research.data.in_play import (
    IN_PLAY_DIR,
    load_daily,
    load_opens,
    load_quotes,
    load_top,
    trade_prices,
)
from research.data.loader import load_panel
from research.data.minute import load_minute
from research.intraday import engine as E
from research.intraday import in_play as IP
from research.intraday.model import rank_ic_by_month
from research.intraday.settings import FEE_BPS, SLIPPAGE_BPS
from research.run_intraday_model import (
    MIN_CAGR,
    MIN_POSITIVE_YEARS,
    PERIODS,
    spy_buy_hold,
)
from research.trials.log import log_trial_record, read_trials
from shared.universe import SURVIVORSHIP_NOTE

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "trials" / "in_play_model.md"
POSTMORTEM = ROOT / "intraday" / "IN_PLAY_POSTMORTEM.md"  # written after a failure; included in the report
CACHE = ROOT / "trials" / "runs" / "in_play_model"
FIRST_MONTH = "2017-01"
LAST_MONTH = "2023-12"
SPY_START = "2016-01-01"
SPY_END = "2023-12-31"


def _source_sha() -> str:
    h = hashlib.sha256()
    h.update(Path(IP.__file__).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def _save(obj, path: Path) -> None:
    """Write-then-rename so an interrupted run never leaves a partial pickle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pd.to_pickle(obj, tmp)
    tmp.replace(path)


def _write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def _pct(x: float, nd: int = 1) -> str:
    if not np.isfinite(x):
        return "n/a"
    return f"{x:+.{nd}%}"


def run_picks(
    data_root: Path = IN_PLAY_DIR,
    cache_dir: Path = CACHE,
) -> Path:
    """Build rows, train both versions, cache pickle, and write picks.csv (counts only)."""
    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    sha = _source_sha()
    cache_file = cache_dir / f"{sha}.pkl"
    rows_file = cache_dir / f"{sha}_rows.pkl"

    if rows_file.exists():
        rows, cal = pd.read_pickle(rows_file)
    else:
        daily_cols = ["symbol", "date", "close", "adj_open", "adj_high", "adj_low", "adj_close", "adj_volume"]
        daily = load_daily(data_root, columns=daily_cols)
        opens = load_opens(data_root)
        top = load_top(data_root)
        prices = trade_prices(data_root)
        cal = E.session_days(load_minute("SPY", SPY_START, SPY_END))
        full_sessions = cal.index[~cal["early_close"]]
        rows = IP.build_rows(daily, opens, top, prices, full_sessions)
        del daily, opens, top, prices
        gc.collect()
        _save((rows, cal), rows_file)

    preds_by_version: dict[str, pd.Series] = {}
    for ver, hhmm in IP.VERSIONS.items():
        target_col = f"target_{hhmm}"
        ckpt_path = cache_dir / f"{sha}_{ver}_months.pkl"
        done: dict[str, pd.Series] = pd.read_pickle(ckpt_path) if ckpt_path.exists() else {}
        preds = IP.walk_forward(
            rows,
            target_col=target_col,
            first_month=FIRST_MONTH,
            last_month=LAST_MONTH,
            done=done,
            on_month=lambda d, p=ckpt_path: _save(d, p),
        )
        preds_by_version[ver] = preds
        gc.collect()

    _save((rows, preds_by_version, cal), cache_file)

    pick_frames: list[pd.DataFrame] = []
    pick_counts: dict[str, int] = {}
    picks_by_year: dict[str, dict[int, int]] = {}
    missing_entry_in_picks: dict[str, int] = {}

    for ver, hhmm in IP.VERSIONS.items():
        entry_col = f"entry_{hhmm}"
        entry_str = f"{hhmm[:2]}:{hhmm[2:]}"
        p_df = IP.pick(rows, preds_by_version[ver], entry_col)
        pick_counts[ver] = int(len(p_df))
        if not p_df.empty:
            yr_counts = p_df["date"].dt.year.value_counts().sort_index().to_dict()
            picks_by_year[ver] = {int(k): int(v) for k, v in yr_counts.items()}
            merged = p_df.merge(rows[["date", "symbol", entry_col]], on=["date", "symbol"], how="left")
            missing_entry_in_picks[ver] = int(merged[entry_col].isna().sum())
            out_part = pd.DataFrame(
                {
                    "trial": ver,
                    "date": pd.to_datetime(p_df["date"]).dt.strftime("%Y-%m-%d"),
                    "symbol": p_df["symbol"].astype(str),
                    "entry_time": entry_str,
                }
            )
            pick_frames.append(out_part)
        else:
            picks_by_year[ver] = {}
            missing_entry_in_picks[ver] = 0

    picks_all = (
        pd.concat(pick_frames, ignore_index=True)
        if pick_frames
        else pd.DataFrame(columns=["trial", "date", "symbol", "entry_time"])
    )
    picks_path = cache_dir / "picks.csv"
    _write_csv_atomic(picks_all, picks_path)

    n_days = int(rows["date"].nunique()) if not rows.empty else 0
    n_syms = int(rows["symbol"].nunique()) if not rows.empty else 0
    exit_counts = rows["exit_kind"].value_counts().to_dict() if not rows.empty else {}
    missing_rows = {
        ver: int(rows[f"entry_{hhmm}"].isna().sum()) if not rows.empty else 0
        for ver, hhmm in IP.VERSIONS.items()
    }

    print(f"rows={len(rows)} days={n_days} symbols={n_syms} elapsed={time.time() - t0:.0f}s")
    print(f"picks_per_version={pick_counts}")
    print(f"picks_per_year={picks_by_year}")
    print(f"missing_entry_rows={missing_rows} missing_entry_picks={missing_entry_in_picks}")
    print(f"exit_kinds={exit_counts}")
    print(f"saved picks -> {picks_path}")
    return picks_path


def evaluate_period(
    ver: str,
    hhmm: str,
    period: str,
    rows: pd.DataFrame,
    preds: pd.Series,
    quotes: pd.DataFrame,
    cal: pd.DataFrame,
    spy: dict,
) -> dict:
    """Evaluate one version on one period."""
    s, e = (pd.Timestamp(x) for x in PERIODS[period])
    sessions = cal.index[(cal.index >= s) & (cal.index <= e)]
    entry_col = f"entry_{hhmm}"
    target_col = f"target_{hhmm}"
    entry_str = f"{hhmm[:2]}:{hhmm[2:]}"

    picks = IP.pick(rows, preds, entry_col)
    if not picks.empty:
        picks = picks.loc[(picks["date"] >= s) & (picks["date"] <= e)].copy()

    trades_in = picks.merge(
        rows[["date", "symbol", entry_col, "exit_price", "exit_kind"]].rename(columns={entry_col: "entry_price"}),
        on=["date", "symbol"],
        how="left",
    )
    trades_costed = IP.attach_costs(trades_in, quotes, entry_str)

    base = IP.simulate(trades_costed, sessions, cost_multiplier=1.0, name=ver)
    base.metrics = E.summarize(base, s, e)
    double = IP.simulate(trades_costed, sessions, cost_multiplier=2.0)
    double.metrics = E.summarize(double, s, e)
    gross = IP.simulate(trades_costed, sessions, cost_multiplier=0.0)
    gross.metrics = E.summarize(gross, s, e)

    avg_entry_bps = float(base.trades["entry_cost_bps"].mean()) if len(base.trades) else float(FEE_BPS + SLIPPAGE_BPS)
    avg_exit_bps = float(base.trades["exit_cost_bps"].mean()) if len(base.trades) else float(FEE_BPS + SLIPPAGE_BPS)

    in_p = (rows["date"] >= s) & (rows["date"] <= e)
    basket = IP.candidate_basket(
        rows.loc[in_p], entry_col, sessions, base.metrics["avg_invested"], avg_entry_bps, avg_exit_bps
    )
    basket.metrics = E.summarize(basket, s, e)

    no_best10 = IP.without_best(trades_costed, sessions, n=10)
    no_best10.metrics = E.summarize(no_best10, s, e)

    paid_cagr = IP.paid_data_cagr(base, s, e) if ver == "inplay_xgb_0936" else float("nan")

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
    r20 = pd.DataFrame({"date": rows.loc[r20_mask, "date"], "target": rows.loc[r20_mask, target_col]})
    ic = rank_ic_by_month(r20, preds.loc[r20.index])

    avg_half_spread = float(base.trades["half_spread_bps"].mean()) if len(base.trades) else float("nan")
    fallback_share = (
        float((base.trades["half_spread_bps"] == IP.FALLBACK_HALF_SPREAD_BPS).mean())
        if len(base.trades)
        else float("nan")
    )

    return {
        "base": base,
        "double": double,
        "gross": gross,
        "basket": basket,
        "no_best10": no_best10,
        "paid_cagr": paid_cagr,
        "screen": {**checks, "passed": all(checks.values())},
        "ic_mean": float(ic.mean()) if len(ic) else float("nan"),
        "ic_pos_share": float((ic > 0).mean()) if len(ic) else float("nan"),
        "ic_months": int(ic.notna().sum()),
        "avg_half_spread_bps": avg_half_spread,
        "fallback_spread_share": fallback_share,
        "exit_kinds": base.trades["exit_kind"].value_counts().to_dict() if len(base.trades) else {},
        "pred_groups": IP.prediction_groups(rows.loc[in_p], preds.loc[in_p], target_col),
        "top_symbols": base.trades["symbol"].astype(str).value_counts().head(8).to_dict() if len(base.trades) else {},
    }


def write_report(
    results_by_ver: dict[str, dict[str, dict]],
    spy: dict[str, dict],
    n_rows: int,
    trial_ids: dict[str, int | None],
    report_path: Path = REPORT,
) -> None:
    """Write the round 3 markdown report."""
    lines: list[str] = [
        "# Day-trading model on stocks in play (round 3)",
        "",
        "Plan (fixed before any result): `research/intraday/IN_PLAY_PLAN.md`. "
        "Runner: `python -m research.run_in_play_model`.",
        "",
        f"{n_rows:,} rows (rank <= {IP.TRAIN_TOP} on full trading days), {len(IP.FEATURE_COLUMNS)} features. "
        f"Walk-forward XGBoost retrained monthly (2017-2023); trades top {IP.TRADE_TOP} with prediction > "
        f"{IP.ENTRY_THRESHOLD:.2%}, 25% slots, max 4/day.",
        "",
    ]

    for ver, hhmm in IP.VERSIONS.items():
        res = results_by_ver[ver]
        passed = all(res[p]["screen"]["passed"] for p in PERIODS)
        tid = trial_ids.get(ver)
        verdict = "**passes the screen**" if passed else "does not pass the screen"
        tid_note = f" (trial {tid})" if tid else " (not logged)"
        lines += [
            f"## {ver} (entry {hhmm[:2]}:{hhmm[2:]}): {verdict}{tid_note}",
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
        if ver == "inplay_xgb_0936":
            row("Paid-data CAGR ($5k, $99/mo)", lambda p: _pct(res[p]["paid_cagr"]))
        row("Worst fall", lambda p: f"{res[p]['base'].metrics['max_drawdown']:.1%}")
        row("Trades per year", lambda p: f"{res[p]['base'].metrics['trades_per_year']:.0f}")
        row("Win rate", lambda p: f"{res[p]['base'].metrics['win_rate']:.0%}" if np.isfinite(res[p]["base"].metrics["win_rate"]) else "n/a")
        row("Avg trade before costs", lambda p: _pct(res[p]["gross"].metrics["avg_trade_ret"], 3))
        row("Avg trade after costs", lambda p: _pct(res[p]["base"].metrics["avg_trade_ret"], 3))
        row("Avg measured half-spread (bp)", lambda p: f"{res[p]['avg_half_spread_bps']:.1f}" if np.isfinite(res[p]["avg_half_spread_bps"]) else "n/a")
        row("Fallback spread share", lambda p: f"{res[p]['fallback_spread_share']:.0%}" if np.isfinite(res[p]["fallback_spread_share"]) else "n/a")
        row("Monthly rank correlation (rank<=20)", lambda p: f"{res[p]['ic_mean']:+.3f}" if np.isfinite(res[p]["ic_mean"]) else "n/a")
        row("Profitable years", lambda p: f"{res[p]['base'].metrics['years_positive']} of {res[p]['base'].metrics['years_total']}")
        row("Exit kinds", lambda p: str(res[p]["exit_kinds"]))
        row("Checks failed", lambda p: ", ".join(k for k, v in res[p]["screen"].items() if k != "passed" and not v) or "-")
        lines.append("")

        for p in PERIODS:
            years = sorted(spy[p]["yearly"])
            ymap = res[p]["base"].metrics["yearly"]
            lines += [
                f"### {ver} — {p.capitalize()}: calendar years",
                "",
                "| | " + " | ".join(str(y) for y in years) + " |",
                "|---|" + "---|" * len(years),
                "| Model | " + " | ".join(_pct(ymap.get(y, 0.0)) for y in years) + " |",
                "| SPY buy-and-hold | " + " | ".join(_pct(spy[p]["yearly"][y]) for y in years) + " |",
                "",
            ]

    lines += ["## Diagnostics (research period only)", ""]
    for ver in IP.VERSIONS:
        r_res = results_by_ver[ver]["research"]
        pg = r_res["pred_groups"]
        lines += [
            f"### {ver}",
            f"- Prediction groups (rank <= 20): top 1% {_pct(pg['top_1pct_mean'], 3)}, "
            f"top 10% {_pct(pg['top_10pct_mean'], 3)}, bottom 10% {_pct(pg['bottom_10pct_mean'], 3)}, "
            f"all {_pct(pg['all_mean'], 3)}; top-10% share on 10 busiest days: "
            f"{pg['top_10pct_busiest10_share']:.0%}" if np.isfinite(pg["top_10pct_busiest10_share"]) else
            f"- Prediction groups (rank <= 20): all {_pct(pg['all_mean'], 3)}",
            f"- Most traded symbols: {r_res['top_symbols']}",
            "",
        ]

    if POSTMORTEM.exists():
        lines += [POSTMORTEM.read_text(encoding="utf-8").rstrip(), ""]

    lines += [
        "## Known limits",
        "",
        "- Minute bars do not model order-book queueing or halts exactly; double-cost runs provide the margin of safety.",
        "- 5-letter delisted tickers not in the asset list may be missing.",
        "- This round includes delisted stocks from the full market sweep, so the survivorship problem noted below is much smaller here.",
        "",
        f"_{SURVIVORSHIP_NOTE}_",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_score(
    log: bool = False,
    data_root: Path = IN_PLAY_DIR,
    cache_dir: Path = CACHE,
    report_path: Path = REPORT,
) -> None:
    """Score cached predictions against quotes.csv, write report, and optionally log trials."""
    sha = _source_sha()
    cache_file = cache_dir / f"{sha}.pkl"
    if not cache_file.exists():
        raise SystemExit(f"Missing {cache_file}; run `python -m research.run_in_play_model picks` first.")

    rows, preds_by_version, cal = pd.read_pickle(cache_file)
    quotes = load_quotes(data_root)
    panel = load_panel()
    spy = {p: spy_buy_hold(panel, *PERIODS[p]) for p in PERIODS}

    results_by_ver: dict[str, dict[str, dict]] = {}
    for ver, hhmm in IP.VERSIONS.items():
        results_by_ver[ver] = {
            p: evaluate_period(ver, hhmm, p, rows, preds_by_version[ver], quotes, cal, spy[p])
            for p in PERIODS
        }
        for p in PERIODS:
            r = results_by_ver[ver][p]
            print(
                f"[{ver} {p}] CAGR {_pct(r['base'].metrics['cagr'])}  basket {_pct(r['basket'].metrics['cagr'])}  "
                f"x2 {_pct(r['double'].metrics['cagr'])}  no-cost {_pct(r['gross'].metrics['cagr'])}  "
                f"SPY {_pct(spy[p]['cagr'])}  IC {r['ic_mean']:+.3f}  "
                f"trades/yr {r['base'].metrics['trades_per_year']:.0f}  "
                f"screen {'PASS' if r['screen']['passed'] else 'fail'}"
            )

    logged = {
        (t["strategy"], t["code_version"]["strategy_source_sha256"]): t["trial_id"]
        for t in read_trials()
    }
    trial_ids: dict[str, int | None] = {}
    for ver, hhmm in IP.VERSIONS.items():
        if (ver, sha) in logged:
            trial_ids[ver] = logged[(ver, sha)]
            print(f"{ver}: already logged as trial {trial_ids[ver]}")
        elif log:
            res = results_by_ver[ver]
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
            tid = log_trial_record(
                name=ver,
                class_path="research.intraday.in_play.walk_forward",
                idea=(
                    f"Walk-forward XGBoost on stocks-in-play (top {IP.TRAIN_TOP} by opening rvol, "
                    f"entry {hhmm[:2]}:{hhmm[2:]}) predicts return to 15:55 flat; trade top {IP.TRADE_TOP} "
                    f"above {IP.ENTRY_THRESHOLD:.2%} with measured quote half-spreads."
                ),
                params={
                    "xgb": {k: v for k, v in IP.XGB_PARAMS.items() if k != "n_jobs"},
                    "entry_time": f"{hhmm[:2]}:{hhmm[2:]}",
                    "threshold": IP.ENTRY_THRESHOLD,
                    "min_train_months": IP.MIN_TRAIN_MONTHS,
                    "target_clip": IP.TARGET_CLIP,
                    "train_top": IP.TRAIN_TOP,
                    "trade_top": IP.TRADE_TOP,
                    "features": IP.FEATURE_COLUMNS,
                },
                source_sha=sha,
                results=results,
                notes=(
                    f"In-play intraday model trial (round 3, {ver}); research 2017-2019, "
                    f"validation 2020-2023. Screen " + ("PASSED" if passed else "failed") + "."
                ),
                extra={
                    "kind": "intraday",
                    "round": "in_play_v1",
                    "screen": {p: res[p]["screen"] for p in PERIODS},
                    "basket_cagr": {p: res[p]["basket"].metrics["cagr"] for p in PERIODS},
                    "double_cost_cagr": {p: res[p]["double"].metrics["cagr"] for p in PERIODS},
                    "no_cost_cagr": {p: res[p]["gross"].metrics["cagr"] for p in PERIODS},
                    "spy_cagr": {p: spy[p]["cagr"] for p in PERIODS},
                    "rank_ic_mean": {p: res[p]["ic_mean"] for p in PERIODS},
                    "avg_half_spread_bps": {p: res[p]["avg_half_spread_bps"] for p in PERIODS},
                    "fallback_spread_share": {p: res[p]["fallback_spread_share"] for p in PERIODS},
                },
                hypothesis=(
                    "Opening relative volume and 09:30-09:34 price action on stocks in play predict "
                    "intraday returns to 15:55 well enough to overcome measured spreads."
                ),
                lesson=lesson,
            )
            trial_ids[ver] = tid
            print(f"{ver}: logged as trial {tid}")
        else:
            trial_ids[ver] = None

    write_report(results_by_ver, spy, len(rows), trial_ids, report_path=report_path)
    print(f"report -> {report_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Two-step runner for round 3 stocks-in-play model.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("picks", help="Build rows, train models, save pickle and picks.csv (no scoring)")
    score_p = sub.add_parser("score", help="Score cached picks against quotes.csv and write report")
    score_p.add_argument("--log", action="store_true", help="Log both versions to trials.jsonl")
    args = parser.parse_args(argv)

    if args.cmd == "picks":
        run_picks()
    elif args.cmd == "score":
        run_score(log=args.log)


if __name__ == "__main__":
    main()
