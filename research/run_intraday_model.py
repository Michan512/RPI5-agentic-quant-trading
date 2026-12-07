"""
Day-trading model, round 2 (research/intraday/MODEL_PLAN.md): walk-forward XGBoost on 1-minute bars.

    python -m research.run_intraday_model              # build rows, train 84 monthly models, report (no logging);
                                                       # a stopped run resumes from its last symbol or month
    python -m research.run_intraday_model --cached     # reuse the saved rows + predictions (no retraining)
    python -m research.run_intraday_model --cached --log   # log the one trial (only after the owner has seen it)

Research is scored on 2017-2019 (the first 12 months train the first model), validation on 2020-2023.
Report: research/trials/intraday_model.md. Rows and predictions are cached in research/trials/runs/.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from research.data.loader import load_panel
from research.data.minute import load_minute
from research.engine.backtest import run_backtest
from research.intraday import engine as E
from research.intraday import features as F
from research.intraday import model as M
from research.intraday.settings import FEE_BPS, INITIAL_CASH, SLIPPAGE_BPS
from research.strategies.buy_hold import BuyHold
from research.trials.log import log_trial_record, read_trials
from shared.universe import SURVIVORSHIP_NOTE

ROOT = Path(__file__).resolve().parent
UNIVERSE_FILE = ROOT / "intraday" / "universe_2016_alpaca.json"
REPORT = ROOT / "trials" / "intraday_model.md"
CACHE = ROOT / "trials" / "runs" / "intraday_model"
DATA_START, DATA_END = "2016-01-01", "2023-12-31"
FIRST_MONTH, LAST_MONTH = "2017-01", "2023-12"
PERIODS = {"research": ("2017-01-01", "2019-12-31"), "validation": ("2020-01-01", "2023-12-31")}
MIN_POSITIVE_YEARS = {"research": 2, "validation": 3}
MIN_CAGR = 0.05
TRIAL_NAME = "intraday_xgb_v1"
EXIT_REASONS = ["forced", "forced_lastbar", ""]


def _source_sha() -> str:
    h = hashlib.sha256()
    for mod in (F, M):
        h.update(Path(mod.__file__).read_bytes().replace(b"\r\n", b"\n"))   # same on any checkout
    return h.hexdigest()[:12]


def build_dataset(symbols: list[str], ckpt_dir: Path | None = None
                  ) -> tuple[pd.DataFrame, dict[str, pd.Series], pd.DataFrame]:
    """Load one symbol at a time; return feature rows (with market features), hold ratios, calendar.

    With ckpt_dir, each finished symbol is saved there and a stopped run skips it next time.
    """
    cal = E.session_days(load_minute("SPY", DATA_START, DATA_END))
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    frames, ratios, market = [], {}, {}
    n_rows = reused = 0
    for i, sym in enumerate(symbols, 1):
        ckpt = ckpt_dir / f"{sym}.pkl" if ckpt_dir is not None else None
        if ckpt is not None and ckpt.exists():
            rows, ratio = pd.read_pickle(ckpt)
            reused += 1
        else:
            try:
                bars = load_minute(sym, DATA_START, DATA_END)
            except FileNotFoundError:
                continue
            if bars.empty:
                continue
            rows, ratio = F.build_rows(sym, bars, cal), E.hold_ratios(bars, cal)
            del bars
            gc.collect()
            if ckpt is not None:
                _save((rows, ratio), ckpt)
        if sym in F.MARKET_SYMBOLS:
            market[sym] = rows[["date", "decision_minute"] + F.MARKET_FEATURES].copy()
        rows["symbol"] = pd.Categorical(rows["symbol"], categories=symbols)          # shared categories, so
        rows["exit_reason"] = pd.Categorical(rows["exit_reason"], categories=EXIT_REASONS)  # concat stays small
        frames.append(rows)
        ratios[sym] = ratio
        n_rows += len(rows)
        if i % 10 == 0:
            print(f"    {i}/{len(symbols)} symbols, {n_rows:,} rows ({reused} reused)", flush=True)
    rows = pd.concat(frames, ignore_index=True)
    frames.clear()
    gc.collect()
    return F.add_market_features(rows, market), ratios, cal


def _save(obj, path: Path) -> None:
    """Write-then-rename, so a killed run never leaves a half-written checkpoint."""
    tmp = path.with_suffix(".tmp")
    pd.to_pickle(obj, tmp)
    tmp.replace(path)


def train_with_checkpoints(rows: pd.DataFrame, months: list[str], path: Path, params: dict = M.XGB_PARAMS,
                           min_train_months: int = M.MIN_TRAIN_MONTHS) -> pd.Series:
    """M.walk_forward one month at a time, saving after each. Every month's model depends only on the
    rows before it and a fixed seed, so the result equals a single uninterrupted call."""
    done: dict[str, pd.Series] = pd.read_pickle(path) if path.exists() else {}
    if done:
        print(f"  resuming: {len(done)} of {len(months)} months already trained", flush=True)
    for m in months:
        if m in done:
            continue
        pr = M.walk_forward(rows, F.FEATURE_COLUMNS, m, m, params=params, min_train_months=min_train_months,
                            progress=lambda msg: print("   ", msg, flush=True))
        done[m] = pr.dropna()
        _save(done, path)
        gc.collect()
    preds = pd.Series(np.nan, index=rows.index, dtype=float)
    for pr in done.values():
        preds.loc[pr.index] = pr
    return preds


def spy_buy_hold(panel, start: str, end: str) -> dict:
    r = run_backtest(BuyHold(), panel, start, end)
    year_end = r.equity.groupby(r.equity.index.year).last()
    base = pd.concat([pd.Series([INITIAL_CASH]), year_end.iloc[:-1]], ignore_index=True)
    yearly = {int(y): float(v / b - 1) for y, v, b in zip(year_end.index, year_end.values, base.values)}
    return {"cagr": r.metrics["cagr"], "max_drawdown": r.metrics["max_drawdown"], "yearly": yearly}


def evaluate(p: str, rows: pd.DataFrame, preds: pd.Series, trades: pd.DataFrame, ratios: dict,
             cal: pd.DataFrame, spy: dict) -> dict:
    s, e = (pd.Timestamp(x) for x in PERIODS[p])
    sessions = cal.index[(cal.index >= s) & (cal.index <= e)]
    t = trades[(trades["date"] >= s) & (trades["date"] <= e)].reset_index(drop=True)
    base = E.simulate(t, sessions, name=TRIAL_NAME)
    base.metrics = E.summarize(base, s, e)
    double = E.simulate(t, sessions, cost_multiplier=2.0)
    double.metrics = E.summarize(double, s, e)
    gross = E.simulate(t, sessions, fee_bps=0.0, slippage_bps=0.0)
    gross.metrics = E.summarize(gross, s, e)
    hold = E.exposure_matched_hold_from_ratios(t, ratios, sessions, base.metrics["avg_invested"])
    hold.metrics = E.summarize(hold, s, e)
    m = base.metrics
    checks = {
        "beats_spy_and_5pct": m["cagr"] > spy["cagr"] and m["cagr"] > MIN_CAGR,
        f"profit_{MIN_POSITIVE_YEARS[p]}_of_{m['years_total']}_years": m["years_positive"] >= MIN_POSITIVE_YEARS[p],
        "beats_exposure_matched_hold": m["cagr"] > hold.metrics["cagr"],
        "above_5pct_at_double_cost": double.metrics["cagr"] > MIN_CAGR,
    }
    in_p = (rows["date"] >= s) & (rows["date"] <= e)
    ic = M.rank_ic_by_month(rows[in_p], preds[in_p])
    buckets = M.bucket_returns(rows[in_p], preds[in_p])
    gross_edge = float((t["exit_price"] / t["entry_price"] - 1).mean()) if len(t) else float("nan")
    return {"base": base, "double": double, "gross": gross, "hold": hold,
            "screen": {**checks, "passed": all(checks.values())},
            "ic_mean": float(ic.mean()), "ic_pos_share": float((ic > 0).mean()), "ic_months": int(ic.notna().sum()),
            "buckets": buckets, "gross_edge_per_trade": gross_edge,
            "clustering": top_bucket_clustering(rows[in_p], preds[in_p], t),
            "by_time": t["decision_minute"].value_counts().sort_index().to_dict() if len(t) else {},
            "top_symbols": t["symbol"].astype(str).value_counts().head(8).to_dict() if len(t) else {}}


def top_bucket_clustering(rows: pd.DataFrame, preds: pd.Series, trades: pd.DataFrame, n_days: int = 10) -> dict:
    """How few days the top 1% of predictions come from, and what the actual trades did on those days."""
    ok = preds.notna() & rows["target"].notna()
    q = preds[ok]
    days = rows.loc[q.index[q >= q.quantile(0.99)], "date"].value_counts()
    busiest = days.index[:n_days]
    t = trades[trades["date"].isin(busiest)]
    return {"days": int(len(days)), "busiest_share": float(days.iloc[:n_days].sum() / days.sum()),
            "trades": int(len(t)), "trade_mean": float((t["exit_price"] / t["entry_price"] - 1).mean())}


def _pct(x: float, nd: int = 1) -> str:
    return f"{x:+.{nd}%}"


def write_report(res: dict, spy: dict, n_rows: int, trial_id) -> None:
    rt = 2 * (FEE_BPS + SLIPPAGE_BPS) / 1e4
    ok = all(res[p]["screen"]["passed"] for p in PERIODS)
    L = ["# Day-trading model (round 2): walk-forward XGBoost on 1-minute bars", "",
         "Plan (fixed before any result): `research/intraday/MODEL_PLAN.md`. Runner: "
         "`python -m research.run_intraday_model`.", "",
         f"{n_rows:,} rows (symbol x day x 11 decision times, 10:00-15:00), {len(F.FEATURE_COLUMNS)} features. "
         "A new model is trained every month on all earlier months (from 2016), so research is scored on "
         "2017-2019 and validation on 2020-2023. Trade when the predicted return to 15:55 is above "
         f"{M.ENTRY_THRESHOLD:.2%}; 25% slots, at most 4 a day; costs {FEE_BPS:g} + {SLIPPAGE_BPS:g} bp per side "
         f"({rt:.2%} a round trip).", "",
         f"## Verdict: {'**passes the screen**' if ok else 'does not pass the screen'}"
         + (f" (trial {trial_id})" if trial_id else " (not logged yet)"), "",
         "| | Research 2017-2019 | Validation 2020-2023 |", "|---|---|---|"]

    def row(label, f):
        L.append(f"| {label} | {f('research')} | {f('validation')} |")

    row("CAGR after costs", lambda p: _pct(res[p]["base"].metrics["cagr"]))
    row("Buy-and-hold SPY", lambda p: _pct(spy[p]["cagr"]))
    row("Exposure-matched hold (timing benchmark)", lambda p: _pct(res[p]["hold"].metrics["cagr"]))
    row("Double cost", lambda p: _pct(res[p]["double"].metrics["cagr"]))
    row("No cost (info)", lambda p: _pct(res[p]["gross"].metrics["cagr"]))
    row("Worst fall", lambda p: f"{res[p]['base'].metrics['max_drawdown']:.1%}")
    row("Sharpe", lambda p: f"{res[p]['base'].metrics['sharpe_rf0']:.2f}")
    row("Trades per year", lambda p: f"{res[p]['base'].metrics['trades_per_year']:.0f}")
    row("Days with a trade", lambda p: f"{res[p]['base'].metrics['days_traded_share']:.0%}")
    row("Win rate", lambda p: f"{res[p]['base'].metrics['win_rate']:.0%}")
    row("Edge per trade before costs", lambda p: _pct(res[p]["gross_edge_per_trade"], 3))
    row("Profitable years", lambda p: f"{res[p]['base'].metrics['years_positive']} of {res[p]['base'].metrics['years_total']}")
    row("Checks failed", lambda p: ", ".join(k for k, v in res[p]["screen"].items() if k != "passed" and not v) or "-")
    L += ["", "## Does the model predict anything? (out of sample, before costs)", "",
          "| | Research | Validation |", "|---|---|---|"]
    row("Monthly rank correlation, mean", lambda p: f"{res[p]['ic_mean']:+.3f}")
    row("Months with a positive correlation", lambda p: f"{res[p]['ic_pos_share']:.0%} of {res[p]['ic_months']}")
    row("Average return to 15:55, all rows", lambda p: _pct(res[p]["buckets"]["all_mean"], 3))
    row("Top 1% of predictions", lambda p: _pct(res[p]["buckets"]["top_1pct_mean"], 3))
    row("Top 10%", lambda p: _pct(res[p]["buckets"]["top_10pct_mean"], 3))
    row("Bottom 10%", lambda p: _pct(res[p]["buckets"]["bottom_10pct_mean"], 3))
    row("Days the top 1% comes from", lambda p: f"{res[p]['clustering']['days']}")
    row("Share of the top 1% on its 10 busiest days", lambda p: f"{res[p]['clustering']['busiest_share']:.0%}")
    row("Actual trades on those 10 days, average", lambda p: f"{_pct(res[p]['clustering']['trade_mean'], 3)} "
                                                             f"({res[p]['clustering']['trades']} trades)")
    L += ["", f"For comparison, one round trip costs {rt:.2%}.", "",
          "**The top-1% figure is not a tradable edge.** Those rows cluster on a few very volatile days (in "
          "validation mostly March 2020), when many stocks moved together, so they are far fewer independent bets "
          "than the row count suggests. The last three rows were added after seeing the result, to explain it; "
          "they are not part of the screen.", ""]
    for p in PERIODS:
        years = sorted(spy[p]["yearly"])
        y = res[p]["base"].metrics["yearly"]
        L += [f"### {p.capitalize()}: calendar years", "", "| | " + " | ".join(str(k) for k in years) + " |",
              "|---|" + "---|" * len(years),
              "| Model | " + " | ".join(_pct(y.get(k, 0.0)) for k in years) + " |",
              "| SPY buy-and-hold | " + " | ".join(_pct(spy[p]["yearly"][k]) for k in years) + " |", "",
              f"Trades by decision time (minute of day): {res[p]['by_time']}. Most traded: {res[p]['top_symbols']}.", ""]
    L += ["## Known limits", "",
          "- Same as round 1: next-minute fills without queueing, split-only adjustment, 15 missing names.",
          "- Rows of the same day are not independent, so the rank correlation is averaged by month.",
          "- This round's stock list is point-in-time (January 2016), so the daily work's survivorship problem is "
          "much smaller here. The project-wide note follows.", "", f"_{SURVIVORSHIP_NOTE}_", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--cached", action="store_true", help="reuse saved rows + predictions")
    ap.add_argument("--log", action="store_true", help="log the trial (owner has seen the results)")
    args = ap.parse_args()

    data = json.loads(UNIVERSE_FILE.read_text(encoding="utf-8"))
    symbols = list(data["etfs"]) + [s["ticker_now"] for s in data["stocks"]]
    CACHE.mkdir(parents=True, exist_ok=True)
    sha = _source_sha()
    cache_file = CACHE / f"{sha}.pkl"
    if args.cached:
        if not cache_file.exists():
            raise SystemExit(f"no cache for this code version ({cache_file.name}); run without --cached")
        rows, preds, ratios, cal = pd.read_pickle(cache_file)
    else:
        t0 = time.time()
        rows_file = CACHE / f"{sha}_rows.pkl"
        if rows_file.exists():
            print("rows already built; loading them", flush=True)
            rows, ratios, cal = pd.read_pickle(rows_file)
        else:
            print(f"building rows for {len(symbols)} symbols ...", flush=True)
            rows, ratios, cal = build_dataset(symbols, CACHE / f"{sha}_symbols")
            _save((rows, ratios, cal), rows_file)
        months = [str(m) for m in pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M")]
        print(f"  {len(rows):,} rows in {time.time() - t0:.0f}s; training {len(months)} monthly models ...", flush=True)
        preds = train_with_checkpoints(rows, months, CACHE / f"{sha}_months.pkl")
        _save((rows, preds, ratios, cal), cache_file)
        print(f"  done in {time.time() - t0:.0f}s; cached to {cache_file.name}", flush=True)

    panel = load_panel()
    spy = {p: spy_buy_hold(panel, *PERIODS[p]) for p in PERIODS}
    trades = M.select_trades(rows, preds)
    res = {p: evaluate(p, rows, preds, trades, ratios, cal, spy[p]) for p in PERIODS}
    for p in PERIODS:
        r = res[p]
        print(f"[{p}] CAGR {_pct(r['base'].metrics['cagr'])}  hold {_pct(r['hold'].metrics['cagr'])}  "
              f"x2 {_pct(r['double'].metrics['cagr'])}  no-cost {_pct(r['gross'].metrics['cagr'])}  "
              f"SPY {_pct(spy[p]['cagr'])}  IC {r['ic_mean']:+.3f}  trades/yr {r['base'].metrics['trades_per_year']:.0f}"
              f"  screen {'PASS' if r['screen']['passed'] else 'fail'}")

    trial_id = None
    logged = {(t["strategy"], t["code_version"]["strategy_source_sha256"]): t["trial_id"] for t in read_trials()}
    if (TRIAL_NAME, sha) in logged:
        trial_id = logged[(TRIAL_NAME, sha)]
        print(f"already logged as trial {trial_id}")
    elif args.log:
        results = {p: {"start": PERIODS[p][0], "end": PERIODS[p][1], **res[p]["base"].metrics} for p in PERIODS}
        passed = all(res[p]["screen"]["passed"] for p in PERIODS)
        lesson = "; ".join(
            f"{p}: {res[p]['base'].metrics['cagr']:+.1%}/yr after costs, {res[p]['gross'].metrics['cagr']:+.1%} "
            f"before, rank IC {res[p]['ic_mean']:+.3f}, top-10% predictions {res[p]['buckets']['top_10pct_mean']:+.3%} "
            f"to 15:55 vs a 0.12% round trip" for p in PERIODS)
        trial_id = log_trial_record(
            name=TRIAL_NAME, class_path="research.intraday.model.walk_forward",
            idea="Walk-forward XGBoost on 1-minute features (own returns 5-60 min, gap, VWAP distance, relative "
                 "volume, volatility, SPY/QQQ context) predicts the return to 15:55 at 11 times a day; trade above 0.25%.",
            params={"xgb": {k: v for k, v in M.XGB_PARAMS.items() if k != "n_jobs"},
                    "threshold": M.ENTRY_THRESHOLD, "min_train_months": M.MIN_TRAIN_MONTHS,
                    "target_clip": M.TARGET_CLIP, "decision_minutes": list(F.DECISION_MINUTES),
                    "features": F.FEATURE_COLUMNS},
            source_sha=sha, results=results,
            notes=("Intraday model trial (round 2) on 1-minute bars; research scored 2017-2019, validation "
                   "2020-2023. Screen " + ("PASSED" if passed else "failed") + "."),
            extra={"kind": "intraday", "round": "intraday_model_v1",
                   "screen": {p: res[p]["screen"] for p in PERIODS},
                   "hold_cagr": {p: res[p]["hold"].metrics["cagr"] for p in PERIODS},
                   "double_cost_cagr": {p: res[p]["double"].metrics["cagr"] for p in PERIODS},
                   "no_cost_cagr": {p: res[p]["gross"].metrics["cagr"] for p in PERIODS},
                   "spy_cagr": {p: spy[p]["cagr"] for p in PERIODS},
                   "rank_ic_mean": {p: res[p]["ic_mean"] for p in PERIODS},
                   "buckets": {p: res[p]["buckets"] for p in PERIODS}},
            hypothesis="Intraday price, volume and market context predict the return to the close well enough "
                       "to pay a 0.12% round trip.",
            lesson=lesson)
        print(f"logged as trial {trial_id}")
    write_report(res, spy, len(rows), trial_id)
    print(f"report -> {REPORT.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
