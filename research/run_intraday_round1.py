"""
Day-trading round 1 (research/intraday/PLAN.md, phase 3): the four fixed setups on 1-minute bars.

    python -m research.run_intraday_round1            # run, log 4 trials (skips ones already logged), write the report
    python -m research.run_intraday_round1 --no-log   # run and write the report without logging

Universe: research/intraday/universe_2016_alpaca.json (4 ETFs + the 100 most-traded stocks of January 2016).
Periods: research 2016-2019 (minute data starts in 2016), validation 2020-2023. The holdout stays locked.
Screen (fixed before any result; owner decisions 2026-12-05/06/07), in BOTH periods after costs:
  1. CAGR above buy-and-hold SPY and above 5%/yr;
  2. a profit in at least 3 of the 4 calendar years;
  3. CAGR above the exposure-matched intraday hold;
  4. CAGR above 5%/yr at double cost.
Report: research/trials/intraday_round1.md. No tuning afterwards: any change is a new trial.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import pandas as pd

from research.data.loader import load_panel
from research.data.minute import load_minute
from research.engine.backtest import run_backtest
from research.intraday import engine as E
from research.intraday.settings import FEE_BPS, INITIAL_CASH, SLIPPAGE_BPS
from research.intraday.setups import GapDownFade, IntradayMomentum, OpeningRangeBreakout, VWAPReversion
from research.strategies.buy_hold import BuyHold
from research.trials.log import _source_hash, log_trial, read_trials
from shared.universe import SURVIVORSHIP_NOTE

ROOT = Path(__file__).resolve().parent
UNIVERSE_FILE = ROOT / "intraday" / "universe_2016_alpaca.json"
REPORT = ROOT / "trials" / "intraday_round1.md"
PERIODS = {"research": ("2016-01-01", "2019-12-31"), "validation": ("2020-01-01", "2023-12-31")}
WARMUP_DAYS = 10            # calendar days loaded before a period so its first day has a previous close
MIN_CAGR = 0.05
MIN_POSITIVE_YEARS = 3
INFO_SYMBOLS = ["SPY", "QQQ"]
INFO_FEE_BPS, INFO_SLIPPAGE_BPS = 1.0, 1.0
# Corporate actions the split adjustment misses (they look like gaps). Only the gap fade reacts to them.
EVENT_DAYS = {("RTX", "2020-04-03"): "Carrier/Otis spin-off", ("UA", "2016-04-08"): "class C share distribution"}

SETUPS = [OpeningRangeBreakout(), GapDownFade(), VWAPReversion(), IntradayMomentum()]
IDEAS = {
    "orb": "Opening-range breakout: buy a close above the 09:30-10:00 high (10:00-15:00), stop below the range low, flat 15:55.",
    "gap_fade": "Gap-down fade: open >=2% below the previous close, buy after 5 minutes, exit at the gap fill, a further 2% fall, or 15:55.",
    "vwap_rev": "VWAP reversion: after 10:00 buy >=1% below the day's VWAP, exit back at VWAP, on a 1.5% stop, or 15:55.",
    "intraday_mom": "Intraday momentum (Gao, Han, Li & Zhou 2018): if previous close -> 10:00 is up, buy at 15:30, flat 15:55.",
}


def load_universe() -> tuple[list[str], dict]:
    data = json.loads(UNIVERSE_FILE.read_text(encoding="utf-8"))
    symbols = list(data["etfs"]) + [s["ticker_now"] for s in data["stocks"]]
    return symbols, data


def spy_buy_hold(panel, start: str, end: str) -> dict:
    r = run_backtest(BuyHold(), panel, start, end)
    year_end = r.equity.groupby(r.equity.index.year).last()
    base = pd.concat([pd.Series([INITIAL_CASH]), year_end.iloc[:-1]], ignore_index=True)
    yearly = {int(y): float(v / b - 1) for y, v, b in zip(year_end.index, year_end.values, base.values)}
    return {"cagr": r.metrics["cagr"], "max_drawdown": r.metrics["max_drawdown"], "yearly": yearly}


def run_period(symbols: list[str], start: str, end: str) -> dict:
    """Load one symbol at a time; return candidates per setup, hold ratios and the session index."""
    load_start = pd.Timestamp(start) - pd.Timedelta(days=WARMUP_DAYS)
    cal = E.session_days(load_minute("SPY", load_start, end))
    s_ts, e_ts = pd.Timestamp(start), pd.Timestamp(end)
    sessions = cal.index[(cal.index >= s_ts) & (cal.index <= e_ts)]
    cands = {st.name: [] for st in SETUPS}
    ratios: dict[str, pd.Series] = {}
    missing: list[str] = []
    for i, sym in enumerate(symbols, 1):
        try:
            bars = load_minute(sym, load_start, end)
        except FileNotFoundError:
            missing.append(sym)
            continue
        if bars.empty:
            missing.append(sym)
            continue
        for st in SETUPS:
            c = E.candidate_trades(st, sym, bars, cal)
            if not c.empty:
                cands[st.name].append(c[(c["date"] >= s_ts) & (c["date"] <= e_ts)])
        r = E.hold_ratios(bars, cal)
        ratios[sym] = r[(r.index >= s_ts) & (r.index <= e_ts)]
        del bars
        if i % 20 == 0:
            gc.collect()
            print(f"    {i}/{len(symbols)} symbols", flush=True)
    out = {}
    for name, frames in cands.items():
        frames = [f for f in frames if not f.empty]
        out[name] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=E._CANDIDATE_COLUMNS)
    return {"cands": out, "ratios": ratios, "sessions": sessions, "missing": missing}


def evaluate(name: str, cands: pd.DataFrame, ratios: dict, sessions, rank: list[str], start: str, end: str) -> dict:
    alloc = E.allocate(cands, rank)
    base = E.simulate(alloc, sessions, name=name)
    base.metrics = E.summarize(base, start, end)
    double = E.simulate(alloc, sessions, cost_multiplier=2.0, name=f"{name}_x2")
    double.metrics = E.summarize(double, start, end)
    gross = E.simulate(alloc, sessions, fee_bps=0.0, slippage_bps=0.0, name=f"{name}_no_cost")
    gross.metrics = E.summarize(gross, start, end)
    hold = E.exposure_matched_hold_from_ratios(alloc, ratios, sessions, base.metrics["avg_invested"],
                                               name=f"{name}_hold")
    hold.metrics = E.summarize(hold, start, end)
    info_c = cands[cands["symbol"].isin(INFO_SYMBOLS)] if not cands.empty else cands
    info = E.simulate(E.allocate(info_c, INFO_SYMBOLS), sessions, fee_bps=INFO_FEE_BPS,
                      slippage_bps=INFO_SLIPPAGE_BPS, name=f"{name}_spy_qqq")
    info.metrics = E.summarize(info, start, end)
    events = [f"{sym} {d}: {why}" for (sym, d), why in EVENT_DAYS.items()
              if not alloc.empty and ((alloc["symbol"] == sym) & (alloc["date"] == pd.Timestamp(d))).any()]
    return {"base": base, "double": double, "gross": gross, "hold": hold, "info": info, "candidates": int(len(cands)),
            "exit_reasons": alloc["reason"].value_counts().to_dict() if not alloc.empty else {},
            "event_day_trades": events}


def screen(r: dict, spy: dict) -> dict:
    m = r["base"].metrics
    checks = {
        "beats_spy_and_5pct": m["cagr"] > spy["cagr"] and m["cagr"] > MIN_CAGR,
        "profit_3_of_4_years": m["years_positive"] >= MIN_POSITIVE_YEARS,
        "beats_exposure_matched_hold": m["cagr"] > r["hold"].metrics["cagr"],
        "above_5pct_at_double_cost": r["double"].metrics["cagr"] > MIN_CAGR,
    }
    return {**checks, "passed": all(checks.values())}


def _pct(x: float) -> str:
    return f"{x:+.1%}"


def write_report(results: dict, spy: dict, missing: list[str], universe: dict, trial_ids: dict) -> None:
    L = ["# Day-trading round 1: four fixed setups on 1-minute bars", "",
         "Plan and rules: `research/intraday/PLAN.md` (fixed before any result). Runner: "
         "`python -m research.run_intraday_round1`.", "",
         f"Universe: {len(universe['etfs'])} ETFs + {len(universe['stocks'])} stocks, the most-traded S&P 500 members "
         f"of January 2016 (`research/intraday/universe_2016_alpaca.json`). Costs {FEE_BPS:g} bp fee + "
         f"{SLIPPAGE_BPS:g} bp slippage per side; 25% of the account per trade, at most 4 trades a day; flat by 15:55.", "",
         "Screen, in both periods: beat buy-and-hold SPY and 5%/yr; a profit in at least 3 of 4 years; beat the "
         "exposure-matched intraday hold (the same stocks held 09:30-15:55 every day at the setup's average "
         "invested share and costs); above 5%/yr at double cost.", ""]
    L += ["## Verdict", "", "| Setup | Trial | Research | Validation | Passes the screen |", "|---|---|---|---|---|"]
    for st in SETUPS:
        rr, vv = results[st.name]["research"], results[st.name]["validation"]
        ok = rr["screen"]["passed"] and vv["screen"]["passed"]
        L.append(f"| {st.name} | {trial_ids.get(st.name, '-')} | {_pct(rr['base'].metrics['cagr'])} | "
                 f"{_pct(vv['base'].metrics['cagr'])} | {'**yes**' if ok else 'no'} |")
    L += ["", f"Buy-and-hold SPY (daily engine, same costs): research {_pct(spy['research']['cagr'])}/yr, "
          f"validation {_pct(spy['validation']['cagr'])}/yr.", ""]
    for p in PERIODS:
        L += [f"## {p.capitalize()} ({PERIODS[p][0][:4]}-{PERIODS[p][1][:4]})", "",
              "| Setup | CAGR | Hold (timing benchmark) | Double cost | No cost (info) | SPY/QQQ at 1+1 bp (info) | "
              "Worst fall | Sharpe | Trades/yr | Win rate | Avg trade | Invested | Checks failed |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for st in SETUPS:
            r = results[st.name][p]
            m = r["base"].metrics
            failed = [k for k, v in r["screen"].items() if k != "passed" and not v]
            L.append(f"| {st.name} | {_pct(m['cagr'])} | {_pct(r['hold'].metrics['cagr'])} | "
                     f"{_pct(r['double'].metrics['cagr'])} | {_pct(r['gross'].metrics['cagr'])} | "
                     f"{_pct(r['info'].metrics['cagr'])} | "
                     f"{m['max_drawdown']:.1%} | {m['sharpe_rf0']:.2f} | {m['trades_per_year']:.0f} | "
                     f"{m['win_rate']:.0%} | {m['avg_trade_ret']:+.3%} | {m['avg_invested']:.0%} | "
                     f"{', '.join(failed) or '-'} |")
        years = sorted(spy[p]["yearly"])
        L += ["", "Calendar years:", "", "| Setup | " + " | ".join(str(y) for y in years) + " |",
              "|---|" + "---|" * len(years)]
        L.append("| SPY buy-and-hold | " + " | ".join(_pct(spy[p]["yearly"][y]) for y in years) + " |")
        for st in SETUPS:
            y = results[st.name][p]["base"].metrics["yearly"]
            L.append(f"| {st.name} | " + " | ".join(_pct(y.get(k, 0.0)) for k in years) + " |")
        L.append("")
        for st in SETUPS:
            r = results[st.name][p]
            L.append(f"- {st.name}: {r['candidates']} candidate signals; exits {r['exit_reasons']}"
                     + (f"; trades on corporate-action days: {r['event_day_trades']}" if r["event_day_trades"] else ""))
        L.append("")
    L += ["## Known limits", "",
          "- Fills at the next minute's open ignore queueing and partial fills; the double-cost column is the margin.",
          "- Minute bars are split-adjusted only: spin-offs, share-class distributions and dividends look like gaps "
          "(gap fade only; trades on known event days are listed above).",
          f"- Missing (no Alpaca data, reported not dropped): {', '.join(universe['missing']['tickers'])}"
          + (f"; no minute data in at least one period (acquired or delisted earlier, so they trade only "
             f"while they existed): {', '.join(missing)}" if missing else "") + ".",
          "- Universe correction before any result: DOW replaced HON (see `corrections` in the universe file).",
          "- Research covers 4 years (minute data starts in 2016), against 13 for the daily work.", "",
          "- This round's stock list is point-in-time (the most-traded S&P 500 members of January 2016, "
          "later failures and takeovers included where Alpaca has data), so the daily work's survivorship "
          "problem is much smaller here. The project-wide note follows.", "",
          f"_{SURVIVORSHIP_NOTE}_", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")


def _lesson(name: str, res: dict) -> str:
    """One-line, number-based lesson for the trial log (written from this run's own results)."""
    parts = []
    for p in PERIODS:
        m, g, h = res[p]["base"].metrics, res[p]["gross"].metrics, res[p]["hold"].metrics
        parts.append(f"{p}: {m['cagr']:+.1%}/yr after costs, {g['cagr']:+.1%} before costs, "
                     f"hold {h['cagr']:+.1%}, {m['trades_per_year']:.0f} trades/yr")
    rt = 2 * (FEE_BPS + SLIPPAGE_BPS) / 1e4
    drag = max(res[p]["base"].metrics["trades_per_year"] for p in PERIODS) * 0.25 * rt
    return (f"{name}: " + "; ".join(parts) + f". Costs: {rt:.2%} per round trip on 25% slots is about "
            f"{drag:.0%}/yr of the account at this trade count, far more than any edge before costs.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--no-log", action="store_true", help="don't append trials")
    args = ap.parse_args()

    symbols, universe = load_universe()
    rank = symbols                                   # ETFs first, then the January-2016 volume rank
    panel = load_panel()
    spy = {p: spy_buy_hold(panel, s, e) for p, (s, e) in PERIODS.items()}
    results = {st.name: {} for st in SETUPS}
    missing_all: set[str] = set()
    for p, (s, e) in PERIODS.items():
        print(f"[{p}] {s}..{e}: loading {len(symbols)} symbols one at a time", flush=True)
        run = run_period(symbols, s, e)
        missing_all |= set(run["missing"])
        for st in SETUPS:
            r = evaluate(st.name, run["cands"][st.name], run["ratios"], run["sessions"], rank, s, e)
            r["screen"] = screen(r, spy[p])
            results[st.name][p] = r
            print(f"  {st.name:13s} CAGR {_pct(r['base'].metrics['cagr'])}  hold {_pct(r['hold'].metrics['cagr'])}"
                  f"  x2 {_pct(r['double'].metrics['cagr'])}  SPY {_pct(spy[p]['cagr'])}"
                  f"  screen {'PASS' if r['screen']['passed'] else 'fail'}", flush=True)
        del run
        gc.collect()

    trial_ids: dict[str, int] = {}
    universe_sha = hashlib.sha256(UNIVERSE_FILE.read_bytes()).hexdigest()[:12]
    logged = {(t["strategy"], t["code_version"]["strategy_source_sha256"]): t["trial_id"] for t in read_trials()}
    for st in SETUPS:
        key = (st.name, _source_hash(type(st)))
        if key in logged:
            trial_ids[st.name] = logged[key]
            print(f"  {st.name}: already logged as trial {logged[key]} (same source); not logged again")
            continue
        if args.no_log:
            continue
        res = {p: {"start": PERIODS[p][0], "end": PERIODS[p][1], **results[st.name][p]["base"].metrics}
               for p in PERIODS}
        extra = {"kind": "intraday", "round": "intraday_round1", "universe_sha256": universe_sha,
                 "engine": "research/intraday/engine.py",
                 "screen": {p: results[st.name][p]["screen"] for p in PERIODS},
                 "hold_cagr": {p: results[st.name][p]["hold"].metrics["cagr"] for p in PERIODS},
                 "double_cost_cagr": {p: results[st.name][p]["double"].metrics["cagr"] for p in PERIODS},
                 "no_cost_cagr": {p: results[st.name][p]["gross"].metrics["cagr"] for p in PERIODS},
                 "spy_qqq_1bp_info_cagr": {p: results[st.name][p]["info"].metrics["cagr"] for p in PERIODS},
                 "spy_cagr": {p: spy[p]["cagr"] for p in PERIODS},
                 "exit_reasons": {p: results[st.name][p]["exit_reasons"] for p in PERIODS},
                 "event_day_trades": {p: results[st.name][p]["event_day_trades"] for p in PERIODS},
                 "missing_symbols": sorted(missing_all) + list(universe["missing"]["tickers"])}
        passed = all(results[st.name][p]["screen"]["passed"] for p in PERIODS)
        trial_ids[st.name] = log_trial(
            st, idea=IDEAS[st.name], results=res, extra=extra,
            notes=("Intraday trial on 1-minute bars; research period here is 2016-2019 (minute data starts "
                   "2016), not the daily 2007-2019. Screen " + ("PASSED" if passed else "failed") + "."),
            hypothesis="A well-known day-trading setup adds return beyond holding the same stocks intraday, after costs.",
            lesson=_lesson(st.name, results[st.name]))
        print(f"  {st.name}: logged as trial {trial_ids[st.name]}")
    write_report(results, spy, sorted(missing_all), universe, trial_ids)
    print(f"report -> {REPORT.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
