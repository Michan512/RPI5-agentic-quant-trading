"""
What the research agent knows (RD-Agent's "knowledge base", kept simple).

  system_brief()   stable: goal, rules, interface, universe, worked examples, mistakes
                   checklist. Cached by the model API, since it rarely changes.
  research_state() changes every idea: benchmark numbers and every past trial with its
                   hypothesis, results and lesson (from the trial log).

Never included: holdout data, gate 1 reports, the gate log, promotion outcomes
(proposal: the agent can never "see holdout results").
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from research.data.loader import data_version, load_panel
from research.data.splits import PERIODS
from research.engine import settings as S
from research.gates import thresholds as T
from research.agent import config
from research.trials.log import read_trials
from shared.limits import MAX_WEIGHT_STOCK
from shared.universe import ETF_ROLES, REFERENCE_NOTES, REFERENCE_ROLES, SECTOR_ETFS, STOCKS, SURVIVORSHIP_NOTE

STATE_DIR = Path(__file__).resolve().parent / "state"
REPO = Path(__file__).resolve().parents[2]
BENCH_NAMES = ("buy_hold_index", "sixty_forty", "equal_weight_universe", "trend_sma200", "momentum_12_1",
               "low_vol_252")


def benchmarks() -> dict:
    """Research/validation metrics of the benchmarks (trusted code, run on the host). Cached per data version."""
    cache = STATE_DIR / "benchmarks.json"
    ver = data_version()
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("data_version") == ver:
            return c["bench"]
    from research.engine.backtest import run_backtest
    from research.strategies import BENCHMARKS

    panel = load_panel()
    bench = {p: {n: run_backtest(BENCHMARKS[n](), panel, s, e).metrics for n in BENCH_NAMES}
             for p, (s, e) in PERIODS.items()}
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"data_version": ver, "bench": bench}, default=float))
    return bench


def _deep_benchmarks() -> dict | None:
    """1962-2005 benchmarks (report only), cached by deep-history files_sha1. Never raises."""
    try:
        from research.data import deep_history
        from research.engine.backtest import run_backtest
        from research.strategies import BENCHMARKS

        sha1 = deep_history.files_sha1()
        cache = STATE_DIR / "deep_benchmarks.json"
        if cache.exists():
            c = json.loads(cache.read_text(encoding="utf-8"))
            if c.get("files_sha1") == sha1:
                return c["bench"]
        panel = deep_history.build_panel()
        bench = {
            n: run_backtest(BENCHMARKS[n](), panel, *deep_history.DEEP_PERIOD).metrics
            for n in ("buy_hold_index", "trend_sma200")
        }
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"files_sha1": sha1, "bench": bench}, default=float), encoding="utf-8")
        return bench
    except Exception:
        return None


def _example(module_name: str) -> str:
    import importlib

    return inspect.getsource(importlib.import_module(module_name))


def _mistakes_checklist() -> str:
    rows = []
    for line in (REPO / "research" / "MISTAKES.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and cells[0].isdigit():
            rows.append(f"- {cells[3]}")
    return "\n".join(rows)


def _stock_goal() -> str:
    if not config.ALLOW_SINGLE_STOCKS:
        return ("Use ETFs only (sector ETFs and the broad ETFs by role): single stocks are off limits (owner rule), "
                "because the only stock list available is survivor-biased (today's winners), so stock results "
                "can't be trusted.")
    return ("A rule that holds single stocks must also beat a passive\n"
            "mix with its own average stock share spread equally over STOCKS plus its average other holdings (the stock\n"
            "list is survivor-biased, so picking and timing must add something).")


FOCUS_TEXT = {
    "spy_timing": """
CURRENT FOCUS (owner, 2026-12-02): SPY TIMING
The core holding is etf("broad_index"). Propose a rule that decides when to hold it, when to step out,
and when to buy back in, using signals from its price, trend, volatility, drawdown or other ETFs' behaviour.
While out of it, the rule may hold other universe ETFs it finds attractive (bonds, gold, sectors, ...),
or cash if none qualify. Decide at a slow pace: use rebalance "weekly" or "monthly", not "daily". Buying and
selling within days adds cost and noise, not edge (owner). Your research sessions improve the rule; the
code alone makes each keep-or-sell call from the data it sees. Use what you know from news, reports and
papers to form the hypothesis, but the rule must work from prices alone, with no dates or events hard-coded.
Design for the practical limits below: turnover cap, at most 30% change per day
live (a full exit takes about 4 days), and costs on every trade. Past timing rules here (trend_sma200,
vol_target_15) cut the worst falls but lagged buy-and-hold in validation: the bar is to beat plain
buy-and-hold after costs, not just to fall less. These ideas will likely count as one idea family
(at most 2 holdout attempts a quarter), so propose only timing rules you actually believe in.
LESSONS FROM 21 PAST TIMING TRIALS (2026-12-22): most were variants of one idea, a trend or stop exit, and
reshaping that exit signal is exhausted: do not propose another. They avoided 2008 but not the fast 2020 crash
and rebound, and the validation years hold no slow bear market. In 2022 bonds fell with stocks, so moving into
bonds did not protect. Holding bonds or cash part of the time drags return below buy-and-hold in long rising
markets, which is why most of them lagged it. A rule must stay fully in stocks while markets rise. The harness
compares each rule only with buy-and-hold, the logged benchmarks and the 1962-2005 deep history; it runs no
custom control, so claim nothing that needs one.
""",
}


def _focus() -> str:
    focus = config.RESEARCH_FOCUS
    if not focus:
        return ""
    if focus not in FOCUS_TEXT:
        raise ValueError(f"unknown RESEARCH_FOCUS {focus!r}; known: {sorted(FOCUS_TEXT)}")
    return FOCUS_TEXT[focus]


def _stock_universe() -> str:
    return f"STOCKS = {list(STOCKS)}\n" if config.ALLOW_SINGLE_STOCKS else ""


def _universe_imports() -> str:
    return "STOCKS, SECTOR_ETFS, etf, etfs, ref" if config.ALLOW_SINGLE_STOCKS else "SECTOR_ETFS, etf, etfs, ref"


def system_brief() -> str:
    (rs, re_), (vs, ve) = PERIODS["research"], PERIODS["validation"]
    roles = "\n".join(f"  etf({r!r}) -> {t}" for r, t in ETF_ROLES.items())
    refs = "\n".join(f"  ref({r!r}) -> {t}: {REFERENCE_NOTES[r]}" for r, t in REFERENCE_ROLES.items())
    return f"""You are the quant researcher of a small, long-only US trading system. You research and write
trading strategies as Python code. You never place trades: code that passes fixed checks, independent
reviewers and months of paper trading is run by a separate machine inside a fixed risk layer.

GOAL
Find a rule that, after all costs, beats buy-and-hold of the broad US index ETF AND earns more than 5% a year,
with a worst fall no deeper than buy-and-hold's. {_stock_goal()} Simple, robust, economically motivated rules beat clever
curve-fits. Every backtest you run is counted, and the more you try, the higher the statistical bar for the
final test (deflated Sharpe ratio), so propose ideas you actually believe in, not small parameter tweaks.
{_focus()}
DATA YOU SEE
Daily prices (open/high/low/close/volume, split- and dividend-adjusted) from 2006.
Research period {rs.date()} to {re_.date()}, validation period {vs.date()} to {ve.date()}.
A later holdout period exists; you never see it. Results on it decide promotion.
Caveat: {SURVIVORSHIP_NOTE}

FIXED RULES (enforced by the engine and checks; you can't change them)
- Long only. Weights per ticker, each >= 0, summing to <= 1 (the rest is cash at 0%).
- Single stocks and sector ETFs: at most {MAX_WEIGHT_STOCK:.0%} each. Broad asset-class ETFs: up to 100%.
- Signal at the close of day T, fills at the next open. Costs on every trade: {S.FEE_BPS} bp fee +
  {S.SLIPPAGE_BPS} bp slippage per side.
- Rebalance frequency is one of "daily", "weekly", "monthly", "once"; between rebalances holdings drift.
- Turnover above {T.MAX_TURNOVER_ONE_WAY_PER_YEAR:.0%} a year (one-way) is rejected. Live, at most 30% of the portfolio can change per day,
  so a full switch takes about 4 days: whipsaw rules suffer.
- Rules over the universe only: never write a ticker as a string. Use the names below.

THE UNIVERSE (from shared.universe)
{_stock_universe()}SECTOR_ETFS = {list(SECTOR_ETFS)}
Broad ETFs by role:
{roles}
Helpers: etf(role) -> ticker; etfs(role1, role2, ...) -> list of tickers.
Data-only series (signals, never tradable; NaN before they start; same holdout lock as prices):
{refs}
Read them with data.close[ref("vix")] etc. A weight on them is rejected.

CODE CONTRACT
One Python module with exactly one class that subclasses shared.strategy.Strategy:
    name = "snake_case_name"      (unique, 3-41 chars)
    rebalance = "monthly"         (or "weekly", "daily", "once" = buy at the start and hold)
    def params(self) -> dict      (optional: settings to record)
    def target_weights(self, data) -> pd.Series   (index = tickers, values = weights; empty = all cash)
`data` is a PriceView cut at today's close: data.close, data.open (DataFrames: dates x tickers),
data.field("high"/"low"/"volume"), data.dates, data.asof (today), data.symbols().
Missing prices are NaN (e.g. before a listing): handle them.
Allowed imports only: pandas, numpy, math, statistics, typing, dataclasses, __future__,
shared.strategy (Strategy, PriceView), shared.universe ({_universe_imports()}), shared.positions (track_position).
Not allowed: files, network, os/sys, print, getattr/eval/exec, dunder or private attributes, assigning
attributes on anything but self, code running at import time, ticker strings. Instances may be created
fresh at any time, so keep no state between calls that changes the answer; recompute from `data`.
The answer for day T must depend only on data up to T (a look-ahead test scrambles future prices).

Selling rules that depend on what you paid: shared.positions.track_position(close, enter, exit=None, *,
take_profit=None, stop_loss=None, trailing_stop=None, cooldown_days=0, rearm=True, lookback=378) replays
your own simulated entries over the last `lookback` trading days (max 500; it starts flat at the start of
that window, so live and backtest agree) and returns a DataFrame by date with in_position, entry_date,
entry_price, return_since_entry, peak_since_entry, drawdown_from_peak, days_held, exit_reason.
Thresholds are fractions (0.2 = 20%). Use it for take-profit, stop-loss and trailing-stop rules; never
hard-code price levels.

WORKED EXAMPLES (existing strategies)
```python
{_example("research.strategies.trend")}
```
```python
{_example("research.strategies.vol_target")}
```

REVIEWERS WILL CHECK (mistakes made before in this project)
{_mistakes_checklist()}

HOW TO ANSWER
Reply in exactly this format, nothing else:
<hypothesis>Why this should work: the economic reason or behavioural effect, and what result would prove it
wrong. 2-5 sentences.</hypothesis>
<code>
```python
...the complete module...
```
</code>"""


def _fmt(m: dict) -> str:
    out = f"CAGR {m['cagr']:+.1%}, worst fall {m['max_drawdown']:.1%}, Sharpe {m['sharpe_rf0']:.2f}"
    if "turnover_one_way_per_year" in m:
        out += f", turnover {m['turnover_one_way_per_year']:.0%}/yr"
    elif "trades_per_year" in m:                       # intraday trials (1-minute bars) have no turnover
        out += f", {m['trades_per_year']:.0f} trades/yr"
    return out


def research_state(max_trials: int = 60) -> str:
    bench = benchmarks()
    lines = ["BENCHMARKS (same costs and fills)"]
    for n in BENCH_NAMES:
        lines.append(f"- {n}: research {_fmt(bench['research'][n])}; validation {_fmt(bench['validation'][n])}")
    deep_bench = _deep_benchmarks()
    if deep_bench:
        lines += ["", "DEEP HISTORY BENCHMARKS (1962-2005, report only)"]
        for n in ("buy_hold_index", "trend_sma200"):
            if n in deep_bench:
                lines.append(f"- {n}: {_fmt(deep_bench[n])}")
    trials = read_trials()
    lines += ["", f"ALL PAST TRIALS ({len(trials)} so far; every one counts against the final test)"]
    for t in trials[-max_trials:]:
        r = t.get("results", {})
        res = "; ".join(f"{p} {_fmt(r[p])}" for p in PERIODS if p in r)
        kind = (t.get("extra") or {}).get("kind")
        tag = {"intraday": " [day trading on 1-minute bars, 2016-2023]",
               "design": " [design-set candidate, pre-2006 data; no 2007-2023 results]",
               "stocks_xs": " [stock-selection trial, 2017-2023 windows, separate universe]"}.get(kind, "")
        lines.append(f"#{t['trial_id']} {t['strategy']} ({t.get('author', 'human')}){tag}: {res}")
        deep_line = (t.get("extra") or {}).get("deep_line")
        if deep_line:
            lines.append(f"   deep: {deep_line}")
        if t.get("hypothesis") or t.get("idea"):
            lines.append(f"   hypothesis: {t.get('hypothesis') or t.get('idea')}")
        if t.get("lesson"):
            lines.append(f"   lesson: {t['lesson']}")
    capped = capped_families()
    if capped:
        lines += ["", f"FINAL-TEST BUDGET: each idea family gets {T.FAMILY_MAX_ATTEMPTS_PER_QUARTER} final-test "
                      f"attempts per quarter. Used up this quarter (until {capped[0]['until']}):"]
        for fam in capped:
            lines.append(f"- the family of {', '.join(fam['strategies'])}: any rule whose returns above the "
                         f"index move like theirs will be logged but can't take the final test yet")
        lines.append("Spend this session on different ideas. (Final-test results are never shown.)")
    return "\n".join(lines)


def capped_families(attempts_log: Path | None = None, today=None) -> list[dict]:
    """Idea families that used their holdout attempts this quarter (owner rule 2026-11-29).
    Reveals only that the attempt budget is used, never any result."""
    from datetime import datetime, timezone

    from research.agent import pipeline

    log = attempts_log if attempts_log is not None else pipeline.ATTEMPTS
    if not log.exists() or T.FAMILY_EXCESS_CORR is None:
        return []
    today = today or datetime.now(timezone.utc)
    quarter = pipeline._quarter(today)
    rows = [r for r in map(json.loads, (l for l in log.read_text().splitlines() if l.strip()))
            if r.get("quarter") == quarter]
    q = (today.month - 1) // 3
    until = f"{today.year + (q == 3)}-{(q + 1) % 4 * 3 + 1:02d}-01"
    out, seen = [], set()
    for i, r in enumerate(rows):
        if i in seen:
            continue
        group = [j for j, o in enumerate(rows)
                 if j == i or pipeline._excess_corr(r.get("excess") or {}, o.get("excess") or {})
                 >= T.FAMILY_EXCESS_CORR]
        seen.update(group)
        if len(group) >= T.FAMILY_MAX_ATTEMPTS_PER_QUARTER:
            out.append({"strategies": [rows[j]["strategy"] for j in group], "until": until})
    return out
