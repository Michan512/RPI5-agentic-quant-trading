"""
Overfitting report for the whole search: probability of backtest overfitting (PBO, by CSCV)
over every logged trial.

Each trial's daily returns are rebuilt exactly as its trial was run, on research +
validation only (the holdout stays locked):
  - trials of project code (research.strategies.*) run here, with the engine;
  - agent-written trials run ONLY in the Docker sandbox (from the source stored in the
    trial log), the same "research" job a session uses.
A trial whose code no longer matches the logged hash is flagged. Returns are cached
under research/trials/runs/ (gitignored) by trial id + source hash.

This re-describes logged trials; it adds no trial and changes no gate. PBO is a report,
not a gate check: making it one needs the owner.

Usage (from the repo root):
    python -m research.run_overfit              # needs Docker (WSL) for the agent trials
    python -m research.run_overfit --blocks 12
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import pandas as pd

from research.data.loader import load_panel
from research.data.splits import PERIODS
from research.engine import overfit as O
from research.engine.backtest import run_backtest
from research.strategies.matched_mix import average_weights, stock_share
from research.trials.log import _source_hash, read_trials
from shared.universe import SURVIVORSHIP_NOTE, etf

TRIALS_DIR = Path(__file__).resolve().parent / "trials"
CACHE = TRIALS_DIR / "runs" / "trial_returns"
STOCK_SHARE_ETF_ONLY = 0.01
# Rebuilt last (its yearly walk-forward retraining takes a long time); --skip-slow leaves it out.
SLOW = {"research.strategies.xgb_candidate.XGBCandidate"}


def _excess(equity: pd.Series, spy: pd.Series) -> dict:
    ex = (equity.pct_change() - spy.reindex(equity.index)).dropna()
    return {str(d.date()): round(float(v), 6) for d, v in ex.items()}


def _run_local(trial: dict, panel, spy: pd.Series) -> dict:
    mod, cls_name = trial["class"].rsplit(".", 1)
    cls = getattr(importlib.import_module(mod), cls_name)
    excess, avg = {}, {}
    for p, (s, e) in PERIODS.items():
        start = max(pd.Timestamp(s), pd.Timestamp(trial["results"][p]["start"]))   # e.g. XGB starts 2010
        r = run_backtest(cls(), panel, start, e)           # project trials were logged with defaults
        excess.update(_excess(r.equity, spy))
        avg[p] = average_weights(r.weights)
    return {"ok": True, "excess_returns": excess, "avg_weights": avg,
            "source_matches_log": _source_hash(cls) == trial["code_version"]["strategy_source_sha256"]}


def _run_sandboxed(trial: dict) -> dict:
    from research.agent import sandbox
    from research.agent.checks import check_source
    from research.gates.sandbox_export import research_snapshot

    src = trial["extra"]["source"]
    r = sandbox.run_job("research", src, research_snapshot())
    if r.get("ok"):
        r["source_matches_log"] = check_source(src).source_sha == trial["code_version"]["strategy_source_sha256"]
    return r


def trial_returns(trial: dict, panel, spy: pd.Series, refresh: bool = False) -> dict:
    sha = trial["code_version"]["strategy_source_sha256"]
    path = CACHE / f"{trial['trial_id']:03d}_{sha}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    agent = trial["class"].startswith("agent:")
    r = _run_sandboxed(trial) if agent else _run_local(trial, panel, spy)
    if not r.get("ok"):
        return {"ok": False, "error": f"{r.get('stage', '')}: {str(r.get('error', ''))[:300]}"}
    out = {"ok": True, "trial_id": trial["trial_id"], "strategy": trial["strategy"], "agent": agent,
           "source_matches_log": r["source_matches_log"],
           "stock_share": max(stock_share(w) for w in r["avg_weights"].values()),
           "excess_returns": r["excess_returns"]}
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def collect(refresh: bool = False, panel=None, skip_slow: bool = False) -> tuple[dict, pd.Series, list[str]]:
    panel = panel or load_panel()
    spy = panel["close"][etf("broad_index")].pct_change()
    got, problems = {}, []
    for t in sorted(read_trials(), key=lambda t: t["class"] in SLOW):
        label = f"#{t['trial_id']} {t['strategy']}"
        if t.get("extra", {}).get("kind") == "intraday":
            problems.append(f"{label}: intraday trial (1-minute bars, 2016-2023, own engine); not part of PBO")
            continue
        if t.get("extra", {}).get("kind") == "design":
            problems.append(f"{label}: design-set candidate (pre-2006 data, no 2007-2023 results); not part of PBO")
            continue
        if t.get("extra", {}).get("kind") == "stocks_xs":
            problems.append(f"{label}: stock-selection trial (separate universe, own engine); not part of PBO")
            continue
        cached = (CACHE / f"{t['trial_id']:03d}_{t['code_version']['strategy_source_sha256']}.json").exists()
        if skip_slow and t["class"] in SLOW and not (cached and not refresh):
            problems.append(f"{label}: skipped (slow to rebuild; run without --skip-slow to include it)")
            continue
        print(f"  {label} ...", flush=True)
        try:
            r = trial_returns(t, panel, spy, refresh)
        except Exception as exc:                       # report, don't hide
            r = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if not r.get("ok"):
            problems.append(f"{label}: not rebuilt ({r['error']})")
            continue
        if not r["source_matches_log"]:
            problems.append(f"{label}: code changed since the trial was logged; current code used")
        got[t["trial_id"]] = r
    return got, spy, problems


def returns_matrix(got: dict, spy: pd.Series, ids) -> tuple[pd.DataFrame, pd.Series]:
    """Daily strategy returns (excess + SPY) on the dates every chosen trial covers."""
    cols = {f"#{i} {got[i]['strategy']}": pd.Series(got[i]["excess_returns"], dtype=float) for i in ids}
    df = pd.DataFrame(cols)
    df.index = pd.to_datetime(df.index)
    df = df.dropna().sort_index()
    b = spy.reindex(df.index)
    return df.add(b, axis=0), b


def analyse(got: dict, spy: pd.Series, n_blocks: int = 16) -> dict:
    full = [i for i, r in got.items() if min(r["excess_returns"]) < "2008-01-01"]
    sets = {
        "all_trials_2007": ("All trials covering 2007–2023", full),
        "all_trials_2010": ("All trials incl. late starters, 2010–2023", list(got)),
        "agent_only": ("Agent-written trials only (2007–2023)", [i for i in full if got[i]["agent"]]),
        "etf_only": ("Trials holding no single stocks (2007–2023)",
                     [i for i in full if got[i]["stock_share"] < STOCK_SHARE_ETF_ONLY]),
    }
    out = {}
    for key, (label, ids) in sets.items():
        if len(ids) < 2:
            out[key] = {"label": label, "skipped": f"only {len(ids)} trial(s)"}
            continue
        X, b = returns_matrix(got, spy, ids)
        out[key] = {"label": label, "trials": sorted(ids), **O.cscv(X, n_blocks, bench=b)}
    return out


def to_markdown(res: dict, problems: list[str]) -> str:
    pct = lambda x: f"{x:.0%}"
    L = [
        "# Overfitting check: probability of backtest overfitting (PBO)",
        "",
        "Generated by `python -m research.run_overfit`. Every logged trial's daily returns, rebuilt "
        "on research + validation only (holdout locked; agent code run only in the sandbox). "
        "CSCV (Bailey et al. 2015): the history is cut into equal blocks; for every half/half split "
        "the trial with the best Sharpe on one half is checked against all trials on the other half.",
        "",
        "**How to read PBO:** the share of splits where the past winner came out at or below the median "
        "trial on unseen data. Near 0% = rankings carry over; 50% = picking the best is like picking at "
        "random; above 50% = past winners tend to fade.",
        "",
        f"**Caveat:** {SURVIVORSHIP_NOTE} A bias that holds in every period (like this one) carries "
        "over between halves, so it makes PBO look *better*, not worse. The ETF-only row avoids it.",
        "",
        "Not trials, and not a gate check (that needs the owner).",
        "",
        "| Set | Trials | Period | PBO | Pick's Sharpe: chosen half -> other half | Other half, all trials (median) | Pick beats SPY (return) | Pick's excess over SPY/yr (median) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in res.values():
        if "skipped" in r:
            L.append(f"| {r['label']} | — | — | skipped: {r['skipped']} | | | | |")
            continue
        L.append(f"| {r['label']} | {r['n_strategies']} | {r['start'][:4]}–{r['end'][:4]} | **{pct(r['pbo'])}** | "
                 f"{r['median_sharpe_is_pick']:.2f} -> {r['median_sharpe_oos_pick']:.2f} | "
                 f"{r['median_sharpe_oos_all']:.2f} | {pct(r['prob_pick_beats_bench_return'])} | "
                 f"{r['median_excess_return_oos_pick']:+.1%} |")
    L += ["", "## Which trial gets picked", ""]
    for r in res.values():
        if "skipped" in r:
            continue
        top = sorted(r["picked"].items(), key=lambda kv: -kv[1])[:4]
        L.append(f"- **{r['label']}** ({r['n_splits']:,} splits of {r['n_blocks']} blocks): "
                 + ", ".join(f"{k} {pct(v)}" for k, v in top))
    if problems:
        L += ["", "## Notes on the rebuild", ""] + [f"- {p}" for p in problems]
    return "\n".join(L) + "\n"


def write_reports(res: dict, problems: list[str]) -> str:
    (TRIALS_DIR / "overfit.json").write_text(json.dumps({"results": res, "notes": problems}, indent=1))
    md = to_markdown(res, problems)
    (TRIALS_DIR / "overfit.md").write_text(md, encoding="utf-8")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--blocks", type=int, default=16, help="even number of blocks (default 16)")
    ap.add_argument("--refresh", action="store_true", help="rebuild cached trial returns")
    ap.add_argument("--skip-slow", action="store_true", help="leave out the XGB trial unless already cached")
    args = ap.parse_args()
    print("Rebuilding trial returns (cached after the first run):")
    got, spy, problems = collect(args.refresh, skip_slow=args.skip_slow)
    res = analyse(got, spy, args.blocks)
    print(write_reports(res, problems))


if __name__ == "__main__":
    main()
