"""
Round 3 post-mortem numbers (research/intraday/IN_PLAY_POSTMORTEM.md).

    python -m research.run_in_play_postmortem [nasdaqtraded.txt]

Digging uses the research period (2017-2019) only, as IN_PLAY_PLAN.md requires.
The ETF share is a plain count for both periods (the plan says it is reported).
ETFs are flagged from Nasdaq Trader's symbol directory (nasdaqtraded.txt, ETF column,
downloaded 2026-12-13), which lists current symbols only, so delisted ETFs/ETNs
(e.g. TVIX) are not flagged and the share is a lower bound. Prints only; logs nothing.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from research.run_in_play_model import CACHE, _source_sha, evaluate_period
from research.run_intraday_model import PERIODS, spy_buy_hold
from research.data.in_play import load_quotes, load_etf_symbols, IN_PLAY_DIR
from research.data.loader import load_panel
from research.intraday import in_play as IP

etf = load_etf_symbols(Path(sys.argv[1])) if len(sys.argv) > 1 else load_etf_symbols()
rows, preds, cal = pd.read_pickle(CACHE / f"{_source_sha()}.pkl")
quotes = load_quotes(IN_PLAY_DIR)
spy = {p: spy_buy_hold(load_panel(), *PERIODS[p]) for p in PERIODS}
rows["is_etf"] = rows["symbol"].astype(str).isin(etf)

for p in PERIODS:
    s, e = (pd.Timestamp(x) for x in PERIODS[p])
    m = (rows["date"] >= s) & (rows["date"] <= e)
    print(f"ETF share {p}: top50 rows {rows.loc[m,'is_etf'].mean():.1%}, top20 rows {rows.loc[m & (rows['rank']<=20),'is_etf'].mean():.1%}")

s, e = (pd.Timestamp(x) for x in PERIODS["research"])
R = rows.loc[(rows["date"] >= s) & (rows["date"] <= e) & (rows["rank"] <= 20)].copy()
for ver, hhmm in IP.VERSIONS.items():
    print(f"\n===== {ver} (research only) =====")
    res = evaluate_period(ver, hhmm, "research", rows, preds[ver], quotes, cal, spy["research"])
    t = res["gross"].trades.copy()
    tb = res["base"].trades
    t["net"] = tb["ret"].values
    t["year"] = t["date"].dt.year
    t["etf"] = t["symbol"].astype(str).isin(etf)
    t["cost_rt_bp"] = t["entry_cost_bps"] + t["exit_cost_bps"]
    print(f"trades {len(t)}, ETF share of trades {t['etf'].mean():.1%}")
    print("avg round-trip cost (bp):", round(t["cost_rt_bp"].mean(), 1), " of which spread above 5bp:", round((t["entry_cost_bps"]-6).mean(), 1))
    print("per year: gross avg, net avg, n")
    print(t.groupby("year").agg(gross=("ret", "mean"), net=("net", "mean"), n=("ret", "size")).round(4))
    print("by ETF flag:")
    print(t.groupby("etf").agg(gross=("ret", "mean"), net=("net", "mean"), n=("ret", "size")).round(4))
    t["hs_bucket"] = pd.cut(t["half_spread_bps"], [-1, 5, 10, 20, 1e9], labels=["<=5", "5-10", "10-20", ">20"])
    print("by half-spread bucket:")
    print(t.groupby("hs_bucket", observed=True).agg(gross=("ret", "mean"), net=("net", "mean"), n=("ret", "size")).round(4))
    t["pred_bucket"] = pd.qcut(t["pred"], 4, labels=["q1 low", "q2", "q3", "q4 high"])
    print("traded picks by prediction quartile:")
    print(t.groupby("pred_bucket", observed=True).agg(gross=("ret", "mean"), net=("net", "mean"), n=("ret", "size")).round(4))
    tg = f"target_{hhmm}"
    r = R.loc[np.isfinite(R[tg])].copy()
    r["pred"] = preds[ver].reindex(r.index)
    r = r.loc[np.isfinite(r["pred"])]
    r["dec"] = pd.qcut(r["pred"], 10, labels=False) + 1
    print("all rank<=20 candidates, mean return to 15:55 by prediction decile (1=lowest):")
    print(r.groupby("dec")[tg].mean().round(4).to_string())
    print("share of candidates with pred > 0.25%:", round((r["pred"] > IP.ENTRY_THRESHOLD).mean(), 3))
    print("candidate mean return by gap sign:", r.groupby(np.sign(r["gap"]))[tg].mean().round(4).to_dict())
    print("candidate mean return by year:", r.groupby(r["date"].dt.year)[tg].mean().round(4).to_dict())
    ic = r.groupby(r["date"].dt.to_period("M")).apply(lambda g: g["pred"].rank().corr(g[tg].rank()))
    print("monthly IC by year:", ic.groupby(ic.index.year).mean().round(3).to_dict())
    best = t.nlargest(10, "ret")[["date", "symbol", "ret", "pred"]]
    print("10 best trades:\n", best.to_string(index=False))
