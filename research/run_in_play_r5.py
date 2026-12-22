"""
Day-trading model on stocks in play (round 5, long + short): two-step runner.

    python -m research.run_in_play_r5 picks
    python -m research.run_in_play_r5 score [--log]

Step 1 (`picks`) loads the cached round 3 rows, attaches 09:36 spread features
from combined quotes, computes causal daily shortability flags and minute-bar
flags, trains the walk-forward XGBoost model on 2017-01..2023-12 with per-month
checkpoints, caches the result, and writes picks.csv and picks_to_fetch.csv.
It never computes or prints any return, P&L, correlation, or target statistic.

Step 2 (`score`) loads the cached predictions and quotes, runs the screen and
diagnostics, writes research/trials/in_play_r5.md, and with --log records the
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

from research.data import in_play_r5 as data_r5
from research.data.in_play import IN_PLAY_DIR, load_daily, load_etf_symbols
from research.data.in_play_r5 import load_quotes_r5, scan_minutes
from research.data.loader import load_panel
from research.intraday import engine as E
from research.intraday import in_play as IP
from research.intraday import in_play_r4 as R4
from research.intraday import in_play_r5 as R5
from research.intraday.model import rank_ic_by_month
from research.intraday.settings import FEE_BPS, SLIPPAGE_BPS, SLOT_FRACTION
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
REPORT = ROOT / "trials" / "in_play_r5.md"
POSTMORTEM = ROOT / "intraday" / "IN_PLAY_R5_POSTMORTEM.md"
CACHE = ROOT / "trials" / "runs" / "in_play_r5"
R3_ROWS = ROOT / "trials" / "runs" / "in_play_model" / "0f85cb5198d7_rows.pkl"
DATA_R4 = IN_PLAY_DIR / "r4"
FIRST_MONTH = "2017-01"
LAST_MONTH = "2023-12"
DAILY_COLS = ["symbol", "date", "close", "volume", "adj_low", "adj_close"]
SCAN_COLS = ["n_early", "low_early", "low_late", "stop_minute", "stop_fill"]
FLAG_COLS = ["adv20", "ssr_prior", "prev_adj_close"]


def _source_sha() -> str:
    h = hashlib.sha256()
    for mod in (R5, data_r5):
        h.update(Path(mod.__file__).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def _filter_counts(rows: pd.DataFrame) -> dict[str, int]:
    """Count rank <= 20 rows removed by each shortability filter."""
    if rows.empty:
        return {
            "total_rows": 0,
            "fail_spread": 0,
            "fail_adv20": 0,
            "fail_ssr_prior": 0,
            "fail_prev_close": 0,
            "fail_no_early": 0,
            "fail_early_ssr": 0,
            "short_ok": 0,
            "late_ssr_among_ok": 0,
        }

    sub = rows.loc[rows["rank"] <= IP.TRADE_TOP]
    hs = pd.to_numeric(sub["half_spread_0936"], errors="coerce").to_numpy(dtype=np.float64)
    adv20 = pd.to_numeric(sub["adv20"], errors="coerce").to_numpy(dtype=np.float64)
    ssr_prior = sub["ssr_prior"].fillna(True).astype(bool).to_numpy()
    prev_c = pd.to_numeric(sub["prev_adj_close"], errors="coerce").to_numpy(dtype=np.float64)
    n_early = pd.to_numeric(sub["n_early"], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    low_early = pd.to_numeric(sub["low_early"], errors="coerce").to_numpy(dtype=np.float64)

    has_prev = np.isfinite(prev_c) & (prev_c > 0.0)
    sok = R5.short_ok(sub).to_numpy(dtype=bool)
    lssr = R5.late_ssr(sub).to_numpy(dtype=bool)

    return {
        "total_rows": int(len(sub)),
        "fail_spread": int((~np.isfinite(hs)).sum()),
        "fail_adv20": int((~(np.isfinite(adv20) & (adv20 >= R5.ETB_MIN_DOLLAR_VOL))).sum()),
        "fail_ssr_prior": int(ssr_prior.sum()),
        "fail_prev_close": int((~has_prev).sum()),
        "fail_no_early": int((n_early <= 0.0).sum()),
        "fail_early_ssr": int(
            (has_prev & (n_early > 0.0) & np.isfinite(low_early)
             & (low_early <= (1.0 - R5.SSR_DROP) * prev_c)).sum()
        ),
        "short_ok": int(sok.sum()),
        "late_ssr_among_ok": int((sok & lssr).sum()),
    }


def run_picks(
    data_root: Path = IN_PLAY_DIR,
    r4_root: Path = DATA_R4,
    cache_dir: Path = CACHE,
    rows_file: Path = R3_ROWS,
) -> Path:
    """Attach spreads/flags, train walk-forward model, cache pickle, and write picks CSVs."""
    t0 = time.time()
    if not rows_file.exists():
        raise SystemExit(
            f"Missing {rows_file}; run `python -m research.run_in_play_model picks` first."
        )

    rows, cal = pd.read_pickle(rows_file)
    quotes = load_quotes_r5(r4_root=r4_root, r3_root=data_root)
    rows = R4.add_spread_features(rows, quotes)

    q0952 = quotes.loc[quotes["entry_time"].astype(str) == R5.ENTRY_TIME, ["date", "symbol"]]
    existing_0952 = set(
        zip(
            pd.to_datetime(q0952["date"]).dt.strftime("%Y-%m-%d"),
            q0952["symbol"].astype(str),
        )
    )
    del quotes, q0952
    gc.collect()

    need_syms = set(rows["symbol"].astype(str).unique()) if not rows.empty else set()
    daily = load_daily(root=data_root, columns=DAILY_COLS)
    if need_syms and not daily.empty:
        daily = daily.loc[daily["symbol"].astype(str).isin(need_syms)].copy()
    flags = R5.daily_flags(daily, cal.index)
    del daily
    gc.collect()

    orig_index = rows.index
    rows["date"] = pd.to_datetime(rows["date"]).dt.tz_localize(None).dt.normalize()
    rows["symbol"] = rows["symbol"].astype(str)
    flags["date"] = pd.to_datetime(flags["date"]).dt.tz_localize(None).dt.normalize()
    flags["symbol"] = flags["symbol"].astype(str)
    rows = rows.merge(
        flags[["date", "symbol"] + FLAG_COLS].drop_duplicates(subset=["date", "symbol"], keep="last"),
        on=["date", "symbol"],
        how="left",
    )
    rows.index = orig_index
    rows["ssr_prior"] = rows["ssr_prior"].fillna(True).astype(bool)
    del flags
    gc.collect()

    scan_in = rows[["date", "symbol", R5.ENTRY_COL, "prev_adj_close"]]
    scanned = scan_minutes(scan_in, root=data_root)
    for col in SCAN_COLS:
        rows[col] = scanned[col]
    del scan_in, scanned
    gc.collect()

    cache_dir.mkdir(parents=True, exist_ok=True)
    sha = _source_sha()
    cache_file = cache_dir / f"{sha}.pkl"
    ckpt_path = cache_dir / f"{sha}_months.pkl"
    done: dict[str, pd.Series] = pd.read_pickle(ckpt_path) if ckpt_path.exists() else {}

    preds = R5.walk_forward(
        rows,
        first_month=FIRST_MONTH,
        last_month=LAST_MONTH,
        done=done,
        on_month=lambda d, p=ckpt_path: _save(d, p),
    )
    _save((rows, preds, cal), cache_file)

    picks, late_drops = R5.pick_ls(rows, preds)
    if not picks.empty:
        p_dates = pd.to_datetime(picks["date"])
        by_year_side: dict[int, dict[str, int]] = {}
        for yr, grp in picks.groupby(p_dates.dt.year):
            vc = grp["side"].value_counts().to_dict()
            by_year_side[int(yr)] = {
                "long": int(vc.get("long", 0)),
                "short": int(vc.get("short", 0)),
            }
        side_counts = picks["side"].value_counts().to_dict()
        picks_out = pd.DataFrame(
            {
                "trial": R5.VERSION,
                "date": p_dates.dt.strftime("%Y-%m-%d"),
                "symbol": picks["symbol"].astype(str),
                "entry_time": R5.ENTRY_TIME,
            }
        )
        need_fetch_mask = [
            (d, s) not in existing_0952
            for d, s in zip(picks_out["date"], picks_out["symbol"])
        ]
        fetch_out = picks_out.loc[need_fetch_mask].reset_index(drop=True)
    else:
        by_year_side = {}
        side_counts = {}
        picks_out = pd.DataFrame(columns=["trial", "date", "symbol", "entry_time"])
        fetch_out = pd.DataFrame(columns=["trial", "date", "symbol", "entry_time"])

    picks_path = cache_dir / "picks.csv"
    fetch_path = cache_dir / "picks_to_fetch.csv"
    _write_csv_atomic(picks_out, picks_path)
    _write_csv_atomic(fetch_out, fetch_path)

    n_days = int(rows["date"].nunique()) if not rows.empty else 0
    n_syms = int(rows["symbol"].nunique()) if not rows.empty else 0
    fcounts = _filter_counts(rows)

    print(
        f"rows={len(rows)} days={n_days} symbols={n_syms} "
        f"elapsed={time.time() - t0:.0f}s"
    )
    print(
        f"picks_total={len(picks)} long={int(side_counts.get('long', 0))} "
        f"short={int(side_counts.get('short', 0))} late_drops={late_drops}"
    )
    print(f"picks_per_year_side={by_year_side}")
    print(f"short_filters={fcounts}")
    print(f"picks_to_fetch={len(fetch_out)}")
    print(f"saved picks -> {picks_path}")
    print(f"saved picks_to_fetch -> {fetch_path}")
    return picks_path


def _side_costs(trades_df: pd.DataFrame, side: str) -> tuple[float, float]:
    sub = trades_df.loc[trades_df["side"] == side]
    if sub.empty:
        base = float(FEE_BPS + SLIPPAGE_BPS)
        return base, base
    entry_bps = float(sub["entry_cost_bps"].mean())
    flat_sub = sub.loc[sub["exit_kind"] == "flat"]
    exit_bps = (
        float(flat_sub["exit_cost_bps"].mean())
        if not flat_sub.empty
        else float(sub["exit_cost_bps"].mean())
    )
    return entry_bps, exit_bps


def evaluate_period(
    period: str,
    rows: pd.DataFrame,
    preds: pd.Series,
    quotes: pd.DataFrame,
    cal: pd.DataFrame,
    spy: dict,
    etf_symbols: set[str] | None = None,
) -> dict:
    """Evaluate the round 5 long/short model on one period."""
    s, e = (pd.Timestamp(x) for x in PERIODS[period])
    sessions = cal.index[(cal.index >= s) & (cal.index <= e)]
    in_p = (rows["date"] >= s) & (rows["date"] <= e)

    picks, late_drops = R5.pick_ls(rows.loc[in_p], preds.loc[in_p])

    if picks.empty:
        trades_in = pd.DataFrame(
            columns=[
                "date", "symbol", "side", "pred", "edge",
                "entry_price", "exit_price", "exit_kind", "stop_fill",
            ]
        )
    else:
        trades_in = picks.merge(
            rows.loc[
                in_p,
                ["date", "symbol", R5.ENTRY_COL, "exit_price", "exit_kind", "stop_fill"],
            ].rename(columns={R5.ENTRY_COL: "entry_price"}),
            on=["date", "symbol"],
            how="left",
        )
    trades_costed = IP.attach_costs(trades_in, quotes, R5.ENTRY_TIME)

    base_tr = R5.trade_returns(trades_costed, cost_multiplier=1.0, use_stop=True)
    double_tr = R5.trade_returns(trades_costed, cost_multiplier=2.0, use_stop=True)
    gross_tr = R5.trade_returns(trades_costed, cost_multiplier=0.0, use_stop=True)
    short_no_stop_tr = R5.trade_returns(
        trades_costed.loc[trades_costed["side"] == "short"],
        cost_multiplier=1.0,
        use_stop=False,
    )

    base = R5.simulate_ls(base_tr, sessions, name=R5.VERSION)
    base.metrics = E.summarize(base, s, e)
    double = R5.simulate_ls(double_tr, sessions)
    double.metrics = E.summarize(double, s, e)
    gross = R5.simulate_ls(gross_tr, sessions)
    gross.metrics = E.summarize(gross, s, e)
    no_best10 = R5.without_best_ls(base_tr, sessions, n=10)
    no_best10.metrics = E.summarize(no_best10, s, e)
    short_no_stop = R5.simulate_ls(short_no_stop_tr, sessions, name="short_no_stop")
    short_no_stop.metrics = E.summarize(short_no_stop, s, e)

    long_only = R5.simulate_ls(
        base_tr.loc[base_tr["side"] == "long"], sessions, name="long_only"
    )
    long_only.metrics = E.summarize(long_only, s, e)
    short_only = R5.simulate_ls(
        base_tr.loc[base_tr["side"] == "short"], sessions, name="short_only"
    )
    short_only.metrics = E.summarize(short_only, s, e)

    n_sess = len(sessions)
    long_share = (
        float(SLOT_FRACTION * (len(long_only.trades) / n_sess)) if n_sess > 0 else 0.0
    )
    short_share = (
        float(SLOT_FRACTION * (len(short_only.trades) / n_sess)) if n_sess > 0 else 0.0
    )
    long_costs = _side_costs(base_tr, "long")
    short_costs = _side_costs(base_tr, "short")

    basket = R5.matched_basket(
        rows.loc[in_p],
        sessions,
        long_share=long_share,
        short_share=short_share,
        long_costs=long_costs,
        short_costs=short_costs,
        mult=1.0,
    )
    basket.metrics = E.summarize(basket, s, e)

    m = base.metrics
    checks = {
        "beats_spy_and_5pct": m["cagr"] > spy["cagr"] and m["cagr"] > MIN_CAGR,
        f"profit_{MIN_POSITIVE_YEARS[period]}_of_{m['years_total']}_years": (
            m["years_positive"] >= MIN_POSITIVE_YEARS[period]
        ),
        "beats_matched_basket": m["cagr"] > basket.metrics["cagr"],
        "above_5pct_at_double_cost": double.metrics["cagr"] > MIN_CAGR,
    }

    r20_mask = in_p & (rows["rank"] <= IP.TRADE_TOP)
    r20 = pd.DataFrame(
        {"date": rows.loc[r20_mask, "date"], "target": rows.loc[r20_mask, R5.TARGET_COL]}
    )
    ic = rank_ic_by_month(r20, preds.loc[r20.index])

    shorts = base_tr.loc[base_tr["side"] == "short"]
    stops_hit = int((shorts["exit_reason"] == "stop").sum()) if len(shorts) else 0
    top_shorted = (
        shorts["symbol"].astype(str).value_counts().head(10).to_dict()
        if len(shorts)
        else {}
    )
    etf_set = etf_symbols if etf_symbols is not None else set()
    etf_share_shorts = (
        float(shorts["symbol"].astype(str).isin(etf_set).mean())
        if len(shorts)
        else float("nan")
    )

    return {
        "base": base,
        "double": double,
        "gross": gross,
        "basket": basket,
        "no_best10": no_best10,
        "long_only": long_only,
        "short_only": short_only,
        "short_no_stop": short_no_stop,
        "long_share": long_share,
        "short_share": short_share,
        "screen": {**checks, "passed": all(checks.values())},
        "ic_mean": float(ic.mean()) if len(ic) else float("nan"),
        "ic_pos_share": float((ic > 0).mean()) if len(ic) else float("nan"),
        "ic_months": int(ic.notna().sum()),
        "filter_counts": _filter_counts(rows.loc[in_p]),
        "late_drops": late_drops,
        "stops_hit": stops_hit,
        "top_shorted_symbols": top_shorted,
        "etf_share_of_shorts": etf_share_shorts,
        "pred_groups": IP.prediction_groups(
            rows.loc[in_p], preds.loc[in_p], R5.TARGET_COL
        ),
        "exit_reasons": (
            base.trades["exit_reason"].value_counts().to_dict() if len(base.trades) else {}
        ),
    }


def write_report(
    res: dict[str, dict],
    spy: dict[str, dict],
    n_rows: int,
    trial_id: int | None,
    report_path: Path = REPORT,
) -> None:
    """Write the round 5 markdown report."""
    passed = all(res[p]["screen"]["passed"] for p in PERIODS)
    verdict = "**passes the screen**" if passed else "does not pass the screen"
    tid_note = f" (trial {trial_id})" if trial_id else " (not logged)"

    lines: list[str] = [
        "# Day trading round 5: long and short model on stocks in play",
        "",
        "Plan (fixed before any result): `research/intraday/IN_PLAY_R5_PLAN.md`. "
        "Runner: `python -m research.run_in_play_r5`.",
        "",
        f"{n_rows:,} rows (rank <= {IP.TRADE_TOP} on full trading days), {len(R5.FEATURE_COLUMNS)} features. "
        f"Walk-forward XGBoost retrained monthly (2017-2023) on plain `{R5.TARGET_COL}` (clipped to +/-{IP.TARGET_CLIP:.0%}). "
        f"Trades top {IP.TRADE_TOP} long or short with edge > {R5.NET_THRESHOLD:.2%}, 25% slots, max 4/day.",
        "",
        f"## {R5.VERSION} (entry 09:52): {verdict}{tid_note}",
        "",
        "| | Research 2017-2019 | Validation 2020-2023 |",
        "|---|---|---|",
    ]

    def row(label: str, fn) -> None:
        lines.append(f"| {label} | {fn('research')} | {fn('validation')} |")

    row("CAGR after costs", lambda p: _pct(res[p]["base"].metrics["cagr"]))
    row("Buy-and-hold SPY", lambda p: _pct(spy[p]["cagr"]))
    row("Matched basket", lambda p: _pct(res[p]["basket"].metrics["cagr"]))
    row("Double cost", lambda p: _pct(res[p]["double"].metrics["cagr"]))
    row("Before costs", lambda p: _pct(res[p]["gross"].metrics["cagr"]))
    row("Without 10 best trades", lambda p: _pct(res[p]["no_best10"].metrics["cagr"]))
    row("Long-only leg CAGR", lambda p: _pct(res[p]["long_only"].metrics["cagr"]))
    row("Short-only leg CAGR", lambda p: _pct(res[p]["short_only"].metrics["cagr"]))
    row("Short-only without stop", lambda p: _pct(res[p]["short_no_stop"].metrics["cagr"]))
    row("Worst fall", lambda p: f"{res[p]['base'].metrics['max_drawdown']:.1%}")
    row("Trades per year", lambda p: f"{res[p]['base'].metrics['trades_per_year']:.0f}")
    row("Long trades / yr", lambda p: f"{res[p]['long_only'].metrics['trades_per_year']:.0f}")
    row("Short trades / yr", lambda p: f"{res[p]['short_only'].metrics['trades_per_year']:.0f}")
    row("Stops hit (short)", lambda p: f"{res[p]['stops_hit']}")
    row("Late Rule 201 drops", lambda p: f"{res[p]['late_drops']}")
    row(
        "ETF/ETN share of shorts (lower bound)",
        lambda p: f"{res[p]['etf_share_of_shorts']:.1%}"
        if np.isfinite(res[p]["etf_share_of_shorts"])
        else "n/a",
    )
    row(
        "Win rate",
        lambda p: f"{res[p]['base'].metrics['win_rate']:.0%}"
        if np.isfinite(res[p]["base"].metrics["win_rate"])
        else "n/a",
    )
    row("Avg trade before costs", lambda p: _pct(res[p]["gross"].metrics["avg_trade_ret"], 3))
    row("Avg trade after costs", lambda p: _pct(res[p]["base"].metrics["avg_trade_ret"], 3))
    row(
        "Monthly rank correlation (rank<=20)",
        lambda p: f"{res[p]['ic_mean']:+.3f}" if np.isfinite(res[p]["ic_mean"]) else "n/a",
    )
    row(
        "Profitable years",
        lambda p: f"{res[p]['base'].metrics['years_positive']} of {res[p]['base'].metrics['years_total']}",
    )
    row("Exit reasons", lambda p: str(res[p]["exit_reasons"]))
    row(
        "Checks failed",
        lambda p: ", ".join(k for k, v in res[p]["screen"].items() if k != "passed" and not v)
        or "-",
    )
    lines.append("")

    for p in PERIODS:
        fc = res[p]["filter_counts"]
        lines += [
            f"### {p.capitalize()}: shortability filter counts (rank <= 20)",
            "",
            "| Filter | Rows |",
            "|---|---|",
            f"| Total candidate rows | {fc['total_rows']:,} |",
            f"| Missing 09:36 spread | {fc['fail_spread']:,} |",
            f"| ADV20 < $20M or missing | {fc['fail_adv20']:,} |",
            f"| Rule 201 prior day (incl. session gap) | {fc['fail_ssr_prior']:,} |",
            f"| Missing prev_adj_close | {fc['fail_prev_close']:,} |",
            f"| No 09:30-09:35 minute bars | {fc['fail_no_early']:,} |",
            f"| Rule 201 early (09:30-09:35) | {fc['fail_early_ssr']:,} |",
            f"| Passed short_ok | {fc['short_ok']:,} |",
            f"| Late Rule 201 (09:36-09:51) among short_ok | {fc['late_ssr_among_ok']:,} |",
            "",
            f"Top 10 shorted symbols ({p}): {res[p]['top_shorted_symbols']}",
            "",
        ]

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
        f"### {R5.VERSION}",
        f"- Prediction groups (rank <= 20): top 1% {_pct(pg['top_1pct_mean'], 3)}, "
        f"top 10% {_pct(pg['top_10pct_mean'], 3)}, bottom 10% {_pct(pg['bottom_10pct_mean'], 3)}, "
        f"all {_pct(pg['all_mean'], 3)}; top-10% share on 10 busiest days: "
        f"{pg['top_10pct_busiest10_share']:.0%}"
        if np.isfinite(pg["top_10pct_busiest10_share"])
        else f"- Prediction groups (rank <= 20): all {_pct(pg['all_mean'], 3)}",
        "",
    ]

    if POSTMORTEM.exists():
        lines += [POSTMORTEM.read_text(encoding="utf-8").rstrip(), ""]

    lines += [
        "## Known limits",
        "",
        "- Easy-to-borrow stand-in (raw open >= $5, ADV20 >= $20M, valid 09:36 spread) is a rough proxy; no 2016-2023 borrow list exists.",
        "- ETF/ETN share of shorts uses Nasdaq Trader's current listing directory, so delisted ETFs/ETNs are missed (lower bound).",
        "- Rule 201 is applied from daily lows and minute bars; listing markets decide it from their own feeds.",
        "- 2016-2023 has already been used by trials 32-40; gate 1's trial count goes up each time.",
        "",
        f"_{SURVIVORSHIP_NOTE}_",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_score(
    log: bool = False,
    data_root: Path = IN_PLAY_DIR,
    r4_root: Path = DATA_R4,
    cache_dir: Path = CACHE,
    report_path: Path = REPORT,
) -> None:
    """Score cached predictions against quotes, write report, and optionally log the trial."""
    sha = _source_sha()
    cache_file = cache_dir / f"{sha}.pkl"
    if not cache_file.exists():
        raise SystemExit(
            f"Missing {cache_file}; run `python -m research.run_in_play_r5 picks` first."
        )

    rows, preds, cal = pd.read_pickle(cache_file)
    quotes = load_quotes_r5(r4_root=r4_root, r3_root=data_root)
    panel = load_panel()
    spy = {p: spy_buy_hold(panel, *PERIODS[p]) for p in PERIODS}
    try:
        etf_symbols = load_etf_symbols()
    except FileNotFoundError:
        etf_symbols = set()

    res = {
        p: evaluate_period(p, rows, preds, quotes, cal, spy[p], etf_symbols=etf_symbols)
        for p in PERIODS
    }
    for p in PERIODS:
        r = res[p]
        print(
            f"[{R5.VERSION} {p}] CAGR {_pct(r['base'].metrics['cagr'])}  "
            f"basket {_pct(r['basket'].metrics['cagr'])}  "
            f"x2 {_pct(r['double'].metrics['cagr'])}  no-cost {_pct(r['gross'].metrics['cagr'])}  "
            f"L {_pct(r['long_only'].metrics['cagr'])}  S {_pct(r['short_only'].metrics['cagr'])}  "
            f"SPY {_pct(spy[p]['cagr'])}  IC {r['ic_mean']:+.3f}  "
            f"trades/yr {r['base'].metrics['trades_per_year']:.0f}  "
            f"screen {'PASS' if r['screen']['passed'] else 'fail'}"
        )

    logged = {
        (t["strategy"], t["code_version"]["strategy_source_sha256"]): t["trial_id"]
        for t in read_trials()
    }
    trial_id: int | None
    if (R5.VERSION, sha) in logged:
        trial_id = logged[(R5.VERSION, sha)]
        print(f"{R5.VERSION}: already logged as trial {trial_id}")
    elif log:
        results = {
            p: {"start": PERIODS[p][0], "end": PERIODS[p][1], **res[p]["base"].metrics}
            for p in PERIODS
        }
        passed = all(res[p]["screen"]["passed"] for p in PERIODS)
        lesson = "; ".join(
            f"{p}: {res[p]['base'].metrics['cagr']:+.1%}/yr after costs "
            f"(L {res[p]['long_only'].metrics['cagr']:+.1%}, S {res[p]['short_only'].metrics['cagr']:+.1%}), "
            f"{res[p]['gross'].metrics['cagr']:+.1%} before, rank IC {res[p]['ic_mean']:+.3f}"
            for p in PERIODS
        )
        trial_id = log_trial_record(
            name=R5.VERSION,
            class_path="research.intraday.in_play_r5.walk_forward",
            idea=(
                f"Long + short walk-forward XGBoost on stocks-in-play (top {IP.TRADE_TOP} by opening rvol, "
                f"entry 09:52) with 09:36 spread features predicts plain return to 15:55 flat; "
                f"trades either side with net edge > {R5.NET_THRESHOLD:.2%}, ETB and Rule 201 filters, "
                f"and 1.10x short stop."
            ),
            params={
                "xgb": {k: v for k, v in IP.XGB_PARAMS.items() if k != "n_jobs"},
                "entry_time": R5.ENTRY_TIME,
                "net_threshold": R5.NET_THRESHOLD,
                "stop_mult": R5.STOP_MULT,
                "ssr_drop": R5.SSR_DROP,
                "etb_min_dollar_vol": R5.ETB_MIN_DOLLAR_VOL,
                "adv_days": R5.ADV_DAYS,
                "min_train_months": IP.MIN_TRAIN_MONTHS,
                "target_clip": IP.TARGET_CLIP,
                "trade_top": IP.TRADE_TOP,
                "features": R5.FEATURE_COLUMNS,
            },
            source_sha=sha,
            results=results,
            notes=(
                f"In-play intraday model trial (round 5, {R5.VERSION}); research 2017-2019, "
                f"validation 2020-2023. Screen " + ("PASSED" if passed else "failed") + "."
            ),
            extra={
                "kind": "intraday",
                "round": "in_play_r5",
                "screen": {p: res[p]["screen"] for p in PERIODS},
                "basket_cagr": {p: res[p]["basket"].metrics["cagr"] for p in PERIODS},
                "double_cost_cagr": {p: res[p]["double"].metrics["cagr"] for p in PERIODS},
                "no_cost_cagr": {p: res[p]["gross"].metrics["cagr"] for p in PERIODS},
                "long_only_cagr": {p: res[p]["long_only"].metrics["cagr"] for p in PERIODS},
                "short_only_cagr": {p: res[p]["short_only"].metrics["cagr"] for p in PERIODS},
                "short_no_stop_cagr": {p: res[p]["short_no_stop"].metrics["cagr"] for p in PERIODS},
                "spy_cagr": {p: spy[p]["cagr"] for p in PERIODS},
                "rank_ic_mean": {p: res[p]["ic_mean"] for p in PERIODS},
                "stops_hit": {p: res[p]["stops_hit"] for p in PERIODS},
                "late_drops": {p: res[p]["late_drops"] for p in PERIODS},
                "filter_counts": {p: res[p]["filter_counts"] for p in PERIODS},
                "etf_share_of_shorts": {p: res[p]["etf_share_of_shorts"] for p in PERIODS},
            },
            hypothesis=(
                "Round 4's model predicted the losing tail strongly; adding ETB- and Rule-201-filtered "
                "shorts with a broker-side 1.10x stop lets the model monetise both sides."
            ),
            lesson=lesson,
        )
        print(f"{R5.VERSION}: logged as trial {trial_id}")
    else:
        trial_id = None

    write_report(res, spy, len(rows), trial_id, report_path=report_path)
    print(f"report -> {report_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Two-step runner for round 5 long + short stocks-in-play model."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser(
        "picks",
        help="Attach spreads/flags, train model, save pickle and picks CSVs (no scoring)",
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
