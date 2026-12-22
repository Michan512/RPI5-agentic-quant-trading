"""
Stock-selection trials (research/stocks/PLAN.md).

    python -m research.run_stocks checks [--source all|split]   # join check (+ ALL vs SPLIT if ALL bars exist)
    python -m research.run_stocks band   [--source all|split]   # hold band from turnover only, no returns
    python -m research.run_stocks trials [--source all|split] [--log]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import hashlib

from research.data.stocks import has_tr, tr_manifest
from research.stocks import panel as P
from research.stocks import portfolio as PF
from research.stocks import trials as T

STOCKS = Path(__file__).resolve().parent / "stocks"
BAND_FILE = STOCKS / "band.json"
RESULTS = STOCKS / "results.md"


def checks(source: str) -> None:
    j = P.join_check()
    big = int((j["join_day_return"].abs() > 0.15).sum())
    print(f"joins: {len(j)}; |join-day return| over 15%: {big}; without a return: "
          f"{int(j['join_day_return'].isna().sum())} -> {P.JOIN_CHECK}")
    if has_tr():
        out = P.all_vs_split_check()
        P.TR_MANIFEST.write_text("".join(f"{h}  {n}\n" for n, h in tr_manifest().items()), encoding="utf-8")
        a = out.attrs
        print(f"ALL vs SPLIT -> {P.DATA_CHECK}; SPY missing {a['spy_missing']} extra {a['spy_extra']} "
              f"yield {a['spy_yield']:+.2%}; |r_all|>{P.BIG_MOVE:.0%} days: {a['big_moves']}; manifest -> {P.TR_MANIFEST}")
    else:
        print("no total-return bars yet: ALL vs SPLIT check skipped")


def data_fingerprint(source: str) -> str:
    """Total-return files + overrides + reviewed joins: band.json and the trials must see the same."""
    parts = [json.dumps(tr_manifest(), sort_keys=True) if source == "all" else "split"]
    for f in (P.TR_OVERRIDES, P.JOIN_REVIEW):
        parts.append(f.read_text(encoding="utf-8") if f.exists() else "")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def universe_sizes(snaps: dict) -> dict:
    return {str(t.date()): len(f) for t, f in snaps.items()}


def band(source: str) -> None:
    panel = P.load_panel(source)
    snaps = T.build_snapshots(panel)
    dates = T.formation_dates(panel.calendar, T.FIRST_FORMATION["B"])
    out = PF.band_check(T.b_scores(snaps, dates), {t: snaps[t]["dv63"] for t in dates})
    out["source"] = source
    out["data_sha256"] = data_fingerprint(source)
    sizes = universe_sizes(snaps)
    out["universe_min"], out["universe_max"] = min(sizes.values()), max(sizes.values())
    out["universe_short"] = {d: n for d, n in sizes.items() if n < 500}
    text = json.dumps(out, indent=1)
    BAND_FILE.write_text(text + "\n", encoding="utf-8")
    print(text)


def trials(source: str, log: bool) -> None:
    if not BAND_FILE.exists():
        raise SystemExit("run `python -m research.run_stocks band` first")
    chosen = json.loads(BAND_FILE.read_text(encoding="utf-8"))
    if chosen["source"] != source:
        raise SystemExit(f"band.json was made with --source {chosen['source']}, not {source}")
    if chosen.get("data_sha256") != data_fingerprint(source):
        raise SystemExit("data, overrides or join review changed since band.json: re-run checks and band")
    if chosen.get("universe_short"):
        raise SystemExit(f"universe below 500 at {list(chosen['universe_short'])[:5]}: investigate first")
    open_joins = P.unreviewed_joins(P.read_tables()[1], P.read_join_review())
    if open_joins:
        raise SystemExit(f"{len(open_joins)} joins are not reviewed in {P.JOIN_REVIEW} (first: {open_joins[:3]})")
    keep_b = T.design_keeps_b()
    panel = P.load_panel(source)
    if not panel.spy_total_return:
        raise SystemExit("SPY total-return bars are missing from stocks_tr: refusing to run")
    if source == "all":
        bad = P.coverage_failures(panel.coverage)
        if len(bad):
            raise SystemExit(f"{len(bad)} eligible securities lack total-return bars (none, or over "
                             f"{P.MAX_MISSING_SHARE:.0%} missing), first: {bad['security'].tolist()[:5]}; "
                             "see `checks`")
    res = T.run(panel, chosen["band"], keep_b)
    RESULTS.write_text(T.report(res, chosen["band"], source, keep_b, T.minus30_count(panel)), encoding="utf-8")
    if log:
        T.log(res, chosen["band"], source)
    print(f"Report -> {RESULTS}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("checks", "band", "trials"))
    ap.add_argument("--source", choices=P.SOURCES, default="all")
    ap.add_argument("--log", action="store_true", help="trials: add the trial-log rows")
    args = ap.parse_args(argv)
    if args.command == "trials":
        trials(args.source, args.log)
    else:
        {"checks": checks, "band": band}[args.command](args.source)


if __name__ == "__main__":
    main()
