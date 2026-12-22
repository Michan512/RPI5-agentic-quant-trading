"""
The daily panel of the stock-selection trials (research/stocks/PLAN.md). One column per "chain": a company's
securities joined across renames. Returns are computed within each security's own series; price levels are
never joined. The join-day return comes from raw prices times the reviewed ratio in join_review.csv.

Sources: "all" = total-return bars (stocks_tr, splits and dividends, see research/data/stocks.py); "split" = the
split-adjusted (price-only) columns of the in_play daily bars, with SPY from stocks_tr when it is there.
Raw close and volume always come from the in_play bars. Nothing on or after the holdout start is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import splits
from research.data.in_play import load_daily
from research.data.stocks import has_tr, load_tr, read_table
from research.stocks.candidates import segments

HERE = Path(__file__).resolve().parent
JOIN_REVIEW = HERE / "join_review.csv"       # written by the planner after the hand check
JOIN_CHECK = HERE / "join_check.csv"
TR_OVERRIDES = HERE / "tr_overrides.csv"     # confirmed ALL errors: that day takes the split-adjusted return
TR_MANIFEST = HERE / "tr_manifest.txt"
BIG_MOVE = 0.40               # |r_all| on one day that gets listed for a hand check
SPOT_CHECKS = (("GE", "2023-01-04", "GE HealthCare spin-off"), ("T", "2022-04-11", "Warner Bros. Discovery spin-off"),
               ("IBM", "2021-11-04", "Kyndryl spin-off"))
DATA_CHECK = HERE / "data_check.md"
SOURCES = ("all", "split")
SPY = "SPY"
MARKET = "market"
MAX_MISSING_SHARE = 0.02
BIG_GAP = 0.10                # |r_all - r_split| on one day that gets listed
NEAR_ZERO_YIELD = 0.001       # annualised (r_all - r_split) below this: no sign of dividends
BAR_COLUMNS = ["symbol", "date", "seg", "tr_open", "tr_close", "raw_open", "raw_close", "volume"]


# ---------------------------------------------------------------- loading

def read_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The committed stage-1 tables: securities, renames, endings."""
    def read(name, dates=()):
        return read_table(HERE / name, keep_default_na=False, parse_dates=list(dates))
    return read("securities.csv", ("start", "end")), read("renames.csv"), read("endings.csv", ("end",))


def read_join_review(path: Path | None = None) -> pd.DataFrame:
    path = JOIN_REVIEW if path is None else Path(path)
    if not path.exists():
        return pd.DataFrame(columns=["from_security", "to_security", "ratio", "reviewed", "note"])
    return read_table(path, keep_default_na=False, dtype=str)


def join_ratios(review: pd.DataFrame) -> dict:
    """(from, to) -> share ratio, or MARKET when the join day carries a spin-off, special dividend or merger
    ratio (mode == "market" in join_review.csv): that day the chain gets SPY's returns instead."""
    out = {}
    for r in review.itertuples(index=False):
        if getattr(r, "mode", "raw") == MARKET:
            out[(r.from_security, r.to_security)] = MARKET
        else:
            out[(r.from_security, r.to_security)] = float(r.ratio) if str(r.ratio).strip() else 1.0
    return out


def unreviewed_joins(renames: pd.DataFrame, review: pd.DataFrame) -> list[tuple[str, str]]:
    done = {(r.from_security, r.to_security) for r in review.itertuples(index=False) if r.reviewed == "yes"}
    return [(r.from_security, r.to_security) for r in renames.itertuples(index=False)
            if r.to_security and (r.from_security, r.to_security) not in done]


def _in_play_rows(symbols: set[str]) -> pd.DataFrame:
    d = load_daily(columns=["symbol", "date", "open", "close", "volume", "adj_open", "adj_close"])
    d = d.loc[d["symbol"].isin(symbols)]
    assert (d["date"] < splits.HOLDOUT_START).all()
    return segments(d).rename(columns={"open": "raw_open", "close": "raw_close"})


def read_overrides(path: Path | None = None) -> pd.DataFrame:
    path = TR_OVERRIDES if path is None else Path(path)
    if not path.exists():
        return pd.DataFrame(columns=["symbol", "date", "ret", "reason"])
    return read_table(path, keep_default_na=False, dtype={"symbol": str, "ret": str}, parse_dates=["date"])


def apply_overrides(bars: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    """On each override day the total-return close-to-close move is replaced by `ret` if given, else by the
    split-adjusted one: the
    symbol's tr_open/tr_close from that day on are scaled, so no other day's return changes."""
    bars = bars.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    for o in overrides.itertuples(index=False):
        rows = bars.index[bars["symbol"] == o.symbol]
        at = rows[bars.loc[rows, "date"] == o.date]
        if len(at) != 1 or at[0] == rows[0]:
            raise ValueError(f"override {o.symbol} {o.date.date()}: no bar, or the first bar")
        i, p = at[0], at[0] - 1
        ret = str(getattr(o, "ret", "")).strip()
        want = 1 + float(ret) if ret else bars.at[i, "adj_close"] / bars.at[p, "adj_close"]
        f = want / (bars.at[i, "tr_close"] / bars.at[p, "tr_close"])
        later = rows[bars.loc[rows, "date"] >= o.date]
        bars.loc[later, ["tr_open", "tr_close"]] *= f
    return bars


def _valid(bars: pd.DataFrame) -> pd.DataFrame:
    return bars.loc[bars["tr_close"] > 0, BAR_COLUMNS].reset_index(drop=True)


def _load(source: str, securities: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """(bars, coverage); coverage is only computed for source "all"."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    symbols = set(securities["symbol"]) | {SPY}
    base = _in_play_rows(symbols)
    if source == "all":
        bars = _valid(apply_overrides(base.merge(load_tr(symbols=symbols), on=["symbol", "date"], how="inner"),
                                      read_overrides()))
        cov = coverage(base, bars, securities)
        spy_tr = True
    else:
        base = base.assign(tr_open=base["adj_open"], tr_close=base["adj_close"])
        cov, spy_tr = None, False
        if has_tr():
            tr = load_tr(symbols={SPY})
            if len(tr):
                spy = base.loc[base["symbol"] == SPY].drop(columns=["tr_open", "tr_close"])
                base = pd.concat([base.loc[base["symbol"] != SPY], spy.merge(tr, on=["symbol", "date"])],
                                 ignore_index=True)
                spy_tr = True
        bars = _valid(base)
    bars.attrs["spy_total_return"] = spy_tr
    return bars, cov


def load_bars(source: str) -> pd.DataFrame:
    """Long daily bars: symbol, date, seg (in_play segment), tr_open, tr_close, raw_open, raw_close, volume."""
    return _load(source, read_tables()[0])[0]


def load_panel(source: str) -> "Panel":
    securities, renames, endings = read_tables()
    bars, cov = _load(source, securities)
    panel = build_panel(bars, securities, renames, endings, join_ratios(read_join_review()))
    panel.coverage = cov
    panel.spy_total_return = bars.attrs["spy_total_return"]
    return panel


def map_securities(bars: pd.DataFrame, securities: pd.DataFrame) -> pd.DataFrame:
    """Add each bar's security (symbol, segment, part by date); bars outside every security are dropped."""
    if "seg" not in bars.columns:
        bars = segments(bars).drop(columns=["seg_start", "seg_end"])
    m = bars.merge(securities[["symbol", "seg", "security", "start", "end"]], on=["symbol", "seg"])
    m = m.loc[(m["date"] >= m["start"]) & (m["date"] <= m["end"])]
    return m.drop(columns=["start", "end"]).sort_values(["security", "date"], kind="mergesort")


def chains_of(securities: pd.DataFrame, renames: pd.DataFrame) -> dict[str, list[str]]:
    """chain id (the last security's id) -> securities in order."""
    joined = renames.loc[renames["to_security"] != ""]
    assert not joined["from_security"].duplicated().any() and not joined["to_security"].duplicated().any()
    nxt = dict(zip(joined["from_security"], joined["to_security"]))
    targets = set(nxt.values())
    out = {}
    for s in securities["security"]:
        if s in targets:
            continue
        chain = [s]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        out[chain[-1]] = chain
    assert sum(len(c) for c in out.values()) == len(securities), "a join cycle"
    return out


# ---------------------------------------------------------------- panel

@dataclass
class Panel:
    calendar: pd.DatetimeIndex
    chains: list[str]
    r_cc: np.ndarray          # days x chains; 0 where no bar
    r_co: np.ndarray          # previous close to open
    r_oc: np.ndarray          # open to close
    is_ret: np.ndarray        # r_cc is a real return (a bar with an earlier bar in the chain)
    obs: np.ndarray           # a bar with a close
    has_open: np.ndarray
    tr: np.ndarray            # total-return index
    raw_close: np.ndarray
    dollar_volume: np.ndarray
    alive: np.ndarray
    eligible: np.ndarray
    spans: list               # per chain: [(first day index, end index (exclusive), company_id)]
    exit_idx: np.ndarray      # first day after the chain's end; len(calendar) = no exit
    exit_kind: list[str]      # "", "last_close", "zero", "minus30"
    spy: str
    coverage: pd.DataFrame | None = None
    spy_total_return: bool = True

    def __post_init__(self):
        self.column = {c: j for j, c in enumerate(self.chains)}
        self.obs_idx = [np.flatnonzero(self.obs[:, j]) for j in range(len(self.chains))]

    def day(self, date) -> int:
        """Index of a trading day."""
        return self.calendar.get_loc(pd.Timestamp(date))

    def company_id(self, j: int, i: int) -> str:
        """company_id of the chain's security alive on day i (the previous one inside a join gap)."""
        current = self.spans[j][0][2]
        for lo, _, company in self.spans[j]:
            if lo <= i:
                current = company
        return current

    def exit_factor(self, j: int, unknown: float) -> float:
        """Share of the last value a holder gets back when the chain ends."""
        return {"last_close": 1.0, "zero": 0.0, "minus30": 1.0 + unknown}[self.exit_kind[j]]


def build_panel(bars: pd.DataFrame, securities: pd.DataFrame, renames: pd.DataFrame, endings: pd.DataFrame,
                ratios: dict | None = None) -> Panel:
    """Pure: bars (see load_bars) and the stage-1 tables -> Panel. The calendar is SPY's dates."""
    ratios = ratios or {}
    bars = bars.loc[bars["tr_close"] > 0]
    assert (bars["date"] < splits.HOLDOUT_START).all(), "holdout dates in the bars"
    calendar = pd.DatetimeIndex(sorted(bars.loc[bars["symbol"] == SPY, "date"].unique()))
    if not len(calendar):
        raise ValueError("no SPY bars: there is no trading calendar")
    mapped = map_securities(bars, securities)
    mapped = mapped.assign(day=calendar.get_indexer(mapped["date"]))
    mapped = mapped.loc[mapped["day"] >= 0]
    by_security = {s: g for s, g in mapped.groupby("security", sort=False)}
    info = {r.security: r for r in securities.itertuples(index=False)}
    ending = dict(zip(endings["security"], endings["exit"]))
    chains = chains_of(securities, renames)
    ids = sorted(chains)

    T, N = len(calendar), len(ids)
    r_cc, r_co, r_oc = (np.zeros((T, N)) for _ in range(3))
    is_ret, obs, has_open, alive, eligible = (np.zeros((T, N), dtype=bool) for _ in range(5))
    raw_close, dollar_volume = np.full((T, N), np.nan), np.full((T, N), np.nan)
    spans, exit_idx, exit_kind, spy = [], np.full(N, T), [], None
    sb = bars.loc[bars["symbol"] == SPY].drop_duplicates("date").set_index("date").reindex(calendar)
    spy_cc = (sb["tr_close"] / sb["tr_close"].shift(1) - 1).fillna(0.0).to_numpy()
    spy_co = (sb["tr_open"] / sb["tr_close"].shift(1) - 1).fillna(0.0).to_numpy()
    spy_oc = (sb["tr_close"] / sb["tr_open"] - 1).fillna(0.0).to_numpy()

    for j, cid in enumerate(ids):
        prev = None           # (security, its last raw close)
        span = []
        for s in chains[cid]:
            sec = info[s]
            lo = int(calendar.searchsorted(sec.start, side="left"))
            hi = int(calendar.searchsorted(sec.end, side="right"))
            span.append((lo, hi, sec.company_id))
            eligible[lo:hi, j] = bool(sec.eligible)
            if sec.symbol == SPY:
                spy = cid
            g = by_security.get(s)
            if g is None:
                continue
            d = g["day"].to_numpy()
            o, c = g["tr_open"].to_numpy(float), g["tr_close"].to_numpy(float)
            raw_o, raw_c = g["raw_open"].to_numpy(float), g["raw_close"].to_numpy(float)
            opened = np.isfinite(o) & (o > 0)
            prev_c = np.concatenate([[np.nan], c[:-1]])
            cc = c / prev_c - 1
            co = o / prev_c - 1
            oc = np.where(opened, c / np.where(opened, o, 1.0) - 1, 0.0)
            real = np.ones(len(d), dtype=bool)
            if prev is None:
                cc[0], co[0], real[0] = 0.0, 0.0, False
            else:
                ratio = ratios.get((prev[0], s), 1.0)
                if ratio != MARKET:
                    cc[0] = ratio * raw_c[0] / prev[1] - 1
                    co[0] = ratio * raw_o[0] / prev[1] - 1
            # a bar without an open: the whole move happens after the (missing) open
            co = np.where(opened, co, 0.0)
            oc = np.where(opened, oc, cc)
            if prev is not None and ratios.get((prev[0], s), 1.0) == MARKET:
                cc[0], co[0], oc[0] = spy_cc[d[0]], spy_co[d[0]], spy_oc[d[0]]
            r_cc[d, j], r_co[d, j], r_oc[d, j] = cc, co, oc
            is_ret[d, j], obs[d, j], has_open[d, j] = real, True, opened
            raw_close[d, j] = raw_c
            dollar_volume[d, j] = raw_c * g["volume"].to_numpy(float)
            prev = (s, raw_c[-1])
        spans.append(span)
        alive[span[0][0]:span[-1][1], j] = True
        last = chains[cid][-1]
        end = int(calendar.searchsorted(info[last].end, side="right"))
        kind = ending.get(last, "")
        if end < T:
            if not kind:
                raise ValueError(f"{last} ends before the data does but has no ending")
            exit_idx[j] = end
        exit_kind.append(kind)

    if spy is None:
        raise ValueError("SPY is not in the securities table")
    return Panel(calendar=calendar, chains=ids, r_cc=r_cc, r_co=r_co, r_oc=r_oc, is_ret=is_ret, obs=obs,
                 has_open=has_open, tr=np.cumprod(1 + r_cc, axis=0), raw_close=raw_close,
                 dollar_volume=dollar_volume, alive=alive, eligible=eligible, spans=spans, exit_idx=exit_idx,
                 exit_kind=exit_kind, spy=spy)


# ---------------------------------------------------------------- checks

def join_check(bars: pd.DataFrame | None = None, securities: pd.DataFrame | None = None,
               renames: pd.DataFrame | None = None, review: pd.DataFrame | None = None,
               path: Path | None = JOIN_CHECK) -> pd.DataFrame:
    """One row per join with the raw prices around it and the join-day return; written to join_check.csv."""
    if securities is None or renames is None:
        securities, renames, _ = read_tables()
    if bars is None:
        bars = load_bars("split")
    ratios = join_ratios(read_join_review() if review is None else review)
    mapped = map_securities(bars, securities)
    by_security = {s: g for s, g in mapped.groupby("security", sort=False)}
    rows = []
    for r in renames.loc[renames["to_security"] != ""].itertuples(index=False):
        a, b = by_security.get(r.from_security), by_security.get(r.to_security)
        ratio = ratios.get((r.from_security, r.to_security), 1.0)
        ratio = np.nan if ratio == MARKET else ratio
        row = {"from_security": r.from_security, "to_security": r.to_security, "from_last_date": None,
               "to_first_date": None, "raw_last_close": np.nan, "raw_first_open": np.nan,
               "raw_first_close": np.nan, "ratio": ratio, "join_day_return": np.nan}
        if a is not None:
            row.update(from_last_date=a["date"].iloc[-1].date(), raw_last_close=a["raw_close"].iloc[-1])
        if b is not None:
            row.update(to_first_date=b["date"].iloc[0].date(), raw_first_open=b["raw_open"].iloc[0],
                       raw_first_close=b["raw_close"].iloc[0])
        row["join_day_return"] = ratio * row["raw_first_close"] / row["raw_last_close"] - 1
        rows.append(row)
    out = pd.DataFrame(rows)
    if path is not None:
        out.to_csv(path, index=False)
    return out


def coverage(base: pd.DataFrame, tr_bars: pd.DataFrame, securities: pd.DataFrame) -> pd.DataFrame:
    """Per eligible security: days with an in_play bar and how many of them have no total-return bar."""
    eligible = securities.loc[securities["eligible"].astype(bool)]
    have = map_securities(base.loc[base["raw_close"] > 0, ["symbol", "date", "seg"]], eligible)
    got = tr_bars[["symbol", "date"]].assign(has_tr=True)
    m = have.merge(got, on=["symbol", "date"], how="left")
    m["missing"] = m["has_tr"].isna()
    out = m.groupby("security").agg(days=("date", "size"), missing=("missing", "sum"))
    out["missing_dates"] = m.loc[m["missing"]].groupby("security")["date"].agg(
        lambda x: ", ".join(str(d.date()) for d in x.iloc[:5]) + (" ..." if len(x) > 5 else ""))
    out["missing_dates"] = out["missing_dates"].fillna("")
    return out.reset_index()


def coverage_failures(cov: pd.DataFrame) -> pd.DataFrame:
    """Securities with no total-return bar at all, or with more than 2% of their days missing."""
    return cov.loc[(cov["missing"] >= cov["days"]) | (cov["missing"] > MAX_MISSING_SHARE * cov["days"])]


def all_vs_split_check(path: Path | None = DATA_CHECK) -> pd.DataFrame:
    """Total-return against split-adjusted daily returns, per security; writes data_check.md."""
    securities, _, endings = read_tables()
    base = _in_play_rows(set(securities["symbol"]) | {SPY})
    tr = load_tr(symbols=set(securities["symbol"]) | {SPY})
    both = _valid(base.merge(tr, on=["symbol", "date"]))
    cov = coverage(base, both, securities)
    m = map_securities(both.merge(base[["symbol", "date", "adj_close"]], on=["symbol", "date"]), securities)
    g = m.groupby("security")
    m["diff"] = g["tr_close"].pct_change() - g["adj_close"].pct_change()
    ended = set(endings["security"])
    out = m.groupby("security")["diff"].agg(days="count", mean="mean").reset_index()
    out["yield_per_year"] = out.pop("mean") * 252
    out["delisted"] = out["security"].isin(ended)
    out["delisted_near_zero"] = out["delisted"] & (out["yield_per_year"].abs() < NEAR_ZERO_YIELD)
    m["r_all"] = g["tr_close"].pct_change()
    m["r_split"] = g["adj_close"].pct_change()
    eligible = set(securities.loc[securities["eligible"].astype(bool), "security"])
    moves = m.loc[(m["r_all"].abs() > BIG_MOVE) & m["security"].isin(eligible), ["security", "date", "r_all", "r_split"]]
    spot = []
    for sym, day, what in SPOT_CHECKS:
        x = m.loc[(m["symbol"] == sym) & (m["date"] == pd.Timestamp(day))]
        spot.append((sym, day, what, float(x["r_all"].iloc[0]) if len(x) else np.nan,
                     float(x["r_split"].iloc[0]) if len(x) else np.nan))
    s_base = base.loc[base["symbol"] == SPY, "date"]
    s_tr = tr.loc[tr["symbol"] == SPY, "date"]
    spy_missing = sorted(set(s_base) - set(s_tr))
    spy_extra = sorted(set(s_tr) - set(s_base))
    spy_yield = float(out.loc[out["security"].str.startswith(SPY + "#"), "yield_per_year"].iloc[0])
    out.attrs.update(spy_missing=len(spy_missing), spy_extra=len(spy_extra), spy_yield=spy_yield,
                     big_moves=len(moves), spot=spot)
    if path is not None:
        big = m.loc[m["diff"].abs() > BIG_GAP, ["security", "date", "diff"]]
        failures = coverage_failures(cov)
        L = ["# Data check: total-return (ALL) against split-adjusted bars", "",
             f"Securities compared: {len(out)}. The ALL return is used on every listed day.", "",
             "## Coverage (eligible securities, in_play days without a total-return bar)", "",
             f"Securities with gaps: {int((cov['missing'] > 0).sum())}; failing (no bars or over "
             f"{MAX_MISSING_SHARE:.0%} missing): {len(failures)}.", "",
             "| Security | Days | Missing | Fails | First missing dates |", "|---|---:|---:|---|---|"]
        bad = set(failures["security"])
        L += [f"| {r.security} | {r.days} | {r.missing} | {'yes' if r.security in bad else ''} | {r.missing_dates} |"
              for r in cov.loc[cov["missing"] > 0].itertuples(index=False)]
        L += ["", "## SPY (the calendar and the benchmark)", "",
              f"In_play days without an ALL bar: {len(spy_missing)} {[str(d.date()) for d in spy_missing[:5]]}; "
              f"ALL days not in in_play: {len(spy_extra)}. Dividend-like yield: {spy_yield:+.2%}/yr.", "",
              "## Spot checks of same-ticker spin-offs", "", "| Symbol | Date | Event | r_all | r_split |",
              "|---|---|---|---:|---:|"]
        L += [f"| {a} | {b} | {c} | {d:+.1%} | {e:+.1%} |" for a, b, c, d, e in spot]
        L += ["", f"## Eligible security-days with |r_all| over {BIG_MOVE:.0%} ({len(moves)}), for a hand check", "",
              "| Security | Date | r_all | r_split |", "|---|---|---:|---:|"]
        L += [f"| {r.security} | {r.date.date()} | {r.r_all:+.1%} | {r.r_split:+.1%} |"
              for r in moves.sort_values("date").itertuples(index=False)]
        ov = read_overrides()
        L += ["", f"## Overrides in use ({len(ov)}, research/stocks/tr_overrides.csv)", ""]
        L += [f"- {r.symbol} {r.date.date()}: {r.reason}" for r in ov.itertuples(index=False)]
        L += ["", f"## Days with |r_all - r_split| over {BIG_GAP:.0%} ({len(big)})", "",
              "| Security | Date | Difference |", "|---|---|---:|"]
        L += [f"| {r.security} | {r.date.date()} | {r.diff:+.1%} |" for r in big.itertuples(index=False)]
        L += ["", "## Dividend-like difference per security (annualised mean of r_all - r_split)", "",
              f"Delisted securities: {int(out['delisted'].sum())}, of which near zero "
              f"(under {NEAR_ZERO_YIELD:.1%}/yr): {int(out['delisted_near_zero'].sum())} (many stocks pay none).",
              "", "| Security | Days | Per year | Delisted | Delisted and near zero |", "|---|---:|---:|---|---|"]
        L += [f"| {r.security} | {r.days} | {r.yield_per_year:+.2%} | {'yes' if r.delisted else ''} | "
              f"{'yes' if r.delisted_near_zero else ''} |" for r in out.itertuples(index=False)]
        Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")
    return out
