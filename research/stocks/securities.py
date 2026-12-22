"""
Stage 1 (research/stocks/PLAN.md): turn the hand labels into the committed tables. No returns are used.

Inputs: research/stocks/state/ranking.csv.gz (candidates.py) and research/stocks/labels.csv (the hand labels:
type, company_id, identity_change_date, ending, confidence, note per symbol-segment; labelled from model
knowledge by four Sonnet 5.6 labellers, then reviewed; overrides below).

Rules fixed before any return (2026-12-22):
- Eligible: type common or adr.
- A segment with an identity_change_date is cut there: the earlier part ends (exit at its last close
  before the date, "other"); the later part is a new security.
- Joins: a segment whose ending is "renamed" is joined to the segment of the same company_id that starts
  within 10 calendar days after it ends and doesn't overlap it. If no classified segment fits, the daily panel
  is searched for a segment of the ticker named by company_id starting within those 10 days; it is added as a
  security of the same type (it never ranked in the top 900 on its own). Otherwise it exits at its last close.
- Endings: acquired / other / unjoined renamed -> last close; failed -> 0; unknown -> -30% (stress -100%).
- Share classes or any two eligible securities with the same company_id in the same month: only the one
  with the higher 63-day dollar volume is eligible that month.

Writes research/stocks/securities.csv, renames.csv, endings.csv; prints the per-month eligible count check.
Usage: python -m research.stocks.securities
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from research.data.stocks import read_table

HERE = Path(__file__).resolve().parent
STATE = HERE / "state"
LAST_DAY = pd.Timestamp("2023-12-29")
JOIN_DAYS = 10
MIN_ELIGIBLE = 550
UNIVERSE = 500

# Planner overrides after review (labeller said "failed"; shareholders were not wiped out).
OVERRIDES = {
    ("CS", 0): ("other", "override: Credit Suisse holders received UBS shares; exit at last close"),
    ("LK", 0): ("other", "override: Luckin kept trading OTC and recovered; exit at last close"),
    ("HTZ", 0): ("other", "override: old Hertz equity was paid out at emergence; exit at last close"),
    ("RIDE", 0): ("other", "override: Lordstown shareholders kept their equity; exit at last close"),
}


def load_labels() -> pd.DataFrame:
    lab = read_table(HERE / "labels.csv", dtype=str, keep_default_na=False)
    lab["seg"] = lab["seg"].astype(int)
    for (sym, seg), (ending, note) in OVERRIDES.items():
        m = (lab.symbol == sym) & (lab.seg == seg)
        assert m.sum() == 1, (sym, seg)
        lab.loc[m, "ending"] = ending
        lab.loc[m, "note"] = (lab.loc[m, "note"] + "; " + note).str.strip("; ")
    return lab


def securities(lab: pd.DataFrame) -> pd.DataFrame:
    """One row per security: a symbol-segment, or a part of one cut at an identity change."""
    rows = []
    for r in lab.itertuples(index=False):
        start, end = pd.Timestamp(r.seg_start), pd.Timestamp(r.seg_end)
        base = dict(symbol=r.symbol, seg=r.seg, type=r.type, company_id=r.company_id or r.symbol,
                    confidence=r.confidence, note=r.note)
        if r.identity_change_date:
            cut = pd.Timestamp(r.identity_change_date)
            rows.append({**base, "part": 0, "start": start, "end": cut - pd.Timedelta(days=1),
                         "ending": "other", "company_id": f"{r.symbol}_before_{cut.date()}"})
            rows.append({**base, "part": 1, "start": cut, "end": end, "ending": r.ending})
        else:
            rows.append({**base, "part": 0, "start": start, "end": end, "ending": r.ending})
    s = pd.DataFrame(rows)
    s.loc[s["end"] >= LAST_DAY, "ending"] = ""
    s["eligible"] = s["type"].isin(["common", "adr"])
    s["security"] = s["symbol"] + "#" + s["seg"].astype(str) + "." + s["part"].astype(str)
    return s


# Endings for join targets added from the panel (they have no hand label of their own).
ADDED_ENDINGS = {
    "VAL#1.0": ("failed", "Valaris Chapter 11 2020; old equity cancelled"),
    "TMX#0.0": ("acquired", "Terminix acquired by Rentokil 2022"),
}


def panel_segments(symbols: set[str]) -> pd.DataFrame:
    from research.data.in_play import load_daily
    from research.stocks.candidates import segments
    d = load_daily(columns=["symbol", "date", "close", "volume"])
    d = segments(d[d["symbol"].isin(symbols)])
    return d.groupby(["symbol", "seg"]).agg(start=("seg_start", "first"), end=("seg_end", "first")).reset_index()


def add_join_targets(s: pd.DataFrame) -> pd.DataFrame:
    """Add unclassified panel segments that a renamed security continues into."""
    ren = s[s["ending"] == "renamed"]
    need = []
    for r in ren.itertuples(index=False):
        has = s[(s["company_id"] == r.company_id) & (s["start"] > r.end)
                & (s["start"] <= r.end + pd.Timedelta(days=JOIN_DAYS))]
        if has.empty:
            need.append(r)
    if not need:
        return s
    segs = panel_segments({r.company_id for r in need})
    add = []
    for r in need:
        c = segs[(segs["symbol"] == r.company_id) & (segs["start"] > r.end)
                 & (segs["start"] <= r.end + pd.Timedelta(days=JOIN_DAYS))]
        if len(c) == 1 and not ((s["symbol"] == r.company_id) & (s["seg"] == int(c.iloc[0]["seg"]))).any():
            c0 = c.iloc[0]
            end = c0["end"]
            add.append(dict(symbol=r.company_id, seg=int(c0["seg"]), type=r.type, company_id=r.company_id,
                            confidence="medium", note=f"added as join target of {r.security}", part=0,
                            start=c0["start"], end=end, ending="" if end >= LAST_DAY else "unknown",
                            eligible=r.type in ("common", "adr"),
                            security=f"{r.company_id}#{int(c0['seg'])}.0"))
    for row in add:
        if row["security"] in ADDED_ENDINGS:
            row["ending"], row["note"] = ADDED_ENDINGS[row["security"]][0], row["note"] + "; " + ADDED_ENDINGS[row["security"]][1]
    return pd.concat([s, pd.DataFrame(add)], ignore_index=True) if add else s


def resolve_joins(s: pd.DataFrame) -> pd.DataFrame:
    out = []
    for r in s[s["ending"] == "renamed"].itertuples(index=False):
        cand = s[(s["company_id"] == r.company_id) & (s["security"] != r.security)
                 & (s["start"] > r.end) & (s["start"] <= r.end + pd.Timedelta(days=JOIN_DAYS))]
        if len(cand) == 1:
            out.append({"from_security": r.security, "to_security": cand.iloc[0]["security"],
                        "from_end": r.end.date(), "to_start": cand.iloc[0]["start"].date(), "company_id": r.company_id})
        else:
            out.append({"from_security": r.security, "to_security": "", "from_end": r.end.date(), "to_start": "",
                        "company_id": r.company_id})
    return pd.DataFrame(out)


def endings(s: pd.DataFrame, joins: pd.DataFrame) -> pd.DataFrame:
    joined = set(joins.loc[joins["to_security"] != "", "from_security"])
    e = s[(s["ending"] != "") & ~s["security"].isin(joined)][["security", "symbol", "end", "ending", "note"]].copy()
    e["exit"] = e["ending"].map({"failed": "zero", "unknown": "minus30"}).fillna("last_close")
    return e


def eligible_counts(s: pd.DataFrame) -> pd.Series:
    r = read_table(STATE / "ranking.csv.gz", parse_dates=["month_end"])
    m = r.merge(s[["symbol", "seg", "start", "end", "eligible", "company_id", "security"]], on=["symbol", "seg"])
    m = m[(m["month_end"] >= m["start"]) & (m["month_end"] <= m["end"]) & m["eligible"]]
    m = m.sort_values("dv63", ascending=False).drop_duplicates(["month_end", "company_id"])
    classified_to = r[r["symbol"].isin(s["symbol"])]["rank"].max()
    counts = m[m["rank"] <= 900].groupby("month_end").size()
    return counts, classified_to


def main() -> None:
    lab = load_labels()
    s = add_join_targets(securities(lab))
    j = resolve_joins(s)
    e = endings(s, j)
    s.to_csv(HERE / "securities.csv", index=False, date_format="%Y-%m-%d")
    j.to_csv(HERE / "renames.csv", index=False)
    e.to_csv(HERE / "endings.csv", index=False, date_format="%Y-%m-%d")
    counts, _ = eligible_counts(s)
    print(f"[securities] {len(s)} securities, {int(s['eligible'].sum())} eligible; joins {int((j['to_security'] != '').sum())}"
          f" of {len(j)} renamed; endings {e['exit'].value_counts().to_dict()}")
    print(f"[securities] eligible names per month within rank 900: min {counts.min()} ({counts.idxmin().date()}), "
          f"median {int(counts.median())}")
    assert counts.min() >= MIN_ELIGIBLE, "classify further down the ranking"


if __name__ == "__main__":
    main()
