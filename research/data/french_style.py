"""
Ken French size x book-to-market portfolios, for the D2 design stage (research/design_round/PLAN.md).

"6 Portfolios Formed on Size and Book-to-Market (2 x 3)", value-weighted. As in french.py, the zip is
read in memory, rows after 2005-12 are dropped while parsing and only trimmed CSVs are written.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from research.data import french

STYLE_ZIP = "6_Portfolios_2x3_CSV.zip"
# Output file -> (block title, divide by 100?)
BLOCKS = {
    "style_returns.csv": ("Average Value Weighted Returns -- Monthly", True),
    "style_firms.csv": ("Number of Firms in Portfolios", False),
    "style_size.csv": ("Average Market Cap", False),
}
SINGLE = {"IWF": "BIG LoBM", "IWD": "BIG HiBM", "IJS": "SMALL HiBM"}
SMALL = ("SMALL LoBM", "ME1 BM2", "SMALL HiBM")             # combined = IWM
COLUMNS = ("IWF", "IWD", "IJS", "IWM")


def download(dest: Path = french.FRENCH_DIR, fetch=french._fetch) -> None:
    """Fetch the zip into memory and save only the trimmed CSVs. Skipped if they all exist."""
    dest = Path(dest)
    if all((dest / f).exists() for f in BLOCKS):
        return
    blocks = french.parse_blocks(french._zip_text(fetch(STYLE_ZIP)))
    out = {}
    for name, (wanted, percent) in BLOCKS.items():
        found = [f for t, f in blocks if french._norm(t) == french._norm(wanted)]
        if not found:
            raise ValueError(f"block {wanted!r} not found in {STYLE_ZIP}")
        missing = set(SMALL) | set(SINGLE.values())
        missing -= set(found[0].columns)
        if missing:
            raise ValueError(f"{wanted!r}: columns missing: {sorted(missing)}")
        out[name] = found[0] / 100 if percent else found[0]
    dest.mkdir(parents=True, exist_ok=True)
    for name, frame in out.items():
        frame.to_csv(dest / name)


def style_returns(dest: Path = french.FRENCH_DIR) -> pd.DataFrame:
    """Monthly returns of the 4 style stand-ins. IWM: the three SMALL portfolios, weighted by last
    month's number of firms x average market cap."""
    ret = french._load("style_returns.csv", dest)
    cap = french._load("style_firms.csv", dest) * french._load("style_size.csv", dest)
    cap = cap.reindex(index=ret.index, columns=ret.columns)
    out = pd.DataFrame({k: ret[v] for k, v in SINGLE.items()})
    small = ret[list(SMALL)]
    weight = cap.shift(1)[list(SMALL)].where(small.notna())
    total = weight.sum(axis=1, min_count=1)
    out["IWM"] = (small * weight).sum(axis=1, min_count=1) / total.where(total > 0)
    return out[list(COLUMNS)]
