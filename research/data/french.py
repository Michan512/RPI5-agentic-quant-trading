"""
Ken French industry data, for designing the sector rotation rule (research/trials/sector_rotation_plan.md).

Only months 1926-07 .. 2005-12 are ever kept: the zips are read in memory, rows after DESIGN_END are
dropped while parsing, and only trimmed CSVs are written (columns: month "YYYY-MM" plus values, returns
as fractions). This is a design set: nothing from it enters `results`, the screen or the gates.
"""

from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from research.data.loader import RAW_DIR
from shared.universe import SECTOR_ETFS

FRENCH_DIR = RAW_DIR / "french"
BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
INDUSTRY_ZIP = "49_Industry_Portfolios_CSV.zip"
FACTOR_ZIP = "F-F_Research_Data_Factors_CSV.zip"
DAILY_FACTOR_ZIP = "F-F_Research_Data_Factors_daily_CSV.zip"
DAILY_FACTORS_FILE = "factors_daily.csv"
DESIGN_START = "1926-07"
DESIGN_END = "2005-12"
DAILY_DESIGN_END = "2005-12-31"
CHECK_START = "1927-01"
MIN_CORR = 0.99
MAX_MEAN_GAP = 0.005
MISSING = (-99.99, -999.0)

# Output file -> (block title in the 49-industry file, divide by 100?)
INDUSTRY_BLOCKS = {
    "industry_returns.csv": ("Average Value Weighted Returns -- Monthly", True),
    "industry_firms.csv": ("Number of Firms in Portfolios", False),
    "industry_size.csv": ("Average Firm Size", False),
}
FACTORS_FILE = "factors.csv"
FILES = tuple(INDUSTRY_BLOCKS) + (FACTORS_FILE,)

# Fixed by the plan (pre-2018 GICS; XLK held telecom, XLF held real estate). "Other" is left out.
_BY_SECTOR = {
    "XLP": "Agric Food Soda Beer Smoke Hshld",
    "XLY": "Toys Fun Books Clths Txtls Autos Rtail Meals PerSv",
    "XLV": "Hlth MedEq Drugs",
    "XLB": "Chems Rubbr BldMt Steel Gold Mines Paper Boxes",
    "XLI": "Cnstr FabPr Mach ElcEq Aero Ships Guns Trans BusSv Whlsl",
    "XLE": "Oil Coal",
    "XLU": "Util",
    "XLK": "Hardw Softw Chips LabEq Telcm",
    "XLF": "Banks Insur RlEst Fin",
}
SECTOR_MAP: dict[str, str] = {ind: s for s, names in _BY_SECTOR.items() for ind in names.split()}


# --- parsing -----------------------------------------------------------------------------------

def _norm(title: str) -> str:
    return " ".join(title.split()).lower()


def parse_blocks(text: str) -> list[tuple[str, pd.DataFrame]]:
    """(title, frame) for each monthly block. Rows after DESIGN_END are never stored."""
    blocks: list[tuple[str, list[str], dict]] = []
    title, header, rows = "", None, {}

    def close_block():
        nonlocal header, rows
        if header is not None and rows:
            blocks.append((title, header, rows))
        header, rows = None, {}

    for line in text.splitlines():
        s = line.strip()
        fields = [f.strip() for f in s.split(",")]
        if header is not None and re.fullmatch(r"\d{6}", fields[0]):
            month = f"{fields[0][:4]}-{fields[0][4:]}"
            if not DESIGN_START <= month <= DESIGN_END:
                continue
            if len(fields) - 1 != len(header):
                raise ValueError(f"row {month} has {len(fields) - 1} values, expected {len(header)}")
            rows[month] = [float(x) for x in fields[1:]]
        elif s.startswith(","):
            close_block()
            header = fields[1:]
        else:
            close_block()
            if s:
                title = s
    close_block()

    out = []
    for t, cols, data in blocks:
        frame = pd.DataFrame.from_dict(data, orient="index", columns=cols, dtype=float)
        frame = frame.mask(frame.isin(MISSING))
        frame.index.name = "month"
        out.append((t, frame))
    return out


def _zip_text(blob: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one CSV in the zip, got {z.namelist()}")
        return z.read(names[0]).decode("latin-1")


def _fetch(filename: str) -> bytes:
    req = urllib.request.Request(BASE_URL + filename, headers={"User-Agent": "research-client"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def download(dest: Path = FRENCH_DIR, fetch=_fetch) -> None:
    """Fetch both zips into memory and save only the trimmed CSVs. Skipped if they all exist."""
    dest = Path(dest)
    if all((dest / f).exists() for f in FILES):
        return
    industry = parse_blocks(_zip_text(fetch(INDUSTRY_ZIP)))
    out = {}
    for name, (wanted, percent) in INDUSTRY_BLOCKS.items():
        found = [f for t, f in industry if _norm(t) == _norm(wanted)]
        if not found:
            raise ValueError(f"block {wanted!r} not found in {INDUSTRY_ZIP}")
        out[name] = found[0] / 100 if percent else found[0]
    factors = [f for _, f in parse_blocks(_zip_text(fetch(FACTOR_ZIP))) if {"Mkt-RF", "RF"} <= set(f.columns)]
    if not factors:
        raise ValueError(f"no monthly factor block in {FACTOR_ZIP}")
    out[FACTORS_FILE] = factors[0] / 100
    dest.mkdir(parents=True, exist_ok=True)
    for name, frame in out.items():
        frame.to_csv(dest / name)


# --- loading -----------------------------------------------------------------------------------

def _load(name: str, dest: Path) -> pd.DataFrame:
    path = Path(dest) / name
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run: python -m research.sector_design")
    df = pd.read_csv(path, index_col="month", dtype={"month": str})
    df.index = pd.PeriodIndex(df.index, freq="M", name="month")
    df = df[df.index <= pd.Period(DESIGN_END, "M")]
    return df.reindex(pd.period_range(df.index.min(), df.index.max(), freq="M", name="month"))


def _industry_data(dest: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(returns, total cap) of the industries; cap = firms x average size of the same row."""
    ret = _load("industry_returns.csv", dest)
    cap = _load("industry_firms.csv", dest) * _load("industry_size.csv", dest)
    missing = set(SECTOR_MAP) - set(ret.columns)
    if missing:
        raise ValueError(f"industries missing from the data: {sorted(missing)}")
    return ret, cap.reindex(index=ret.index, columns=ret.columns)


def _sector_parts(dest: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(sector returns, sector weights cap): industry weights are last month's firms x size."""
    ret, cap = _industry_data(dest)
    lag = cap.shift(1)
    returns, caps = {}, {}
    for sector in SECTOR_ETFS:
        inds = [i for i, s in SECTOR_MAP.items() if s == sector]
        r = ret[inds]
        w = lag[inds].where(r.notna())
        total = w.sum(axis=1, min_count=1)
        total = total.where(total > 0)
        returns[sector] = (r * w).sum(axis=1, min_count=1) / total
        caps[sector] = total
    return pd.DataFrame(returns), pd.DataFrame(caps)


def sector_returns(dest: Path = FRENCH_DIR) -> pd.DataFrame:
    """Monthly returns of the 9 sectors (PeriodIndex x sector tickers)."""
    return _sector_parts(dest)[0]


def market_returns(dest: Path = FRENCH_DIR) -> pd.Series:
    f = _load(FACTORS_FILE, dest)
    return (f["Mkt-RF"] + f["RF"]).rename("market")


def rf(dest: Path = FRENCH_DIR) -> pd.Series:
    return _load(FACTORS_FILE, dest)["RF"]


def check_sectors(dest: Path = FRENCH_DIR) -> dict:
    """Cap-weighted mix of the 9 sectors against the FF market over CHECK_START..DESIGN_END."""
    ret, cap = _sector_parts(dest)
    mix = (ret * cap).sum(axis=1, min_count=1) / cap.sum(axis=1, min_count=1)
    both = pd.concat([mix.rename("mix"), market_returns(dest)], axis=1).dropna()
    both = both[(both.index >= pd.Period(CHECK_START, "M")) & (both.index <= pd.Period(DESIGN_END, "M"))]
    corr = float(both["mix"].corr(both["market"]))
    gap = float((both["mix"] - both["market"]).mean() * 12)
    return {"corr": corr, "mean_gap": gap, "ok": bool(corr >= MIN_CORR and abs(gap) <= MAX_MEAN_GAP)}


def timing_test(dest: Path = FRENCH_DIR) -> dict:
    """Report only: does the total cap's log change track last month's market return or this month's?"""
    _, cap = _industry_data(dest)
    total = cap.sum(axis=1, min_count=1)
    growth = np.log(total.where(total > 0)).diff()
    market = market_returns(dest).reindex(growth.index)
    return {"corr_prev_month": float(growth.corr(market.shift(1))),
            "corr_same_month": float(growth.corr(market))}


# --- daily factors (separate pair; FILES / download() / parse_blocks() stay unchanged) ---------

def parse_daily_factors(text: str) -> pd.DataFrame:
    """Parse Ken French daily factor CSV into decimal returns indexed by Timestamp.

    Rows after DAILY_DESIGN_END are skipped while parsing and never stored; missing codes masked.
    """
    end_ts = pd.Timestamp(DAILY_DESIGN_END)
    blocks: list[tuple[list[str], dict[pd.Timestamp, list[float]]]] = []
    header: list[str] | None = None
    rows: dict[pd.Timestamp, list[float]] = {}

    def close_block() -> None:
        nonlocal header, rows
        if header is not None and rows:
            blocks.append((header, rows))
        header, rows = None, {}

    for line in text.splitlines():
        s = line.strip()
        fields = [f.strip() for f in s.split(",")]
        if header is not None and re.fullmatch(r"\d{8}", fields[0]):
            ts = pd.to_datetime(fields[0], format="%Y%m%d")
            if ts > end_ts:
                continue
            if len(fields) - 1 != len(header):
                raise ValueError(f"row {fields[0]} has {len(fields) - 1} values, expected {len(header)}")
            rows[ts] = [float(x) for x in fields[1:]]
        elif s.startswith(","):
            close_block()
            header = fields[1:]
        else:
            close_block()
    close_block()

    found = [(cols, data) for cols, data in blocks if {"Mkt-RF", "RF"} <= set(cols)]
    if not found:
        raise ValueError(f"no daily factor block found in {DAILY_FACTOR_ZIP}")
    cols, data = found[0]
    frame = pd.DataFrame.from_dict(data, orient="index", columns=cols, dtype=float)
    frame = frame.mask(frame.isin(MISSING)) / 100.0
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    return frame.sort_index()


def download_daily(dest: Path = FRENCH_DIR, fetch=_fetch, force: bool = False) -> Path:
    """Fetch the daily factors zip into memory and save only the trimmed CSV."""
    dest = Path(dest)
    out_path = dest / DAILY_FACTORS_FILE
    if out_path.exists() and not force:
        return out_path
    frame = parse_daily_factors(_zip_text(fetch(DAILY_FACTOR_ZIP)))
    dest.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path)
    return out_path


def daily_factors(dest: Path = FRENCH_DIR) -> pd.DataFrame:
    """Load the trimmed daily Ken French factors CSV (asserts max date <= DAILY_DESIGN_END)."""
    path = Path(dest) / DAILY_FACTORS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run: python -m research.design_round2.recovery")
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    df = df.sort_index()
    if len(df) == 0:
        raise ValueError(f"{path} is empty")
    end_ts = pd.Timestamp(DAILY_DESIGN_END)
    assert df.index.max() <= end_ts, f"daily factors exceed {DAILY_DESIGN_END}: {df.index.max().date()}"
    return df
