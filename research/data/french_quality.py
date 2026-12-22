"""
Ken French Size x OP, Size x INV, and Net Issuance portfolios for the D4 "Clean SPY" design stage
(research/design_round3/PLAN.md).

Only months 1926-07 .. 2005-12 are ever kept: zips are read in memory, rows after 2005-12 are dropped
while parsing via french.parse_blocks, and only trimmed CSVs are written under french.FRENCH_DIR.
Existing french.FILES / french.download() remain untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from research.data import french

OP_ZIP = "25_Portfolios_ME_OP_5x5_CSV.zip"
INV_ZIP = "25_Portfolios_ME_INV_5x5_CSV.zip"
NI_ZIP = "Portfolios_Formed_on_NI_CSV.zip"
NI_META_FILE = "quality_ni_meta.json"

# dataset -> {output_csv: (required, divide_by_100, accepted_title_aliases)}
BLOCK_SPEC: dict[str, dict[str, tuple[bool, bool, tuple[str, ...]]]] = {
    "op": {
        "quality_op_returns.csv": (True, True, ("Average Value Weighted Returns -- Monthly",)),
        "quality_op_firms.csv": (True, False, ("Number of Firms in Portfolios",)),
        "quality_op_size.csv": (True, False, ("Average Market Cap", "Average Firm Size")),
    },
    "inv": {
        "quality_inv_returns.csv": (True, True, ("Average Value Weighted Returns -- Monthly",)),
        "quality_inv_firms.csv": (True, False, ("Number of Firms in Portfolios",)),
        "quality_inv_size.csv": (True, False, ("Average Market Cap", "Average Firm Size")),
    },
    "ni": {
        "quality_ni_returns.csv": (
            True,
            True,
            ("Value Weighted Returns -- Monthly", "Value Weight Returns -- Monthly", "Average Value Weighted Returns -- Monthly"),
        ),
        "quality_ni_firms.csv": (False, False, ("Number of Firms in Portfolios",)),
        "quality_ni_size.csv": (False, False, ("Average Firm Size", "Average Market Cap")),
    },
}

DATASET_ZIPS: dict[str, str] = {
    "op": OP_ZIP,
    "inv": INV_ZIP,
    "ni": NI_ZIP,
}

NI_GROUPS: tuple[str, ...] = ("<0", "Zero", "Lo 20", "Qnt 2", "Qnt 3", "Qnt 4", "Hi 20")
NI_ALIASES: dict[str, tuple[str, ...]] = {
    "<0": ("<0", "< 0", "Neg", "<= 0", "<=0"),
    "Zero": ("Zero", "ZERO"),
    "Lo 20": ("Lo 20", "Lo20"),
    "Qnt 2": ("Qnt 2", "Qnt2", "20-40"),
    "Qnt 3": ("Qnt 3", "Qnt3", "40-60"),
    "Qnt 4": ("Qnt 4", "Qnt4", "60-80"),
    "Hi 20": ("Hi 20", "Hi20"),
}


# --- column helpers ----------------------------------------------------------------------------

def cell(me: int, q: int, factor: str = "OP") -> str:
    """Canonical Ken French 5x5 column name for size quintile me (1..5) and factor quintile q (1..5)."""
    if me not in (1, 2, 3, 4, 5) or q not in (1, 2, 3, 4, 5):
        raise ValueError(f"me and q must be in 1..5, got me={me}, q={q}")
    f = factor.upper()
    if me == 1:
        me_part = "SMALL" if q in (1, 5) else "ME1"
    elif me == 5:
        me_part = "BIG" if q in (1, 5) else "ME5"
    else:
        me_part = f"ME{me}"

    if q == 1:
        q_part = f"Lo{f}"
    elif q == 5:
        q_part = f"Hi{f}"
    else:
        q_part = f"{f}{q}"
    return f"{me_part} {q_part}"


def _bivariate_candidates(me: int, q: int, factor: str) -> list[str]:
    f = factor.upper()
    me_opts = ["SMALL", "ME1"] if me == 1 else (["BIG", "ME5"] if me == 5 else [f"ME{me}"])
    q_opts = [f"Lo{f}", f"{f}1"] if q == 1 else ([f"Hi{f}", f"{f}5"] if q == 5 else [f"{f}{q}"])
    return [f"{m} {x}" for m in me_opts for x in q_opts]


def resolve_bivariate_map(columns, factor: str) -> dict[tuple[int, int], str]:
    """Map every (me, q) in 1..5 x 1..5 to its exact column name; raise ValueError if any is missing."""
    norm_to_col = {french._norm(c): c for c in columns}
    mapping: dict[tuple[int, int], str] = {}
    missing: list[str] = []
    for me in range(1, 6):
        for q in range(1, 6):
            found = None
            for cand in _bivariate_candidates(me, q, factor):
                key = french._norm(cand)
                if key in norm_to_col:
                    found = norm_to_col[key]
                    break
            if found is None:
                missing.append(cell(me, q, factor))
            else:
                mapping[(me, q)] = found
    if missing:
        raise ValueError(f"5x5 {factor} columns missing: {missing}")
    return mapping


def resolve_ni_columns(columns) -> dict[str, str]:
    """Map each of the 7 disjoint NI groups to its exact column name; raise ValueError if any is missing."""
    norm_to_col = {french._norm(c): c for c in columns}
    mapping: dict[str, str] = {}
    missing: list[str] = []
    for group in NI_GROUPS:
        found = None
        for alias in NI_ALIASES[group]:
            key = french._norm(alias)
            if key in norm_to_col:
                found = norm_to_col[key]
                break
        if found is None:
            missing.append(group)
        else:
            mapping[group] = found
    if missing:
        raise ValueError(f"NI columns missing: {missing}; available: {list(columns)}")
    return mapping


# --- parsing & download ------------------------------------------------------------------------

def _find_first_block(
    blocks: list[tuple[str, pd.DataFrame]],
    aliases: tuple[str, ...],
) -> pd.DataFrame | None:
    """Return the first block matching any alias in priority order (normalized via french._norm)."""
    for alias in aliases:
        target = french._norm(alias)
        for title, frame in blocks:
            if french._norm(title) == target:
                return frame
    return None


def parse_dataset(dataset: str, text: str) -> tuple[dict[str, pd.DataFrame], dict]:
    """Parse one Ken French quality zip CSV text into trimmed DataFrames and metadata."""
    spec = BLOCK_SPEC[dataset]
    zip_name = DATASET_ZIPS[dataset]
    blocks = french.parse_blocks(text)
    out: dict[str, pd.DataFrame] = {}
    missing_optional: list[str] = []

    for filename, (required, percent, aliases) in spec.items():
        frame = _find_first_block(blocks, aliases)
        if frame is None:
            if required:
                raise ValueError(f"block {aliases[0]!r} not found in {zip_name}")
            missing_optional.append(filename)
            continue
        if dataset in ("op", "inv"):
            resolve_bivariate_map(frame.columns, dataset.upper())
        elif dataset == "ni":
            resolve_ni_columns(frame.columns)
        out[filename] = frame / 100.0 if percent else frame

    meta: dict = {}
    if dataset == "ni":
        has_cap = ("quality_ni_firms.csv" in out) and ("quality_ni_size.csv" in out)
        meta["equal_weight_fallback"] = not has_cap
        meta["missing_optional"] = missing_optional
        if not has_cap:
            out.pop("quality_ni_firms.csv", None)
            out.pop("quality_ni_size.csv", None)
    return out, meta


def _dataset_ready(dataset: str, dest: Path) -> bool:
    if dataset in ("op", "inv"):
        return all((dest / f).exists() for f in BLOCK_SPEC[dataset])
    # NI: returns must exist; either both firms & size exist OR meta marks equal-weight fallback
    if not (dest / "quality_ni_returns.csv").exists():
        return False
    if (dest / "quality_ni_firms.csv").exists() and (dest / "quality_ni_size.csv").exists():
        return True
    meta_path = dest / NI_META_FILE
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return bool(meta.get("equal_weight_fallback"))
    return False


def download(dest: Path = french.FRENCH_DIR, fetch=french._fetch) -> None:
    """Fetch OP, INV, and NI zips into memory and save only trimmed <= 2005-12 CSVs."""
    dest = Path(dest)
    if all(_dataset_ready(ds, dest) for ds in ("op", "inv", "ni")):
        return
    dest.mkdir(parents=True, exist_ok=True)
    for ds in ("op", "inv", "ni"):
        if _dataset_ready(ds, dest):
            continue
        text = french._zip_text(fetch(DATASET_ZIPS[ds]))
        frames, meta = parse_dataset(ds, text)
        for name, frame in frames.items():
            frame.to_csv(dest / name)
        if ds == "ni":
            (dest / NI_META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")


# --- loading -----------------------------------------------------------------------------------

def _load_csv(name: str, dest: Path) -> pd.DataFrame:
    path = Path(dest) / name
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run: python -m research.design_round3.clean_spy")
    df = pd.read_csv(path, index_col="month", dtype={"month": str})
    df.index = pd.PeriodIndex(df.index, freq="M", name="month")
    df = df.sort_index()
    end_p = pd.Period(french.DESIGN_END, "M")
    assert df.index.max() <= end_p, f"{name} exceeds {french.DESIGN_END}: {df.index.max()}"
    return df.reindex(pd.period_range(df.index.min(), df.index.max(), freq="M", name="month"))


def load_bivariate(dataset: str, dest: Path = french.FRENCH_DIR) -> dict:
    """Load OP or INV 5x5 dataset (returns, firms, size, cap=firms*size, col_map)."""
    if dataset not in ("op", "inv"):
        raise ValueError(f"expected 'op' or 'inv', got {dataset!r}")
    ret = _load_csv(f"quality_{dataset}_returns.csv", dest)
    firms = _load_csv(f"quality_{dataset}_firms.csv", dest).reindex(index=ret.index, columns=ret.columns)
    size = _load_csv(f"quality_{dataset}_size.csv", dest).reindex(index=ret.index, columns=ret.columns)
    col_map = resolve_bivariate_map(ret.columns, dataset.upper())
    return {
        "returns": ret,
        "firms": firms,
        "size": size,
        "cap": firms * size,
        "col_map": col_map,
    }


def load_op(dest: Path = french.FRENCH_DIR) -> dict:
    return load_bivariate("op", dest)


def load_inv(dest: Path = french.FRENCH_DIR) -> dict:
    return load_bivariate("inv", dest)


def load_ni(dest: Path = french.FRENCH_DIR) -> dict:
    """Load NI dataset (returns, optional firms/size/cap, col_map, equal_weight_fallback)."""
    dest = Path(dest)
    ret = _load_csv("quality_ni_returns.csv", dest)
    col_map = resolve_ni_columns(ret.columns)
    firms_path = dest / "quality_ni_firms.csv"
    size_path = dest / "quality_ni_size.csv"
    if firms_path.exists() and size_path.exists():
        firms = _load_csv("quality_ni_firms.csv", dest).reindex(index=ret.index, columns=ret.columns)
        size = _load_csv("quality_ni_size.csv", dest).reindex(index=ret.index, columns=ret.columns)
        return {
            "returns": ret,
            "firms": firms,
            "size": size,
            "cap": firms * size,
            "col_map": col_map,
            "equal_weight_fallback": False,
        }
    return {
        "returns": ret,
        "firms": None,
        "size": None,
        "cap": None,
        "col_map": col_map,
        "equal_weight_fallback": True,
    }
