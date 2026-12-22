"""
D4 "Clean SPY" proxy design stage on Ken French monthly portfolios (<= 2005-12 only).

Frozen plan: research/design_round3/PLAN.md.
Usage: python -m research.design_round3.clean_spy [--log]
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import french, french_quality
from research.trials.log import log_trial_record, read_trials
from shared.universe import SURVIVORSHIP_NOTE

OUT = Path(__file__).resolve().parent / "clean_spy_design.md"

DESIGN_END = pd.Period("2005-12", "M")
EVAL_START = pd.Period("1963-07", "M")
EVAL_END = pd.Period("2005-12", "M")

FULL_PERIOD_NAME = "1963-07..2005-12"
RECENT_PERIOD_NAME = "1992-01..2005-12"
SUB_PERIODS: tuple[str, ...] = (
    "1963-07..1977-12",
    "1978-01..1991-12",
    "1992-01..2005-12",
)
PERIODS: dict[str, tuple[pd.Period, pd.Period]] = {
    FULL_PERIOD_NAME: (pd.Period("1963-07", "M"), pd.Period("2005-12", "M")),
    "1963-07..1977-12": (pd.Period("1963-07", "M"), pd.Period("1977-12", "M")),
    "1978-01..1991-12": (pd.Period("1978-01", "M"), pd.Period("1991-12", "M")),
    "1992-01..2005-12": (pd.Period("1992-01", "M"), pd.Period("2005-12", "M")),
}

COST_PER_SIDE = 0.0006              # 6 bp per side on |target - drifted| at June resets
ANNUAL_CONSTITUENT_COST = 0.0010    # 10 bp/yr charged in July
STRESS_MULT = 3.0                   # 18 bp/side, 30 bp/yr

NULL_DRAWS = 1000
NULL_SEED = 20261223

TIMING_MIN_PREV_CORR = 0.8
TIMING_MIN_LEAD = 0.5
DD_TOL = 1e-12

BIG_ME = (4, 5)
ALL_Q = (1, 2, 3, 4, 5)
OP_KEEP_Q = (3, 4, 5)
OP_JUNK_Q = (1, 2)
INV_KEEP_Q = (1, 2, 3)
INV_JUNK_Q = (4, 5)
NI_ALL = french_quality.NI_GROUPS
NI_KEEP = ("<0", "Zero", "Lo 20", "Qnt 2", "Qnt 3")
NI_JUNK = ("Qnt 4", "Hi 20")


# --- cap weighting & timing assertion ----------------------------------------------------------

def cap_weighted_return(
    returns: pd.DataFrame,
    firms: pd.DataFrame | None,
    size: pd.DataFrame | None,
    cols: list[str],
    equal_weight: bool = False,
) -> pd.Series:
    """Monthly return across `cols` using row-t (beginning-of-month) caps, or equal weight fallback.

    Masks out NaN returns and zero/non-positive/NaN firm counts or sizes.
    """
    r = returns[cols]
    if equal_weight:
        return r.mean(axis=1, skipna=True)
    if firms is None or size is None:
        raise ValueError("firms and size are required when equal_weight is False")
    f = firms.reindex(index=r.index, columns=cols)
    s = size.reindex(index=r.index, columns=cols)
    valid = r.notna() & f.notna() & (f > 0) & s.notna() & (s > 0)
    w = (f * s).where(valid)
    total = w.sum(axis=1, min_count=1)
    total = total.where(total > 0)
    return (r.where(valid) * w).sum(axis=1, min_count=1) / total


def check_timing(
    name: str,
    returns: pd.DataFrame,
    firms: pd.DataFrame | None,
    size: pd.DataFrame | None,
    cols: list[str],
    min_prev_corr: float = TIMING_MIN_PREV_CORR,
    min_lead: float = TIMING_MIN_LEAD,
) -> dict:
    """Assert French row t holds beginning-of-month caps.

    Requires corr(log(cap)_t - log(cap)_{t-1}, univ_ret_{t-1}) > min_prev_corr
    and exceeding corr(log(cap)_t - log(cap)_{t-1}, univ_ret_t) by > min_lead.
    """
    if firms is None or size is None:
        return {
            "name": name,
            "skipped": True,
            "corr_prev": None,
            "corr_same": None,
            "lead": None,
            "ok": True,
        }
    r = returns[cols]
    f = firms.reindex(index=r.index, columns=cols)
    s = size.reindex(index=r.index, columns=cols)
    valid = r.notna() & f.notna() & (f > 0) & s.notna() & (s > 0)
    total_cap = (f * s).where(valid).sum(axis=1, min_count=1)
    total_cap = total_cap.where(total_cap > 0)
    log_growth = np.log(total_cap).diff()
    univ_ret = cap_weighted_return(returns, firms, size, cols, equal_weight=False)
    aligned = pd.concat(
        [log_growth.rename("g"), univ_ret.shift(1).rename("r_prev"), univ_ret.rename("r_same")],
        axis=1,
    ).dropna()
    corr_prev = float(aligned["g"].corr(aligned["r_prev"])) if len(aligned) >= 3 else float("nan")
    corr_same = float(aligned["g"].corr(aligned["r_same"])) if len(aligned) >= 3 else float("nan")
    lead = corr_prev - corr_same
    ok = bool(
        np.isfinite(corr_prev)
        and np.isfinite(corr_same)
        and corr_prev > min_prev_corr
        and lead > min_lead
    )
    if not ok:
        raise ValueError(
            f"Timing assertion failed for {name}: "
            f"corr_prev={corr_prev:.4f}, corr_same={corr_same:.4f}, lead={lead:.4f} "
            f"(need corr_prev > {min_prev_corr} and lead > {min_lead})"
        )
    return {
        "name": name,
        "skipped": False,
        "corr_prev": corr_prev,
        "corr_same": corr_same,
        "lead": lead,
        "ok": True,
    }


# --- portfolio simulator & costs ---------------------------------------------------------------

def simulate_blended_portfolio(
    sleeve_returns: pd.DataFrame,
    cost_per_side: float = COST_PER_SIDE,
    annual_cost: float = ANNUAL_CONSTITUENT_COST,
) -> pd.Series:
    """Equal-weight blended sleeves with June-close resets (effective July) and drift between resets.

    At each July after the first row: reset cost = cost_per_side * sum(|target - drifted|).
    In every July (including the first row if it is July): charge `annual_cost`.
    """
    idx = pd.PeriodIndex(sleeve_returns.index, freq="M")
    arr = sleeve_returns.to_numpy(dtype=float)
    n, k = arr.shape
    target = np.full(k, 1.0 / k, dtype=float)
    w = target.copy()
    out = np.empty(n, dtype=float)

    for i in range(n):
        is_july = idx[i].month == 7
        cost = 0.0
        if i > 0 and is_july:
            cost += cost_per_side * float(np.sum(np.abs(target - w)))
            w = target.copy()
        if is_july:
            cost += annual_cost

        r = arr[i]
        gross = float(np.dot(w, r))
        out[i] = gross - cost

        v = w * (1.0 + r)
        tot = float(np.sum(v))
        if tot > 0.0:
            w = v / tot
    return pd.Series(out, index=idx, dtype=float, name="portfolio")


def apply_annual_july_cost(
    returns: pd.Series,
    annual_cost: float = ANNUAL_CONSTITUENT_COST,
) -> pd.Series:
    """Standalone sleeve cost: full annual constituent cost in July, no reset cost."""
    idx = pd.PeriodIndex(returns.index, freq="M")
    cost = np.where(idx.month == 7, annual_cost, 0.0)
    return pd.Series(returns.to_numpy(dtype=float) - cost, index=idx, dtype=float, name=returns.name)


# --- metrics -----------------------------------------------------------------------------------

def compute_metrics(
    returns: pd.Series,
    rf: pd.Series,
    vw_big: pd.Series | None = None,
) -> dict[str, float]:
    """Monthly CAGR, excess-of-RF Sharpe (sqrt(12)), worst month-end drawdown, IR vs VW_Big."""
    r = returns.dropna()
    if len(r) < 2:
        return {"cagr": float("nan"), "sharpe": float("nan"), "max_drawdown": float("nan"), "ir": float("nan")}
    arr = r.to_numpy(dtype=float)
    cagr = float(np.prod(1.0 + arr) ** (12.0 / len(arr)) - 1.0)

    rf_arr = rf.reindex(r.index).fillna(0.0).to_numpy(dtype=float)
    exc = arr - rf_arr
    std_exc = float(np.std(exc, ddof=1))
    sharpe = float(np.mean(exc) / std_exc * np.sqrt(12.0)) if std_exc > 0.0 else 0.0

    eq = np.concatenate(([1.0], np.cumprod(1.0 + arr)))
    peaks = np.maximum.accumulate(eq)
    max_dd = float(np.min(eq / peaks - 1.0))

    if vw_big is None:
        ir = float("nan")
    else:
        diff = arr - vw_big.reindex(r.index).to_numpy(dtype=float)
        std_diff = float(np.std(diff, ddof=1))
        ir = float(12.0 * np.mean(diff) / (np.sqrt(12.0) * std_diff)) if std_diff > 0.0 else 0.0

    return {"cagr": cagr, "sharpe": sharpe, "max_drawdown": max_dd, "ir": ir}


# --- random-exclusion null ---------------------------------------------------------------------

def _formation_year_codes(index: pd.PeriodIndex) -> tuple[np.ndarray, int]:
    """Assign each month to its July..June formation year index (0..n_years-1)."""
    # Month m belongs to formation year (year if month >= 7 else year - 1)
    fy = np.where(index.month >= 7, index.year, index.year - 1)
    _, inv = np.unique(fy, return_inverse=True)
    return inv, int(inv.max()) + 1 if len(inv) else 0


def _sim_cagr_fast(
    sleeve_mat: np.ndarray,
    is_july: np.ndarray,
    cost_per_side: float,
    annual_cost: float,
) -> float:
    """Fast net CAGR for blended equal-weight sleeves matching simulate_blended_portfolio."""
    n, k = sleeve_mat.shape
    inv_k = 1.0 / k
    w = np.full(k, inv_k, dtype=float)
    eq = 1.0
    for i in range(n):
        july = is_july[i]
        cost = 0.0
        if i > 0 and july:
            diff = 0.0
            for j in range(k):
                diff += abs(inv_k - w[j])
                w[j] = inv_k
            cost += cost_per_side * diff
        if july:
            cost += annual_cost
        r = sleeve_mat[i]
        gross = 0.0
        for j in range(k):
            gross += w[j] * r[j]
        eq *= 1.0 + gross - cost
        tot = 1.0 + gross
        if tot > 0.0:
            for j in range(k):
                w[j] = w[j] * (1.0 + r[j]) / tot
    return float(eq ** (12.0 / n) - 1.0)


def run_random_exclusion_null(
    op_data: dict,
    inv_data: dict,
    ni_data: dict,
    eval_index: pd.PeriodIndex,
    n_draws: int = NULL_DRAWS,
    seed: int = NULL_SEED,
    cost_per_side: float = COST_PER_SIDE,
    annual_cost: float = ANNUAL_CONSTITUENT_COST,
) -> dict:
    """1,000-draw random-exclusion null (redrawn every June, effective July).

    OP: one shared draw of 3 of 5 quintiles applied to both ME4 and ME5.
    INV: one shared draw of 3 of 5 quintiles applied to both ME4 and ME5.
    NI: 5 of the 7 disjoint issuance groups.
    """
    op_combos = list(itertools.combinations(ALL_Q, 3))    # 10 subsets
    inv_combos = list(itertools.combinations(ALL_Q, 3))   # 10 subsets
    ni_combos = list(itertools.combinations(NI_ALL, 5))   # 21 subsets

    op_mat = np.column_stack([
        cap_weighted_return(
            op_data["returns"],
            op_data["firms"],
            op_data["size"],
            [op_data["col_map"][(me, q)] for me in BIG_ME for q in qs],
        ).reindex(eval_index).to_numpy(dtype=float)
        for qs in op_combos
    ])
    inv_mat = np.column_stack([
        cap_weighted_return(
            inv_data["returns"],
            inv_data["firms"],
            inv_data["size"],
            [inv_data["col_map"][(me, q)] for me in BIG_ME for q in qs],
        ).reindex(eval_index).to_numpy(dtype=float)
        for qs in inv_combos
    ])
    ni_mat = np.column_stack([
        cap_weighted_return(
            ni_data["returns"],
            ni_data["firms"],
            ni_data["size"],
            [ni_data["col_map"][g] for g in gs],
            equal_weight=ni_data["equal_weight_fallback"],
        ).reindex(eval_index).to_numpy(dtype=float)
        for gs in ni_combos
    ])

    fy_idx, n_years = _formation_year_codes(eval_index)
    is_july = np.asarray(eval_index.month == 7, dtype=bool)
    n = len(eval_index)
    row_idx = np.arange(n)
    op_july_cost = np.where(is_july, annual_cost, 0.0)

    rng = np.random.default_rng(seed)
    draws_p = np.empty(n_draws, dtype=float)
    draws_op = np.empty(n_draws, dtype=float)
    sleeve_buf = np.empty((n, 3), dtype=float)

    for d in range(n_draws):
        op_pick = rng.integers(0, len(op_combos), size=n_years)[fy_idx]
        inv_pick = rng.integers(0, len(inv_combos), size=n_years)[fy_idx]
        ni_pick = rng.integers(0, len(ni_combos), size=n_years)[fy_idx]

        op_r = op_mat[row_idx, op_pick]
        sleeve_buf[:, 0] = op_r
        sleeve_buf[:, 1] = inv_mat[row_idx, inv_pick]
        sleeve_buf[:, 2] = ni_mat[row_idx, ni_pick]

        draws_p[d] = _sim_cagr_fast(sleeve_buf, is_july, cost_per_side, annual_cost)
        draws_op[d] = float(np.prod(1.0 + op_r - op_july_cost) ** (12.0 / n) - 1.0)

    def _summarize(arr: np.ndarray) -> dict:
        return {
            "p5": float(np.percentile(arr, 5)),
            "p25": float(np.percentile(arr, 25)),
            "p50": float(np.percentile(arr, 50)),
            "p75": float(np.percentile(arr, 75)),
            "p90": float(np.percentile(arr, 90)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)),
        }

    return {
        "n_draws": n_draws,
        "seed": seed,
        "n_formation_years": n_years,
        "op_keep_size": 3,
        "inv_keep_size": 3,
        "ni_keep_size": 5,
        "draws_p": draws_p,
        "draws_op": draws_op,
        "p_summary": _summarize(draws_p),
        "op_summary": _summarize(draws_op),
    }


# --- kill tests K1-K7 & OP-only simplification -------------------------------------------------

def _eval_k1_k6(
    cand_metrics: dict[str, dict[str, float]],
    mkt_metrics: dict[str, dict[str, float]],
    vw_metrics: dict[str, dict[str, float]],
    junk_full_cagr: float,
    null_p95: float,
    stress_cagr: dict[str, float],
) -> dict[str, bool]:
    full = FULL_PERIOD_NAME
    rec = RECENT_PERIOD_NAME
    k1 = (
        cand_metrics[full]["cagr"] >= mkt_metrics[full]["cagr"] + 0.0050
        and cand_metrics[full]["cagr"] >= vw_metrics[full]["cagr"] + 0.0050
    )
    k2 = all(
        cand_metrics[p]["cagr"] > mkt_metrics[p]["cagr"]
        and cand_metrics[p]["cagr"] > vw_metrics[p]["cagr"]
        for p in SUB_PERIODS
    )
    k3 = all(
        cand_metrics[p]["max_drawdown"] >= mkt_metrics[p]["max_drawdown"] - DD_TOL
        and cand_metrics[p]["max_drawdown"] >= vw_metrics[p]["max_drawdown"] - DD_TOL
        for p in (full, rec)
    )
    k4 = (
        cand_metrics[full]["sharpe"] >= vw_metrics[full]["sharpe"] + 0.05
        and cand_metrics[full]["ir"] >= 0.30
    )
    k5 = (
        cand_metrics[full]["cagr"] > null_p95
        and junk_full_cagr <= vw_metrics[full]["cagr"] - 0.0100
    )
    k6 = (
        stress_cagr[full] > vw_metrics[full]["cagr"]
        and stress_cagr[rec] > mkt_metrics[rec]["cagr"]
        and stress_cagr[rec] > vw_metrics[rec]["cagr"]
    )
    return {
        "K1_cagr_plus_50bp": bool(k1),
        "K2_beats_all_subperiods": bool(k2),
        "K3_drawdown": bool(k3),
        "K4_sharpe_and_ir": bool(k4),
        "K5_null_and_junk": bool(k5),
        "K6_cost_stress": bool(k6),
    }


def evaluate_kill_tests(
    metrics: dict[str, dict[str, dict[str, float]]],
    sleeve_metrics: dict[str, dict[str, float]],
    null_p95_p: float,
    null_p95_op: float,
    stress_cagr_p: dict[str, float],
    stress_cagr_op: dict[str, float],
) -> dict:
    """Evaluate K1-K7 for P, K1-K6 for C_OP, and the pre-registered OP-only simplification rule."""
    full = FULL_PERIOD_NAME
    p_k1_6 = _eval_k1_k6(
        metrics["P"], metrics["Mkt"], metrics["VW_Big"],
        metrics["Junk"][full]["cagr"], null_p95_p, stress_cagr_p,
    )
    k7 = (
        sleeve_metrics["S_a"]["cagr"] > sleeve_metrics["U_a"]["cagr"]
        and sleeve_metrics["S_b"]["cagr"] > sleeve_metrics["U_b"]["cagr"]
        and sleeve_metrics["S_c"]["cagr"] > sleeve_metrics["U_c"]["cagr"]
    )
    tests = {**p_k1_6, "K7_no_dead_sleeve": bool(k7)}
    p_passed = all(tests.values())
    tests["passed"] = bool(p_passed)

    c_op_k1_6 = _eval_k1_k6(
        metrics["C_OP"], metrics["Mkt"], metrics["VW_Big"],
        sleeve_metrics["J_a"]["cagr"], null_p95_op, stress_cagr_op,
    )
    c_op_passed = all(c_op_k1_6.values())
    c_op_k1_6["passed"] = bool(c_op_passed)

    beats_p_both = (
        metrics["C_OP"][full]["cagr"] > metrics["P"][full]["cagr"]
        and metrics["C_OP"][full]["sharpe"] > metrics["P"][full]["sharpe"]
    )
    op_only = bool(p_passed and c_op_passed and beats_p_both)

    if op_only:
        selected_rule = "OP-only"
        candidate = "D4_OP_only"
    elif p_passed:
        selected_rule = "three-signal"
        candidate = "D4"
    else:
        selected_rule = None
        candidate = None

    return {
        "tests": tests,
        "c_op_tests": c_op_k1_6,
        "c_op_beats_p_both": bool(beats_p_both),
        "op_only_simplification": op_only,
        "selected_rule": selected_rule,
        "candidate": candidate,
    }


# --- full design runner ------------------------------------------------------------------------

def _cols_bivariate(col_map: dict[tuple[int, int], str], qs: tuple[int, ...]) -> list[str]:
    return [col_map[(me, q)] for me in BIG_ME for q in qs]


def run_design(
    op_data: dict,
    inv_data: dict,
    ni_data: dict,
    mkt: pd.Series,
    rf: pd.Series,
) -> dict:
    # Enforce design end date on every input
    for name, obj in (("op", op_data["returns"]), ("inv", inv_data["returns"]),
                      ("ni", ni_data["returns"]), ("mkt", mkt), ("rf", rf)):
        if obj.index.max() > DESIGN_END:
            raise ValueError(f"{name} exceeds {DESIGN_END}: {obj.index.max()}")

    # Timing assertion per dataset (beginning-of-month caps at row t)
    op_all_cols = _cols_bivariate(op_data["col_map"], ALL_Q)
    inv_all_cols = _cols_bivariate(inv_data["col_map"], ALL_Q)
    ni_all_cols = [ni_data["col_map"][g] for g in NI_ALL]

    timing = [
        check_timing("ME x OP (ME4-ME5, 10 cells)", op_data["returns"], op_data["firms"], op_data["size"], op_all_cols),
        check_timing("ME x INV (ME4-ME5, 10 cells)", inv_data["returns"], inv_data["firms"], inv_data["size"], inv_all_cols),
        check_timing("NI (7 disjoint groups)", ni_data["returns"], ni_data["firms"], ni_data["size"], ni_all_cols),
    ]

    # Sleeves, universes, and junk series (gross)
    ni_eq = bool(ni_data["equal_weight_fallback"])
    s_a_gross = cap_weighted_return(op_data["returns"], op_data["firms"], op_data["size"], _cols_bivariate(op_data["col_map"], OP_KEEP_Q))
    u_a = cap_weighted_return(op_data["returns"], op_data["firms"], op_data["size"], op_all_cols)
    j_a = cap_weighted_return(op_data["returns"], op_data["firms"], op_data["size"], _cols_bivariate(op_data["col_map"], OP_JUNK_Q))

    s_b_gross = cap_weighted_return(inv_data["returns"], inv_data["firms"], inv_data["size"], _cols_bivariate(inv_data["col_map"], INV_KEEP_Q))
    u_b = cap_weighted_return(inv_data["returns"], inv_data["firms"], inv_data["size"], inv_all_cols)
    j_b = cap_weighted_return(inv_data["returns"], inv_data["firms"], inv_data["size"], _cols_bivariate(inv_data["col_map"], INV_JUNK_Q))

    s_c_gross = cap_weighted_return(ni_data["returns"], ni_data["firms"], ni_data["size"], [ni_data["col_map"][g] for g in NI_KEEP], equal_weight=ni_eq)
    u_c = cap_weighted_return(ni_data["returns"], ni_data["firms"], ni_data["size"], ni_all_cols, equal_weight=ni_eq)
    j_c = cap_weighted_return(ni_data["returns"], ni_data["firms"], ni_data["size"], [ni_data["col_map"][g] for g in NI_JUNK], equal_weight=ni_eq)

    eval_idx = pd.period_range(EVAL_START, EVAL_END, freq="M", name="month")
    needed = {
        "S_a_gross": s_a_gross.reindex(eval_idx),
        "S_b_gross": s_b_gross.reindex(eval_idx),
        "S_c_gross": s_c_gross.reindex(eval_idx),
        "J_a": j_a.reindex(eval_idx),
        "J_b": j_b.reindex(eval_idx),
        "J_c": j_c.reindex(eval_idx),
        "U_a": u_a.reindex(eval_idx),
        "U_b": u_b.reindex(eval_idx),
        "U_c": u_c.reindex(eval_idx),
        "Mkt": mkt.reindex(eval_idx),
        "RF": rf.reindex(eval_idx),
    }
    for k, s in needed.items():
        if s.isna().any():
            missing = s.index[s.isna()][:5].tolist()
            raise ValueError(f"missing values in {k} over {EVAL_START}..{EVAL_END}: {missing}")

    vw_big = needed["U_a"]
    rf_ev = needed["RF"]
    mkt_ev = needed["Mkt"]

    sleeve_df = pd.DataFrame({"a": needed["S_a_gross"], "b": needed["S_b_gross"], "c": needed["S_c_gross"]})
    junk_df = pd.DataFrame({"a": needed["J_a"], "b": needed["J_b"], "c": needed["J_c"]})

    # Portfolios
    p_net = simulate_blended_portfolio(sleeve_df, COST_PER_SIDE, ANNUAL_CONSTITUENT_COST)
    p_stress = simulate_blended_portfolio(sleeve_df, COST_PER_SIDE * STRESS_MULT, ANNUAL_CONSTITUENT_COST * STRESS_MULT)
    c_op = apply_annual_july_cost(needed["S_a_gross"], ANNUAL_CONSTITUENT_COST)
    c_op_stress = apply_annual_july_cost(needed["S_a_gross"], ANNUAL_CONSTITUENT_COST * STRESS_MULT)
    junk_mirror = simulate_blended_portfolio(junk_df, 0.0, 0.0)

    # Standalone sleeves (full 10 bp/yr in July, no reset cost)
    s_a_net = apply_annual_july_cost(needed["S_a_gross"], ANNUAL_CONSTITUENT_COST)
    s_b_net = apply_annual_july_cost(needed["S_b_gross"], ANNUAL_CONSTITUENT_COST)
    s_c_net = apply_annual_july_cost(needed["S_c_gross"], ANNUAL_CONSTITUENT_COST)

    series_map = {
        "P": p_net,
        "C_OP": c_op,
        "Junk": junk_mirror,
        "Mkt": mkt_ev,
        "VW_Big": vw_big,
    }
    metrics: dict[str, dict[str, dict[str, float]]] = {k: {} for k in series_map}
    for pname, (s, e) in PERIODS.items():
        sl = (eval_idx >= s) & (eval_idx <= e)
        for name, ser in series_map.items():
            metrics[name][pname] = compute_metrics(ser.loc[sl], rf_ev.loc[sl], vw_big.loc[sl])

    # Stress CAGRs
    stress_cagr_p = {}
    stress_cagr_op = {}
    for pname in (FULL_PERIOD_NAME, RECENT_PERIOD_NAME):
        s, e = PERIODS[pname]
        sl = (eval_idx >= s) & (eval_idx <= e)
        stress_cagr_p[pname] = compute_metrics(p_stress.loc[sl], rf_ev.loc[sl])["cagr"]
        stress_cagr_op[pname] = compute_metrics(c_op_stress.loc[sl], rf_ev.loc[sl])["cagr"]

    # Standalone sleeve metrics vs own universe (full sample)
    sleeve_series = {
        "S_a": (s_a_net, needed["U_a"]),
        "J_a": (needed["J_a"], needed["U_a"]),
        "U_a": (needed["U_a"], needed["U_a"]),
        "S_b": (s_b_net, needed["U_b"]),
        "J_b": (needed["J_b"], needed["U_b"]),
        "U_b": (needed["U_b"], needed["U_b"]),
        "S_c": (s_c_net, needed["U_c"]),
        "J_c": (needed["J_c"], needed["U_c"]),
        "U_c": (needed["U_c"], needed["U_c"]),
    }
    sleeve_metrics = {
        name: compute_metrics(ser, rf_ev, univ)
        for name, (ser, univ) in sleeve_series.items()
    }

    # Random-exclusion null
    null = run_random_exclusion_null(
        op_data, inv_data, ni_data, eval_idx,
        n_draws=NULL_DRAWS, seed=NULL_SEED,
        cost_per_side=COST_PER_SIDE, annual_cost=ANNUAL_CONSTITUENT_COST,
    )
    p_obs_cagr = metrics["P"][FULL_PERIOD_NAME]["cagr"]
    op_obs_cagr = metrics["C_OP"][FULL_PERIOD_NAME]["cagr"]
    null_pct_p = float(np.mean(null["draws_p"] < p_obs_cagr) * 100.0)
    null_pct_op = float(np.mean(null["draws_op"] < op_obs_cagr) * 100.0)

    kt = evaluate_kill_tests(
        metrics, sleeve_metrics,
        null["p_summary"]["p95"], null["op_summary"]["p95"],
        stress_cagr_p, stress_cagr_op,
    )

    return {
        "eval_range": f"{EVAL_START}..{EVAL_END}",
        "n_months": len(eval_idx),
        "ni_equal_weight_fallback": ni_eq,
        "timing": timing,
        "metrics": metrics,
        "sleeve_metrics": sleeve_metrics,
        "stress_cagr_p": stress_cagr_p,
        "stress_cagr_op": stress_cagr_op,
        "null": {
            "n_draws": null["n_draws"],
            "seed": null["seed"],
            "n_formation_years": null["n_formation_years"],
            "p_summary": null["p_summary"],
            "op_summary": null["op_summary"],
            "p_percentile": null_pct_p,
            "op_percentile": null_pct_op,
        },
        **kt,
    }


# --- report & logging --------------------------------------------------------------------------

def _fmt_cell(m: dict[str, float]) -> str:
    ir_str = f"{m['ir']:+.2f}" if np.isfinite(m["ir"]) else "-"
    return f"{m['cagr']:+.2%} / {m['sharpe']:.2f} / {m['max_drawdown']:.1%} / {ir_str}"


def format_report(res: dict) -> str:
    ni_note = (
        "EQUAL-WEIGHT FALLBACK (NI zip lacked monthly firm-count/size blocks; weighted equally among groups with a return)"
        if res["ni_equal_weight_fallback"]
        else "Cap-weighted (row-t beginning-of-month firm count x average size)"
    )
    lines = [
        "# D4 \"Clean SPY\" proxy design stage (Ken French monthly, <= 2005-12)",
        "",
        "Plan: [PLAN.md](PLAN.md). Evaluation window: "
        f"`{res['eval_range']}` ({res['n_months']} months). "
        "Row-t (beginning-of-month) cap weighting everywhere. "
        "June-close resets (effective July) with drift between resets. "
        "Costs: 6 bp/side on |target - drifted| sleeve weights at June reset + 10 bp/yr in July (stress: 3x both). "
        "Standalone sleeves (`S_a`, `S_b`, `S_c`, `C_OP`) pay full 10 bp/yr in July and no reset cost. "
        "Cells show `CAGR / Sharpe (excess of RF) / worst month-end DD / IR vs VW_Big`.",
        "",
        f"NI weighting: **{ni_note}**.",
        "",
        "## Timing assertion (beginning-of-month caps at row t)",
        "",
        "| Dataset | corr(d log cap_t, r_{t-1}) | corr(d log cap_t, r_t) | Lead | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for t in res["timing"]:
        if t["skipped"]:
            lines.append(f"| {t['name']} | (skipped: equal-weight fallback) | - | - | N/A |")
        else:
            lines.append(
                f"| {t['name']} | {t['corr_prev']:.4f} | {t['corr_same']:.4f} | "
                f"{t['lead']:+.4f} | {'PASS' if t['ok'] else 'FAIL'} |"
            )

    lines += [
        "",
        "## Performance by period",
        "",
        "| Period | P (net) | C_OP (net) | Junk mirror (gross) | Mkt | VW_Big |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pname in PERIODS:
        row = [pname] + [_fmt_cell(res["metrics"][k][pname]) for k in ("P", "C_OP", "Junk", "Mkt", "VW_Big")]
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "## Standalone sleeves vs own universe (1963-07..2005-12)",
        "",
        "| Series | CAGR | Sharpe | Worst DD | IR vs own univ |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in ("S_a", "J_a", "U_a", "S_b", "J_b", "U_b", "S_c", "J_c", "U_c"):
        m = res["sleeve_metrics"][k]
        ir_str = f"{m['ir']:+.2f}" if np.isfinite(m["ir"]) else "-"
        lines.append(f"| {k} | {m['cagr']:+.2%} | {m['sharpe']:.2f} | {m['max_drawdown']:.1%} | {ir_str} |")

    nl = res["null"]
    ps = nl["p_summary"]
    os_ = nl["op_summary"]
    lines += [
        "",
        f"## Random-exclusion null ({nl['n_draws']} draws, seed {nl['seed']}, {nl['n_formation_years']} formation years)",
        "",
        "| Portfolio | Observed CAGR | Percentile | p5 | p25 | p50 | p75 | p90 | p95 | p99 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| P (3-sleeve) | {res['metrics']['P'][FULL_PERIOD_NAME]['cagr']:+.2%} | {nl['p_percentile']:.1f}th | "
        f"{ps['p5']:+.2%} | {ps['p25']:+.2%} | {ps['p50']:+.2%} | {ps['p75']:+.2%} | {ps['p90']:+.2%} | {ps['p95']:+.2%} | {ps['p99']:+.2%} |",
        f"| C_OP (OP-only) | {res['metrics']['C_OP'][FULL_PERIOD_NAME]['cagr']:+.2%} | {nl['op_percentile']:.1f}th | "
        f"{os_['p5']:+.2%} | {os_['p25']:+.2%} | {os_['p50']:+.2%} | {os_['p75']:+.2%} | {os_['p90']:+.2%} | {os_['p95']:+.2%} | {os_['p99']:+.2%} |",
        "",
        "## 3x cost stress (18 bp/side reset, 30 bp/yr in July)",
        "",
        "| Period | P stress CAGR | C_OP stress CAGR | Mkt CAGR | VW_Big CAGR |",
        "|---|---:|---:|---:|---:|",
    ]
    for pname in (FULL_PERIOD_NAME, RECENT_PERIOD_NAME):
        lines.append(
            f"| {pname} | {res['stress_cagr_p'][pname]:+.2%} | {res['stress_cagr_op'][pname]:+.2%} | "
            f"{res['metrics']['Mkt'][pname]['cagr']:+.2%} | {res['metrics']['VW_Big'][pname]['cagr']:+.2%} |"
        )

    t = res["tests"]
    ct = res["c_op_tests"]
    lines += [
        "",
        "## Kill tests (PLAN K1-K7)",
        "",
        "| Test | P (3-sleeve) | C_OP (simplification check) |",
        "|---|---|---|",
        f"| K1. Full CAGR >= Mkt+0.50% and >= VW_Big+0.50% | {'PASS' if t['K1_cagr_plus_50bp'] else 'FAIL'} | {'PASS' if ct['K1_cagr_plus_50bp'] else 'FAIL'} |",
        f"| K2. CAGR > Mkt and > VW_Big in all 3 sub-periods | {'PASS' if t['K2_beats_all_subperiods'] else 'FAIL'} | {'PASS' if ct['K2_beats_all_subperiods'] else 'FAIL'} |",
        f"| K3. Worst DD <= Mkt and VW_Big (full & 1992-2005) | {'PASS' if t['K3_drawdown'] else 'FAIL'} | {'PASS' if ct['K3_drawdown'] else 'FAIL'} |",
        f"| K4. Sharpe >= VW_Big+0.05 and IR >= 0.30 | {'PASS' if t['K4_sharpe_and_ir'] else 'FAIL'} | {'PASS' if ct['K4_sharpe_and_ir'] else 'FAIL'} |",
        f"| K5. CAGR > null p95 and junk trails VW_Big >= 1.00% | {'PASS' if t['K5_null_and_junk'] else 'FAIL'} | {'PASS' if ct['K5_null_and_junk'] else 'FAIL'} |",
        f"| K6. 3x cost stress (full > VW_Big; 1992-2005 > both) | {'PASS' if t['K6_cost_stress'] else 'FAIL'} | {'PASS' if ct['K6_cost_stress'] else 'FAIL'} |",
        f"| K7. No dead sleeve (each S_i > U_i full sample) | {'PASS' if t['K7_no_dead_sleeve'] else 'FAIL'} | (n/a) |",
        f"| **ALL PASS** | **{'PASS' if t['passed'] else 'FAIL'}** | **{'PASS' if ct['passed'] else 'FAIL'}** |",
        "",
        f"OP-only simplification (P passes K1-K7, C_OP passes K1-K6, C_OP beats P on CAGR & Sharpe): "
        f"**{'YES -> OP-only' if res['op_only_simplification'] else 'NO'}** "
        f"(C_OP beats P on both: {'yes' if res['c_op_beats_p_both'] else 'no'}).",
        "",
        f"**Candidate: {res['candidate'] or 'none'}** (selected rule: {res['selected_rule'] or 'none'}).",
        "",
        "## Proxy and survivorship notes",
        "",
        "- Three separate sorts blended 1/3 each is a proxy, not a stock-level intersection; NI portfolios include all sizes (value-weighted unless fallback is active); NYSE breakpoints differ from a top-500 cut; monthly data hides intra-month falls; design period predates OP (2013) and INV (2015) publications.",
        f"- {SURVIVORSHIP_NOTE}",
    ]
    return "\n".join(lines) + "\n"


def _log_design_row(res: dict) -> str:
    sha = hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()
    name = "design_d4_clean_spy"
    existing = read_trials()
    if any(
        t["strategy"] == name and t["code_version"]["strategy_source_sha256"] == sha
        for t in existing
    ):
        return f"{name}: already logged"
    tid = log_trial_record(
        name=name,
        class_path="research.design_round3.clean_spy",
        idea="Design stage D4: Clean SPY proxy (1/3 large-cap OP3-5, 1/3 large-cap INV1-3, 1/3 low NI) on Ken French monthly portfolios <= 2005-12.",
        params={
            "eval_start": str(EVAL_START),
            "eval_end": str(EVAL_END),
            "cost_per_side": COST_PER_SIDE,
            "annual_constituent_cost": ANNUAL_CONSTITUENT_COST,
            "stress_mult": STRESS_MULT,
            "null_draws": NULL_DRAWS,
            "null_seed": NULL_SEED,
        },
        source_sha=sha,
        results={},
        extra={
            "kind": "design",
            "round": "design_round3",
            "tests": res["tests"],
            "c_op_tests": res["c_op_tests"],
            "op_only_simplification": res["op_only_simplification"],
            "selected_rule": res["selected_rule"],
            "candidate": res["candidate"],
            "ni_equal_weight_fallback": res["ni_equal_weight_fallback"],
        },
    )
    return f"{name}: trial {tid}"


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    french.download()
    french_quality.download()
    op_data = french_quality.load_op()
    inv_data = french_quality.load_inv()
    ni_data = french_quality.load_ni()
    mkt = french.market_returns()
    rf = french.rf()

    res = run_design(op_data, inv_data, ni_data, mkt, rf)
    text = format_report(res)

    if "--log" in argv:
        logged = _log_design_row(res)
        text += "\nLogged: " + logged + "\n"

    OUT.write_text(text, encoding="utf-8")
    print(f"Report -> {OUT}")


if __name__ == "__main__":
    main()
