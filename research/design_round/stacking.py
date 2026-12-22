"""
D1 return-stacking design stage (research/design_round/PLAN.md, section D1).

50% synthetic SSO (or plain S&P 1x when the brake is active) + 25% gold slot + 25% Treasury slot.
All data is trimmed to <= 2005-12 and asserted on load. Nothing from this design stage enters the
screen, gates, or 2007-2023 results.

Usage: python -m research.design_round.stacking [--log]
"""

from __future__ import annotations

import hashlib
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import deep_history, gold
from research.trials.log import log_trial_record, read_trials
from shared.universe import etf, ref

OUT = Path(__file__).resolve().parent / "stacking_design.md"

DESIGN_END = pd.Period("2005-12", "M")
DESIGN_END_TS = pd.Timestamp("2005-12-31")

SSO_COST_PER_YEAR = 0.0163          # 0.90% fee + 0.73% measured gap to real SSO
STRESS_ADD_PRE_1990 = 0.0150        # +1.50%/yr before 1990-01-01
STRESS_ADD_FROM_1990 = 0.0050       # +0.50%/yr from 1990-01-01
STRESS_SWITCH_DATE = pd.Timestamp("1990-01-01")

GOLD_FEE_PER_YEAR = 0.0040          # 0.40%/yr (GLD)
TREASURY_FEE_PER_YEAR = 0.0015      # 0.15%/yr (IEF)
COST_PER_SIDE = 0.0006              # 6 bp per side on monthly weight changes
GOLD_VOL_SCALE = 1.22               # ~sqrt(3/2), undoing monthly-averaging smoothing

PERIODS: dict[str, tuple[str, str]] = {
    "1973-2005": ("1973-01", "2005-12"),
    "1973-1989": ("1973-01", "1989-12"),
    "1990-2005": ("1990-01", "2005-12"),
    "1981-2005": ("1981-01", "2005-12"),
    "1975-2005": ("1975-01", "2005-12"),
}

INSTRUMENTS = ("sso", "sp", "gold", "treasury", "bills")
BASE_VARIANTS = ("V0", "V0B", "V1", "V2")


# --- core math ---------------------------------------------------------------------------------

def bey_from_discount(d):
    """Bond-equivalent yield from a 13-week Treasury bill discount rate (decimal)."""
    return 365.0 * d / (360.0 - 91.0 * d)


def synthetic_sso_daily(
    sp_ret: pd.Series,
    bill_daily: pd.Series,
    cost_per_year: float | pd.Series = SSO_COST_PER_YEAR,
) -> pd.Series:
    """Daily synthetic SSO return: 2 * sp_ret - bill_daily - cost_per_year / 252."""
    return 2.0 * sp_ret - bill_daily - cost_per_year / 252.0


def treasury_month_return(y0, y1):
    """Exact monthly total return of a 10y par bond (semiannual coupons, 9y11m left).

    y0, y1 are annualized yields as decimals. Dirty price, coupon accrual included.
    """
    d = (1.0 + y1 / 2.0) ** (-20.0)
    return (1.0 + y1 / 2.0) ** (1.0 / 6.0) * ((y0 / y1) * (1.0 - d) + d) - 1.0


def _compounded_12m(r: pd.Series) -> pd.Series:
    return (1.0 + r).rolling(12).apply(np.prod, raw=True) - 1.0


def scale_gold_deviations(gold_ret: pd.Series, scale: float = GOLD_VOL_SCALE) -> pd.Series:
    """Scale monthly gold return deviations from their full-sample mean."""
    mean = gold_ret.mean()
    return mean + scale * (gold_ret - mean)


# --- monthly series builder --------------------------------------------------------------------

def build_monthly_data(
    close: pd.DataFrame,
    gold_prices: pd.Series,
    *,
    design_end_ts: pd.Timestamp = DESIGN_END_TS,
    design_end_period: pd.Period = DESIGN_END,
) -> dict[str, pd.Series]:
    """Build month-end return and signal series strictly <= design_end."""
    if close.index.max() > design_end_ts:
        raise ValueError(f"daily panel exceeds {design_end_ts.date()}: {close.index.max().date()}")
    if gold_prices.index.max() > design_end_period:
        raise ValueError(f"gold prices exceed {design_end_period}: {gold_prices.index.max()}")

    sp_idx = close[etf("broad_index")].dropna().sort_index()
    irx = close[ref("yield_3m")].reindex(sp_idx.index).ffill()
    tnx = close[ref("yield_10y")].reindex(sp_idx.index).ffill()

    sp_ret_daily = sp_idx.pct_change()
    bey_daily = bey_from_discount(irx / 100.0)
    bill_daily = (1.0 + bey_daily.shift(1)) ** (1.0 / 252.0) - 1.0

    sso_daily = synthetic_sso_daily(sp_ret_daily, bill_daily, SSO_COST_PER_YEAR)
    stress_cost = pd.Series(
        np.where(
            sp_idx.index < STRESS_SWITCH_DATE,
            SSO_COST_PER_YEAR + STRESS_ADD_PRE_1990,
            SSO_COST_PER_YEAR + STRESS_ADD_FROM_1990,
        ),
        index=sp_idx.index,
        dtype=float,
    )
    sso_daily_stress = synthetic_sso_daily(sp_ret_daily, bill_daily, stress_cost)

    months = sp_idx.index.to_period("M")
    sp_eom = sp_idx.groupby(months).last()
    sp_eom.index.name = "month"
    sp_ret_m = sp_eom.pct_change()

    sso_ret_m = (1.0 + sso_daily).groupby(months).prod(min_count=1) - 1.0
    sso_ret_m.index.name = "month"
    sso_stress_ret_m = (1.0 + sso_daily_stress).groupby(months).prod(min_count=1) - 1.0
    sso_stress_ret_m.index.name = "month"

    bey_eom = bey_daily.groupby(months).last()
    bey_eom.index.name = "month"
    bill_ret_m = (1.0 + bey_eom.shift(1)) ** (1.0 / 12.0) - 1.0

    tnx_eom = (tnx / 100.0).groupby(months).last()
    tnx_eom.index.name = "month"
    treasury_ret_m = pd.Series(
        treasury_month_return(tnx_eom.shift(1), tnx_eom),
        index=tnx_eom.index,
        dtype=float,
        name="treasury",
    )

    gold_s = gold_prices.sort_index()
    gold_ret_m = gold_s.pct_change().reindex(sp_ret_m.index)
    gold_ret_m.name = "gold"

    sma200 = sp_idx.rolling(200).mean()
    sp_below_sma200 = (sp_idx < sma200).where(sma200.notna()).groupby(months).last()
    sp_below_sma200.index.name = "month"

    return {
        "sp_ret": sp_ret_m,
        "sso_ret": sso_ret_m,
        "sso_stress_ret": sso_stress_ret_m,
        "bill_ret": bill_ret_m,
        "treasury_ret": treasury_ret_m,
        "gold_ret": gold_ret_m,
        "sp_below_sma200": sp_below_sma200,
    }


def compute_signals(data: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Compute next-month hold decisions from data available at month-end t.

    - gold_hold[t+1]: gold 12m return from t-13 to t-1 (one extra lag) > bills over the same months.
    - treasury_hold[t+1]: treasury trailing 12m return (t-11..t) > bills over the same months.
    - brake_on[t+1]: S&P TR index < 200-trading-day SMA at month-end t.
    """
    bills_12m = _compounded_12m(data["bill_ret"])
    gold_12m_lag = _compounded_12m(data["gold_ret"]).shift(1)
    bills_12m_lag = bills_12m.shift(1)
    treasury_12m = _compounded_12m(data["treasury_ret"])

    gold_on = (gold_12m_lag > bills_12m_lag).where(gold_12m_lag.notna() & bills_12m_lag.notna())
    treasury_on = (treasury_12m > bills_12m).where(treasury_12m.notna() & bills_12m.notna())
    brake_on = data["sp_below_sma200"]

    return {
        "gold_hold": gold_on.shift(1),
        "treasury_hold": treasury_on.shift(1),
        "brake_on": brake_on.shift(1),
    }


# --- portfolio simulation ----------------------------------------------------------------------

def simulate_portfolio(
    data: dict[str, pd.Series],
    *,
    gold_hold: pd.Series,
    treasury_hold: pd.Series,
    brake_on: pd.Series,
    use_stress_sso: bool = False,
    gold_ret_override: pd.Series | None = None,
    cost_per_side: float = COST_PER_SIDE,
    gold_fee_per_year: float = GOLD_FEE_PER_YEAR,
    treasury_fee_per_year: float = TREASURY_FEE_PER_YEAR,
    start: str = "1973-01",
    end: str = "2005-12",
) -> pd.Series:
    """Simulate monthly portfolio returns with drifted-weight rebalancing costs."""
    sso_ret = data["sso_stress_ret"] if use_stress_sso else data["sso_ret"]
    gold_ret_raw = gold_ret_override if gold_ret_override is not None else data["gold_ret"]

    idx = data["sp_ret"].index
    start_p, end_p = pd.Period(start, "M"), pd.Period(end, "M")
    idx = idx[(idx >= start_p) & (idx <= end_p)]

    prev_drift: np.ndarray | None = None
    out_rets: list[float] = []
    out_idx: list[pd.Period] = []

    gold_fee_m = gold_fee_per_year / 12.0
    treasury_fee_m = treasury_fee_per_year / 12.0

    for m in idx:
        r_sso = float(sso_ret.loc[m])
        r_sp = float(data["sp_ret"].loc[m])
        r_gold_net = float(gold_ret_raw.loc[m]) - gold_fee_m
        r_tr_net = float(data["treasury_ret"].loc[m]) - treasury_fee_m
        r_bill = float(data["bill_ret"].loc[m])

        b_on = bool(brake_on.loc[m]) if pd.notna(brake_on.loc[m]) else False
        g_on = bool(gold_hold.loc[m]) if pd.notna(gold_hold.loc[m]) else False
        t_on = bool(treasury_hold.loc[m]) if pd.notna(treasury_hold.loc[m]) else False

        target = np.zeros(len(INSTRUMENTS), dtype=float)
        # (sso, sp, gold, treasury, bills)
        if b_on:
            target[1] = 0.50
        else:
            target[0] = 0.50
        if g_on:
            target[2] += 0.25
        else:
            target[4] += 0.25
        if t_on:
            target[3] += 0.25
        else:
            target[4] += 0.25

        asset_rets = np.array([r_sso, r_sp, r_gold_net, r_tr_net, r_bill], dtype=float)
        if prev_drift is None:
            cost = 0.0
        else:
            turnover = float(np.abs(target - prev_drift).sum())
            cost = cost_per_side * turnover

        gross = float(np.dot(target, asset_rets))
        net = gross - cost

        # Update drifted weights at month-end for next month's rebalance cost.
        end_vals = target * (1.0 + asset_rets)
        total_end = float(end_vals.sum())
        prev_drift = end_vals / total_end if total_end > 0.0 else target.copy()

        out_rets.append(net)
        out_idx.append(m)

    return pd.Series(out_rets, index=pd.PeriodIndex(out_idx, freq="M", name="month"), dtype=float)


def compute_metrics(returns: pd.Series) -> dict[str, float]:
    """Monthly CAGR, rf0 annualised Sharpe, and worst month-end drawdown (negative)."""
    r = returns.dropna()
    if len(r) == 0:
        return {"cagr": float("nan"), "sharpe": float("nan"), "max_drawdown": float("nan")}
    arr = r.to_numpy(dtype=float)
    cagr = float(np.prod(1.0 + arr) ** (12.0 / len(arr)) - 1.0)
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sharpe = float(np.mean(arr) / std * np.sqrt(12.0)) if std > 0.0 else 0.0
    eq = np.concatenate(([1.0], np.cumprod(1.0 + arr)))
    peaks = np.maximum.accumulate(eq)
    dd = eq / peaks - 1.0
    max_dd = float(np.min(dd))
    return {"cagr": cagr, "sharpe": sharpe, "max_drawdown": max_dd}


def slice_period(s: pd.Series, start: str, end: str) -> pd.Series:
    return s[(s.index >= pd.Period(start, "M")) & (s.index <= pd.Period(end, "M"))]


def slot_contribution_over_bills(
    asset_ret: pd.Series,
    bill_ret: pd.Series,
    hold: pd.Series,
    fee_per_year: float,
    start: str,
    end: str,
) -> float:
    """Annualised mean monthly (slot return - bills), after fee; 0 when holding bills."""
    idx = asset_ret.index[(asset_ret.index >= pd.Period(start, "M")) & (asset_ret.index <= pd.Period(end, "M"))]
    r_asset = asset_ret.reindex(idx) - fee_per_year / 12.0
    r_bill = bill_ret.reindex(idx)
    h = hold.reindex(idx).fillna(False).astype(bool)
    slot_ret = np.where(h.to_numpy(), r_asset.to_numpy(), r_bill.to_numpy())
    excess = slot_ret - r_bill.to_numpy()
    return float(np.mean(excess) * 12.0)


# --- kill tests --------------------------------------------------------------------------------

def evaluate_kill_tests(
    metrics: dict[str, dict[str, dict[str, float]]],
    slot_contrib: dict[str, dict[str, dict[str, float]]],
    market: dict[str, dict[str, float]],
) -> dict:
    """Evaluate PLAN kill tests 1-5 for V1 and V2, returning per-test results and candidate."""
    tests: dict[str, dict] = {}
    for v, ctrl in (("V1", "V0"), ("V2", "V0B")):
        t1 = all(
            metrics[v][p]["cagr"] > market[p]["cagr"]
            for p in ("1973-1989", "1990-2005", "1981-2005", "1975-2005")
        )
        t2 = all(
            metrics[v][p]["max_drawdown"] >= market[p]["max_drawdown"]
            and metrics[f"{v}_gold_scaled"][p]["max_drawdown"] >= market[p]["max_drawdown"]
            for p in ("1973-2005", "1975-2005")
        )
        t3 = (
            metrics[v]["1973-2005"]["cagr"] > metrics[ctrl]["1973-2005"]["cagr"]
            and metrics[v]["1973-2005"]["sharpe"] > metrics[ctrl]["1973-2005"]["sharpe"]
        )
        t4 = metrics[f"{v}_stress"]["1973-2005"]["cagr"] > market["1973-2005"]["cagr"]
        t5 = (
            slot_contrib[v]["gold"]["1973-2005"] > 0.0
            and slot_contrib[v]["gold"]["1981-2005"] > 0.0
            and slot_contrib[v]["treasury"]["1973-2005"] > 0.0
            and slot_contrib[v]["treasury"]["1981-2005"] > 0.0
            and metrics[f"{v}_no_gold"]["1973-2005"]["cagr"] > market["1973-2005"]["cagr"]
        )
        per_test = {
            "test_1_cagr_beats_market": bool(t1),
            "test_2_drawdown": bool(t2),
            "test_3_filter_adds": bool(t3),
            "test_4_cost_stress": bool(t4),
            "test_5_slots_and_no_gold": bool(t5),
        }
        tests[v] = {**per_test, "passed": bool(all(per_test.values()))}

    candidate = "V2" if tests["V2"]["passed"] else "V1" if tests["V1"]["passed"] else None
    return {"tests": tests, "candidate": candidate}


# --- runner & report ---------------------------------------------------------------------------

def run_design(data: dict[str, pd.Series]) -> dict:
    sig = compute_signals(data)
    idx = data["sp_ret"].index
    always_on = pd.Series(True, index=idx, dtype=bool)
    always_off = pd.Series(False, index=idx, dtype=bool)
    gold_scaled = scale_gold_deviations(
        slice_period(data["gold_ret"], "1973-01", "2005-12"),
        GOLD_VOL_SCALE,
    ).reindex(idx)

    configs = {
        "V0": dict(gold_hold=always_on, treasury_hold=always_on, brake_on=always_off),
        "V0B": dict(gold_hold=always_on, treasury_hold=always_on, brake_on=sig["brake_on"]),
        "V1": dict(gold_hold=sig["gold_hold"], treasury_hold=sig["treasury_hold"], brake_on=always_off),
        "V2": dict(gold_hold=sig["gold_hold"], treasury_hold=sig["treasury_hold"], brake_on=sig["brake_on"]),
        "V1_no_gold": dict(gold_hold=always_off, treasury_hold=sig["treasury_hold"], brake_on=always_off),
        "V2_no_gold": dict(gold_hold=always_off, treasury_hold=sig["treasury_hold"], brake_on=sig["brake_on"]),
        "V1_stress": dict(
            gold_hold=sig["gold_hold"], treasury_hold=sig["treasury_hold"],
            brake_on=always_off, use_stress_sso=True,
        ),
        "V2_stress": dict(
            gold_hold=sig["gold_hold"], treasury_hold=sig["treasury_hold"],
            brake_on=sig["brake_on"], use_stress_sso=True,
        ),
        "V1_gold_scaled": dict(
            gold_hold=sig["gold_hold"], treasury_hold=sig["treasury_hold"],
            brake_on=always_off, gold_ret_override=gold_scaled,
        ),
        "V2_gold_scaled": dict(
            gold_hold=sig["gold_hold"], treasury_hold=sig["treasury_hold"],
            brake_on=sig["brake_on"], gold_ret_override=gold_scaled,
        ),
    }

    returns = {name: simulate_portfolio(data, **cfg) for name, cfg in configs.items()}
    metrics = {
        name: {p: compute_metrics(slice_period(r, s, e)) for p, (s, e) in PERIODS.items()}
        for name, r in returns.items()
    }
    market = {
        p: compute_metrics(slice_period(data["sp_ret"], s, e))
        for p, (s, e) in PERIODS.items()
    }

    slot_contrib = {}
    for v in ("V1", "V2"):
        slot_contrib[v] = {
            "gold": {
                p: slot_contribution_over_bills(
                    data["gold_ret"], data["bill_ret"], sig["gold_hold"],
                    GOLD_FEE_PER_YEAR, *PERIODS[p],
                )
                for p in ("1973-2005", "1981-2005")
            },
            "treasury": {
                p: slot_contribution_over_bills(
                    data["treasury_ret"], data["bill_ret"], sig["treasury_hold"],
                    TREASURY_FEE_PER_YEAR, *PERIODS[p],
                )
                for p in ("1973-2005", "1981-2005")
            },
        }

    eval_res = evaluate_kill_tests(metrics, slot_contrib, market)
    return {
        "metrics": metrics,
        "market": market,
        "slot_contrib": slot_contrib,
        "tests": eval_res["tests"],
        "candidate": eval_res["candidate"],
    }


def _fmt_row(label: str, m: dict[str, dict[str, float]]) -> str:
    cells = [label]
    for p in PERIODS:
        x = m[p]
        cells.append(f"{x['cagr']:+.2%} / {x['sharpe']:.2f} / {x['max_drawdown']:.1%}")
    return "| " + " | ".join(cells) + " |"


def format_report(res: dict) -> str:
    lines = [
        "# D1 return-stacking design stage (data <= 2005-12)",
        "",
        "Plan: [PLAN.md](PLAN.md). Monthly portfolio returns, 6 bp per side on drifted-weight "
        "changes; synthetic SSO cost 1.63%/yr (stress +1.50% pre-1990, +0.50% from 1990); "
        "gold fee 0.40%/yr, Treasury fee 0.15%/yr. Cells show `CAGR / Sharpe (rf0) / worst fall`.",
        "",
        "| Variant | " + " | ".join(PERIODS) + " |",
        "|---|" + "---:|" * len(PERIODS),
        _fmt_row("Market (S&P TR)", res["market"]),
    ]
    for name in res["metrics"]:
        lines.append(_fmt_row(name, res["metrics"][name]))

    lines += [
        "",
        "## Per-slot annualised contribution over bills (after fee)",
        "",
        "| Variant | Slot | 1973-2005 | 1981-2005 |",
        "|---|---|---:|---:|",
    ]
    for v in ("V1", "V2"):
        for slot in ("gold", "treasury"):
            sc = res["slot_contrib"][v][slot]
            lines.append(f"| {v} | {slot} | {sc['1973-2005']:+.2%} | {sc['1981-2005']:+.2%} |")

    lines += [
        "",
        "## Kill tests (PLAN 1-5)",
        "",
        "| Test | V1 | V2 |",
        "|---|---|---|",
    ]
    test_labels = [
        ("test_1_cagr_beats_market", "1. CAGR > market (both halves, 1981-2005, 1975-2005)"),
        ("test_2_drawdown", "2. Drawdown <= market (1973-2005, 1975-2005; raw & gold x1.22)"),
        ("test_3_filter_adds", "3. Filter adds vs control (1973-2005 CAGR & Sharpe)"),
        ("test_4_cost_stress", "4. Stress SSO cost CAGR > market (1973-2005)"),
        ("test_5_slots_and_no_gold", "5. Both slots > bills & no-gold > market (1973-2005)"),
        ("passed", "**ALL PASS**"),
    ]
    for key, label in test_labels:
        v1 = "PASS" if res["tests"]["V1"][key] else "FAIL"
        v2 = "PASS" if res["tests"]["V2"][key] else "FAIL"
        lines.append(f"| {label} | {v1} | {v2} |")

    cand = res["candidate"] or "none"
    lines += [
        "",
        f"**Candidate: {cand}** (rule: V2 if passes, else V1 if passes, else none).",
    ]
    return "\n".join(lines) + "\n"


def _log_design_rows(res: dict) -> list[str]:
    sha = hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()
    existing = read_trials()
    logged = []
    for variant, name in (("V1", "design_d1_v1"), ("V2", "design_d1_v2")):
        if any(
            t["strategy"] == name and t["code_version"]["strategy_source_sha256"] == sha
            for t in existing
        ):
            logged.append(f"{name}: already logged")
            continue
        tid = log_trial_record(
            name=name,
            class_path="research.design_round.stacking",
            idea=(
                f"Design stage D1 ({variant}): 50% synthetic SSO"
                f"{' with 200d S&P brake' if variant == 'V2' else ''} "
                "+ 25% trend gold + 25% trend 10y Treasury (<= 2005-12)."
            ),
            params={
                "variant": variant,
                "sso_cost_per_year": SSO_COST_PER_YEAR,
                "gold_fee_per_year": GOLD_FEE_PER_YEAR,
                "treasury_fee_per_year": TREASURY_FEE_PER_YEAR,
                "cost_per_side": COST_PER_SIDE,
                "gold_vol_scale": GOLD_VOL_SCALE,
            },
            source_sha=sha,
            results={},
            extra={
                "kind": "design",
                "round": "design_round",
                "tests": res["tests"],
                "candidate": res["candidate"],
            },
        )
        logged.append(f"{name}: trial {tid}")
    return logged


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    gold.download()
    gold_prices = gold.gold_monthly()
    assert gold_prices.index.max() <= DESIGN_END, f"gold data exceeds {DESIGN_END}"

    panel = deep_history.build_panel()
    close = panel["close"]
    assert close.index.max() <= DESIGN_END_TS, f"deep history exceeds {DESIGN_END_TS.date()}"

    data = build_monthly_data(close, gold_prices)
    res = run_design(data)
    text = format_report(res)

    if "--log" in argv:
        logged = _log_design_rows(res)
        text += "\nLogged: " + ", ".join(logged) + "\n"

    OUT.write_text(text, encoding="utf-8")
    print(f"Report -> {OUT}")


if __name__ == "__main__":
    main()
