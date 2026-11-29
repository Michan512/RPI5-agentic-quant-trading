"""
The screen an agent idea must pass on research AND validation before it is submitted
to the promotion gates. Fixed: the agent can't change it.

It mirrors gate 1's own bar, so a holdout attempt is only spent on ideas that already
cleared it on the data the agent was allowed to see:
  - CAGR above buy-and-hold of the broad index, and above the 5% bank rate
  - worst fall no deeper than buy-and-hold's
  - turnover within gate 1's limit (300%/yr one-way)
  - strategies that hold single stocks must also beat a passive mix with the same stock
    share in equal-weight stocks plus their average non-stock holdings (owner 2026-11-29;
    for a pure stock picker this is the equal-weight universe)
"""

from __future__ import annotations

from research.data.splits import PERIODS
from research.gates import thresholds as T


_PANEL: dict = {}


def _panel():
    """Visible (non-holdout) price panel, loaded once per data version."""
    from research.data.loader import data_version, load_panel

    ver = data_version()
    if _PANEL.get("ver") != ver:
        _PANEL.update(ver=ver, panel=load_panel())
    return _PANEL["panel"]


def matched_mix_bar(avg_weights: dict | None) -> dict | None:
    """CAGR per period of each period's matched passive mix (trusted code on the host).
    None when the sandbox gave no average weights (then the screen uses equal-weight)."""
    if not avg_weights or getattr(T, "STOCK_BAR", "") != "matched_mix":
        return None
    from research.engine.backtest import run_backtest
    from research.strategies.matched_mix import MatchedMix

    panel = _panel()
    out = {}
    for p, (s, e) in PERIODS.items():
        mix = MatchedMix(avg_weights.get(p) or {})
        out[p] = {"cagr": run_backtest(mix, panel, s, e).metrics["cagr"], "stock_share": mix.share}
    return out


def screen(results: dict, bench: dict, holds_stocks: bool, mix_bar: dict | None = None) -> tuple[bool, list[str]]:
    reasons = []
    for p in PERIODS:
        m, bh = results[p], bench[p]["buy_hold_index"]
        if m["cagr"] <= bh["cagr"]:
            reasons.append(f"{p}: CAGR {m['cagr']:.1%} not above buy-and-hold {bh['cagr']:.1%}")
        if m["cagr"] <= T.BANK_RATE:
            reasons.append(f"{p}: CAGR {m['cagr']:.1%} not above the {T.BANK_RATE:.0%} bank rate")
        if m["max_drawdown"] < bh["max_drawdown"] - T.MAX_DRAWDOWN_VS_BUY_HOLD:
            reasons.append(f"{p}: worst fall {m['max_drawdown']:.1%} deeper than buy-and-hold's "
                           f"{bh['max_drawdown']:.1%}")
        if m["turnover_one_way_per_year"] > T.MAX_TURNOVER_ONE_WAY_PER_YEAR:
            reasons.append(f"{p}: turnover {m['turnover_one_way_per_year']:.0%}/yr above "
                           f"{T.MAX_TURNOVER_ONE_WAY_PER_YEAR:.0%}")
        if holds_stocks and mix_bar and p in mix_bar:
            bar = mix_bar[p]
            if m["cagr"] <= bar["cagr"]:
                reasons.append(f"{p}: holds stocks but CAGR {m['cagr']:.1%} not above the matched passive mix "
                               f"{bar['cagr']:.1%} ({bar['stock_share']:.0%} equal-weight stocks + its other holdings)")
        elif holds_stocks and m["cagr"] <= bench[p]["equal_weight_universe"]["cagr"]:
            reasons.append(f"{p}: holds stocks but CAGR {m['cagr']:.1%} not above equal-weight "
                           f"{bench[p]['equal_weight_universe']['cagr']:.1%}")
    return not reasons, reasons
