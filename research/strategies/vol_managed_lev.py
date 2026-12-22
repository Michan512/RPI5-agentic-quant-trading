"""
Volatility-managed S&P 500 with up to 1.5x exposure via SSO (pre-registered trial).

Inspired by Moreira & Muir (2017; inverse-volatility scaling) and Gayed & Bilello (2016;
leverage with a trend filter). Research-only exception to the no-leverage rule (owner
approval 2026-12-22); see research/trials/vol_managed_lev_plan.md.
"""

from __future__ import annotations

import math

import pandas as pd

from shared.strategy import PriceView, Strategy, is_rebalance_day
from shared.universe import etf, leveraged_etf

TARGET_VOL = 0.16
VOL_DAYS = 20
SMA_DAYS = 200
STEP = 0.25
DEFAULT_MAX_EXPOSURE = 1.5
LOOKBACK = 500


def exposure(weights: pd.Series | dict) -> float:
    """Effective equity exposure: w_SPY + 2 * w_SSO."""
    spy = etf("broad_index")
    sso = leveraged_etf("broad_index_2x")
    if isinstance(weights, dict):
        return float(weights.get(spy, 0.0) or 0.0) + 2.0 * float(weights.get(sso, 0.0) or 0.0)
    w = pd.Series(weights, dtype=float).fillna(0.0)
    return float(w.get(spy, 0.0)) + 2.0 * float(w.get(sso, 0.0))


class VolManagedLev(Strategy):
    name = "spy_vol_managed_lev"
    rebalance = "weekly"

    def __init__(self, max_exposure: float = DEFAULT_MAX_EXPOSURE, fixed_exposure: float | None = None):
        self.target_vol = TARGET_VOL
        self.vol_days = VOL_DAYS
        self.sma_days = SMA_DAYS
        self.step = STEP
        self.max_exposure = float(max_exposure)
        self.lookback = LOOKBACK
        self.fixed_exposure = None if fixed_exposure is None else float(fixed_exposure)

    def params(self) -> dict:
        return {
            "target_vol": self.target_vol,
            "vol_days": self.vol_days,
            "sma_days": self.sma_days,
            "step": self.step,
            "max_exposure": self.max_exposure,
            "lookback": self.lookback,
            "fixed_exposure": self.fixed_exposure,
        }

    @staticmethod
    def _weights_for(held: float, data: PriceView, spy: str, sso: str, shy: str) -> pd.Series:
        out: dict[str, float] = {}
        if held <= 1.0:
            if held > 0.0:
                out[spy] = held
            shy_w = 1.0 - held
            if shy_w > 0.0 and shy in data.close.columns and pd.notna(data.close[shy].iloc[-1]):
                out[shy] = shy_w
        else:
            sso_w = held - 1.0
            spy_w = 2.0 - held
            if sso_w > 0.0:
                out[sso] = sso_w
            if spy_w > 0.0:
                out[spy] = spy_w
        return pd.Series(out, dtype=float)

    def target_weights(self, data: PriceView) -> pd.Series:
        spy = etf("broad_index")
        shy = etf("short_bond")
        sso = leveraged_etf("broad_index_2x")

        dates = data.dates
        n = len(dates)
        if n == 0:
            return pd.Series(dtype=float)

        spy_close = data.close[spy]
        if sso in data.close.columns:
            sso_close = data.close[sso]
        else:
            sso_close = pd.Series(float("nan"), index=dates, dtype=float)

        if self.fixed_exposure is not None:
            has_sso = bool(pd.notna(sso_close.iloc[-1]))
            cap = self.max_exposure if has_sso else min(1.0, self.max_exposure)
            held = min(cap, max(0.0, self.fixed_exposure))
            return self._weights_for(held, data, spy, sso, shy)

        # Compute volatility and trend on the full view before restricting the band replay
        # so a ~756-row live view warms up identically to the full backtest.
        rets = spy_close.pct_change(fill_method=None)
        sigma20 = rets.rolling(self.vol_days).std(ddof=1) * math.sqrt(252.0)
        sma200 = spy_close.rolling(self.sma_days).mean()
        spy_count = spy_close.notna().cumsum()

        start_i = max(0, n - self.lookback)
        decision_idx = [i for i in range(start_i, n) if i == n - 1 or is_rebalance_day(dates, i, "weekly")]

        held = 0.0
        first = True
        for i in decision_idx:
            count = int(spy_count.iloc[i])
            px = spy_close.iloc[i]
            ma = sma200.iloc[i]
            has_sso = bool(pd.notna(sso_close.iloc[i]))
            if not has_sso or count < self.sma_days or pd.isna(px) or pd.isna(ma) or float(px) < float(ma):
                cap = min(1.0, self.max_exposure)
            else:
                cap = self.max_exposure

            if count < self.vol_days + 1:
                e_tgt = 0.0
            else:
                sig = sigma20.iloc[i]
                if pd.isna(sig) or float(sig) <= 0.0:
                    e_tgt = min(1.0, cap)
                else:
                    e_raw = min(self.max_exposure, max(0.0, self.target_vol / float(sig)))
                    e_tgt = min(e_raw, cap)

            if first:
                held = round(e_tgt / self.step) * self.step
                first = False
            elif abs(e_tgt - held) >= self.step:
                held = round(e_tgt / self.step) * self.step
            held = min(held, cap)
            held = min(self.max_exposure, max(0.0, held))

        return self._weights_for(held, data, spy, sso, shy)
