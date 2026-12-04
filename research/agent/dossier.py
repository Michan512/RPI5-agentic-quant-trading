"""
Visible-data price dossier for live holdings (trusted host code, no LLM calls).

Builds a compact markdown summary of price-history facts and a research-period
exit study for every ETF held by the live strategies, so the LLM researcher
can ground timing/exit hypotheses in real evidence without ever seeing holdout
data.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from live import config as live_config
from research.agent import config
from research.data import splits
from research.data.loader import data_version, load_panel
from research.engine.backtest import run_backtest
from shared import limits
from shared.positions import track_position
from shared.strategy import PriceView, Strategy
from shared.universe import ETF_ROLES, SURVIVORSHIP_NOTE, etf, is_sector_etf, is_stock

DOSSIER_DIR = Path(__file__).resolve().parent / "state" / "dossier"
DOSSIER_VERSION = 1   # bump when the dossier's content or format changes, so old cached text is not reused

_REVERSE_ROLES = {ticker: role for role, ticker in ETF_ROLES.items()}

_EXIT_RULE_NAMES = (
    "buy and hold",
    "trailing stop 10%, back in after 1 month",
    "trailing stop 20%, back in after 1 month",
    "take profit +20%, back in after 1 month",
    "trend: hold above the 200-day average",
    "trend + trailing stop 10%",
)


def _ticker_label(ticker: str) -> str:
    if ticker in _REVERSE_ROLES:
        return f'etf("{_REVERSE_ROLES[ticker]}") = {ticker}'
    if is_sector_etf(ticker):
        return f"sector ETF {ticker}"
    return ticker


def _clip_visible(panel: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Defensively drop any row after LAST_VISIBLE_DATE."""
    return {field: df.loc[df.index <= splits.LAST_VISIBLE_DATE] for field, df in panel.items()}


def held_tickers(approved: list[dict] | None = None, registry: dict | None = None, panel=None) -> list[str]:
    """Return sorted unique tickers held by approved strategies over the last 63 validation days."""
    if approved is None:
        approved = live_config.load_approved()
    if registry is None:
        registry = live_config.strategy_registry()
    if panel is None:
        panel = load_panel()
    panel = _clip_visible(panel)

    held: set[str] = set()
    start, end = splits.PERIODS["validation"]
    for entry in approved:
        name = entry.get("strategy")
        if name not in registry:
            continue
        res = run_backtest(registry[name](), panel, start, end)
        tail = res.weights.iloc[-63:]
        for col in tail.columns:
            if (tail[col] > 0).any():
                held.add(col)

    if config.RESEARCH_FOCUS == "spy_timing":
        held.add(etf("broad_index"))

    return sorted(held)


def _drawdown_episodes(close: pd.Series, n: int = 5) -> list[dict]:
    """Return the n deepest non-overlapping high-water-mark drawdown episodes."""
    s = close.dropna()
    if len(s) < 2:
        return []

    episodes: list[dict] = []
    peak_val = float(s.iloc[0])
    peak_pos = 0
    in_dd = False
    trough_pos = 0
    depth = 0.0

    for pos in range(1, len(s)):
        val = float(s.iloc[pos])
        if val >= peak_val:
            if in_dd and depth < 0:
                episodes.append({
                    "peak_date": s.index[peak_pos],
                    "trough_date": s.index[trough_pos],
                    "recovery_date": s.index[pos],
                    "depth": depth,
                    "days_to_trough": trough_pos - peak_pos,
                    "days_to_recover": pos - trough_pos,
                })
            peak_val = val
            peak_pos = pos
            in_dd = False
            depth = 0.0
        else:
            dd = val / peak_val - 1.0
            if not in_dd or dd < depth:
                in_dd = True
                trough_pos = pos
                depth = dd

    if in_dd and depth < 0:
        episodes.append({
            "peak_date": s.index[peak_pos],
            "trough_date": s.index[trough_pos],
            "recovery_date": None,
            "depth": depth,
            "days_to_trough": trough_pos - peak_pos,
            "days_to_recover": None,
        })

    episodes.sort(key=lambda ep: ep["depth"])
    return episodes[:n]


class _SingleTickerExitStrategy(Strategy):
    """Weekly-rebalanced single-ticker exit rule for the research-period exit study."""

    rebalance = "weekly"

    def __init__(self, ticker: str, rule_name: str):
        self.ticker = ticker
        self.name = f"dossier_{ticker}_{rule_name[:12]}"
        self.rule_name = rule_name
        self._weight = (
            limits.MAX_WEIGHT_SECTOR_ETF
            if (is_sector_etf(ticker) or is_stock(ticker))
            else limits.MAX_WEIGHT_ETF
        )

    def target_weights(self, data: PriceView) -> pd.Series:
        if self.ticker not in data.close.columns:
            return pd.Series(dtype=float)
        if self.rule_name == "buy and hold":
            px = data.close[self.ticker].dropna()
            return pd.Series({self.ticker: self._weight}) if not px.empty else pd.Series(dtype=float)

        px = data.close[self.ticker].dropna().iloc[-(378 + 250):]
        if len(px) < 260:
            return pd.Series(dtype=float)

        if self.rule_name == "trailing stop 10%, back in after 1 month":
            enter = pd.Series(True, index=px.index)
            st = track_position(px, enter, trailing_stop=0.10, cooldown_days=21, rearm=False)
        elif self.rule_name == "trailing stop 20%, back in after 1 month":
            enter = pd.Series(True, index=px.index)
            st = track_position(px, enter, trailing_stop=0.20, cooldown_days=21, rearm=False)
        elif self.rule_name == "take profit +20%, back in after 1 month":
            enter = pd.Series(True, index=px.index)
            st = track_position(px, enter, take_profit=0.20, cooldown_days=21, rearm=False)
        elif self.rule_name == "trend: hold above the 200-day average":
            sma200 = px.rolling(200).mean()
            st = track_position(px, enter=px > sma200, exit=px < sma200)
        elif self.rule_name == "trend + trailing stop 10%":
            sma200 = px.rolling(200).mean()
            st = track_position(px, enter=px > sma200, exit=px < sma200, trailing_stop=0.10, rearm=True)
        else:
            raise ValueError(f"unknown exit rule: {self.rule_name!r}")

        if bool(st["in_position"].iloc[-1]):
            return pd.Series({self.ticker: self._weight})
        return pd.Series(dtype=float)


def _snapshot_lines(px: pd.Series) -> list[str]:
    last_date = px.index[-1].date()
    last_px = float(px.iloc[-1])

    def ret_str(days: int) -> str:
        if len(px) <= days:
            return "n/a"
        r = float(px.iloc[-1] / px.iloc[-1 - days] - 1.0)
        return f"{r:+.1%}"

    ath_dd = float(last_px / px.max() - 1.0)
    vs50 = f"{float(last_px / px.iloc[-50:].mean() - 1.0):+.1%}" if len(px) >= 50 else "n/a"
    vs200 = f"{float(last_px / px.iloc[-200:].mean() - 1.0):+.1%}" if len(px) >= 200 else "n/a"

    daily_ret = px.pct_change().dropna()
    vol21 = f"{float(daily_ret.iloc[-21:].std() * np.sqrt(252)):.1%}" if len(daily_ret) >= 21 else "n/a"
    vol252 = f"{float(daily_ret.iloc[-252:].std() * np.sqrt(252)):.1%}" if len(daily_ret) >= 252 else "n/a"

    return [
        "### Snapshot",
        (f"As of {last_date}: 1m {ret_str(21)}, 3m {ret_str(63)}, 6m {ret_str(126)}, "
         f"12m {ret_str(252)}; from ATH {ath_dd:+.1%}; vs 50d avg {vs50}, vs 200d avg {vs200}; "
         f"ann vol 21d {vol21}, 252d {vol252}."),
    ]


def _calendar_year_lines(px: pd.Series) -> list[str]:
    entries: list[str] = []
    for year in range(splits.RESEARCH_START.year, splits.LAST_VISIBLE_DATE.year + 1):
        yr_px = px[px.index.year == year]
        if len(yr_px) < 2:
            continue
        prev = px[px.index.year < year]
        base = float(prev.iloc[-1]) if not prev.empty else float(yr_px.iloc[0])
        ret = float(yr_px.iloc[-1] / base - 1.0)
        worst_fall = float((yr_px / yr_px.cummax() - 1.0).min())
        entries.append(f"{year} {ret:+.1%} (worst fall {worst_fall:.1%})")

    lines = ["### Calendar years (2007-2023)"]
    for i in range(0, len(entries), 3):
        lines.append(" | ".join(entries[i:i + 3]))
    return lines


def _drawdown_lines(px: pd.Series) -> list[str]:
    px_2007 = px[px.index >= splits.RESEARCH_START]
    lines = ["### Deepest drawdowns (since 2007-01-01)"]
    if px_2007.empty:
        lines.append("(no data)")
        return lines
    last_date = px_2007.index[-1].date()
    episodes = _drawdown_episodes(px_2007, n=5)
    if not episodes:
        lines.append("(no drawdowns)")
        return lines
    for ep in episodes:
        rec = (
            f"{ep['days_to_recover']}d to recover"
            if ep["days_to_recover"] is not None
            else f"not recovered by {last_date}"
        )
        lines.append(
            f"- {ep['peak_date'].date()} -> {ep['trough_date'].date()}: "
            f"{ep['depth']:.1%} ({ep['days_to_trough']}d to trough, {rec})"
        )
    return lines


def _exit_study_lines(ticker: str, panel: dict[str, pd.DataFrame]) -> list[str]:
    start, end = splits.PERIODS["research"]
    lines = [f"### Exit study (research period only: {start.date()} to {end.date()})"]
    for rule_name in _EXIT_RULE_NAMES:
        strat = _SingleTickerExitStrategy(ticker, rule_name)
        res = run_backtest(strat, panel, start, end)
        m = res.metrics
        invested = res.weights.sum(axis=1) > 0
        pct_invested = float(invested.mean())
        n_entries = int((invested & ~invested.shift(1, fill_value=False)).sum())
        lines.append(
            f"- {rule_name}: CAGR {m['cagr']:+.1%}, worst fall {m['max_drawdown']:.1%}, "
            f"Sharpe {m['sharpe_rf0']:.2f}, invested {pct_invested:.0%}, entries {n_entries}"
        )
    return lines


def build(tickers: list[str] | None = None, panel=None) -> str:
    """Build the visible-data price dossier markdown text, caching when panel is None."""
    use_cache = panel is None
    if panel is None:
        panel = load_panel()
    panel = _clip_visible(panel)

    if tickers is None:
        tickers = held_tickers(panel=panel)

    cache_path: Path | None = None
    if use_cache:
        payload = json.dumps([DOSSIER_VERSION, data_version(), sorted(tickers), config.RESEARCH_FOCUS,
                              config.DOSSIER_MAX_CHARS])
        key = hashlib.sha1(payload.encode("utf-8")).hexdigest()
        cache_path = DOSSIER_DIR / f"{key}.md"
        if cache_path.exists():
            text = cache_path.read_text(encoding="utf-8")
            DOSSIER_DIR.mkdir(parents=True, exist_ok=True)
            (DOSSIER_DIR / "latest.md").write_text(text, encoding="utf-8")
            return text

    lines = [
        (f"PRICE DOSSIER: price history of the ETFs the live rules hold (visible data only, "
         f"up to {splits.LAST_VISIBLE_DATE.date()}; the later holdout period is never shown). "
         f"Facts for forming hypotheses, not signals to copy. The exit study below used the "
         f"RESEARCH period only, so validation stays an honest check; those standard exits are "
         f"already measured, so proposing one of them unchanged adds nothing."),
        f"Caveat: {SURVIVORSHIP_NOTE}",
    ]

    for ticker in tickers:
        lines.append("")
        lines.append(f"## {_ticker_label(ticker)}")
        if ticker not in panel["close"].columns:
            lines.append("(no price data)")
            continue
        px = panel["close"][ticker].dropna()
        if px.empty:
            lines.append("(no price data)")
            continue
        lines.extend(_snapshot_lines(px))
        lines.extend(_calendar_year_lines(px))
        lines.extend(_drawdown_lines(px))
        lines.extend(_exit_study_lines(ticker, panel))

    text = "\n".join(lines)
    suffix = "\n(dossier cut to fit)"
    if len(text) > config.DOSSIER_MAX_CHARS:
        cut = max(0, config.DOSSIER_MAX_CHARS - len(suffix))
        text = text[:cut].rstrip() + suffix

    if use_cache and cache_path is not None:
        DOSSIER_DIR.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text, encoding="utf-8")
        (DOSSIER_DIR / "latest.md").write_text(text, encoding="utf-8")

    return text
