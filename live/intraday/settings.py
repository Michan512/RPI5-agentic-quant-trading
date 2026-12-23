"""Settings and runtime paths for the intraday QQQ engine.

Strategy parameters (symbol, times, lookback, size cap, loss stop) live in
`shared.noise_area` and are never duplicated here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from live import config


@dataclass(frozen=True)
class IntradaySettings:
    """Operational guardrails and timing for the intraday timer engine."""

    drawdown_pause: float = 0.15
    cash_buffer: float = 0.005
    min_order_value: float = 1.0
    decide_window_min: int = 4
    settle_seconds: int = 5
    fill_poll_seconds: int = 15
    stale_order_seconds: int = 45      # below 60, so the once-a-minute closing calls can replace a stuck order
    stale_order_seconds_closing: int = 10   # from 15:55 on
    cancel_poll_seconds: int = 8
    max_open_gap: float = 0.20
    http_timeout_s: float = 8.0        # Alpaca's clients have none: a hung call would eat the whole 50 s run
    quote_timeout_s: float = 2.0       # the quote is only for measuring costs; it must not delay an exit


DEFAULT = IntradaySettings()

LEDGER: Path = config.STATE_DIR / "intraday.db"
HEARTBEAT: Path = config.STATE_DIR / "intraday_heartbeat.json"
LOCK: Path = config.STATE_DIR / "intraday.lock"
STATE_CRASH: Path = config.STATE_DIR / "intraday_last_crash_alert"
