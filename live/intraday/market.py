"""Market data interface and Alpaca adapter for the intraday QQQ engine."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Protocol
from zoneinfo import ZoneInfo

import numpy as np

from shared.noise_area import OPEN_MINUTE, SYMBOL, Session, profile

NY = ZoneInfo("America/New_York")
FULL_CLOSE_MINUTE = 16 * 60          # 960 = 16:00 ET
SIP_OPEN_READY_MINUTE = 9 * 60 + 46  # 09:46 ET


class StaleData(Exception):
    """History does not reach the previous trading session."""


class MarketData(Protocol):
    def history(self, day: str, calendar: dict[str, tuple[int, int]]) -> tuple[list[np.ndarray], list[float]]:
        """Prior-session move profiles (full sessions) and session closes before `day`."""

    def today(self, day: str, now_minute: int) -> Session:
        """Regular-session 1-minute bars of `day` starting strictly before `now_minute`."""

    def quote(self) -> tuple[float, float] | None:
        """Latest (bid, ask) quote, or None if unavailable or invalid."""


def _bars_to_session(rows: dict[int, tuple[float, float, float, float, float]]) -> Session:
    if not rows:
        empty = np.array([], dtype=float)
        return Session(np.array([], dtype=int), empty, empty, empty, empty, empty)
    mins = sorted(rows)
    return Session(
        minute=np.array(mins, dtype=int),
        open=np.array([rows[m][0] for m in mins], dtype=float),
        high=np.array([rows[m][1] for m in mins], dtype=float),
        low=np.array([rows[m][2] for m in mins], dtype=float),
        close=np.array([rows[m][3] for m in mins], dtype=float),
        volume=np.array([rows[m][4] for m in mins], dtype=float),
    )


def _extract_bars(resp, symbol: str) -> list:
    data = getattr(resp, "data", resp)
    if isinstance(data, dict):
        return list(data.get(symbol, []))
    try:
        return list(resp[symbol])
    except Exception:
        return []


class AlpacaMarket:
    """Alpaca SIP history + IEX live bars/quotes (alpaca-py imported lazily)."""

    def __init__(self, data_client, symbol: str = SYMBOL, quote_client=None):
        self._client = data_client
        self._quote_client = quote_client or data_client      # its own client, so it can have a shorter timeout
        self.symbol = symbol

    def history(self, day: str, calendar: dict[str, tuple[int, int]]) -> tuple[list[np.ndarray], list[float]]:
        """SIP 1-minute raw bars for the 45 calendar days before `day`, grouped into sessions."""
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        d_obj = date.fromisoformat(day)
        start_d = d_obj - timedelta(days=45)
        end_d = d_obj - timedelta(days=1)
        start_dt = datetime(start_d.year, start_d.month, start_d.day, 0, 0, 0, tzinfo=NY)
        end_dt = datetime(end_d.year, end_d.month, end_d.day, 23, 59, 59, tzinfo=NY)

        req = StockBarsRequest(
            symbol_or_symbols=self.symbol,
            timeframe=TimeFrame.Minute,
            start=start_dt,
            end=end_dt,
            feed=DataFeed.SIP,
            adjustment=Adjustment.RAW,
        )
        bars = _extract_bars(self._client.get_stock_bars(req), self.symbol)

        grouped: dict[str, dict[int, tuple[float, float, float, float, float]]] = {}
        for b in bars:
            ts_ny = b.timestamp.astimezone(NY)
            d_str = ts_ny.date().isoformat()
            if d_str >= day or d_str not in calendar:
                continue
            open_m, close_m = calendar[d_str]
            m = ts_ny.hour * 60 + ts_ny.minute
            if not (open_m <= m < close_m):
                continue
            grouped.setdefault(d_str, {})[m] = (
                float(b.open),
                float(b.high),
                float(b.low),
                float(b.close),
                float(b.volume),
            )

        expected_days = sorted(d for d in calendar if d < day)
        if not expected_days:
            raise StaleData(f"no calendar session before {day}")
        expected_prev = expected_days[-1]

        seen_days = sorted(grouped)
        if not seen_days or seen_days[-1] != expected_prev:
            got = seen_days[-1] if seen_days else "none"
            raise StaleData(f"history ends at {got}, expected {expected_prev}")

        profiles: list[np.ndarray] = []
        closes: list[float] = []
        for d_str in seen_days:
            sess = _bars_to_session(grouped[d_str])
            if len(sess.minute) == 0:
                continue
            last_close = float(sess.close[-1])
            if np.isfinite(last_close) and last_close > 0:
                closes.append(last_close)
            _, close_m = calendar[d_str]
            if close_m == FULL_CLOSE_MINUTE:
                p = profile(sess)
                if p is not None:
                    profiles.append(p)
        return profiles, closes

    def today(self, day: str, now_minute: int) -> Session:
        """IEX 1-minute raw bars for `day` before `now_minute`, with SIP 09:30 open at >= 09:46."""
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        d_obj = date.fromisoformat(day)
        start_dt = datetime(d_obj.year, d_obj.month, d_obj.day, OPEN_MINUTE // 60, OPEN_MINUTE % 60, 0, tzinfo=NY)
        end_dt = datetime(d_obj.year, d_obj.month, d_obj.day, now_minute // 60, now_minute % 60, 0, tzinfo=NY)

        rows: dict[int, tuple[float, float, float, float, float]] = {}
        if now_minute > OPEN_MINUTE:
            req = StockBarsRequest(
                symbol_or_symbols=self.symbol,
                timeframe=TimeFrame.Minute,
                start=start_dt,
                end=end_dt,
                feed=DataFeed.IEX,
                adjustment=Adjustment.RAW,
            )
            for b in _extract_bars(self._client.get_stock_bars(req), self.symbol):
                ts_ny = b.timestamp.astimezone(NY)
                if ts_ny.date().isoformat() != day:
                    continue
                m = ts_ny.hour * 60 + ts_ny.minute
                if OPEN_MINUTE <= m < now_minute:
                    rows[m] = (
                        float(b.open),
                        float(b.high),
                        float(b.low),
                        float(b.close),
                        float(b.volume),
                    )

        if now_minute >= SIP_OPEN_READY_MINUTE:
            sip_bar = self._sip_open_bar(d_obj, day)
            if sip_bar is not None:
                so, sh, sl, sc = sip_bar
                if OPEN_MINUTE in rows:
                    _, ih, il, ic, iv = rows[OPEN_MINUTE]
                    rows[OPEN_MINUTE] = (so, ih, il, ic, iv)
                else:
                    rows[OPEN_MINUTE] = (so, sh, sl, sc, 0.0)

        return _bars_to_session(rows)

    def _sip_open_bar(self, d_obj: date, day: str) -> tuple[float, float, float, float] | None:
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        start_dt = datetime(d_obj.year, d_obj.month, d_obj.day, OPEN_MINUTE // 60, OPEN_MINUTE % 60, 0, tzinfo=NY)
        end_dt = start_dt + timedelta(minutes=1)
        try:
            req = StockBarsRequest(
                symbol_or_symbols=self.symbol,
                timeframe=TimeFrame.Minute,
                start=start_dt,
                end=end_dt,
                feed=DataFeed.SIP,
                adjustment=Adjustment.RAW,
            )
            for b in _extract_bars(self._client.get_stock_bars(req), self.symbol):
                ts_ny = b.timestamp.astimezone(NY)
                m = ts_ny.hour * 60 + ts_ny.minute
                if ts_ny.date().isoformat() == day and m == OPEN_MINUTE:
                    o = float(b.open)
                    if np.isfinite(o) and o > 0:
                        return (o, float(b.high), float(b.low), float(b.close))
        except Exception:
            return None
        return None

    def quote(self) -> tuple[float, float] | None:
        """Latest IEX (bid, ask) quote, or None on any error or invalid spread."""
        from alpaca.data.enums import DataFeed
        from alpaca.data.requests import StockLatestQuoteRequest

        try:
            req = StockLatestQuoteRequest(symbol_or_symbols=self.symbol, feed=DataFeed.IEX)
            resp = self._quote_client.get_stock_latest_quote(req)
            q = resp.get(self.symbol) if isinstance(resp, dict) else resp[self.symbol]
            bid = float(q.bid_price)
            ask = float(q.ask_price)
            if not (np.isfinite(bid) and np.isfinite(ask)) or bid <= 0 or ask < bid:
                return None
            return (bid, ask)
        except Exception:
            return None
