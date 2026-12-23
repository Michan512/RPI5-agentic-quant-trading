"""Alpaca PAPER broker adapter for the intraday QQQ account."""

from __future__ import annotations

import os
from datetime import date

from live.broker.alpaca_adapter import AlpacaPaperBroker
from live.check_broker import load_pi_env
from live.intraday.settings import DEFAULT


def with_timeout(client, seconds: float):
    """Give an alpaca-py client a default network timeout (it sets none). Fails loudly if its internals change."""
    from requests.adapters import HTTPAdapter

    class _TimeoutAdapter(HTTPAdapter):
        def send(self, request, **kwargs):
            if kwargs.get("timeout") is None:
                kwargs["timeout"] = seconds
            return super().send(request, **kwargs)

    session = client._session
    session.mount("https://", _TimeoutAdapter())
    return client


def _to_minute(val) -> int:
    if hasattr(val, "hour"):
        return int(val.hour) * 60 + int(val.minute)
    parts = str(val).split(":")
    return int(parts[0]) * 60 + int(parts[1])


class AlpacaIntradayBroker(AlpacaPaperBroker):
    """Paper-only Alpaca broker extended with calendar and cancel_order."""

    def calendar(self, start: str, end: str) -> dict[str, tuple[int, int]]:
        """Trading days between start and end inclusive: {YYYY-MM-DD: (open_min, close_min)} in NY time."""
        from alpaca.trading.requests import GetCalendarRequest

        req = GetCalendarRequest(start=date.fromisoformat(start), end=date.fromisoformat(end))
        items = self._call(self._client.get_calendar, req)
        return {str(c.date)[:10]: (_to_minute(c.open), _to_minute(c.close)) for c in items}

    def cancel_order(self, broker_id: str) -> None:
        """Request cancellation of an open order by broker id."""
        from alpaca.common.exceptions import APIError

        try:
            self._call(self._client.cancel_order_by_id, broker_id)
        except APIError as e:
            if getattr(e, "status_code", None) in (404, 422):
                return
            raise


def intraday_broker() -> AlpacaIntradayBroker:
    """Create the intraday PAPER broker from the Pi's environment/.env.

    Refuses missing keys or a key identical to the daily account's key. Never prints key values.
    """
    load_pi_env()
    key = os.environ.get("ALPACA_INTRADAY_API_KEY", "").strip()
    secret = os.environ.get("ALPACA_INTRADAY_SECRET_KEY", "").strip()
    if not key or not secret:
        raise RuntimeError("ALPACA_INTRADAY_API_KEY or ALPACA_INTRADAY_SECRET_KEY is missing")
    daily_key = os.environ.get("ALPACA_API_KEY", "").strip()
    if daily_key and key == daily_key:
        raise RuntimeError("ALPACA_INTRADAY_API_KEY must differ from ALPACA_API_KEY")
    broker = AlpacaIntradayBroker(key, secret)
    with_timeout(broker._client, DEFAULT.http_timeout_s)
    return broker


def intraday_data_client(timeout_s: float = DEFAULT.http_timeout_s):
    """Create the Alpaca stock data client using the intraday account keys, with a network timeout."""
    from alpaca.data.historical import StockHistoricalDataClient

    load_pi_env()
    key = os.environ.get("ALPACA_INTRADAY_API_KEY", "").strip()
    secret = os.environ.get("ALPACA_INTRADAY_SECRET_KEY", "").strip()
    if not key or not secret:
        raise RuntimeError("ALPACA_INTRADAY_API_KEY or ALPACA_INTRADAY_SECRET_KEY is missing")
    return with_timeout(StockHistoricalDataClient(api_key=key, secret_key=secret), timeout_s)
