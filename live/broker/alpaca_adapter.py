"""
Alpaca PAPER trading adapter (alpaca-py). Used on the Raspberry Pi only.

- Paper endpoint is hard-coded; there is no switch to live trading here.
- Keys are passed in by the caller (the Pi's entry point reads them from the
  Pi's own environment). This module never reads .env itself.
- Orders are DAY market orders submitted after the close, so they queue for
  the next open. (Alpaca's opening-auction "OPG" type doesn't support the
  fractional / notional orders this system uses.)

Not exercised on the laptop: the research machine holds no broker keys.
"""

from __future__ import annotations

from live.broker.base import Account, BrokerTimeout, DuplicateOrder, OrderRejected


PAPER_URL = "https://paper-api.alpaca.markets"


def _f(x) -> float | None:
    return float(x) if x is not None else None


def endpoint_url(client) -> str:
    """The client's base URL as text. alpaca-py stores it as a str-enum (BaseURL), whose
    str() on Python 3.11+ is the member NAME ('BaseURL.TRADING_PAPER'), not the URL, so
    read .value when there is one (found on the Pi, 2026-11-29)."""
    base = getattr(client, "_base_url", "")
    return str(getattr(base, "value", base)).rstrip("/")


class AlpacaPaperBroker:
    is_paper = True            # a future live adapter sets False, which enables the bank-rate stop

    def __init__(self, api_key: str, secret_key: str, client=None):
        if not api_key or not secret_key:
            raise RuntimeError("Alpaca paper keys missing")
        if client is None:
            from alpaca.trading.client import TradingClient
            client = TradingClient(api_key=api_key, secret_key=secret_key, paper=True)
        self._client = client
        url = endpoint_url(self._client)
        if url != PAPER_URL:
            raise RuntimeError(f"refusing to run: client is not on the paper endpoint ({url!r})")

    def account(self) -> Account:
        a = self._call(self._client.get_account)
        return Account(equity=float(a.equity), cash=float(a.cash))

    def positions(self) -> dict[str, float]:
        return {p.symbol: float(p.qty) for p in self._call(self._client.get_all_positions)}

    def account_detail(self) -> dict:
        a = self._call(self._client.get_account)
        st = getattr(a, "status", "")
        return {
            "equity": _f(getattr(a, "equity", None)),
            "cash": _f(getattr(a, "cash", None)),
            "last_equity": _f(getattr(a, "last_equity", None)),
            "buying_power": _f(getattr(a, "buying_power", None)),
            "status": str(getattr(st, "value", st)),
        }

    def position_details(self) -> list[dict]:
        out = []
        for p in self._call(self._client.get_all_positions):
            out.append({
                "symbol": p.symbol,
                "qty": _f(getattr(p, "qty", None)),
                "avg_entry_price": _f(getattr(p, "avg_entry_price", None)),
                "current_price": _f(getattr(p, "current_price", None)),
                "market_value": _f(getattr(p, "market_value", None)),
                "cost_basis": _f(getattr(p, "cost_basis", None)),
                "unrealized_pl": _f(getattr(p, "unrealized_pl", None)),
                "unrealized_plpc": _f(getattr(p, "unrealized_plpc", None)),
                "unrealized_intraday_pl": _f(getattr(p, "unrealized_intraday_pl", None)),
                "change_today": _f(getattr(p, "change_today", None)),
            })
        return out

    def submit_order(self, symbol, side, client_order_id, notional=None, qty=None) -> dict:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        if (notional is None) == (qty is None):
            raise ValueError("give exactly one of notional or qty")
        req = MarketOrderRequest(
            symbol=symbol,
            side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            client_order_id=client_order_id,
            **({"notional": round(notional, 2)} if notional is not None else {"qty": qty}),
        )
        o = self._call(self._client.submit_order, req)
        return {"id": str(o.id), "client_order_id": o.client_order_id, "status": str(o.status)}

    def get_order(self, client_order_id) -> dict | None:
        from alpaca.common.exceptions import APIError

        try:
            o = self._call(self._client.get_order_by_client_id, client_order_id)
        except APIError as e:
            if getattr(e, "status_code", None) == 404:
                return None
            raise
        return self._order_dict(o)

    def dividends(self, start: str, end: str) -> list[dict]:
        activity_types = "DIV,DIVCGL,DIVCGS,DIVNRA,DIVROC,DIVTXEX,DIVWH"
        page_size = 100
        out: list[dict] = []
        page_token: str | None = None
        for _ in range(20):
            params: dict[str, object] = {
                "activity_types": activity_types,
                "after": start,
                "until": end,
                "direction": "asc",
                "page_size": page_size,
            }
            if page_token is not None:
                params["page_token"] = page_token
            items = self._call(self._client.get, "/account/activities", params)
            if not items:
                break
            for item in items:
                out.append({
                    "date": str(item["date"])[:10],
                    "symbol": item.get("symbol", ""),
                    "net_amount": float(item["net_amount"]),
                    "type": item["activity_type"],
                })
            if len(items) < page_size:
                break
            page_token = items[-1]["id"]
        return out

    @staticmethod
    def _order_dict(o) -> dict:
        status = str(getattr(o.status, "value", o.status)).lower()
        filled_qty = float(o.filled_qty) if o.filled_qty is not None else 0.0
        price = float(o.filled_avg_price) if o.filled_avg_price is not None else None
        return {"id": str(o.id), "client_order_id": o.client_order_id, "status": status,
                "filled_qty": filled_qty, "filled_price": price}

    @staticmethod
    def _call(fn, *args):
        import requests
        from alpaca.common.exceptions import APIError

        try:
            return fn(*args)
        except (requests.Timeout, requests.ConnectionError) as e:
            raise BrokerTimeout(str(e)) from e
        except APIError as e:
            msg = str(e).lower()
            if "client_order_id" in msg and "unique" in msg:
                raise DuplicateOrder(msg) from e
            if getattr(e, "status_code", None) in (403, 422):
                raise OrderRejected(msg) from e
            raise
