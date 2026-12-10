"""Alpaca paper broker and market-data client for the Jarvis cloud jobs.

The trading app still constructs ``PaperBroker`` and ``TradierClient``. When
this provider is selected, those names point here. Account reads, orders, and
quotes are translated into the Tradier shapes ``broker_sync`` and the scanner
already understand.

Paper only, unless ``ALPACA_BASE_URL`` is the live trading host and
``ALPACA_ALLOW_LIVE=1``. The cloud workflow does not set that flag. Market
data always uses ``https://data.alpaca.markets`` (the trading host is never
used for quotes).

Alpaca differences that callers should expect:

* There is no Tradier order-preview call. ``preview_*`` checks the order
  locally and does not reserve margin. ``cost`` is an estimate and
  ``margin_change`` is empty.
* Multi-leg orders use Alpaca's ``mleg`` class (at most four legs). A credit
  is a negative ``limit_price``; a debit is positive. A single option keeps a
  positive limit, which is the contract price.
* Spreads need options level 3 on the paper account. Equity and a covered
  call are still two orders, matching the current paper trader.
* Option quotes use the free indicative feed (delayed trades, modified
  quotes), not OPRA. Stock quotes and daily bars use IEX. Open interest
  comes from the contracts endpoint and can be the prior session's value.
* Expirations are the dates 20–70 days out, which covers the scanner's
  30–45 DTE window. Order sync reads the latest 500 orders.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from types import SimpleNamespace
from typing import Any, Optional
from urllib.parse import urlsplit

PAPER_BASE_URL = "https://paper-api.alpaca.markets"
LIVE_BASE_URL = "https://api.alpaca.markets"
DATA_BASE_URL = "https://data.alpaca.markets"
PAPER_HOST = "paper-api.alpaca.markets"
LIVE_HOST = "api.alpaca.markets"
OPTIONS_FEED = "indicative"
STOCK_FEED = "iex"
_MAX_PAGES = 20
_OCC = re.compile(r"^([A-Z]{1,6})(\d{6})([CP])(\d{8})$")
_INTENT_SIDE = {
    "buy_to_open": "buy",
    "buy_to_close": "buy",
    "sell_to_open": "sell",
    "sell_to_close": "sell",
}


class AlpacaAuthSkip(BaseException):
    """Alpaca rejected the paper keys. Stop broker work and exit 0."""


@dataclass(frozen=True)
class AlpacaSettings:
    """Paper trading settings. ``repr`` never includes the secret."""

    key_id: str
    secret_key: str
    base_url: str
    data_url: str = DATA_BASE_URL
    paper: bool = True

    def __repr__(self) -> str:  # pragma: no cover - defensive masking
        return (
            f"AlpacaSettings(base_url={self.base_url!r}, paper={self.paper}, "
            "key_id='***')"
        )


@dataclass(frozen=True)
class OrderResult:
    """Same fields the Tradier paper broker returns."""

    ok: bool
    preview: bool
    status: str
    order_id: Optional[str]
    cost: Optional[float]
    margin_change: Optional[float]
    commission: Optional[float]
    raw: dict[str, Any]


def selected_provider(env: Optional[dict[str, str]] = None) -> str:
    """``BROKER`` wins. Otherwise Alpaca when both paper keys are present."""
    source = os.environ if env is None else env
    raw = str(source.get("BROKER", "") or "").strip().lower()
    if raw in {"alpaca", "tradier"}:
        return raw
    if raw:
        raise RuntimeError("BROKER must be alpaca or tradier.")
    key = str(source.get("ALPACA_API_KEY_ID", "") or "").strip()
    secret = str(source.get("ALPACA_API_SECRET_KEY", "") or "").strip()
    if key and secret:
        return "alpaca"
    return "tradier"


def trading_base_url(raw: str, *, allow_live: bool) -> tuple[str, bool]:
    """Return ``(origin, paper)``. Live is refused unless ``allow_live``."""
    text = (raw or "").strip() or PAPER_BASE_URL
    if "://" not in text:
        text = "https://" + text
    host = (urlsplit(text).hostname or "").lower()
    if host == PAPER_HOST:
        return PAPER_BASE_URL, True
    if host == LIVE_HOST:
        if not allow_live:
            raise RuntimeError(
                "ALPACA_BASE_URL points at live Alpaca trading. "
                "Paper trading uses https://paper-api.alpaca.markets "
                "unless ALPACA_ALLOW_LIVE=1."
            )
        return LIVE_BASE_URL, False
    raise RuntimeError(
        "ALPACA_BASE_URL must be the Alpaca paper API "
        "(https://paper-api.alpaca.markets)."
    )


def alpaca_settings(env: Optional[dict[str, str]] = None) -> AlpacaSettings:
    """Read Alpaca paper credentials. Raises if the keys or URL are unusable."""
    source = os.environ if env is None else env
    key = str(source.get("ALPACA_API_KEY_ID", "") or "").strip()
    secret = str(source.get("ALPACA_API_SECRET_KEY", "") or "").strip()
    if not key or not secret:
        raise RuntimeError(
            "ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are not set."
        )
    allow_live = str(source.get("ALPACA_ALLOW_LIVE", "") or "").strip() == "1"
    base_url, paper = trading_base_url(
        str(source.get("ALPACA_BASE_URL", "") or ""),
        allow_live=allow_live,
    )
    return AlpacaSettings(
        key_id=key, secret_key=secret, base_url=base_url, paper=paper
    )


def is_alpaca_url(url: str) -> bool:
    try:
        host = (urlsplit(url).hostname or "").lower()
    except Exception:
        return False
    return host == "alpaca.markets" or host.endswith(".alpaca.markets")


def public_path(url: str) -> str:
    """Path only, with any account id removed. Host and query stay out."""
    try:
        path = urlsplit(url).path or "/"
    except Exception:
        path = "/"
    path = re.sub(r"/accounts/[^/]+", "/accounts/[redacted]", path, flags=re.I)
    return path or "/"


def alpaca_auth_message(method: str, url: str, status: int) -> str:
    return f"Alpaca paper {method.upper()} {public_path(url)} failed with HTTP {status}."


def compact_symbol(symbol: str) -> str:
    return re.sub(r"\s+", "", symbol or "").upper()


def occ_parts(symbol: str) -> Optional[tuple[str, str, str, float]]:
    """``(root, yymmdd, put|call, strike)`` or None."""
    match = _OCC.match(compact_symbol(symbol))
    if not match:
        return None
    root, yymmdd, right, strike = match.groups()
    try:
        price = int(strike) / 1000.0
    except ValueError:
        return None
    return root, yymmdd, ("call" if right == "C" else "put"), price


def occ_root(symbol: str) -> str:
    parts = occ_parts(symbol)
    return parts[0] if parts else ""


def _to_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any, default: int = 0) -> int:
    number = _to_float(value)
    if number is None:
        return default
    return int(number)


def map_status(status: str) -> str:
    """Alpaca order status onto the words the journal already stores."""
    key = str(status or "").strip().lower().replace(" ", "_")
    return {
        "new": "pending",
        "pending_new": "pending",
        "accepted": "pending",
        "accepted_for_bidding": "pending",
        "partially_filled": "partially_filled",
        "filled": "filled",
    }.get(key, key)


def _order_price(raw: dict[str, Any]) -> Any:
    for key in ("filled_avg_price", "limit_price", "price"):
        if raw.get(key) not in (None, ""):
            return raw.get(key)
    return ""


def to_tradier_order(raw: dict[str, Any]) -> dict[str, Any]:
    """One Alpaca order in the shape ``sync_broker_journal`` already reads."""
    qty = _to_int(raw.get("qty") or raw.get("quantity"), 0)
    legs_raw = raw.get("legs") or []
    if isinstance(legs_raw, dict):
        legs_raw = [legs_raw]
    legs: list[dict[str, Any]] = []
    for leg in legs_raw:
        if not isinstance(leg, dict):
            continue
        symbol = compact_symbol(str(leg.get("symbol") or ""))
        side = str(leg.get("position_intent") or leg.get("side") or "").strip().lower()
        ratio = _to_int(leg.get("ratio_qty") or 1, 1) or 1
        leg_qty = _to_int(leg.get("qty"), qty * ratio) or qty * ratio
        if symbol and side and leg_qty > 0:
            legs.append({
                "option_symbol": symbol,
                "side": side,
                "quantity": leg_qty,
            })
    symbol = compact_symbol(str(raw.get("symbol") or ""))
    if not legs and symbol and occ_parts(symbol):
        side = str(raw.get("position_intent") or raw.get("side") or "").strip().lower()
        if side and qty > 0:
            legs.append({"option_symbol": symbol, "side": side, "quantity": qty})
    underlying = ""
    for leg in legs:
        underlying = occ_root(str(leg.get("option_symbol") or ""))
        if underlying:
            break
    if not underlying:
        underlying = occ_root(symbol) or symbol
    order_class = str(raw.get("order_class") or "").lower()
    if len(legs) > 1 or order_class == "mleg":
        klass = "multileg"
    elif legs or occ_parts(symbol):
        klass = "option"
    else:
        klass = "equity"
    price = _order_price(raw)
    created = str(raw.get("created_at") or raw.get("submitted_at") or "")
    filled = str(raw.get("filled_at") or created)
    mapped: dict[str, Any] = {
        "id": str(raw.get("id") or ""),
        "status": map_status(str(raw.get("status") or "")),
        "symbol": underlying,
        "class": klass,
        "type": str(raw.get("type") or ""),
        "quantity": qty,
        "avg_fill_price": raw.get("filled_avg_price") or price,
        "last_fill_price": raw.get("filled_avg_price") or "",
        "price": raw.get("limit_price") or price,
        "create_date": created,
        "transaction_date": filled,
    }
    if legs:
        mapped["leg"] = legs
    if len(legs) == 1:
        mapped["option_symbol"] = legs[0]["option_symbol"]
        mapped["side"] = legs[0]["side"]
    elif not legs and symbol:
        mapped["symbol"] = symbol
    return mapped


def to_tradier_position(raw: dict[str, Any]) -> dict[str, Any]:
    """Signed quantity, matching a short option as a negative Tradier qty."""
    qty = abs(_to_float(raw.get("qty") or raw.get("quantity")) or 0.0)
    if str(raw.get("side") or "").strip().lower() == "short":
        qty = -qty
    return {
        "symbol": compact_symbol(str(raw.get("symbol") or "")),
        "quantity": qty,
        "cost_basis": raw.get("cost_basis"),
    }


def _quote_fields(snapshot: dict[str, Any]) -> dict[str, Any]:
    quote = snapshot.get("latestQuote") or snapshot.get("latest_quote") or {}
    trade = snapshot.get("latestTrade") or snapshot.get("latest_trade") or {}
    daily = snapshot.get("dailyBar") or snapshot.get("daily_bar") or {}
    prev = snapshot.get("prevDailyBar") or snapshot.get("prev_daily_bar") or {}
    greeks = snapshot.get("greeks") or {}
    iv = snapshot.get("impliedVolatility")
    if iv is None:
        iv = snapshot.get("implied_volatility")
    bid = _to_float(quote.get("bp"))
    if bid is None:
        bid = _to_float(quote.get("bid_price")) or 0.0
    ask = _to_float(quote.get("ap"))
    if ask is None:
        ask = _to_float(quote.get("ask_price")) or 0.0
    last = _to_float(trade.get("p"))
    if last is None:
        last = _to_float(trade.get("price"))
    volume = daily.get("v")
    if volume in (None, ""):
        volume = trade.get("s")
    greeks_out = {
        "delta": greeks.get("delta"),
        "gamma": greeks.get("gamma"),
        "theta": greeks.get("theta"),
        "vega": greeks.get("vega"),
        "rho": greeks.get("rho"),
    }
    if iv is not None:
        greeks_out["mid_iv"] = iv
        greeks_out["smv_vol"] = iv
    return {
        "bid": bid or 0.0,
        "ask": ask or 0.0,
        "last": last,
        "close": daily.get("c"),
        "prevclose": prev.get("c"),
        "volume": volume,
        "greeks": greeks_out,
    }


def to_tradier_option(
    symbol: str,
    snapshot: dict[str, Any],
    contract: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """One chain row with the keys the scanner filters on."""
    contract = contract or {}
    parts = occ_parts(symbol)
    option_type = str(contract.get("type") or "").lower()
    strike = _to_float(contract.get("strike_price"))
    if parts:
        if option_type not in {"put", "call"}:
            option_type = parts[2]
        if strike is None:
            strike = parts[3]
    fields = _quote_fields(snapshot)
    return {
        "symbol": compact_symbol(symbol),
        "option_type": option_type,
        "strike": strike if strike is not None else 0.0,
        "expiration_date": contract.get("expiration_date") or "",
        "bid": fields["bid"],
        "ask": fields["ask"],
        "last": fields["last"],
        "volume": _to_int(fields["volume"]),
        "open_interest": _to_int(contract.get("open_interest")),
        "greeks": fields["greeks"],
    }


def to_history_bar(raw: dict[str, Any]) -> dict[str, Any]:
    stamp = str(raw.get("t") or raw.get("date") or "")
    return {
        "date": stamp[:10],
        "open": raw.get("o", raw.get("open")),
        "high": raw.get("h", raw.get("high")),
        "low": raw.get("l", raw.get("low")),
        "close": raw.get("c", raw.get("close")),
        "volume": raw.get("v", raw.get("volume")),
    }


def signed_limit(price: float, *, credit: bool) -> str:
    """Alpaca multi-leg limit: negative means a credit, positive a debit."""
    magnitude = max(abs(float(price)), 0.01)
    value = -magnitude if credit else magnitude
    return f"{value:.2f}"


def positive_limit(price: float) -> str:
    return f"{max(abs(float(price)), 0.01):.2f}"


class _AlpacaHTTP:
    """Shared session. Auth failures raise ``AlpacaAuthSkip`` and hide bodies."""

    def __init__(
        self,
        settings: Optional[AlpacaSettings] = None,
        session: Any = None,
        timeout: float = 20.0,
    ) -> None:
        self._settings = settings or alpaca_settings()
        self._timeout = timeout
        self._session = session if session is not None else _new_session()
        headers = getattr(self._session, "headers", None)
        if headers is not None:
            try:
                headers.update({
                    "APCA-API-KEY-ID": self._settings.key_id,
                    "APCA-API-SECRET-KEY": self._settings.secret_key,
                    "Accept": "application/json",
                })
            except Exception:
                pass

    def _request(
        self,
        method: str,
        url: str,
        params: Optional[dict[str, Any]] = None,
        json_body: Optional[dict[str, Any]] = None,
    ) -> Any:
        try:
            response = self._session.request(
                method,
                url,
                params=params,
                json=json_body,
                timeout=self._timeout,
            )
        except AlpacaAuthSkip:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Alpaca paper {method.upper()} {public_path(url)} failed: "
                f"{type(exc).__name__}."
            ) from None
        status = getattr(response, "status_code", None)
        if status in (401, 403) and is_alpaca_url(url):
            raise AlpacaAuthSkip(alpaca_auth_message(method, url, int(status)))
        if isinstance(status, int) and status >= 400:
            raise RuntimeError(
                f"Alpaca paper {method.upper()} {public_path(url)} failed with HTTP {status}."
            )
        content = getattr(response, "content", b"")
        if not content:
            return {}
        try:
            payload = response.json()
        except Exception:
            return {}
        return payload


def _new_session() -> Any:
    import requests

    return requests.Session()


def _result(**kwargs: Any) -> Any:
    try:
        from src.paper_broker import OrderResult as SrcResult

        return SrcResult(**kwargs)
    except Exception:
        return OrderResult(**kwargs)


class AlpacaPaperBroker(_AlpacaHTTP):
    """Paper orders and account reads, with the Tradier broker's method names."""

    def __init__(
        self,
        settings: Optional[AlpacaSettings] = None,
        session: Any = None,
        timeout: float = 20.0,
    ) -> None:
        super().__init__(settings=settings, session=session, timeout=timeout)
        self._account_id: Optional[str] = None

    @property
    def is_paper(self) -> bool:
        return self._settings.paper

    def _trading(self, method: str, path: str, **kwargs: Any) -> Any:
        # ``alpaca_settings`` already rejected a live host without ALPACA_ALLOW_LIVE.
        return self._request(method, f"{self._settings.base_url}{path}", **kwargs)

    def get_account_id(self) -> str:
        if self._account_id:
            return self._account_id
        data = self._trading("GET", "/v2/account")
        account_id = ""
        if isinstance(data, dict):
            account_id = str(data.get("account_number") or data.get("id") or "")
        if not account_id:
            raise RuntimeError("Could not resolve an Alpaca paper account number.")
        self._account_id = account_id
        return self._account_id

    def get_balances(self, account_id: Optional[str] = None) -> dict[str, Any]:
        del account_id
        data = self._trading("GET", "/v2/account")
        if not isinstance(data, dict):
            data = {}
        equity = _to_float(data.get("equity"))
        if equity is None:
            equity = _to_float(data.get("portfolio_value")) or 0.0
        cash = _to_float(data.get("cash")) or 0.0
        return {
            "total_equity": equity,
            "equity": equity,
            "total_cash": cash,
            "cash": cash,
        }

    def account_equity(self, account_id: Optional[str] = None) -> float:
        balances = self.get_balances(account_id)
        for key in ("total_equity", "total_cash", "equity"):
            value = balances.get(key)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
        return 0.0

    def get_positions(self, account_id: Optional[str] = None) -> list[dict[str, Any]]:
        del account_id
        data = self._trading("GET", "/v2/positions")
        rows = data if isinstance(data, list) else []
        if isinstance(data, dict):
            rows = data.get("positions") or []
        return [to_tradier_position(row) for row in rows if isinstance(row, dict)]

    def get_orders(self, account_id: Optional[str] = None) -> list[dict[str, Any]]:
        del account_id
        data = self._trading(
            "GET",
            "/v2/orders",
            params={
                "status": "all",
                "nested": "true",
                "limit": "500",
                "direction": "desc",
            },
        )
        rows = data if isinstance(data, list) else []
        if isinstance(data, dict):
            rows = data.get("orders") or []
        return [to_tradier_order(row) for row in rows if isinstance(row, dict)]

    def preview_bull_put(
        self, underlying: str, short_symbol: str, long_symbol: str,
        quantity: int, limit_credit: float,
    ) -> Any:
        return self._spread(
            [(short_symbol, "sell_to_open"), (long_symbol, "buy_to_open")],
            quantity, signed_limit(limit_credit, credit=True), preview=True,
        )

    def submit_bull_put(
        self, underlying: str, short_symbol: str, long_symbol: str,
        quantity: int, limit_credit: float,
    ) -> Any:
        return self._spread(
            [(short_symbol, "sell_to_open"), (long_symbol, "buy_to_open")],
            quantity, signed_limit(limit_credit, credit=True), preview=False,
        )

    def close_credit_spread(
        self, underlying: str, short_symbol: str, long_symbol: str,
        quantity: int, limit_debit: float,
    ) -> Any:
        return self._spread(
            [(short_symbol, "buy_to_close"), (long_symbol, "sell_to_close")],
            quantity, signed_limit(limit_debit, credit=False), preview=False,
        )

    def preview_iron_condor(
        self, underlying, short_put, long_put, short_call, long_call,
        quantity, limit_credit,
    ) -> Any:
        return self._condor(
            short_put, long_put, short_call, long_call, quantity,
            limit_credit, closing=False, preview=True,
        )

    def submit_iron_condor(
        self, underlying, short_put, long_put, short_call, long_call,
        quantity, limit_credit,
    ) -> Any:
        return self._condor(
            short_put, long_put, short_call, long_call, quantity,
            limit_credit, closing=False, preview=False,
        )

    def close_iron_condor(
        self, underlying, short_put, long_put, short_call, long_call,
        quantity, limit_debit,
    ) -> Any:
        return self._condor(
            short_put, long_put, short_call, long_call, quantity,
            limit_debit, closing=True, preview=False,
        )

    def preview_debit_spread(
        self, underlying, long_symbol, short_symbol, quantity, limit_debit,
    ) -> Any:
        return self._spread(
            [(long_symbol, "buy_to_open"), (short_symbol, "sell_to_open")],
            quantity, signed_limit(limit_debit, credit=False), preview=True,
        )

    def submit_debit_spread(
        self, underlying, long_symbol, short_symbol, quantity, limit_debit,
    ) -> Any:
        return self._spread(
            [(long_symbol, "buy_to_open"), (short_symbol, "sell_to_open")],
            quantity, signed_limit(limit_debit, credit=False), preview=False,
        )

    def close_debit_spread(
        self, underlying, long_symbol, short_symbol, quantity, limit_credit,
    ) -> Any:
        return self._spread(
            [(long_symbol, "sell_to_close"), (short_symbol, "buy_to_close")],
            quantity, signed_limit(limit_credit, credit=True), preview=False,
        )

    def preview_short_option(
        self, underlying, option_symbol, quantity, limit_credit,
    ) -> Any:
        return self._single(
            option_symbol, "sell_to_open", quantity, limit_credit, preview=True,
        )

    def submit_short_option(
        self, underlying, option_symbol, quantity, limit_credit,
    ) -> Any:
        return self._single(
            option_symbol, "sell_to_open", quantity, limit_credit, preview=False,
        )

    def close_short_option(
        self, underlying, option_symbol, quantity, limit_debit,
    ) -> Any:
        return self._single(
            option_symbol, "buy_to_close", quantity, limit_debit, preview=False,
        )

    def buy_equity(self, symbol: str, quantity: int, limit_price: float) -> Any:
        qty = _quantity(quantity)
        ticker = compact_symbol(symbol)
        if not ticker:
            raise ValueError("symbol is empty")
        body = {
            "symbol": ticker,
            "qty": str(qty),
            "side": "buy",
            "type": "limit",
            "time_in_force": "day",
            "limit_price": positive_limit(limit_price),
        }
        return self._place(body, preview=False, signed_price=abs(float(limit_price)))

    def _condor(
        self, short_put, long_put, short_call, long_call, quantity, limit_price,
        *, closing: bool, preview: bool,
    ) -> Any:
        if closing:
            sell, buy = "buy_to_close", "sell_to_close"
            price = signed_limit(limit_price, credit=False)
        else:
            sell, buy = "sell_to_open", "buy_to_open"
            price = signed_limit(limit_price, credit=True)
        return self._spread(
            [
                (short_put, sell), (long_put, buy),
                (short_call, sell), (long_call, buy),
            ],
            quantity, price, preview=preview,
        )

    def _spread(
        self, legs: list[tuple[str, str]], quantity: int, limit_price: str,
        *, preview: bool,
    ) -> Any:
        qty = _quantity(quantity)
        built = [_leg(symbol, intent) for symbol, intent in legs]
        if not 2 <= len(built) <= 4:
            raise ValueError("an Alpaca spread needs 2 to 4 legs")
        body = {
            "order_class": "mleg",
            "qty": str(qty),
            "type": "limit",
            "limit_price": limit_price,
            "time_in_force": "day",
            "legs": built,
        }
        return self._place(body, preview=preview, signed_price=float(limit_price))

    def _single(
        self, option_symbol: str, intent: str, quantity: int, limit_price: float,
        *, preview: bool,
    ) -> Any:
        qty = _quantity(quantity)
        symbol = compact_symbol(option_symbol)
        if not symbol:
            raise ValueError("option symbol is empty")
        body = {
            "symbol": symbol,
            "qty": str(qty),
            "side": _INTENT_SIDE[intent],
            "type": "limit",
            "time_in_force": "day",
            "limit_price": positive_limit(limit_price),
            "position_intent": intent,
        }
        return self._place(body, preview=preview, signed_price=abs(float(limit_price)))

    def _place(self, body: dict[str, Any], *, preview: bool, signed_price: float) -> Any:
        qty = _to_int(body.get("qty"), 0)
        if preview:
            return _result(
                ok=True,
                preview=True,
                status="ok",
                order_id=None,
                cost=round(signed_price * 100 * max(qty, 1), 2),
                margin_change=None,
                commission=0.0,
                raw={"status": "ok"},
            )
        data = self._trading("POST", "/v2/orders", json_body=body)
        if not isinstance(data, dict):
            raise RuntimeError("Alpaca paper POST /v2/orders failed with HTTP 200.")
        status = map_status(str(data.get("status") or ""))
        order_id = str(data.get("id") or "") or None
        return _result(
            ok=status in {"ok", "open", "pending", "filled"},
            preview=False,
            status=status,
            order_id=order_id,
            cost=_to_float(data.get("filled_avg_price")),
            margin_change=None,
            commission=0.0,
            raw={"id": order_id or "", "status": status},
        )


class AlpacaMarketData(_AlpacaHTTP):
    """Read-only quotes, chains, and daily bars behind the Tradier method names."""

    def get_profile(self) -> dict[str, Any]:
        data = self._request("GET", f"{self._settings.base_url}/v2/account")
        number = ""
        if isinstance(data, dict):
            number = str(data.get("account_number") or "")
        if not number:
            return {}
        return {"account": {"account_number": number}}

    def get_quote(self, symbol: str, greeks: bool = False) -> dict[str, Any]:
        compact = compact_symbol(symbol)
        if occ_parts(compact):
            payload = self._request(
                "GET",
                f"{self._settings.data_url}/v1beta1/options/snapshots",
                params={"symbols": compact, "feed": OPTIONS_FEED},
            )
            snapshots = {}
            if isinstance(payload, dict):
                snapshots = payload.get("snapshots") or {}
            snap = snapshots.get(compact) or {}
            if not isinstance(snap, dict) or not snap:
                return {}
            fields = _quote_fields(snap)
            row = {
                "symbol": compact,
                "bid": fields["bid"],
                "ask": fields["ask"],
                "last": fields["last"],
                "close": fields["close"],
                "prevclose": fields["prevclose"],
                "volume": fields["volume"],
            }
            if greeks:
                row["greeks"] = fields["greeks"]
                row["open_interest"] = self._open_interest(compact)
            return row
        payload = self._request(
            "GET",
            f"{self._settings.data_url}/v2/stocks/snapshots",
            params={"symbols": compact, "feed": STOCK_FEED},
        )
        snap = _stock_snapshot(payload, compact)
        if not snap:
            return {}
        fields = _quote_fields(snap)
        return {
            "symbol": compact,
            "bid": fields["bid"],
            "ask": fields["ask"],
            "last": fields["last"],
            "close": fields["close"],
            "prevclose": fields["prevclose"],
            "volume": fields["volume"],
        }

    def get_historical_prices(
        self,
        symbol: str,
        interval: str = "daily",
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        del interval  # Jarvis only asks for daily bars.
        params: dict[str, Any] = {
            "timeframe": "1Day",
            "feed": STOCK_FEED,
            "adjustment": "split",
            "limit": "1000",
            "start": start or (date.today() - timedelta(days=400)).isoformat(),
        }
        if end:
            params["end"] = end
        try:
            rows = self._paged(
                f"{self._settings.data_url}/v2/stocks/{compact_symbol(symbol)}/bars",
                params,
                "bars",
            )
        except AlpacaAuthSkip:
            raise
        except Exception:
            return []
        bars = [to_history_bar(row) for row in rows if isinstance(row, dict)]
        bars.sort(key=lambda bar: str(bar.get("date") or ""))
        return bars

    def get_option_expirations(self, symbol: str, today: Optional[date] = None) -> list[str]:
        today = today or date.today()
        params = {
            "underlying_symbols": compact_symbol(symbol),
            "status": "active",
            "expiration_date_gte": (today + timedelta(days=20)).isoformat(),
            "expiration_date_lte": (today + timedelta(days=70)).isoformat(),
            "limit": "1000",
        }
        rows = self._paged(
            f"{self._settings.base_url}/v2/options/contracts",
            params,
            "option_contracts",
        )
        found = {
            str(row.get("expiration_date") or "")
            for row in rows
            if isinstance(row, dict) and row.get("expiration_date")
        }
        return sorted(found)

    def get_option_chain(
        self, symbol: str, expiration: str, greeks: bool = True,
    ) -> list[dict[str, Any]]:
        del greeks  # The chain always carries greeks when Alpaca sends them.
        underlying = compact_symbol(symbol)
        snapshots = self._paged_map(
            f"{self._settings.data_url}/v1beta1/options/snapshots/{underlying}",
            {
                "feed": OPTIONS_FEED,
                "expiration_date": expiration,
                "limit": "1000",
            },
            "snapshots",
        )
        contracts = {
            compact_symbol(str(row.get("symbol") or "")): row
            for row in self._paged(
                f"{self._settings.base_url}/v2/options/contracts",
                {
                    "underlying_symbols": underlying,
                    "status": "active",
                    "expiration_date": expiration,
                    "limit": "1000",
                },
                "option_contracts",
            )
            if isinstance(row, dict)
        }
        chain = [
            to_tradier_option(contract_symbol, snap, contracts.get(contract_symbol))
            for contract_symbol, snap in snapshots.items()
            if isinstance(snap, dict)
        ]
        chain.sort(key=lambda row: (str(row.get("option_type")), float(row.get("strike") or 0)))
        return chain

    def _open_interest(self, option_symbol: str) -> int:
        try:
            data = self._request(
                "GET",
                f"{self._settings.base_url}/v2/options/contracts/{compact_symbol(option_symbol)}",
            )
        except AlpacaAuthSkip:
            raise
        except Exception:
            return 0
        if not isinstance(data, dict):
            return 0
        return _to_int(data.get("open_interest"))

    def _paged(self, url: str, params: dict[str, Any], key: str) -> list[Any]:
        rows: list[Any] = []
        token = ""
        seen: set[str] = set()
        for _ in range(_MAX_PAGES):
            query = dict(params)
            if token:
                query["page_token"] = token
            data = self._request("GET", url, params=query)
            if isinstance(data, list):
                return data
            if not isinstance(data, dict):
                break
            chunk = data.get(key) or []
            if isinstance(chunk, list):
                rows.extend(chunk)
            nxt = str(data.get("next_page_token") or "")
            if not nxt or nxt in seen:
                break
            seen.add(nxt)
            token = nxt
        return rows

    def _paged_map(self, url: str, params: dict[str, Any], key: str) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        token = ""
        seen: set[str] = set()
        for _ in range(_MAX_PAGES):
            query = dict(params)
            if token:
                query["page_token"] = token
            data = self._request("GET", url, params=query)
            if not isinstance(data, dict):
                break
            chunk = data.get(key) or {}
            if isinstance(chunk, dict):
                merged.update(chunk)
            nxt = str(data.get("next_page_token") or "")
            if not nxt or nxt in seen:
                break
            seen.add(nxt)
            token = nxt
        return merged


def _stock_snapshot(payload: Any, symbol: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    if symbol in payload and isinstance(payload[symbol], dict):
        return payload[symbol]
    snapshots = payload.get("snapshots") or {}
    if isinstance(snapshots, dict) and isinstance(snapshots.get(symbol), dict):
        return snapshots[symbol]
    return {}


def _quantity(quantity: int) -> int:
    qty = int(quantity)
    if qty < 1:
        raise ValueError("quantity must be >= 1")
    return qty


def _leg(symbol: str, intent: str) -> dict[str, str]:
    if intent not in _INTENT_SIDE:
        raise ValueError("option side is not a Tradier open or close intent")
    compact = compact_symbol(symbol)
    if not compact:
        raise ValueError("option symbol is empty")
    return {
        "symbol": compact,
        "ratio_qty": "1",
        "side": _INTENT_SIDE[intent],
        "position_intent": intent,
    }


def apply(paper_broker: Any, tradier_client: Any, config: Any, cloud_jobs: Any = None) -> Any:
    """Point the trading app's broker and market client at Alpaca paper."""
    settings = alpaca_settings()

    def load_config() -> Any:
        return SimpleNamespace(base_url=settings.base_url, api_token="***")

    paper_broker.PaperBroker = AlpacaPaperBroker
    tradier_client.TradierClient = AlpacaMarketData
    config.load_config = load_config
    if cloud_jobs is not None:
        cloud_jobs.load_config = load_config
    replacements = (
        ("src.scanner", "TradierClient", AlpacaMarketData),
        ("src.paper_trader", "PaperBroker", AlpacaPaperBroker),
    )
    for module_name, attr, value in replacements:
        module = sys.modules.get(module_name)
        if module is not None:
            setattr(module, attr, value)
    return load_config


def install(cloud_jobs: Any = None) -> Any:
    """Patch the checked-out trading app. Used by the cloud job guard."""
    alpaca_settings()
    import src.config as config
    import src.paper_broker as paper_broker
    import src.tradier_client as tradier_client

    return apply(paper_broker, tradier_client, config, cloud_jobs)
