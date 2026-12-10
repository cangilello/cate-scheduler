"""Alpaca paper broker: provider selection, order shape, and market data."""

import os
import unittest
from datetime import date
from types import SimpleNamespace

from scripts.alpaca_broker import (
    DATA_BASE_URL,
    PAPER_BASE_URL,
    AlpacaAuthSkip,
    AlpacaMarketData,
    AlpacaPaperBroker,
    AlpacaSettings,
    alpaca_settings,
    apply,
    selected_provider,
    to_tradier_order,
    to_tradier_position,
)


def _settings(**kwargs):
    values = dict(
        key_id="test-key",
        secret_key="test-secret-value",
        base_url=PAPER_BASE_URL,
        data_url=DATA_BASE_URL,
        paper=True,
    )
    values.update(kwargs)
    return AlpacaSettings(**values)


class _Response:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload
        self.text = "APCA-API-SECRET-KEY test-secret-value leaked"
        self.content = b"{}" if payload is not None else b""

    def json(self):
        return self._payload


class _Session:
    def __init__(self, handler):
        self.headers = {}
        self.calls = []
        self._handler = handler

    def request(self, method, url, params=None, json=None, timeout=None):
        self.calls.append({
            "method": method,
            "url": url,
            "params": params,
            "json": json,
        })
        return self._handler(method, url, params, json)


class ProviderTests(unittest.TestCase):
    def test_selection_and_paper_default(self):
        self.assertEqual(selected_provider({}), "tradier")
        self.assertEqual(selected_provider({"ALPACA_API_KEY_ID": "test-key"}), "tradier")
        self.assertEqual(
            selected_provider({
                "ALPACA_API_KEY_ID": "test-key",
                "ALPACA_API_SECRET_KEY": "test-secret-value",
            }),
            "alpaca",
        )
        self.assertEqual(
            selected_provider({
                "BROKER": "tradier",
                "ALPACA_API_KEY_ID": "test-key",
                "ALPACA_API_SECRET_KEY": "test-secret-value",
            }),
            "tradier",
        )
        self.assertEqual(selected_provider({"BROKER": "ALPACA"}), "alpaca")
        with self.assertRaises(RuntimeError):
            selected_provider({"BROKER": "ibkr"})

    def test_live_url_is_rejected_unless_explicitly_allowed(self):
        env = {
            "ALPACA_API_KEY_ID": "test-key",
            "ALPACA_API_SECRET_KEY": "test-secret-value",
            "ALPACA_BASE_URL": "https://api.alpaca.markets/v2",
        }
        with self.assertRaises(RuntimeError) as caught:
            alpaca_settings(env)
        self.assertIn("live Alpaca", str(caught.exception))
        self.assertNotIn("test-secret-value", str(caught.exception))

        allowed = dict(env)
        allowed["ALPACA_ALLOW_LIVE"] = "1"
        settings = alpaca_settings(allowed)
        self.assertEqual(settings.base_url, "https://api.alpaca.markets")
        self.assertFalse(settings.paper)
        self.assertNotIn("test-secret-value", repr(settings))

    def test_empty_base_url_is_paper_and_other_hosts_are_refused(self):
        settings = alpaca_settings({
            "ALPACA_API_KEY_ID": "test-key",
            "ALPACA_API_SECRET_KEY": "test-secret-value",
            "ALPACA_BASE_URL": "",
        })
        self.assertEqual(settings.base_url, PAPER_BASE_URL)
        self.assertEqual(settings.data_url, DATA_BASE_URL)
        self.assertTrue(settings.paper)
        with self.assertRaises(RuntimeError) as caught:
            alpaca_settings({
                "ALPACA_API_KEY_ID": "test-key",
                "ALPACA_API_SECRET_KEY": "test-secret-value",
                "ALPACA_BASE_URL": "https://broker.example.com",
            })
        self.assertIn("paper-api.alpaca.markets", str(caught.exception))
        self.assertNotIn("test-secret-value", str(caught.exception))

    def test_missing_keys(self):
        with self.assertRaises(RuntimeError) as caught:
            alpaca_settings({"ALPACA_API_KEY_ID": "test-key"})
        self.assertIn("ALPACA_API_SECRET_KEY", str(caught.exception))


class _BrokerTests(unittest.TestCase):
    def _broker(self, handler, **settings):
        session = _Session(handler)
        broker = AlpacaPaperBroker(_settings(**settings), session=session)
        return broker, session


class OrderTests(_BrokerTests):
    def test_preview_does_not_post_and_credit_is_negative(self):
        def handler(method, url, params, body):
            raise AssertionError("preview must not call Alpaca")

        broker, session = self._broker(handler)
        result = broker.preview_bull_put(
            "SPY", "SPY260117P00580000", "SPY260117P00570000", 2, 1.25,
        )
        self.assertEqual(session.calls, [])
        self.assertTrue(result.ok)
        self.assertTrue(result.preview)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.cost, -250.0)
        self.assertIsNone(result.margin_change)
        self.assertEqual(session.calls, [])

    def test_submit_credit_spread_close_and_condor(self):
        def handler(method, url, params, body):
            return _Response(200, {"id": "ord-1", "status": "accepted"})

        broker, session = self._broker(handler)
        result = broker.submit_bull_put(
            "SPY", "SPY  260117P00580000", "SPY260117P00570000", 1, 0.8,
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.status, "pending")
        self.assertEqual(result.order_id, "ord-1")
        call = session.calls[0]
        self.assertEqual(call["method"], "POST")
        self.assertEqual(call["url"], f"{PAPER_BASE_URL}/v2/orders")
        self.assertEqual(call["json"]["order_class"], "mleg")
        self.assertEqual(call["json"]["limit_price"], "-0.80")
        self.assertEqual(call["json"]["legs"][0]["position_intent"], "sell_to_open")
        self.assertEqual(call["json"]["legs"][0]["side"], "sell")
        self.assertEqual(call["json"]["legs"][0]["symbol"], "SPY260117P00580000")
        self.assertEqual(call["json"]["legs"][1]["position_intent"], "buy_to_open")

        broker.close_credit_spread(
            "SPY", "SPY260117P00580000", "SPY260117P00570000", 1, 0.4,
        )
        closing = session.calls[1]["json"]
        self.assertEqual(closing["limit_price"], "0.40")
        self.assertEqual(closing["legs"][0]["position_intent"], "buy_to_close")
        self.assertEqual(closing["legs"][1]["position_intent"], "sell_to_close")

        broker.submit_iron_condor(
            "SPY", "SPY260117P00580000", "SPY260117P00570000",
            "SPY260117C00620000", "SPY260117C00630000", 1, 1.5,
        )
        condor = session.calls[2]["json"]
        self.assertEqual(len(condor["legs"]), 4)
        self.assertEqual(condor["limit_price"], "-1.50")
        self.assertEqual(
            [leg["position_intent"] for leg in condor["legs"]],
            ["sell_to_open", "buy_to_open", "sell_to_open", "buy_to_open"],
        )

    def test_debit_single_and_equity_orders(self):
        def handler(method, url, params, body):
            return _Response(200, {"id": "ord-2", "status": "filled", "filled_avg_price": "1.10"})

        broker, session = self._broker(handler)
        broker.submit_debit_spread("SPY", "SPY260117C00600000", "SPY260117C00610000", 1, 2.0)
        debit = session.calls[0]["json"]
        self.assertEqual(debit["limit_price"], "2.00")
        self.assertEqual(debit["legs"][0]["position_intent"], "buy_to_open")
        self.assertEqual(debit["legs"][1]["position_intent"], "sell_to_open")

        broker.close_debit_spread("SPY", "SPY260117C00600000", "SPY260117C00610000", 1, 3.0)
        self.assertEqual(session.calls[1]["json"]["limit_price"], "-3.00")

        result = broker.submit_short_option("SPY", "SPY260117P00580000", 1, 1.05)
        single = session.calls[2]["json"]
        self.assertNotIn("order_class", single)
        self.assertEqual(single["limit_price"], "1.05")
        self.assertEqual(single["position_intent"], "sell_to_open")
        self.assertEqual(single["side"], "sell")
        self.assertTrue(result.ok)
        self.assertEqual(result.cost, 1.1)

        broker.buy_equity("SPY", 100, 500)
        equity = session.calls[3]["json"]
        self.assertEqual(equity["side"], "buy")
        self.assertEqual(equity["qty"], "100")
        self.assertEqual(equity["symbol"], "SPY")
        self.assertNotIn("legs", equity)

        with self.assertRaises(ValueError):
            broker.submit_bull_put("SPY", "SPY260117P00580000", "SPY260117P00570000", 0, 1)

    def test_auth_error_hides_the_body(self):
        def handler(method, url, params, body):
            return _Response(401, {"message": "test-secret-value"})

        broker, _session = self._broker(handler)
        with self.assertRaises(AlpacaAuthSkip) as caught:
            broker.get_balances()
        text = str(caught.exception)
        self.assertIn("HTTP 401", text)
        self.assertNotIn("test-secret-value", text)
        self.assertNotIn("test-key", text)

    def test_account_positions_and_orders_match_the_journal_shape(self):
        def handler(method, url, params, body):
            if url.endswith("/account"):
                return _Response(200, {
                    "account_number": "PA999",
                    "equity": "100000.5",
                    "cash": "80000",
                })
            if url.endswith("/positions"):
                return _Response(200, [{
                    "symbol": "SPY260117P00580000",
                    "qty": "2",
                    "side": "short",
                    "cost_basis": "220",
                }])
            self.assertEqual(params["status"], "all")
            self.assertEqual(params["nested"], "true")
            self.assertEqual(params["limit"], "500")
            return _Response(200, [{
                "id": "ord-9",
                "status": "filled",
                "order_class": "mleg",
                "qty": "1",
                "created_at": "2026-01-15T15:00:00Z",
                "filled_at": "2026-01-15T15:00:02Z",
                "filled_avg_price": "-0.80",
                "limit_price": "-0.85",
                "legs": [
                    {
                        "symbol": "SPY260117P00580000",
                        "position_intent": "sell_to_open",
                        "ratio_qty": "1",
                    },
                    {
                        "symbol": "SPY260117P00570000",
                        "position_intent": "buy_to_open",
                        "ratio_qty": "1",
                    },
                ],
            }])

        broker, _session = self._broker(handler)
        self.assertEqual(broker.account_equity(), 100000.5)
        self.assertEqual(broker.get_balances()["total_cash"], 80000.0)
        self.assertEqual(broker.get_account_id(), "PA999")
        self.assertEqual(broker.get_account_id(), "PA999")
        positions = broker.get_positions()
        self.assertEqual(positions[0]["symbol"], "SPY260117P00580000")
        self.assertEqual(positions[0]["quantity"], -2.0)
        orders = broker.get_orders()
        self.assertEqual(orders[0]["id"], "ord-9")
        self.assertEqual(orders[0]["status"], "filled")
        self.assertEqual(orders[0]["symbol"], "SPY")
        self.assertEqual(orders[0]["class"], "multileg")
        self.assertEqual(orders[0]["leg"][0]["side"], "sell_to_open")
        self.assertEqual(orders[0]["avg_fill_price"], "-0.80")
        self.assertNotIn("PA999", str(orders[0]))


class MapTests(unittest.TestCase):
    def test_single_option_order_and_position(self):
        mapped = to_tradier_order({
            "id": "one",
            "status": "new",
            "symbol": "SPY260117P00580000",
            "qty": "3",
            "side": "sell",
            "position_intent": "sell_to_open",
            "type": "limit",
            "limit_price": "1.20",
            "created_at": "2026-02-01T15:00:00Z",
        })
        self.assertEqual(mapped["status"], "pending")
        self.assertEqual(mapped["symbol"], "SPY")
        self.assertEqual(mapped["option_symbol"], "SPY260117P00580000")
        self.assertEqual(mapped["side"], "sell_to_open")
        self.assertEqual(mapped["class"], "option")
        position = to_tradier_position({"symbol": "SPY", "qty": "10", "side": "long"})
        self.assertEqual(position["quantity"], 10.0)


class MarketTests(unittest.TestCase):
    def _client(self, handler):
        session = _Session(handler)
        client = AlpacaMarketData(_settings(), session=session)
        return client, session

    def test_quotes_chain_history_and_expirations(self):
        def handler(method, url, params, body):
            if url.endswith("/v2/stocks/snapshots"):
                self.assertEqual(params["feed"], "iex")
                return _Response(200, {
                    "SPY": {
                        "latestQuote": {"bp": 500.0, "ap": 500.2},
                        "latestTrade": {"p": 500.1, "s": 10},
                        "dailyBar": {"c": 500.1, "v": 1000},
                        "prevDailyBar": {"c": 499.0},
                    }
                })
            if "/v1beta1/options/snapshots?" in url or url.endswith("/v1beta1/options/snapshots"):
                self.assertEqual(params["feed"], "indicative")
                return _Response(200, {
                    "snapshots": {
                        "SPY260117P00580000": {
                            "latestQuote": {"bp": 1.2, "ap": 1.3},
                            "latestTrade": {"p": 1.25},
                            "greeks": {"delta": -0.25, "gamma": 0.01, "theta": -0.04, "vega": 0.1},
                            "impliedVolatility": 0.2,
                        }
                    }
                })
            if "/contracts/SPY260117P00580000" in url:
                return _Response(200, {"open_interest": "1500"})
            if url.endswith("/bars"):
                self.assertEqual(params["feed"], "iex")
                self.assertEqual(params["timeframe"], "1Day")
                if params.get("page_token") == "p2":
                    return _Response(200, {"bars": [{"t": "2026-01-02T05:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 10}]})
                return _Response(200, {
                    "bars": [{"t": "2026-01-03T05:00:00Z", "o": 2, "h": 3, "l": 1, "c": 2.5, "v": 11}],
                    "next_page_token": "p2",
                })
            if url.endswith("/contracts"):
                if params.get("expiration_date"):
                    return _Response(200, {
                        "option_contracts": [
                            {
                                "symbol": "SPY260220P00580000",
                                "type": "put",
                                "strike_price": "580",
                                "open_interest": "900",
                                "expiration_date": "2026-02-20",
                            },
                            {
                                "symbol": "SPY260220C00620000",
                                "type": "call",
                                "strike_price": "620",
                                "open_interest": "800",
                                "expiration_date": "2026-02-20",
                            },
                        ]
                    })
                self.assertEqual(params["expiration_date_gte"], "2026-01-21")
                self.assertEqual(params["expiration_date_lte"], "2026-03-12")
                return _Response(200, {
                    "option_contracts": [
                        {"symbol": "A", "expiration_date": "2026-02-20"},
                        {"symbol": "B", "expiration_date": "2026-02-20"},
                        {"symbol": "C", "expiration_date": "2026-03-06"},
                    ]
                })
            if "/options/snapshots/SPY" in url:
                self.assertEqual(params["feed"], "indicative")
                self.assertEqual(params["expiration_date"], "2026-02-20")
                if params.get("page_token") == "c2":
                    return _Response(200, {
                        "snapshots": {
                            "SPY260220C00620000": {
                                "latestQuote": {"bp": 0.4, "ap": 0.5},
                                "latestTrade": {"p": 0.45},
                                "greeks": {"delta": 0.22},
                                "impliedVolatility": 0.18,
                            }
                        }
                    })
                return _Response(200, {
                    "snapshots": {
                        "SPY260220P00580000": {
                            "latestQuote": {"bp": 1.0, "ap": 1.1},
                            "latestTrade": {"p": 1.05},
                            "greeks": {"delta": -0.24, "theta": -0.03},
                            "impliedVolatility": 0.19,
                        }
                    },
                    "next_page_token": "c2",
                })
            raise AssertionError(url)

        client, session = self._client(handler)
        quote = client.get_quote("SPY")
        self.assertEqual(quote["last"], 500.1)
        self.assertEqual(quote["bid"], 500.0)
        self.assertEqual(quote["prevclose"], 499.0)

        option = client.get_quote("spy260117p00580000", greeks=True)
        self.assertEqual(option["bid"], 1.2)
        self.assertEqual(option["greeks"]["delta"], -0.25)
        self.assertEqual(option["greeks"]["mid_iv"], 0.2)
        self.assertEqual(option["greeks"]["smv_vol"], 0.2)
        self.assertEqual(option["open_interest"], 1500)

        bars = client.get_historical_prices("SPY", start="2026-01-01", end="2026-01-31")
        self.assertEqual([bar["date"] for bar in bars], ["2026-01-02", "2026-01-03"])
        self.assertEqual(bars[0]["close"], 1.5)

        expirations = client.get_option_expirations("SPY", today=date(2026, 1, 1))
        self.assertEqual(expirations, ["2026-02-20", "2026-03-06"])

        chain = client.get_option_chain("SPY", "2026-02-20")
        self.assertEqual(
            [(row["option_type"], row["strike"], row["open_interest"]) for row in chain],
            [("call", 620.0, 800), ("put", 580.0, 900)],
        )
        put = chain[1]
        self.assertEqual(put["greeks"]["delta"], -0.24)
        self.assertEqual(put["bid"], 1.0)
        self.assertTrue(all("alpaca.markets" in call["url"] for call in session.calls))
        self.assertTrue(all(PAPER_BASE_URL not in call["url"] or "/v2/options/contracts" in call["url"]
                            for call in session.calls))

    def test_history_failure_is_empty_and_auth_still_raises(self):
        def boom(method, url, params, body):
            return _Response(500, {"oops": "test-secret-value"})

        client, _session = self._client(boom)
        self.assertEqual(client.get_historical_prices("SPY"), [])

        def denied(method, url, params, body):
            return _Response(403, {"message": "test-secret-value"})

        client, _session = self._client(denied)
        with self.assertRaises(AlpacaAuthSkip) as caught:
            client.get_quote("SPY")
        self.assertNotIn("test-secret-value", str(caught.exception))


class ApplyTests(unittest.TestCase):
    def test_apply_points_the_trading_app_at_alpaca(self):
        saved = {key: os.environ.get(key) for key in (
            "ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY", "ALPACA_BASE_URL", "ALPACA_ALLOW_LIVE",
        )}
        os.environ["ALPACA_API_KEY_ID"] = "test-key"
        os.environ["ALPACA_API_SECRET_KEY"] = "test-secret-value"
        os.environ["ALPACA_BASE_URL"] = ""
        os.environ["ALPACA_ALLOW_LIVE"] = ""
        try:
            paper = SimpleNamespace(PaperBroker=object)
            market = SimpleNamespace(TradierClient=object)
            config = SimpleNamespace(load_config=lambda: None)
            jobs = SimpleNamespace(load_config=lambda: None)
            loader = apply(paper, market, config, jobs)
            self.assertIs(paper.PaperBroker, AlpacaPaperBroker)
            self.assertIs(market.TradierClient, AlpacaMarketData)
            self.assertEqual(loader().base_url, PAPER_BASE_URL)
            self.assertEqual(jobs.load_config().api_token, "***")
            self.assertNotIn("test-secret-value", repr(loader()))
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


if __name__ == "__main__":
    unittest.main()
