"""Sanitized diagnostics and bounded retries for the public cloud workflow."""

import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

from scripts.cloud_job_guard import (
    ALPACA_WARNING,
    STEP_ALPACA,
    STEP_STORAGE,
    STEP_SYNC,
    STEP_TOKEN,
    TOKEN_WARNING,
    TradierAuthSkip,
    _STORAGE_BACKOFF,
    call_with_retries,
    classify,
    diagnostic_line,
    execute,
    is_quota,
    reset_tradier_auth,
    sanitize,
    _execute,
)
from scripts.alpaca_broker import AlpacaAuthSkip


class _Response:
    def __init__(self, status, body="", headers=None):
        self.status_code = status
        self.text = body
        self.headers = headers or {}


class SanitizeTests(unittest.TestCase):
    def test_redacts_account_token_url_and_jwt(self):
        raw = (
            "GET /accounts/VA12345678/orders failed\n"
            "Authorization: Bearer super-secret-token "
            "https://user:s3cret@sandbox.tradier.com/v1/x?token=abcdef "
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJyb2xlIjoic2VydmljZSJ9.signaturepart"
        )
        cleaned = sanitize(raw)
        self.assertNotIn("VA12345678", cleaned)
        self.assertNotIn("super-secret-token", cleaned)
        self.assertNotIn("s3cret", cleaned)
        self.assertNotIn("abcdef", cleaned)
        self.assertNotIn("eyJhbGci", cleaned)
        self.assertNotIn("\n", cleaned)
        self.assertIn("/accounts/[redacted]", cleaned)
        self.assertIn("HTTP 400", sanitize(
            "Tradier sandbox GET /accounts/VA12345678/orders failed with HTTP 400."
        ))

    def test_diagnostic_line_is_one_safe_line(self):
        exc = RuntimeError(
            "Tradier sandbox GET /accounts/6YA000099/orders failed with HTTP 400.\n"
            "Bearer abcdefghijklmnopqrstuvwxyz012345"
        )
        line = diagnostic_line("autostop", STEP_SYNC, exc, fatal=True)
        self.assertTrue(line.startswith("JARVIS_DIAG "))
        self.assertNotIn("\n", line)
        self.assertNotIn("6YA000099", line)
        self.assertNotIn("abcdefghijklmnopqrstuvwxyz012345", line)
        self.assertIn('step="Tradier sync"', line)
        self.assertIn("exc=RuntimeError", line)
        self.assertIn("fatal=1", line)
        self.assertIn("HTTP 400", line)

    def test_env_value_is_not_repeated(self):
        import os

        os.environ["TRADIER_API_TOKEN"] = "sandbox-token-value-not-real"
        try:
            cleaned = sanitize("token was sandbox-token-value-not-real in the body")
        finally:
            del os.environ["TRADIER_API_TOKEN"]
        self.assertNotIn("sandbox-token-value-not-real", cleaned)
        self.assertIn("[redacted]", cleaned)

    def test_alpaca_secret_and_header_are_not_repeated(self):
        import os

        os.environ["ALPACA_API_SECRET_KEY"] = "alpaca-secret-value-not-real"
        try:
            cleaned = sanitize(
                "APCA-API-SECRET-KEY: alpaca-secret-value-not-real "
                "APCA-API-KEY-ID=another-key"
            )
        finally:
            del os.environ["ALPACA_API_SECRET_KEY"]
        self.assertNotIn("alpaca-secret-value-not-real", cleaned)
        self.assertNotIn("another-key", cleaned)
        self.assertIn("[redacted]", cleaned)


class ClassifyTests(unittest.TestCase):
    def test_steps(self):
        self.assertEqual(
            classify("config load", RuntimeError("TRADIER_API_TOKEN is not set")),
            STEP_TOKEN,
        )
        self.assertEqual(
            classify("config load", RuntimeError("TRADIER_BASE_URL must point at the Tradier Sandbox")),
            STEP_TOKEN,
        )
        self.assertEqual(
            classify(STEP_SYNC, RuntimeError("Tradier sandbox GET /user/profile failed with HTTP 401.")),
            STEP_TOKEN,
        )
        self.assertEqual(
            classify(STEP_SYNC, RuntimeError("Could not resolve a sandbox account number.")),
            STEP_TOKEN,
        )
        self.assertEqual(
            classify(STEP_SYNC, RuntimeError("No pude usar el almacén para data/paper_orders.csv (HTTP 503).")),
            STEP_STORAGE,
        )
        self.assertEqual(
            classify(STEP_SYNC, RuntimeError("GET tradier /v1/user/profile failed with HTTP 400 (quota).")),
            STEP_SYNC,
        )
        self.assertEqual(
            classify(STEP_SYNC, RuntimeError("Alpaca paper GET /v2/account failed with HTTP 401.")),
            STEP_ALPACA,
        )
        self.assertEqual(
            classify("config load", RuntimeError("ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are not set.")),
            STEP_ALPACA,
        )
        self.assertEqual(
            classify(STEP_SYNC, RuntimeError("Alpaca paper GET /v2/orders failed with HTTP 500.")),
            STEP_SYNC,
        )


class RetryTests(unittest.TestCase):
    def setUp(self):
        reset_tradier_auth()

    def tearDown(self):
        reset_tradier_auth()

    def test_quota_400_retries_then_raises_without_body_or_account(self):
        calls = {"n": 0}
        waits = []

        def send():
            calls["n"] += 1
            if calls["n"] < 3:
                return _Response(400, "Quota Violation: Expires 1893456000000 Bearer leaked-token-xyz")
            return _Response(200, "ok")

        response = call_with_retries(
            send,
            "GET",
            "https://user:s3cret@sandbox.tradier.com/v1/accounts/VA12345678/orders?token=abcdef",
            sleep=waits.append,
            now=lambda: 1_700_000_000.0,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(calls["n"], 3)
        self.assertTrue(waits)
        self.assertTrue(all(w <= 20 for w in waits))
        self.assertTrue(is_quota(_Response(400, "Quota Violation: Expires 10")))

    def test_exhausted_quota_hides_secrets(self):
        def send():
            return _Response(
                400,
                "Quota Violation: Expires 10 Bearer supersecrettoken",
            )

        with self.assertRaises(RuntimeError) as caught:
            call_with_retries(
                send,
                "GET",
                "https://user:s3cret@sandbox.tradier.com/v1/accounts/VA12345678/orders?api_key=abcdef",
                sleep=lambda _s: None,
                now=lambda: 10_000_000_000.0,
            )
        text = str(caught.exception)
        self.assertIn("HTTP 400 (quota)", text)
        self.assertNotIn("supersecrettoken", text)
        self.assertNotIn("s3cret", text)
        self.assertNotIn("VA12345678", text)
        self.assertNotIn("abcdef", text)
        self.assertIn("/accounts/[redacted]", text)

    def test_get_500_retries_and_post_500_does_not(self):
        calls = {"n": 0}

        def send():
            calls["n"] += 1
            if calls["n"] == 1:
                return _Response(503, "unavailable")
            return _Response(200, "ok")

        ok = call_with_retries(send, "GET", "https://sandbox.tradier.com/v1/user/profile", sleep=lambda _s: None)
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(calls["n"], 2)

        once = call_with_retries(
            lambda: _Response(503, "no"),
            "POST",
            "https://sandbox.tradier.com/v1/accounts/VA1/orders",
            sleep=lambda _s: None,
        )
        self.assertEqual(once.status_code, 503)

    def test_401_is_not_retried(self):
        calls = {"n": 0}

        def send():
            calls["n"] += 1
            return _Response(401, "unauthorized")

        response = call_with_retries(
            send, "GET", "https://example.test/v1/user/profile", sleep=lambda _s: None
        )
        self.assertEqual(response.status_code, 401)
        self.assertEqual(calls["n"], 1)

    def test_supabase_401_is_returned(self):
        calls = {"n": 0}

        def send():
            calls["n"] += 1
            return _Response(401, "invalid jwt")

        response = call_with_retries(
            send,
            "GET",
            "https://abc.supabase.co/rest/v1/jarvis_files",
            sleep=lambda _s: None,
        )
        self.assertEqual(response.status_code, 401)
        self.assertEqual(calls["n"], 1)

    def test_tradier_401_skips_later_calls_and_hides_secrets(self):
        calls = {"n": 0}

        def send():
            calls["n"] += 1
            return _Response(401, "unauthorized Bearer supersecrettoken")

        with self.assertRaises(TradierAuthSkip) as caught:
            call_with_retries(
                send,
                "GET",
                "https://user:s3cret@sandbox.tradier.com/v1/accounts/VA12345678/orders?token=abcdef",
                sleep=lambda _s: None,
            )
        self.assertEqual(calls["n"], 1)
        text = str(caught.exception)
        self.assertIn("HTTP 401", text)
        self.assertIn("Tradier sandbox GET /accounts/[redacted]/orders", text)
        self.assertNotIn("VA12345678", text)
        self.assertNotIn("supersecrettoken", text)
        self.assertNotIn("s3cret", text)
        self.assertNotIn("abcdef", text)
        with self.assertRaises(TradierAuthSkip):
            call_with_retries(
                send,
                "GET",
                "https://sandbox.tradier.com/v1/markets/quotes",
                sleep=lambda _s: None,
            )
        self.assertEqual(calls["n"], 1)

    def test_alpaca_401_skips_later_calls_and_hides_the_body(self):
        calls = {"n": 0}

        def send():
            calls["n"] += 1
            return _Response(401, "unauthorized APCA-API-SECRET-KEY supersecrettoken")

        with self.assertRaises(AlpacaAuthSkip) as caught:
            call_with_retries(
                send,
                "GET",
                "https://paper-api.alpaca.markets/v2/account",
                sleep=lambda _s: None,
            )
        self.assertEqual(calls["n"], 1)
        text = str(caught.exception)
        self.assertIn("HTTP 401", text)
        self.assertIn("Alpaca paper GET /v2/account", text)
        self.assertNotIn("supersecrettoken", text)
        with self.assertRaises(AlpacaAuthSkip):
            call_with_retries(
                send,
                "GET",
                "https://data.alpaca.markets/v1beta1/options/snapshots/SPY",
                sleep=lambda _s: None,
            )
        self.assertEqual(calls["n"], 1)

        supabase = {"n": 0}

        def supabase_send():
            supabase["n"] += 1
            return _Response(200, "[]")

        ok = call_with_retries(
            supabase_send,
            "GET",
            "https://abc.supabase.co/rest/v1/jarvis_files",
            sleep=lambda _s: None,
        )
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(supabase["n"], 1)

    def test_alpaca_403_and_post_5xx_are_not_retried(self):
        calls = {"n": 0}

        def send():
            calls["n"] += 1
            return _Response(403, "forbidden")

        with self.assertRaises(AlpacaAuthSkip) as caught:
            call_with_retries(
                send,
                "POST",
                "https://paper-api.alpaca.markets/v2/orders",
                sleep=lambda _s: None,
            )
        self.assertEqual(calls["n"], 1)
        self.assertIn("HTTP 403", str(caught.exception))

        reset_tradier_auth()
        once = call_with_retries(
            lambda: _Response(503, "no"),
            "POST",
            "https://paper-api.alpaca.markets/v2/orders",
            sleep=lambda _s: None,
        )
        self.assertEqual(once.status_code, 503)

    def test_tradier_403_is_not_retried(self):
        calls = {"n": 0}

        def send():
            calls["n"] += 1
            return _Response(403, "forbidden")

        with self.assertRaises(TradierAuthSkip) as caught:
            call_with_retries(
                send,
                "POST",
                "https://sandbox.tradier.com/v1/accounts/VA1/orders",
                sleep=lambda _s: None,
            )
        self.assertEqual(calls["n"], 1)
        self.assertIn("HTTP 403", str(caught.exception))
        self.assertNotIn("VA1", str(caught.exception))

    def test_supabase_526_retries_reads_and_writes_under_30s(self):
        calls = {"n": 0}
        waits = []

        def send():
            calls["n"] += 1
            if calls["n"] < 5:
                return _Response(526, "<html>cloudflare</html>")
            return _Response(200, "[]")

        response = call_with_retries(
            send,
            "GET",
            "https://abc.supabase.co/rest/v1/jarvis_files",
            sleep=waits.append,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(calls["n"], 5)
        self.assertEqual(tuple(waits), _STORAGE_BACKOFF)
        self.assertLessEqual(sum(waits), 30)

        custom = {"n": 0}

        def custom_send():
            custom["n"] += 1
            if custom["n"] == 1:
                return _Response(526, "origin ssl")
            return _Response(200, "[]")

        custom_waits = []
        ok = call_with_retries(
            custom_send,
            "POST",
            "https://db.example.com/rest/v1/rpc/jarvis_write",
            sleep=custom_waits.append,
        )
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(custom_waits, [2.0])

    def test_tradier_order_post_526_is_not_retried(self):
        calls = {"n": 0}

        def send():
            calls["n"] += 1
            return _Response(526, "no")

        response = call_with_retries(
            send,
            "POST",
            "https://sandbox.tradier.com/v1/accounts/VA1/orders",
            sleep=lambda _s: None,
        )
        self.assertEqual(response.status_code, 526)
        self.assertEqual(calls["n"], 1)

    def test_connection_error_retries_get_only(self):
        calls = {"n": 0}

        def send():
            calls["n"] += 1
            if calls["n"] < 2:
                raise ConnectionError("reset")
            return _Response(200, "ok")

        ok = call_with_retries(send, "GET", "https://example.test/x", sleep=lambda _s: None)
        self.assertEqual(ok.status_code, 200)

        with self.assertRaises(ConnectionError):
            call_with_retries(
                lambda: (_ for _ in ()).throw(ConnectionError("reset")),
                "POST",
                "https://example.test/orders",
                sleep=lambda _s: None,
            )


class _Store:
    def __init__(self, error=None):
        self.error = error
        self.reads = 0

    def read(self, path):
        self.reads += 1
        if self.error:
            raise self.error
        return ""


def _mods(sync_error=None, config_error=None, store=None, after_sync=None):
    storage = SimpleNamespace(install=lambda: store)
    jobs = SimpleNamespace()

    def _sync(broker):
        if sync_error:
            raise sync_error
        return {"added_orders": 0, "added_closes": 0}

    def main(argv):
        jobs._sync(object())
        if after_sync:
            after_sync()
        return 0

    jobs._sync = _sync
    jobs.main = main

    def load_config():
        if config_error:
            raise config_error
        return SimpleNamespace(base_url="https://sandbox.tradier.com/v1")

    return load_config, jobs, storage


class ExecuteTests(unittest.TestCase):
    def setUp(self):
        reset_tradier_auth()

    def test_sync_quota_is_nonfatal_when_journal_is_up(self):
        load, jobs, storage = _mods(
            sync_error=RuntimeError("GET tradier /v1/user/profile failed with HTTP 400 (quota)."),
            store=_Store(),
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = _execute("alerts", load, jobs, storage)
        self.assertEqual(code, 0)
        self.assertIn("fatal=0", buf.getvalue())
        self.assertIn('step="Tradier sync"', buf.getvalue())
        self.assertEqual(storage.install().reads, 0)

    def test_auth_failure_warns_and_skips_tradier_steps(self):
        load, jobs, storage = _mods(
            sync_error=RuntimeError(
                "Tradier sandbox GET /accounts/VA12345678/orders failed with HTTP 401."
            ),
            store=_Store(),
        )
        continued = {"yes": False}

        def main(argv):
            jobs._sync(object())
            continued["yes"] = True
            return 0

        jobs.main = main
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = _execute("autostop", load, jobs, storage)
        text = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertFalse(continued["yes"])
        self.assertIn('step="Tradier sandbox token check"', text)
        self.assertIn("exc=RuntimeError", text)
        self.assertIn("fatal=0", text)
        self.assertIn("HTTP 401", text)
        self.assertIn(TOKEN_WARNING, text)
        self.assertNotIn("VA12345678", text)
        self.assertNotIn("fatal=1", text)
        self.assertNotIn("Traceback", text)
        self.assertEqual(text.count("JARVIS_DIAG"), 1)
        self.assertEqual(text.count(TOKEN_WARNING), 1)

    def test_auth_403_warns_for_alerts_and_scan(self):
        for job in ("alerts", "scan"):
            reset_tradier_auth()
            load, jobs, storage = _mods(
                sync_error=RuntimeError(
                    "Tradier API request to /markets/quotes failed with HTTP 403."
                ),
                store=_Store(),
            )
            continued = {"yes": False}

            def main(argv, jobs=jobs, continued=continued):
                jobs._sync(object())
                continued["yes"] = True
                return 0

            jobs.main = main
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = _execute(job, load, jobs, storage)
            text = buf.getvalue()
            self.assertEqual(code, 0, job)
            self.assertFalse(continued["yes"], job)
            self.assertIn("fatal=0", text)
            self.assertIn("HTTP 403", text)
            self.assertIn(TOKEN_WARNING, text)
            self.assertIn(f"job={job}", text)

    def test_auth_skip_is_not_swallowed_by_except_exception(self):
        load, jobs, storage = _mods(store=_Store())
        continued = {"yes": False}

        def main(argv):
            try:
                raise TradierAuthSkip(
                    "Tradier sandbox GET /markets/quotes failed with HTTP 401."
                )
            except Exception:
                continued["yes"] = True
                return 0

        jobs.main = main
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = _execute("alerts", load, jobs, storage)
        self.assertEqual(code, 0)
        self.assertFalse(continued["yes"])
        self.assertIn("fatal=0", buf.getvalue())
        self.assertIn(TOKEN_WARNING, buf.getvalue())

    def test_network_and_code_errors_stay_fatal(self):
        for exc in (ConnectionError("reset"), ValueError("bug")):
            reset_tradier_auth()
            load, jobs, storage = _mods(store=_Store())

            def main(argv, exc=exc):
                raise exc

            jobs.main = main
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = _execute("scan", load, jobs, storage)
            self.assertEqual(code, 1, type(exc).__name__)
            self.assertIn("fatal=1", buf.getvalue())
            self.assertNotIn(TOKEN_WARNING, buf.getvalue())

    def test_http_layer_auth_skip_exits_0(self):
        load, jobs, storage = _mods(store=_Store())

        def main(argv):
            raise TradierAuthSkip(
                "Tradier sandbox GET /accounts/VA12345678/orders failed with HTTP 401."
            )

        jobs.main = main
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = _execute("scan", load, jobs, storage)
        text = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("exc=RuntimeError", text)
        self.assertIn("fatal=0", text)
        self.assertIn(TOKEN_WARNING, text)
        self.assertNotIn("VA12345678", text)

    def test_supabase_401_is_still_fatal(self):
        load, jobs, storage = _mods(
            sync_error=RuntimeError(
                "No pude usar el almacén para data/paper_orders.csv (HTTP 401)."
            ),
            store=_Store(),
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = _execute("alerts", load, jobs, storage)
        text = buf.getvalue()
        self.assertEqual(code, 1)
        self.assertIn("fatal=1", text)
        self.assertNotIn(TOKEN_WARNING, text)
        self.assertIn('step="Supabase storage connect"', text)

    def test_non_tradier_401_is_still_fatal(self):
        load, jobs, storage = _mods(
            sync_error=RuntimeError("upstream GET /v1/orders failed with HTTP 401."),
            store=_Store(),
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = _execute("alerts", load, jobs, storage)
        self.assertEqual(code, 1)
        self.assertIn("fatal=1", buf.getvalue())
        self.assertNotIn(TOKEN_WARNING, buf.getvalue())

    def test_journal_storage_failure_is_fatal(self):
        load, jobs, storage = _mods(
            sync_error=RuntimeError(
                "No pude usar el almacén para data/paper_orders.csv (HTTP 503)."
            ),
            store=_Store(),
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = _execute("alerts", load, jobs, storage)
        self.assertEqual(code, 1)
        self.assertIn('step="Supabase storage connect"', buf.getvalue())

    def test_scan_slot_526_does_not_abort_autostop(self):
        store = _Store(error=RuntimeError(
            "No pude usar el almacén para data/cloud_scan_slot.txt (HTTP 526)."
        ))
        load, jobs, storage = _mods(store=store)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = _execute("autostop", load, jobs, storage)
        self.assertEqual(code, 0)
        self.assertEqual(store.reads, 0)
        self.assertNotIn("JARVIS_DIAG", buf.getvalue())

    def test_missing_token_is_token_check(self):
        load, jobs, storage = _mods(config_error=RuntimeError("TRADIER_API_TOKEN is not set."))
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = _execute("alerts", load, jobs, storage)
        self.assertEqual(code, 1)
        self.assertIn('step="Tradier sandbox token check"', buf.getvalue())

    def test_sync_failure_without_store_is_fatal(self):
        load, jobs, storage = _mods(
            sync_error=RuntimeError("Tradier sandbox GET /user/profile failed with HTTP 500."),
            store=None,
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = _execute("autostop", load, jobs, storage)
        self.assertEqual(code, 1)
        self.assertIn("fatal=1", buf.getvalue())

    def test_alpaca_auth_failure_warns_and_skips_later_steps(self):
        load, jobs, storage = _mods(
            sync_error=RuntimeError("Alpaca paper GET /v2/orders failed with HTTP 403."),
            store=_Store(),
        )
        continued = {"yes": False}

        def main(argv):
            jobs._sync(object())
            continued["yes"] = True
            return 0

        jobs.main = main
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = _execute("alerts", load, jobs, storage)
        text = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertFalse(continued["yes"])
        self.assertIn('step="Alpaca paper key check"', text)
        self.assertIn("fatal=0", text)
        self.assertIn("HTTP 403", text)
        self.assertIn(ALPACA_WARNING, text)
        self.assertNotIn(TOKEN_WARNING, text)
        self.assertNotIn("fatal=1", text)
        self.assertEqual(text.count("JARVIS_DIAG"), 1)

    def test_alpaca_auth_skip_exits_0(self):
        load, jobs, storage = _mods(store=_Store())

        def main(argv):
            raise AlpacaAuthSkip("Alpaca paper GET /v2/positions failed with HTTP 401.")

        jobs.main = main
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = _execute("scan", load, jobs, storage)
        text = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("exc=RuntimeError", text)
        self.assertIn("fatal=0", text)
        self.assertIn(ALPACA_WARNING, text)

    def test_alpaca_http_500_sync_stays_nonfatal_when_journal_is_up(self):
        load, jobs, storage = _mods(
            sync_error=RuntimeError("Alpaca paper GET /v2/orders failed with HTTP 500."),
            store=_Store(),
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = _execute("autostop", load, jobs, storage)
        text = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("fatal=0", text)
        self.assertIn('step="Tradier sync"', text)
        self.assertNotIn(ALPACA_WARNING, text)

    def test_missing_alpaca_keys_are_fatal(self):
        import os

        os.environ["BROKER"] = "alpaca"
        os.environ.pop("ALPACA_API_KEY_ID", None)
        os.environ.pop("ALPACA_API_SECRET_KEY", None)
        try:
            load, jobs, storage = _mods(store=_Store())
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = _execute("alerts", load, jobs, storage)
        finally:
            del os.environ["BROKER"]
        text = buf.getvalue()
        self.assertEqual(code, 1)
        self.assertIn('step="Alpaca paper key check"', text)
        self.assertIn("fatal=1", text)
        self.assertNotIn(ALPACA_WARNING, text)

    def test_alpaca_provider_replaces_the_tradier_loader(self):
        import os

        import scripts.alpaca_broker as alpaca
        import scripts.cloud_job_guard as guard

        os.environ["BROKER"] = "alpaca"
        called = {"install": 0, "tradier": 0}

        def install(cloud_jobs):
            called["install"] += 1

            def load_config():
                return SimpleNamespace(base_url="https://paper-api.alpaca.markets")

            cloud_jobs.load_config = load_config
            return load_config

        real = alpaca.install
        alpaca.install = install
        guard._ALPACA = None
        try:
            def tradier_load():
                called["tradier"] += 1
                raise RuntimeError("TRADIER_API_TOKEN is not set.")

            load, jobs, storage = _mods(store=_Store())
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = _execute("alerts", tradier_load, jobs, storage)
            self.assertEqual(code, 0)
            self.assertEqual(called["install"], 1)
            self.assertEqual(called["tradier"], 0)
            self.assertEqual(jobs.load_config().base_url, "https://paper-api.alpaca.markets")
            self.assertNotIn("JARVIS_DIAG", buf.getvalue())
        finally:
            alpaca.install = real
            guard._ALPACA = None
            del os.environ["BROKER"]

    def test_unknown_job(self):
        self.assertEqual(execute("trade"), 2)

    def test_missing_package_is_one_diagnostic_line(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = execute("scan")
        line = buf.getvalue().strip()
        self.assertEqual(code, 1)
        self.assertTrue(line.startswith("JARVIS_DIAG "))
        self.assertNotIn("\n", line)
        self.assertNotIn("Traceback", line)
        self.assertIn('step="config load"', line)


class WorkflowTests(unittest.TestCase):
    def test_workflow_prints_only_the_diagnostic_line(self):
        with open(".github/workflows/jarvis-cloud.yml", encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("cloud_job_guard.py", text)
        self.assertIn("JARVIS_DIAG", text)
        self.assertIn(TOKEN_WARNING, text)
        self.assertIn(ALPACA_WARNING, text)
        self.assertEqual(text.count("grep -F '::warning::Tradier sandbox token needs renewing'"), 3)
        self.assertEqual(text.count("grep -F '::warning::Alpaca paper keys need attention'"), 3)
        for name in (
            "BROKER:",
            "ALPACA_API_KEY_ID:",
            "ALPACA_API_SECRET_KEY:",
            "ALPACA_BASE_URL:",
            "TRADIER_API_TOKEN:",
        ):
            self.assertEqual(text.count(name), 3, name)
        self.assertNotIn("ALPACA_ALLOW_LIVE:", text)
        self.assertNotIn("api.alpaca.markets", text)
        self.assertNotIn("python -m src.cloud_jobs", text)
        self.assertIn("group: jarvis-cloud\n", text)
        self.assertNotIn("${{ github.job }}", text)
        self.assertNotRegex(text, r"(?m)^[ \t]*needs:")
        self.assertNotIn("needs.", text)
        for name in ("autostop:", "alerts:", "scan:"):
            self.assertEqual(text.count(f"\n  {name}\n"), 1)


if __name__ == "__main__":
    unittest.main()
