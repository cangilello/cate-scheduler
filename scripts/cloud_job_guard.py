"""Run a Jarvis cloud job and print one sanitized status line.

The trading code is checked out from the private repo at job time. This
wrapper is what the public workflow executes. Public Actions logs must not
contain tokens, keys, credential URLs, or brokerage account ids. The
workflow prints only lines that start with JARVIS_DIAG and discards the rest.

Retries cover transient network errors, HTTP 5xx, HTTP 429, and Tradier's
sandbox quota response (HTTP 400 with a "Quota Violation" body, not 429).
Supabase reads and writes also retry HTTP 500-599, including Cloudflare
526, with a total backoff under 30 seconds. Order POSTs are not retried on
5xx, so a paper close is not sent twice.

An expired or invalid Tradier sandbox token, or rejected Alpaca paper keys
(HTTP 401 or 403), does not fail the job. The guard logs that with fatal=0,
prints one GitHub Actions warning, and stops only that broker's calls.
Network errors, Supabase errors, a missing token, and other bugs still fail
the job.

``BROKER=alpaca|tradier`` selects the provider. When it is unset, Alpaca
paper is used if both Alpaca keys are present, and Tradier otherwise.
"""

from __future__ import annotations

import os
import re
import sys
import time
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

PREFIX = "JARVIS_DIAG"
STEP_CONFIG = "config load"
STEP_TOKEN = "Tradier sandbox token check"
STEP_ALPACA = "Alpaca paper key check"
STEP_STORAGE = "Supabase storage connect"
STEP_SYNC = "Tradier sync"
STEPS = (STEP_CONFIG, STEP_TOKEN, STEP_ALPACA, STEP_STORAGE, STEP_SYNC)

_ATTEMPTS = 4
_MAX_WAIT_SECONDS = 20.0
_SECRET_ENV = (
    "TRADIER_API_TOKEN",
    "ALPACA_API_KEY_ID",
    "ALPACA_API_SECRET_KEY",
    "SUPABASE_SECRET_KEY",
    "SUPABASE_SERVICE_ROLE_KEY",
    "ALERT_SMTP_PASSWORD",
    "ALERT_WEBHOOK_URL",
    "ALERT_SMTP_USER",
)
_TRANSIENT_EXC = {
    "ConnectionError",
    "Timeout",
    "ConnectTimeout",
    "ReadTimeout",
    "ChunkedEncodingError",
}
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}
# Cloudflare 52x is in this range. Sum is 26s, under the 30s budget.
_STORAGE_BACKOFF = (2.0, 4.0, 8.0, 12.0)
# Fixed text. The diagnostic line already carries the sanitized detail.
TOKEN_WARNING = "::warning::Tradier sandbox token needs renewing"
ALPACA_WARNING = "::warning::Alpaca paper keys need attention"
_ALPACA = None

# Not an Exception: alerts, autostop, and scan catch Exception and would
# otherwise keep calling Tradier (or sleep through the whole universe).

class TradierAuthSkip(BaseException):
    """Tradier rejected the sandbox token. Stop Tradier work and exit 0."""


_auth = {"blocked": False, "status": 0, "warned": False}


def sanitize(text: str) -> str:
    """One short line with secrets and account ids removed."""
    cleaned = str(text).replace("\r", " ").replace("\n", " ").replace('"', "'")
    for name in _SECRET_ENV:
        value = os.environ.get(name, "")
        if len(value) >= 4:
            cleaned = cleaned.replace(value, "[redacted]")
    cleaned = re.sub(r"(https?://)[^/\s:@]+:[^/\s@]+@", r"\1", cleaned, flags=re.I)
    cleaned = re.sub(
        r"(?i)([?&](?:access_token|token|api_key|apikey|key|secret|password|auth)=)[^&\s]+",
        r"\1[redacted]",
        cleaned,
    )
    cleaned = re.sub(r"(?i)\bbearer\s+\S+", "Bearer [redacted]", cleaned)
    cleaned = re.sub(
        r"(?i)(APCA-API-(?:KEY-ID|SECRET-KEY)\s*[:=]\s*)\S+",
        r"\1[redacted]",
        cleaned,
    )
    cleaned = re.sub(
        r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b",
        "[redacted]",
        cleaned,
    )
    cleaned = re.sub(r"(/accounts/)[^/\s]+", r"\1[redacted]", cleaned, flags=re.I)
    cleaned = re.sub(
        r"(?i)(account(?:[\s_-]*number)?\s*[:=]\s*)['\"]?[A-Za-z0-9]+",
        r"\1[redacted]",
        cleaned,
    )
    cleaned = re.sub(
        r"\b(?=[A-Za-z0-9_+\-/]*[A-Za-z])(?=[A-Za-z0-9_+\-/]*\d)[A-Za-z0-9_+\-/]{32,}\b",
        "[redacted]",
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > 180:
        cleaned = cleaned[:177] + "..."
    return cleaned


def _exc_name(exc: BaseException) -> str:
    name = type(exc).__name__
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,40}", name):
        return name
    return "Exception"


def diagnostic_line(job: str, step: str, exc: BaseException, *, fatal: bool) -> str:
    if step not in STEPS:
        step = STEP_CONFIG
    flag = "1" if fatal else "0"
    msg = sanitize(str(exc))
    return (
        f'{PREFIX} job={job} step="{step}" exc={_exc_name(exc)} '
        f'fatal={flag} msg="{msg}"'
    )


def emit(job: str, step: str, exc: BaseException, *, fatal: bool) -> None:
    print(diagnostic_line(job, step, exc, fatal=fatal), flush=True)


def reset_tradier_auth() -> None:
    """Clear the per-job Tradier auth flag. Called at the start of each job."""
    _auth["blocked"] = False
    _auth["status"] = 0
    _auth["warned"] = False


def tradier_auth_failure(exc: BaseException) -> bool:
    """True only for a Tradier HTTP 401 or 403.

    A missing token, a non-sandbox URL, Supabase (including HTTP 401), and
    every other status stay fatal.
    """
    if isinstance(exc, TradierAuthSkip):
        return True
    text = str(exc)
    if not re.search(r"HTTP (401|403)\b", text):
        return False
    low = text.lower()
    if "almacén" in text or "almacen" in low:
        return False
    return "tradier" in low


def warn_tradier_auth(job: str, exc: BaseException) -> None:
    """One fatal=0 diagnostic plus one Actions warning. Further calls are no-ops."""
    if _auth["warned"]:
        return
    _auth["warned"] = True
    # The broker raises RuntimeError. Keep that name on the public line when
    # the HTTP layer stopped the call before the broker could.
    reported: BaseException = exc if type(exc) is RuntimeError else RuntimeError(str(exc))
    alpaca = alpaca_auth_failure(exc)
    emit(job, STEP_ALPACA if alpaca else STEP_TOKEN, reported, fatal=False)
    print(ALPACA_WARNING if alpaca else TOKEN_WARNING, flush=True)


def classify(step: str, exc: BaseException) -> str:
    """Map an exception onto one of the public failure steps."""
    text = str(exc)
    low = text.lower()
    if "almacén" in text or "almacen" in low:
        return STEP_STORAGE
    alpaca_auth = "alpaca" in low and re.search(r"HTTP (401|403)\b", text)
    if (
        alpaca_auth
        or "ALPACA_API_KEY_ID" in text
        or "ALPACA_API_SECRET_KEY" in text
        or "ALPACA_BASE_URL" in text
        or "live alpaca" in low
        or "could not resolve an alpaca" in low
    ):
        return STEP_ALPACA
    tokenish = (
        "TRADIER_API_TOKEN" in text
        or "could not resolve a sandbox account number" in low
        or "not the sandbox" in low
        or "must point at the tradier sandbox" in low
        or bool(re.search(r"HTTP (401|403)\b", text))
    )
    if tokenish:
        return STEP_TOKEN
    if step in STEPS:
        return step
    return STEP_CONFIG


def _body_prefix(response: Any) -> str:
    text = getattr(response, "text", "")
    if not isinstance(text, str):
        return ""
    return text[:240]


def is_quota(response: Any) -> bool:
    status = getattr(response, "status_code", None)
    if status == 429:
        return True
    if status != 400:
        return False
    return "quota violation" in _body_prefix(response).lower()


def safe_target(method: str, url: str) -> str:
    """Service and path only. Host, userinfo, query, and account id are dropped."""
    try:
        parts = urlsplit(url)
        path = parts.path or "/"
        host = (parts.netloc or "").lower()
    except Exception:
        path = "/"
        host = ""
    path = re.sub(r"/accounts/[^/]+", "/accounts/[redacted]", path, flags=re.I)
    if "tradier" in host:
        service = "tradier"
    elif "alpaca" in host:
        service = "alpaca"
    elif "supabase" in host:
        service = "supabase"
    else:
        service = "upstream"
    return f"{method.upper()} {service} {path}"


def _quota_wait(response: Any, fallback: float, now: Callable[[], float]) -> float:
    match = re.search(r"Expires\s+(\d{10,16})", _body_prefix(response))
    if not match:
        return min(max(fallback, 0.25), _MAX_WAIT_SECONDS)
    stamp = int(match.group(1))
    # Tradier sends epoch milliseconds. A 10-digit value is already seconds.
    expiry = stamp / 1000.0 if stamp > 10_000_000_000 else float(stamp)
    delay = expiry - now()
    if delay <= 0:
        delay = fallback
    return min(max(delay, 0.25), _MAX_WAIT_SECONDS)


def _retry_after(response: Any, fallback: float, now: Callable[[], float]) -> float:
    if is_quota(response):
        return _quota_wait(response, fallback, now)
    header = ""
    headers = getattr(response, "headers", None) or {}
    try:
        header = str(headers.get("Retry-After") or headers.get("retry-after") or "")
    except Exception:
        header = ""
    try:
        seconds = float(header)
    except (TypeError, ValueError):
        seconds = fallback
    return min(max(seconds, 0.25), _MAX_WAIT_SECONDS)


def _transient_exception(method: str, exc: BaseException) -> bool:
    # POST retries are unsafe: a timeout may mean the order was accepted.
    if method.upper() != "GET":
        return False
    return type(exc).__name__ in _TRANSIENT_EXC


def _is_tradier_url(url: str) -> bool:
    try:
        host = (urlsplit(url).hostname or "").lower()
    except Exception:
        return False
    return host == "tradier.com" or host.endswith(".tradier.com")


def _tradier_path(url: str) -> str:
    try:
        path = urlsplit(url).path or "/"
    except Exception:
        path = "/"
    if path.startswith("/v1/"):
        path = path[3:]
    path = re.sub(r"/accounts/[^/]+", "/accounts/[redacted]", path, flags=re.I)
    return path or "/"


def _tradier_auth_message(method: str, url: str, status: int) -> str:
    return f"Tradier sandbox {method.upper()} {_tradier_path(url)} failed with HTTP {status}."


def _is_alpaca_url(url: str) -> bool:
    try:
        host = (urlsplit(url).hostname or "").lower()
    except Exception:
        return False
    return host == "alpaca.markets" or host.endswith(".alpaca.markets")


def alpaca_module() -> Any:
    """The Alpaca adapter. Loaded by path so the guard can run as a script."""
    global _ALPACA
    if _ALPACA is not None:
        return _ALPACA
    import importlib

    for name in ("scripts.alpaca_broker", "alpaca_broker"):
        try:
            _ALPACA = importlib.import_module(name)
            return _ALPACA
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError("alpaca_broker")


def alpaca_auth_failure(exc: BaseException) -> bool:
    """True for an Alpaca HTTP 401 or 403, or ``AlpacaAuthSkip``."""
    text = str(exc)
    if "alpaca" in text.lower() and re.search(r"HTTP (401|403)\b", text):
        return True
    try:
        return isinstance(exc, alpaca_module().AlpacaAuthSkip)
    except ModuleNotFoundError:
        return False


def _broker_auth_response(url: str, response: Any) -> bool:
    status = getattr(response, "status_code", None)
    if status not in (401, 403):
        return False
    return _is_tradier_url(url) or _is_alpaca_url(url)


def _raise_broker_auth(method: str, url: str, status: int) -> None:
    _auth["blocked"] = True
    _auth["status"] = status
    if _is_alpaca_url(url):
        mod = alpaca_module()
        raise mod.AlpacaAuthSkip(mod.alpaca_auth_message(method, url, status))
    raise TradierAuthSkip(_tradier_auth_message(method, url, status))


def _is_storage_url(url: str) -> bool:
    """Supabase PostgREST or Storage, including a custom domain.

    The project URL is whatever SUPABASE_URL is set to. The client appends
    ``/rest/v1/jarvis_files`` and does not rewrite the host. A custom domain
    still has that path. Tradier paths are ``/v1/...`` and do not match.
    """
    try:
        parts = urlsplit(url)
    except Exception:
        return False
    host = (parts.netloc or "").lower()
    path = parts.path or ""
    if "supabase.co" in host or "supabase.com" in host:
        return True
    return "/rest/v1/" in path or "/storage/v1/" in path


def _retry_status(method: str, response: Any) -> bool:
    status = getattr(response, "status_code", None)
    if is_quota(response):
        # Rejected before the call ran, including POST.
        return True
    if status == 408 or status == 429:
        return True
    if method.upper() == "GET" and status in _RETRY_STATUS:
        return True
    return False


def _storage_5xx(url: str, response: Any) -> bool:
    status = getattr(response, "status_code", None)
    return (
        _is_storage_url(url)
        and isinstance(status, int)
        and 500 <= status <= 599
    )


def call_with_retries(
    send: Callable[[], Any],
    method: str,
    url: str,
    *,
    attempts: int = _ATTEMPTS,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.time,
) -> Any:
    """Call ``send`` until it returns a non-retryable response or attempts run out.

    A Tradier or Alpaca HTTP 401 or 403 raises on the first response and does
    not call that broker again in this job. Any other 401 is returned.
    Supabase 5xx retries are unchanged.
    """
    delay = 0.5
    last_response = None
    storage_try = 0
    attempt = 0
    while True:
        if _auth["blocked"] and (_is_tradier_url(url) or _is_alpaca_url(url)):
            _raise_broker_auth(method, url, int(_auth["status"] or 401))
        attempt += 1
        try:
            response = send()
        except TradierAuthSkip:
            raise
        except Exception as exc:
            if not _transient_exception(method, exc) or attempt >= attempts:
                raise
            sleep(min(delay, _MAX_WAIT_SECONDS))
            delay = min(delay * 2, _MAX_WAIT_SECONDS)
            continue
        last_response = response
        if _storage_5xx(url, response) and storage_try < len(_STORAGE_BACKOFF):
            sleep(_STORAGE_BACKOFF[storage_try])
            storage_try += 1
            continue
        if _broker_auth_response(url, response):
            # Do not return the body. It can echo the token. Callers must
            # not keep using the broker after a 401 or 403.
            _raise_broker_auth(method, url, int(getattr(response, "status_code")))
        if _retry_status(method, response) and attempt < attempts:
            sleep(_retry_after(response, delay, now))
            delay = min(delay * 2, _MAX_WAIT_SECONDS)
            continue
        if is_quota(response):
            # Do not return the body. Callers would otherwise format a path
            # that contains the brokerage account id.
            raise RuntimeError(
                f"{safe_target(method, url)} failed with HTTP 400 (quota)."
            )
        return response


def install_http_retries() -> None:
    """Patch requests so every Session call uses ``call_with_retries``."""
    import requests

    original = requests.Session.request
    if getattr(original, "_jarvis_retry", False):
        return

    def request(self, method, url, *args, **kwargs):  # type: ignore[no-untyped-def]
        def send():
            return original(self, method, url, *args, **kwargs)

        return call_with_retries(send, str(method), str(url))

    request._jarvis_retry = True  # type: ignore[attr-defined]
    requests.Session.request = request  # type: ignore[method-assign]


def _guard_sync(cloud_jobs: Any, job: str, state: dict, *, store_ready: bool) -> None:
    original = cloud_jobs._sync

    def wrapped(broker: Any) -> Any:
        state["step"] = STEP_SYNC
        try:
            return original(broker)
        except Exception as exc:
            kind = classify(STEP_SYNC, exc)
            # Storage failures are fatal. A Tradier sync failure is non-fatal
            # only when the hosted journal already answered, matching the
            # dashboard (the stored positions can still be managed). HTTP
            # 401/403 is re-raised so the job warns once and does not continue
            # into quotes, orders, or the rest of the scan.
            if kind != STEP_SYNC or not store_ready:
                state["step"] = kind
                raise
            emit(job, STEP_SYNC, exc, fatal=False)
            return None

    cloud_jobs._sync = wrapped


def _execute(job: str, load_config: Callable, cloud_jobs: Any, storage: Any) -> int:
    reset_tradier_auth()
    state = {"step": STEP_CONFIG}
    try:
        try:
            if alpaca_module().selected_provider() == "alpaca":
                # cloud_jobs.main calls its own load_config binding, and this
                # function was given the Tradier loader. install() replaces both.
                load_config = alpaca_module().install(cloud_jobs)
        except Exception as exc:
            state["step"] = classify(STEP_CONFIG, exc)
            raise
        try:
            load_config()
        except Exception as exc:
            state["step"] = classify(STEP_CONFIG, exc)
            raise
        state["step"] = STEP_STORAGE
        store = storage.install()
        # cloud_scan_slot.txt only records which scan window already ran.
        # alerts and autostop do not need it, so a Cloudflare 526 on that
        # file must not abort them. The hosted journal is what they use.
        store_ready = store is not None
        _guard_sync(cloud_jobs, job, state, store_ready=store_ready)
        # alerts/autostop next enter broker sync. scan stays on the storage
        # step so a later journal error is not reported as a config failure.
        if job in {"alerts", "autostop"}:
            state["step"] = STEP_SYNC
        result = cloud_jobs.main([job])
        return int(result or 0)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        # Raised under the requests patch. Private job code catches Exception
        # and would otherwise keep calling the broker; this skips that work.
        if tradier_auth_failure(exc) or alpaca_auth_failure(exc):
            warn_tradier_auth(job, exc)
            return 0
        if not isinstance(exc, Exception):
            raise
        emit(job, classify(state["step"], exc), exc, fatal=True)
        return 1


def execute(job: str) -> int:
    if job not in {"autostop", "alerts", "scan"}:
        print("uso: python scripts/cloud_job_guard.py autostop|alerts|scan", file=sys.stderr)
        return 2
    sys.path.insert(0, os.getcwd())
    try:
        install_http_retries()
        from src.config import load_config
        from src import cloud_jobs, storage
    except Exception as exc:
        emit(job, STEP_CONFIG, exc, fatal=True)
        return 1
    return _execute(job, load_config, cloud_jobs, storage)


def main(argv: Optional[list[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("uso: python scripts/cloud_job_guard.py autostop|alerts|scan", file=sys.stderr)
        return 2
    return execute(args[0])


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
