"""Small JSON-over-HTTPS helper on the standard library only.

Used for the model endpoint and for the Databricks SQL API, so the project
needs no vendor SDK. Request headers are never logged or put in an error
message, because they carry the API key or token.
"""
from __future__ import annotations

import json
import ssl
import urllib.error
import urllib.request


class HttpError(Exception):
    def __init__(self, status: int, body: str, retry_after: float | None = None):
        self.status = status
        self.body = body or ""
        self.retry_after = retry_after
        super().__init__(f"HTTP {status}: {self.body[:500]}")

    def json(self) -> dict:
        try:
            value = json.loads(self.body)
            return value if isinstance(value, dict) else {}
        except ValueError:
            return {}


class TransportError(Exception):
    """The request never produced an HTTP response (DNS, TLS, timeout...)."""


def _context() -> ssl.SSLContext:
    try:
        import certifi  # present in most Python installs; fixes macOS certificate stores

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


_CONTEXT = None


def request_json(method: str, url: str, headers: dict, body: dict | None = None, timeout: float = 120.0) -> dict:
    global _CONTEXT
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Accept", "application/json")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    for key, value in headers.items():
        req.add_header(key, value)
    kwargs = {"timeout": timeout}
    if url.lower().startswith("https://"):
        if _CONTEXT is None:
            _CONTEXT = _context()
        kwargs["context"] = _CONTEXT
    try:
        with urllib.request.urlopen(req, **kwargs) as response:
            text = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as error:
        text = ""
        try:
            text = error.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        retry_after = None
        try:
            raw = error.headers.get("Retry-After") if error.headers else None
            retry_after = float(raw) if raw else None
        except (TypeError, ValueError):
            retry_after = None
        raise HttpError(error.code, text, retry_after) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
        raise TransportError(f"{type(error).__name__}: {getattr(error, 'reason', error)}") from None
    try:
        value = json.loads(text) if text else {}
    except ValueError:
        raise TransportError(f"response was not JSON: {text[:200]!r}") from None
    if not isinstance(value, dict):
        raise TransportError("response JSON was not an object")
    return value
