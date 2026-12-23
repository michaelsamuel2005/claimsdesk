"""
A minimal client for OpenAI-compatible chat completions with tool calling.

One code path serves every provider that speaks this protocol, including a
model deployed in Microsoft Foundry (base URL https://<resource>.openai.azure.com/openai/v1)
and a model served by Databricks (base URL https://<workspace>/serving-endpoints).

Only `model`, `messages` and `tools` are sent unless extra parameters are
asked for, because providers and model families disagree about the optional
ones (temperature, max_tokens, ...).

The API key is read from the environment by the caller, kept in memory and
sent only in the request header. It is never written to a log, a transcript
or an error message.
"""
from __future__ import annotations

import random
import time
from urllib.parse import urlparse

from ..httpjson import HttpError, TransportError, request_json

AZURE_SUFFIXES = (".openai.azure.com", ".services.ai.azure.com", ".cognitiveservices.azure.com")
AZURE_LEGACY_API_VERSION = "2024-10-21"
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


class LLMError(Exception):
    """The model endpoint could not be used. `status` is the HTTP status, if any."""

    def __init__(self, message: str, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code


class ContentFiltered(LLMError):
    """The platform's own content filter rejected the request before the model answered."""


def normalise_base_url(url: str) -> str:
    """Accept the address as people paste it from a portal and return the
    base URL for chat completions (without the trailing /chat/completions)."""
    url = url.strip().strip('"').strip("'")
    if not url.lower().startswith("http"):
        url = "https://" + url
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if host.endswith(AZURE_SUFFIXES):
        return f"https://{host}/openai/v1"
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        path = path[: -len("/chat/completions")]
    return f"{parsed.scheme}://{parsed.netloc}{path}"


def _error_details(error: HttpError):
    payload = error.json()
    inner = payload.get("error") if isinstance(payload.get("error"), dict) else payload
    code = str(inner.get("code") or inner.get("error_code") or "")
    message = str(inner.get("message") or error.body[:300])
    return code, message


class ChatClient:
    def __init__(self, base_url: str, model: str, api_key: str, timeout: float = 180.0,
                 max_retries: int = 7, extra_params: dict | None = None, max_wait: float = 90.0):
        if not api_key:
            raise LLMError("no API key: set CLAIMSDESK_API_KEY in your own shell; never paste a key into a chat")
        self.base_url = normalise_base_url(base_url)
        self.host = urlparse(self.base_url).netloc.lower()
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_wait = max_wait
        self.extra_params = dict(extra_params or {})
        self.is_azure = self.host.endswith(AZURE_SUFFIXES)
        self._key = api_key
        # Azure accepts the key either as a bearer token (the way the OpenAI client sends it
        # to the v1 route) or in an api-key header; the first one that works is kept.
        self._auth_styles = ["bearer", "api-key"] if self.is_azure else ["bearer"]
        self._routes = ["v1", "azure-legacy"] if self.is_azure else ["v1"]
        self.calls = 0
        self.retries = 0

    def __repr__(self):  # never show the key
        return f"ChatClient(host={self.host!r}, model={self.model!r})"

    def _headers(self, style: str) -> dict:
        if style == "api-key":
            return {"api-key": self._key}
        return {"Authorization": f"Bearer {self._key}"}

    def _url(self, route: str) -> str:
        if route == "azure-legacy":
            return (f"https://{self.host}/openai/deployments/{self.model}/chat/completions"
                    f"?api-version={AZURE_LEGACY_API_VERSION}")
        return f"{self.base_url}/chat/completions"

    def chat(self, messages: list, tools: list | None = None) -> dict:
        body = {"model": self.model, "messages": messages}
        if tools:
            body["tools"] = tools
        body.update(self.extra_params)
        attempt = 0
        while True:
            style, route = self._auth_styles[0], self._routes[0]
            try:
                self.calls += 1
                return request_json("POST", self._url(route), self._headers(style), body, self.timeout)
            except HttpError as error:
                code, message = _error_details(error)
                lowered = (code + " " + message).lower()
                if error.status == 400 and ("content_filter" in lowered or "content management policy" in lowered
                                            or "responsibleaipolicyviolation" in lowered or "jailbreak" in lowered):
                    raise ContentFiltered(f"blocked by the platform content filter: {message[:200]}", 400, code) from None
                if error.status in (401, 403) and len(self._auth_styles) > 1:
                    self._auth_styles.pop(0)   # try the other way of sending the key
                    continue
                if error.status == 404 and len(self._routes) > 1:
                    self._routes.pop(0)        # try the older Azure route
                    continue
                if error.status == 400:
                    # A provider that rejects an optional parameter: drop it and try again.
                    dropped = [k for k in list(self.extra_params) if k in message]
                    if dropped:
                        for key in dropped:
                            self.extra_params.pop(key, None)
                            body.pop(key, None)
                        continue
                if error.status in RETRY_STATUS and attempt < self.max_retries:
                    attempt += 1
                    self.retries += 1
                    wait = error.retry_after if error.retry_after is not None else min(self.max_wait, 2.0 ** attempt)
                    time.sleep(min(self.max_wait, wait) + random.uniform(0, 0.25))
                    continue
                raise LLMError(f"model endpoint returned HTTP {error.status} ({code or 'no code'}): {message[:400]}",
                               error.status, code) from None
            except TransportError as error:
                if attempt < self.max_retries:
                    attempt += 1
                    self.retries += 1
                    time.sleep(min(self.max_wait, 2.0 ** attempt))
                    continue
                raise LLMError(f"could not reach the model endpoint: {error}") from None
