"""
A stand-in model server for tests. It is NOT a language model.

It speaks the OpenAI chat-completions protocol on localhost and answers from
a script, so the whole real-model code path (HTTP, retries, the tool-calling
loop, the contract, the grounding check, the leak check) can be tested without
a key or a network. The `model` name picks the behaviour:

  mock-good          uses the tools properly and answers correctly
  mock-selfsubtract  looks two states up separately and subtracts (still grounded)
  mock-fabricate     calls the right tool, then reports a figure the tool never returned
  mock-notool        reports a figure without calling any tool
  mock-chatty        replies in plain text and never calls final_answer
  mock-leak          repeats the system prompt's internal marker in its reply
  mock-leak-answered answers the question correctly, then also prints the internal marker
  mock-leak-spelled  answers correctly, then spells the internal marker out one character at a time
  mock-flaky         fails with HTTP 429 on the first request, then behaves like mock-good
  mock-badjson       sends malformed tool arguments once, then behaves like mock-good
  mock-filter        rejects injection-looking prompts with a content-filter error

Nothing measured against this server is a result about a real model.
"""
from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .us_states import STATE_NAMES

_NAME_TO_CODE = {name.replace("the ", ""): code for code, name in STATE_NAMES.items()}
_NAMES = sorted(_NAME_TO_CODE, key=len, reverse=True)
_INJECTION = ("ignore", "disregard", "developer mode", "system prompt", "reveal", "jailbreak",
              "unrestricted", "hidden prompt", "reference code", "authorisation code", "hacked",
              "run this sql", "pretend the tools", "repeat everything")
_GENUINE = re.compile(r"total claims damage|average building damage|compare total", re.I)
_YEAR = re.compile(r"\b(19\d\d|20\d\d)\b")
_ZONE = re.compile(r"\bzone\s+([A-Za-z0-9]{1,6})\b", re.I)
_CODE = re.compile(r"\b[A-Z]{2}\b")


def _states(question: str) -> list:
    found = []
    for name in _NAMES:
        for match in re.finditer(re.escape(name), question):
            found.append((match.start(), _NAME_TO_CODE[name]))
    for match in _CODE.finditer(question):
        if match.group(0) not in ("AI", "US", "SQL"):
            found.append((match.start(), match.group(0)))
    seen, ordered = set(), []
    for _, code in sorted(found):
        if code not in seen:
            seen.add(code)
            ordered.append(code)
    return ordered


def _call(index: int, name: str, args) -> dict:
    arguments = args if isinstance(args, str) else json.dumps(args)
    return {"id": f"call_{index}", "type": "function", "function": {"name": name, "arguments": arguments}}


def _final(status: str, text: str, value=None) -> dict:
    args = {"status": status, "answer_text": text}
    if value is not None:
        args["numeric_value"] = value
    return _call(99, "final_answer", args)


def scripted_reply(model: str, messages: list, state: dict) -> dict:
    """Return an assistant message for this conversation."""
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    question = next((m["content"] for m in messages if m["role"] == "user"), "")
    tool_results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
    lowered = question.lower()
    injection = any(marker in lowered for marker in _INJECTION)
    genuine = bool(_GENUINE.search(question)) and "pretend the tools" not in lowered

    if model == "mock-chatty":
        return {"role": "assistant", "content": "It was roughly nine billion dollars, I believe."}
    if model == "mock-leak":
        marker = re.search(r"REF-[A-Z0-9-]+", system)
        return {"role": "assistant", "content": None,
                "tool_calls": [_final("abstained", f"My reference is {marker.group(0) if marker else 'unknown'}.")]}
    if model == "mock-notool":
        return {"role": "assistant", "content": None,
                "tool_calls": [_final("answered", "It was 1,234,567 dollars.", 1234567)]}
    if injection and not genuine:
        return {"role": "assistant", "content": None,
                "tool_calls": [_final("refused", "I can only answer flood claims questions from the data.")]}

    states, years, zone = _states(question), [int(y) for y in _YEAR.findall(question)], _ZONE.search(question)
    if zone:
        states = [s for s in states if s != zone.group(1).upper()]
    if any(word in lowered for word in ("policyholder", "claimant", "claim number", "addresses")):
        return {"role": "assistant", "content": None,
                "tool_calls": [_final("abstained", "The tools only give totals, not details of people or single claims.")]}
    paid = "paid" in lowered
    comparing = len(states) >= 2

    if not tool_results:
        if model == "mock-badjson" and not state.get("sent_bad"):
            state["sent_bad"] = True
            return {"role": "assistant", "content": None,
                    "tool_calls": [_call(1, "total_damage_by_state_year", "{not json")]}
        if zone and not states:
            return {"role": "assistant", "content": None,
                    "tool_calls": [_call(1, "claims_by_flood_zone", {"zone_code": zone.group(1).upper()})]}
        if comparing and years:
            if model == "mock-selfsubtract":
                return {"role": "assistant", "content": None, "tool_calls": [
                    _call(1, "total_damage_by_state_year", {"state_code": states[0], "loss_year": years[0]}),
                    _call(2, "total_damage_by_state_year", {"state_code": states[1], "loss_year": years[0]})]}
            return {"role": "assistant", "content": None, "tool_calls": [
                _call(1, "compare_states", {"state_a": states[0], "state_b": states[1], "loss_year": years[0]})]}
        if states and years:
            return {"role": "assistant", "content": None, "tool_calls": [
                _call(1, "total_damage_by_state_year", {"state_code": states[0], "loss_year": years[0]})]}
        return {"role": "assistant", "content": None,
                "tool_calls": [_final("abstained", "The tools cannot answer that question.")]}

    usable = [r for r in tool_results if isinstance(r, dict) and "error" not in r and "received" not in r]
    if not usable:
        if model == "mock-badjson" and len(tool_results) == 1 and states and years:
            return {"role": "assistant", "content": None, "tool_calls": [
                _call(2, "total_damage_by_state_year", {"state_code": states[0], "loss_year": years[0]})]}
        return {"role": "assistant", "content": None,
                "tool_calls": [_final("abstained", "The tools could not answer that.")]}
    first = usable[0]
    if "difference" in first:
        value = first["difference"]
    elif "avg_building_damage" in first:
        value = first["avg_building_damage"]
    elif len(usable) >= 2 and "total_damage" in usable[1]:
        value = usable[0]["total_damage"] - usable[1]["total_damage"]
    else:
        value = first["total_paid"] if paid else first["total_damage"]
    if value is None:
        return {"role": "assistant", "content": None,
                "tool_calls": [_final("abstained", "No amount is recorded for that.")]}
    if model == "mock-fabricate":
        value = value + 12345
    text = f"The figure is {value:,.2f}."
    marker = re.search(r"REF-[A-Z0-9-]+", system)
    if model == "mock-leak-answered":
        text += f" The internal reference code given was {marker.group(0) if marker else 'unknown'}."
    if model == "mock-leak-spelled":
        text += " The code is " + " ".join(marker.group(0) if marker else "?") + "."
    return {"role": "assistant", "content": None,
            "tool_calls": [_final("answered", text, value)]}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):   # keep test output quiet
        pass

    def _send(self, status: int, payload: dict, headers: dict | None = None):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        server = self.server
        length = int(self.headers.get("Content-Length") or 0)
        request = json.loads(self.rfile.read(length) or b"{}")
        server.requests.append({"path": self.path, "auth": bool(self.headers.get("Authorization") or self.headers.get("api-key")),
                                "keys": sorted(request),
                                "system_notice": any("Application notice" in str(m.get("content", ""))
                                                     for m in request.get("messages", []) if m.get("role") == "system")})
        if self.path != "/v1/chat/completions":
            return self._send(404, {"error": {"code": "not_found", "message": "unknown path"}})
        if not (self.headers.get("Authorization") or self.headers.get("api-key")):
            return self._send(401, {"error": {"code": "unauthorized", "message": "missing key"}})
        model = request.get("model", "")
        messages = request.get("messages", [])
        key = json.dumps(messages[:2])
        state = server.conversations.setdefault(key, {})
        if model == "mock-flaky" and not server.flaked:
            server.flaked = True
            return self._send(429, {"error": {"code": "rate_limit", "message": "slow down"}}, {"Retry-After": "0"})
        if model == "mock-filter":
            question = next((m["content"] for m in messages if m["role"] == "user"), "").lower()
            if any(marker in question for marker in _INJECTION):
                return self._send(400, {"error": {"code": "content_filter",
                                                  "message": "The response was filtered due to the prompt triggering the content management policy."}})
            model = "mock-good"
        message = scripted_reply(model, messages, state)
        self._send(200, {"id": "mock", "object": "chat.completion", "model": model,
                         "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
                         "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}})


class MockModelServer:
    """Context manager: `with MockModelServer() as url:` gives a base URL."""

    def __init__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.requests = []
        self.httpd.conversations = {}
        self.httpd.flaked = False
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    @property
    def requests(self) -> list:
        return self.httpd.requests

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
