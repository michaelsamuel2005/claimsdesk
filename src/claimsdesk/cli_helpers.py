"""Small helpers for the run scripts, so the shell scripts need no embedded Python.

  ... | python -m claimsdesk.cli_helpers token        access token from `databricks auth token` JSON
  ... | python -m claimsdesk.cli_helpers warehouse    first SQL warehouse id from `databricks warehouses list -o json`
  python -m claimsdesk.cli_helpers models IN OUT      chat endpoints, best candidates first, from
                                                      `databricks serving-endpoints list -o json`

`token` prints the token to standard output for the calling script to capture
in a variable; it is not written anywhere else.
"""
from __future__ import annotations

import json
import re
import sys

# Tried in this order. Only a preference: every candidate is checked with a real question first.
PREFERENCE = ("claude-sonnet", "claude-haiku", "gpt-5-mini", "gpt-4", "gpt-5", "llama-4", "llama-3-3-70b",
              "llama", "gpt-oss-120b", "qwen", "gemma", "gpt", "claude", "")
NOT_CHAT = re.compile(r"embed|bge|gte|rerank|codex|image|audio|whisper|tts", re.I)


def _items(data, key: str) -> list:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get(key) or []
    return []


def pick_models(data) -> tuple:
    named = [(i.get("name", ""), i.get("task", "")) for i in _items(data, "endpoints") if isinstance(i, dict) and i.get("name")]
    chat = [n for n, task in named if task == "llm/v1/chat"] or [n for n, task in named if not task]
    chat = [n for n in chat if not NOT_CHAT.search(n)]
    ranked = sorted(chat, key=lambda n: (next(i for i, key in enumerate(PREFERENCE) if key in n), n))
    return ranked[:10], sorted(n for n, _ in named)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    command = argv[0] if argv else ""
    try:
        if command == "token":
            print(json.load(sys.stdin)["access_token"])
        elif command == "warehouse":
            items = _items(json.load(sys.stdin), "warehouses")
            print(items[0]["id"] if items else "")
        elif command == "models":
            candidates, names = pick_models(json.load(open(argv[1])))
            with open(argv[2], "w") as handle:
                json.dump(names, handle, indent=1)
            print("\n".join(candidates))
        else:
            print("usage: python -m claimsdesk.cli_helpers token|warehouse|models", file=sys.stderr)
            return 2
    except Exception as error:
        print(f"cli_helpers {command}: {type(error).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
