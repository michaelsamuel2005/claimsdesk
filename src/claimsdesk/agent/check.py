"""
One-question check of a model endpoint before a full evaluation run.

  python -m claimsdesk.agent.check --base-url <endpoint> --model <deployment>

Asks one real question, and reports whether the model called a tool and
returned a grounded answer. Exit status 0 means the endpoint is usable.
The key is read from CLAIMSDESK_API_KEY and is never printed.
"""
from __future__ import annotations

import argparse
import sys

from ..tools import sql_tools
from .llm_client import LLMError
from .loop import make_client, run_model


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check a model endpoint with one question.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--db", default=None)
    parser.add_argument("--question", default=None)
    args = parser.parse_args(argv)

    toolbox = sql_tools.DuckDBToolBox(args.db or sql_tools.DB)
    try:
        states = sorted(toolbox.valid_states())
        state = "TX" if "TX" in states else states[0]
        question = args.question or f"What was the total claims damage in {state} in 2017?"
        client = make_client(args.model, args.base_url)
        run = run_model(question, client, toolbox)
    except LLMError as error:
        print(f"CHECK FAILED for {args.model}: {error}")
        return 1
    except Exception as error:   # report, never crash with a traceback that could confuse
        print(f"CHECK FAILED for {args.model}: {type(error).__name__}: {error}")
        return 1
    tools = [e["tool"] for e in run.tool_events]
    print(f"model={args.model} host={client.host} status={run.status} tools={tools} "
          f"model_calls={run.model_calls} seconds={run.latency_s:.1f}")
    print(f"answer: {run.answer_text}")
    if run.status == "answered" and tools:
        print("CHECK OK")
        return 0
    print(f"CHECK FAILED for {args.model}: no grounded answer (reason: {run.reason_if_not_answered}, flags: {run.flags})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
