#!/bin/bash
# Runs the agent with a model served by Databricks, using the Unity Catalog
# SQL functions as its tools, and scores it on the evaluation set.
#
#   bash scripts/run_on_databricks.sh
#
# Needs the Databricks CLI, already signed in (databricks auth login).
# A short-lived token is taken from the CLI for this run only. It is kept in
# memory, never printed and never written to a file.
# Optional: MODEL=<endpoint name> to choose the model yourself.
RUN_LABEL=databricks
. "$(dirname "$0")/_common.sh"

PROFILE="${DATABRICKS_PROFILE:-DEFAULT}"
HOST="${DATABRICKS_HOST:-}"
[ -n "$HOST" ] || fail "set DATABRICKS_HOST and DATABRICKS_PROFILE in scripts/local.env (see scripts/local.env.example)."
HOST="${HOST%/}"
command -v databricks >/dev/null || fail "the Databricks CLI was not found."

setup_python
build_data

step "Databricks sign-in"
TOKEN_JSON="$(databricks auth token --profile "$PROFILE" 2>/dev/null)" || \
  fail "could not get a token. Run:  databricks auth login --host $HOST --profile $PROFILE   then run this script again."
CLAIMSDESK_API_KEY="$(printf '%s' "$TOKEN_JSON" | "$PY" -m claimsdesk.cli_helpers token)" || \
  fail "the CLI did not return a token."
export CLAIMSDESK_API_KEY
export CLAIMSDESK_DATABRICKS_TOKEN="$CLAIMSDESK_API_KEY"
unset TOKEN_JSON
trap 'unset CLAIMSDESK_API_KEY CLAIMSDESK_DATABRICKS_TOKEN' EXIT
echo "signed in (token held in memory only)"

step "Unity Catalog tools: do they match the local build?"
TOOLS_ARGS="--tools duckdb"
WAREHOUSE="${DATABRICKS_WAREHOUSE_ID:-}"
if [ -z "$WAREHOUSE" ]; then
  WAREHOUSE="$(databricks warehouses list --profile "$PROFILE" -o json 2>/dev/null | "$PY" -m claimsdesk.cli_helpers warehouse || true)"
fi
if [ -n "$WAREHOUSE" ]; then
  echo "SQL warehouse: $WAREHOUSE (it may take a minute to start)"
  if "$PY" -m claimsdesk.tools.check_databricks --host "$HOST" --warehouse-id "$WAREHOUSE"; then
    TOOLS_ARGS="--tools databricks --databricks-host $HOST --warehouse-id $WAREHOUSE"
  else
    echo "NOTE: the Unity Catalog tools did not pass the check, so this run uses the local tools instead."
  fi
else
  echo "NOTE: no SQL warehouse was found, so this run uses the local tools."
fi

step "Choosing a model served by Databricks"
BASE_URL="$HOST/serving-endpoints"
if [ -n "${MODEL:-}" ]; then
  CANDIDATES="$MODEL"
else
  databricks serving-endpoints list --profile "$PROFILE" -o json > results/logs/serving_endpoints_raw.json 2>/dev/null || \
    fail "could not list the serving endpoints."
  CANDIDATES="$("$PY" -m claimsdesk.cli_helpers models results/logs/serving_endpoints_raw.json results/logs/serving_endpoints.json)" || \
    fail "could not read the list of serving endpoints."
  rm -f results/logs/serving_endpoints_raw.json
fi
[ -n "$CANDIDATES" ] || fail "this workspace lists no chat model endpoints. The names found are in results/logs/serving_endpoints.json"
CHOSEN=""
for name in $CANDIDATES; do
  echo "trying $name"
  if "$PY" -m claimsdesk.agent.check --base-url "$BASE_URL" --model "$name"; then CHOSEN="$name"; break; fi
done
[ -n "$CHOSEN" ] || fail "none of these models answered with a tool call: $(echo $CANDIDATES)"
echo "using model: $CHOSEN"

step "Evaluation with the real model (about 10 to 20 minutes)"
# shellcheck disable=SC2086
run_model_eval "databricks_${CHOSEN}_v3" "$BASE_URL" "$CHOSEN" "model served by Databricks" --eval-set data/eval_set_v3.jsonl $TOOLS_ARGS || \
  fail "the run stopped early. Run this script again and it continues from where it stopped."

echo; echo "FINISHED. Results are in results/databricks_${CHOSEN}_v3/"
