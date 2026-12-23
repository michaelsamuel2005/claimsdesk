#!/bin/bash
# Runs the agent with a model deployed in Microsoft Foundry and scores it on
# the evaluation set.
#
#   bash scripts/run_on_foundry.sh
#
# It asks for three things: the endpoint address, the deployment name, and
# the API key. The key is typed at a hidden prompt, held in memory for this
# run only, and never printed, logged or written to a file.
RUN_LABEL=foundry
. "$(dirname "$0")/_common.sh"

setup_python
build_data

step "Microsoft Foundry deployment"
ENDPOINT="${FOUNDRY_ENDPOINT:-}"
DEPLOYMENT="${FOUNDRY_DEPLOYMENT:-}"
if [ -z "$ENDPOINT" ]; then
  read -r -p "Endpoint (like https://NAME.openai.azure.com/ or https://NAME.services.ai.azure.com/): " ENDPOINT
fi
if [ -z "$DEPLOYMENT" ]; then
  read -r -p "Deployment name (the name you gave the model, like gpt-4.1-mini): " DEPLOYMENT
fi
if [ -z "${CLAIMSDESK_API_KEY:-}" ]; then
  read -r -s -p "API key (hidden as you paste; press Enter after): " CLAIMSDESK_API_KEY
  echo
fi
[ -n "$ENDPOINT" ] && [ -n "$DEPLOYMENT" ] && [ -n "$CLAIMSDESK_API_KEY" ] || fail "endpoint, deployment name and key are all needed."
export CLAIMSDESK_API_KEY
trap 'unset CLAIMSDESK_API_KEY' EXIT
DEPLOYMENT="$(printf '%s' "$DEPLOYMENT" | tr -d '[:space:]')"
echo "deployment: $DEPLOYMENT"

step "One-question check"
"$PY" -m claimsdesk.agent.check --base-url "$ENDPOINT" --model "$DEPLOYMENT" || \
  fail "the deployment did not answer. Check the endpoint, the deployment name and the key, then run this script again."

step "Evaluation with the real model (about 10 to 20 minutes)"
# Prompt version 2026-12-22.1 on evaluation set version 3 (version 2 plus 32 held-out injection cases).
# A NEW results folder is used, so the earlier run of 20 Dec (results/foundry_$DEPLOYMENT) is kept as it was.
run_model_eval "foundry_${DEPLOYMENT}_v3" "$ENDPOINT" "$DEPLOYMENT" "model deployed in Microsoft Foundry" --tools duckdb --eval-set data/eval_set_v3.jsonl || \
  fail "the run stopped early. Run this script again and it continues from where it stopped."

echo; echo "FINISHED. Results are in results/foundry_${DEPLOYMENT}_v3/"
