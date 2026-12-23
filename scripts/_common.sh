# Shared setup for the run scripts. Sourced by them, not run on its own.
# Nothing here prints a key or a token, and tracing (set -x) must stay off.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$(pwd)"
mkdir -p results/logs data/raw
LOG="results/logs/$(date +%Y%m%d_%H%M%S)_${RUN_LABEL:-run}.log"
exec > >(tee -a "$LOG") 2>&1
echo "== claimsdesk $RUN_LABEL  $(date)  log: $LOG"

[ -f scripts/local.env ] && . scripts/local.env

step() { echo; echo "---- $*"; }
fail() { echo; echo "STOPPED: $*"; echo "The full log is in $LOG"; exit 1; }

setup_python() {
  step "Python environment"
  command -v python3 >/dev/null || fail "python3 was not found."
  python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' || fail "Python 3.9 or newer is needed."
  if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv || fail "could not create the .venv folder."
  fi
  PY="$ROOT/.venv/bin/python"
  "$PY" -m pip install --quiet --disable-pip-version-check -r requirements.txt || fail "pip could not install the requirements."
  export PYTHONPATH="$ROOT/src"
  "$PY" -c 'import duckdb, pydantic, sys; print("python", sys.version.split()[0], "| duckdb", duckdb.__version__, "| pydantic", pydantic.VERSION)'
}

build_data() {
  step "Local build on the real FEMA file"
  if [ ! -f data/raw/nfip_claims_v3.parquet ]; then
    if [ -f "$HOME/Downloads/NfipClaimsV3.parquet" ]; then
      cp "$HOME/Downloads/NfipClaimsV3.parquet" data/raw/nfip_claims_v3.parquet
      echo "copied the FEMA file from Downloads"
    else
      fail "put the FEMA file at data/raw/nfip_claims_v3.parquet (it was not in Downloads)."
    fi
  fi
  "$PY" -m claimsdesk.data.build_tables || fail "the local build failed."
  "$PY" -m claimsdesk.eval.make_eval_set || fail "could not write the evaluation set."
  "$PY" -m claimsdesk.eval.make_eval_extension || fail "could not write the extended evaluation set (version 3)."
  step "Scripted baseline (not a language model)"
  "$PY" -m claimsdesk.eval.run_eval --backend stub --name stub_baseline --fresh || fail "the baseline run failed."
}

# run_model_eval NAME BASE_URL MODEL PLATFORM [extra run_eval arguments...]
run_model_eval() {
  local name="$1" base_url="$2" model="$3" platform="$4"; shift 4
  local dir="results/$name" fresh="--fresh"
  if [ -f "$dir/cases.jsonl" ] && [ ! -f "$dir/summary.json" ]; then
    fresh=""; echo "an unfinished run was found: continuing it"
  fi
  "$PY" -m claimsdesk.eval.run_eval --backend openai --base-url "$base_url" --model "$model" \
      --name "$name" --platform "$platform" $fresh "$@"
}
