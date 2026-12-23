# data/

Nothing in this folder is committed or uploaded to Databricks.

- `raw/nfip_claims_v3.parquet` - the real FEMA NFIP Redacted Claims v3 file, if you want to run the local build on real data.
- `raw/synthetic_nfip_claims.parquet` - made-up test fixture written by `python -m claimsdesk.data.make_synthetic_claims`.
- `claimsdesk.duckdb`, `build_summary.json`, `eval_*.jsonl` - outputs of the local build and evaluation.
