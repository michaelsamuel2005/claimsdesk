"""
Local bronze -> silver -> gold build on DuckDB, for development and CI.

All of the transformation SQL lives in transforms.py and is shared with the
Databricks job (jobs/build_claims_tables.py), which runs the same statements
on Spark and writes Delta tables in Unity Catalog. This file only loads the
raw file, runs the shared statements in order and checks the row accounting.

Input, first one found:
  1. --raw-parquet PATH, or the CLAIMSDESK_RAW_PARQUET environment variable
  2. data/raw/nfip_claims_v3.parquet       the real FEMA file (not in git)
  3. data/raw/synthetic_nfip_claims.parquet  the small fixture written by
     make_synthetic_claims.py, with FEMA's column names and planted defects
"""
from __future__ import annotations

import argparse
import json
import os
from decimal import Decimal
from pathlib import Path

import duckdb

from . import transforms as T

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("CLAIMSDESK_DATA_DIR", str(ROOT / "data")))
REAL_PARQUET = DATA_DIR / "raw" / "nfip_claims_v3.parquet"
SYNTHETIC_PARQUET = DATA_DIR / "raw" / "synthetic_nfip_claims.parquet"
DB = Path(os.environ.get("CLAIMSDESK_DB", str(DATA_DIR / "claimsdesk.duckdb")))
SUMMARY_JSON = DATA_DIR / "build_summary.json"


def resolve_source(raw_parquet=None):
    """Return (path, kind) for the raw file to load."""
    explicit = raw_parquet or os.environ.get("CLAIMSDESK_RAW_PARQUET")
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(f"raw file not found: {path}")
        kind = "synthetic" if "synthetic" in path.name else "real"
        return path, kind
    if REAL_PARQUET.exists():
        return REAL_PARQUET, "real"
    if SYNTHETIC_PARQUET.exists():
        return SYNTHETIC_PARQUET, "synthetic"
    raise FileNotFoundError(
        f"No raw file found. Put the FEMA file at {REAL_PARQUET}, or run "
        "`python -m claimsdesk.data.make_synthetic_claims` to write the test fixture."
    )


def _plain(value):
    """Make a fingerprint value JSON-friendly without losing exactness."""
    if isinstance(value, Decimal):
        return str(value)
    return value


def fingerprint(con, names=None) -> dict:
    names = names or {t: t for t in T.ALL_TABLES}
    return {k: _plain(con.execute(sql).fetchone()[0]) for k, sql in T.fingerprint_queries(names).items()}


def build(raw_parquet=None, db_path=None, quiet=False) -> dict:
    source, kind = resolve_source(raw_parquet)
    db = Path(db_path) if db_path else DB
    db.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db))
    try:
        columns = {
            row[0].lower()
            for row in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(source)]).fetchall()
        }
        missing = [c for c in T.RAW_REQUIRED_COLUMNS if c.lower() not in columns]
        if missing:
            raise ValueError(f"{source} is missing required columns: {missing}")

        con.execute(
            "CREATE OR REPLACE TABLE bronze_claims AS "
            "SELECT *, CURRENT_TIMESTAMP AS _ingested_at, CAST(? AS VARCHAR) AS _source_file "
            "FROM read_parquet(?)",
            [str(source), str(source)],
        )
        for name, builder, reads_from in T.BUILD_PLAN:
            con.execute(f"CREATE OR REPLACE TABLE {name} AS {builder(reads_from)}")

        fp = fingerprint(con)
        by_reason = {
            reason: n
            for reason, n in con.execute(T.quarantine_breakdown_sql("quarantine_claims")).fetchall()
        }
    finally:
        con.close()

    if fp["bronze_rows"] != fp["silver_rows"] + fp["quarantine_rows"]:
        raise AssertionError(
            "row accounting failed: bronze "
            f"{fp['bronze_rows']} != silver {fp['silver_rows']} + quarantine {fp['quarantine_rows']}"
        )
    if fp["silver_rows"] != fp["silver_distinct_claim_ids"]:
        raise AssertionError("silver_claims has more than one row for some claim_id")

    summary = {
        "engine": "duckdb",
        "duckdb_version": duckdb.__version__,
        "transforms_version": T.TRANSFORMS_VERSION,
        "source": kind,
        "source_file": str(source),
        "quarantine_by_reason": by_reason,
        "fingerprint": fp,
    }
    if db_path is None:
        SUMMARY_JSON.write_text(json.dumps(summary, indent=2, sort_keys=True))
    if not quiet:
        print(
            f"source={kind} bronze={fp['bronze_rows']} silver={fp['silver_rows']} "
            f"quarantined={fp['quarantine_rows']} by_reason={json.dumps(by_reason, sort_keys=True)}"
        )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--raw-parquet", default=None, help="raw claims parquet to load")
    parser.add_argument("--db", default=None, help="DuckDB file to write (default data/claimsdesk.duckdb)")
    args = parser.parse_args(argv)
    build(raw_parquet=args.raw_parquet, db_path=args.db)


if __name__ == "__main__":
    main()
