"""
Databricks job: build the claimsdesk tables and tool functions in Unity Catalog.

Runs the shared SQL in src/claimsdesk/data/transforms.py on Spark:

  raw parquet in a Unity Catalog volume
    -> bronze_claims                    (raw rows + load metadata)
    -> silver_claims, quarantine_claims (typed valid claims / rejected rows)
    -> gold_claims_by_state_year, gold_claims_by_zone, ref_states, ref_zones
    -> three SQL functions, the only data access the agent is given

All tables are written as Delta tables. The run prints a JSON summary whose
"fingerprint" must equal the one the local DuckDB build prints for the same
file; that is the cross-engine check.

Databricks runs this file with exec(), so __file__ is not defined here. The
script therefore never uses it: the location of the shared SQL arrives as the
--src-path parameter (set in databricks.yml), with fallbacks.

Local test run, no Databricks needed (needs pyspark and Java):
  python jobs/build_claims_tables.py --local \
      --raw-parquet data/raw/synthetic_nfip_claims.parquet
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
from decimal import Decimal


def log(message: str) -> None:
    print(f"[claimsdesk] {message}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build claimsdesk tables on Spark.")
    parser.add_argument("--raw-parquet", required=True, help="raw claims parquet (volume path on Databricks)")
    parser.add_argument("--catalog", default="", help="Unity Catalog catalog; empty for a local session")
    parser.add_argument("--schema", default="claimsdesk")
    parser.add_argument("--src-path", default="", help="folder that contains the claimsdesk package")
    parser.add_argument("--table-format", default=None, help="delta on Databricks, parquet locally")
    parser.add_argument("--skip-functions", action="store_true")
    parser.add_argument("--local", action="store_true", help="start a local Spark session for testing")
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        log(f"ignoring unknown arguments: {unknown}")
    if args.table_format is None:
        args.table_format = "parquet" if args.local else "delta"
    return args


def load_transforms(src_path: str = ""):
    """Load src/claimsdesk/data/transforms.py by file path, without __file__."""
    relative = os.path.join("claimsdesk", "data", "transforms.py")
    candidates = []
    if src_path:
        candidates.append(src_path)
        if not src_path.startswith("/Workspace"):
            candidates.append("/Workspace" + src_path)
    script = sys.argv[0] if sys.argv and sys.argv[0] else ""
    if script and os.path.sep in script:
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(script)), "..", "src"))
    this_file = globals().get("__file__")
    if this_file:
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(this_file)), "..", "src"))
    cwd = os.getcwd()
    for up in ("", "..", os.path.join("..", ".."), os.path.join("..", "..", "..")):
        candidates.append(os.path.join(cwd, up, "src"))
        candidates.append(os.path.join(cwd, up))
    for entry in list(sys.path):
        if entry:
            candidates.append(os.path.join(entry, "src"))
            candidates.append(os.path.join(entry, "..", "src"))
            candidates.append(entry)
    tried = []
    for candidate in candidates:
        path = os.path.normpath(os.path.join(candidate, relative))
        if path in tried:
            continue
        tried.append(path)
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("claimsdesk_transforms", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            log(f"loaded shared SQL from {path} (version {module.TRANSFORMS_VERSION})")
            return module
    raise RuntimeError(
        "Could not find claimsdesk/data/transforms.py. Pass --src-path. "
        f"cwd={cwd!r} argv={sys.argv!r} tried={tried[:12]!r}"
    )


def get_spark(local: bool = False):
    if local:
        from pyspark.sql import SparkSession

        warehouse = tempfile.mkdtemp(prefix="claimsdesk_warehouse_")
        return (
            SparkSession.builder.master("local[2]")
            .appName("claimsdesk-local")
            .config("spark.sql.warehouse.dir", warehouse)
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.driver.memory", "4g")
            .config("spark.sql.session.timeZone", "UTC")
            .getOrCreate()
        )
    injected = globals().get("spark")
    if injected is not None and hasattr(injected, "sql"):
        return injected
    try:
        from databricks.connect import DatabricksSession

        return DatabricksSession.builder.getOrCreate()
    except Exception as error:  # not on Databricks, or connect not available
        log(f"DatabricksSession not used ({type(error).__name__}); using SparkSession")
        from pyspark.sql import SparkSession

        return SparkSession.builder.getOrCreate()


def plain(value):
    """JSON-friendly, exact: decimals become strings."""
    if isinstance(value, Decimal):
        return str(value)
    return value


def row_to_dict(row) -> dict:
    return {key: plain(value) for key, value in row.asDict().items()}


def run(spark, T, raw_parquet: str, catalog: str = "", schema: str = "claimsdesk",
        table_format: str = "delta", create_functions: bool = True) -> dict:
    from pyspark.sql import functions as F

    schema_name = ".".join(part for part in (catalog, schema) if part)

    def fq(name: str) -> str:
        return f"{schema_name}.{name}"

    names = {t: fq(t) for t in T.ALL_TABLES}
    warnings = []

    log(f"spark version {spark.version}; target schema {schema_name}; format {table_format}")
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {schema_name}")

    def write(df, name: str) -> None:
        (df.write.format(table_format).mode("overwrite")
           .option("overwriteSchema", "true").saveAsTable(fq(name)))
        log(f"wrote {fq(name)}")

    # ---- bronze: the raw file as delivered, plus load metadata -------------
    raw = spark.read.parquet(raw_parquet)
    have = {c.lower() for c in raw.columns}
    missing = [c for c in T.RAW_REQUIRED_COLUMNS if c.lower() not in have]
    if missing:
        raise ValueError(f"{raw_parquet} is missing required columns: {missing}")
    bronze = (raw.withColumn("_ingested_at", F.current_timestamp())
                 .withColumn("_source_file", F.lit(raw_parquet)))
    write(bronze, "bronze_claims")

    # ---- silver, quarantine, gold, reference: the shared SQL ---------------
    for name, builder, reads_from in T.BUILD_PLAN:
        write(spark.sql(builder(fq(reads_from))), name)

    # ---- checks ------------------------------------------------------------
    fingerprint = {
        key: plain(spark.sql(sql).collect()[0][0])
        for key, sql in T.fingerprint_queries(names).items()
    }
    by_reason = {
        row[0]: row[1]
        for row in spark.sql(T.quarantine_breakdown_sql(names["quarantine_claims"])).collect()
    }
    if fingerprint["bronze_rows"] != fingerprint["silver_rows"] + fingerprint["quarantine_rows"]:
        raise AssertionError(f"row accounting failed: {fingerprint}")
    if fingerprint["silver_rows"] != fingerprint["silver_distinct_claim_ids"]:
        raise AssertionError("silver_claims has more than one row for some claim_id")
    largest_state_year = row_to_dict(
        spark.sql(T.largest_state_year_sql(names["gold_claims_by_state_year"])).collect()[0])
    largest_zone = row_to_dict(
        spark.sql(T.largest_zone_sql(names["gold_claims_by_zone"])).collect()[0])

    for table, comment in T.TABLE_COMMENTS.items():
        try:
            spark.sql(f"COMMENT ON TABLE {fq(table)} IS '{comment}'")
        except Exception as error:
            warnings.append(f"comment on {table}: {type(error).__name__}: {str(error)[:200]}")

    # ---- the agent's tools as SQL functions --------------------------------
    functions = {}
    function_errors = []
    if create_functions:
        for tool in T.TOOL_NAMES:
            spec = T.get_tool_spec(tool)
            try:
                spark.sql(T.tool_function_ddl(tool, fq(tool), fq(spec["source"])))
                functions[tool] = "created"
                log(f"created function {fq(tool)}")
            except Exception as error:
                functions[tool] = "FAILED"
                function_errors.append(f"{tool}: {type(error).__name__}: {str(error)[:1500]}")
        # Call each function and compare its answer with the gold table.
        try:
            s, y = largest_state_year["state"], largest_state_year["year_of_loss"]
            got = row_to_dict(spark.sql(
                f"SELECT * FROM {fq('total_damage_by_state_year')}('{s.lower()}', {y})").collect()[0])
            if got != largest_state_year:
                function_errors.append(f"total_damage_by_state_year returned {got}, gold has {largest_state_year}")
            z = largest_zone["rated_flood_zone"]
            got = row_to_dict(spark.sql(
                f"SELECT * FROM {fq('claims_by_flood_zone')}(' {z.lower()} ')").collect()[0])
            if got != largest_zone:
                function_errors.append(f"claims_by_flood_zone returned {got}, gold has {largest_zone}")
            rows = spark.sql(
                f"SELECT * FROM {fq('compare_states')}('{s}', '{s}', {y})").collect()
            if len(rows) != 1 or row_to_dict(rows[0]) != largest_state_year:
                function_errors.append("compare_states did not return the expected single row")
            empty = spark.sql(
                f"SELECT * FROM {fq('total_damage_by_state_year')}('ZZ', {y})").collect()
            if empty:
                function_errors.append("total_damage_by_state_year returned rows for state ZZ")
            if not function_errors:
                functions["checked_against_gold"] = True
        except Exception as error:
            function_errors.append(f"function check: {type(error).__name__}: {str(error)[:1500]}")

    summary = {
        "engine": "spark",
        "spark_version": spark.version,
        "transforms_version": T.TRANSFORMS_VERSION,
        "schema": schema_name,
        "table_format": table_format,
        "source_file": raw_parquet,
        "quarantine_by_reason": by_reason,
        "fingerprint": fingerprint,
        "largest_state_year": largest_state_year,
        "largest_zone": largest_zone,
        "functions": functions,
        "function_errors": function_errors,
        "warnings": warnings,
    }

    # ---- run log: one row per run, kept in the schema itself ---------------
    try:
        (spark.range(1).select(
            F.current_timestamp().alias("run_ts"),
            F.lit(T.TRANSFORMS_VERSION).alias("transforms_version"),
            F.lit(raw_parquet).alias("source_file"),
            F.lit(json.dumps(summary, sort_keys=True, default=str)).alias("summary_json"),
        ).write.format(table_format).mode("append").saveAsTable(fq("pipeline_runs")))
    except Exception as error:
        summary["warnings"].append(f"pipeline_runs: {type(error).__name__}: {str(error)[:200]}")

    return summary


def main(argv=None) -> dict:
    args = parse_args(argv)
    log(f"python {sys.version.split()[0]}; cwd {os.getcwd()}")
    T = load_transforms(args.src_path)
    spark = get_spark(local=args.local)
    summary = run(
        spark, T,
        raw_parquet=args.raw_parquet,
        catalog=args.catalog,
        schema=args.schema,
        table_format=args.table_format,
        create_functions=not args.skip_functions,
    )
    print("=== CLAIMSDESK BUILD SUMMARY START ===", flush=True)
    print(json.dumps(summary, indent=2, sort_keys=True, default=str), flush=True)
    print("=== CLAIMSDESK BUILD SUMMARY END ===", flush=True)
    if summary["function_errors"]:
        raise RuntimeError("tables were built, but the tool functions failed: "
                           + " | ".join(summary["function_errors"]))
    fp = summary["fingerprint"]
    log(f"BUILD OK: bronze={fp['bronze_rows']} silver={fp['silver_rows']} "
        f"quarantined={fp['quarantine_rows']} functions={len(T.TOOL_NAMES)}")
    return summary


if __name__ == "__main__":
    main()
