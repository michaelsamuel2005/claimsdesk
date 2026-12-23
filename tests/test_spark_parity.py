"""DuckDB and Spark must produce identical tables from the same file.

Skipped unless pyspark and Java are installed (they are not needed for the
rest of the suite). Runs the real Databricks job script on a local Spark
session, so the code path tested here is the one deployed.
"""
import importlib.util
import shutil
from pathlib import Path

import duckdb
import pytest

pyspark = pytest.importorskip("pyspark")
if shutil.which("java") is None:
    pytest.skip("Java is not installed", allow_module_level=True)

JOB = Path(__file__).resolve().parents[1] / "jobs" / "build_claims_tables.py"


@pytest.fixture(scope="module")
def spark_summary(built):
    spec = importlib.util.spec_from_file_location("build_claims_tables_job", JOB)
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    T = job.load_transforms(str(JOB.parents[1] / "src"))
    spark = job.get_spark(local=True)
    try:
        summary = job.run(spark, T, raw_parquet=str(built["raw"]), schema="claimsdesk_test",
                          table_format="parquet")
        gold = [tuple(r) for r in spark.sql(
            "SELECT state, year_of_loss, claim_count, claims_with_damage, total_damage, "
            "CAST(total_paid AS STRING), avg_damage FROM claimsdesk_test.gold_claims_by_state_year "
            "ORDER BY state, year_of_loss").collect()]
    finally:
        spark.stop()
    return summary, gold


def test_fingerprints_are_identical(built, spark_summary):
    summary, _ = spark_summary
    assert summary["fingerprint"] == built["summary"]["fingerprint"]
    assert summary["quarantine_by_reason"] == built["summary"]["quarantine_by_reason"]


def test_gold_tables_are_identical_row_by_row(built, spark_summary):
    _, spark_gold = spark_summary
    con = duckdb.connect(str(built["db"]), read_only=True)
    duck_gold = con.execute(
        "SELECT state, year_of_loss, claim_count, claims_with_damage, total_damage, "
        "CAST(total_paid AS VARCHAR), avg_damage FROM gold_claims_by_state_year "
        "ORDER BY state, year_of_loss").fetchall()
    con.close()
    assert len(duck_gold) == len(spark_gold)
    for d, s in zip(duck_gold, spark_gold):
        assert d[:6] == s[:6]
        assert d[6] == pytest.approx(s[6], rel=1e-12)


def test_sql_functions_were_created_and_agree_with_gold(spark_summary):
    summary, _ = spark_summary
    assert summary["function_errors"] == []
    assert summary["functions"]["checked_against_gold"] is True
