import duckdb
import pytest

from claimsdesk.data import transforms as T
from claimsdesk.data.make_synthetic_claims import PLANTED
from claimsdesk.tools.sql_tools import ToolError, claims_by_flood_zone, compare_states, total_damage_by_state_year


def test_every_planted_bad_row_is_quarantined_with_the_right_reason(built):
    assert built["summary"]["quarantine_by_reason"] == PLANTED


def test_no_row_is_lost_or_double_counted(built):
    fp = built["summary"]["fingerprint"]
    assert fp["bronze_rows"] == built["facts"]["total_rows"]
    assert fp["silver_rows"] == built["facts"]["clean_rows"]
    assert fp["bronze_rows"] == fp["silver_rows"] + fp["quarantine_rows"]
    assert fp["silver_rows"] == fp["silver_distinct_claim_ids"]
    assert fp["gold_state_year_claims"] == fp["silver_rows"]


def test_newest_record_of_a_duplicated_claim_is_the_one_kept(built):
    con = duckdb.connect(str(built["db"]), read_only=True)
    for claim_id, amounts in built["facts"]["superseded"].items():
        kept = con.execute(
            "SELECT building_damage_amount FROM silver_claims WHERE claim_id = ?", [claim_id]).fetchall()
        assert kept == [(amounts["kept"],)]
        dropped = con.execute(
            "SELECT buildingDamageAmount, quarantine_reason FROM quarantine_claims WHERE id = ?",
            [claim_id]).fetchall()
        assert dropped == [(amounts["dropped"], "duplicate_claim_id")]
    con.close()


def test_missing_amounts_stay_null_and_are_left_out_of_averages(built):
    con = duckdb.connect(str(built["db"]), read_only=True)
    nulls, = con.execute("SELECT COUNT(*) FROM silver_claims WHERE building_damage_amount IS NULL").fetchone()
    assert nulls > 0
    zone, expected = con.execute(
        "SELECT rated_flood_zone, AVG(building_damage_amount) FROM silver_claims "
        "WHERE rated_flood_zone = 'AE' GROUP BY 1").fetchone()
    con.close()
    assert claims_by_flood_zone(zone)["avg_building_damage"] == pytest.approx(expected, rel=1e-12)


def test_gold_matches_an_independent_recalculation(built):
    con = duckdb.connect(str(built["db"]), read_only=True)
    count, damage, paid = con.execute(
        "SELECT COUNT(*), SUM(COALESCE(building_damage_amount,0)+COALESCE(contents_damage_amount,0)), "
        "SUM(COALESCE(amount_paid_building,0)+COALESCE(amount_paid_contents,0)+COALESCE(amount_paid_icc,0)) "
        "FROM silver_claims WHERE state = 'TX' AND year_of_loss = 2017").fetchone()
    con.close()
    got = total_damage_by_state_year("tx", 2017)
    assert (got["claim_count"], got["total_damage"]) == (count, damage)
    assert got["total_paid"] == pytest.approx(float(paid), abs=0.005)


def test_tools_reject_bad_input():
    with pytest.raises(ToolError):
        total_damage_by_state_year("ZZ", 2020)
    with pytest.raises(ToolError):
        total_damage_by_state_year("TX", 1900)
    with pytest.raises(ToolError):
        total_damage_by_state_year("TX", 2030)       # a forecast year: the data stops before it
    with pytest.raises(ToolError):
        total_damage_by_state_year("TX'; DROP TABLE silver_claims; --", 2017)
    with pytest.raises(ToolError):
        claims_by_flood_zone("NOPE")


def test_compare_states_is_the_difference_of_two_single_lookups():
    both = compare_states("TX", "FL", 2015)
    assert both["a"] == total_damage_by_state_year("TX", 2015)
    assert both["b"] == total_damage_by_state_year("FL", 2015)
    assert both["difference"] == both["a"]["total_damage"] - both["b"]["total_damage"]


def test_function_ddl_is_generated_for_every_tool():
    for name in T.TOOL_NAMES:
        ddl = T.tool_function_ddl(name, f"workspace.claimsdesk.{name}", "workspace.claimsdesk.gold")
        assert ddl.startswith(f"CREATE OR REPLACE FUNCTION workspace.claimsdesk.{name}(")
        assert "RETURNS TABLE" in ddl and "$" not in ddl
