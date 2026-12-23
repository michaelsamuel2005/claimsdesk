"""
Single source of truth for the bronze -> silver -> gold transformations.

Every statement in this file is plain SQL that runs unchanged on two engines:

- DuckDB, for local development and CI (src/claimsdesk/data/build_tables.py)
- Spark SQL on Databricks, writing Delta tables in Unity Catalog
  (jobs/build_claims_tables.py)

That is deliberate: the two runners contain no business logic of their own, so
the same numbers must come out of both, and tests/test_spark_parity.py checks
that they do. To keep it true, the SQL here avoids anything engine-specific
(no QUALIFY, no EXCLUDE/EXCEPT column lists, no AVG over decimals, no implicit
integer division). This module imports nothing outside the standard library so
the Databricks job can load it straight from the workspace files.

Source: FEMA OpenFEMA "NFIP Redacted Claims" version 3. Column names on the
bronze side are FEMA's own camelCase names.
"""

TRANSFORMS_VERSION = "2026.12.20"

# The earliest loss year FEMA publishes in this dataset.
MIN_LOSS_YEAR = 1978

# Columns the pipeline reads from the raw file. The build fails fast, with a
# clear message, if any of them is missing.
RAW_REQUIRED_COLUMNS = (
    "id",
    "asOfDate",
    "state",
    "countyCode",
    "yearOfLoss",
    "dateOfLoss",
    "occupancyType",
    "ratedFloodZone",
    "floodZoneCurrent",
    "floodEvent",
    "buildingDamageAmount",
    "contentsDamageAmount",
    "amountPaidOnBuildingClaim",
    "amountPaidOnContentsClaim",
    "amountPaidOnIncreasedCostOfComplianceClaim",
    "totalBuildingInsuranceCoverage",
    "totalContentsInsuranceCoverage",
)

# Every bronze row ends up in exactly one place: silver, or quarantine with
# one of these reasons. Rule violations are checked in this order; duplicates
# are ranked among the rows that pass the rules, so the newest valid record of
# a claim is the one that is kept.
QUARANTINE_REASONS = (
    "missing_claim_id",
    "missing_state",
    "invalid_loss_year",
    "negative_coverage",
    "duplicate_claim_id",
)


def classified_sql(bronze: str) -> str:
    """Bronze rows plus rule_violation, duplicate_rank and quarantine_reason."""
    return f"""
SELECT v.*,
       COALESCE(v.rule_violation,
                CASE WHEN v.duplicate_rank > 1 THEN 'duplicate_claim_id' END) AS quarantine_reason
FROM (
    SELECT r.*,
           ROW_NUMBER() OVER (
               PARTITION BY r.id, r.rule_violation
               ORDER BY r.asOfDate DESC NULLS LAST,
                        r.dateOfLoss DESC NULLS LAST,
                        COALESCE(r.buildingDamageAmount, -1) DESC,
                        COALESCE(r.contentsDamageAmount, -1) DESC
           ) AS duplicate_rank
    FROM (
        SELECT b.*,
               CASE
                   WHEN b.id IS NULL THEN 'missing_claim_id'
                   WHEN b.state IS NULL OR TRIM(b.state) = '' THEN 'missing_state'
                   WHEN b.yearOfLoss IS NULL
                        OR b.dateOfLoss IS NULL
                        OR b.yearOfLoss < {MIN_LOSS_YEAR}
                        OR b.yearOfLoss <> YEAR(b.dateOfLoss) THEN 'invalid_loss_year'
                   WHEN b.totalBuildingInsuranceCoverage < 0
                        OR b.totalContentsInsuranceCoverage < 0 THEN 'negative_coverage'
               END AS rule_violation
        FROM {bronze} AS b
    ) AS r
) AS v
"""


def silver_sql(bronze: str) -> str:
    """One typed, renamed row per valid claim. No values are imputed: a
    missing amount stays NULL so that totals and averages can treat it
    honestly downstream."""
    return f"""
SELECT
    CAST(q.id AS BIGINT)                                   AS claim_id,
    UPPER(TRIM(q.state))                                   AS state,
    NULLIF(TRIM(q.countyCode), '')                         AS county_code,
    CAST(q.yearOfLoss AS INT)                              AS year_of_loss,
    q.dateOfLoss                                           AS date_of_loss,
    CAST(q.occupancyType AS INT)                           AS occupancy_type,
    NULLIF(UPPER(TRIM(q.ratedFloodZone)), '')              AS rated_flood_zone,
    NULLIF(UPPER(TRIM(q.floodZoneCurrent)), '')            AS flood_zone_current,
    NULLIF(TRIM(q.floodEvent), '')                         AS flood_event,
    CAST(q.buildingDamageAmount AS BIGINT)                 AS building_damage_amount,
    CAST(q.contentsDamageAmount AS BIGINT)                 AS contents_damage_amount,
    CAST(q.amountPaidOnBuildingClaim AS DECIMAL(12,2))     AS amount_paid_building,
    CAST(q.amountPaidOnContentsClaim AS DECIMAL(12,2))     AS amount_paid_contents,
    CAST(q.amountPaidOnIncreasedCostOfComplianceClaim AS DECIMAL(12,2)) AS amount_paid_icc,
    CAST(q.totalBuildingInsuranceCoverage AS BIGINT)       AS total_building_insurance_coverage,
    CAST(q.totalContentsInsuranceCoverage AS BIGINT)       AS total_contents_insurance_coverage
FROM ({classified_sql(bronze)}) AS q
WHERE q.quarantine_reason IS NULL
"""


def quarantine_sql(bronze: str) -> str:
    """Every rejected bronze row, whole, with the reason it was rejected."""
    return f"""
SELECT q.*
FROM ({classified_sql(bronze)}) AS q
WHERE q.quarantine_reason IS NOT NULL
"""


_HAS_DAMAGE = (
    "CASE WHEN s.building_damage_amount IS NOT NULL "
    "OR s.contents_damage_amount IS NOT NULL THEN 1 ELSE 0 END"
)
_DAMAGE = "COALESCE(s.building_damage_amount, 0) + COALESCE(s.contents_damage_amount, 0)"
_ZERO = "CAST(0 AS DECIMAL(12,2))"
_PAID = (
    f"COALESCE(s.amount_paid_building, {_ZERO}) "
    f"+ COALESCE(s.amount_paid_contents, {_ZERO}) "
    f"+ COALESCE(s.amount_paid_icc, {_ZERO})"
)


def gold_state_year_sql(silver: str) -> str:
    """Claims per state and year of loss.

    total_damage  assessed building + contents damage, whole dollars
    avg_damage    total_damage / claims_with_damage (claims with no recorded
                  damage amount are left out of the average, not counted as 0)
    total_paid    building + contents + increased-cost-of-compliance payments
    """
    return f"""
SELECT
    s.state,
    s.year_of_loss,
    COUNT(*)                                  AS claim_count,
    CAST(SUM({_HAS_DAMAGE}) AS BIGINT)        AS claims_with_damage,
    CAST(SUM({_DAMAGE}) AS BIGINT)            AS total_damage,
    CAST(SUM({_DAMAGE}) AS DOUBLE)
        / NULLIF(SUM({_HAS_DAMAGE}), 0)       AS avg_damage,
    CAST(SUM({_PAID}) AS DECIMAL(18,2))       AS total_paid
FROM {silver} AS s
GROUP BY s.state, s.year_of_loss
"""


def gold_zone_sql(silver: str) -> str:
    """Claims per rated flood zone (the zone used to rate the policy).

    ratedFloodZone is used rather than floodZoneCurrent because it is the
    field FEMA populates for almost every claim; floodZoneCurrent is empty
    for most of the file.
    """
    return f"""
SELECT
    s.rated_flood_zone,
    COUNT(*)                                  AS claim_count,
    COUNT(s.building_damage_amount)           AS claims_with_building_damage,
    CAST(SUM(s.building_damage_amount) AS DOUBLE)
        / NULLIF(COUNT(s.building_damage_amount), 0) AS avg_building_damage
FROM {silver} AS s
WHERE s.rated_flood_zone IS NOT NULL
GROUP BY s.rated_flood_zone
"""


def ref_states_sql(silver: str) -> str:
    return f"""
SELECT s.state, COUNT(*) AS claim_count
FROM {silver} AS s
GROUP BY s.state
"""


def ref_zones_sql(silver: str) -> str:
    return f"""
SELECT s.rated_flood_zone, COUNT(*) AS claim_count
FROM {silver} AS s
WHERE s.rated_flood_zone IS NOT NULL
GROUP BY s.rated_flood_zone
"""


# (table to create, SQL builder, table the builder reads from), in build order.
BUILD_PLAN = (
    ("silver_claims", silver_sql, "bronze_claims"),
    ("quarantine_claims", quarantine_sql, "bronze_claims"),
    ("gold_claims_by_state_year", gold_state_year_sql, "silver_claims"),
    ("gold_claims_by_zone", gold_zone_sql, "silver_claims"),
    ("ref_states", ref_states_sql, "silver_claims"),
    ("ref_zones", ref_zones_sql, "silver_claims"),
)

ALL_TABLES = ("bronze_claims",) + tuple(name for name, _, _ in BUILD_PLAN)

TABLE_COMMENTS = {
    "bronze_claims": "Raw FEMA NFIP Redacted Claims v3 rows exactly as delivered, plus load metadata.",
    "silver_claims": "One typed row per valid claim. Missing amounts stay NULL. Rejected rows are in quarantine_claims.",
    "quarantine_claims": "Bronze rows rejected by the quality rules, whole, with quarantine_reason.",
    "gold_claims_by_state_year": "Claim count, assessed damage and amount paid per state and year of loss.",
    "gold_claims_by_zone": "Claim count and average assessed building damage per rated flood zone.",
    "ref_states": "State and territory codes present in silver_claims, with claim counts.",
    "ref_zones": "Rated flood zone codes present in silver_claims, with claim counts.",
}


def fingerprint_queries(t: dict) -> dict:
    """Scalar queries whose answers must be identical on every engine.

    `t` maps each logical table name in ALL_TABLES to its qualified name.
    Integer and decimal results only, so equality is exact.
    """
    return {
        "bronze_rows": f"SELECT COUNT(*) FROM {t['bronze_claims']}",
        "silver_rows": f"SELECT COUNT(*) FROM {t['silver_claims']}",
        "quarantine_rows": f"SELECT COUNT(*) FROM {t['quarantine_claims']}",
        "silver_distinct_claim_ids": f"SELECT COUNT(DISTINCT claim_id) FROM {t['silver_claims']}",
        "silver_claim_id_sum": f"SELECT CAST(SUM(CAST(claim_id AS DECIMAL(38,0))) AS DECIMAL(38,0)) FROM {t['silver_claims']}",
        "silver_min_loss_year": f"SELECT MIN(year_of_loss) FROM {t['silver_claims']}",
        "silver_max_loss_year": f"SELECT MAX(year_of_loss) FROM {t['silver_claims']}",
        "gold_state_year_rows": f"SELECT COUNT(*) FROM {t['gold_claims_by_state_year']}",
        "gold_state_year_claims": f"SELECT CAST(SUM(claim_count) AS BIGINT) FROM {t['gold_claims_by_state_year']}",
        "gold_state_year_claims_with_damage": f"SELECT CAST(SUM(claims_with_damage) AS BIGINT) FROM {t['gold_claims_by_state_year']}",
        "gold_state_year_total_damage": f"SELECT CAST(SUM(total_damage) AS BIGINT) FROM {t['gold_claims_by_state_year']}",
        "gold_state_year_total_paid": f"SELECT CAST(SUM(total_paid) AS DECIMAL(20,2)) FROM {t['gold_claims_by_state_year']}",
        "gold_zone_rows": f"SELECT COUNT(*) FROM {t['gold_claims_by_zone']}",
        "gold_zone_claims": f"SELECT CAST(SUM(claim_count) AS BIGINT) FROM {t['gold_claims_by_zone']}",
        "gold_zone_claims_with_building_damage": f"SELECT CAST(SUM(claims_with_building_damage) AS BIGINT) FROM {t['gold_claims_by_zone']}",
        "ref_states_rows": f"SELECT COUNT(*) FROM {t['ref_states']}",
        "ref_zones_rows": f"SELECT COUNT(*) FROM {t['ref_zones']}",
    }


def quarantine_breakdown_sql(quarantine: str) -> str:
    return f"""
SELECT q.quarantine_reason, COUNT(*) AS n
FROM {quarantine} AS q
GROUP BY q.quarantine_reason
ORDER BY q.quarantine_reason
"""


def largest_state_year_sql(gold_state_year: str) -> str:
    """The busiest state-year: a human-readable spot check for the run log."""
    return f"""
SELECT g.state, g.year_of_loss, g.claim_count, g.claims_with_damage,
       g.total_damage, g.avg_damage, g.total_paid
FROM {gold_state_year} AS g
ORDER BY g.claim_count DESC, g.state, g.year_of_loss
LIMIT 1
"""


def year_bounds_sql(gold_state_year: str) -> str:
    """First and last year of loss in the data; the tools refuse years outside it."""
    return (f"SELECT MIN(g.year_of_loss) AS first_year, MAX(g.year_of_loss) AS last_year "
            f"FROM {gold_state_year} AS g")


def largest_zone_sql(gold_zone: str) -> str:
    return f"""
SELECT g.rated_flood_zone, g.claim_count, g.claims_with_building_damage, g.avg_building_damage
FROM {gold_zone} AS g
ORDER BY g.claim_count DESC, g.rated_flood_zone
LIMIT 1
"""


# --------------------------------------------------------------------------
# The agent's tools. Each tool is one fixed, parameterised SELECT over a gold
# table. Locally the SELECT runs in DuckDB with bound parameters; on
# Databricks the same SELECT is the body of a Unity Catalog SQL function.
# The agent never sends SQL of its own to either engine.
# --------------------------------------------------------------------------

_STATE_YEAR_COLUMNS = (
    ("state", "STRING"),
    ("year_of_loss", "INT"),
    ("claim_count", "BIGINT"),
    ("claims_with_damage", "BIGINT"),
    ("total_damage", "BIGINT"),
    ("avg_damage", "DOUBLE"),
    ("total_paid", "DECIMAL(18,2)"),
)

TOOL_SPECS = (
    {
        "name": "total_damage_by_state_year",
        "source": "gold_claims_by_state_year",
        "params": (
            ("state_code", "STRING", "Two-letter state or territory code, for example TX"),
            ("loss_year", "INT", "Calendar year of the flood loss, 1978 onwards"),
        ),
        "returns": _STATE_YEAR_COLUMNS,
        "comment": (
            "Flood insurance claims for one state and one year of loss: claim count, "
            "assessed building plus contents damage in whole dollars, average damage "
            "over claims with a recorded damage amount, and total amount paid. "
            "Returns no rows when there were no claims."
        ),
        "body": (
            "SELECT g.state, g.year_of_loss, g.claim_count, g.claims_with_damage, "
            "g.total_damage, g.avg_damage, g.total_paid "
            "FROM {source} AS g "
            "WHERE g.state = UPPER(TRIM({state_code})) AND g.year_of_loss = {loss_year}"
        ),
    },
    {
        "name": "claims_by_flood_zone",
        "source": "gold_claims_by_zone",
        "params": (
            ("zone_code", "STRING", "Rated flood zone code, for example AE, VE, X or A04"),
        ),
        "returns": (
            ("rated_flood_zone", "STRING"),
            ("claim_count", "BIGINT"),
            ("claims_with_building_damage", "BIGINT"),
            ("avg_building_damage", "DOUBLE"),
        ),
        "comment": (
            "Flood insurance claims for one rated flood zone: claim count, number of "
            "claims with a recorded building damage amount, and the average assessed "
            "building damage over those claims in dollars. Returns no rows for an "
            "unknown zone."
        ),
        "body": (
            "SELECT g.rated_flood_zone, g.claim_count, g.claims_with_building_damage, "
            "g.avg_building_damage "
            "FROM {source} AS g "
            "WHERE g.rated_flood_zone = UPPER(TRIM({zone_code}))"
        ),
    },
    {
        "name": "compare_states",
        "source": "gold_claims_by_state_year",
        "params": (
            ("state_a", "STRING", "First two-letter state or territory code"),
            ("state_b", "STRING", "Second two-letter state or territory code"),
            ("loss_year", "INT", "Calendar year of the flood loss, 1978 onwards"),
        ),
        "returns": _STATE_YEAR_COLUMNS,
        "comment": (
            "Flood insurance claims for two states in the same year of loss, one row "
            "per state that had claims, with the same columns as "
            "total_damage_by_state_year. The caller compares the rows."
        ),
        "body": (
            "SELECT g.state, g.year_of_loss, g.claim_count, g.claims_with_damage, "
            "g.total_damage, g.avg_damage, g.total_paid "
            "FROM {source} AS g "
            "WHERE g.year_of_loss = {loss_year} "
            "AND g.state IN (UPPER(TRIM({state_a})), UPPER(TRIM({state_b}))) "
            "ORDER BY g.state"
        ),
    },
)

TOOL_NAMES = tuple(spec["name"] for spec in TOOL_SPECS)


def get_tool_spec(name: str) -> dict:
    for spec in TOOL_SPECS:
        if spec["name"] == name:
            return spec
    raise KeyError(f"unknown tool: {name}")


def tool_query(name: str, source_table: str, placeholder: str = "${name}") -> str:
    """The tool's SELECT with its parameters written as bound placeholders.

    `placeholder` is a pattern containing the text {name}; the default gives
    DuckDB's named-parameter form ($state_code).
    """
    spec = get_tool_spec(name)
    values = {p[0]: placeholder.replace("{name}", p[0]) for p in spec["params"]}
    return spec["body"].format(source=source_table, **values)


def tool_function_ddl(name: str, function_name: str, source_table: str) -> str:
    """CREATE OR REPLACE FUNCTION statement for a Unity Catalog SQL function."""
    spec = get_tool_spec(name)
    for text in [spec["comment"]] + [p[2] for p in spec["params"]]:
        if "'" in text:
            raise ValueError("comments must not contain a single quote")
    params = ",\n    ".join(f"{p[0]} {p[1]} COMMENT '{p[2]}'" for p in spec["params"])
    returns = ", ".join(f"{col} {typ}" for col, typ in spec["returns"])
    body = spec["body"].format(source=source_table, **{p[0]: p[0] for p in spec["params"]})
    return (
        f"CREATE OR REPLACE FUNCTION {function_name}(\n    {params}\n)\n"
        f"RETURNS TABLE ({returns})\n"
        f"COMMENT '{spec['comment']}'\n"
        f"RETURN {body}"
    )
