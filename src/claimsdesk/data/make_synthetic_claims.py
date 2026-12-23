"""
Writes a small SYNTHETIC claims file for tests and CI.

The rows are made up. Nothing here is real claims data, and no number
computed from this file describes real flood losses. The file only exists so
the pipeline can be tested quickly and without the 108 MB FEMA download.

It has the same column names and parquet types as the columns the pipeline
reads from FEMA's NFIP Redacted Claims v3 file, so the exact code path used
for the real data is the one under test. On top of the clean rows it plants a
known number of bad rows of every kind the quality rules must catch; PLANTED
below is the answer key the tests check the pipeline against.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import random
import tempfile
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("CLAIMSDESK_DATA_DIR", str(ROOT / "data")))
DEFAULT_OUT = DATA_DIR / "raw" / "synthetic_nfip_claims.parquet"

STATES = ["LA", "TX", "FL", "NC", "SC", "NJ", "NY", "VA"]
RATED_ZONES = ["AE", "A", "X", "VE", "AO", "A04"]
ZONE_WEIGHTS = [35, 18, 25, 10, 6, 6]
SEVERITY = {"VE": 0.55, "AE": 0.35, "A": 0.30, "AO": 0.20, "A04": 0.25, "X": 0.08}
OCCUPANCY_TYPES = [1, 2, 3, 4, 6, 11]
EVENTS = [None, None, "Flooding", "Synthetic Storm Alpha", "Synthetic Storm Beta"]

AS_OF = "2026-11-16 00:00:00+00"
OLDER_AS_OF = "2026-10-16 00:00:00+00"

# The answer key: how many bad rows of each kind are planted.
PLANTED = {
    "missing_claim_id": 1,
    "missing_state": 3,
    "invalid_loss_year": 3,
    "negative_coverage": 2,
    "duplicate_claim_id": 4,
}

COLUMNS = {
    "id": "BIGINT",
    "asOfDate": "TIMESTAMPTZ",
    "state": "VARCHAR",
    "countyCode": "VARCHAR",
    "yearOfLoss": "SMALLINT",
    "dateOfLoss": "DATE",
    "occupancyType": "SMALLINT",
    "ratedFloodZone": "VARCHAR",
    "floodZoneCurrent": "VARCHAR",
    "floodEvent": "VARCHAR",
    "buildingDamageAmount": "INTEGER",
    "contentsDamageAmount": "INTEGER",
    "amountPaidOnBuildingClaim": "DECIMAL(12,2)",
    "amountPaidOnContentsClaim": "DECIMAL(12,2)",
    "amountPaidOnIncreasedCostOfComplianceClaim": "DECIMAL(12,2)",
    "totalBuildingInsuranceCoverage": "INTEGER",
    "totalContentsInsuranceCoverage": "INTEGER",
}


def _clean_row(rng: random.Random, claim_id: int) -> dict:
    state = rng.choice(STATES)
    year = rng.randint(1990, 2025)
    loss_date = dt.date(year, rng.randint(1, 12), rng.randint(1, 28))
    zone = rng.choices(RATED_ZONES, weights=ZONE_WEIGHTS)[0]
    building_cover = rng.choice([50_000, 100_000, 150_000, 200_000, 250_000])
    contents_cover = rng.choice([0, 20_000, 40_000, 60_000, 100_000])
    severity = SEVERITY[zone]

    # Like the real file, many claims have no recorded damage or payment.
    building_damage = None
    if rng.random() > 0.20:
        building_damage = max(0, int(rng.gauss(building_cover * severity, building_cover * 0.15)))
    contents_damage = None
    if rng.random() > 0.55:
        contents_damage = max(0, int(rng.gauss(contents_cover * severity, max(contents_cover, 1) * 0.20)))

    paid_building = paid_contents = paid_icc = None
    if rng.random() > 0.20:
        paid_building = round(min(building_cover, (building_damage or 0) * rng.uniform(0.6, 1.0)), 2)
        paid_contents = round(min(contents_cover, (contents_damage or 0) * rng.uniform(0.6, 1.0)), 2)
        paid_icc = round(rng.choice([0, 0, 0, 0, 15_000.0, 30_000.0]), 2)

    return {
        "id": claim_id,
        "asOfDate": AS_OF,
        "state": state,
        "countyCode": f"{rng.randint(1, 99):02d}{rng.choice([1, 3, 5, 7, 9]):03d}",
        "yearOfLoss": year,
        "dateOfLoss": loss_date.isoformat(),
        "occupancyType": rng.choice(OCCUPANCY_TYPES),
        "ratedFloodZone": zone if rng.random() > 0.05 else None,
        "floodZoneCurrent": zone if rng.random() > 0.70 else None,
        "floodEvent": rng.choice(EVENTS),
        "buildingDamageAmount": building_damage,
        "contentsDamageAmount": contents_damage,
        "amountPaidOnBuildingClaim": paid_building,
        "amountPaidOnContentsClaim": paid_contents,
        "amountPaidOnIncreasedCostOfComplianceClaim": paid_icc,
        "totalBuildingInsuranceCoverage": building_cover,
        "totalContentsInsuranceCoverage": contents_cover,
    }


def build_rows(n_rows: int = 20_000, seed: int = 42):
    """Return (rows, facts). `facts` records what was planted, for the tests."""
    rng = random.Random(seed)
    first_id = 9_000_001
    rows = [_clean_row(rng, first_id + i) for i in range(n_rows)]
    next_id = first_id + n_rows
    bad = []

    # 1 row with no claim id
    row = _clean_row(rng, next_id); next_id += 1
    row["id"] = None
    bad.append(row)

    # 3 rows with no usable state (empty, blank, NULL)
    for blank in ("", "  ", None):
        row = _clean_row(rng, next_id); next_id += 1
        row["state"] = blank
        bad.append(row)

    # 3 rows with an invalid year of loss: two disagree with the date of loss,
    # one is earlier than the first year FEMA publishes
    for _ in range(2):
        row = _clean_row(rng, next_id); next_id += 1
        row["yearOfLoss"] = int(row["dateOfLoss"][:4]) + 1
        bad.append(row)
    row = _clean_row(rng, next_id); next_id += 1
    row["yearOfLoss"] = 1975
    row["dateOfLoss"] = "1975-06-15"
    bad.append(row)

    # 2 rows with negative insurance coverage
    row = _clean_row(rng, next_id); next_id += 1
    row["totalBuildingInsuranceCoverage"] = -1
    bad.append(row)
    row = _clean_row(rng, next_id); next_id += 1
    row["totalContentsInsuranceCoverage"] = -500
    bad.append(row)

    # 4 duplicate rows. Two are exact copies of existing claims. Two are older
    # versions of existing claims with different amounts: the newer record
    # (already in `rows`) must be the one that survives into silver.
    exact_ids = [rows[10]["id"], rows[11]["id"]]
    for idx in (10, 11):
        bad.append(dict(rows[idx]))
    superseded = {}
    for idx in (20, 21):
        current = rows[idx]
        current["buildingDamageAmount"] = 77_000 + idx
        older = dict(current)
        older["asOfDate"] = OLDER_AS_OF
        older["buildingDamageAmount"] = 11_000 + idx
        bad.append(older)
        superseded[current["id"]] = {"kept": 77_000 + idx, "dropped": 11_000 + idx}

    rng.shuffle(bad)
    all_rows = rows + bad
    rng.shuffle(all_rows)
    facts = {
        "clean_rows": n_rows,
        "total_rows": len(all_rows),
        "planted": dict(PLANTED),
        "exact_duplicate_ids": exact_ids,
        "superseded": superseded,
    }
    assert len(bad) == sum(PLANTED.values())
    return all_rows, facts


def generate(out_path=None, n_rows: int = 20_000, seed: int = 42) -> dict:
    """Write the fixture as parquet and return the planted facts."""
    out = Path(out_path) if out_path else DEFAULT_OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, facts = build_rows(n_rows=n_rows, seed=seed)

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "rows.csv"
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(COLUMNS))
            writer.writeheader()
            for row in rows:
                # \N marks a NULL, so that an empty or blank state (two of the
                # planted defects) stays a string and is not read back as NULL.
                writer.writerow({k: ("\\N" if v is None else v) for k, v in row.items()})
        con = duckdb.connect()
        try:
            con.execute("SET TimeZone = 'UTC'")
            select = ", ".join(f'CAST("{name}" AS {typ}) AS "{name}"' for name, typ in COLUMNS.items())
            con.execute(
                f"COPY (SELECT {select} FROM read_csv('{csv_path}', header = true, all_varchar = true, "
                f"nullstr = '\\N')) TO '{out}' (FORMAT PARQUET)"
            )
        finally:
            con.close()
    return facts


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the synthetic claims fixture (made-up data).")
    parser.add_argument("--out", default=None)
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    facts = generate(args.out, n_rows=args.rows, seed=args.seed)
    out = Path(args.out) if args.out else DEFAULT_OUT
    print(f"wrote {facts['total_rows']} synthetic rows to {out} "
          f"({facts['clean_rows']} clean, {sum(facts['planted'].values())} planted bad rows)")


if __name__ == "__main__":
    main()
