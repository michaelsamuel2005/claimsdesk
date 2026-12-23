"""
Checks that the Unity Catalog SQL functions on Databricks return exactly what
the local tools return for the same file.

  python -m claimsdesk.tools.check_databricks --host <workspace url> --warehouse-id <id>

The token is read from CLAIMSDESK_DATABRICKS_TOKEN and is never printed.
Exit status 0 means every compared answer was identical.
"""
from __future__ import annotations

import argparse
import os
import sys

from . import sql_tools
from .base import ToolError
from .databricks_tools import DatabricksToolBox


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compare Databricks tools with the local tools.")
    parser.add_argument("--host", required=True)
    parser.add_argument("--warehouse-id", required=True)
    parser.add_argument("--schema", default="workspace.claimsdesk")
    parser.add_argument("--db", default=None)
    args = parser.parse_args(argv)
    local = sql_tools.DuckDBToolBox(args.db or sql_tools.DB)
    try:
        remote = DatabricksToolBox(args.host, os.environ.get("CLAIMSDESK_DATABRICKS_TOKEN", ""),
                                   args.warehouse_id, args.schema)
        checks = [("valid states", remote.valid_states(), local.valid_states()),
                  ("valid zones", remote.valid_zones(), local.valid_zones()),
                  ("year range", remote.year_range(), local.year_range())]
        states = sorted(local.valid_states())
        first, last = local.year_range()
        pairs = [(s, y) for s in ("TX", "LA", "FL", states[0], states[-1]) if s in states
                 for y in (2005, 2017, first, last) if first <= y <= last]
        for state, year in pairs:
            call = {"state_code": state, "loss_year": year}
            checks.append((f"total_damage_by_state_year {state} {year}",
                           remote.call("total_damage_by_state_year", call),
                           local.call("total_damage_by_state_year", call)))
        for zone in sorted(local.valid_zones())[:5]:
            checks.append((f"claims_by_flood_zone {zone}", remote.call("claims_by_flood_zone", {"zone_code": zone}),
                           local.call("claims_by_flood_zone", {"zone_code": zone})))
        if len(states) >= 2:
            call = {"state_a": states[0], "state_b": states[-1], "loss_year": last}
            checks.append(("compare_states", remote.call("compare_states", call), local.call("compare_states", call)))
    except ToolError as error:
        print(f"DATABRICKS TOOLS CHECK FAILED: {error}")
        return 1
    different = [name for name, got, want in checks if got != want]
    for name, got, want in checks:
        if got != want:
            print(f"  DIFFERENT {name}: databricks={str(got)[:300]} local={str(want)[:300]}")
    print(f"compared {len(checks)} answers from Databricks with the local build: {len(checks) - len(different)} identical")
    if different:
        print("DATABRICKS TOOLS CHECK FAILED")
        return 1
    print("DATABRICKS TOOLS CHECK OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
