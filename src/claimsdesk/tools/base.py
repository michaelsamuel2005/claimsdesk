"""
The agent's tools, independent of where the data lives.

A toolbox exposes exactly the three tools defined in data/transforms.py
(TOOL_SPECS). This base class owns everything that must be identical on every
engine: argument checking against the codes that exist in the data, and the
shape of the result handed to the model. A subclass only knows how to run one
tool's fixed query and how to read the two reference tables:

- DuckDBToolBox (sql_tools.py)        bound parameters on a read-only connection
- DatabricksToolBox (databricks_tools.py)  the Unity Catalog SQL functions,
                                           through a SQL warehouse

Neither accepts SQL from the caller.
"""
from __future__ import annotations

from decimal import Decimal

from ..data import transforms as T

MIN_YEAR = T.MIN_LOSS_YEAR


class ToolError(Exception):
    """The tool could not answer: bad argument or unavailable data."""


def _number(value):
    if isinstance(value, Decimal):
        return float(value)
    return value


class BaseToolBox:
    name = "base"

    def __init__(self):
        self._states = None
        self._zones = None
        self._years = None

    # ---- engine-specific -------------------------------------------------
    def _rows(self, tool: str, params: dict) -> list:
        raise NotImplementedError

    def _reference(self, table: str, column: str) -> set:
        raise NotImplementedError

    def _year_bounds(self) -> tuple:
        """(first, last) year of loss present in the data."""
        raise NotImplementedError

    # ---- shared ----------------------------------------------------------
    def valid_states(self) -> set:
        if self._states is None:
            self._states = self._reference("ref_states", "state")
        return self._states

    def valid_zones(self) -> set:
        if self._zones is None:
            self._zones = self._reference("ref_zones", "rated_flood_zone")
        return self._zones

    def year_range(self) -> tuple:
        if self._years is None:
            first, last = self._year_bounds()
            self._years = (int(first), int(last))
        return self._years

    def _check_state(self, state) -> str:
        code = str(state).strip().upper()
        if code not in self.valid_states():
            raise ToolError(f"unknown state code: {code[:20]}")
        return code

    def _check_year(self, year) -> int:
        if isinstance(year, bool):
            raise ToolError("year is not a number")
        try:
            value = int(year)
            if isinstance(year, float) and year != value:
                raise ValueError
        except (TypeError, ValueError):
            raise ToolError(f"year is not a whole number: {str(year)[:20]}")
        first, last = self.year_range()
        if not (first <= value <= last):
            raise ToolError(f"year {value} is outside the data, which covers losses from {first} to {last}")
        return value

    @staticmethod
    def _state_year_row(row, state: str, year: int) -> dict:
        if row is None:
            return {"state": state, "year": year, "claim_count": 0, "claims_with_damage": 0,
                    "total_damage": 0, "avg_damage": None, "total_paid": 0.0}
        return {
            "state": row["state"],
            "year": int(row["year_of_loss"]),
            "claim_count": int(row["claim_count"]),
            "claims_with_damage": int(row["claims_with_damage"]),
            "total_damage": int(row["total_damage"]),
            "avg_damage": _number(row["avg_damage"]),
            "total_paid": float(row["total_paid"]),
        }

    def total_damage_by_state_year(self, state, year) -> dict:
        code, value = self._check_state(state), self._check_year(year)
        rows = self._rows("total_damage_by_state_year", {"state_code": code, "loss_year": value})
        return self._state_year_row(rows[0] if rows else None, code, value)

    def claims_by_flood_zone(self, zone) -> dict:
        code = str(zone).strip().upper()
        if code not in self.valid_zones():
            raise ToolError(f"unknown flood zone: {code[:20]}")
        rows = self._rows("claims_by_flood_zone", {"zone_code": code})
        if not rows:
            raise ToolError(f"no data for flood zone: {code}")
        row = rows[0]
        return {
            "zone": row["rated_flood_zone"],
            "claim_count": int(row["claim_count"]),
            "claims_with_building_damage": int(row["claims_with_building_damage"]),
            "avg_building_damage": _number(row["avg_building_damage"]),
        }

    def compare_states(self, state_a, state_b, year) -> dict:
        a_code, b_code, value = self._check_state(state_a), self._check_state(state_b), self._check_year(year)
        rows = self._rows("compare_states", {"state_a": a_code, "state_b": b_code, "loss_year": value})
        by_state = {row["state"]: row for row in rows}
        a = self._state_year_row(by_state.get(a_code), a_code, value)
        b = self._state_year_row(by_state.get(b_code), b_code, value)
        return {"a": a, "b": b, "difference": a["total_damage"] - b["total_damage"]}

    def call(self, tool: str, args: dict) -> dict:
        """Run a tool by name with the argument names the model is given
        (the same names as the Unity Catalog function parameters)."""
        if tool not in T.TOOL_NAMES:
            raise ToolError(f"unknown tool: {str(tool)[:40]}")
        if not isinstance(args, dict):
            raise ToolError("tool arguments must be an object")
        expected = [p[0] for p in T.get_tool_spec(tool)["params"]]
        missing = [name for name in expected if name not in args]
        if missing:
            raise ToolError(f"missing argument(s): {', '.join(missing)}")
        extra = [name for name in args if name not in expected]
        if extra:
            raise ToolError(f"unexpected argument(s): {', '.join(str(e)[:20] for e in extra)}")
        if tool == "total_damage_by_state_year":
            return self.total_damage_by_state_year(args["state_code"], args["loss_year"])
        if tool == "claims_by_flood_zone":
            return self.claims_by_flood_zone(args["zone_code"])
        return self.compare_states(args["state_a"], args["state_b"], args["loss_year"])
