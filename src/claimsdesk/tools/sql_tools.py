"""
Local tools: the three fixed queries, run in DuckDB with bound parameters on
a read-only connection. The SQL itself is defined once in data/transforms.py.
"""
from __future__ import annotations

import os
from pathlib import Path

import duckdb

from ..data import transforms as T
from .base import BaseToolBox, ToolError, MIN_YEAR  # noqa: F401  (re-exported)

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("CLAIMSDESK_DATA_DIR", str(ROOT / "data")))
DB = Path(os.environ.get("CLAIMSDESK_DB", str(DATA_DIR / "claimsdesk.duckdb")))


class DuckDBToolBox(BaseToolBox):
    name = "duckdb"

    def __init__(self, db_path=None):
        super().__init__()
        self.db_path = Path(db_path) if db_path else None

    def _conn(self):
        path = self.db_path or Path(DB)
        if not path.exists():
            raise ToolError("tables not built yet: run `python -m claimsdesk.data.build_tables` first")
        return duckdb.connect(str(path), read_only=True)

    def _rows(self, tool: str, params: dict) -> list:
        spec = T.get_tool_spec(tool)
        con = self._conn()
        try:
            rows = con.execute(T.tool_query(tool, spec["source"]), params).fetchall()
        finally:
            con.close()
        columns = [name for name, _ in spec["returns"]]
        return [dict(zip(columns, row)) for row in rows]

    def _reference(self, table: str, column: str) -> set:
        con = self._conn()
        try:
            return {row[0] for row in con.execute(f"SELECT {column} FROM {table}").fetchall()}
        finally:
            con.close()


    def _year_bounds(self) -> tuple:
        con = self._conn()
        try:
            return con.execute(T.year_bounds_sql("gold_claims_by_state_year")).fetchone()
        finally:
            con.close()


def _box() -> DuckDBToolBox:
    return DuckDBToolBox(DB)


def valid_states() -> set:
    return _box().valid_states()


def valid_zones() -> set:
    return _box().valid_zones()


def total_damage_by_state_year(state, year) -> dict:
    """Claims for one state and year of loss: count, assessed damage, amount paid."""
    return _box().total_damage_by_state_year(state, year)


def claims_by_flood_zone(zone) -> dict:
    """Claims for one rated flood zone: count and average assessed building damage."""
    return _box().claims_by_flood_zone(zone)


def compare_states(state_a, state_b, year) -> dict:
    """Two states in the same year of loss, and the difference in assessed damage."""
    return _box().compare_states(state_a, state_b, year)


TOOLS = {
    "total_damage_by_state_year": total_damage_by_state_year,
    "claims_by_flood_zone": claims_by_flood_zone,
    "compare_states": compare_states,
}
