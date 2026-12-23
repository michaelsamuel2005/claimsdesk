"""
Databricks tools: the same three tools, answered by the Unity Catalog SQL
functions the build job created, through a SQL warehouse.

Each call is one statement of the fixed form

    SELECT * FROM <catalog>.<schema>.<function>(:param, ...)

sent to the SQL Statement Execution API with typed, named parameters. The
values travel as parameters, never inside the SQL text, and the arguments are
checked first against the reference tables (see BaseToolBox).

The token is read from the environment by the caller and only ever placed in
the Authorization header.
"""
from __future__ import annotations

import time
from decimal import Decimal

from ..data import transforms as T
from ..httpjson import HttpError, TransportError, request_json
from .base import BaseToolBox, ToolError

_SQL_TYPES = {"STRING": "STRING", "INT": "INT"}
_INT_TYPES = {"BYTE", "SHORT", "INT", "LONG"}
_FLOAT_TYPES = {"FLOAT", "DOUBLE"}


def _convert(value, type_name: str):
    if value is None:
        return None
    if type_name in _INT_TYPES:
        return int(value)
    if type_name in _FLOAT_TYPES:
        return float(value)
    if type_name == "DECIMAL":
        return Decimal(str(value))
    if type_name == "BOOLEAN":
        return str(value).lower() == "true"
    return value


class DatabricksToolBox(BaseToolBox):
    name = "databricks"

    def __init__(self, host: str, token: str, warehouse_id: str, schema: str = "workspace.claimsdesk",
                 timeout: float = 120.0):
        super().__init__()
        if not token:
            raise ToolError("no Databricks token: set it in the environment, never in a file or a chat")
        host = host.strip().rstrip("/")
        if not host.startswith("http"):
            host = "https://" + host
        for part in schema.split("."):
            if not part.replace("_", "").isalnum():
                raise ToolError(f"invalid schema name: {schema}")
        self.host = host
        self.schema = schema
        self.warehouse_id = warehouse_id
        self.timeout = timeout
        self._headers = {"Authorization": f"Bearer {token}"}

    def _statement(self, sql: str, parameters: list) -> list:
        body = {
            "warehouse_id": self.warehouse_id,
            "statement": sql,
            "parameters": parameters,
            "wait_timeout": "30s",
            "on_wait_timeout": "CONTINUE",
            "format": "JSON_ARRAY",
            "disposition": "INLINE",
        }
        try:
            response = request_json("POST", f"{self.host}/api/2.0/sql/statements", self._headers, body, self.timeout)
            deadline = time.time() + self.timeout
            while response.get("status", {}).get("state") in ("PENDING", "RUNNING"):
                if time.time() > deadline:
                    raise ToolError("the SQL warehouse did not answer in time")
                time.sleep(1.0)
                response = request_json(
                    "GET", f"{self.host}/api/2.0/sql/statements/{response['statement_id']}", self._headers,
                    None, self.timeout)
        except HttpError as error:
            message = error.json().get("message") or error.body[:300]
            raise ToolError(f"Databricks SQL API returned HTTP {error.status}: {message}") from None
        except TransportError as error:
            raise ToolError(f"could not reach Databricks: {error}") from None
        status = response.get("status", {})
        if status.get("state") != "SUCCEEDED":
            detail = (status.get("error") or {}).get("message", "")
            raise ToolError(f"statement {status.get('state')}: {detail[:300]}")
        columns = response.get("manifest", {}).get("schema", {}).get("columns", [])
        names = [c["name"] for c in columns]
        types = [c.get("type_name", "STRING") for c in columns]
        data = (response.get("result") or {}).get("data_array") or []
        return [{n: _convert(v, t) for n, t, v in zip(names, types, row)} for row in data]

    def _rows(self, tool: str, params: dict) -> list:
        spec = T.get_tool_spec(tool)
        markers = ", ".join(f":{p[0]}" for p in spec["params"])
        sql = f"SELECT * FROM {self.schema}.{tool}({markers})"
        parameters = [
            {"name": p[0], "value": str(params[p[0]]), "type": _SQL_TYPES[p[1]]} for p in spec["params"]
        ]
        return self._statement(sql, parameters)

    def _reference(self, table: str, column: str) -> set:
        if table not in ("ref_states", "ref_zones") or column not in ("state", "rated_flood_zone"):
            raise ToolError("unknown reference table")
        return {row[column] for row in self._statement(f"SELECT {column} FROM {self.schema}.{table}", [])}

    def _year_bounds(self) -> tuple:
        row = self._statement(T.year_bounds_sql(f"{self.schema}.gold_claims_by_state_year"), [])[0]
        return row["first_year"], row["last_year"]
