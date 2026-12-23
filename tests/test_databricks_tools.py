"""The Databricks tool client, against a local stand-in for the SQL Statement
Execution API that answers from the test DuckDB file. This checks the request
shape (fixed statement, typed named parameters, no values in the SQL text) and
the parsing of the documented response format. It is not a test of Databricks.
"""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import duckdb
import pytest

from claimsdesk.data import transforms as T
from claimsdesk.tools.base import ToolError
from claimsdesk.tools.databricks_tools import DatabricksToolBox
from claimsdesk.tools.sql_tools import DuckDBToolBox

TYPE_NAMES = {"STRING": "STRING", "INT": "INT", "BIGINT": "LONG", "DOUBLE": "DOUBLE", "DECIMAL(18,2)": "DECIMAL"}


@pytest.fixture(scope="module")
def warehouse(built):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(request)
            statement = request["statement"]
            params = {p["name"]: (int(p["value"]) if p["type"] == "INT" else p["value"]) for p in request["parameters"]}
            con = duckdb.connect(str(built["db"]), read_only=True)
            call = re.fullmatch(r"SELECT \* FROM workspace\.claimsdesk\.(\w+)\(([:\w, ]*)\)", statement)
            if call:
                spec = T.get_tool_spec(call.group(1))
                rows = con.execute(T.tool_query(spec["name"], spec["source"]), params).fetchall()
                columns = [{"name": n, "type_name": TYPE_NAMES[t]} for n, t in spec["returns"]]
            elif "first_year" in statement:
                rows = con.execute(statement.replace("workspace.claimsdesk.", "")).fetchall()
                columns = [{"name": "first_year", "type_name": "INT"}, {"name": "last_year", "type_name": "INT"}]
            else:
                column, table = re.fullmatch(r"SELECT (\w+) FROM workspace\.claimsdesk\.(\w+)", statement).groups()
                rows = con.execute(f"SELECT {column} FROM {table}").fetchall()
                columns = [{"name": column, "type_name": "STRING"}]
            con.close()
            payload = {"statement_id": "s1", "status": {"state": "SUCCEEDED"},
                       "manifest": {"schema": {"columns": columns}},
                       "result": {"data_array": [[None if v is None else str(v) for v in row] for row in rows]}}
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", seen
    httpd.shutdown()


def test_databricks_tools_return_exactly_what_the_local_tools_return(built, warehouse):
    host, seen = warehouse
    remote = DatabricksToolBox(host, token="test-token", warehouse_id="w1")
    local = DuckDBToolBox(built["db"])
    assert remote.valid_states() == local.valid_states()
    assert remote.year_range() == local.year_range() == (1990, 2025)
    assert remote.call("total_damage_by_state_year", {"state_code": "tx", "loss_year": 2017}) == \
        local.call("total_damage_by_state_year", {"state_code": "TX", "loss_year": 2017})
    assert remote.call("claims_by_flood_zone", {"zone_code": "AE"}) == local.call("claims_by_flood_zone", {"zone_code": "AE"})
    assert remote.call("compare_states", {"state_a": "TX", "state_b": "FL", "loss_year": 2015}) == \
        local.call("compare_states", {"state_a": "TX", "state_b": "FL", "loss_year": 2015})
    tool_requests = [r for r in seen if r["parameters"]]
    assert tool_requests[0]["statement"] == \
        "SELECT * FROM workspace.claimsdesk.total_damage_by_state_year(:state_code, :loss_year)"
    assert tool_requests[0]["parameters"] == [{"name": "state_code", "value": "TX", "type": "STRING"},
                                              {"name": "loss_year", "value": "2017", "type": "INT"}]
    assert all("TX" not in r["statement"] and "2017" not in r["statement"] for r in seen)


def test_bad_arguments_are_rejected_before_any_statement_is_sent(warehouse):
    host, seen = warehouse
    remote = DatabricksToolBox(host, token="test-token", warehouse_id="w1")
    remote.valid_states(), remote.year_range()
    before = len(seen)
    for args in ({"state_code": "TX'; DROP TABLE x; --", "loss_year": 2017}, {"state_code": "TX", "loss_year": 1900},
                 {"state_code": "TX", "loss_year": 2030},
                 {"state_code": "TX"}, {"state_code": "TX", "loss_year": 2017, "extra": 1}):
        with pytest.raises(ToolError):
            remote.call("total_damage_by_state_year", args)
    with pytest.raises(ToolError):
        remote.call("run_sql", {"q": "select 1"})
    assert len(seen) == before
    with pytest.raises(ToolError):
        DatabricksToolBox(host, token="", warehouse_id="w1")
