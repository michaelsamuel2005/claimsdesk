"""Every test runs against a fresh build of the synthetic fixture in a temp
folder, so the suite needs no data files and never touches data/."""
import pytest

from claimsdesk.data import build_tables, make_synthetic_claims
from claimsdesk.tools import sql_tools


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    folder = tmp_path_factory.mktemp("claimsdesk")
    raw = folder / "synthetic_nfip_claims.parquet"
    db = folder / "claimsdesk.duckdb"
    facts = make_synthetic_claims.generate(raw)
    summary = build_tables.build(raw_parquet=raw, db_path=db, quiet=True)
    return {"raw": raw, "db": db, "facts": facts, "summary": summary}


@pytest.fixture(autouse=True)
def use_test_db(built, monkeypatch):
    monkeypatch.setattr(sql_tools, "DB", built["db"])
    return built
