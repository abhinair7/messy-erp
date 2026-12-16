"""Tests for the REST API, run store, metrics and MCP server."""
import asyncio
import json
import sqlite3

import pytest

from messyerp.checks import run_checks
from messyerp.generate import Config, generate

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from messyerp.api import create_app  # noqa: E402
from messyerp.store import RunStore  # noqa: E402


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return str(generate(tmp_path_factory.mktemp("erp") / "erp.db", Config(seed=7, n_parts=150)))


class OracleModel:
    """Answers every task with the deterministic checks' findings, without tool calls."""

    def __init__(self, db, model="oracle"):
        con = sqlite3.connect(db)
        self.model = model
        self.answer = {"issues": [{"kind": k, "record_key": r} for k, r in run_checks(con)]}

    def complete(self, messages, tools):
        return {"choices": [{"message": {"role": "assistant", "content": json.dumps(self.answer)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


class BrokenModel:
    model = "broken"

    def complete(self, messages, tools):
        raise ConnectionError("model server unreachable")


@pytest.fixture()
def client(db, tmp_path):
    def factory(req):
        return BrokenModel() if req.model == "broken" else OracleModel(db, req.model)
    app = create_app(db, f"sqlite:///{tmp_path / 'runs.db'}", client_factory=factory)
    return TestClient(app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_run_lifecycle_and_leaderboard(client):
    r = client.post("/runs", json={"model": "oracle-a"})
    assert r.status_code == 202
    rid = r.json()["id"]
    run = client.get(f"/runs/{rid}").json()       # background task completes within TestClient
    assert run["status"] == "done"
    assert run["report"]["audit"]["recall"] == 1.0
    board = client.get("/leaderboard").json()
    assert board[0]["model"] == "oracle-a" and board[0]["audit_recall"] == 1.0


def test_failed_run_is_recorded_not_raised(client):
    rid = client.post("/runs", json={"model": "broken"}).json()["id"]
    run = client.get(f"/runs/{rid}").json()
    assert run["status"] == "failed" and "unreachable" in run["error"]
    assert all(row["model"] != "broken" for row in client.get("/leaderboard").json())


def test_unknown_run_is_404(client):
    assert client.get("/runs/nope").status_code == 404


def test_validation_rejects_bad_request(client):
    assert client.post("/runs", json={"model": "x", "max_steps": 0}).status_code == 422


def test_tools_over_http_keep_guardrails(client):
    ok = client.post("/tools/run_sql", json={"query": "SELECT COUNT(*) AS n FROM parts"})
    assert ok.status_code == 200 and ok.json()["rows"][0][0] > 0
    assert client.post("/tools/run_sql", json={"query": "DELETE FROM parts"}).status_code == 400
    assert client.post("/tools/run_sql", json={"query": "SELECT * FROM _truth_issues"}).status_code == 400
    assert client.post("/tools/nope", json={}).status_code == 400


def test_metrics_count_tool_outcomes(client):
    pytest.importorskip("prometheus_client")
    client.post("/tools/run_sql", json={"query": "DROP TABLE parts"})
    text = client.get("/metrics").text
    assert 'messyerp_tool_calls_total{outcome="refused",tool="run_sql"}' in text
    assert "messyerp_tool_call_seconds" in text


def test_store_keeps_latest_run_per_model(tmp_path):
    store = RunStore(f"sqlite:///{tmp_path / 's.db'}")
    report = {"audit": {"recall": 0.5, "precision": 1.0}, "questions": {"mean": 0.25},
              "cost": {"tool_calls": 3, "tool_errors": 0, "seconds": 1.0}}
    a = store.create("m")
    store.update(a, "done", report=report)
    assert store.get(a)["finished_at"] is not None
    assert store.leaderboard()[0]["audit_recall"] == 0.5


def test_mcp_server_exposes_guarded_tools(db):
    """Talks to the server through a real MCP client session, in-process."""
    pytest.importorskip("mcp.server.mcpserver")
    from mcp import Client

    from messyerp.mcp_server import build_server

    async def go():
        async with Client(build_server(db)) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            ok = await c.call_tool("run_sql", {"query": "SELECT COUNT(*) AS n FROM suppliers"})
            bad = await c.call_tool("run_sql", {"query": "DELETE FROM parts"})
            return names, ok, bad

    names, ok, bad = asyncio.run(go())
    assert names == {"list_tables", "describe_table", "profile_table", "run_sql"}
    assert not ok.is_error and json.loads(ok.content[0].text)["rows"] == [[8]]
    assert bad.is_error and "single SELECT" in bad.content[0].text
