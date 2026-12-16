"""FastAPI service: run benchmarks in the background, browse results, call the tools over HTTP.

    messyerp serve --db erp.db --store sqlite:///runs.db --port 8000

    POST /runs              start a benchmark run for a model (returns 202 and a run id)
    GET  /runs, /runs/{id}  run status and full report
    GET  /leaderboard       latest finished run per model, ranked
    GET  /tools             tool schemas;  POST /tools/{name}  call a read-only tool
    GET  /health, /metrics  liveness and Prometheus metrics
"""
from __future__ import annotations

import os
import time
from typing import Any, Callable, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from .agent import ChatClient
from .evaluate import run_benchmark
from .observability import log, record_run
from .store import RunStore
from .tools import ErpTools

ClientFactory = Callable[["RunRequest"], Any]


class RunRequest(BaseModel):
    model: str = Field(..., examples=["qwen3.5:4b"])
    base_url: str = Field(default_factory=lambda: os.environ.get("MESSYERP_BASE_URL",
                                                                 "http://localhost:11434/v1"))
    key_env: str = "OPENAI_API_KEY"
    max_steps: int = Field(20, ge=1, le=100)


class RunCreated(BaseModel):
    id: str
    status: str


def _default_client(req: RunRequest) -> ChatClient:
    return ChatClient(req.model, req.base_url, req.key_env)


def create_app(db: str, store_url: str = "sqlite:///runs.db",
               client_factory: Optional[ClientFactory] = None) -> FastAPI:
    app = FastAPI(title="messy-erp", version="0.2.0",
                  description="Trust tests for AI agents on messy enterprise data.")
    store = RunStore(store_url)
    tools = ErpTools(db)
    make_client = client_factory or _default_client

    def execute(rid: str, req: RunRequest) -> None:
        store.update(rid, "running")
        t0 = time.perf_counter()
        try:
            report = run_benchmark(make_client(req), db, max_steps=req.max_steps)
            report["model"] = req.model
            store.update(rid, "done", report=report)
            record_run(req.model, "done", time.perf_counter() - t0)
        except Exception as e:  # a failed model run is data, not a server crash
            store.update(rid, "failed", error=f"{type(e).__name__}: {e}")
            record_run(req.model, "failed", time.perf_counter() - t0)
            log.exception("run_failed", extra={"fields": {"run_id": rid}})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/runs", status_code=202, response_model=RunCreated)
    def start_run(req: RunRequest, background: BackgroundTasks) -> RunCreated:
        rid = store.create(req.model)
        background.add_task(execute, rid, req)
        return RunCreated(id=rid, status="queued")

    @app.get("/runs")
    def list_runs(limit: int = 50) -> list[dict[str, Any]]:
        return store.list_runs(limit)

    @app.get("/runs/{rid}")
    def get_run(rid: str) -> dict[str, Any]:
        run = store.get(rid)
        if run is None:
            raise HTTPException(404, "run not found")
        return run

    @app.get("/leaderboard")
    def leaderboard() -> list[dict[str, Any]]:
        return store.leaderboard()

    @app.get("/tools")
    def tool_specs() -> list[dict[str, Any]]:
        return ErpTools.SPECS

    @app.post("/tools/{name}")
    def call_tool(name: str, args: dict[str, Any]) -> Any:
        try:
            return tools.call(name, args)
        except (ValueError, TypeError) as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/metrics")
    def metrics() -> Response:
        try:
            from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
        except ImportError as e:  # pragma: no cover
            raise HTTPException(501, "install prometheus-client for metrics") from e
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


def app_from_env() -> FastAPI:
    """Entry point for `uvicorn messyerp.api:app_from_env --factory`."""
    return create_app(os.environ.get("MESSYERP_DB", "erp.db"),
                      os.environ.get("MESSYERP_STORE", "sqlite:///runs.db"))
