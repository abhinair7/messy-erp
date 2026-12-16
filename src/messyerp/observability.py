"""Structured logs and Prometheus metrics for tool calls and benchmark runs.

prometheus-client is optional: without it, metrics are no-ops and only logs are written.
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from typing import Any, Iterator

log = logging.getLogger("messyerp")

try:
    from prometheus_client import Counter, Histogram

    TOOL_CALLS = Counter("messyerp_tool_calls_total", "Agent tool calls", ["tool", "outcome"])
    TOOL_LATENCY = Histogram("messyerp_tool_call_seconds", "Tool call latency", ["tool"])
    RUNS = Counter("messyerp_runs_total", "Benchmark runs", ["model", "status"])
    RUN_SECONDS = Histogram("messyerp_run_seconds", "Benchmark run duration", ["model"],
                            buckets=(10, 30, 60, 120, 300, 600, 1200, 2400, 3600))
    ENABLED = True
except ImportError:  # pragma: no cover - exercised only without the extra installed
    ENABLED = False


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {"level": record.levelname, "msg": record.getMessage(),
                                   "logger": record.name, "ts": round(record.created, 3)}
        payload.update(getattr(record, "fields", {}))
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    log.handlers[:] = [handler]
    log.setLevel(level)
    log.propagate = False


@contextmanager
def tool_span(tool: str) -> Iterator[None]:
    """Time a tool call and record its outcome (ok, refused or error)."""
    t0 = time.perf_counter()
    outcome = "ok"
    try:
        yield
    except ValueError:
        outcome = "refused"
        raise
    except Exception:
        outcome = "error"
        raise
    finally:
        dt = time.perf_counter() - t0
        if ENABLED:
            TOOL_CALLS.labels(tool, outcome).inc()
            TOOL_LATENCY.labels(tool).observe(dt)
        log.info("tool_call", extra={"fields": {"tool": tool, "outcome": outcome, "ms": round(dt * 1000, 2)}})


def record_run(model: str, status: str, seconds: float) -> None:
    if ENABLED:
        RUNS.labels(model, status).inc()
        RUN_SECONDS.labels(model).observe(seconds)
    fields = {"model": model, "status": status, "seconds": round(seconds, 1)}
    log.info("run_finished", extra={"fields": fields})
