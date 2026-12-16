"""Persistent run history with SQLAlchemy 2.0.

Any SQLAlchemy URL works: SQLite by default, PostgreSQL in a shared deployment
(e.g. postgresql+psycopg://user:pass@host/messyerp).
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import DateTime, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    pass


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    model: Mapped[str] = mapped_column(String(200), index=True)
    status: Mapped[str] = mapped_column(String(20), index=True)   # queued, running, done, failed
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    report: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "model": self.model, "status": self.status,
                "created_at": self.created_at.isoformat(),
                "finished_at": self.finished_at.isoformat() if self.finished_at else None,
                "report": json.loads(self.report) if self.report else None, "error": self.error}


def _now() -> datetime:
    return datetime.now(timezone.utc)


class RunStore:
    def __init__(self, url: str = "sqlite:///runs.db"):
        kwargs = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {}
        self.engine = create_engine(url, **kwargs)
        Base.metadata.create_all(self.engine)

    def create(self, model: str) -> str:
        rid = str(uuid.uuid4())
        with Session(self.engine) as s, s.begin():
            s.add(Run(id=rid, model=model, status="queued", created_at=_now()))
        return rid

    def update(self, rid: str, status: str, report: Optional[dict] = None,
               error: Optional[str] = None) -> None:
        with Session(self.engine) as s, s.begin():
            run = s.get(Run, rid)
            if run is None:
                raise KeyError(rid)
            run.status = status
            if status in ("done", "failed"):
                run.finished_at = _now()
            if report is not None:
                run.report = json.dumps(report)
            if error is not None:
                run.error = error

    def get(self, rid: str) -> Optional[dict[str, Any]]:
        with Session(self.engine) as s:
            run = s.get(Run, rid)
            return run.to_dict() if run else None

    def list_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        with Session(self.engine) as s:
            rows = s.scalars(select(Run).order_by(Run.created_at.desc()).limit(limit))
            return [r.to_dict() for r in rows]

    def leaderboard(self) -> list[dict[str, Any]]:
        """Latest finished run per model, ranked by audit recall, then question accuracy."""
        best: dict[str, dict[str, Any]] = {}
        for r in self.list_runs(limit=10_000):
            if r["status"] == "done" and r["model"] not in best:
                best[r["model"]] = r
        rows = []
        for model, r in best.items():
            rep = r["report"]
            rows.append({"model": model, "run_id": r["id"],
                         "audit_recall": round(rep["audit"]["recall"], 3),
                         "audit_precision": round(rep["audit"]["precision"], 3),
                         "question_accuracy": round(rep["questions"]["mean"], 3),
                         "tool_calls": rep["cost"]["tool_calls"],
                         "failed_tool_calls": rep["cost"]["tool_errors"],
                         "seconds": rep["cost"]["seconds"]})
        return sorted(rows, key=lambda x: (-x["audit_recall"], -x["question_accuracy"]))
