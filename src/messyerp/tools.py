"""Read-only tools an agent uses to explore the ERP, with guardrails.

The database is opened read-only, statements other than a single SELECT are
refused, results are row-limited, and the hidden ground-truth tables are not
visible to the agent.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any, Callable, Optional

from .observability import tool_span

HIDDEN = re.compile(r"\b_truth_\w*|\b_meta\b", re.IGNORECASE)
FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|pragma|replace|vacuum)\b",
                       re.IGNORECASE)


class ErpTools:
    def __init__(self, db: str | Path, max_rows: int = 200):
        # check_same_thread=False: the API serves tool calls from a thread pool; reads only.
        self.con = sqlite3.connect(f"file:{Path(db)}?mode=ro", uri=True, check_same_thread=False)
        self.max_rows = max_rows
        self.calls = 0

    # -- tool implementations -------------------------------------------------

    def list_tables(self) -> list[str]:
        self.calls += 1
        rows = self.con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        return [r[0] for r in rows if not r[0].startswith("_")]

    def describe_table(self, table: str) -> list[dict]:
        self.calls += 1
        if table not in self.list_tables():
            raise ValueError(f"unknown table {table!r}")
        return [{"column": r[1], "type": r[2], "nullable": not r[3]}
                for r in self.con.execute(f"PRAGMA table_info({table})")]

    def run_sql(self, query: str) -> dict:
        self.calls += 1
        q = query.strip().rstrip(";")
        if ";" in q or not re.match(r"(?is)^\s*(select|with)\b", q):
            raise ValueError("only a single SELECT statement is allowed")
        if FORBIDDEN.search(q) or HIDDEN.search(q):
            raise ValueError("query touches a forbidden table or keyword")
        cur = self.con.execute(q)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(self.max_rows + 1)
        return {"columns": cols, "rows": [list(r) for r in rows[: self.max_rows]],
                "truncated": len(rows) > self.max_rows}

    def profile_table(self, table: str) -> dict:
        """Row count, and per column: nulls, distinct values, min and max."""
        cols = self.describe_table(table)
        n = self.con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        prof = {}
        for c in cols:
            name = c["column"]
            nulls, distinct, lo, hi = self.con.execute(
                f"SELECT SUM({name} IS NULL), COUNT(DISTINCT {name}), MIN({name}), MAX({name}) FROM {table}"
            ).fetchone()
            prof[name] = {"nulls": nulls, "distinct": distinct, "min": lo, "max": hi}
        return {"rows": n, "columns": prof}

    # -- schemas for OpenAI-compatible tool calling ------------------------------

    SPECS = [
        {"type": "function", "function": {
            "name": "list_tables", "description": "List the ERP tables.",
            "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {
            "name": "describe_table", "description": "Columns and types of a table.",
            "parameters": {"type": "object", "properties": {"table": {"type": "string"}},
                           "required": ["table"]}}},
        {"type": "function", "function": {
            "name": "profile_table",
            "description": "Row count and per-column nulls, distinct values, min and max.",
            "parameters": {"type": "object", "properties": {"table": {"type": "string"}},
                           "required": ["table"]}}},
        {"type": "function", "function": {
            "name": "run_sql", "description": "Run one read-only SELECT query (max 200 rows).",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                           "required": ["query"]}}},
    ]

    def call(self, name: str, args: dict) -> Any:
        table: dict[str, Callable[..., Any]] = {
            "list_tables": self.list_tables, "describe_table": self.describe_table,
            "profile_table": self.profile_table, "run_sql": self.run_sql}
        fn: Optional[Callable[..., Any]] = table.get(name)
        with tool_span(name):
            if fn is None:
                raise ValueError(f"unknown tool {name!r}")
            return fn(**args)
