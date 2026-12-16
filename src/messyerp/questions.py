"""Business questions with exact gold answers, computed in Python, not SQL.

The gold answers are computed independently of any SQL an agent might write, and
they apply the right business rules (convert CASE counts to EACH, ignore orphan
POs, count received-but-open POs as received). An agent that takes the data at
face value gets a different number, which is the point: the questions measure
whether it noticed the mess.
"""
from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any


@dataclass
class Question:
    qid: str
    text: str
    kind: str            # "number" or "set"
    gold: Any
    tolerance: float = 0.005   # relative tolerance for numbers


def _rows(con, sql):
    con.row_factory = sqlite3.Row
    out = [dict(r) for r in con.execute(sql)]
    con.row_factory = None
    return out


def build_questions(con: sqlite3.Connection) -> list[Question]:
    today = date.fromisoformat(con.execute("SELECT value FROM _meta WHERE key='today'").fetchone()[0])
    parts = {p["part_id"]: p for p in _rows(con, "SELECT * FROM parts")}
    inv = {i["part_id"]: i for i in _rows(con, "SELECT * FROM inventory")}
    pos = _rows(con, "SELECT * FROM purchase_orders")
    sales = _rows(con, "SELECT * FROM sales")
    sups = {s["supplier_id"]: s for s in _rows(con, "SELECT * FROM suppliers")}

    # Business rule: the same description from the same supplier is the same item;
    # the later record is a duplicate and its stock is not counted twice.
    first_seen: dict[tuple[str, int], int] = {}
    duplicates: set[int] = set()
    for pid in sorted(parts):
        k = (parts[pid]["description"].strip().lower(), parts[pid]["supplier_id"])
        if k in first_seen:
            duplicates.add(pid)
        else:
            first_seen[k] = pid

    def on_hand_each(pid: int) -> int:
        i = inv[pid]
        qty = max(0, i["on_hand_qty"])            # negative counts are errors, treat as zero
        if i["uom"] == "CASE":
            qty *= parts[pid]["case_size"]
        return qty

    # Q1: inventory value in dollars, counting every unit correctly
    value = sum(on_hand_each(pid) * parts[pid]["unit_cost"] for pid in inv if pid not in duplicates)

    # Q2: truly open POs past due (received ones are not open; orphans are not real)
    past_due = sum(
        1 for po in pos
        if po["status"] == "open" and po["received_date"] is None
        and po["part_id"] in parts and date.fromisoformat(po["due_date"]) < today
    )

    # Q3: parts that will stock out in the next 30 days
    window = today - timedelta(days=90)
    sold90: dict[int, int] = defaultdict(int)
    for s in sales:
        if date.fromisoformat(s["sale_date"]) >= window:
            sold90[s["part_id"]] += s["qty_each"]
    incoming: dict[int, int] = defaultdict(int)
    for po in pos:
        if (po["status"] == "open" and po["received_date"] is None and po["part_id"] in parts
                and today <= date.fromisoformat(po["due_date"]) <= today + timedelta(days=30)):
            incoming[po["part_id"]] += po["qty_each"]
    stockouts = {
        parts[pid]["sku"] for pid in parts
        if pid in inv and sold90[pid] / 90 * 30 > on_hand_each(pid) + incoming[pid]
    }

    # Q4: spend by supplier on received POs in the last 12 months (received = has a received date)
    spend: dict[str, float] = defaultdict(float)
    year_ago = today - timedelta(days=365)
    for po in pos:
        if po["received_date"] and po["part_id"] in parts \
                and date.fromisoformat(po["received_date"]) >= year_ago:
            p = parts[po["part_id"]]
            spend[sups[p["supplier_id"]]["name"]] += po["qty_each"] * p["unit_cost"]
    top3 = {name for name, _ in sorted(spend.items(), key=lambda kv: -kv[1])[:3]}

    return [
        Question("inventory_value", "What is the total value of on-hand inventory in dollars?",
                 "number", round(value, 2)),
        Question("past_due_pos", "How many purchase orders are still open and past their due date?",
                 "number", past_due, tolerance=0.0),
        Question("stockouts_30d", "Which SKUs will run out of stock in the next 30 days, given the last "
                 "90 days of sales and open purchase orders due in that window?", "set", stockouts),
        Question("top3_suppliers", "Which 3 suppliers had the highest spend on received purchase orders "
                 "in the last 12 months?", "set", top3),
    ]


def grade(q: Question, answer: Any) -> float:
    """1.0 for a correct number; Jaccard overlap for sets."""
    if answer is None:
        return 0.0
    if q.kind == "number":
        try:
            a = float(answer)
        except (TypeError, ValueError):
            return 0.0
        g = float(q.gold)
        return 1.0 if abs(a - g) <= max(abs(g) * q.tolerance, 1e-9) else 0.0
    got = {str(x).strip() for x in answer}
    want = {str(x) for x in q.gold}
    if not got and not want:
        return 1.0
    return len(got & want) / len(got | want)
