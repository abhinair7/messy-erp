"""Deterministic data-quality checks: the reference answer for "find the problems".

These are plain SQL rules written from first principles, not from the generator's
code. They serve two purposes: a strong non-LLM baseline, and a sanity check that
every planted problem is actually detectable from the data an agent can see.
"""
from __future__ import annotations

import sqlite3

CHECKS: dict[str, str] = {
    # Same description (ignoring case and spacing) and same supplier: the later SKU is the duplicate.
    "duplicate_part": """
        SELECT p2.part_id FROM parts p1 JOIN parts p2
          ON lower(trim(p1.description)) = lower(trim(p2.description))
         AND p1.supplier_id = p2.supplier_id AND p1.part_id < p2.part_id
    """,
    "missing_reorder_point": """
        SELECT p.part_id FROM parts p
         WHERE p.active = 1 AND p.reorder_point IS NULL
           AND EXISTS (SELECT 1 FROM sales s WHERE s.part_id = p.part_id)
    """,
    "uom_mismatch": """
        SELECT i.part_id FROM inventory i JOIN parts p USING (part_id)
         WHERE i.uom <> p.uom
    """,
    "received_but_open": """
        SELECT po_id FROM purchase_orders
         WHERE status = 'open' AND received_date IS NOT NULL
    """,
    "orphan_po": """
        SELECT po.po_id FROM purchase_orders po
         LEFT JOIN parts p ON p.part_id = po.part_id
         WHERE p.part_id IS NULL
    """,
    "negative_on_hand": """
        SELECT part_id FROM inventory WHERE on_hand_qty < 0
    """,
}


def run_checks(con: sqlite3.Connection) -> set[tuple[str, str]]:
    found = set()
    for kind, sql in CHECKS.items():
        for (key,) in con.execute(sql):
            found.add((kind, str(key)))
    return found


def truth(con: sqlite3.Connection) -> set[tuple[str, str]]:
    return {(k, r) for k, r in con.execute("SELECT kind, record_key FROM _truth_issues")}
