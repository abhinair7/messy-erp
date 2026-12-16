"""Generate a realistic small-company ERP database with known, planted data problems.

Real enterprise data is never clean. Agents that look good on tidy demo data fail
on duplicates, unit mix-ups and stale records. This generator builds a SQLite
ERP (suppliers, parts, inventory, purchase orders, sales), plants a known set of
problems, and writes the ground truth to a separate `_truth_issues` table that
the agent's tools never expose.

Everything is seeded, so a given seed always produces the same database.
"""
from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE suppliers (
    supplier_id   INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    lead_time_days INTEGER NOT NULL
);
CREATE TABLE parts (
    part_id       INTEGER PRIMARY KEY,
    sku           TEXT NOT NULL,
    description   TEXT NOT NULL,
    uom           TEXT NOT NULL,          -- unit of measure: EACH or CASE
    case_size     INTEGER NOT NULL,       -- units per case
    unit_cost     REAL NOT NULL,          -- cost per EACH
    reorder_point INTEGER,                -- in EACH; NULL means not set
    supplier_id   INTEGER NOT NULL REFERENCES suppliers(supplier_id),
    active        INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE inventory (
    part_id       INTEGER PRIMARY KEY REFERENCES parts(part_id),
    on_hand_qty   INTEGER NOT NULL,
    uom           TEXT NOT NULL           -- unit the count was recorded in
);
CREATE TABLE purchase_orders (
    po_id         INTEGER PRIMARY KEY,
    part_id       INTEGER NOT NULL,       -- deliberately no FK: orphans happen in real systems
    qty_each      INTEGER NOT NULL,
    order_date    TEXT NOT NULL,
    due_date      TEXT NOT NULL,
    status        TEXT NOT NULL,          -- open, received, cancelled
    received_date TEXT
);
CREATE TABLE sales (
    sale_id       INTEGER PRIMARY KEY,
    part_id       INTEGER NOT NULL REFERENCES parts(part_id),
    qty_each      INTEGER NOT NULL,
    sale_date     TEXT NOT NULL
);
CREATE TABLE _truth_issues (
    kind          TEXT NOT NULL,
    table_name    TEXT NOT NULL,
    record_key    TEXT NOT NULL
);
"""

ISSUE_KINDS = (
    "duplicate_part",          # same part entered twice under different SKUs
    "missing_reorder_point",   # active, selling part with no reorder point
    "uom_mismatch",            # inventory counted in CASE for a part stocked in EACH
    "received_but_open",       # PO has a received date but is still marked open
    "orphan_po",               # PO points to a part that does not exist
    "negative_on_hand",        # impossible negative stock
)

_NOUNS = ["Impeller", "Diaphragm", "Seal Kit", "O-Ring", "Valve Seat", "Check Valve",
          "Pump Head", "Motor Coupling", "Gasket", "Shaft Sleeve", "Bearing", "Flow Sensor",
          "pH Probe", "Controller Board", "Relay", "Housing", "Bracket", "Fitting"]
_ADJ = ["PVDF", "PTFE", "316SS", "EPDM", "Viton", "PP", "Ceramic", "Brass", "HD", "Mini"]
_SUPPLIERS = ["Kestrel Components", "Northgate Seals", "Halvard Plastics", "Orion Motion",
              "Bayline Electronics", "Truss Fasteners", "Meridian Castings", "Pike Fluidics"]


@dataclass
class Config:
    seed: int = 7
    n_parts: int = 400
    today: date = date(2026, 12, 1)
    history_days: int = 365
    rate: float = 0.03          # fraction of eligible records that get each planted problem


def _d(x: date) -> str:
    return x.isoformat()


def generate(path: str | Path, cfg: Config = Config()) -> Path:
    path = Path(path)
    if path.exists():
        path.unlink()
    rng = random.Random(cfg.seed)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)

    sups = [(i + 1, n, rng.choice([7, 14, 21, 30, 45, 60])) for i, n in enumerate(_SUPPLIERS)]
    con.executemany("INSERT INTO suppliers VALUES (?,?,?)", sups)

    parts: list[list[Any]] = []
    truth: list[tuple[str, str, str]] = []
    seen = set()
    for pid in range(1, cfg.n_parts + 1):
        while True:
            desc = f"{rng.choice(_ADJ)} {rng.choice(_NOUNS)} {rng.randint(10, 99)}"
            if desc not in seen:
                seen.add(desc)
                break
        case = rng.choice([1, 6, 10, 12, 24])
        cost = round(rng.uniform(2, 400), 2)
        rop = rng.randint(5, 200)
        parts.append([pid, f"SKU-{10000 + pid}", desc, "EACH", case, cost, rop,
                      rng.randint(1, len(sups)), 1])

    # Planted: duplicate parts (copy of an existing part, new SKU, sloppy description)
    n_dup = max(1, int(cfg.n_parts * cfg.rate))
    dup_of: dict[int, int] = {}
    for src in rng.sample(parts, n_dup):
        new_id = len(parts) + 1
        sloppy = "  " + src[2].upper() + " "
        parts.append([new_id, f"SKU-{10000 + new_id}", sloppy, *src[3:]])
        dup_of[new_id] = src[0]
        truth.append(("duplicate_part", "parts", str(new_id)))

    # Planted: missing reorder points
    for p in rng.sample(parts[: cfg.n_parts], max(1, int(cfg.n_parts * cfg.rate))):
        p[6] = None
        truth.append(("missing_reorder_point", "parts", str(p[0])))
    con.executemany("INSERT INTO parts VALUES (?,?,?,?,?,?,?,?,?)", parts)

    # Inventory, with planted unit mix-ups and negative counts
    inv: dict[int, list[Any]] = {p[0]: [p[0], rng.randint(0, 600), "EACH"] for p in parts}
    for dup_id, src_id in dup_of.items():
        inv[dup_id][1] = inv[src_id][1]      # same physical stock, recorded twice
    multi_case = [p for p in parts[: cfg.n_parts] if p[4] > 1 and p[0] not in dup_of.values()]
    for p in rng.sample(multi_case, max(1, int(cfg.n_parts * cfg.rate))):
        inv[p[0]][1] = max(1, inv[p[0]][1] // p[4])   # counted in cases
        inv[p[0]][2] = "CASE"
        truth.append(("uom_mismatch", "inventory", str(p[0])))
    dups_and_sources = set(dup_of) | set(dup_of.values())
    clean_ids = [pid for pid in inv if inv[pid][2] == "EACH" and pid not in dups_and_sources]
    for pid in rng.sample(clean_ids, max(1, int(cfg.n_parts * cfg.rate) // 2)):
        inv[pid][1] = -rng.randint(1, 40)
        truth.append(("negative_on_hand", "inventory", str(pid)))
    con.executemany("INSERT INTO inventory VALUES (?,?,?)", list(inv.values()))

    # Sales history
    start = cfg.today - timedelta(days=cfg.history_days)
    sales: list[tuple[Any, ...]] = []
    sid = 1
    for p in parts[: cfg.n_parts]:
        daily = rng.choice([0.05, 0.2, 0.5, 1, 2, 4])
        for k in range(cfg.history_days):
            if rng.random() < min(1.0, daily / 2):
                sales.append((sid, p[0], rng.randint(1, 4), _d(start + timedelta(days=k))))
                sid += 1
    con.executemany("INSERT INTO sales VALUES (?,?,?,?)", sales)

    # Purchase orders
    pos: list[list[Any]] = []
    po_id = 1
    sup_lead = {s[0]: s[2] for s in sups}
    for p in parts[: cfg.n_parts]:
        for _ in range(rng.randint(1, 5)):
            od = start + timedelta(days=rng.randint(0, cfg.history_days - 1))
            due = od + timedelta(days=sup_lead[p[7]])
            if due < cfg.today and rng.random() < 0.85:
                rec = due + timedelta(days=rng.randint(-3, 20))
                rec = min(rec, cfg.today)
                pos.append([po_id, p[0], rng.randint(10, 500), _d(od), _d(due), "received", _d(rec)])
            else:
                pos.append([po_id, p[0], rng.randint(10, 500), _d(od), _d(due), "open", None])
            po_id += 1
    received = [po for po in pos if po[5] == "received"]
    for po in rng.sample(received, max(1, int(len(received) * cfg.rate / 2))):
        po[5] = "open"   # received date present, status never updated
        truth.append(("received_but_open", "purchase_orders", str(po[0])))
    for _ in range(max(1, int(cfg.n_parts * cfg.rate) // 2)):
        od = start + timedelta(days=rng.randint(0, cfg.history_days - 1))
        bad_part = 900_000 + po_id
        pos.append([po_id, bad_part, rng.randint(10, 500), _d(od), _d(od + timedelta(days=30)), "open", None])
        truth.append(("orphan_po", "purchase_orders", str(po_id)))
        po_id += 1
    con.executemany("INSERT INTO purchase_orders VALUES (?,?,?,?,?,?,?)", pos)

    con.executemany("INSERT INTO _truth_issues VALUES (?,?,?)", truth)
    con.execute("CREATE TABLE _meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("INSERT INTO _meta VALUES ('today', ?)", (_d(cfg.today),))
    con.commit()
    con.close()
    return path
