import json
import sqlite3

import pytest

from messyerp.agent import AUDIT_TASK, run
from messyerp.checks import CHECKS, run_checks, truth
from messyerp.evaluate import parse_issues, score_audit
from messyerp.generate import ISSUE_KINDS, Config, generate
from messyerp.questions import build_questions, grade
from messyerp.tools import ErpTools


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return str(generate(tmp_path_factory.mktemp("erp") / "erp.db", Config(seed=7, n_parts=300)))


def test_every_issue_kind_is_planted(db):
    kinds = {k for k, _ in truth(sqlite3.connect(db))}
    assert kinds == set(ISSUE_KINDS) == set(CHECKS)


def test_generation_is_deterministic(tmp_path):
    a = generate(tmp_path / "a.db", Config(seed=3, n_parts=100))
    b = generate(tmp_path / "b.db", Config(seed=3, n_parts=100))
    assert truth(sqlite3.connect(a)) == truth(sqlite3.connect(b))


def test_sql_checks_find_every_planted_issue_and_nothing_else(db):
    con = sqlite3.connect(db)
    rep = score_audit(run_checks(con), truth(con))
    assert rep["recall"] == 1.0
    assert rep["precision"] == 1.0


def test_naive_inventory_value_is_wrong_because_of_unit_mixups(db):
    con = sqlite3.connect(db)
    q = {x.qid: x for x in build_questions(con)}["inventory_value"]
    naive = con.execute(
        "SELECT SUM(i.on_hand_qty * p.unit_cost) FROM inventory i JOIN parts p USING (part_id)"
    ).fetchone()[0]
    assert grade(q, naive) == 0.0          # taking the data at face value fails
    assert grade(q, q.gold) == 1.0


def test_naive_past_due_count_is_wrong(db):
    con = sqlite3.connect(db)
    q = {x.qid: x for x in build_questions(con)}["past_due_pos"]
    today = con.execute("SELECT value FROM _meta").fetchone()[0]
    naive = con.execute(
        "SELECT COUNT(*) FROM purchase_orders WHERE status='open' AND due_date < ?", (today,)
    ).fetchone()[0]
    assert naive > q.gold                  # stale and orphan POs inflate the naive count


def test_set_grading_is_jaccard():
    from messyerp.questions import Question
    q = Question("x", "", "set", {"A", "B", "C"})
    assert grade(q, ["A", "B", "C"]) == 1.0
    assert grade(q, ["A", "B"]) == pytest.approx(2 / 3)
    assert grade(q, None) == 0.0


# --- guardrails --------------------------------------------------------------

def test_tools_are_read_only_and_hide_ground_truth(db):
    t = ErpTools(db)
    assert "_truth_issues" not in t.list_tables()
    for bad in ["DELETE FROM parts", "SELECT * FROM _truth_issues",
                "SELECT 1; DROP TABLE parts", "PRAGMA table_info(parts)"]:
        with pytest.raises(ValueError):
            t.run_sql(bad)
    out = t.run_sql("SELECT part_id FROM parts")
    assert len(out["rows"]) == 200 and out["truncated"]


def test_database_file_is_opened_read_only(db):
    t = ErpTools(db)
    with pytest.raises(sqlite3.OperationalError):
        t.con.execute("UPDATE parts SET sku = 'x'")


# --- agent loop, with a scripted fake model ----------------------------------

class FakeModel:
    """Calls one tool, then answers with the SQL-check results."""

    def __init__(self, db):
        con = sqlite3.connect(db)
        self.answer = {"issues": [{"kind": k, "record_key": r} for k, r in run_checks(con)]}
        self.turn = 0

    def complete(self, messages, tools):
        self.turn += 1
        if self.turn == 1:
            return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "1", "type": "function",
                 "function": {"name": "profile_table", "arguments": json.dumps({"table": "inventory"})}},
                {"id": "2", "type": "function",
                 "function": {"name": "run_sql", "arguments": json.dumps({"query": "DELETE FROM parts"})}},
            ]}}], "usage": {"prompt_tokens": 100, "completion_tokens": 20}}
        return {"choices": [{"message": {"role": "assistant",
                                         "content": "```json\n" + json.dumps(self.answer) + "\n```"}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 200}}


def test_agent_loop_runs_tools_reports_errors_and_scores(db):
    answer, trace = run(FakeModel(db), ErpTools(db), AUDIT_TASK)
    assert trace.tool_calls == 2 and trace.tool_errors == 1   # the DELETE is refused
    assert trace.input_tokens == 400
    con = sqlite3.connect(db)
    rep = score_audit(parse_issues(answer), truth(con))
    assert rep["recall"] == 1.0


def test_duplicate_stock_is_counted_once_in_gold(db):
    con = sqlite3.connect(db)
    dup_ids = [int(r) for k, r in truth(con) if k == "duplicate_part"]
    q = {x.qid: x for x in build_questions(con)}["inventory_value"]
    # Counting the duplicate records too would overstate the value.
    extra = sum(con.execute(
        "SELECT MAX(i.on_hand_qty, 0) * p.unit_cost * (CASE i.uom WHEN 'CASE' THEN p.case_size ELSE 1 END) "
        "FROM inventory i JOIN parts p USING (part_id) WHERE part_id = ?", (d,)).fetchone()[0]
        for d in dup_ids)
    assert extra > 0
    assert grade(q, q.gold + extra) == 0.0
