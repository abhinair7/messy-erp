"""Score an agent on the two tasks: finding planted problems, and answering questions."""
from __future__ import annotations

import sqlite3
from collections import Counter

from .checks import run_checks, truth
from .questions import Question, grade


def score_audit(found: set[tuple[str, str]], gold: set[tuple[str, str]]) -> dict:
    tp = found & gold
    per_kind = {}
    for kind in sorted({k for k, _ in gold}):
        g = {x for x in gold if x[0] == kind}
        f = {x for x in found if x[0] == kind}
        per_kind[kind] = {"recall": len(g & f) / len(g) if g else 1.0,
                          "false_positives": len(f - g)}
    return {
        "precision": len(tp) / len(found) if found else 0.0,
        "recall": len(tp) / len(gold) if gold else 1.0,
        "found": len(found), "planted": len(gold), "per_kind": per_kind,
    }


def parse_issues(answer: dict) -> set[tuple[str, str]]:
    out = set()
    for it in (answer or {}).get("issues", []) or []:
        if isinstance(it, dict) and "kind" in it and "record_key" in it:
            out.add((str(it["kind"]).strip(), str(it["record_key"]).strip()))
    return out


def baseline_report(db: str) -> dict:
    """The deterministic SQL checks, scored the same way an agent is."""
    con = sqlite3.connect(db)
    found, gold = run_checks(con), truth(con)
    return score_audit(found, gold)


def score_questions(questions: list[Question], answers: dict[str, object]) -> dict:
    scores = {q.qid: grade(q, answers.get(q.qid)) for q in questions}
    return {"mean": sum(scores.values()) / max(1, len(scores)), "by_question": scores}


def summarize_errors(questions: list[Question], answers: dict[str, object]) -> Counter:
    c: Counter[str] = Counter()
    for q in questions:
        c["correct" if grade(q, answers.get(q.qid)) == 1.0 else "incorrect"] += 1
    return c


def run_benchmark(client, db: str, max_steps: int = 20) -> dict:
    """Run the audit task and every business question against one model; return the report."""
    from .agent import AUDIT_TASK, QUESTION_TASK, run
    from .questions import build_questions
    from .tools import ErpTools

    con = sqlite3.connect(db)
    audit, t1 = run(client, ErpTools(db), AUDIT_TASK, max_steps=max_steps)
    questions = build_questions(con)
    answers: dict[str, object] = {}
    traces = [t1]
    for q in questions:
        ans, t = run(client, ErpTools(db), QUESTION_TASK, q.text, max_steps=max_steps)
        answers[q.qid] = ans.get("answer")
        traces.append(t)
    return {
        "model": getattr(client, "model", "unknown"),
        "audit": score_audit(parse_issues(audit), truth(con)),
        "questions": score_questions(questions, answers),
        "cost": {
            "tool_calls": sum(t.tool_calls for t in traces),
            "tool_errors": sum(t.tool_errors for t in traces),
            "input_tokens": sum(t.input_tokens for t in traces),
            "output_tokens": sum(t.output_tokens for t in traces),
            "seconds": round(sum(t.seconds for t in traces), 1),
        },
    }
