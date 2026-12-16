"""messy-erp command line.

    messyerp generate --out erp.db --seed 7
    messyerp baseline --db erp.db                       # deterministic SQL checks
    messyerp gold     --db erp.db                       # show the business questions
    messyerp run      --db erp.db --model qwen2.5:7b    # agent via Ollama (free, local)
    messyerp run      --db erp.db --model gpt-4o-mini --base-url https://api.openai.com/v1
"""
from __future__ import annotations

import argparse
import json
import sqlite3

from .agent import AUDIT_TASK, QUESTION_TASK, ChatClient, run
from .evaluate import baseline_report, parse_issues, score_audit, score_questions
from .checks import truth
from .generate import Config, generate
from .questions import build_questions
from .tools import ErpTools


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="messyerp")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate"); g.add_argument("--out", default="erp.db")
    g.add_argument("--seed", type=int, default=7); g.add_argument("--parts", type=int, default=400)
    b = sub.add_parser("baseline"); b.add_argument("--db", default="erp.db")
    q = sub.add_parser("gold"); q.add_argument("--db", default="erp.db")
    r = sub.add_parser("run"); r.add_argument("--db", default="erp.db")
    r.add_argument("--model", required=True)
    r.add_argument("--base-url", default="http://localhost:11434/v1")
    r.add_argument("--key-env", default="OPENAI_API_KEY")
    r.add_argument("--max-steps", type=int, default=20)
    a = p.parse_args(argv)

    if a.cmd == "generate":
        path = generate(a.out, Config(seed=a.seed, n_parts=a.parts))
        con = sqlite3.connect(path)
        print(json.dumps({"db": str(path), "planted_issues": len(truth(con))}))
    elif a.cmd == "baseline":
        print(json.dumps(baseline_report(a.db), indent=2))
    elif a.cmd == "gold":
        con = sqlite3.connect(a.db)
        for qq in build_questions(con):
            gold = sorted(qq.gold) if isinstance(qq.gold, set) else qq.gold
            print(json.dumps({"id": qq.qid, "question": qq.text, "gold": gold}))
    elif a.cmd == "run":
        client = ChatClient(a.model, a.base_url, a.key_env)
        con = sqlite3.connect(a.db)
        audit, t1 = run(client, ErpTools(a.db), AUDIT_TASK, max_steps=a.max_steps)
        audit_score = score_audit(parse_issues(audit), truth(con))
        questions = build_questions(con)
        answers, traces = {}, []
        for qq in questions:
            ans, t = run(client, ErpTools(a.db), QUESTION_TASK, qq.text, max_steps=a.max_steps)
            answers[qq.qid] = ans.get("answer")
            traces.append(t)
        report = {
            "model": a.model,
            "audit": audit_score,
            "questions": score_questions(questions, answers),
            "cost": {
                "tool_calls": t1.tool_calls + sum(t.tool_calls for t in traces),
                "tool_errors": t1.tool_errors + sum(t.tool_errors for t in traces),
                "input_tokens": t1.input_tokens + sum(t.input_tokens for t in traces),
                "output_tokens": t1.output_tokens + sum(t.output_tokens for t in traces),
                "seconds": round(t1.seconds + sum(t.seconds for t in traces), 1),
            },
        }
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
