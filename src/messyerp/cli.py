"""messy-erp command line.

    messyerp generate --out erp.db --seed 7
    messyerp baseline --db erp.db                       # deterministic SQL checks
    messyerp gold     --db erp.db                       # show the business questions
    messyerp run      --db erp.db --model qwen3.5:4b    # agent via Ollama (free, local)
    messyerp run      --db erp.db --model gpt-4o-mini --base-url https://api.openai.com/v1
    messyerp serve    --db erp.db --port 8000           # REST API with run history and metrics
    messyerp mcp      --db erp.db                       # MCP server (stdio) for Claude Desktop, IDEs
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Optional

from .agent import ChatClient
from .checks import truth
from .evaluate import baseline_report, run_benchmark
from .generate import Config, generate
from .questions import build_questions


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="messyerp")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--out", default="erp.db")
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--parts", type=int, default=400)
    sub.add_parser("baseline").add_argument("--db", default="erp.db")
    sub.add_parser("gold").add_argument("--db", default="erp.db")

    r = sub.add_parser("run")
    r.add_argument("--db", default="erp.db")
    r.add_argument("--model", required=True)
    r.add_argument("--base-url", default="http://localhost:11434/v1")
    r.add_argument("--key-env", default="OPENAI_API_KEY")
    r.add_argument("--max-steps", type=int, default=20)

    s = sub.add_parser("serve")
    s.add_argument("--db", default="erp.db")
    s.add_argument("--store", default="sqlite:///runs.db")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    m = sub.add_parser("mcp")
    m.add_argument("--db", default="erp.db")
    m.add_argument("--http", action="store_true")
    m.add_argument("--host", default="127.0.0.1")
    m.add_argument("--port", type=int, default=8001)
    a = p.parse_args(argv)

    if a.cmd == "generate":
        path = generate(a.out, Config(seed=a.seed, n_parts=a.parts))
        print(json.dumps({"db": str(path), "planted_issues": len(truth(sqlite3.connect(path)))}))
    elif a.cmd == "baseline":
        print(json.dumps(baseline_report(a.db), indent=2))
    elif a.cmd == "gold":
        for qq in build_questions(sqlite3.connect(a.db)):
            gold = sorted(qq.gold) if isinstance(qq.gold, set) else qq.gold
            print(json.dumps({"id": qq.qid, "question": qq.text, "gold": gold}))
    elif a.cmd == "run":
        report = run_benchmark(ChatClient(a.model, a.base_url, a.key_env), a.db, a.max_steps)
        print(json.dumps(report, indent=2))
    elif a.cmd == "serve":
        import uvicorn

        from .api import create_app
        from .observability import configure_logging

        if not Path(a.db).exists():
            generate(a.db, Config())
        configure_logging()
        uvicorn.run(create_app(a.db, a.store), host=a.host, port=a.port)
    elif a.cmd == "mcp":
        from .mcp_server import serve

        serve(a.db, http=a.http, host=a.host, port=a.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
