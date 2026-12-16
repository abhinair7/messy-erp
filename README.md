# messy-erp

**Can you trust an AI agent with your company's real data?**

Demos run agents on tidy data. Real ERP databases have duplicate parts, inventory counted in cases instead of units, purchase orders that were received but never closed, and records that point to nothing. An agent that takes that data at face value gives confident, wrong answers.

messy-erp is a free, reproducible test for exactly that:

1. **Seeded ERP sandbox.** A realistic SQLite database of suppliers, parts, inventory, purchase orders and sales, with **known data problems planted** in it. The answer key is stored where the agent cannot see it.
2. **Read-only agent tools with guardrails.** Agents explore through `list_tables`, `describe_table`, `profile_table` and `run_sql`. The database is opened read-only, only single SELECT statements run, results are row-limited, and the answer key is hidden.
3. **Two scored tasks:**
   - **Audit:** find the planted problems (precision and recall, per problem type).
   - **Business questions with exact answers:** inventory value, past-due purchase orders, 30-day stockouts, top suppliers by spend. Gold answers are computed in Python with the correct business rules, so an agent that ignores the mess gets them wrong.
4. **Runs on free local models** through Ollama, or any OpenAI-compatible endpoint.
5. **Ships as a service.** An MCP server for Claude Desktop and other agents, a FastAPI service with run history and a live leaderboard, Prometheus metrics, and a Docker image.

## Architecture

```
Claude Desktop, MCP agents ──► MCP server ─────────┐
HTTP clients ──► FastAPI  /tools/{name} ───────────┼──► ErpTools (read-only, guarded) ──► SQLite ERP
                 FastAPI  /runs ──► background run ──► agent loop ──┘        └──► LLM (Ollama or any
                 FastAPI  /leaderboard ◄── SQLAlchemy run store                    OpenAI-compatible API)
                 FastAPI  /metrics     ◄── Prometheus counters + JSON logs
```

- **Guardrails live in one place** (`ErpTools`): read-only connection, single `SELECT` only, banned keywords, hidden answer key, 200-row cap. The MCP server, the REST API and the agent loop all go through it, so every surface enforces the same rules.
- **Every tool call is measured**: outcome (`ok`, `refused`, `error`) and latency go to Prometheus and to structured JSON logs.
- **Runs are durable**: each benchmark run is stored with its status, full report or error, via SQLAlchemy (SQLite by default, any SQLAlchemy URL such as PostgreSQL in a shared deployment). A failed model call is recorded, not raised.

## Planted problems

| Problem | What it looks like | Why it breaks agents |
|---|---|---|
| Duplicate part | Same part re-entered under a new SKU with sloppy spacing and case | Double-counts stock and spend |
| Missing reorder point | Active, selling part with no reorder point | Reorder logic silently skips it |
| Unit-of-measure mismatch | Inventory counted in CASE for a part stocked in EACH | Inventory value off by 6x to 24x for that part |
| Received but still open | PO has a received date but status still says open | Inflates "past due" and "on order" |
| Orphan purchase order | PO points to a part that does not exist | Breaks joins, inflates counts |
| Negative on hand | Impossible negative stock count | Corrupts sums and stockout logic |

## Quick start

```bash
pip install -e ".[dev]"
pytest                                    # 19 tests, no network, no API keys

messyerp generate --out erp.db --seed 7   # build the sandbox
messyerp baseline --db erp.db             # deterministic SQL checks: the reference score
messyerp gold     --db erp.db             # see the business questions and gold answers

# Run an agent on a free local model
ollama pull qwen2.5:7b
messyerp run --db erp.db --model qwen2.5:7b
```

### As a service

```bash
messyerp serve --db erp.db --port 8000          # REST API, docs at localhost:8000/docs
curl -X POST localhost:8000/runs -H 'content-type: application/json' -d '{"model":"qwen3.5:4b"}'
curl localhost:8000/leaderboard
curl localhost:8000/metrics

docker compose up -d                            # API + Ollama in containers
docker compose exec ollama ollama pull qwen3.5:4b
```

### As an MCP server

```bash
messyerp mcp --db erp.db                        # stdio
messyerp mcp --db erp.db --http --port 8001     # streamable HTTP at /mcp
```

Claude Desktop config:

```json
{"mcpServers": {"messy-erp": {"command": "messyerp", "args": ["mcp", "--db", "/path/to/erp.db"]}}}
```

`run` reports audit precision and recall, question accuracy, tool calls, failed tool calls, tokens and wall-clock time.

## Leaderboard

_Filled in only from real runs. Same database (seed 7), same prompts, temperature 0._

| Agent | Audit recall | Audit precision | Question accuracy | Tool calls | Failed tool calls | Time |
|---|---|---|---|---|---|---|
| Deterministic SQL checks | 1.00 | 1.00 | n/a | n/a | n/a | <1 s |
| qwen3.5:4b (Ollama) | 0.80 | 1.00 | 0.25 | 60 | 3 | 19.7 min |
| qwen2.5:7b (Ollama) | 0.00 | 0.00 | 0.00 | 57 | 31 | 5.9 min |

_Run on an Apple-silicon MacBook Air, December 2026._

**What the first runs show**

- qwen3.5:4b found every planted problem in five of the six types with no false alarms, but none of the duplicate parts (the copies differ from the originals only in spacing and case).
- Neither model got the inventory value right. The correct answer needs case counts converted to units and duplicates left out.
- qwen2.5:7b had 31 of its 57 tool calls rejected (refused or invalid queries) and never returned an answer in the required format.

## Why this exists

I build AI systems on top of a live ERP for a manufacturer. The hardest bugs were never the model: they were a vendor connector silently truncating results, inventory recorded in the wrong unit, and stale records the business had stopped trusting. This repo turns those lessons into a public test, on synthetic data, so anyone can check an agent before connecting it to real systems.

## Roadmap

- [x] Seeded generator with six planted problem types and a hidden answer key
- [x] Read-only tool layer with guardrails
- [x] Deterministic baseline, exact-answer business questions, agent loop, scoring
- [x] First leaderboard on open models
- [x] MCP server exposing the same tools
- [x] REST API with run history, leaderboard and Prometheus metrics; Docker image
- [ ] Harder modes: messier text fields, multi-currency, unit changes over time

## License

MIT
