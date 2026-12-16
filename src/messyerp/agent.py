"""A minimal tool-calling agent loop for any OpenAI-compatible endpoint.

Works with Ollama (free, local), vLLM, OpenAI and others. The loop is small on
purpose so the benchmark measures the model, not a clever framework.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

import httpx

from .checks import CHECKS
from .tools import ErpTools

AUDIT_TASK = (
    "You are auditing a company's ERP database before an AI system is connected to it. "
    "Find data-quality problems. Report each as an object with 'kind' and 'record_key'. "
    "Allowed kinds: " + ", ".join(CHECKS) + ". record_key is part_id for parts and inventory "
    "problems and po_id for purchase-order problems; for a duplicate part, report the later "
    "part_id. Use the tools to inspect the data. When done, reply with only JSON: "
    '{"issues": [{"kind": "...", "record_key": "..."}]}'
)

QUESTION_TASK = (
    "Answer the business question using the ERP tools. The data may contain errors such as "
    "unit-of-measure mix-ups, duplicates or stale records; account for them. When done, reply "
    'with only JSON: {"answer": <number or list of strings>}'
)


@dataclass
class Trace:
    steps: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    messages: list = field(default_factory=list)


class ChatClient:
    """POST /chat/completions on any OpenAI-compatible server."""

    def __init__(self, model: str, base_url: str = "http://localhost:11434/v1",
                 api_key_env: str = "OPENAI_API_KEY", timeout: float = 300.0):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = os.environ.get(api_key_env, "ollama")
        self.http = httpx.Client(timeout=timeout)

    def complete(self, messages: list, tools: list) -> dict:
        r = self.http.post(self.url, headers={"Authorization": f"Bearer {self.key}"},
                           json={"model": self.model, "messages": messages, "tools": tools,
                                 "temperature": 0})
        r.raise_for_status()
        return r.json()


def _final_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


def run(client, tools: ErpTools, task: str, user: str = "", max_steps: int = 20) -> tuple[dict, Trace]:
    trace = Trace()
    msgs = [{"role": "system", "content": task}]
    if user:
        msgs.append({"role": "user", "content": user})
    else:
        msgs.append({"role": "user", "content": "Begin."})
    t0 = time.perf_counter()
    for _ in range(max_steps):
        trace.steps += 1
        resp = client.complete(msgs, ErpTools.SPECS)
        usage = resp.get("usage", {})
        trace.input_tokens += usage.get("prompt_tokens", 0)
        trace.output_tokens += usage.get("completion_tokens", 0)
        msg = resp["choices"][0]["message"]
        msgs.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
        calls = msg.get("tool_calls") or []
        if not calls:
            trace.seconds = time.perf_counter() - t0
            trace.messages = msgs
            return _final_json(msg.get("content", "")), trace
        for c in calls:
            trace.tool_calls += 1
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
                result = tools.call(c["function"]["name"], args)
                content = json.dumps(result, default=str)[:20_000]
            except Exception as e:  # tool errors go back to the model, as in production
                trace.tool_errors += 1
                content = json.dumps({"error": str(e)})
            msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": content})
    trace.seconds = time.perf_counter() - t0
    trace.messages = msgs
    return {}, trace
