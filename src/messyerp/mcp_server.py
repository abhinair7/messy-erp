"""MCP server: the same read-only, guarded ERP tools for any MCP client.

    messyerp mcp --db erp.db                          # stdio (Claude Desktop, IDEs)
    messyerp mcp --db erp.db --http --port 8001       # streamable HTTP

Claude Desktop config:
    {"mcpServers": {"messy-erp": {"command": "messyerp", "args": ["mcp", "--db", "/path/erp.db"]}}}
"""
from __future__ import annotations

from typing import Any

from .tools import ErpTools

INSTRUCTIONS = (
    "Read-only access to a company's ERP database (suppliers, parts, inventory, purchase_orders, "
    "sales). The data contains real-world errors: duplicates, unit-of-measure mix-ups, stale and "
    "orphaned records. Only single SELECT queries run; results are capped at 200 rows."
)


def build_server(db: str) -> Any:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError

    erp = ErpTools(db)

    def call(name: str, args: dict) -> Any:
        try:
            return erp.call(name, args)
        except ValueError as e:  # guardrail refusals go back to the client as tool errors
            raise ToolError(str(e)) from e

    server = MCPServer("messy-erp", instructions=INSTRUCTIONS, version="0.2.0")

    @server.tool()
    def list_tables() -> list[str]:
        """List the ERP tables."""
        return call("list_tables", {})

    @server.tool()
    def describe_table(table: str) -> list[dict]:
        """Columns and types of a table."""
        return call("describe_table", {"table": table})

    @server.tool()
    def profile_table(table: str) -> dict:
        """Row count and per-column nulls, distinct values, min and max."""
        return call("profile_table", {"table": table})

    @server.tool()
    def run_sql(query: str) -> dict:
        """Run one read-only SELECT query (max 200 rows)."""
        return call("run_sql", {"query": query})

    return server


def serve(db: str, http: bool = False, host: str = "127.0.0.1", port: int = 8001) -> None:
    server = build_server(db)
    if http:
        server.run("streamable-http", host=host, port=port)
    else:
        server.run("stdio")
