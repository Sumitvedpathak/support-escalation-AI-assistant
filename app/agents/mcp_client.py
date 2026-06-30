"""
MCP client used by the escalation agent to call tools exposed by our
local MCP server (app/mcp_server/server.py) over stdio, exactly as a
real MCP-compatible agent runtime would.

This keeps the agent layer decoupled from the CRM implementation: the
agent only ever sees the MCP tool contract (name, schema, call/response),
never app.mcp_server.crm_backend directly.
"""
from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

_SERVER_PARAMS = StdioServerParameters(
    command=sys.executable,
    args=["-m", "app.mcp_server.server"],
)


@asynccontextmanager
async def mcp_session():
    """Yield a live MCP ClientSession connected to the local CRM server."""
    async with stdio_client(_SERVER_PARAMS) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def lookup_ticket_history(customer_id: str) -> list[dict]:
    async with mcp_session() as session:
        result = await session.call_tool("lookup_ticket_history", {"customer_id": customer_id})
        text = result.content[0].text
        return json.loads(text)


async def create_escalation_ticket(
    ticket_id: str, suggested_team: str, priority: str, context_summary: str
) -> dict:
    async with mcp_session() as session:
        result = await session.call_tool(
            "create_escalation_ticket",
            {
                "ticket_id": ticket_id,
                "suggested_team": suggested_team,
                "priority": priority,
                "context_summary": context_summary,
            },
        )
        text = result.content[0].text
        return json.loads(text)
