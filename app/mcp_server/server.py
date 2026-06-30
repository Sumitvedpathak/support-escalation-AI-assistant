"""
MCP server exposing CRM/ticketing capabilities as tools.

This is a real Model Context Protocol server (using the official Python
SDK) that any MCP-compatible client -- this project's own LangGraph agent,
Claude Desktop, or a third party's agent -- can connect to and call.

Run standalone for inspection/testing:
    python -m app.mcp_server.server

The LangGraph pipeline in this project connects to this server's tools
via app/agents/mcp_client.py rather than importing crm_backend directly,
which is the point: the agent only knows about the MCP tool contract,
not the underlying CRM implementation.
"""
from __future__ import annotations

import json

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from app.mcp_server import crm_backend

server = Server("support-crm-mcp")


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="lookup_ticket_history",
            description=(
                "Look up a customer's prior support ticket history. "
                "Use this when determining whether a current issue is recurring "
                "or has prior escalation context."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "The customer's unique account ID, e.g. 'cust-1001'",
                    }
                },
                "required": ["customer_id"],
            },
        ),
        Tool(
            name="create_escalation_ticket",
            description=(
                "Create a new escalation record routed to a human support team. "
                "Use this only after determining the ticket cannot be auto-resolved."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string", "description": "The originating ticket ID"},
                    "suggested_team": {
                        "type": "string",
                        "description": "Team to route to, e.g. 'Billing', 'Security', 'Platform'",
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "critical"],
                    },
                    "context_summary": {
                        "type": "string",
                        "description": "Condensed context a human agent can read in under 30 seconds",
                    },
                },
                "required": ["ticket_id", "suggested_team", "priority", "context_summary"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "lookup_ticket_history":
        result = crm_backend.lookup_ticket_history(arguments["customer_id"])
        return [TextContent(type="text", text=json.dumps(result, indent=2))]

    if name == "create_escalation_ticket":
        result = crm_backend.create_escalation_ticket(
            ticket_id=arguments["ticket_id"],
            suggested_team=arguments["suggested_team"],
            priority=arguments["priority"],
            context_summary=arguments["context_summary"],
        )
        return [TextContent(type="text", text=json.dumps(result, indent=2))]

    raise ValueError(f"Unknown tool: {name}")


async def run():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    import asyncio

    asyncio.run(run())
