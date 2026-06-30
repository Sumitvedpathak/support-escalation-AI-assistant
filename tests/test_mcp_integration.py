"""
Unit tests for the simulated CRM backend and MCP client round trip.
No Anthropic API key required -- these validate the MCP transport layer
itself (real stdio subprocess + protocol handshake + tool call/response).
"""
import pytest

from app.agents import mcp_client


@pytest.mark.asyncio
async def test_lookup_ticket_history_known_customer():
    history = await mcp_client.lookup_ticket_history("cust-1001")
    assert len(history) == 2
    assert history[0]["ticket_id"] == "T-9001"


@pytest.mark.asyncio
async def test_lookup_ticket_history_unknown_customer_returns_empty():
    history = await mcp_client.lookup_ticket_history("cust-does-not-exist")
    assert history == []


@pytest.mark.asyncio
async def test_create_escalation_ticket_returns_assigned_id():
    result = await mcp_client.create_escalation_ticket(
        ticket_id="T-TEST-001",
        suggested_team="Billing",
        priority="medium",
        context_summary="Test escalation from automated test suite.",
    )
    assert result["source_ticket_id"] == "T-TEST-001"
    assert result["status"] == "open"
    assert result["escalation_id"].startswith("ESC-")
