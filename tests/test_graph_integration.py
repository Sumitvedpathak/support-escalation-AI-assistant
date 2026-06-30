"""
Integration test for the full LangGraph pipeline with the Claude LLM
calls mocked out. This validates the *orchestration logic* -- routing,
state threading, and the real MCP server round trip -- independent of
actual model behavior, so the graph's control flow can be verified
without spending API credits or depending on model non-determinism.

Note on mocking approach: triage_agent, answer_agent, and escalation_agent
all import the same langchain_anthropic.ChatAnthropic class, so patching
ChatAnthropic.invoke patches one shared method across all three call
sites -- there is no way to give each node a separately-scoped mock via
three stacked `patch()` calls, since the last one applied simply wins for
every call. Instead we patch it once with a single dispatcher that
recognizes which node is calling based on the system prompt content
embedded in each node's distinct, identifiable instructions.

A separate live smoke test (test_live_smoke.py) exercises the same paths
against the real Anthropic API and is skipped by default.
"""
from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

from app.agents.graph import build_graph
from app.models.schemas import IncomingTicket, TicketState, TicketStatus


def _make_dispatcher(triage_resp: dict, answer_resp: dict, escalation_resp: dict | None = None):
    """Build a single ChatAnthropic.invoke replacement that routes to the
    right scripted response based on which node's system prompt is present
    in the call's messages."""

    def fake_invoke(self, messages):
        system_text = messages[0].content if messages else ""
        if "triage classifier" in system_text:
            return AIMessage(content=json.dumps(triage_resp))
        if "support answer agent" in system_text:
            return AIMessage(content=json.dumps(answer_resp))
        if "escalation handoff" in system_text:
            return AIMessage(content=json.dumps(escalation_resp))
        raise AssertionError(f"Unrecognized system prompt in test dispatcher: {system_text[:80]!r}")

    return fake_invoke


@pytest.mark.asyncio
async def test_auto_resolve_path_does_not_touch_mcp():
    """A clear, low-risk billing question should resolve via RAG alone,
    with the graph routing straight to END without an escalation node call."""
    triage_response = {
        "intent": "refund_timing_question",
        "urgency": "low",
        "sentiment": "neutral",
        "requires_account_data": False,
        "reasoning": "Generic policy question about refund timing.",
    }
    answer_response = {
        "answer": "Refunds typically take 5-10 business days to appear after processing.",
        "confidence": 0.92,
        "is_sufficient": True,
    }

    dispatcher = _make_dispatcher(triage_response, answer_response)

    with patch("app.agents.triage_agent.ChatAnthropic.invoke", dispatcher), \
         patch("app.agents.escalation_agent.escalation_node") as mock_escalation:

        graph = build_graph()
        ticket = IncomingTicket(
            ticket_id="T-TEST-AUTO",
            customer_id="cust-1002",
            subject="Refund timing",
            message="When will my refund show up?",
        )
        result = await graph.ainvoke(TicketState(ticket=ticket))
        final = TicketState.model_validate(result)

        assert final.status == TicketStatus.AUTO_RESOLVED
        assert final.resolution.is_sufficient is True
        mock_escalation.assert_not_called()


@pytest.mark.asyncio
async def test_policy_forced_escalation_calls_real_mcp_server():
    """A 2FA-lockout question should be force-escalated by the deterministic
    KB policy flag regardless of how confident the model sounds, and the
    escalation node should successfully round-trip through the real MCP
    server (not a mock) to file the ticket."""
    triage_response = {
        "intent": "2fa_lockout",
        "urgency": "high",
        "sentiment": "frustrated",
        "requires_account_data": True,
        "reasoning": "Customer locked out, needs identity verification per policy.",
    }
    # Note: the model claims high confidence and sufficiency here on purpose --
    # the test verifies the deterministic escalation_required flag in answer_agent
    # overrides this, since 2FA recovery is policy-flagged as escalation-only.
    answer_response = {
        "answer": "You can use a backup code to regain access.",
        "confidence": 0.95,
        "is_sufficient": True,
    }
    escalation_draft_response = {
        "escalation_reason": "Customer lost both 2FA device and backup codes; requires identity verification.",
        "suggested_team": "Security",
        "context_summary": "Customer locked out of account, no working 2FA recovery method available.",
        "customer_sentiment_note": "Frustrated, says it's urgent.",
    }

    dispatcher = _make_dispatcher(triage_response, answer_response, escalation_draft_response)

    with patch("app.agents.triage_agent.ChatAnthropic.invoke", dispatcher):
        graph = build_graph()
        ticket = IncomingTicket(
            ticket_id="T-TEST-ESCALATE",
            customer_id="cust-1001",
            subject="Locked out, lost backup codes",
            message="Lost my phone and my 2FA backup codes, can't log in.",
        )
        result = await graph.ainvoke(TicketState(ticket=ticket))
        final = TicketState.model_validate(result)

        assert final.status == TicketStatus.ESCALATED
        # answer agent said is_sufficient=True, but the deterministic policy
        # flag on the "Two-Factor Authentication Issues" KB article must
        # override that and force escalation anyway.
        assert final.resolution.is_sufficient is False
        assert final.escalation is not None
        assert final.escalation.suggested_team == "Security"
        # Confirms the real MCP server was reached and returned an assigned ID.
        assert "ESC-" in final.escalation.context_summary

