"""
Escalation agent: triggered when the answer agent couldn't sufficiently
resolve the ticket. Pulls customer ticket history via the MCP server (to
check for recurring issues), drafts a structured handoff summary using
Claude, and files the escalation via the same MCP server's
create_escalation_ticket tool.

This is the node that actually exercises the MCP integration end-to-end:
read (lookup_ticket_history) and write (create_escalation_ticket).
"""
from __future__ import annotations

import json
import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents import mcp_client
from app.agents.json_utils import extract_json
from app.models.schemas import TicketState, EscalationSummary, TicketStatus

_SYSTEM_PROMPT = """You are drafting a support escalation handoff for a human agent. \
Given the ticket, the triage classification, any attempted resolution, and the \
customer's prior ticket history, produce a concise handoff package.

Respond ONLY with valid JSON matching this schema, no other text:

{
  "escalation_reason": "one sentence: why this needs a human",
  "suggested_team": "Billing|Security|Platform|Account Management|General Support",
  "context_summary": "2-4 sentences a human can read in under 30 seconds, including \
relevant prior history if it shows a pattern",
  "customer_sentiment_note": "brief note on how the customer is feeling, for tone-setting"
}
"""
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")


async def escalation_node(state: TicketState, llm: ChatOpenAI | None = None) -> TicketState:
    """LangGraph node: build context via MCP, draft summary, file escalation via MCP."""
    llm = llm or ChatOpenAI(model_name="gpt-4o-mini", temperature=0, api_key=api_key)

    history = []
    if state.triage and state.triage.requires_account_data:
        history = await mcp_client.lookup_ticket_history(state.ticket.customer_id)

    attempted = state.resolution.answer if state.resolution else None

    context_payload = {
        "ticket": state.ticket.model_dump(mode="json"),
        "triage": state.triage.model_dump() if state.triage else None,
        "attempted_resolution": attempted,
        "prior_ticket_history": history,
    }

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=json.dumps(context_payload, indent=2, default=str)),
    ]
    response = llm.invoke(messages)
    parsed = extract_json(response.content)

    priority = state.triage.urgency if state.triage else "medium"

    # File the escalation through MCP — this is a real tool call, not a
    # direct function call into crm_backend.
    created = await mcp_client.create_escalation_ticket(
        ticket_id=state.ticket.ticket_id,
        suggested_team=parsed["suggested_team"],
        priority=priority,
        context_summary=parsed["context_summary"],
    )

    state.escalation = EscalationSummary(
        ticket_id=state.ticket.ticket_id,
        escalation_reason=parsed["escalation_reason"],
        priority=priority,
        suggested_team=parsed["suggested_team"],
        context_summary=parsed["context_summary"],
        attempted_resolution=attempted,
        customer_sentiment_note=parsed["customer_sentiment_note"],
    )
    state.status = TicketStatus.ESCALATED
    # Stash the MCP-created record id for visibility in the API response.
    state.escalation.context_summary += f" [Filed as {created['escalation_id']}]"

    return state
