"""
Demo script: runs a handful of representative tickets through the full
pipeline and prints the outcome of each, so the behavior of the system
can be seen end-to-end without needing to stand up the API server or
write a frontend.

Requires ANTHROPIC_API_KEY to be set (loaded from .env if present).

Usage:
    python demo.py
"""
from __future__ import annotations

import asyncio
import json

from dotenv import load_dotenv

load_dotenv()

from app.agents.graph import get_graph
from app.models.schemas import IncomingTicket, TicketState


DEMO_TICKETS = [
    # Expected path: auto-resolved via RAG (clear policy question, no account data needed)
    IncomingTicket(
        ticket_id="T-DEMO-001",
        customer_id="cust-1002",
        subject="When will I get my refund?",
        message=(
            "I cancelled my monthly subscription 3 days ago and was told I'd get a refund. "
            "How long does that usually take?"
        ),
    ),
    # Expected path: escalated (policy explicitly requires Security team involvement)
    IncomingTicket(
        ticket_id="T-DEMO-002",
        customer_id="cust-1001",
        subject="Locked out, lost my backup codes",
        message=(
            "I can't log in. My phone with the authenticator app was stolen and I can't "
            "find my backup codes anywhere. This is urgent, I need access today."
        ),
    ),
    # Expected path: escalated (recurring issue — should pull prior ticket history via MCP)
    IncomingTicket(
        ticket_id="T-DEMO-003",
        customer_id="cust-1001",
        subject="Charged twice again this month",
        message=(
            "This is the second time this has happened. I was double charged last month too "
            "and now it happened again. I'm pretty frustrated, can someone actually look into this?"
        ),
    ),
]


async def run_demo() -> None:
    graph = get_graph()

    for ticket in DEMO_TICKETS:
        print("=" * 80)
        print(f"TICKET {ticket.ticket_id}: {ticket.subject}")
        print(f"  Customer: {ticket.customer_id}")
        print(f"  Message: {ticket.message}")
        print("-" * 80)

        initial_state = TicketState(ticket=ticket)
        result = await graph.ainvoke(initial_state)
        final_state = TicketState.model_validate(result)

        print(f"  Status: {final_state.status.value}")
        if final_state.triage:
            t = final_state.triage
            print(f"  Triage: intent={t.intent} urgency={t.urgency.value} sentiment={t.sentiment.value}")
            print(f"          requires_account_data={t.requires_account_data}")
            print(f"          reasoning: {t.reasoning}")

        if final_state.resolution:
            r = final_state.resolution
            print(f"  Resolution attempt (confidence={r.confidence}, sufficient={r.is_sufficient}):")
            print(f"    {r.answer}")
            print(f"    Sources: {[s.source for s in r.sources_used]}")

        if final_state.escalation:
            e = final_state.escalation
            print(f"  ESCALATED to {e.suggested_team} (priority={e.priority.value})")
            print(f"    Reason: {e.escalation_reason}")
            print(f"    Context summary: {e.context_summary}")
            print(f"    Customer sentiment note: {e.customer_sentiment_note}")

        print()


if __name__ == "__main__":
    asyncio.run(run_demo())
