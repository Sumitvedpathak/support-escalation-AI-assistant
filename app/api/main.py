"""
FastAPI front door for the AI Support Escalation Assistant.

Exposes a single primary endpoint that runs an incoming ticket through
the full LangGraph pipeline (triage -> RAG answer -> conditional
escalation via MCP) and returns the final state.
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.agents.graph import get_graph
from app.models.schemas import IncomingTicket, TicketState

app = FastAPI(
    title="AI Support Escalation Assistant",
    description=(
        "Multi-agent (LangGraph) support pipeline: triages incoming tickets, "
        "attempts RAG-grounded resolution, and escalates to a human team via "
        "an MCP-exposed CRM integration when needed."
    ),
    version="0.1.0",
)


class ProcessTicketRequest(BaseModel):
    ticket_id: str
    customer_id: str
    subject: str
    message: str


@app.post("/tickets/process", response_model=None)
async def process_ticket(payload: ProcessTicketRequest) -> dict:
    """Run an incoming ticket through the full triage -> answer -> escalation pipeline."""
    graph = get_graph()
    initial_state = TicketState(ticket=IncomingTicket(**payload.model_dump()))

    try:
        result = await graph.ainvoke(initial_state)
    except Exception as exc:  # noqa: BLE001 - surface pipeline errors to the demo caller
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # LangGraph returns a dict-like state when the schema is a Pydantic model;
    # normalize back to our schema for a clean response shape.
    final_state = TicketState.model_validate(result)
    return final_state.model_dump(mode="json")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
