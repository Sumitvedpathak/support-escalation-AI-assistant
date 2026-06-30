"""
Core data models for the AI Support Escalation Assistant.

These models define the shape of data as it flows through the LangGraph
pipeline: a raw ticket enters, gets triaged, optionally resolved via RAG,
and either closed or escalated with a structured handoff summary.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class Urgency(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    FRUSTRATED = "frustrated"


class TicketStatus(str, Enum):
    RECEIVED = "received"
    TRIAGED = "triaged"
    AUTO_RESOLVED = "auto_resolved"
    ESCALATED = "escalated"


class IncomingTicket(BaseModel):
    """A raw support request as it arrives in the system."""
    ticket_id: str
    customer_id: str
    subject: str
    message: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TriageResult(BaseModel):
    """Output of the triage agent: classification of the incoming ticket."""
    intent: str = Field(description="Short label for what the customer wants, e.g. 'billing_dispute'")
    urgency: Urgency
    sentiment: Sentiment
    requires_account_data: bool = Field(
        description="Whether resolving this likely requires looking up account/ticket history"
    )
    reasoning: str = Field(description="Brief rationale for the classification")


class RetrievedPassage(BaseModel):
    """A single chunk retrieved from the knowledge base during RAG lookup."""
    source: str
    content: str
    relevance_score: float


class ResolutionAttempt(BaseModel):
    """Output of the answer agent: an attempted RAG-grounded resolution."""
    answer: str
    sources_used: list[RetrievedPassage]
    confidence: float = Field(ge=0.0, le=1.0)
    is_sufficient: bool = Field(
        description="Whether the answer agent believes this fully resolves the ticket"
    )


class EscalationSummary(BaseModel):
    """Structured handoff package generated when a ticket needs a human."""
    ticket_id: str
    escalation_reason: str
    priority: Urgency
    suggested_team: str
    context_summary: str = Field(description="Condensed history for the human agent to read in <30s")
    attempted_resolution: Optional[str] = None
    customer_sentiment_note: str


class TicketState(BaseModel):
    """
    The full state object threaded through the LangGraph pipeline.
    Each node reads and updates this as the ticket moves through the graph.
    """
    ticket: IncomingTicket
    status: TicketStatus = TicketStatus.RECEIVED
    triage: Optional[TriageResult] = None
    resolution: Optional[ResolutionAttempt] = None
    escalation: Optional[EscalationSummary] = None
