"""
Triage agent: the first node in the pipeline. Classifies an incoming
ticket's intent, urgency, and sentiment using Claude, and flags whether
account-level context will likely be needed downstream.
"""
from __future__ import annotations
import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from app.models.schemas import TicketState, TriageResult, TicketStatus
from app.agents.json_utils import extract_json

_SYSTEM_PROMPT = """You are a support ticket triage classifier. Given a customer's \
support message, classify it precisely. Respond ONLY with valid JSON matching this \
schema, no other text:

{
  "intent": "short_snake_case_label",
  "urgency": "low|medium|high|critical",
  "sentiment": "positive|neutral|negative|frustrated",
  "requires_account_data": true|false,
  "reasoning": "one sentence explanation"
}

Guidance:
- urgency "critical" is reserved for account lockouts, security issues, or active billing disputes
- requires_account_data should be true if resolving this needs the customer's specific history \
(e.g. billing disputes, recurring issues, account-specific config) rather than general policy info
"""

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")


def triage_node(state: TicketState, llm: ChatOpenAI | None = None) -> TicketState:
    """LangGraph node: classify the incoming ticket."""
    llm = llm or ChatOpenAI(model_name="gpt-4o-mini", temperature=0, api_key=api_key)

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(
            content=f"Subject: {state.ticket.subject}\n\nMessage: {state.ticket.message}"
        ),
    ]
    response = llm.invoke(messages)
    parsed = extract_json(response.content)

    state.triage = TriageResult(**parsed)
    state.status = TicketStatus.TRIAGED
    return state
