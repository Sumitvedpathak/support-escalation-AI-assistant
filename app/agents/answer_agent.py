"""
Answer agent: attempts to resolve the ticket using the RAG knowledge base.
Explicitly reasons about whether its own answer is sufficient, and checks
whether the retrieved source is flagged as escalation-required policy
content (e.g. 2FA recovery, disputed-charge deletions) -- in which case it
defers to a human regardless of how confident the answer sounds.
"""
from __future__ import annotations
import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from app.models.schemas import TicketState, ResolutionAttempt, TicketStatus
from app.rag.retriever import get_knowledge_base
from app.agents.json_utils import extract_json

_SYSTEM_PROMPT = """You are a support answer agent. You're given a customer's question \
and relevant knowledge base passages. Draft a helpful, accurate answer grounded ONLY in \
the provided passages -- never invent policy details not present in the sources.

Respond ONLY with valid JSON matching this schema, no other text:

{
  "answer": "the drafted response to the customer",
  "confidence": 0.0-1.0,
  "is_sufficient": true|false
}

Set is_sufficient to false if the passages don't fully cover the question, if the \
question requires account-specific data you don't have, or if the situation seems \
to need human judgment (e.g. disputes, security/identity verification, policy exceptions).
"""
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")


def answer_node(state: TicketState, llm: ChatOpenAI | None = None) -> TicketState:
    """LangGraph node: attempt a RAG-grounded resolution."""
    # llm = llm or ChatAnthropic(model="claude-sonnet-4-5", temperature=0)
    llm = llm or ChatOpenAI(model_name="gpt-4o-mini", temperature=0, api_key=api_key)
    kb = get_knowledge_base()

    query = f"{state.ticket.subject} {state.ticket.message}"
    passages = kb.search(query, top_k=3)

    # If the single most relevant source is policy-flagged as requiring
    # escalation, we short-circuit before even asking the LLM to draft —
    # this is a deterministic safety rail, not a model judgment call.
    forced_escalation = bool(passages) and kb.requires_escalation_flag(passages[0].source)

    passages_text = "\n\n".join(f"[{p.source}] {p.content}" for p in passages)
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Customer question:\n{state.ticket.subject}\n{state.ticket.message}\n\n"
                f"Knowledge base passages:\n{passages_text}"
            )
        ),
    ]
    response = llm.invoke(messages)
    parsed = extract_json(response.content)

    state.resolution = ResolutionAttempt(
        answer=parsed["answer"],
        sources_used=passages,
        confidence=parsed["confidence"],
        is_sufficient=parsed["is_sufficient"] and not forced_escalation,
    )

    if state.resolution.is_sufficient:
        state.status = TicketStatus.AUTO_RESOLVED

    return state
