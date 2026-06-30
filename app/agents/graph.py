"""
LangGraph pipeline definition.

Graph shape:

    START -> triage -> answer -> [conditional] -> END (auto-resolved)
                                       |
                                       v
                                  escalation -> END

The routing decision after `answer` is purely deterministic based on
ResolutionAttempt.is_sufficient, which itself already folds in both the
LLM's own confidence judgment and the deterministic KB escalation-policy
flag set in answer_agent.py. This keeps the graph's control flow legible:
one boolean decides the fork, and *why* that boolean is true or false is
fully traceable in the ticket state for debugging/auditing.
"""
from __future__ import annotations

from langgraph.graph import StateGraph, START, END

from app.agents.triage_agent import triage_node
from app.agents.answer_agent import answer_node
from app.agents.escalation_agent import escalation_node
from app.models.schemas import TicketState


def _route_after_answer(state: TicketState) -> str:
    if state.resolution and state.resolution.is_sufficient:
        return "end"
    return "escalate"


def build_graph():
    graph = StateGraph(TicketState)

    graph.add_node("triage", triage_node)
    graph.add_node("answer", answer_node)
    graph.add_node("escalation", escalation_node)

    graph.add_edge(START, "triage")
    graph.add_edge("triage", "answer")
    graph.add_conditional_edges(
        "answer",
        _route_after_answer,
        {"end": END, "escalate": "escalation"},
    )
    graph.add_edge("escalation", END)

    return graph.compile()


_compiled_graph = None


def get_graph():
    """Lazily compile and cache the graph (compilation is not free)."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph
