"""
Simulated backend for a ticketing/CRM system.

In a real deployment this would call out to Zendesk, Freshdesk, Salesforce
Service Cloud, or an internal ticketing API. Here it's an in-memory store
seeded with realistic data so the MCP server has something genuine to
read and write -- the point of this module is to demonstrate the
*integration boundary*, which is what changes in a real client engagement,
not the storage mechanism itself.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

_TICKET_HISTORY: dict[str, list[dict[str, Any]]] = {
    "cust-1001": [
        {
            "ticket_id": "T-9001",
            "subject": "Billing charged twice last month",
            "status": "resolved",
            "resolved_at": (datetime.now(timezone.utc) - timedelta(days=40)).isoformat(),
            "resolution_notes": "Duplicate charge confirmed, refunded manually by Billing team.",
        },
        {
            "ticket_id": "T-9002",
            "subject": "2FA backup codes not working",
            "status": "escalated",
            "resolved_at": None,
            "resolution_notes": "Escalated to Security for identity verification.",
        },
    ],
    "cust-1002": [],
}

_CREATED_ESCALATIONS: list[dict[str, Any]] = []


def lookup_ticket_history(customer_id: str) -> list[dict[str, Any]]:
    """Return prior ticket history for a customer, most recent first."""
    return _TICKET_HISTORY.get(customer_id, [])


def create_escalation_ticket(
    ticket_id: str,
    suggested_team: str,
    priority: str,
    context_summary: str,
) -> dict[str, Any]:
    """Create an escalation record and return the created entry with an assigned ID."""
    record = {
        "escalation_id": f"ESC-{1000 + len(_CREATED_ESCALATIONS) + 1}",
        "source_ticket_id": ticket_id,
        "suggested_team": suggested_team,
        "priority": priority,
        "context_summary": context_summary,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "open",
    }
    _CREATED_ESCALATIONS.append(record)
    return record


def list_created_escalations() -> list[dict[str, Any]]:
    """Return all escalations created during this process's lifetime (demo/debug use)."""
    return list(_CREATED_ESCALATIONS)
