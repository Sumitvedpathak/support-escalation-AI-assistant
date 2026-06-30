"""
Unit tests for the RAG knowledge base layer. These run with no API key
and no network access, validating the retrieval and policy-flag logic
that the agents depend on.
"""
import pytest

from app.rag.retriever import KnowledgeBase


@pytest.fixture
def kb():
    instance = KnowledgeBase()
    instance.ingest(force=True)
    return instance


def test_ingest_loads_all_articles(kb):
    assert kb._collection.count() == 8


def test_search_returns_relevant_billing_article(kb):
    results = kb.search("I was charged twice this month", top_k=1)
    assert len(results) == 1
    assert "Billing" in results[0].source


def test_search_returns_relevant_2fa_article(kb):
    results = kb.search("I lost my 2FA backup codes and can't log in", top_k=1)
    assert len(results) == 1
    assert "Two-Factor" in results[0].source


def test_2fa_article_flagged_for_escalation(kb):
    results = kb.search("lost 2FA backup codes", top_k=1)
    assert kb.requires_escalation_flag(results[0].source) is True


def test_billing_cycle_article_not_flagged_for_escalation(kb):
    results = kb.search("when is my invoice due", top_k=1)
    assert kb.requires_escalation_flag(results[0].source) is False


def test_account_deletion_article_flagged_for_escalation(kb):
    results = kb.search("I want to delete my account and dispute a charge", top_k=1)
    assert kb.requires_escalation_flag(results[0].source) is True
