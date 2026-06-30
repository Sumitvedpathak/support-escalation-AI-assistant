# AI Support Escalation Assistant

A multi-agent support automation system that triages incoming customer tickets, attempts to resolve them against a knowledge base using RAG, and escalates to the right human team with full context when it can't — or shouldn't — resolve them itself.

Built to demonstrate a production-grade pattern for AI-assisted support: not a single chatbot wrapper, but an orchestrated pipeline with explicit decision logic, deterministic safety rails, and a real integration boundary to backend systems via the Model Context Protocol (MCP).

## Why this exists

Most "AI support bot" demos are a single LLM call with a system prompt. That's fine for a toy, but it breaks down on the questions that actually matter in production: *when should the AI defer to a human, and how does a human agent get enough context to act on a handoff without re-reading the entire conversation?*

This project treats that as the central design problem rather than an afterthought. The escalation decision is split into two layers: an LLM judgment call (does the answer agent believe its own response is sufficient?) and a deterministic policy override (is this topic — e.g. lost 2FA backup codes, a disputed-charge deletion — flagged as always requiring a human, regardless of how confident the model sounds?). That second layer exists because in real support operations, certain categories of request (identity verification, security issues, billing disputes) should never be auto-resolved by an LLM no matter how plausible its answer looks, and that's a constraint worth encoding in code, not just in a prompt.

## Architecture

```
                    ┌─────────────┐
   Ticket in  ───▶  │   Triage    │   classifies intent, urgency,
                    │   Agent     │   sentiment, and whether account
                    └──────┬──────┘   history will likely be needed
                           │
                           ▼
                    ┌─────────────┐
                    │   Answer    │   RAG-grounded resolution attempt
                    │   Agent     │   against the knowledge base, with
                    └──────┬──────┘   a deterministic policy override
                           │
                  ┌────────┴────────┐
                  │                 │
          sufficient?         insufficient or
                  │            policy-flagged
                  ▼                 ▼
                 END         ┌─────────────┐
                              │ Escalation  │   pulls prior ticket history
                              │   Agent     │   via MCP, drafts a handoff
                              └──────┬──────┘   summary, files it via MCP
                                     │
                                     ▼
                              ┌─────────────┐
                              │ MCP Server  │   lookup_ticket_history
                              │  (CRM/      │   create_escalation_ticket
                              │  ticketing) │
                              └─────────────┘
```

The graph is built with **LangGraph**, chosen over a higher-abstraction framework like CrewAI because the routing logic here is a small, auditable state machine — exactly the case where explicit graph control flow is easier to reason about, test, and extend than implicit agent-to-agent delegation.

The **MCP server** is a real, standalone Model Context Protocol server (using the official `mcp` Python SDK) exposing two tools — `lookup_ticket_history` and `create_escalation_ticket` — over stdio. The escalation agent connects to it as an MCP client, the same way Claude Desktop or any other MCP-compatible runtime would. This is a deliberate architectural choice: the agent layer never imports the CRM backend directly, so swapping the underlying ticketing system (Zendesk, Salesforce Service Cloud, an internal system) means changing only the MCP server's implementation, not the agent code that calls it.

## What's genuinely real vs. simulated

Being upfront about this, since it matters for evaluating the project honestly:

- **Real**: the LangGraph orchestration, the RAG retrieval logic, the MCP server/client protocol implementation (a real subprocess, a real stdio handshake, real tool schemas), the deterministic policy-override design, and the test suite.
- **Simulated**: the CRM/ticketing backend is an in-memory mock (`app/mcp_server/crm_backend.py`) seeded with sample data, standing in for a real system like Zendesk or Salesforce. In a client engagement, this file is what gets replaced with real API calls — the MCP server and everything above it stays the same.
- **Embeddings**: uses a local TF-IDF vectorizer (scikit-learn) rather than a neural embedding model, specifically to avoid a brittle external model-weight download at runtime — a real failure mode in locked-down environments like corporate proxies or air-gapped client infrastructure. The `KnowledgeBase` interface is provider-agnostic, so swapping in Voyage/OpenAI/Anthropic embeddings plus a managed store like Pinecone is a localized change to `app/rag/retriever.py`, not a rewrite.

## Tech stack

Python · LangGraph · Anthropic Claude API (claude-sonnet-4-5) · Model Context Protocol (MCP) · ChromaDB · scikit-learn · FastAPI · Pydantic · pytest

## Project structure

```
app/
  models/schemas.py        Pydantic models for the full ticket lifecycle
  rag/retriever.py         Knowledge base ingestion + retrieval (TF-IDF + Chroma)
  agents/
    triage_agent.py        Classifies incoming tickets
    answer_agent.py         RAG-grounded resolution attempt + policy override
    escalation_agent.py    MCP-backed handoff drafting and filing
    graph.py                LangGraph wiring and routing logic
    mcp_client.py           MCP client used by the escalation agent
    json_utils.py            Robust JSON extraction from LLM responses
  mcp_server/
    server.py               The MCP server (real, standalone, stdio transport)
    crm_backend.py          Mock CRM/ticketing backend (swap point for real systems)
  api/main.py               FastAPI endpoint exposing the pipeline over HTTP
data/knowledge_base/        Sample support knowledge base articles
tests/                      Unit + integration tests (11 passing, no API key required
                             for 9 of them; 2 graph integration tests mock the LLM but
                             exercise the real MCP server subprocess)
demo.py                      Runs 3 representative tickets through the full pipeline
```

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env   # add your ANTHROPIC_API_KEY

# Run the test suite (no API key needed for most tests)
pytest tests/ -v

# Run the demo script (requires a real API key)
python demo.py

# Or run the API server
uvicorn app.api.main:app --reload
# then: POST /tickets/process with {ticket_id, customer_id, subject, message}
```

## Design decisions worth highlighting

**Why a deterministic override instead of trusting the LLM's own confidence score?** Confidence scores from LLMs are useful signal but not a safety guarantee — a model can be "confident" about an answer to a question it shouldn't be answering at all (e.g. disabling 2FA). Encoding certain categories as always-escalate at the data layer (a metadata flag on the KB article itself) means the safety property holds regardless of prompt drift, model updates, or an unusually persuasive customer message.

**Why FastAPI as the front door rather than a notebook or CLI-only demo?** A REST endpoint is what actually gets integrated into a real support stack (a help desk widget, a ticketing system webhook, an internal tool). Shipping it this way from the start avoids the common gap between "working prototype" and "thing a team can actually plug into their stack."

**Why split triage and answer into separate agents instead of one combined prompt?** Separating classification from resolution-attempt makes each step independently testable and inspectable — you can verify the triage agent's classification accuracy without it being entangled with answer quality, and the urgency/sentiment output from triage feeds directly into the escalation priority without re-deriving it.

---

Built by [Sumit Vedpathak](https://www.linkedin.com/in/sumitvedpathak/) — Solution Architect, 18+ years in the Microsoft ecosystem, AI/LLM integration (LangChain, RAG, MCP) and .NET/cloud architecture. [GitHub](https://github.com/Sumitvedpathak) · [Medium](https://medium.com/@sumitvedpathak)
