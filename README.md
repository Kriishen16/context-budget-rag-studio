# Context-Budget RAG Studio

An interactive AI product engineering sandbox demonstrating context window token budgeting, latency- and cost-aware fallback routing, grounded policy retrieval, and user feedback telemetry.

## UI Overview

![Context-Budget RAG Studio UI](assets/ui-overview.png)

## Why This Project Exists

- **Context Window Budgeter:** Allocates tokens across System Prompt, Conversation Memory, and Retrieved Policy Chunks, clipping or dropping lower-priority items when budgets tighten.
- **Latency- & Cost-Aware Fallback Router:** Routes queries across tier-1-reasoning, tier-2-fast, and tier-3-deterministic based on latency budgets, cost mode, simulated outages, and API key availability.
- **Grounded Policy Retriever:** Scores and validates structured Fintech/Product policy records in data/policies.json with Pydantic.
- **UX Telemetry & Feedback Loop:** Logs routing decisions, token counts, and helpful / needs_review user feedback to data/telemetry.jsonl.

## Quickstart

1. Create and activate a virtual environment: python -m venv .venv and .\.venv\Scripts\Activate.ps1
2. Install dependencies: pip install -r requirements.txt
3. Run tests: python -m pytest -v
4. Launch the UI: streamlit run app/ui.py
