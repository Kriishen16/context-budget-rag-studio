from __future__ import annotations

import time
from typing import Literal
from pydantic import BaseModel, Field

from app.config import ContextBudgetConfig
from app.context_budget import ChatTurn, ContextAllocation, build_context_window
from app.retriever import PolicyRetriever


RouteTier = Literal[
    "tier-1-reasoning",
    "tier-2-fast",
    "tier-3-deterministic",
]


class RoutingPolicyConfig(BaseModel):
    """Runtime constraints controlling model tier selection and fallbacks."""

    latency_budget_ms: int = Field(default=900, ge=50, le=10000)
    cost_mode: Literal["balanced", "low_cost"] = "balanced"
    simulate_primary_outage: bool = False
    has_external_llm_key: bool = False


class AssistantResponse(BaseModel):
    """Structured response returned to the UX layer."""

    answer: str
    route_tier: RouteTier
    fallback_triggered: bool
    fallback_reason: str
    estimated_cost_usd: float
    latency_ms: float
    cited_policy_ids: list[str]
    allocation: ContextAllocation


DEFAULT_SYSTEM_PROMPT = (
    "You are a Fintech Product & Policy Assistant. Answer clearly using only "
    "verified policy documents. Cite policy IDs (e.g., POL-001). Never disclose "
    "internal SAR or confidential investigation workflows."
)


def select_route_tier(policy: RoutingPolicyConfig) -> tuple[RouteTier, bool, str]:
    """Choose the execution tier based on latency, cost, and provider health."""
    if not policy.has_external_llm_key:
        if policy.simulate_primary_outage:
            return (
                "tier-3-deterministic",
                True,
                "Primary provider outage simulated; fell back to deterministic policy synthesis.",
            )
        if policy.latency_budget_ms < 250:
            return (
                "tier-3-deterministic",
                True,
                f"Strict latency budget ({policy.latency_budget_ms} ms < 250 ms) bypassed LLM call.",
            )
        return (
            "tier-3-deterministic",
            True,
            "No external LLM API key configured; running local grounded policy synthesis.",
        )

    if policy.simulate_primary_outage:
        if policy.latency_budget_ms < 400 or policy.cost_mode == "low_cost":
            return (
                "tier-3-deterministic",
                True,
                "Primary provider outage + strict constraint triggered deterministic fallback.",
            )
        return (
            "tier-2-fast",
            True,
            "Primary reasoning model unavailable; failed over to low-latency compact model.",
        )

    if policy.cost_mode == "low_cost":
        return (
            "tier-2-fast",
            True,
            "Low-cost routing mode enabled; routed to compact model.",
        )

    if policy.latency_budget_ms < 600:
        return (
            "tier-2-fast",
            True,
            f"Latency budget ({policy.latency_budget_ms} ms < 600 ms) triggered fast-tier fallback.",
        )

    return ("tier-1-reasoning", False, "Primary reasoning tier within latency and cost thresholds.")


def _synthesize_grounded_answer(
    query: str,
    allocation: ContextAllocation,
    tier: RouteTier,
) -> str:
    """Produce a clear, grounded response from budgeted policy chunks."""
    if not allocation.included_policies:
        return (
            "No policy document fit within the current retrieval token budget. "
            "Try increasing the retrieval budget or rephrasing your question."
        )

    top = allocation.included_policies[0]
    supporting = allocation.included_policies[1:]

    lines = [
        f"**Grounded Policy Guidance ({top.doc.doc_id} — {top.doc.title}):**",
        top.doc.content,
    ]

    if supporting and tier != "tier-3-deterministic":
        extra_refs = ", ".join(
            f"{item.doc.doc_id} ({item.doc.title})" for item in supporting
        )
        lines.append(f"\n**Related Policy Context:** {extra_refs}.")
    elif supporting:
        extra_ids = ", ".join(item.doc.doc_id for item in supporting)
        lines.append(f"\n*Additional budgeted references: {extra_ids}.*")

    if allocation.truncated_layers:
        trimmed = ", ".join(allocation.truncated_layers)
        lines.append(
            f"\n*Context Note: Budget cap trimmed `{trimmed}` layer(s) to preserve latency.*"
        )

    return "\n".join(lines)


def run_product_assistant(
    query: str,
    history: list[ChatTurn],
    retriever: PolicyRetriever,
    budget_config: ContextBudgetConfig,
    routing_config: RoutingPolicyConfig,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> AssistantResponse:
    """End-to-end execution: retrieve -> budget context -> route -> synthesize."""
    t0 = time.perf_counter()

    candidates = retriever.retrieve(query=query, top_k=3)
    allocation = build_context_window(
        system_prompt=system_prompt,
        history=history,
        retrieved_policies=candidates,
        config=budget_config,
    )
    tier, fallback_triggered, reason = select_route_tier(routing_config)
    answer = _synthesize_grounded_answer(query=query, allocation=allocation, tier=tier)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    # Approximate per-request cost by tier and total input tokens
    rate_per_1k = {
        "tier-1-reasoning": 0.0030,
        "tier-2-fast": 0.0004,
        "tier-3-deterministic": 0.0000,
    }[tier]
    est_cost = round((allocation.total_tokens / 1000.0) * rate_per_1k, 6)

    return AssistantResponse(
        answer=answer,
        route_tier=tier,
        fallback_triggered=fallback_triggered,
        fallback_reason=reason,
        estimated_cost_usd=est_cost,
        latency_ms=elapsed_ms,
        cited_policy_ids=[p.doc.doc_id for p in allocation.included_policies],
        allocation=allocation,
    )
