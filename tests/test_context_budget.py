from app.config import ContextBudgetConfig
from app.context_budget import ChatTurn, build_context_window
from app.retriever import PolicyDoc, RetrievedPolicy


def _sample_policies() -> list[RetrievedPolicy]:
    docs = [
        PolicyDoc(
            doc_id="POL-001",
            title="Transfer Limits",
            category="Payments",
            priority=1,
            content="Standard accounts can send up to 50,000 MYR per 24 hours via instant rails.",
        ),
        PolicyDoc(
            doc_id="POL-002",
            title="Account Freeze",
            category="Risk",
            priority=1,
            content="Outbound holds are reviewed within 24 hours for standard documentation.",
        ),
    ]
    return [
        RetrievedPolicy(doc=docs[0], score=3.75, tokens=26),
        RetrievedPolicy(doc=docs[1], score=2.75, tokens=35),
    ]


def test_budget_drops_excess_policy_when_retrieval_tight() -> None:
    cfg = ContextBudgetConfig(
        max_context_tokens=300,
        system_budget_tokens=100,
        memory_budget_tokens=100,
        retrieval_budget_tokens=50,  # Fits POL-001 (26 tok), drops POL-002 (35 tok)
    )
    alloc = build_context_window(
        system_prompt="Follow policy strictly.",
        history=[],
        retrieved_policies=_sample_policies(),
        config=cfg,
    )
    assert [p.doc.doc_id for p in alloc.included_policies] == ["POL-001"]
    assert alloc.dropped_policy_ids == ["POL-002"]
    assert "retrieval" in alloc.truncated_layers


def test_memory_keeps_most_recent_turns() -> None:
    cfg = ContextBudgetConfig(
        max_context_tokens=400,
        system_budget_tokens=80,
        memory_budget_tokens=22,
        retrieval_budget_tokens=150,
    )
    history = [
        ChatTurn(role="user", content="First very old question about fees and limits."),
        ChatTurn(role="assistant", content="First old answer explaining variable FX rates."),
        ChatTurn(role="user", content="Latest short question?"),
    ]
    alloc = build_context_window(
        system_prompt="Be concise.",
        history=history,
        retrieved_policies=_sample_policies(),
        config=cfg,
    )
    assert "Latest short question?" in alloc.memory_text
    assert "First very old question" not in alloc.memory_text
    assert "memory" in alloc.truncated_layers


def test_normalized_shares_never_exceed_max_context() -> None:
    cfg = ContextBudgetConfig(
        max_context_tokens=300,
        system_budget_tokens=200,
        memory_budget_tokens=200,
        retrieval_budget_tokens=200,
    )
    shares = cfg.normalized_shares()
    assert sum(shares.values()) <= 300
