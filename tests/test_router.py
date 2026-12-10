from pathlib import Path

from app.config import ContextBudgetConfig
from app.retriever import PolicyRetriever
from app.router import RoutingPolicyConfig, run_product_assistant, select_route_tier
from app.telemetry import TelemetryEvent, load_telemetry_events, log_telemetry_event


def test_tier_selection_respects_latency_and_outage() -> None:
    primary_cfg = RoutingPolicyConfig(
        latency_budget_ms=900,
        cost_mode="balanced",
        simulate_primary_outage=False,
        has_external_llm_key=True,
    )
    tier, fallback, _ = select_route_tier(primary_cfg)
    assert tier == "tier-1-reasoning"
    assert fallback is False

    tight_latency_cfg = RoutingPolicyConfig(
        latency_budget_ms=450,
        cost_mode="balanced",
        simulate_primary_outage=False,
        has_external_llm_key=True,
    )
    tier_fast, fallback_fast, _ = select_route_tier(tight_latency_cfg)
    assert tier_fast == "tier-2-fast"
    assert fallback_fast is True

    offline_cfg = RoutingPolicyConfig(
        latency_budget_ms=900,
        cost_mode="balanced",
        simulate_primary_outage=False,
        has_external_llm_key=False,
    )
    tier_det, fallback_det, _ = select_route_tier(offline_cfg)
    assert tier_det == "tier-3-deterministic"
    assert fallback_det is True


def test_end_to_end_assistant_cites_matching_policy() -> None:
    retriever = PolicyRetriever.from_json()
    res = run_product_assistant(
        query="What is the instant cross-border transfer limit in MYR?",
        history=[],
        retriever=retriever,
        budget_config=ContextBudgetConfig(),
        routing_config=RoutingPolicyConfig(),
    )
    assert "POL-001" in res.cited_policy_ids
    assert "50,000 MYR" in res.answer


def test_telemetry_roundtrip(tmp_path: Path) -> None:
    log_file = tmp_path / "telemetry.jsonl"
    event = TelemetryEvent(
        timestamp_utc="2026-12-10T07:30:00+00:00",
        query="What is the transfer limit?",
        route_tier="tier-3-deterministic",
        fallback_triggered=True,
        fallback_reason="Local deterministic mode",
        total_tokens=180,
        latency_ms=2.1,
        cited_policy_ids=["POL-001"],
        feedback_label="helpful",
        feedback_note="Clear citation",
    )
    log_telemetry_event(event, path=log_file)
    loaded = load_telemetry_events(path=log_file)
    assert len(loaded) == 1
    assert loaded[0].cited_policy_ids == ["POL-001"]
    assert loaded[0].feedback_label == "helpful"
