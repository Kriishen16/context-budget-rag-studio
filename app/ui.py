from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from app.config import ContextBudgetConfig
from app.context_budget import ChatTurn
from app.retriever import PolicyRetriever
from app.router import (
    DEFAULT_SYSTEM_PROMPT,
    AssistantResponse,
    RoutingPolicyConfig,
    run_product_assistant,
)
from app.telemetry import (
    TelemetryEvent,
    load_telemetry_events,
    log_telemetry_event,
    make_timestamp_utc,
)


st.set_page_config(
    page_title="Context-Budget RAG Studio",
    page_icon="🧭",
    layout="wide",
)


@st.cache_resource
def get_retriever() -> PolicyRetriever:
    return PolicyRetriever.from_json()


def init_state() -> None:
    if "history" not in st.session_state:
        st.session_state.history = []  # list[ChatTurn]
    if "last_result" not in st.session_state:
        st.session_state.last_result = None  # AssistantResponse | None
    if "last_query" not in st.session_state:
        st.session_state.last_query = ""
    if "feedback_saved_count" not in st.session_state:
        st.session_state.feedback_saved_count = 0


def render_sidebar() -> tuple[ContextBudgetConfig, RoutingPolicyConfig, str]:
    st.sidebar.header("Context Window Budget")
    max_ctx = st.sidebar.slider("Max Context Tokens", 200, 2400, 900, step=50)
    sys_b = st.sidebar.slider("System Prompt Budget", 50, 600, 220, step=20)
    mem_b = st.sidebar.slider("Memory Budget", 0, 800, 240, step=20)
    ret_b = st.sidebar.slider("Retrieval Budget", 60, 1200, 440, step=20)

    budget_cfg = ContextBudgetConfig(
        max_context_tokens=max_ctx,
        system_budget_tokens=sys_b,
        memory_budget_tokens=mem_b,
        retrieval_budget_tokens=ret_b,
    )

    st.sidebar.header("Fallback & Routing Policy")
    latency_ms = st.sidebar.slider("Target Latency Budget (ms)", 100, 2000, 900, step=50)
    cost_mode = st.sidebar.selectbox("Cost Mode", ["balanced", "low_cost"])
    simulate_outage = st.sidebar.checkbox("Simulate Primary Tier Outage", value=False)
    has_key = st.sidebar.checkbox("External LLM API Key Active", value=False)

    routing_cfg = RoutingPolicyConfig(
        latency_budget_ms=latency_ms,
        cost_mode=cost_mode,
        simulate_primary_outage=simulate_outage,
        has_external_llm_key=has_key,
    )

    st.sidebar.header("System Prompt")
    system_prompt = st.sidebar.text_area(
        "System Instructions",
        value=DEFAULT_SYSTEM_PROMPT,
        height=110,
    )

    if st.sidebar.button("Clear Conversation History"):
        st.session_state.history = []
        st.session_state.last_result = None
        st.session_state.last_query = ""
        st.rerun()

    return budget_cfg, routing_cfg, system_prompt


def main() -> None:
    init_state()
    retriever = get_retriever()
    budget_cfg, routing_cfg, system_prompt = render_sidebar()

    st.title("Context-Budget RAG Studio")
    st.caption(
        "AI Product UX sandbox for context window budgeting, latency/cost fallback routing, "
        "and user feedback telemetry."
    )

    sample_queries = [
        "What is the instant cross-border transfer limit in MYR and when does standard settlement apply?",
        "Why is an account temporarily frozen during compliance review and how long does it take?",
        "How do I report a card dispute and get provisional credit?",
        "What weekend FX fee applies for multi-currency conversion?",
    ]

    st.markdown("**Try a sample policy query:**")
    sample_cols = st.columns(2)
    selected_sample = ""
    for idx, q in enumerate(sample_queries):
        with sample_cols[idx % 2]:
            if st.button(q, key=f"sample_{idx}", use_container_width=True):
                selected_sample = q

    with st.form("query_form", clear_on_submit=False):
        user_query = st.text_input(
            "Ask a product or policy question",
            value=selected_sample,
            placeholder="e.g., What is the transfer limit over 24 hours?",
        )
        submitted = st.form_submit_button("Run Assistant", type="primary")

    active_query = user_query.strip() if submitted else selected_sample.strip()

    if active_query:
        result: AssistantResponse = run_product_assistant(
            query=active_query,
            history=st.session_state.history,
            retriever=retriever,
            budget_config=budget_cfg,
            routing_config=routing_cfg,
            system_prompt=system_prompt,
        )
        st.session_state.history.append(ChatTurn(role="user", content=active_query))
        st.session_state.history.append(ChatTurn(role="assistant", content=result.answer))
        st.session_state.last_result = result
        st.session_state.last_query = active_query

    res: AssistantResponse | None = st.session_state.last_result
    if res is not None:
        st.divider()
        left_col, right_col = st.columns([1.4, 1.0])

        with left_col:
            st.subheader("Assistant Response")
            st.markdown(res.answer)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Route Tier", res.route_tier)
            m2.metric("Fallback", "Yes" if res.fallback_triggered else "No")
            m3.metric("Total Tokens", res.allocation.total_tokens)
            m4.metric("Est. Cost (USD)", f"${res.estimated_cost_usd:.6f}")

            st.info(f"**Routing Reason:** {res.fallback_reason}")

            st.markdown("**User Feedback & Iteration Loop**")
            with st.form("feedback_form"):
                fb_label = st.radio(
                    "Was this response helpful?",
                    options=["helpful", "needs_review"],
                    horizontal=True,
                )
                fb_note = st.text_input(
                    "Optional feedback note (e.g., missing nuance, wrong policy, clear answer)",
                    placeholder="e.g., Clearly cited POL-001 and 24-hour window",
                )
                save_fb = st.form_submit_button("Submit Feedback")
                if save_fb:
                    event = TelemetryEvent(
                        timestamp_utc=make_timestamp_utc(),
                        query=st.session_state.last_query,
                        route_tier=res.route_tier,
                        fallback_triggered=res.fallback_triggered,
                        fallback_reason=res.fallback_reason,
                        total_tokens=res.allocation.total_tokens,
                        latency_ms=res.latency_ms,
                        cited_policy_ids=res.cited_policy_ids,
                        feedback_label=fb_label,  # type: ignore[arg-type]
                        feedback_note=fb_note.strip(),
                    )
                    log_telemetry_event(event)
                    st.session_state.feedback_saved_count += 1
                    st.success("Feedback logged to local telemetry.")

        with right_col:
            st.subheader("Context Budget Inspector")
            alloc = res.allocation
            st.write(
                f"- **System:** `{alloc.system_tokens}` tokens\n"
                f"- **Memory:** `{alloc.memory_tokens}` tokens\n"
                f"- **Retrieval:** `{alloc.retrieval_tokens}` tokens\n"
                f"- **Total Used:** `{alloc.total_tokens}` / `{budget_cfg.max_context_tokens}`"
            )

            if alloc.included_policies:
                st.markdown("**Included Policy Chunks:**")
                for pol in alloc.included_policies:
                    st.write(
                        f"- `{pol.doc.doc_id}` ({pol.doc.title}) — score `{pol.score}`, `{pol.tokens}` tok"
                    )

            if alloc.dropped_policy_ids:
                st.warning(
                    f"Dropped due to retrieval budget: `{', '.join(alloc.dropped_policy_ids)}`"
                )

            if alloc.truncated_layers:
                st.caption(f"Truncated layers: `{', '.join(alloc.truncated_layers)}`")

    st.divider()
    st.subheader("Telemetry Summary")
    events = load_telemetry_events()
    if not events:
        st.caption("No feedback events logged yet. Submit feedback above to populate telemetry.")
    else:
        total_events = len(events)
        helpful_count = sum(1 for e in events if e.feedback_label == "helpful")
        fallback_count = sum(1 for e in events if e.fallback_triggered)
        avg_tokens = round(sum(e.total_tokens for e in events) / total_events, 1)

        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Logged Events", total_events)
        t2.metric("Helpful Rate", f"{(helpful_count / total_events) * 100:.0f}%")
        t3.metric("Fallback Rate", f"{(fallback_count / total_events) * 100:.0f}%")
        t4.metric("Avg Context Tokens", avg_tokens)


if __name__ == "__main__":
    main()
