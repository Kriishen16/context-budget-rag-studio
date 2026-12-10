from __future__ import annotations

from pydantic import BaseModel

from app.config import ContextBudgetConfig, estimate_tokens
from app.retriever import RetrievedPolicy


class ChatTurn(BaseModel):
    """Single conversation message."""

    role: str
    content: str


class ContextAllocation(BaseModel):
    """Result of fitting system prompt, memory, and retrieved docs into token budgets."""

    system_text: str
    system_tokens: int
    memory_text: str
    memory_tokens: int
    included_policies: list[RetrievedPolicy]
    dropped_policy_ids: list[str]
    retrieval_tokens: int
    total_tokens: int
    truncated_layers: list[str]


def _fit_text_to_budget(text: str, max_tokens: int) -> tuple[str, int, bool]:
    if max_tokens <= 0 or not text:
        return "", 0, bool(text and max_tokens <= 0)
    current_tokens = estimate_tokens(text)
    if current_tokens <= max_tokens:
        return text, current_tokens, False
    max_chars = max_tokens * 4
    clipped = text[:max_chars].rstrip() + "..."
    return clipped, estimate_tokens(clipped), True


def build_context_window(
    system_prompt: str,
    history: list[ChatTurn],
    retrieved_policies: list[RetrievedPolicy],
    config: ContextBudgetConfig,
) -> ContextAllocation:
    """Allocate tokens across system, conversation memory, and retrieved policy context."""
    shares = config.normalized_shares()
    truncated_layers: list[str] = []

    # 1. System prompt layer
    sys_text, sys_tokens, sys_trunc = _fit_text_to_budget(
        system_prompt.strip(), shares["system"]
    )
    if sys_trunc:
        truncated_layers.append("system")

    # 2. Memory layer (keep most recent turns first)
    mem_budget = shares["memory"]
    kept_lines: list[str] = []
    mem_tokens = 0
    mem_trunc = False

    for turn in reversed(history):
        line = f"{turn.role.upper()}: {turn.content.strip()}"
        line_tokens = estimate_tokens(line)
        if mem_tokens + line_tokens <= mem_budget:
            kept_lines.append(line)
            mem_tokens += line_tokens
        else:
            mem_trunc = True

    kept_lines.reverse()
    mem_text = "\n".join(kept_lines)
    if mem_trunc:
        truncated_layers.append("memory")

    # 3. Retrieval layer (include highest-scoring policies that fit within budget)
    ret_budget = shares["retrieval"]
    included: list[RetrievedPolicy] = []
    dropped_ids: list[str] = []
    ret_tokens = 0

    for item in retrieved_policies:
        if ret_tokens + item.tokens <= ret_budget:
            included.append(item)
            ret_tokens += item.tokens
        else:
            dropped_ids.append(item.doc.doc_id)

    if dropped_ids:
        truncated_layers.append("retrieval")

    total_tokens = sys_tokens + mem_tokens + ret_tokens

    return ContextAllocation(
        system_text=sys_text,
        system_tokens=sys_tokens,
        memory_text=mem_text,
        memory_tokens=mem_tokens,
        included_policies=included,
        dropped_policy_ids=dropped_ids,
        retrieval_tokens=ret_tokens,
        total_tokens=total_tokens,
        truncated_layers=truncated_layers,
    )
