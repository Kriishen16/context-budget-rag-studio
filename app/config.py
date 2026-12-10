from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_POLICIES_PATH = BASE_DIR / "data" / "policies.json"
DEFAULT_TELEMETRY_PATH = BASE_DIR / "data" / "telemetry.jsonl"


def estimate_tokens(text: str) -> int:
    """Estimate token count using a simple 4-chars-per-token heuristic."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class ContextBudgetConfig(BaseModel):
    """Token budget allocation across context layers."""

    max_context_tokens: int = Field(default=900, ge=150, le=32000)
    system_budget_tokens: int = Field(default=220, ge=50, le=8000)
    memory_budget_tokens: int = Field(default=240, ge=0, le=8000)
    retrieval_budget_tokens: int = Field(default=440, ge=50, le=16000)

    def normalized_shares(self) -> dict[str, int]:
        """Scale layer budgets if their sum exceeds max_context_tokens."""
        raw_total = (
            self.system_budget_tokens
            + self.memory_budget_tokens
            + self.retrieval_budget_tokens
        )
        if raw_total <= self.max_context_tokens:
            return {
                "system": self.system_budget_tokens,
                "memory": self.memory_budget_tokens,
                "retrieval": self.retrieval_budget_tokens,
            }
        scale = self.max_context_tokens / raw_total
        sys_t = max(40, int(self.system_budget_tokens * scale))
        mem_t = max(0, int(self.memory_budget_tokens * scale))
        ret_t = max(40, self.max_context_tokens - sys_t - mem_t)
        return {"system": sys_t, "memory": mem_t, "retrieval": ret_t}
