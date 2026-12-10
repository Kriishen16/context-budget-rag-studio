from __future__ import annotations

import json
import re
from pathlib import Path
from pydantic import BaseModel, Field

from app.config import DEFAULT_POLICIES_PATH, estimate_tokens


class PolicyDoc(BaseModel):
    """Validated policy document schema."""

    doc_id: str
    title: str
    category: str
    priority: int = Field(default=2, ge=1, le=5)
    content: str


class RetrievedPolicy(BaseModel):
    """Policy document paired with relevance score and token estimate."""

    doc: PolicyDoc
    score: float
    tokens: int


def _tokenize(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) > 1}


class PolicyRetriever:
    """Lightweight lexical + priority policy retriever."""

    def __init__(self, policies: list[PolicyDoc]) -> None:
        self.policies = policies

    @classmethod
    def from_json(cls, path: Path = DEFAULT_POLICIES_PATH) -> "PolicyRetriever":
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        docs = [PolicyDoc.model_validate(item) for item in raw]
        return cls(docs)

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedPolicy]:
        query_tokens = _tokenize(query)
        scored: list[RetrievedPolicy] = []

        for doc in self.policies:
            doc_text = f"{doc.title} {doc.category} {doc.content}"
            doc_tokens = _tokenize(doc_text)
            overlap = len(query_tokens & doc_tokens)
            priority_boost = (6 - doc.priority) * 0.15
            score = round(overlap + priority_boost, 3)
            formatted = f"[{doc.doc_id} | {doc.title}] {doc.content}"
            scored.append(
                RetrievedPolicy(
                    doc=doc,
                    score=score,
                    tokens=estimate_tokens(formatted),
                )
            )

        scored.sort(key=lambda item: (-item.score, item.doc.priority, item.doc.doc_id))
        return scored[:top_k]
