from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from pydantic import BaseModel

from app.config import DEFAULT_TELEMETRY_PATH


class TelemetryEvent(BaseModel):
    """Structured product telemetry record for prompt/routing iteration."""

    timestamp_utc: str
    query: str
    route_tier: str
    fallback_triggered: bool
    fallback_reason: str
    total_tokens: int
    latency_ms: float
    cited_policy_ids: list[str]
    feedback_label: Literal["helpful", "needs_review"]
    feedback_note: str = ""


def log_telemetry_event(
    event: TelemetryEvent,
    path: Path = DEFAULT_TELEMETRY_PATH,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(event.model_dump_json() + "\n")


def load_telemetry_events(path: Path = DEFAULT_TELEMETRY_PATH) -> list[TelemetryEvent]:
    if not path.exists():
        return []
    events: list[TelemetryEvent] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            events.append(TelemetryEvent.model_validate_json(line))
    return events


def make_timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat()
