from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from pydantic import Field

from math_research_agent.benchmark.development_registry import (
    DEVELOPMENT_PROBLEM_RAW_SHA256,
)
from math_research_agent.core.schemas import StrictBaseModel


class ProofTransition(StrictBaseModel):
    episode_id: str = Field(min_length=1)
    index: int = Field(ge=0)
    state: str = Field(min_length=1)
    action: str = Field(min_length=1)
    legal_actions: list[str] = Field(default_factory=list)
    next_state: str = Field(min_length=1)
    reward: float = Field(ge=-1.0, le=1.0)
    return_target: float = Field(ge=-1.0, le=1.0)
    terminal: bool
    verified: bool
    outcome: str = Field(min_length=1)


def load_proof_transitions(
    path: str | Path,
    *,
    discount: float = 0.99,
    allow_evaluation_data: bool = False,
) -> list[ProofTransition]:
    if not 0 < discount <= 1:
        raise ValueError("discount must be in (0, 1]")
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at line {line_number}.") from exc
        event = _extract_event(raw)
        if event is None or event.get("event_type") != "proof_search_transition":
            continue
        payload = event.get("payload")
        if isinstance(payload, dict):
            # Benchmark/evaluation traces marked non-training are quarantined by default.
            # An explicit override exists for controlled experiments, but accidental ingestion
            # cannot silently train on the development canaries or held-out evaluation slice.
            quarantined = (
                payload.get("training_eligible") is False
                or payload.get("problem_digest") in DEVELOPMENT_PROBLEM_RAW_SHA256
            )
            if quarantined and not allow_evaluation_data:
                continue
            rows.append(payload)
    return transitions_from_rows(rows, discount=discount)


def transitions_from_rows(
    rows: Iterable[dict[str, Any]],
    *,
    discount: float = 0.99,
) -> list[ProofTransition]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for raw in rows:
        episode_id = str(raw.get("episode_id", "")).strip()
        if not episode_id:
            continue
        grouped[episode_id].append(raw)

    transitions: list[ProofTransition] = []
    for episode_id, episode_rows in sorted(grouped.items()):
        ordered = sorted(episode_rows, key=lambda row: int(row.get("index", 0)))
        returns = _discounted_returns(
            [max(-1.0, min(1.0, float(row.get("reward", 0.0)))) for row in ordered],
            discount,
        )
        for row, return_target in zip(ordered, returns, strict=True):
            transitions.append(
                ProofTransition(
                    episode_id=episode_id,
                    index=int(row.get("index", 0)),
                    state=str(row.get("state", "")).strip(),
                    action=str(row.get("action", "")).strip(),
                    legal_actions=[
                        str(action)
                        for action in row.get("legal_actions", [row.get("action", "")])
                        if str(action).strip()
                    ],
                    next_state=str(row.get("next_state", "")).strip(),
                    reward=max(-1.0, min(1.0, float(row.get("reward", 0.0)))),
                    return_target=return_target,
                    terminal=bool(row.get("terminal", False)),
                    verified=bool(row.get("verified", False)),
                    outcome=str(row.get("outcome", "open")),
                )
            )
    return transitions


def _discounted_returns(rewards: list[float], discount: float) -> list[float]:
    returns = [0.0] * len(rewards)
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running = rewards[index] + discount * running
        running = max(-1.0, min(1.0, running))
        returns[index] = running
    return returns


def _extract_event(raw: dict[str, Any]) -> dict[str, Any] | None:
    # Raw TaskState event.
    if "event_type" in raw and "payload" in raw and "event_hash" not in raw:
        return raw
    # Hash-chain record: payload contains the original TaskState event.
    if raw.get("event_type") == "proof_search_transition":
        payload = raw.get("payload")
        if isinstance(payload, dict) and payload.get("event_type") == "proof_search_transition":
            return payload
        if isinstance(payload, dict):
            return {"event_type": "proof_search_transition", "payload": payload}
    return None
